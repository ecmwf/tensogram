# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""Data store: bridge between tensogram messages and xarray Variables.

``TensogramDataStore`` reads a single tensogram message (identified by file
path and message index) and produces :class:`xarray.Variable` objects with
lazy-loaded data backed by :class:`TensogramBackendArray`.
"""

from __future__ import annotations

import functools
import logging
import math
import os
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import xarray as xr
from xarray.core import indexing

from tensogram_xarray.array import (
    TensogramBackendArray,
    _all_values,
    _same_coordinate,
    _same_values,
    _supports_range_decode,
)
from tensogram_xarray.coords import coordinate_name, detect_coords
from tensogram_xarray.guesses import LengthGuesses
from tensogram_xarray.mapping import (
    EXTRA_DIM_NAMES_KEY,
    coord_axes,
    coord_axis_names,
    data_object_names,
    data_variable_names,
    describe_objects,
    dim_sizes,
    resolve_dims_for_axes,
    strip_structural_keys,
)
from tensogram_xarray.scanner import RESERVED_KEY

logger = logging.getLogger(__name__)

# Map tensogram dtype strings to numpy dtypes.
try:
    import ml_dtypes

    _BFLOAT16_DTYPE = ml_dtypes.bfloat16
except ImportError:
    _BFLOAT16_DTYPE = np.dtype("uint16")  # fallback: raw 2-byte words

_DTYPE_MAP: dict[str, np.dtype] = {
    "float16": np.dtype("float16"),
    "bfloat16": np.dtype(_BFLOAT16_DTYPE),
    "float32": np.dtype("float32"),
    "float64": np.dtype("float64"),
    "complex64": np.dtype("complex64"),
    "complex128": np.dtype("complex128"),
    "int8": np.dtype("int8"),
    "int16": np.dtype("int16"),
    "int32": np.dtype("int32"),
    "int64": np.dtype("int64"),
    "uint8": np.dtype("uint8"),
    "uint16": np.dtype("uint16"),
    "uint32": np.dtype("uint32"),
    "uint64": np.dtype("uint64"),
    "bitmask": np.dtype("uint8"),  # packed bits as raw bytes
}


def _to_numpy_dtype(tgm_dtype: str) -> np.dtype:
    """Convert a tensogram dtype string to a numpy dtype."""
    key = tgm_dtype.lower()
    if key in _DTYPE_MAP:
        return _DTYPE_MAP[key]
    # Fallback: try numpy directly.
    try:
        return np.dtype(tgm_dtype)
    except TypeError as exc:
        msg = f"unsupported tensogram dtype {tgm_dtype!r}: {exc}"
        raise TypeError(msg) from exc


# ---------------------------------------------------------------------------
# Dimension resolution helpers
# ---------------------------------------------------------------------------


@dataclass
class _DataVarPlan:
    """Per-variable plan gathered during Dataset construction.

    Collected in a first pass so that a second pass can disambiguate generic
    fallback dimension names that would otherwise cause xarray Dataset size
    collisions across variables of different shapes.
    """

    obj_index: int
    var_name: str
    shape: tuple[int, ...]
    # One entry per axis: (dim_name, came_from_generic_fallback).  A generic
    # fallback is the `dim_{axis}` name produced when no user kwarg,
    # per-object ``base[i]["dim_names"]``, ``_extra_["dim_names"]`` hint or
    # coord size-match provides a name for that axis.
    dims_with_provenance: list[tuple[str, bool]]
    backend_array: TensogramBackendArray
    var_attrs: dict[str, Any]


def _disambiguate_fallback_dims(
    plans: list[_DataVarPlan],
    coord_dim_sizes: dict[str, int],
) -> list[tuple[str, ...]]:
    """Return final dimension names per *plan*, resolving every size conflict.

    A conflict exists when the same dim name is claimed at two or more
    distinct sizes — either across data variables or against an existing
    coordinate dim.

    Resolution per axis:

    * **Legitimate coord match** — an axis whose name matches an existing
      coord dim AND whose size equals the coord's size is preserved, even
      if some *other* plan wrongly claims the same name at a different
      size.  The coord-sharing binding is the correct semantics here; only
      the offending plan's axis is renamed.
    * **Generic fallback** conflicts (``dim_{axis}`` with
      ``is_generic_fallback=True``) are silently renamed to
      ``f"obj_{obj_index}_dim_{axis}"``.
    * **Hinted** conflicts (names from user kwargs, coord-match on a
      non-matching size, per-object ``base[i]["dim_names"]``, or
      ``_extra_["dim_names"]``) are renamed to the same
      ``obj_{i}_dim_{axis}`` form *with a warning* so the Dataset stays
      openable rather than crashing at :class:`xr.Dataset` assembly.

    Coordinate dim names themselves are never renamed (coords claim a
    single size in ``coord_dim_sizes`` and so never conflict with
    themselves); they only participate in detection.

    Parameters
    ----------
    plans
        One :class:`_DataVarPlan` per data variable, in the order they
        will appear in the resulting Dataset.
    coord_dim_sizes
        Map from existing coordinate dim name to its size.

    Returns
    -------
    list[tuple[str, ...]]
        Final dim names per plan, parallel to *plans*.
    """
    name_to_sizes: dict[str, set[int]] = {
        cname: {csize} for cname, csize in coord_dim_sizes.items()
    }
    for plan in plans:
        for axis, (dim_name, _is_generic) in enumerate(plan.dims_with_provenance):
            name_to_sizes.setdefault(dim_name, set()).add(plan.shape[axis])

    conflicting = {name for name, sizes in name_to_sizes.items() if len(sizes) > 1}
    warned: set[str] = set()

    resolved: list[tuple[str, ...]] = []
    for plan in plans:
        new_dims: list[str] = []
        for axis, (dim_name, is_generic) in enumerate(plan.dims_with_provenance):
            if dim_name in conflicting:
                if dim_name in coord_dim_sizes and plan.shape[axis] == coord_dim_sizes[dim_name]:
                    new_dims.append(dim_name)
                    continue
                if not is_generic and dim_name not in warned:
                    logger.warning(
                        "dimension name %r claimed at conflicting sizes %s across "
                        "objects; falling back to object-local names for the "
                        "conflicting axes (check user dim_names kwarg, _extra_, "
                        "or per-object hints for an inconsistent producer)",
                        dim_name,
                        sorted(name_to_sizes[dim_name]),
                    )
                    warned.add(dim_name)
                new_dims.append(f"obj_{plan.obj_index}_dim_{axis}")
            else:
                new_dims.append(dim_name)
        resolved.append(tuple(new_dims))

    return resolved


class TensogramDataStore:
    """Read-only data store for a single tensogram message.

    Parameters
    ----------
    file_path
        Path or remote URL to the ``.tgm`` file.
    msg_index
        Index of the message within the file.
    dim_names
        Optional user-specified dimension names for data variables.
    variable_key
        Optional dotted metadata path for variable naming.
    range_threshold
        Maximum fraction of total array elements (0.0-1.0) for which
        partial ``decode_range()`` is used.  Default ``0.5``.
    storage_options
        Key-value pairs forwarded to the object store backend when
        ``file_path`` is a remote URL (S3, GCS, Azure, HTTP).  Used
        for credentials, region, endpoint overrides, etc.  Ignored
        for local files.
    """

    def __init__(
        self,
        file_path: str,
        msg_index: int = 0,
        dim_names: Sequence[str] | None = None,
        variable_key: str | None = None,
        range_threshold: float = 0.5,
        storage_options: dict[str, Any] | None = None,
        verify_hash: bool = False,
    ):
        import tensogram

        self._is_remote = tensogram.is_remote_url(file_path)
        self.file_path = file_path if self._is_remote else os.path.abspath(file_path)
        self.msg_index = msg_index
        self.dim_names = dim_names
        self.variable_key = variable_key
        self.range_threshold = range_threshold
        self.storage_options = storage_options
        self.verify_hash = verify_hash
        self._lock = threading.Lock()
        self._backend_arrays: list[TensogramBackendArray] = []

        self._file = self._open_file()
        self._meta, self._descriptors = self._read_metadata()

    def _open_file(self) -> Any:
        import tensogram

        if self._is_remote:
            return tensogram.TensogramFile.open_remote(self.file_path, self.storage_options or {})
        return tensogram.TensogramFile.open(self.file_path)

    def _read_metadata(self) -> tuple[Any, list]:
        # Metadata and descriptor frames only: the payloads stay on disk.
        result = self._file.file_decode_descriptors(self.msg_index)
        return result["metadata"], result["descriptors"]

    def _get_common_meta(self) -> dict[str, Any]:
        """Extract message-level metadata for Dataset attributes.

        Reads from ``meta.extra`` (message-level annotations) and filters
        out structural keys such as ``dim_names`` so they do not leak from
        the wire format into user-visible :attr:`xr.Dataset.attrs`.
        """
        attrs: dict[str, Any] = {}
        extra = getattr(self._meta, "extra", None)
        if extra and isinstance(extra, dict):
            attrs.update(strip_structural_keys(extra))
        # The wire-format version lives in the preamble (see
        # ``plans/WIRE_FORMAT.md`` §3).  ``meta.version`` sources from
        # that preamble-derived value; we surface it as a namespaced
        # attribute so downstream xarray tooling knows which wire
        # format the file was encoded against.  The attribute name
        # changed from ``tensogram_version`` to
        # ``tensogram_wire_version`` in 0.17 to avoid collisions with
        # any user-supplied ``version`` key, which now flows through
        # ``_extra_`` like every other free-form annotation.
        attrs["tensogram_wire_version"] = getattr(
            self._meta,
            "version",
            # Fallback for producers that somehow decoded without a
            # preamble — should never happen in practice.
            3,
        )
        return attrs

    def _get_per_object_meta(self, obj_index: int, desc: Any) -> dict[str, Any]:
        """Extract per-object metadata.

        Reads from ``meta.base[obj_index]`` (primary), filtering out the
        ``_reserved_`` key (encoder-populated tensor info).  Then merges in
        ``desc.params`` (fallback for extra keys in the descriptor dict).

        If ``obj_index`` is out of range (fewer base entries than objects),
        a warning is logged and the base entry is treated as empty.
        """
        meta: dict[str, Any] = {}
        # Primary source: meta.base[i]
        base = getattr(self._meta, "base", None)
        if base is not None and isinstance(base, list):
            if obj_index < len(base):
                entry = base[obj_index]
                if isinstance(entry, dict):
                    for k, v in entry.items():
                        if k != RESERVED_KEY:
                            meta[k] = v
            else:
                logger.warning(
                    "meta.base has %d entries but object index %d requested; "
                    "per-object metadata will be empty for this object",
                    len(base),
                    obj_index,
                )
        # Fallback/supplement: desc.params (extra descriptor keys)
        params = getattr(desc, "params", None)
        if params and isinstance(params, dict):
            for k, v in params.items():
                if k not in meta:
                    meta[k] = v
        return meta

    def build_dataset(
        self,
        drop_variables: set[str] | None = None,
    ) -> xr.Dataset:
        """Construct an :class:`xr.Dataset` from this message.

        Coordinate objects are auto-detected by name matching.  Data objects
        become lazy-loaded variables.  All metadata flows to attributes.
        """
        dataset_attrs = self._get_common_meta()

        obj_metas = [self._get_per_object_meta(i, d) for i, d in enumerate(self._descriptors)]
        extra_dim_names_hint = self._extra_dim_names_hint()

        shapes = [tuple(d.shape) for d in self._descriptors]
        # The first of the compared stays read, the others come and go.
        read = functools.lru_cache(maxsize=2)(lambda i: _all_values(self._backend_array(i)))
        compared_equal: set[int] = set()

        def same_values(first: int, other: int) -> bool:
            equal = _same_coordinate(read(first), read(other))
            if equal:
                compared_equal.update((first, other))
            return equal

        coord_indices, var_indices, coord_dim_names, coord_dims, unshared = detect_coords(
            obj_metas,
            lambda i: coord_axis_names(
                shapes[i],
                obj_metas[i],
                extra_dim_names_hint,
                shapes,
                user_dim_names=self.dim_names,
            ),
            self.variable_key,
            same_values=same_values,
            layout=lambda i: (
                shapes[i],
                math.prod(shapes[i]) * _to_numpy_dtype(self._descriptors[i].dtype).itemsize,
            ),
            file_path=self.file_path,
        )

        coord_vars: dict[str, xr.Variable] = {}
        # Per name, the object shown and the others of that name left out.
        coord_first: dict[str, int] = {}
        coords_left_out: dict[str, list[int]] = {}
        coord_metas: dict[str, list[dict[str, Any]]] = {}  # of the shown one and its copies
        for ci in coord_indices:
            dim_name = coord_dim_names[ci]
            lazy_data = indexing.LazilyIndexedArray(self._backend_array(ci))

            variable = xr.Variable(coord_dims[ci], lazy_data, strip_structural_keys(obj_metas[ci]))
            shown = coord_vars.get(dim_name)
            if shown is None:
                coord_vars[dim_name] = variable
                coord_first[dim_name] = ci
                coord_metas[dim_name] = [obj_metas[ci]]
            elif shown.dims == variable.dims and (
                {ci, coord_first[dim_name]} <= compared_equal
                or _same_values(shown.values, variable.values)
            ):
                coord_metas[dim_name].append(obj_metas[ci])
            else:
                coords_left_out.setdefault(dim_name, []).append(ci)

        for name, left_out in coords_left_out.items():
            self._warn_left_out("coordinate", name, coord_first[name], left_out)

        coord_dim_sizes = dim_sizes(coord_vars)

        plans: list[_DataVarPlan] = []
        guesses = LengthGuesses(coord_vars, coord_metas)
        dropped = drop_variables or set()
        var_first: dict[str, int] = {}
        vars_left_out: dict[str, list[int]] = {}

        def resolve_axes(vi: int) -> tuple[list[tuple[str, bool]], dict[int, str]]:
            by_length: dict[int, str] = {}
            dims = resolve_dims_for_axes(
                tuple(self._descriptors[vi].shape),
                user_dim_names=self.dim_names,
                coord_dim_sizes=coord_dim_sizes,
                per_object_meta=obj_metas[vi],
                extra_dim_names_hint=extra_dim_names_hint,
                coord_axes=coord_axes(coord_vars),
                by_length=by_length,
            )
            return dims, by_length

        file_names = dict(
            zip(
                var_indices,
                data_object_names(
                    [(vi, obj_metas[vi]) for vi in var_indices],
                    self.variable_key,
                    by_path={p for p, vi in enumerate(var_indices) if vi in unshared},
                ),
                strict=True,
            )
        )
        first_of: dict[str, int] = {}
        for vi, file_name in file_names.items():
            first_of.setdefault(file_name, vi)
        # A variable's name depends on the dimensions of all of them, dropped
        # ones too.  With dim_names those are the given names.
        axes = (
            {}
            if self.dim_names is not None
            else {vi: resolve_axes(vi) for vi in first_of.values()}
        )
        all_dims = set(coord_dim_sizes).union(
            self.dim_names or (), (dim for dims, _ in axes.values() for dim, _ in dims)
        )
        # A message with such a field has names that a Dataset could not hold
        # as they are, so drop_variables means the names that it shows.
        fields = {
            file_names[vi]
            for vi in var_indices
            if coordinate_name(obj_metas[vi], self.variable_key)
        }
        shown_names = data_variable_names(
            {name: [(self.msg_index, vi)] for name, vi in first_of.items()},
            fields=fields,
            coord_names=coord_vars,
            dim_names=all_dims,
            file_path=self.file_path,
            as_is=() if fields else dropped,
        )

        for vi in var_indices:
            desc = self._descriptors[vi]
            shape = tuple(desc.shape)
            var_name = shown_names[file_names[vi]]
            # A dropped variable still says which coordinates are in use.  With
            # dim_names nothing is guessed, and its rank may not fit them.
            if var_name in dropped:
                if self.dim_names is not None:
                    continue
            elif var_name in var_first:
                vars_left_out.setdefault(var_name, []).append(vi)
                continue
            else:
                var_first[var_name] = vi

            dims_with_provenance, by_length = axes[vi] if vi in axes else resolve_axes(vi)
            dims = [dim for dim, _ in dims_with_provenance]
            guesses.add(var_name, shape, dims, by_length, [obj_metas[vi]])
            if var_name in dropped:
                continue

            backend_array = self._backend_array(vi)

            plans.append(
                _DataVarPlan(
                    obj_index=vi,
                    var_name=var_name,
                    shape=shape,
                    dims_with_provenance=dims_with_provenance,
                    backend_array=backend_array,
                    var_attrs=strip_structural_keys(obj_metas[vi]),
                )
            )

        for name, left_out in vars_left_out.items():
            self._warn_left_out("variable", name, var_first[name], left_out)

        resolved_dims = _disambiguate_fallback_dims(plans, coord_dim_sizes)

        data_vars: dict[str, xr.Variable] = {}
        for plan, dims in zip(plans, resolved_dims, strict=True):
            lazy_data = indexing.LazilyIndexedArray(plan.backend_array)
            data_vars[plan.var_name] = xr.Variable(dims, lazy_data, plan.var_attrs)

        if fields:
            coord_vars = {k: v for k, v in coord_vars.items() if k not in dropped}
        ds = xr.Dataset(data_vars, coords=coord_vars, attrs=dataset_attrs)

        guesses.warn(self.file_path, [self], dropped, datasets=[ds])

        return ds

    def _backend_array(self, obj_index: int) -> TensogramBackendArray:
        """A lazy backing array of an object, released by :meth:`close`."""
        desc = self._descriptors[obj_index]
        array = TensogramBackendArray(
            file_path=self.file_path,
            msg_index=self.msg_index,
            obj_index=obj_index,
            shape=tuple(desc.shape),
            dtype=_to_numpy_dtype(desc.dtype),
            supports_range=_supports_range_decode(desc),
            range_threshold=self.range_threshold,
            lock=self._lock,
            storage_options=self.storage_options,
            shared_file=self._file,
            verify_hash=self.verify_hash,
        )
        self._backend_arrays.append(array)
        return array

    def _warn_left_out(self, kind: str, name: str, shown: int, left_out: list[int]) -> None:
        """Warn that objects of one name cannot all be in the Dataset."""
        remedy = "read them with tensogram.decode_object()"
        if kind == "variable":
            remedy += ", or tell them apart with variable_key="
        logger.warning(
            "%s %r: several objects have this name, using only the first "
            "(object %d); left out: %s in %s; %s",
            kind,
            name,
            shown,
            describe_objects((self.msg_index, i) for i in left_out),
            self.file_path,
            remedy,
        )

    def _extra_dim_names_hint(self) -> Any:
        """Return the raw ``_extra_["dim_names"]`` payload, or ``None``."""
        try:
            return self._meta.extra[EXTRA_DIM_NAMES_KEY]
        except (AttributeError, KeyError, TypeError):
            return None

    def close(self) -> None:
        for arr in self._backend_arrays:
            arr._shared_file = None
        self._backend_arrays.clear()
        self._file = None
