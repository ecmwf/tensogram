# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""Auto-merge and auto-split for multi-message tensogram files.

``open_datasets()`` scans all messages in a ``.tgm`` file, groups compatible
data objects (same shape, dtype, metadata structure) into hypercubes, and
returns a list of :class:`xr.Dataset` instances.  Incompatible objects are
automatically split into separate Datasets.
"""

from __future__ import annotations

import functools
import logging
import math
import re
import threading
from collections import defaultdict
from collections.abc import Mapping, Sequence, Set
from typing import Any

import numpy as np
import xarray as xr
from xarray.core import indexing

from tensogram_xarray.array import (
    StackedBackendArray,
    TensogramBackendArray,
    _same_values,
)
from tensogram_xarray.chunks import (
    _Array,
    _backend_array,
    _join_chunks,
    _object_reader,
)
from tensogram_xarray.coords import detect_coords
from tensogram_xarray.mapping import (
    EXTRA_DIM_NAMES_KEY,
    STRUCTURAL_META_KEYS,
    coord_axes,
    coord_dims,
    dim_sizes,
    parse_per_object_dim_names,
    resolve_dims_for_axes,
    resolve_variable_name,
    strip_structural_keys,
)
from tensogram_xarray.outer import (
    _coord_array,
    _make_hashable,
    _no_hypercube,
    _OuterPlan,
    _plan_outer,
)
from tensogram_xarray.scanner import ObjectInfo, scan_file
from tensogram_xarray.store import _to_numpy_dtype

logger = logging.getLogger(__name__)


def open_datasets(
    path: str,
    *,
    dim_names: Sequence[str] | None = None,
    variable_key: str | None = None,
    range_threshold: float = 0.5,
    verify_hash: bool = False,
    storage_options: dict[str, Any] | None = None,
) -> list[xr.Dataset]:
    """Open a ``.tgm`` file, auto-grouping into compatible Datasets.

    Each returned Dataset represents a group of data objects that share
    compatible shapes and metadata structure.  Objects of one variable are
    stacked along outer dimensions taken from the metadata keys that vary
    between them (see :func:`_plan_outer`).

    Objects carrying a ``chunk_offset`` hint are first joined into the
    larger array they are blocks of.

    Parameters
    ----------
    path
        Path or remote URL (S3, GCS, Azure, HTTP) to the ``.tgm`` file.
    dim_names
        Explicit dimension names for the innermost tensor axes.
    variable_key
        Dotted metadata key path for variable naming.
    range_threshold
        Maximum fraction of total array elements for which partial
        ``decode_range()`` is used.  Default ``0.5``.
    storage_options
        Key-value pairs forwarded to the object store backend for
        remote URLs.  Ignored for local files.

    Returns
    -------
    list[xr.Dataset]
        One Dataset per compatible group.
    """
    file_index = scan_file(path, storage_options=storage_options)
    if not file_index.objects:
        return []

    import tensogram

    # One handle for all reads: opening a local file scans all its messages,
    # which per block would make loading quadratic in the message count.
    if tensogram.is_remote_url(path):
        shared_file = tensogram.TensogramFile.open_remote(path, storage_options or {})
    else:
        shared_file = tensogram.TensogramFile.open(path)

    arrays = _join_chunks(file_index.objects, _object_reader(shared_file, verify_hash))

    lock = threading.Lock()
    all_backend_arrays: list[TensogramBackendArray] = []
    backend_kw = {
        "file_path": path,
        "lock": lock,
        "range_threshold": range_threshold,
        "verify_hash": verify_hash,
        "storage_options": storage_options,
        "shared_file": shared_file,
        "backend_arrays": all_backend_arrays,
    }

    all_metas = [a.meta for a in arrays]
    coord_indices, var_indices, coord_dim_map = detect_coords(all_metas)

    coord_vars: dict[str, xr.Variable] = {}
    coord_values: dict[str, np.ndarray] = {}
    shapes = [a.shape for a in arrays]
    for ci in coord_indices:
        arr = arrays[ci]
        name = coord_dim_map[ci]
        first = arr.parts[0][1]
        where = f"(msg_index={first.msg_index}, obj_index={first.obj_index})"
        dims = coord_dims(
            name, arr.shape, arr.per_object_meta, arr.common_meta.get(EXTRA_DIM_NAMES_KEY), shapes
        )
        if name in coord_vars:
            existing = coord_vars[name]
            if existing.shape != arr.shape:
                msg = (
                    f"coordinate {name!r} has conflicting shapes: "
                    f"existing {existing.shape} vs new {arr.shape} {where}"
                )
                raise ValueError(msg)
            if existing.dims != dims:
                msg = (
                    f"coordinate {name!r} lies along {dims} {where} but along "
                    f"{existing.dims} earlier in the file; "
                    "open the messages one by one (message_index=)"
                )
                raise ValueError(msg)
            # A copy (a writer may repeat the coordinates in every message)
            # is skipped; other values for the same coordinate are an error.
            if name not in coord_values:
                coord_values[name] = existing.values
            other = xr.Variable(
                existing.dims, indexing.LazilyIndexedArray(_backend_array(arr, **backend_kw))
            ).values
            if not _same_values(coord_values[name], other):
                msg = (
                    f"coordinate {name!r} has other values {where} than earlier in the file; "
                    "open the messages one by one (message_index=)"
                )
                raise ValueError(msg)
            continue
        coord_vars[name] = xr.Variable(
            dims,
            indexing.LazilyIndexedArray(_backend_array(arr, **backend_kw)),
            strip_structural_keys(arr.parts[0][1].per_object_meta),
        )

    # Group data arrays by structural compatibility.
    groups = _group_by_structure([arrays[i] for i in var_indices])

    datasets: list[xr.Dataset] = []
    for group in groups:
        ds = _build_dataset_from_group(
            group,
            file_path=path,
            coord_vars=coord_vars,
            dim_names=dim_names,
            variable_key=variable_key,
            lock=lock,
            range_threshold=range_threshold,
            verify_hash=verify_hash,
            storage_options=storage_options,
            shared_file=shared_file,
            backend_arrays=all_backend_arrays,
        )
        if ds is not None:
            datasets.append(ds)

    if not datasets:
        datasets = [xr.Dataset(coords=coord_vars, attrs={"source": path})]

    # A module-level function, not a closure: the Datasets must pickle.
    close = functools.partial(_release_shared_file, all_backend_arrays)
    for ds in datasets:
        ds.set_close(close)

    return datasets


def _release_shared_file(backend_arrays: list[TensogramBackendArray]) -> None:
    """Drop the arrays' references to the file; a later read opens it again."""
    for arr in backend_arrays:
        arr._shared_file = None
    backend_arrays.clear()


# ---------------------------------------------------------------------------
# One Dataset from all
# ---------------------------------------------------------------------------

#: A dimension name given when nothing names the axis.
_UNNAMED_DIM = re.compile(r"dim_\d+")


def _as_one_dataset(datasets: Sequence[xr.Dataset]) -> xr.Dataset | None:
    """The Datasets of :func:`open_datasets` as one, or ``None`` when they do not fit.

    They fit when no variable name occurs twice and every named dimension has
    one size and one set of labels.  An unnamed dimension (``dim_0``) with
    several sizes is renamed after a variable, so that nothing clashes.
    """
    if len(datasets) == 1:
        return datasets[0]
    names = [name for ds in datasets for name in ds.data_vars]
    if len(set(names)) != len(names):
        return None

    sizes: dict[str, set[int]] = defaultdict(set)
    for ds in datasets:
        for dim, size in ds.sizes.items():
            sizes[dim].add(size)
    clashing = {dim for dim, found in sizes.items() if len(found) > 1}
    if any(not _UNNAMED_DIM.fullmatch(dim) for dim in clashing):
        return None
    parts = [
        ds.rename_dims({d: f"{next(iter(ds.data_vars))}_{d}" for d in ds.dims if d in clashing})
        for ds in datasets
    ]

    # An attribute of the whole must hold for every part.
    attrs = {
        key: value
        for key, value in parts[0].attrs.items()
        if all(
            key in ds.attrs and _make_hashable(ds.attrs[key]) == _make_hashable(value)
            for ds in parts[1:]
        )
    }
    try:
        merged = xr.merge(parts, join="exact", compat="equals", combine_attrs="override")
    except ValueError:  # one name with other labels or values
        return None
    merged.attrs = attrs
    merged.set_close(datasets[0].close)  # the Datasets share what it releases
    return merged


# ---------------------------------------------------------------------------
# Grouping
# ---------------------------------------------------------------------------

_StructureKey = tuple[tuple[int, ...], str]  # (shape, dtype)


def _group_by_structure(
    objects: list[Any],
) -> list[list[Any]]:
    """Group objects by (shape, dtype) -- structural compatibility."""
    buckets: dict[_StructureKey, list[Any]] = defaultdict(list)
    for obj in objects:
        key: _StructureKey = (obj.shape, obj.dtype)
        buckets[key].append(obj)
    return list(buckets.values())


# ---------------------------------------------------------------------------
# Hypercube construction
# ---------------------------------------------------------------------------


def _extract_meta_keys(objects: Sequence[Any]) -> dict[str, list[Any]]:
    """For each (non-structural) metadata key, collect values across all objects.

    Nested maps are flattened to dotted keys (``mars.step``).

    :data:`STRUCTURAL_META_KEYS` are skipped so xarray-structural hints
    (currently ``dim_names``) never become a hypercube outer dimension
    or a partition key in the grouping pipeline.
    """
    all_keys: set[str] = set()
    for obj in objects:
        all_keys.update(k for k in obj.flat_meta if k not in STRUCTURAL_META_KEYS)

    key_values: dict[str, list[Any]] = {}
    for k in sorted(all_keys):
        values = []
        for obj in objects:
            values.append(obj.flat_meta.get(k))
        key_values[k] = values
    return key_values


def _partition_keys(
    key_values: dict[str, list[Any]],
) -> tuple[dict[str, Any], dict[str, list[Any]]]:
    """Split keys into constant (attrs) and varying (candidate dims).

    Returns
    -------
    constant
        Keys with a single unique value -> Dataset attributes.
    varying
        Keys with multiple unique values -> candidate outer dimensions.
    """
    constant: dict[str, Any] = {}
    varying: dict[str, list[Any]] = {}

    for k, values in key_values.items():
        # Convert to hashable for uniqueness check.
        try:
            unique = set(_make_hashable(v) for v in values)
        except TypeError:
            # Unhashable values (dicts, lists) -> treat as attribute.
            constant[k] = values[0]
            continue

        if len(unique) == 1:
            constant[k] = values[0]
        else:
            varying[k] = values

    return constant, varying


def _try_hypercube(
    objects: list[ObjectInfo],
    varying: dict[str, list[Any]],
) -> bool:
    """Check whether the varying keys form a complete hypercube.

    A complete hypercube means every combination of unique values across
    all varying keys has exactly one corresponding object.
    """
    if not varying:
        return True

    # Unique values per key (use _make_hashable for unhashable types like dicts).
    unique_per_key: dict[str, list[Any]] = {}
    for k, v in varying.items():
        seen: set[Any] = set()
        unique: list[Any] = []
        for val in v:
            h = _make_hashable(val)
            if h not in seen:
                seen.add(h)
                unique.append(val)
        unique_per_key[k] = unique

    # Total expected combinations.
    expected = 1
    for vals in unique_per_key.values():
        expected *= len(vals)

    return len(objects) == expected


def _split_by_key(
    objects: list[ObjectInfo],
    key: str,
) -> list[list[ObjectInfo]]:
    """Split objects into sub-groups by the values of *key*."""
    buckets: dict[Any, list[ObjectInfo]] = defaultdict(list)
    for obj in objects:
        val = obj.merged_meta.get(key)
        hval = _make_hashable(val)
        buckets[hval].append(obj)
    return list(buckets.values())


# ---------------------------------------------------------------------------
# Dataset construction from a compatible group
# ---------------------------------------------------------------------------


def _build_dataset_from_group(
    group: list,
    file_path: str,
    coord_vars: dict[str, xr.Variable],
    dim_names: Sequence[str] | None,
    variable_key: str | None,
    lock: threading.Lock,
    range_threshold: float = 0.5,
    verify_hash: bool = False,
    storage_options: dict[str, Any] | None = None,
    *,
    shared_file: Any = None,
    backend_arrays: list | None = None,
) -> xr.Dataset | None:
    """Build a Dataset from a group of structurally compatible arrays.

    Arrays are split into variables by name (``variable_key`` first, then
    the usual naming chain); the arrays of each variable are stacked along
    the outer dimensions chosen by :func:`_plan_outer`.
    """
    if not group:
        return None
    group = [
        a if isinstance(a, _Array) else _Array([((0,) * len(a.shape), a)], a.shape) for a in group
    ]
    backend_kw = {
        "file_path": file_path,
        "lock": lock,
        "range_threshold": range_threshold,
        "verify_hash": verify_hash,
        "storage_options": storage_options,
        "shared_file": shared_file,
        "backend_arrays": backend_arrays,
    }

    constant, _ = _partition_keys(_extract_meta_keys(group))
    inner_shape = group[0].shape
    np_dtype = _to_numpy_dtype(group[0].dtype)

    by_var: dict[str, list[_Array]] = defaultdict(list)
    for arr in group:
        by_var[resolve_variable_name(arr.obj_index, arr.meta, variable_key)].append(arr)

    data_vars: dict[str, xr.Variable] = {}
    coords: dict[str, xr.Variable] = dict(coord_vars)
    for var_name, arrs in by_var.items():
        inner_dims = _resolve_inner_dims(
            [a.first for a in arrs],
            inner_shape,
            user_dim_names=dim_names,
            coord_vars=coord_vars,
        )
        # Storage parameters never tell objects apart: they are not stacked on.
        identities = [a.identity_meta for a in arrs]
        plan = _plan_outer(identities)
        if plan is None:
            left_out = [obj for a in arrs[1:] for _, obj in a.parts]
            _no_hypercube(var_name, identities, file_path, left_out)
            arrs = arrs[:1]
            plan = _OuterPlan([], [()])
        attrs, _ = _partition_keys(_extract_meta_keys(arrs))
        if not plan.dims:
            backing = _backend_array(arrs[0], **backend_kw)
            data_vars[var_name] = xr.Variable(
                inner_dims, indexing.LazilyIndexedArray(backing), attrs
            )
            continue

        renames = {}
        taken = {*by_var, *inner_dims}
        for name, values in plan.dims:
            renames[name] = _free_dim_name(name, var_name, values, coords, taken)
            coords[renames[name]] = xr.Variable((renames[name],), _coord_array(values))
        outer_shape = tuple(len(values) for _, values in plan.dims)
        slots: list[Any] = [None] * math.prod(outer_shape)
        for arr, pos in zip(arrs, plan.positions):
            slots[int(np.ravel_multi_index(pos, outer_shape))] = _backend_array(arr, **backend_kw)
        stacked = StackedBackendArray(slots, outer_shape, inner_shape, np_dtype)
        outer_dims = tuple(renames[name] for name, _ in plan.dims)
        data_vars[var_name] = xr.Variable(
            outer_dims + inner_dims, indexing.LazilyIndexedArray(stacked), attrs
        )
        for key, (dims, vals) in plan.coords.items():
            on = tuple(renames[d] for d in dims)
            cname = _free_coord_name(key, var_name, on, vals, coords, by_var.keys())
            coords[cname] = xr.Variable(tuple(renames[d] for d in dims), vals)

    return xr.Dataset(data_vars, coords=coords, attrs=constant)


def _free_dim_name(
    name: str,
    var_name: str,
    values: list[Any],
    coords: Mapping[str, xr.Variable],
    taken: Set[str],
) -> str:
    """*name*, unless *taken* or another variable uses it with other values."""
    if name in taken:
        return f"{name}_{var_name}"
    existing = coords.get(name)
    if existing is None:
        return name
    if existing.dims == (name,) and list(existing.values) == list(_coord_array(values)):
        return name
    return f"{name}_{var_name}"


def _free_coord_name(
    key: str,
    var_name: str,
    dims: tuple[str, ...],
    vals: np.ndarray,
    coords: Mapping[str, xr.Variable],
    taken: Set[str],
) -> str:
    """*key*, unless *taken* or another coordinate uses it differently."""
    if key in taken:
        return f"{key}_{var_name}"
    existing = coords.get(key)
    if existing is None:
        return key
    if existing.dims == dims and np.array_equal(
        np.asarray(existing.values, dtype=object), np.asarray(vals, dtype=object)
    ):
        return key
    return f"{key}_{var_name}"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _consistent_hint_meta(
    objects: Sequence[ObjectInfo],
    ndim: int,
) -> Mapping[str, Any] | None:
    """Return a representative per-object meta if all hints agree, else ``None``.

    Inspects ``obj.per_object_meta`` (from ``meta.base[i]``) exclusively —
    not ``merged_meta``, which also folds in ``common_meta`` and would
    mis-classify a message-level ``_extra_["dim_names"]`` list as a
    per-object hint.

    Objects without a valid per-object ``dim_names`` hint are skipped.
    If every object with a hint supplies the *same* list, that object's
    ``per_object_meta`` is returned (its ``dim_names`` drives the resolver).
    If two objects supply *different* valid hints, a warning is logged
    and ``None`` is returned so the resolver falls through to
    ``_extra_["dim_names"]`` and the generic fallback.
    """
    seen: list[tuple[str, ...]] = []
    representative: Mapping[str, Any] | None = None
    for obj in objects:
        parsed = parse_per_object_dim_names(ndim, obj.per_object_meta)
        if parsed is None:
            continue
        parsed_tuple = tuple(parsed)
        if not seen:
            seen.append(parsed_tuple)
            representative = obj.per_object_meta
        elif parsed_tuple not in seen:
            seen.append(parsed_tuple)
    if len(seen) > 1:
        logger.warning(
            "group has inconsistent per-object dim_names hints %s; "
            "falling back to coord/_extra_/generic resolution",
            [list(t) for t in seen],
        )
        return None
    return representative


def _consistent_extra_hint(objects: Sequence[ObjectInfo]) -> Any:
    """Return a representative ``_extra_["dim_names"]`` if all agree, else ``None``.

    Each :class:`ObjectInfo.common_meta` carries the per-message
    ``_extra_`` dict.  When messages disagree on the hint, the resolver
    cannot safely apply any single value across the group, so the hint
    is discarded with a warning.
    """
    seen: list[Any] = []
    seen_hashable: set[Any] = set()
    for obj in objects:
        raw = obj.common_meta.get(EXTRA_DIM_NAMES_KEY)
        if raw is None:
            continue
        frozen = _make_hashable(raw)
        if frozen not in seen_hashable:
            seen_hashable.add(frozen)
            seen.append(raw)
    if len(seen) > 1:
        logger.warning(
            "group has inconsistent _extra_ %s hints across messages "
            "(%d distinct); ignoring this hint and falling back to coord "
            "matches, consistent per-object hints, or generic dim names",
            EXTRA_DIM_NAMES_KEY,
            len(seen),
        )
        return None
    return seen[0] if seen else None


def _resolve_inner_dims(
    objects: Sequence[ObjectInfo],
    inner_shape: tuple[int, ...],
    *,
    user_dim_names: Sequence[str] | None,
    coord_vars: Mapping[str, xr.Variable],
) -> tuple[str, ...]:
    """Resolve dimension names for a group of structurally compatible objects.

    Uses the same priority chain as :func:`TensogramDataStore.build_dataset`
    (via :func:`resolve_dims_for_axes`).  Per-object and message-level
    ``dim_names`` hints must agree across the group; disagreement triggers
    a warning and falls back to lower-priority sources.

    A final pass drops any hint name that would collide with an existing
    coord dim at a different size — those axes are renamed to
    ``obj_{i}_dim_{axis}`` to prevent ``xr.Dataset`` assembly from raising
    ``conflicting sizes for dimension ...``.  Within-group fallback
    collisions cannot occur because structurally compatible objects share
    their inner shape.
    """
    ndim = len(inner_shape)
    coord_dim_sizes = dim_sizes(coord_vars)
    per_object_meta = _consistent_hint_meta(objects, ndim)
    extra_hint = _consistent_extra_hint(objects)
    dims_with_provenance = resolve_dims_for_axes(
        inner_shape,
        user_dim_names=user_dim_names,
        coord_dim_sizes=coord_dim_sizes,
        per_object_meta=per_object_meta,
        extra_dim_names_hint=extra_hint,
        coord_axes=coord_axes(coord_vars),
    )

    representative_obj_index = objects[0].obj_index if objects else 0
    warned: set[str] = set()
    result: list[str] = []
    for axis, (dim_name, is_generic) in enumerate(dims_with_provenance):
        coord_size = coord_dim_sizes.get(dim_name)
        if coord_size is not None and coord_size != inner_shape[axis]:
            if not is_generic and dim_name not in warned:
                logger.warning(
                    "dim name %r at axis %d size %d conflicts with coord %r "
                    "size %d; renaming to obj_%d_dim_%d to keep the Dataset "
                    "openable (check user dim_names kwarg, _extra_, or "
                    "per-object hints)",
                    dim_name,
                    axis,
                    inner_shape[axis],
                    dim_name,
                    coord_size,
                    representative_obj_index,
                    axis,
                )
                warned.add(dim_name)
            result.append(f"obj_{representative_obj_index}_dim_{axis}")
        else:
            result.append(dim_name)
    return tuple(result)
