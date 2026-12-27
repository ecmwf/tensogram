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
from dataclasses import dataclass
from typing import Any

import numpy as np
import xarray as xr
from xarray.core import indexing

from tensogram_xarray.array import (
    StackedBackendArray,
    TensogramBackendArray,
    _all_values,
    _same_coordinate,
    _same_values,
)
from tensogram_xarray.chunks import (
    _Array,
    _backend_array,
    _join_chunks,
    _object_reader,
)
from tensogram_xarray.coords import coordinate_name, detect_coords, stored_path
from tensogram_xarray.guesses import LengthGuesses
from tensogram_xarray.mapping import (
    EXTRA_DIM_NAMES_KEY,
    STRUCTURAL_META_KEYS,
    bind_hint,
    coord_axes,
    coord_axis_names,
    data_object_names,
    data_variable_names,
    describe_objects,
    dim_sizes,
    parse_per_object_dim_names,
    resolve_dims_for_axes,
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

    Warns
    -----
    DimensionGuessWarning
        Once per call, when an axis that nothing names is given a
        coordinate's dimension because the lengths match.
    """
    datasets, guesses, _ = _open_datasets(
        path,
        dim_names=dim_names,
        variable_key=variable_key,
        range_threshold=range_threshold,
        verify_hash=verify_hash,
        storage_options=storage_options,
    )
    guesses.warn(path, datasets)
    return datasets


def _open_datasets(
    path: str,
    *,
    dim_names: Sequence[str] | None,
    variable_key: str | None,
    range_threshold: float,
    verify_hash: bool,
    storage_options: dict[str, Any] | None,
) -> tuple[list[xr.Dataset], LengthGuesses, dict[str, str]]:
    """:func:`open_datasets`, its matches by length for the caller to warn of, and
    the stored path of every data variable that has one, by its name."""
    file_index = scan_file(path, storage_options=storage_options)
    if not file_index.objects:
        return [], LengthGuesses({}, {}), {}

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

    shapes: dict[int, list[tuple[int, ...]]] = defaultdict(list)  # per message
    for a in arrays:
        shapes[a.first.msg_index].append(a.shape)
    # The first of the compared stays read, the others come and go.
    read = functools.lru_cache(maxsize=2)(
        lambda i: _all_values(_backend_array(arrays[i], **backend_kw))
    )
    compared_equal: set[int] = set()

    def same_values(first: int, other: int) -> bool:
        equal = _same_coordinate(read(first), read(other))
        if equal:
            compared_equal.update((first, other))
        return equal

    coord_indices, var_indices, coord_dim_map, dims_of, unshared = detect_coords(
        [a.meta for a in arrays],
        lambda i: coord_axis_names(
            arrays[i].shape,
            arrays[i].per_object_meta,
            arrays[i].common_meta.get(EXTRA_DIM_NAMES_KEY),
            shapes[arrays[i].first.msg_index],
            user_dim_names=dim_names,
            names=arrays[i].hinted_dims,
        ),
        variable_key,
        same_values=same_values,
        layout=lambda i: (
            arrays[i].shape,
            math.prod(arrays[i].shape) * _to_numpy_dtype(arrays[i].dtype).itemsize,
        ),
        file_path=path,
    )

    coord_vars: dict[str, xr.Variable] = {}
    coord_first: dict[str, int] = {}
    coord_values: dict[str, np.ndarray] = {}
    coord_metas: dict[str, list[dict[str, Any]]] = defaultdict(list)  # of all its copies
    for ci in coord_indices:
        arr = arrays[ci]
        name = coord_dim_map[ci]
        first = arr.parts[0][1]
        where = f"(msg_index={first.msg_index}, obj_index={first.obj_index})"
        dims = dims_of[ci]
        coord_metas[name].append(arr.per_object_meta)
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
            if {ci, coord_first[name]} <= compared_equal:
                continue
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
        coord_first[name] = ci
        coord_vars[name] = xr.Variable(
            dims,
            indexing.LazilyIndexedArray(_backend_array(arr, **backend_kw)),
            strip_structural_keys(arr.parts[0][1].per_object_meta),
        )

    guesses = LengthGuesses(coord_vars, coord_metas)

    # Group data arrays by structural compatibility.
    groups = _group_by_structure([arrays[i] for i in var_indices])

    # The variables of every group are settled before any outer dimension is
    # named, so that none takes the name of another variable or of its axes.
    data_arrays = [arrays[i] for i in var_indices]
    names = _array_names(
        data_arrays,
        variable_key,
        by_path={p for p, i in enumerate(var_indices) if i in unshared},
    )
    planned = [
        _plan_group(
            group,
            names,
            file_path=path,
            coord_vars=coord_vars,
            dim_names=dim_names,
        )
        for group in groups
    ]
    every_variable = [v for variables in planned for v in variables]
    _name_variables(
        every_variable,
        data_arrays,
        names,
        variable_key=variable_key,
        coord_vars=coord_vars,
        dim_names=dim_names,
        file_path=path,
    )
    # A name has one path (objects of one name at several take their paths).
    paths = {
        v.name: found
        for v in every_variable
        for a in v.arrays
        if (found := stored_path(a.meta)) is not None
    }
    for v in every_variable:
        shown = [a.per_object_meta for a in v.arrays]
        guesses.add(v.name, v.arrays[0].shape, v.inner_dims, v.by_length, shown)
    reserved = _reserved_names(every_variable, coord_vars)

    datasets: list[xr.Dataset] = []
    for group, variables in zip(groups, planned):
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
            variables=variables,
            reserved=reserved,
        )
        if ds is not None:
            datasets.append(ds)

    if not datasets:
        datasets = [xr.Dataset(coords=coord_vars, attrs={"source": path})]

    # A module-level function, not a closure: the Datasets must pickle.
    close = functools.partial(_release_shared_file, all_backend_arrays)
    for ds in datasets:
        ds.set_close(close)

    return datasets, guesses, paths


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


@dataclass
class _Variable:
    """A variable to be: the arrays shown, how they stack, and its inner dims."""

    name: str
    arrays: list[_Array]
    plan: _OuterPlan
    inner_dims: tuple[str, ...]
    by_length: dict[int, str]  # the inner axes named by their length alone


def _array_key(arr: _Array) -> tuple[int, int]:
    """What tells one logical array of a file from the others."""
    return (arr.first.msg_index, arr.obj_index)


def _array_names(
    arrays: Sequence[_Array], variable_key: str | None, by_path: Set[int] = frozenset()
) -> dict[tuple[int, int], str]:
    """:func:`data_object_names` of *arrays*, every data array of the file."""
    names = data_object_names([(a.obj_index, a.meta) for a in arrays], variable_key, by_path)
    return {_array_key(a): name for a, name in zip(arrays, names, strict=True)}


def _name_variables(
    variables: Sequence[_Variable],
    arrays: Sequence[_Array],
    names: Mapping[tuple[int, int], str],
    *,
    variable_key: str | None,
    coord_vars: Mapping[str, xr.Variable],
    dim_names: Sequence[str] | None,
    file_path: str,
) -> None:
    """Give the *variables* their names in the Dataset (:func:`data_variable_names`).

    *arrays* holds every data array of the file, in file order, and *names*
    their :func:`_array_names`.
    """
    objects: dict[str, list[tuple[int, int]]] = defaultdict(list)
    fields: set[str] = set()
    for arr in arrays:
        name = names[_array_key(arr)]
        objects[name].extend((o.msg_index, o.obj_index) for _, o in arr.parts)
        if coordinate_name(arr.meta, variable_key):
            fields.add(name)
    all_dims = set(dim_sizes(coord_vars)).union(
        dim_names or (), (dim for v in variables for dim in v.inner_dims)
    )
    shown = data_variable_names(
        objects,
        fields=fields,
        coord_names=coord_vars,
        dim_names=all_dims,
        file_path=file_path,
    )
    for variable in variables:
        variable.name = shown[variable.name]


def _plan_group(
    group: Sequence[_Array],
    names: Mapping[tuple[int, int], str],
    *,
    file_path: str,
    coord_vars: Mapping[str, xr.Variable],
    dim_names: Sequence[str] | None,
) -> list[_Variable]:
    """Split a group into variables, and settle each one's stacking and inner dims.

    The variables have their names in the file (*names*, of
    :func:`_array_names`), see :func:`_name_variables`.
    """
    by_var: dict[str, list[_Array]] = defaultdict(list)
    for arr in group:
        by_var[names[_array_key(arr)]].append(arr)

    variables = []
    for var_name, arrs in by_var.items():
        # Storage parameters never tell objects apart: they are not stacked on.
        identities = [a.identity_meta for a in arrs]
        plan = _plan_outer(identities)
        shown = arrs
        if plan is None:
            left_out = [obj for a in arrs[1:] for _, obj in a.parts]
            _no_hypercube(var_name, identities, file_path, left_out)
            shown = arrs[:1]
            plan = _OuterPlan([], [()])
        inner_dims, by_length = _resolve_inner_dims(
            var_name,
            arrs,
            stacked=bool(plan.dims),
            user_dim_names=dim_names,
            coord_vars=coord_vars,
            file_path=file_path,
        )
        variables.append(_Variable(var_name, shown, plan, inner_dims, by_length))
    return variables


def _reserved_names(
    variables: Sequence[_Variable], coord_vars: Mapping[str, xr.Variable]
) -> set[str]:
    """The names that no outer dimension, and no label on one, may take.

    Every variable's name and inner dimensions, and the dimensions of the
    coordinates.  A dimension coordinate (named like its dimension) is not
    reserved for itself: an outer dimension with its very labels is it.
    """
    names = {v.name for v in variables}
    names.update(dim for v in variables for dim in v.inner_dims)
    names.update(dim for name, var in coord_vars.items() for dim in var.dims if dim != name)
    return names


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
    variables: list[_Variable] | None = None,
    reserved: Set[str] | None = None,
) -> xr.Dataset | None:
    """Build a Dataset from a group of structurally compatible arrays.

    Arrays are split into variables by name (``variable_key`` first, then
    the usual naming chain); the arrays of each variable are stacked along
    the outer dimensions chosen by :func:`_plan_outer`.  *variables* and
    *reserved* come from :func:`_plan_group` and :func:`_reserved_names`
    over all groups of a file; without them the group stands alone.
    """
    if not group:
        return None
    group = [
        a if isinstance(a, _Array) else _Array([((0,) * len(a.shape), a)], a.shape) for a in group
    ]
    if variables is None:
        variables = _plan_group(
            group,
            _array_names(group, variable_key),
            file_path=file_path,
            coord_vars=coord_vars,
            dim_names=dim_names,
        )
    if reserved is None:
        reserved = _reserved_names(variables, coord_vars)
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

    data_vars: dict[str, xr.Variable] = {}
    coords: dict[str, xr.Variable] = dict(coord_vars)
    for variable in variables:
        var_name, arrs, plan = variable.name, variable.arrays, variable.plan
        inner_dims = variable.inner_dims
        attrs, _ = _partition_keys(_extract_meta_keys(arrs))
        if not plan.dims:
            backing = _backend_array(arrs[0], **backend_kw)
            data_vars[var_name] = xr.Variable(
                inner_dims, indexing.LazilyIndexedArray(backing), attrs
            )
            continue

        renames: dict[str, str] = {}
        keys = {name for name, _ in plan.dims}
        for name, values in plan.dims:
            # A name given to another axis of this variable is taken, whatever
            # its labels; so is another axis's own key, which keeps it.
            taken = reserved | set(renames.values()) | (keys - {name})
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
            # Nor may a label take the name that one of these axes was given.
            given = {new for old, new in renames.items() if new != old}
            cname = _free_coord_name(key, var_name, on, vals, coords, reserved | given)
            coords[cname] = xr.Variable(on, vals)

    return xr.Dataset(data_vars, coords=coords, attrs=constant)


def _free_dim_name(
    name: str,
    var_name: str,
    values: list[Any],
    coords: Mapping[str, xr.Variable],
    taken: Set[str],
) -> str:
    """*name*, with the variable's name appended until it is free.

    Free means not in *taken* and not labelling something else: a dimension
    that another variable is stacked along, or that a dimension coordinate
    labels, is shared when the labels are the same.
    """
    labels = list(_coord_array(values))
    while True:
        existing = coords.get(name)
        if name not in taken and (
            existing is None or (existing.dims == (name,) and list(existing.values) == labels)
        ):
            return name
        name = f"{name}_{var_name}"


def _free_coord_name(
    key: str,
    var_name: str,
    dims: tuple[str, ...],
    vals: np.ndarray,
    coords: Mapping[str, xr.Variable],
    taken: Set[str],
) -> str:
    """*key*, with the variable's name appended until it is free.

    Free means not in *taken*, and no coordinate of that name with other
    dimensions or values.
    """
    while True:
        existing = coords.get(key)
        if key not in taken and (
            existing is None
            or (
                existing.dims == dims
                and np.array_equal(
                    np.asarray(existing.values, dtype=object), np.asarray(vals, dtype=object)
                )
            )
        ):
            return key
        key = f"{key}_{var_name}"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve_inner_dims(
    var_name: str,
    arrays: Sequence[_Array],
    *,
    stacked: bool,
    user_dim_names: Sequence[str] | None,
    coord_vars: Mapping[str, xr.Variable],
    file_path: str,
) -> tuple[tuple[str, ...], dict[int, str]]:
    """Dimension names of the inner axes of one variable, and those by length.

    The hints that apply to each array (its own, else its message's) are
    settled first.  Arrays that are *stacked* must not name an axis
    differently (``ValueError``); one without a name for an axis takes the
    others'.  Else only the first array is shown: its hints name the axes,
    and where another disagrees, nothing does (a warning says so).

    The names then go through :func:`resolve_dims_for_axes`.  A final pass
    drops any name that would collide with an existing coord dim of another
    size — those axes are renamed to ``obj_{i}_dim_{axis}`` to prevent
    ``xr.Dataset`` assembly from raising ``conflicting sizes for
    dimension ...``.
    """
    inner_shape = arrays[0].shape
    coord_dim_sizes = dim_sizes(coord_vars)
    axes = coord_axes(coord_vars)

    by_hint: dict[tuple[str | None, ...], list[_Array]] = defaultdict(list)
    sources: set[str] = set()
    for arr in arrays:
        hints = arr.hinted_dims
        if any(hints):
            own = parse_per_object_dim_names(len(inner_shape), arr.per_object_meta)
            sources.add("per-object" if own is not None else "_extra_")
        bound = tuple(
            None if hint is None else bind_hint(hint, size, coord_dim_sizes, axes)
            for hint, size in zip(hints, inner_shape)
        )
        by_hint[bound].append(arr)

    found = [{hints[axis] for hints in by_hint} - {None} for axis in range(len(inner_shape))]
    agreed = [min(names) if names else None for names in found]
    disagreeing = {axis for axis, names in enumerate(found) if len(names) > 1}
    if len(by_hint) > 1:  # one name for two different axes is a disagreement too
        disagreeing |= {
            axis for axis, name in enumerate(agreed) if name is not None and agreed.count(name) > 1
        }

    if user_dim_names is None and disagreeing:
        listed = "; ".join(
            f"{hints} in "
            + describe_objects((o.msg_index, o.obj_index) for a in same for _, o in a.parts)
            for hints, same in by_hint.items()
        )
        if stacked:
            msg = (
                f"variable {var_name!r}: its objects name their dimensions differently "
                f"({listed}) in {file_path}, so they cannot be stacked; "
                "open one message with message_index="
            )
            raise ValueError(msg)
        logger.warning(
            "group has inconsistent %s dim_names hints for variable %r (%s); "
            "using generic names for those axes",
            " and ".join(sorted(sources, reverse=True)),
            var_name,
            listed,
        )

    if not stacked:  # only the first array is shown: nothing else names its axes
        agreed = list(next(iter(by_hint)))
    by_length: dict[int, str] = {}
    dims_with_provenance = resolve_dims_for_axes(
        inner_shape,
        user_dim_names=user_dim_names,
        coord_dim_sizes=coord_dim_sizes,
        per_object_meta=None,
        extra_dim_names_hint=None,
        coord_axes=axes,
        bound_hints=agreed,
        by_length=by_length,
    )
    if user_dim_names is None:
        for axis in disagreeing:
            dims_with_provenance[axis] = (f"dim_{axis}", True)
            by_length.pop(axis, None)

    representative_obj_index = arrays[0].obj_index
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
    return tuple(result), by_length
