# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""Dimension and variable naming for the xarray backend.

Handles the ``dim_names`` and ``variable_key`` parameters that let callers
control how tensogram data maps to xarray dimensions and variable names,
including the per-object ``base[i]["dim_names"]`` opt-in convention.
"""

from __future__ import annotations

import logging
from collections.abc import Container, Iterable, Mapping, Sequence
from typing import Any

from tensogram_xarray.coords import (
    CANONICAL_DIM,
    INTERNAL_KEY_PREFIX,
    _resolve_dotted,
    names_every_axis,
    path_name,
    stored_path,
    usable_variable_key,
)

logger = logging.getLogger(__name__)

PER_OBJECT_DIM_NAMES_KEY = "dim_names"
EXTRA_DIM_NAMES_KEY = "dim_names"

# Metadata keys that encode xarray structure rather than user attributes.
# These are read by the backend to shape the Dataset but must not leak into
# :attr:`xarray.Variable.attrs` or participate in the :mod:`merge` path's
# hypercube grouping (otherwise hint-like keys could become outer dims).
#: Per-object ``base[i]["chunk_offset"]``: the object is the block of a larger
#: array that starts at this offset (one integer per axis).  Objects whose
#: other metadata is equal are joined into that array by ``open_datasets``.
CHUNK_OFFSET_KEY = "chunk_offset"

STRUCTURAL_META_KEYS: frozenset[str] = frozenset({PER_OBJECT_DIM_NAMES_KEY, CHUNK_OFFSET_KEY})


def strip_structural_keys(meta: Mapping[str, Any]) -> dict[str, Any]:
    """*meta* without :data:`STRUCTURAL_META_KEYS` and the internal keys."""
    return {
        k: v
        for k, v in meta.items()
        if k not in STRUCTURAL_META_KEYS and not k.startswith(INTERNAL_KEY_PREFIX)
    }


def resolve_dim_names(
    ndim: int,
    user_dim_names: Sequence[str] | None,
) -> list[str]:
    """Return dimension names for a tensor with *ndim* axes.

    If *user_dim_names* is provided, it must have exactly *ndim* entries.
    Otherwise generic ``dim_0``, ``dim_1``, ... names are generated.
    """
    if user_dim_names is not None:
        names = list(user_dim_names)
        if len(names) != ndim:
            msg = (
                f"dim_names has {len(names)} entries but tensor has {ndim} "
                f"dimensions. Provide exactly {ndim} names."
            )
            raise ValueError(msg)
        return names
    return [f"dim_{i}" for i in range(ndim)]


def _looks_like_string_sequence(raw: Any) -> bool:
    """True if *raw* is a list/tuple/sequence of items, excluding ``str``/``bytes``."""
    if isinstance(raw, (str, bytes, bytearray)):
        return False
    return isinstance(raw, Sequence)


def parse_per_object_dim_names(
    ndim: int,
    obj_meta: Mapping[str, Any] | None,
) -> list[str] | None:
    """Return validated per-object dim names or ``None`` when absent/malformed.

    The per-object hint lives at ``base[i]["dim_names"]`` and must be a
    sequence (but not ``str``) of exactly *ndim* non-empty distinct strings.
    Any deviation yields ``None`` (logged at DEBUG), so malformed hints
    silently fall through the priority chain rather than crashing or
    corrupting dim assignment.
    """
    if not obj_meta:
        return None
    raw = obj_meta.get(PER_OBJECT_DIM_NAMES_KEY)
    if raw is None:
        return None
    if not _looks_like_string_sequence(raw):
        logger.debug(
            "per-object %s hint is not a list/sequence (got %s); ignoring",
            PER_OBJECT_DIM_NAMES_KEY,
            type(raw).__name__,
        )
        return None
    names = list(raw)
    if len(names) != ndim:
        logger.debug(
            "per-object %s hint has %d entries but ndim=%d; ignoring",
            PER_OBJECT_DIM_NAMES_KEY,
            len(names),
            ndim,
        )
        return None
    if not all(isinstance(n, str) and n for n in names):
        logger.debug(
            "per-object %s hint contains non-string or empty entries; ignoring",
            PER_OBJECT_DIM_NAMES_KEY,
        )
        return None
    if len(set(names)) != ndim:
        logger.debug(
            "per-object %s hint contains duplicate entries %r; ignoring",
            PER_OBJECT_DIM_NAMES_KEY,
            names,
        )
        return None
    return names


def parse_extra_dim_names_hint(
    ndim: int,
    raw: Any,
) -> list[str] | dict[int, str]:
    """Return parsed ``_extra_["dim_names"]`` hint.

    Accepts two legacy formats:

    * list (preferred) — axis-ordered names, length must equal *ndim*
    * dict — size-to-name mapping (string keys coerced to int)

    Invalid hints yield an empty dict so callers can iterate uniformly.
    """
    if raw is None:
        return {}
    if isinstance(raw, list):
        try:
            names = [str(n) for n in raw]
        except (TypeError, ValueError):
            return {}
        if len(names) == ndim:
            return names
        return {}
    if isinstance(raw, dict):
        try:
            return {int(k): str(v) for k, v in raw.items()}
        except (TypeError, ValueError):
            return {}
    return {}


def hinted_dim_names(
    shape: tuple[int, ...],
    per_object_meta: Mapping[str, Any] | None,
    extra_dim_names_hint: Any,
) -> tuple[str | None, ...]:
    """Per axis, the name a hint gives it, or ``None``.

    The object's own ``base[i]["dim_names"]`` wins over the message's
    ``_extra_["dim_names"]``.
    """
    own = parse_per_object_dim_names(len(shape), per_object_meta)
    if own is not None:
        return tuple(own)
    extra = parse_extra_dim_names_hint(len(shape), extra_dim_names_hint)
    if isinstance(extra, list):
        return tuple(extra)
    return tuple(extra.get(size) for size in shape)


def bind_hint(
    hint: str,
    axis_size: int,
    coord_dim_sizes: Mapping[str, int],
    coord_axes: Mapping[str, str],
) -> str:
    """The dimension that a hinted name stands for.

    A hint may name a 1-d coordinate (``lat``, or ``latitude`` for one that
    lies along ``point``): *coord_axes* maps each to its dimension, which is
    meant when it has the size of the axis.  Else the hint is the dimension.
    """
    dim = coord_axes.get(CANONICAL_DIM.get(hint.lower(), hint))
    return dim if dim and coord_dim_sizes.get(dim) == axis_size else hint


def resolve_dims_for_axes(
    shape: tuple[int, ...],
    *,
    user_dim_names: Sequence[str] | None,
    coord_dim_sizes: Mapping[str, int],
    per_object_meta: Mapping[str, Any] | None,
    extra_dim_names_hint: Any,
    coord_axes: Mapping[str, str] | None = None,
    bound_hints: Sequence[str | None] | None = None,
    by_length: dict[int, str] | None = None,
) -> list[tuple[str, bool]]:
    """Return ``(name, is_generic_fallback)`` per axis using the full priority chain.

    Priority (highest to lowest):

    1. ``user_dim_names`` — explicit caller kwarg.
    2. Per-object ``base[i]["dim_names"]`` — validated by
       :func:`parse_per_object_dim_names`.
    3. ``_extra_["dim_names"]`` — list or size-to-name dict, parsed by
       :func:`parse_extra_dim_names_hint`.
    4. Coord size-match — an existing coord dim whose size equals the axis size.
    5. Generic ``dim_{axis}`` fallback — flagged ``is_generic_fallback=True``
       so the caller can disambiguate on collision.

    A hint may name a coordinate instead of its dimension (see
    :func:`bind_hint`).  *bound_hints*, one per axis, replaces steps 2 and 3
    when the caller has settled them over several objects: it names
    dimensions already, and is not bound again (a dimension may itself be an
    alias of another coordinate).

    *by_length*, when given, receives the dimension of every axis that step 4
    named.

    Only axes from step 5 are flagged generic; all earlier sources count as
    user-visible hints and are never auto-renamed.  A hinted-name collision
    is surfaced separately by the caller's disambiguation pass.
    """
    ndim = len(shape)

    if user_dim_names is not None:
        return [(name, False) for name in resolve_dim_names(ndim, user_dim_names)]

    if bound_hints is None:
        bound_hints = [
            None if hint is None else bind_hint(hint, size, coord_dim_sizes, coord_axes or {})
            for hint, size in zip(
                hinted_dim_names(shape, per_object_meta, extra_dim_names_hint), shape
            )
        ]

    dims: list[tuple[str, bool]] = []
    used: set[str] = set()
    for axis, (axis_size, hint) in enumerate(zip(shape, bound_hints)):
        name: str | None = None
        if hint is not None and hint not in used:
            name = hint
        if name is None:
            name = next(
                (c for c, size in coord_dim_sizes.items() if size == axis_size and c not in used),
                None,
            )
            if name is not None and by_length is not None:
                by_length[axis] = name
        if name is None:
            dims.append((f"dim_{axis}", True))
            continue
        dims.append((name, False))
        used.add(name)
    return dims


def coord_axis_names(
    shape: tuple[int, ...],
    obj_meta: Mapping[str, Any] | None,
    extra_dim_names_hint: Any,
    shapes: Sequence[tuple[int, ...]],
    *,
    user_dim_names: Sequence[str] | None,
    names: tuple[str | None, ...] | None = None,
) -> tuple[str | None, ...]:
    """Per axis of an object with a coordinate name, the dimension it names.

    The object's own ``dim_names`` hint wins, so coordinates of
    unstructured points (``latitude`` and ``longitude`` both along
    ``point``) share one dimension.  Else the message's
    ``_extra_["dim_names"]`` applies; its list form names axes by position,
    so only when all the objects of that rank in the object's message
    (*shapes* holds every object's) have one shape.  When those leave one of
    several axes unnamed, *user_dim_names* (the ``dim_names`` argument) names
    them all, if it has one name per axis.  *names*, one per axis, are the
    hinted names when the caller has them from all blocks of the object.
    """
    ndim = len(shape)
    if names is None:
        names = hinted_dim_names(shape, obj_meta, extra_dim_names_hint)
    by_position = parse_per_object_dim_names(ndim, obj_meta) is None and isinstance(
        extra_dim_names_hint, list
    )
    if by_position and any(other != shape for other in shapes if len(other) == ndim):
        names = (None,) * ndim
    if (
        ndim > 1
        and not names_every_axis(names)
        and user_dim_names is not None
        and len(user_dim_names) == ndim
    ):
        return tuple(user_dim_names)
    return names


def data_variable_names(
    objects: Mapping[str, Iterable[tuple[int, int]]],
    *,
    fields: Container[str],
    coord_names: Container[str],
    dim_names: Container[str],
    file_path: str,
    as_is: Container[str] = (),
) -> dict[str, str]:
    """The name in the Dataset of every data variable, by its name in the file.

    *objects* holds, per name in the file, the ``(msg_index, obj_index)`` of
    its objects.  A Dataset holds one variable per name, so a name that a
    coordinate has (a 2-d ``pressure`` field beside the 1-d ``pressure``) is
    not free.  Nor, for one of the *fields* (objects with a coordinate name
    that are data), is the name of a dimension: xarray would make it a
    coordinate.  Such a variable gets ``_field`` appended until no coordinate,
    dimension or variable has the name, and a warning says which objects it
    is.  All others keep their name, as do those in *as_is*.
    """
    shown: dict[str, str] = {}
    taken = set(objects)
    for name, found in objects.items():
        if name in as_is:
            shown[name] = name
            continue
        if name in coord_names:
            holder = "a coordinate"
        elif name in fields and name in dim_names:
            holder = "a dimension"
        else:
            shown[name] = name
            continue
        free = f"{name}_field"
        while free in taken or free in coord_names or free in dim_names:
            free += "_field"
        taken.add(free)
        shown[name] = free
        logger.warning(
            "variable %r: %s has this name, so this one is %r (%s in %s)",
            name,
            holder,
            free,
            describe_objects(found),
            file_path,
        )
    return shown


def coord_axes(coord_vars: Mapping[str, Any]) -> dict[str, str]:
    """The dimension of every 1-d coordinate in *coord_vars* (xarray Variables)."""
    return {name: var.dims[0] for name, var in coord_vars.items() if var.ndim == 1}


def describe_objects(objects: Iterable[tuple[int, int]]) -> str:
    """Name ``(msg_index, obj_index)`` pairs in compact ranges.

    Such as ``"message 3, objects 0-41; messages 4-9, object 0"``.
    """
    by_message: dict[int, set[int]] = {}
    for msg_index, obj_index in objects:
        by_message.setdefault(msg_index, set()).add(obj_index)

    # Consecutive messages that leave out the same objects are named together.
    runs: list[tuple[list[int], str]] = []
    for msg_index in sorted(by_message):
        named = _counted("object", by_message[msg_index])
        if runs and runs[-1][1] == named and runs[-1][0][-1] == msg_index - 1:
            runs[-1][0].append(msg_index)
        else:
            runs.append(([msg_index], named))
    return "; ".join(f"{_counted('message', messages)}, {named}" for messages, named in runs)


def _counted(noun: str, indices: Iterable[int]) -> str:
    """``"object 3"``, or ``"objects 0-2, 5"``."""
    ranges: list[list[int]] = []
    for index in sorted(indices):
        if ranges and ranges[-1][1] == index - 1:
            ranges[-1][1] = index
        else:
            ranges.append([index, index])
    text = ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in ranges)
    plural = "s" if len(ranges) > 1 or ranges[0][0] != ranges[0][1] else ""
    return f"{noun}{plural} {text}"


def dim_sizes(variables: Mapping[str, Any]) -> dict[str, int]:
    """Map every dimension used by *variables* (xarray Variables) to its size."""
    sizes: dict[str, int] = {}
    for var in variables.values():
        sizes.update(zip(var.dims, var.shape))
    return sizes


# Dotted-path metadata keys to try for variable naming, in priority order.
# Must match the priority chain in tensogram-zarr's mapping.py.
_VARIABLE_NAME_KEYS = [
    "name",
    "mars.param",
    "param",
    "mars.shortName",
    "shortName",
]


def resolve_variable_name(
    obj_index: int,
    per_object_meta: dict[str, Any],
    variable_key: str | None,
) -> str:
    """Determine the xarray variable name for a data object.

    If *variable_key* is given (e.g. ``"mars.param"``), the value at that
    dotted path in the per-object metadata is used.  Otherwise the function
    tries ``_VARIABLE_NAME_KEYS`` in priority order, then the last part of the
    stored path (:func:`~tensogram_xarray.coords.path_name`), then falls back
    to a generic ``"object_<index>"`` name.

    The priority chain of metadata keys matches ``tensogram-zarr``'s
    ``resolve_variable_name``.  A file that the Zarr store wrote is read there
    by its paths, which here name only what the keys do not.
    """
    source = per_object_meta or {}

    # Try explicit key first, then the standard priority chain.
    explicit = usable_variable_key(variable_key)
    keys_to_try = [explicit] if explicit else []
    keys_to_try.extend(_VARIABLE_NAME_KEYS)

    for key in keys_to_try:
        val = _resolve_dotted(source, key)
        if val is not None:
            return str(val)

    name = path_name(source)
    return f"object_{obj_index}" if name is None else name


def data_object_names(
    objects: Sequence[tuple[int, dict[str, Any]]],
    variable_key: str | None,
    by_path: Container[int] = (),
) -> list[str]:
    """The name of each data object, given as ``(obj_index, metadata)``.

    That of :func:`resolve_variable_name`, but where objects of one name have
    different stored paths, one variable would hold only one of them: each
    takes its path instead, with ``_`` for ``/``, and ``_field`` appended
    while another object has that name.  So do the objects at the positions
    *by_path* (the ``unshared`` of :func:`~tensogram_xarray.coords.detect_coords`),
    unless *variable_key* names them.
    """
    names = [resolve_variable_name(i, meta, variable_key) for i, meta in objects]
    paths = [stored_path(meta) for _, meta in objects]

    paths_of: dict[str, set[str]] = {}
    for name, path in zip(names, paths):
        if path is not None:
            paths_of.setdefault(name, set()).add(path)
    shared = {name for name, found in paths_of.items() if len(found) > 1}

    key = usable_variable_key(variable_key)
    takes_path = [
        path is not None
        and (
            name in shared
            or (position in by_path and (key is None or _resolve_dotted(meta, key) is None))
        )
        for position, (name, path, (_, meta)) in enumerate(zip(names, paths, objects))
    ]
    taken = {name for name, takes in zip(names, takes_path) if not takes}
    given: dict[tuple[str, str], str] = {}
    for position, (name, path) in enumerate(zip(names, paths)):
        if not takes_path[position]:
            continue
        if (name, path) not in given:
            free = path.replace("/", "_")
            while free in taken:
                free += "_field"
            taken.add(free)
            given[name, path] = free
        names[position] = given[name, path]
    return names
