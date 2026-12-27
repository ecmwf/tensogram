# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""Which data objects are coordinates.

When a data object's per-object metadata contains a ``name`` or ``param`` key
whose value matches a known coordinate name (case-insensitive), that object is
a coordinate array rather than a data variable, unless it has several
dimensions and not all of them have a name: then it is a field, and a data
variable.  Nor are objects of one coordinate name a coordinate when they have
different stored paths and different values or shapes, as those of Zarr groups
on their own grids: one coordinate would label the others' data wrongly.  Above
:data:`MAX_COMPARED_BYTES` their values are not compared, and they are taken to
differ.
:func:`detect_coords` is the one place that decides.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Any

logger = logging.getLogger(__name__)

# Known coordinate names (all lower-case for case-insensitive matching).
KNOWN_COORD_NAMES: frozenset[str] = frozenset(
    {
        "lat",
        "latitude",
        "lon",
        "longitude",
        "x",
        "y",
        "time",
        "level",
        "pressure",
        "height",
        "depth",
        "frequency",
        "step",
    }
)

# Canonical name mapping: aliases -> preferred dimension name.
CANONICAL_DIM: dict[str, str] = {
    "lat": "latitude",
    "latitude": "latitude",
    "lon": "longitude",
    "longitude": "longitude",
    "x": "x",
    "y": "y",
    "time": "time",
    "level": "level",
    "pressure": "pressure",
    "height": "height",
    "depth": "depth",
    "frequency": "frequency",
    "step": "step",
}


# Module-level assertion: every known name must have a canonical mapping.
_canonical_keys = frozenset(CANONICAL_DIM.keys())
assert _canonical_keys == KNOWN_COORD_NAMES, (
    f"KNOWN_COORD_NAMES and CANONICAL_DIM keys are out of sync: "
    f"missing from CANONICAL_DIM: {KNOWN_COORD_NAMES - _canonical_keys}, "
    f"extra in CANONICAL_DIM: {_canonical_keys - KNOWN_COORD_NAMES}"
)


#: The key of ``base[i]`` under which the Zarr store of ``tensogram-zarr``
#: writes the path of an array, such as ``obs/temperature``.  It is not user
#: metadata: no attribute, nothing to stack objects on, no ``variable_key``.
STORED_PATH_KEY = "_tensogram_path"

#: The most bytes of values that are read to compare the coordinates of one
#: name between stored paths, together: each is read whole, also in part.
MAX_COMPARED_BYTES = 256 * 1024 * 1024


def stored_path(meta: dict[str, Any]) -> str | None:
    """The stored path of an object, or ``None`` when it has none.

    A path is text of names separated by ``/``, none of them empty, ``.`` or
    ``..``, and no backslash, as the Zarr store reads it.
    """
    path = meta.get(STORED_PATH_KEY)
    if not isinstance(path, str) or "\\" in path:
        return None
    return path if all(part not in ("", ".", "..") for part in path.split("/")) else None


def path_name(meta: dict[str, Any]) -> str | None:
    """The last part of the stored path: the name of an object nothing else names."""
    path = stored_path(meta)
    return None if path is None else path.rsplit("/", 1)[-1]


def usable_variable_key(variable_key: str | None) -> str | None:
    """*variable_key*, or ``None`` when it is empty or :data:`STORED_PATH_KEY`."""
    if not variable_key or variable_key == STORED_PATH_KEY:
        return None
    return variable_key


def _resolve_dotted(meta: dict[str, Any], dotted_key: str) -> Any:
    """Resolve a dotted key path like ``mars.param`` in a nested dict."""
    parts = dotted_key.split(".")
    current: Any = meta
    for part in parts:
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _get_object_name(meta: dict[str, Any], variable_key: str | None) -> str | None:
    """Extract the name/param identifier from per-object metadata.

    Checks ``name``, ``param``, and nested ``mars.param`` in that order.  An
    object with none of these goes by :func:`path_name`, unless a
    ``shortName`` or *variable_key* names its variable.
    """
    if "name" in meta:
        return str(meta["name"])
    if "param" in meta:
        return str(meta["param"])
    mars = meta.get("mars")
    if isinstance(mars, dict) and "param" in mars:
        return str(mars["param"])
    others = ("mars.shortName", "shortName", usable_variable_key(variable_key))
    if any(key and _resolve_dotted(meta, key) is not None for key in others):
        return None
    return path_name(meta)


def coordinate_name(meta: dict[str, Any], variable_key: str | None = None) -> str | None:
    """The canonical coordinate name an object goes by, or ``None``."""
    name = _get_object_name(meta, variable_key)
    return None if name is None else CANONICAL_DIM.get(name.lower())


def names_every_axis(names: Sequence[str | None]) -> bool:
    """Whether *names*, one per axis, give every axis a name of its own."""
    return None not in names and len(set(names)) == len(names)


def detect_coords(
    object_metas: Sequence[dict[str, Any]],
    axis_names: Callable[[int], tuple[str | None, ...]],
    variable_key: str | None = None,
    *,
    same_values: Callable[[int, int], bool] | None = None,
    layout: Callable[[int], tuple[tuple[int, ...], int]] | None = None,
    file_path: str = "",
) -> tuple[list[int], list[int], dict[int, str], dict[int, tuple[str, ...]], set[int]]:
    """Partition data objects into coordinates and variables.

    Parameters
    ----------
    object_metas
        Per-object metadata dicts (one per data object in the message).
    axis_names
        For the object at an index, the name each of its axes has, or
        ``None``; its length is the object's rank.  Asked only about objects
        with a coordinate name.
    variable_key
        The ``variable_key`` argument.  It does not classify, but an object it
        names does not go by its stored path.
    same_values
        Whether the objects at two indices, of one shape, hold the same values.
    layout
        The shape and the bytes of values of the object at an index.  It and
        *same_values* are asked only where coordinates of one name have
        different stored paths; without them they are not compared.
    file_path
        The file, for the warning.

    Returns
    -------
    coord_indices
        Indices of objects identified as coordinates.
    var_indices
        Indices of objects identified as data variables.
    coord_dim_names
        Mapping from coord object index to canonical coordinate name.
    coord_dims
        Mapping from coord object index to the dimensions it lies along: the
        names of its axes, or for a 1-d coordinate without one its own name.
    unshared
        The indices, among *var_indices*, of the objects with a coordinate
        name that are data because the objects of that name differ between
        their stored paths.  Each goes by its path.
    """
    coord_indices: list[int] = []
    var_indices: list[int] = []
    coord_dim_names: dict[int, str] = {}
    coord_dims: dict[int, tuple[str, ...]] = {}

    for i, meta in enumerate(object_metas):
        name = coordinate_name(meta, variable_key)
        if name is not None:
            names = axis_names(i)
            if names_every_axis(names):
                coord_dims[i] = names
            elif len(names) == 1:
                coord_dims[i] = (name,)
            else:  # a field: several axes cannot all lie along its own name
                name = None
        if name is None:
            var_indices.append(i)
        else:
            coord_indices.append(i)
            coord_dim_names[i] = name

    unshared: set[int] = set()
    if same_values is not None and layout is not None:
        at_paths: dict[str, list[int]] = {}
        for i in coord_indices:
            if stored_path(object_metas[i]) is not None:
                at_paths.setdefault(coord_dim_names[i], []).append(i)
        for name, found in at_paths.items():
            paths = dict.fromkeys(stored_path(object_metas[i]) for i in found)
            if len(paths) < 2:
                continue
            # Cheapest first: the shapes, then the size, then the values.
            shapes, sizes = zip(*(layout(i) for i in found))
            if len(set(shapes)) > 1:
                why = "have other shapes"
            elif sum(sizes) > MAX_COMPARED_BYTES:
                why = (
                    f"are too large to compare ({sum(sizes)} bytes, more than "
                    f"{MAX_COMPARED_BYTES}) and are taken to differ"
                )
            elif all(same_values(found[0], i) for i in found[1:]):
                continue
            else:
                why = "have other values"
            unshared.update(found)
            logger.warning(
                "coordinate %r: %s in %s %s, so none of them is a "
                "coordinate: each is a data variable named by its path, without labels. "
                "For the labels, open each group with tensogram-zarr: "
                "xarray.open_zarr(tensogram_zarr.TensogramStore(file, message_index=...), "
                "group=..., consolidated=False)",
                name,
                ", ".join(paths),
                file_path,
                why,
            )
    if unshared:
        coord_indices = [i for i in coord_indices if i not in unshared]
        var_indices = sorted([*var_indices, *unshared])
        for i in unshared:
            del coord_dim_names[i], coord_dims[i]

    return coord_indices, var_indices, coord_dim_names, coord_dims, unshared
