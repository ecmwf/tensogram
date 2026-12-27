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
variable.  :func:`detect_coords` is the one place that decides.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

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


def _get_object_name(meta: dict[str, Any]) -> str | None:
    """Extract the name/param identifier from per-object metadata.

    Checks ``name``, ``param``, and nested ``mars.param`` in that order.
    """
    if "name" in meta:
        return str(meta["name"])
    if "param" in meta:
        return str(meta["param"])
    mars = meta.get("mars")
    if isinstance(mars, dict) and "param" in mars:
        return str(mars["param"])
    return None


def coordinate_name(meta: dict[str, Any]) -> str | None:
    """The canonical coordinate name an object goes by, or ``None``."""
    name = _get_object_name(meta)
    return None if name is None else CANONICAL_DIM.get(name.lower())


def names_every_axis(names: Sequence[str | None]) -> bool:
    """Whether *names*, one per axis, give every axis a name of its own."""
    return None not in names and len(set(names)) == len(names)


def detect_coords(
    object_metas: Sequence[dict[str, Any]],
    axis_names: Callable[[int], tuple[str | None, ...]],
) -> tuple[list[int], list[int], dict[int, str], dict[int, tuple[str, ...]]]:
    """Partition data objects into coordinates and variables.

    Parameters
    ----------
    object_metas
        Per-object metadata dicts (one per data object in the message).
    axis_names
        For the object at an index, the name each of its axes has, or
        ``None``; its length is the object's rank.  Asked only about objects
        with a coordinate name.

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
    """
    coord_indices: list[int] = []
    var_indices: list[int] = []
    coord_dim_names: dict[int, str] = {}
    coord_dims: dict[int, tuple[str, ...]] = {}

    for i, meta in enumerate(object_metas):
        name = coordinate_name(meta)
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

    return coord_indices, var_indices, coord_dim_names, coord_dims
