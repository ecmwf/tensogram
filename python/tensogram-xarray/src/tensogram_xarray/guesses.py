# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""The warning about axes that got a coordinate only because the lengths match."""

from __future__ import annotations

import sys
import warnings
from collections.abc import Iterable, Mapping, Sequence, Set
from dataclasses import dataclass
from typing import Any

from tensogram_xarray.mapping import dim_sizes

#: Packages whose frames stand between a user's call and the warning.
_LIBRARY_PACKAGES = frozenset({"tensogram_xarray", "xarray", "tensogram_earthkit", "earthkit"})

#: At most this many variables are listed by name.
_LISTED = 8


class DimensionGuessWarning(UserWarning):
    """An axis without a name was given a coordinate's dimension by its length alone.

    Nothing in the file or the call says that the axis is that dimension, so
    the pairing may be wrong.  State the names to silence the warning, or
    filter this category.
    """


def netcdf_dim_names(meta: Mapping[str, Any], ndim: int) -> tuple[str | None, ...]:
    """Per axis, the name of its NetCDF dimension (``netcdf._dims``), or ``None``.

    The NetCDF importer records them.  They name no dimension of the Dataset:
    they only tell whether a match by length is right.
    """
    netcdf = meta.get("netcdf")
    names = netcdf.get("_dims") if isinstance(netcdf, Mapping) else None
    if (
        isinstance(names, (list, tuple))
        and len(names) == ndim
        and all(isinstance(name, str) for name in names)
    ):
        return tuple(names)
    return (None,) * ndim


@dataclass
class _Field:
    """A variable with axes named by their length alone."""

    variable: str
    shape: tuple[int, ...]
    dims: tuple[str, ...]
    by_length: dict[int, str]
    #: :func:`netcdf_dim_names` of every object shown in the variable.
    netcdf: list[tuple[str | None, ...]]


class LengthGuesses:
    """The matches by length made while opening; those that are guesses get one warning.

    *coord_vars* are the coordinates of everything opened, and *coord_metas*
    holds for each the metadata of every object that is that coordinate: a
    repeated one counts for its names, though the Dataset shows the first.
    Whether a match is a guess depends on all variables, so it is settled by
    :meth:`warn`.
    """

    def __init__(
        self,
        coord_vars: Mapping[str, Any],
        coord_metas: Mapping[str, Sequence[Mapping[str, Any]]],
    ) -> None:
        self._coord_vars = coord_vars
        self._coord_metas = coord_metas
        self._sizes = dim_sizes(coord_vars)
        self._used: set[str] = set()  # coordinate dimensions some variable lies on
        self._fields: list[_Field] = []

    def add(
        self,
        variable: str,
        shape: tuple[int, ...],
        dims: Sequence[str],
        by_length: Mapping[int, str],
        metas: Iterable[Mapping[str, Any]],
    ) -> None:
        """Note a variable: its *dims*, and those of them given *by_length*.

        *metas* holds the metadata of every object shown in the variable.
        """
        self._used.update(d for d, n in zip(dims, shape) if self._sizes.get(d) == n)
        if by_length:
            netcdf = [netcdf_dim_names(meta, len(shape)) for meta in metas]
            self._fields.append(_Field(variable, shape, tuple(dims), dict(by_length), netcdf))

    def warn(self, file_path: str, opened: Iterable[Any], dropped: Set[str] = frozenset()) -> None:
        """Warn once, of all guesses whose variable is not in *dropped*.

        A filter may turn the warning into an error.  The opening then fails,
        so everything in *opened* is closed first.
        """
        # (axis, length, dimension, its coordinates, disagreement) -> variables,
        # as an ordered set
        found: dict[tuple[int, int, str, tuple[str, ...], str], dict[str, None]] = {}
        all_used = set(self._sizes) <= self._used
        for field in self._fields:
            if field.variable in dropped:
                continue
            by_lengths_alone = all_used and self._pairs_off(field)
            for axis, dim in field.by_length.items():
                coords = {n: v for n, v in self._coord_vars.items() if dim in v.dims}
                theirs = {
                    netcdf_dim_names(meta, v.ndim)[v.dims.index(dim)]
                    for name, v in coords.items()
                    for meta in self._coord_metas[name]
                } - {None}
                own = {names[axis] for names in field.netcdf}
                if theirs and len(own | theirs) == 1:
                    continue  # the same NetCDF dimension
                named = own - {None}
                disagreement = ""
                # Of the names that are there; warned of even where the lengths pair off.
                if theirs and named and len(named | theirs) > 1:
                    disagreement = (
                        f", although netcdf._dims names the axis {_listed(named)} "
                        f"and the coordinate's {_listed(theirs)}"
                    )
                elif by_lengths_alone:
                    continue
                key = (axis, field.shape[axis], dim, tuple(coords), disagreement)
                found.setdefault(key, {})[field.variable] = None
        if not found:
            return
        lines = []
        for (axis, length, dim, coords, disagreement), variables in found.items():
            listed = ", ".join(repr(v) for v in list(variables)[:_LISTED])
            if len(variables) > _LISTED:
                listed += f" and {len(variables) - _LISTED} more"
            noun = "coordinate" if len(coords) == 1 else "coordinates"
            lines.append(
                f"axis {axis} (length {length}) of {listed} taken as dimension {dim!r} "
                f"of {noun} {', '.join(map(repr, coords))}{disagreement}"
            )
        try:
            warnings.warn(
                f"{file_path}: dimension guessed from the length alone, as no name says it: "
                f"{'; '.join(lines)}. State the names, which also silences this warning: "
                "base[i]['dim_names'] or _extra_['dim_names'] in the file's metadata, or "
                "dim_names= when opening (which names the axes of every variable).",
                DimensionGuessWarning,
                stacklevel=_caller_stacklevel(),
            )
        except DimensionGuessWarning:
            for each in opened:
                each.close()
            raise

    def _pairs_off(self, field: _Field) -> bool:
        """True if the lengths leave one way only to lay the axes on the coordinates.

        There are two or more axes, all of different lengths, each on a
        coordinate dimension of its length, and no other coordinate dimension
        has the length of a matched one: a field on 1-d ``latitude`` and
        ``longitude``.  One axis never counts: points that have a coordinate
        (stations) need not be that coordinate's dimension.
        """
        lengths = list(self._sizes.values())
        return (
            len(field.shape) > 1
            and len(set(field.shape)) == len(field.shape)
            and all(self._sizes.get(d) == n for d, n in zip(field.dims, field.shape))
            and all(lengths.count(field.shape[axis]) == 1 for axis in field.by_length)
        )


def _listed(names: Set[str]) -> str:
    return ", ".join(sorted(map(repr, names)))


def _caller_stacklevel() -> int:
    """The ``stacklevel`` of the first frame outside :data:`_LIBRARY_PACKAGES`."""
    frame = sys._getframe(1)  # the function that warns: level 1
    level = 1
    while frame and frame.f_globals.get("__name__", "").partition(".")[0] in _LIBRARY_PACKAGES:
        frame = frame.f_back
        level += 1
    return level
