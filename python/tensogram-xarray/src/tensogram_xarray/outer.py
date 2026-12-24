# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""Outer dimensions: how the objects of one variable are stacked.

:func:`_plan_outer` chooses, from the metadata keys that vary between the
objects of one variable, the dimensions along which they form a complete
hypercube.
"""

from __future__ import annotations

import itertools
import logging
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from tensogram_xarray.mapping import describe_objects
from tensogram_xarray.scanner import ObjectInfo

logger = logging.getLogger(__name__)


def _make_hashable(val: Any) -> Any:
    """Convert a value to a hashable form for set operations."""
    if isinstance(val, dict):
        return tuple(sorted((k, _make_hashable(v)) for k, v in val.items()))
    if isinstance(val, list):
        return tuple(_make_hashable(v) for v in val)
    return val


def _unique_values(values: list[Any]) -> list[Any]:
    """Return unique values preserving order, handling unhashable types."""
    seen: set[Any] = set()
    result: list[Any] = []
    for v in values:
        h = _make_hashable(v)
        if h not in seen:
            seen.add(h)
            result.append(v)
    return result


@dataclass
class _OuterPlan:
    """How the arrays of one variable are laid out along outer dimensions."""

    dims: list[tuple[str, list[Any]]]  # (name, coordinate values), slowest first
    positions: list[tuple[int, ...]]  # per array, its index on each outer dim
    coords: dict[str, tuple[tuple[str, ...], np.ndarray]] = field(default_factory=dict)


def _plan_outer(flats: Sequence[Mapping[str, Any]]) -> _OuterPlan | None:
    """Choose outer dimensions for the arrays of one variable.

    Varying keys that partition the arrays the same way (``coverage``,
    ``mars.step`` and ``time_values`` all change together) are one
    candidate dimension.  Candidates whose values are unique per array, or
    that only number the combinations of other candidates (a running
    ``coverage`` index), are labels, not axes, and are used only when
    nothing else works.  The
    smallest set of candidates whose value combinations each hold exactly
    one array becomes the outer dimensions, slowest-varying (in file order)
    first.  Every other varying key becomes a non-index coordinate: on one
    outer dimension when it is a function of it, else on all of them.
    ``None`` when no set forms a complete hypercube (see
    :func:`_no_hypercube`).
    """
    n = len(flats)
    if n == 1:
        return _OuterPlan([], [()])

    keys = sorted({k for f in flats for k in f})
    values = {k: [f.get(k) for f in flats] for k in keys}
    sigs: dict[str, tuple[int, ...]] = {}
    for k in keys:
        sig = _signature(values[k])
        if max(sig) > 0:
            sigs[k] = sig

    classes: dict[tuple[int, ...], list[str]] = defaultdict(list)
    for k, sig in sigs.items():
        classes[sig].append(k)

    def card(sig: tuple[int, ...]) -> int:
        return max(sig) + 1

    def changes(sig: tuple[int, ...]) -> int:
        return sum(a != b for a, b in zip(sig, sig[1:]))

    candidates = sorted(classes, key=lambda s: (changes(s), card(s)))
    composite = {s for s in classes if _is_composite(s, classes)}
    chosen = _complete_combo(
        [s for s in candidates if card(s) < n and s not in composite], n, card
    )
    if chosen is None:
        chosen = _complete_combo([s for s in candidates if card(s) < n], n, card)
    if chosen is None:
        chosen = next(((s,) for s in candidates if card(s) == n), None)
    if chosen is None:
        return None

    dims: list[tuple[str, list[Any]]] = []
    for sig in chosen:
        rep = min(classes[sig], key=_dim_key_rank)
        dims.append((rep, _unique_values(values[rep])))
    plan = _OuterPlan(dims, [tuple(sig[i] for sig in chosen) for i in range(n)])
    outer_shape = tuple(card(sig) for sig in chosen)

    for d, sig in enumerate(chosen):
        dim = dims[d][0]
        for k in classes[sig]:
            if k != dim:
                plan.coords[k] = ((dim,), _coord_array(_per_position(values[k], sig)))
    for sig, ks in classes.items():
        if sig in chosen:
            continue
        on = _smallest_determining(sig, chosen)
        on_shape = tuple(outer_shape[d] for d in on)
        on_dims = tuple(dims[d][0] for d in on)
        for k in ks:
            grid = np.empty(on_shape, dtype=object)
            for i, pos in enumerate(plan.positions):
                grid[tuple(pos[d] for d in on)] = values[k][i]
            if len(on) == 1:
                plan.coords[k] = (on_dims, _coord_array(list(grid)))
            else:
                plan.coords[k] = (on_dims, _coord_grid(grid))
    return plan


def _no_hypercube(
    var_name: str,
    flats: Sequence[Mapping[str, Any]],
    file_path: str,
    dropped: Sequence[ObjectInfo],
) -> None:
    """Handle the arrays of a variable that do not form a hypercube, as before.

    If every combination of the varying keys' values can hold one array but
    some are missing (and others repeated), raise; otherwise warn and keep
    only the first array.  *dropped* holds every object of the other arrays,
    for the warning to name them.
    """
    n = len(flats)
    keys = sorted({k for f in flats for k in f})
    values = {k: _unique_values([f.get(k) for f in flats]) for k in keys}
    varying = [k for k in keys if len(values[k]) > 1]
    if varying and n == math.prod(len(values[k]) for k in varying):
        present = {tuple(_make_hashable(f.get(k)) for k in varying) for f in flats}
        missing = next(
            combo
            for combo in itertools.product(*(values[k] for k in varying))
            if tuple(map(_make_hashable, combo)) not in present
        )
        named = ", ".join(f"{k}={v!r}" for k, v in zip(varying, missing))
        msg = (
            f"variable {var_name!r}: hypercube has a missing entry over {varying} in "
            f"{file_path}: no object for {named}"
        )
        raise ValueError(msg)
    reason = (
        f"objects cannot form a hypercube over {varying}"
        if varying
        else "duplicate objects with no distinguishing metadata"
    )
    logger.warning(
        "variable %r: %d %s, using only the first (dropping %d: %s) in %s; "
        "open one message with message_index=, or read an object with tensogram.decode_object()",
        var_name,
        n,
        reason,
        n - 1,
        describe_objects((o.msg_index, o.obj_index) for o in dropped),
        file_path,
    )


def _smallest_determining(
    sig: tuple[int, ...], chosen: Sequence[tuple[int, ...]]
) -> tuple[int, ...]:
    """Indices of the fewest outer dimensions whose values determine *sig*'s."""
    for size in range(1, len(chosen) + 1):
        for combo in itertools.combinations(range(len(chosen)), size):
            if _is_function_of(sig, _signature(list(zip(*(chosen[d] for d in combo))))):
                return combo
    return tuple(range(len(chosen)))


def _signature(values: Sequence[Any]) -> tuple[int, ...]:
    """Index of each value's first occurrence class, e.g. ``[a, b, a] -> (0, 1, 0)``."""
    ids: dict[Any, int] = {}
    return tuple(ids.setdefault(_make_hashable(v), len(ids)) for v in values)


def _is_composite(sig: tuple[int, ...], classes: Mapping[tuple[int, ...], Any]) -> bool:
    """Whether *sig* only numbers the combinations of other candidates.

    A running index such as ``coverage`` changes with every (member, step)
    pair: it is exactly the joint partition of the candidates that are
    functions of it, so those candidates are the axes and it is a label.
    """
    parts = [other for other in classes if other != sig and _is_function_of(other, sig)]
    return len(parts) >= 2 and _signature(list(zip(*parts))) == sig


def _complete_combo(
    candidates: Sequence[tuple[int, ...]],
    n: int,
    card: Any,
) -> tuple[tuple[int, ...], ...] | None:
    """Smallest set of candidates whose value combinations each hold exactly one array."""
    for size in range(1, len(candidates) + 1):
        for combo in itertools.combinations(candidates, size):
            if math.prod(card(s) for s in combo) != n:
                continue
            if len(set(zip(*combo))) == n:
                return combo
    return None


def _is_function_of(sig: tuple[int, ...], of: tuple[int, ...]) -> bool:
    """Whether the values with signature *sig* are determined by those with *of*."""
    seen: dict[int, int] = {}
    return all(seen.setdefault(o, s) == s for s, o in zip(sig, of))


def _per_position(values: Sequence[Any], sig: tuple[int, ...]) -> list[Any]:
    """Values of a key at each position of the dimension with signature *sig*."""
    out: dict[int, Any] = {}
    for v, s in zip(values, sig):
        out.setdefault(s, v)
    return [out[i] for i in range(len(out))]


#: Keys that name an axis of a forecast, preferred as a dimension's name
#: over keys that change with them (``mars.type`` with ``mars.number`` when
#: a control and one perturbed member are stacked).
AXIS_KEYS = ("number", "step", "levelist", "level", "date", "time", "hdate")


def _dim_key_rank(key: str) -> tuple:
    """Order in which equivalent keys are preferred as a dimension's name.

    Known axis keys first, in the order of :data:`AXIS_KEYS`; then
    namespaced keys (``mars.step``), which name what the axis is, before
    top-level keys of a producer's layout (``coverage``), which usually
    only count.
    """
    last = key.rsplit(".", 1)[-1]
    axis = AXIS_KEYS.index(last) if last in AXIS_KEYS else len(AXIS_KEYS)
    return (axis, 0 if "." in key else 1, len(key), key)


def _coord_array(values: Sequence[Any]) -> np.ndarray:
    """1-D coordinate values; lists and maps are kept as objects."""
    if any(isinstance(v, (list, dict, tuple)) for v in values):
        arr = np.empty(len(values), dtype=object)
        for i, v in enumerate(values):
            arr[i] = v
        return arr
    return np.asarray(values)


def _coord_grid(grid: np.ndarray) -> np.ndarray:
    """N-D coordinate values, as a typed array when the values allow it."""
    flat = list(grid.ravel())
    if any(isinstance(v, (list, dict, tuple)) for v in flat):
        return grid
    return np.asarray(flat).reshape(grid.shape)
