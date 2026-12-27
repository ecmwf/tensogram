# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""Arrays split into blocks (``chunk_offset``), possibly over several messages.

An object whose metadata carries ``chunk_offset`` is a block of a larger
array.  :func:`_join_chunks` turns the scanned objects into logical arrays:
whole objects, or the blocks of one array when they tile it exactly.
"""

from __future__ import annotations

import itertools
import logging
import math
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np

from tensogram_xarray.array import (
    ConcatBackendArray,
    TensogramBackendArray,
    _same_values,
    _supports_range_decode,
)
from tensogram_xarray.coords import coordinate_name, stored_path
from tensogram_xarray.mapping import (
    CHUNK_OFFSET_KEY,
    EXTRA_DIM_NAMES_KEY,
    hinted_dim_names,
)
from tensogram_xarray.outer import _make_hashable
from tensogram_xarray.scanner import ObjectInfo
from tensogram_xarray.store import _to_numpy_dtype

logger = logging.getLogger(__name__)


@dataclass
class _Array:
    """One logical array of the file: a whole object, or the blocks of one array.

    ``parts`` holds ``(offset, object)`` pairs; an unchunked object is a
    single part at offset zero.
    """

    parts: list[tuple[tuple[int, ...], ObjectInfo]]
    shape: tuple[int, ...]

    @property
    def first(self) -> ObjectInfo:
        return self.parts[0][1]

    @property
    def dtype(self) -> str:
        return self.first.dtype

    @property
    def obj_index(self) -> int:
        return self.first.obj_index

    @property
    def meta(self) -> dict[str, Any]:
        return self.first.merged_meta

    @property
    def per_object_meta(self) -> dict[str, Any]:
        return self.first.per_object_meta

    @property
    def common_meta(self) -> dict[str, Any]:
        return self.first.common_meta

    @cached_property
    def flat_meta(self) -> dict[str, Any]:
        """The flat metadata that holds for the whole array.

        Storage parameters (a reference value, say) may differ from block to
        block; only those that all blocks share describe the array.
        """
        flat = self.first.flat_meta
        for _, obj in self.parts[1:]:
            other = obj.flat_meta
            flat = {
                k: v
                for k, v in flat.items()
                if k in other and _make_hashable(other[k]) == _make_hashable(v)
            }
        return flat

    @property
    def identity_meta(self) -> dict[str, Any]:
        return self.first.identity_meta

    @cached_property
    def hinted_dims(self) -> tuple[str | None, ...]:
        """Per axis of the whole array, the name the hints of its blocks give it.

        A hint may name the joined size (a ``{size: name}`` map of any one
        block's message), or the size of the blocks, which is the same in all
        of them.  The former wins; blocks that name an axis of the joined
        array differently are a ``ValueError``.
        """
        whole = [
            hinted_dim_names(self.shape, o.per_object_meta, o.common_meta.get(EXTRA_DIM_NAMES_KEY))
            for _, o in self.parts
        ]
        found = [set(names) - {None} for names in zip(*whole)]
        for names in found:
            if len(names) > 1:
                msg = (
                    f"blocks of {self.per_object_meta.get('name', '')!r} name their "
                    f"dimensions differently ({sorted(names)}; first at "
                    f"msg_index={self.first.msg_index}, obj_index={self.obj_index})"
                )
                raise ValueError(msg)
        named = {name for names in found for name in names}
        return tuple(
            next(iter(names)) if names else (None if block in named else block)
            for names, block in zip(found, _dim_hint(self.first))
        )


def _chunk_offset(obj: ObjectInfo) -> tuple[int, ...] | None:
    """The object's valid ``chunk_offset`` hint, or ``None``."""
    raw = obj.per_object_meta.get(CHUNK_OFFSET_KEY)
    if raw is None:
        return None
    if (
        isinstance(raw, (list, tuple))
        and len(raw) == len(obj.shape)
        and all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in raw)
    ):
        return tuple(raw)
    logger.warning(
        "ignoring malformed %s %r (msg_index=%d, obj_index=%d): expected %d non-negative integers",
        CHUNK_OFFSET_KEY,
        raw,
        obj.msg_index,
        obj.obj_index,
        len(obj.shape),
    )
    return None


def _dim_hint(obj: ObjectInfo) -> tuple[str | None, ...]:
    """The dimension names the hints give the object; its length is the rank."""
    return hinted_dim_names(
        obj.shape, obj.per_object_meta, obj.common_meta.get(EXTRA_DIM_NAMES_KEY)
    )


def _join_chunks(
    objects: Sequence[ObjectInfo], read: Callable[[ObjectInfo], np.ndarray]
) -> list[_Array]:
    """Turn scanned objects into logical arrays, joining blocks of one array.

    Objects with a ``chunk_offset`` hint whose dtype, rank, hinted dimension
    names, stored path and remaining metadata (storage parameters aside) are
    equal are blocks of one array; they are joined when they tile it exactly; blocks
    that do not tile it are an error.  Arrays keep the order of their first
    block in the file.

    A block of an object with a coordinate name that has the offset, shape and
    values of an earlier one is a copy (a writer may repeat the coordinates in
    every message, as each message is read on its own): only the first is
    kept.  *read* gives a block's values; a block whose values differ stays,
    so its array does not tile and opening fails.
    """
    arrays: list[_Array] = []
    blocks: dict[Any, list[tuple[tuple[int, ...], ObjectInfo]]] = {}
    values: dict[tuple[int, int], np.ndarray] = {}

    def read_once(obj: ObjectInfo) -> np.ndarray:
        at = (obj.msg_index, obj.obj_index)
        if at not in values:
            values[at] = read(obj)
        return values[at]

    def is_copy(obj: ObjectInfo, offset: tuple[int, ...], parts) -> bool:
        return any(
            off == offset
            and other.shape == obj.shape
            and _same_values(read_once(other), read_once(obj))
            for off, other in parts
        )

    for obj in objects:
        offset = _chunk_offset(obj)
        if offset is None:
            arrays.append(_Array([((0,) * len(obj.shape), obj)], obj.shape))
            continue
        # The blocks of one array have one stored path, which is not among the
        # metadata that tells objects apart.
        path = stored_path(obj.merged_meta)
        key = (obj.dtype, _dim_hint(obj), _make_hashable(obj.identity_meta), path)
        if key not in blocks:
            blocks[key] = []
            arrays.append(_Array(blocks[key], ()))  # shape set below
        if coordinate_name(obj.merged_meta) and is_copy(obj, offset, blocks[key]):
            continue
        blocks[key].append((offset, obj))

    result: list[_Array] = []
    for arr in arrays:
        if arr.shape or (len(arr.parts) == 1 and not _chunk_offset(arr.first)):
            result.append(arr)
            continue
        parts = sorted(arr.parts, key=lambda p: p[0])
        shape = tuple(
            max(off[d] + obj.shape[d] for off, obj in parts) for d in range(len(parts[0][1].shape))
        )
        if _tiles(parts, shape):
            joined = _Array(parts, shape)
            _ = joined.hinted_dims  # blocks that name an axis differently raise now
            result.append(joined)
        else:
            first = parts[0][1]
            name = first.per_object_meta.get("name", "")
            hint = _dim_hint(first)
            on = f" (dim_names {hint})" if any(hint) else ""
            msg = (
                f"{len(parts)} blocks of {name!r}{on} with {CHUNK_OFFSET_KEY} do not tile one "
                f"array of shape {shape} (they overlap, leave gaps, or repeat a block "
                f"with other values; first at msg_index={first.msg_index}, "
                f"obj_index={first.obj_index}; blocks are joined only when they name "
                "the same dimensions)"
            )
            raise ValueError(msg)
    return result


def _object_reader(shared_file: Any, verify_hash: bool) -> Callable[[ObjectInfo], np.ndarray]:
    """A function that reads one object's values from the open file."""

    def read(obj: ObjectInfo) -> np.ndarray:
        result = shared_file.file_decode_object(
            obj.msg_index, obj.obj_index, verify_hash=verify_hash
        )
        return np.asarray(result["data"])

    return read


def _tiles(parts: Sequence[tuple[tuple[int, ...], ObjectInfo]], shape: tuple[int, ...]) -> bool:
    """Whether the blocks cover *shape* exactly once.

    The block edges cut every axis into intervals; each block must cover
    its cells of that grid, and every cell must be covered once.
    """
    if sum(math.prod(obj.shape) for _, obj in parts) != math.prod(shape):
        return False
    edges = [
        np.unique([e for off, obj in parts for e in (off[d], off[d] + obj.shape[d])])
        for d in range(len(shape))
    ]
    if any(e[0] != 0 or e[-1] != n for e, n in zip(edges, shape)):
        return False
    if math.prod(len(e) - 1 for e in edges) > 10_000_000:
        # Irregular blocks in several dimensions: compare every pair instead.
        boxes = [(off, tuple(o + n for o, n in zip(off, obj.shape))) for off, obj in parts]
        return not any(
            all(max(al, bl) < min(ah, bh) for al, ah, bl, bh in zip(a_lo, a_hi, b_lo, b_hi))
            for (a_lo, a_hi), (b_lo, b_hi) in itertools.combinations(boxes, 2)
        )
    cover = np.zeros(tuple(len(e) - 1 for e in edges), dtype=np.int32)
    for off, obj in parts:
        cells = tuple(
            slice(int(np.searchsorted(e, o)), int(np.searchsorted(e, o + n)))
            for e, o, n in zip(edges, off, obj.shape)
        )
        cover[cells] += 1
    return bool((cover == 1).all())


def _backend_array(
    arr: _Array,
    *,
    file_path: str,
    lock: threading.Lock,
    range_threshold: float,
    verify_hash: bool,
    storage_options: dict[str, Any] | None,
    shared_file: Any,
    backend_arrays: list | None,
) -> TensogramBackendArray | ConcatBackendArray:
    """Lazy backing array of a logical array (no payload is decoded)."""
    np_dtype = _to_numpy_dtype(arr.dtype)
    blocks = []
    for offset, obj in arr.parts:
        block = TensogramBackendArray(
            file_path=file_path,
            msg_index=obj.msg_index,
            obj_index=obj.obj_index,
            shape=obj.shape,
            dtype=np_dtype,
            supports_range=_supports_range_decode(obj.descriptor),
            range_threshold=range_threshold,
            verify_hash=verify_hash,
            lock=lock,
            storage_options=storage_options,
            shared_file=shared_file,
        )
        if backend_arrays is not None:
            backend_arrays.append(block)
        blocks.append((offset, block))
    if len(blocks) == 1 and blocks[0][1].shape == arr.shape:
        return blocks[0][1]
    return ConcatBackendArray(blocks, arr.shape, np_dtype)
