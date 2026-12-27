# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""Lazy-loading backend array for tensogram data objects.

``TensogramBackendArray`` implements :class:`xarray.backends.BackendArray` so
that tensor payloads are decoded on demand.  For compressors that support
random access (``none``, ``szip``, ``blosc2``, ``zfp`` fixed-rate) and have no
``shuffle`` filter, N-dimensional slice requests are mapped to flat element
ranges and decoded via ``tensogram.decode_range()``.  Otherwise the full
object is decoded and sliced in-memory via ``tensogram.decode_object()``.

A ratio-based heuristic controls when partial reads are used: if the
fraction of requested elements exceeds ``range_threshold`` (default 0.5),
the backend falls back to a full decode.
"""

from __future__ import annotations

import logging
import math
import numbers
import os
import threading
from itertools import product as iterproduct
from typing import Any

import numpy as np
import xarray as xr
from xarray.backends import BackendArray
from xarray.core import indexing

logger = logging.getLogger(__name__)

# Compressor values that support partial decode via decode_range().
_RANDOM_ACCESS_COMPRESSORS = frozenset({"none", "szip", "blosc2", "zfp"})

# Filters that break contiguous byte ranges (shuffle rearranges bytes).
_RANGE_BLOCKING_FILTERS = frozenset({"shuffle"})

# Default ratio threshold: use decode_range when the requested fraction of
# total elements is at or below this value.
DEFAULT_RANGE_THRESHOLD = 0.5


def _supports_range_decode(descriptor: Any) -> bool:
    """Return *True* if the object's pipeline allows ``decode_range()``."""
    compression = getattr(descriptor, "compression", "none")
    filt = getattr(descriptor, "filter", "none")

    if filt in _RANGE_BLOCKING_FILTERS:
        return False

    if compression not in _RANDOM_ACCESS_COMPRESSORS:
        return False

    # zfp supports range decode only in fixed_rate mode.
    if compression == "zfp":
        params = getattr(descriptor, "params", {}) or {}
        if params.get("zfp_mode") != "fixed_rate":
            return False

    return True


#: How many elements :func:`_same_values` compares at once, which bounds what a
#: comparison takes beside the two arrays.
_COMPARED_AT_ONCE = 1 << 20


def _same_values(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two arrays have one shape and the same values, NaN equal to NaN.

    Compared a slice at a time, up to the first difference.
    """
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    a, b = a.reshape(-1), b.reshape(-1)
    return all(
        _same_slice(a[start : start + _COMPARED_AT_ONCE], b[start : start + _COMPARED_AT_ONCE])
        for start in range(0, a.size, _COMPARED_AT_ONCE)
    )


def _same_coordinate(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two arrays can be one coordinate: one dtype, shape and values.

    Values of different types are not compared: ``int64`` and ``float64`` would
    be equal after a rounding conversion.
    """
    return a.dtype == b.dtype and _same_values(a, b)


def _same_slice(a: np.ndarray, b: np.ndarray) -> bool:
    try:
        return bool(np.array_equal(a, b, equal_nan=True))
    except TypeError:  # equal_nan needs a numeric dtype
        return bool(np.array_equal(a, b))


def _all_values(array: BackendArray) -> np.ndarray:
    """Every value of a backing array, read now."""
    dims = tuple(f"axis_{i}" for i in range(len(array.shape)))
    return xr.Variable(dims, indexing.LazilyIndexedArray(array)).values


def _is_contiguous_slice(key: tuple) -> bool:
    """Return *True* when *key* is a tuple of unit-stride slices."""
    for k in key:
        if not isinstance(k, slice):
            return False
        # Reject non-unit strides (step != 1 and step != None).
        if k.step is not None and k.step != 1:
            return False
    return True


# ---------------------------------------------------------------------------
# N-D slice -> flat element ranges
# ---------------------------------------------------------------------------


def _nd_slice_to_flat_ranges(
    shape: tuple[int, ...],
    key: tuple[slice, ...],
) -> tuple[list[tuple[int, int]], tuple[int, ...]]:
    """Map an N-dimensional slice to flat ``(start, count)`` ranges.

    For a C-contiguous (row-major) array the elements of a hyper-rectangular
    slice are **not** contiguous in general.  Contiguous runs exist only
    along the innermost (rightmost) axis.  This function decomposes the
    N-D slice into the minimal set of flat ranges that cover exactly the
    requested elements, then merges adjacent ranges.

    Parameters
    ----------
    shape
        Shape of the full tensor.
    key
        Tuple of ``slice`` objects (one per dimension, unit-stride only).

    Returns
    -------
    flat_ranges
        List of ``(element_offset, element_count)`` in the flattened array.
    output_shape
        Shape of the result after slicing.
    """
    ndim = len(shape)

    # Parse each slice into (start, count).
    dim_ranges: list[tuple[int, int]] = []
    output_dims: list[int] = []
    for slc, d in zip(key, shape):
        s, e, _ = slc.indices(d)
        count = e - s
        dim_ranges.append((s, count))
        output_dims.append(count)
    output_shape = tuple(output_dims)

    total_output = math.prod(output_dims)
    if total_output == 0:
        return [], output_shape

    # Compute C-contiguous strides (in elements).
    strides = [1] * ndim
    for i in range(ndim - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]

    # Find the *split point* k: the innermost dimension whose slice is
    # NOT a full slice.  All dimensions k+1 .. n-1 are full slices, so
    # their elements form a contiguous block.
    split = -1  # -1 means all dims are full
    for i in range(ndim - 1, -1, -1):
        start_i, count_i = dim_ranges[i]
        if start_i != 0 or count_i != shape[i]:
            split = i
            break

    if split == -1:
        # Every dimension is a full slice -- one range covering everything.
        return [(0, math.prod(shape))], output_shape

    # Contiguous block size: count at split dim * product of trailing dims.
    block_size = dim_ranges[split][1]
    for i in range(split + 1, ndim):
        block_size *= shape[i]

    block_start_within_row = dim_ranges[split][0] * strides[split]

    if split == 0:
        # No outer dimensions to iterate.
        return [(dim_ranges[0][0] * strides[0], block_size)], output_shape

    # Generate one range per combination of outer-dimension indices.
    outer_index_ranges = [
        range(dim_ranges[i][0], dim_ranges[i][0] + dim_ranges[i][1]) for i in range(split)
    ]

    flat_ranges: list[tuple[int, int]] = []
    for idx in iterproduct(*outer_index_ranges):
        base = sum(idx[j] * strides[j] for j in range(split))
        flat_ranges.append((base + block_start_within_row, block_size))

    # Merge adjacent ranges (consecutive with no gap).
    if len(flat_ranges) > 1:
        merged: list[tuple[int, int]] = [flat_ranges[0]]
        for start, count in flat_ranges[1:]:
            prev_start, prev_count = merged[-1]
            if start == prev_start + prev_count:
                merged[-1] = (prev_start, prev_count + count)
            else:
                merged.append((start, count))
        flat_ranges = merged

    return flat_ranges, output_shape


# ---------------------------------------------------------------------------
# Backend array
# ---------------------------------------------------------------------------


class TensogramBackendArray(BackendArray):
    """Lazy array backed by a tensogram file.

    Stores the file path (or remote URL) and optionally a shared file handle.
    The handle is dropped on pickle for dask multiprocessing compatibility
    and lazily reopened on the worker.
    """

    def __init__(
        self,
        file_path: str,
        msg_index: int,
        obj_index: int,
        shape: tuple[int, ...],
        dtype: np.dtype,
        supports_range: bool,
        *,
        range_threshold: float = DEFAULT_RANGE_THRESHOLD,
        lock: threading.Lock | None = None,
        storage_options: dict[str, Any] | None = None,
        shared_file: Any | None = None,
        verify_hash: bool = False,
    ):
        import tensogram

        self._is_remote = tensogram.is_remote_url(file_path)
        self.file_path = file_path if self._is_remote else os.path.abspath(file_path)
        self.msg_index = msg_index
        self.obj_index = obj_index
        self.shape = shape
        self.dtype = dtype
        self.supports_range = supports_range
        self.range_threshold = range_threshold
        self.storage_options = storage_options
        self._shared_file = shared_file
        self.verify_hash = verify_hash

    # -- pickle support (no open handles stored) ----------------------------

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_shared_file"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._shared_file = None

    # -- BackendArray interface ---------------------------------------------

    def __getitem__(self, key: indexing.ExplicitIndexer) -> np.ndarray:
        return indexing.explicit_indexing_adapter(
            key,
            self.shape,
            indexing.IndexingSupport.BASIC,
            self._raw_indexing_method,
        )

    def _get_file(self):
        if self._shared_file is not None:
            return self._shared_file
        import tensogram

        if self._is_remote:
            return tensogram.TensogramFile.open_remote(self.file_path, self.storage_options or {})
        return tensogram.TensogramFile.open(self.file_path)

    def _raw_indexing_method(self, key: tuple) -> np.ndarray:
        import tensogram

        if self._shared_file is not None:
            return self._read_from_file(self._shared_file, key, tensogram)

        with self._get_file() as f:
            return self._read_from_file(f, key, tensogram)

    def _read_from_file(self, f, key: tuple, tensogram) -> np.ndarray:
        if self.supports_range and _is_contiguous_slice(key):
            # Passed only when asked for: tensogram 0.24.0, which this
            # package allows, has no `verify_hash` on a range read.
            verification = {"verify_hash": True} if self.verify_hash else {}
            try:
                flat_ranges, out_shape = _nd_slice_to_flat_ranges(self.shape, key)
                total_requested = sum(c for _, c in flat_ranges)
                total_elements = math.prod(self.shape)

                if total_elements > 0 and total_requested / total_elements <= self.range_threshold:
                    arr = f.file_decode_range(
                        self.msg_index,
                        obj_index=self.obj_index,
                        ranges=flat_ranges,
                        join=True,
                        native_byte_order=True,
                        **verification,
                    )
                    return np.asarray(arr).reshape(out_shape)
            except TypeError as exc:
                # A tensogram that cannot verify a range: read the whole
                # object below, which it can verify.
                if "verify_hash" not in str(exc):
                    raise
                logger.debug(
                    "no verified range read in this tensogram, reading msg=%d obj=%d of %s whole",
                    self.msg_index,
                    self.obj_index,
                    self.file_path,
                )
            except (ValueError, RuntimeError, OSError) as exc:
                logger.debug(
                    "decode_range failed for %s msg=%d obj=%d, falling back to full decode: %s",
                    self.file_path,
                    self.msg_index,
                    self.obj_index,
                    exc,
                )

        if self._is_remote:
            result = f.file_decode_object(
                self.msg_index,
                self.obj_index,
                verify_hash=self.verify_hash,
            )
            return np.asarray(result["data"][key])

        raw_msg = f.read_message(self.msg_index)
        _meta, _desc, arr = tensogram.decode_object(
            raw_msg,
            self.obj_index,
            verify_hash=self.verify_hash,
        )
        return np.asarray(arr[key])


# ---------------------------------------------------------------------------
# Stacked backend array (lazy hypercube)
# ---------------------------------------------------------------------------


class StackedBackendArray(BackendArray):
    """Lazy stacked array composed of multiple :class:`TensogramBackendArray`.

    Each position along the outer dimensions maps to a separate backing
    array.  Indexing dispatches to the correct backing array(s) and
    assembles the result, so no data is decoded until actually accessed.
    """

    def __init__(
        self,
        arrays: list[TensogramBackendArray],
        outer_shape: tuple[int, ...],
        inner_shape: tuple[int, ...],
        dtype: np.dtype,
    ):
        if len(arrays) != math.prod(outer_shape):
            msg = (
                f"StackedBackendArray: expected {math.prod(outer_shape)} "
                f"backing arrays for outer_shape={outer_shape}, "
                f"got {len(arrays)}"
            )
            raise ValueError(msg)

        self._arrays = arrays
        self._outer_shape = outer_shape
        self._inner_shape = inner_shape
        self.shape = outer_shape + inner_shape
        self.dtype = dtype

    def __getitem__(self, key: indexing.ExplicitIndexer) -> np.ndarray:
        return indexing.explicit_indexing_adapter(
            key,
            self.shape,
            indexing.IndexingSupport.BASIC,
            self._raw_indexing_method,
        )

    def _raw_indexing_method(self, key: tuple) -> np.ndarray:
        n_outer = len(self._outer_shape)

        # Split key into outer and inner parts.
        outer_key = key[:n_outer]
        inner_key = key[n_outer:]

        # Compute which backing arrays are needed.
        outer_indices = _expand_key_to_indices(outer_key, self._outer_shape)

        # Determine output shape for outer dimensions.
        outer_out_shape = tuple(len(idx) for idx in outer_indices)

        # Compute inner output shape from inner_key: slices preserve the
        # dimension (with the slice length), integer keys drop it -- matching
        # numpy's basic-indexing semantics.
        inner_out_shape = tuple(
            len(range(*k.indices(s)))
            for k, s in zip(inner_key, self._inner_shape)
            if isinstance(k, slice)
        )

        result = np.empty(outer_out_shape + inner_out_shape, dtype=self.dtype)

        for flat_pos, combo in enumerate(iterproduct(*outer_indices)):
            # Map N-D outer index to flat backing-array index (row-major).
            flat_idx = 0
            for dim, idx_val in enumerate(combo):
                stride = 1
                for d2 in range(dim + 1, n_outer):
                    stride *= self._outer_shape[d2]
                flat_idx += idx_val * stride

            backing = self._arrays[flat_idx]
            inner_data = backing._raw_indexing_method(inner_key)

            # Unravel flat_pos into N-D output position (row-major / C order).
            # iterproduct iterates in row-major order (rightmost index varies
            # fastest), so unraveling must go right-to-left.
            out_idx: list[int] = []
            remainder = flat_pos
            for size in reversed(outer_out_shape):
                out_idx.append(remainder % size)
                remainder //= size
            out_idx.reverse()
            result[tuple(out_idx)] = inner_data

        # Integer keys drop their outer axis, as in numpy's basic indexing.
        kept = tuple(
            size
            for size, k in zip(outer_out_shape, outer_key)
            if not isinstance(k, numbers.Integral)
        )
        return result.reshape(kept + inner_out_shape)


class ConcatBackendArray(BackendArray):
    """Lazy array assembled from blocks that tile it, each a backing array.

    ``parts`` holds ``(offset, array)`` pairs: the block ``array`` covers
    ``offset[d] : offset[d] + array.shape[d]`` on every axis ``d``.  The
    blocks must tile ``shape`` exactly (checked by the caller).  A read
    decodes only the blocks it intersects.
    """

    def __init__(
        self, parts: list[tuple[tuple[int, ...], BackendArray]], shape: tuple[int, ...], dtype
    ):
        self._parts = parts
        self.shape = shape
        self.dtype = dtype

    def __getitem__(self, key: indexing.ExplicitIndexer) -> np.ndarray:
        return indexing.explicit_indexing_adapter(
            key,
            self.shape,
            indexing.IndexingSupport.BASIC,
            self._raw_indexing_method,
        )

    def _raw_indexing_method(self, key: tuple) -> np.ndarray:
        key = tuple(key) + (slice(None),) * (len(self.shape) - len(key))
        wanted = [_axis_indices(k, size) for k, size in zip(key, self.shape)]
        result = np.empty(tuple(len(w) for w in wanted), dtype=self.dtype)
        # Basic indexing selects evenly spaced indices on every axis; with
        # them ascending, the ones inside a block are one run, found by
        # bisection rather than by a scan per block.
        flips = [w.size > 1 and w[1] < w[0] for w in wanted]
        ordered = [w[::-1] if f else w for w, f in zip(wanted, flips)]
        for offset, part in self._parts:
            local_key: list[slice] = []
            out_pos: list[slice] = []
            for w, start, size in zip(ordered, offset, part.shape):
                lo, hi = np.searchsorted(w, [start, start + size])
                if lo == hi:
                    break
                local = w[lo:hi] - start
                step = int(local[1] - local[0]) if local.size > 1 else 1
                local_key.append(slice(int(local[0]), int(local[-1]) + 1, step))
                out_pos.append(slice(int(lo), int(hi)))
            else:
                result[tuple(out_pos)] = part._raw_indexing_method(tuple(local_key))
        result = result[tuple(slice(None, None, -1) if f else slice(None) for f in flips)]
        drop = tuple(i for i, k in enumerate(key) if isinstance(k, numbers.Integral))
        return result.reshape(tuple(n for i, n in enumerate(result.shape) if i not in drop))


def _axis_indices(k: Any, size: int) -> np.ndarray:
    """Indices selected on one axis by a basic indexer element."""
    if isinstance(k, slice):
        return np.arange(*k.indices(size))
    return np.array([int(k) % size])


def _expand_key_to_indices(key: tuple, shape: tuple[int, ...]) -> list[list[int]]:
    """Expand a tuple of slices/ints into lists of concrete indices."""
    result: list[list[int]] = []
    for k, size in zip(key, shape):
        if isinstance(k, slice):
            result.append(list(range(*k.indices(size))))
        elif isinstance(k, numbers.Integral):
            result.append([int(k) % size])
        else:
            result.append(list(range(size)))
    return result
