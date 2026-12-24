# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""verify_hash threading through the xarray backend.

The xarray backend re-exposes the upstream
``DecodeOptions::verify_hash`` flag via the ``open_dataset(...,
verify_hash=True)`` keyword.  When the lazy backing arrays
materialise data, through a whole object or a range of it, the
kwarg propagates and integrity errors (``MissingHashError`` /
``HashMismatchError``) bubble up to the caller's first read.
"""

from __future__ import annotations

import numpy as np
import pytest
import tensogram
import xarray as xr
from tensogram_xarray.array import TensogramBackendArray


def _build_unhashed_message(tmp_path) -> str:
    """Encode a 1-object f32 message with hashing off + write to disk.

    Returns the file path.  The unhashed encoding is what makes
    cell C (`verify_hash=True` → MissingHashError) testable.
    """
    meta = {"version": 3}
    desc = {
        "type": "ntensor",
        "ndim": 1,
        "shape": [4],
        "strides": [1],
        "dtype": "float32",
        "encoding": "none",
        "filter": "none",
        "compression": "none",
    }
    data = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    msg = bytes(tensogram.encode(meta, [(desc, data)], hash=None))
    path = tmp_path / "unhashed.tgm"
    path.write_bytes(msg)
    return str(path)


def _build_hashed_message(tmp_path) -> str:
    """Encode a 1-object f32 message with hashing on + write to disk."""
    meta = {"version": 3}
    desc = {
        "type": "ntensor",
        "ndim": 1,
        "shape": [4],
        "strides": [1],
        "dtype": "float32",
        "encoding": "none",
        "filter": "none",
        "compression": "none",
    }
    data = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    msg = bytes(tensogram.encode(meta, [(desc, data)], hash="xxh3"))
    path = tmp_path / "hashed.tgm"
    path.write_bytes(msg)
    return str(path)


class TestOpenDatasetVerifyHash:
    def test_verify_hash_default_is_false(self, tmp_path):
        """Default ``verify_hash=False`` decodes both hashed and
        unhashed fixtures cleanly."""
        ds_hashed = xr.open_dataset(_build_hashed_message(tmp_path), engine="tensogram")
        # Force materialisation.
        np.asarray(ds_hashed[next(iter(ds_hashed.data_vars))].values)
        ds_hashed.close()

        ds_unhashed = xr.open_dataset(_build_unhashed_message(tmp_path), engine="tensogram")
        np.asarray(ds_unhashed[next(iter(ds_unhashed.data_vars))].values)
        ds_unhashed.close()

    def test_verify_hash_true_succeeds_on_hashed_dataset(self, tmp_path):
        """Cell B equivalent on the xarray surface: opening a
        hashed file with ``verify_hash=True`` and pulling data
        materialises cleanly."""
        ds = xr.open_dataset(
            _build_hashed_message(tmp_path),
            engine="tensogram",
            verify_hash=True,
            # The full-decode path; see TestPartialReadVerifyHash for ranges.
            range_threshold=0.0,
        )
        arr = np.asarray(ds[next(iter(ds.data_vars))].values)
        np.testing.assert_array_equal(arr, [1.0, 2.0, 3.0, 4.0])
        ds.close()

    def test_verify_hash_true_raises_missing_hash_on_unhashed(self, tmp_path):
        """Cell C on xarray: open a hashless file with
        ``verify_hash=True`` and the first read raises
        ``MissingHashError`` from the underlying
        :mod:`tensogram` bindings."""
        ds = xr.open_dataset(
            _build_unhashed_message(tmp_path),
            engine="tensogram",
            verify_hash=True,
            # The full-decode path; see TestPartialReadVerifyHash for ranges.
            range_threshold=0.0,
        )
        try:
            with pytest.raises(tensogram.MissingHashError) as excinfo:
                _ = np.asarray(ds[next(iter(ds.data_vars))].values)
            assert excinfo.value.object_index == 0
        finally:
            ds.close()


class TestPartialReadVerifyHash:
    """A small slice takes the range-read path, which verifies too."""

    def _first_value(self, path: str, **kwargs) -> float:
        with xr.open_dataset(path, engine="tensogram", **kwargs) as ds:
            return float(ds[next(iter(ds.data_vars))][:1].values[0])

    def test_partial_read_succeeds_on_hashed_dataset(self, tmp_path):
        path = _build_hashed_message(tmp_path)
        assert self._first_value(path, verify_hash=True) == 1.0

    def test_partial_read_raises_missing_hash_on_unhashed(self, tmp_path):
        path = _build_unhashed_message(tmp_path)
        assert self._first_value(path) == 1.0
        with pytest.raises(tensogram.MissingHashError):
            self._first_value(path, verify_hash=True)


class _OldRangeSignature:
    """A file handle whose range read is that of tensogram 0.24.0, which
    this package allows: it has no ``verify_hash``."""

    def __init__(self, file, range_reads: list) -> None:
        self._file = file
        self._range_reads = range_reads

    def file_decode_range(
        self, msg_index, obj_index, ranges, join=False, native_byte_order=True, threads=0
    ):
        self._range_reads.append(ranges)
        return self._file.file_decode_range(
            msg_index,
            obj_index,
            ranges,
            join=join,
            native_byte_order=native_byte_order,
            threads=threads,
        )

    def __getattr__(self, name):
        return getattr(self._file, name)


class TestRangeReadOfAnOlderTensogram:
    @pytest.fixture
    def range_reads(self, monkeypatch) -> list:
        """Read through the old signature; collect the ranges it serves."""
        served: list = []
        read = TensogramBackendArray._read_from_file

        def through_old_file(array, file, key, module):
            return read(array, _OldRangeSignature(file, served), key, module)

        monkeypatch.setattr(TensogramBackendArray, "_read_from_file", through_old_file)
        return served

    def _first_value(self, path: str, **kwargs) -> float:
        with xr.open_dataset(path, engine="tensogram", **kwargs) as ds:
            return float(ds[next(iter(ds.data_vars))][:1].values[0])

    def test_unverified_partial_read_is_a_range_read(self, tmp_path, range_reads):
        assert self._first_value(_build_hashed_message(tmp_path)) == 1.0
        assert len(range_reads) == 1

    def test_verified_partial_read_reads_the_whole_object(self, tmp_path, range_reads):
        path = _build_hashed_message(tmp_path)
        assert self._first_value(path, verify_hash=True) == 1.0
        assert range_reads == []

    def test_verified_partial_read_still_verifies(self, tmp_path, range_reads):
        path = _build_unhashed_message(tmp_path)
        with pytest.raises(tensogram.MissingHashError):
            self._first_value(path, verify_hash=True)
