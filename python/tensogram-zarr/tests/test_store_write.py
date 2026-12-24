# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""Tests for TensogramStore write operations."""

from __future__ import annotations

import os
import tracemalloc

import numpy as np
import pytest
import tensogram
import zarr
from tensogram_zarr import TensogramStore
from tensogram_zarr.mapping import serialize_zarr_json


class TestWriteBasic:
    """Test basic write operations."""

    def test_write_mode_properties(self, output_path: str):
        store = TensogramStore(output_path, mode="w")
        store._open_sync()
        assert store.supports_writes
        assert store.supports_deletes
        assert not store.read_only
        store.close()

    def test_write_and_read_back(self, output_path: str):
        """Write a simple array through the store, then read back the TGM file."""
        data = np.arange(12, dtype=np.float32).reshape(3, 4)

        # Write via store
        with TensogramStore(output_path, mode="w") as store:
            # Set root group
            group_meta = {
                "zarr_format": 3,
                "node_type": "group",
                "attributes": {"experiment": "test"},
            }
            store._keys["zarr.json"] = serialize_zarr_json(group_meta)
            store._write_group_attrs = group_meta["attributes"]

            # Set array metadata
            array_meta = {
                "zarr_format": 3,
                "node_type": "array",
                "shape": [3, 4],
                "data_type": "float32",
                "chunk_grid": {
                    "name": "regular",
                    "configuration": {"chunk_shape": [3, 4]},
                },
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                "fill_value": None,
                "attributes": {
                    "_tensogram_encoding": "none",
                    "_tensogram_filter": "none",
                    "_tensogram_compression": "none",
                },
            }
            store._keys["temperature/zarr.json"] = serialize_zarr_json(array_meta)
            store._write_arrays["temperature"] = array_meta

            # Set chunk data (2D → chunk key c/0/0)
            chunk_bytes = data.astype("<f4").tobytes()
            store._keys["temperature/c/0/0"] = chunk_bytes
            store._write_chunks["temperature/c/0/0"] = chunk_bytes
            store._dirty = True

        # Verify the TGM file was written correctly
        with tensogram.TensogramFile.open(output_path) as f:
            assert len(f) == 1
            _meta, objects = f.decode_message(0)
            assert len(objects) == 1
            desc, arr = objects[0]
            assert list(desc.shape) == [3, 4]
            assert desc.dtype == "float32"
            np.testing.assert_array_almost_equal(arr, data)


class TestWriteMultipleArrays:
    """Test writing multiple arrays."""

    def test_multi_array_write(self, output_path: str):
        temp = np.random.rand(5, 5).astype(np.float64)
        pressure = np.array([1000.0, 900.0, 800.0], dtype=np.float64)

        with TensogramStore(output_path, mode="w") as store:
            # Group
            store._keys["zarr.json"] = serialize_zarr_json(
                {
                    "zarr_format": 3,
                    "node_type": "group",
                    "attributes": {},
                }
            )
            store._write_group_attrs = {}

            # Temperature
            temp_meta = {
                "zarr_format": 3,
                "node_type": "array",
                "shape": [5, 5],
                "data_type": "float64",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [5, 5]}},
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                "fill_value": None,
                "attributes": {
                    "_tensogram_encoding": "none",
                    "_tensogram_filter": "none",
                    "_tensogram_compression": "none",
                },
            }
            store._keys["pressure_levels/zarr.json"] = serialize_zarr_json(temp_meta)
            store._write_arrays["pressure_levels"] = temp_meta

            press_meta = {
                "zarr_format": 3,
                "node_type": "array",
                "shape": [3],
                "data_type": "float64",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [3]}},
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                "fill_value": None,
                "attributes": {
                    "_tensogram_encoding": "none",
                    "_tensogram_filter": "none",
                    "_tensogram_compression": "none",
                },
            }
            store._keys["temperature/zarr.json"] = serialize_zarr_json(press_meta)
            store._write_arrays["temperature"] = press_meta

            # 2D chunk key: c/0/0; 1D chunk key: c/0
            store._keys["pressure_levels/c/0/0"] = temp.astype("<f8").tobytes()
            store._write_chunks["pressure_levels/c/0/0"] = temp.astype("<f8").tobytes()
            store._keys["temperature/c/0"] = pressure.astype("<f8").tobytes()
            store._write_chunks["temperature/c/0"] = pressure.astype("<f8").tobytes()
            store._dirty = True

        # Verify
        with tensogram.TensogramFile.open(output_path) as f:
            assert len(f) == 1
            _meta, objects = f.decode_message(0)
            assert len(objects) == 2


class TestWriteReadOnly:
    """Test that read-only stores reject writes."""

    def test_read_only_rejects_writes(self, simple_tgm: str):
        with (
            TensogramStore(simple_tgm, mode="r") as store,
            pytest.raises(ValueError, match="read-only"),
        ):
            store._check_writable()


class TestWriteMemoryOrder:
    """The store writes each chunk's values in the order of the array's shape."""

    @pytest.mark.parametrize("config", [{"order": "C"}, {"order": "F"}])
    def test_memory_order_of_the_zarr_array_does_not_show(self, output_path: str, config: dict):
        data = np.arange(12, dtype=np.float32).reshape(3, 4)

        with TensogramStore(output_path, mode="w") as store:
            array = zarr.open_group(store=store, mode="w").create_array(
                "x",
                shape=data.shape,
                dtype=data.dtype,
                chunks=data.shape,
                compressors=None,
                config=config,
                attributes={"name": "x"},
            )
            array[:] = np.asfortranarray(data)

        with tensogram.TensogramFile.open(output_path) as file:
            _meta, [(_desc, stored)] = file.decode_message(0)
        np.testing.assert_array_equal(stored, data)

    @pytest.mark.parametrize(
        ("shape", "orders"),
        [
            ((3, 4), [(1, 0)]),
            ((2, 3, 4), [(1, 0, 2), (0, 2, 1)]),
            ((3, 1, 4), [(2, 1, 0)]),
        ],
    )
    def test_transpose_that_reorders_the_values_is_refused(
        self, output_path: str, shape: tuple, orders: list
    ):
        """The store writes chunk bytes as they are: transposed ones would be wrong."""
        data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)

        with pytest.raises(ValueError, match="transpose"):
            _write_transposed(output_path, data, orders)

    @pytest.mark.parametrize(
        ("shape", "orders"),
        [
            # two transposes that cancel each other
            ((3, 4), [(1, 0), (1, 0)]),
            ((2, 3, 4), [(1, 2, 0), (2, 0, 1)]),
            # only axes of length 1 move
            ((1, 3, 4), [(1, 0, 2)]),
            ((3, 1, 4), [(0, 2, 1)]),
            ((1, 5), [(1, 0)]),
            ((1, 2, 3), [(1, 0, 2), (0, 2, 1)]),
        ],
    )
    def test_transpose_that_keeps_the_values_in_order_is_written(
        self, output_path: str, shape: tuple, orders: list
    ):
        data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)

        _write_transposed(output_path, data, orders)

        with tensogram.TensogramFile.open(output_path) as file:
            _meta, [(_desc, stored)] = file.decode_message(0)
        np.testing.assert_array_equal(stored, data)


def _write_transposed(path: str, data: np.ndarray, orders: list) -> None:
    """Write ``data`` through a store, with a transpose codec for each of ``orders``."""
    with TensogramStore(path, mode="w") as store:
        array = zarr.open_group(store=store, mode="w").create_array(
            "x",
            shape=data.shape,
            dtype=data.dtype,
            chunks=data.shape,
            compressors=None,
            filters=[zarr.codecs.TransposeCodec(order=order) for order in orders],
            attributes={"name": "x"},
        )
        array[:] = data


class TestWriteZarrFormat2:
    """A format 2 write used to end with a warning and no file."""

    @pytest.mark.parametrize(
        "create",
        [
            lambda store: zarr.open_group(store=store, mode="w", zarr_format=2),
            lambda store: zarr.group(store=store, zarr_format=2),
            lambda store: zarr.create_array(
                store=store, shape=(3,), dtype="float32", compressors=None, zarr_format=2
            ),
        ],
        ids=["open_group", "group", "create_array"],
    )
    def test_is_an_error_that_says_what_to_use(self, output_path: str, create):
        def write() -> None:
            with TensogramStore(output_path, mode="w") as store:
                create(store)

        with pytest.raises(ValueError, match="zarr_format=3"):
            write()

        assert not os.path.exists(output_path)


# ── Arrays of which Zarr stores no chunk ─────────────────────────────────────
#
# Zarr writes no chunk that holds only the fill value.  Such arrays used to be
# left out of the file, with only a log warning.

FILLS = [
    ("int8", -5),
    ("int16", 0),
    ("int32", 7),
    ("int64", -(2**62)),
    ("uint8", 0),
    ("uint16", 65535),
    ("uint32", 1),
    ("uint64", 2**63),
    ("float32", 0.0),
    ("float32", np.nan),
    ("float64", 1.5),
    ("float64", np.inf),
    ("float64", -np.inf),
]


def _create(store, name="x", **options):
    options.setdefault("attributes", {"name": name, "units": "K"})
    return zarr.open_group(store=store).create_array(name, **options)


def _read_back(path: str, name: str = "x"):
    """The array as a reader of the file finds it through the store."""
    with TensogramStore(path, mode="r") as store:
        array = zarr.open_group(store=store, mode="r")[name]
        return array[...], array.attrs.asdict()


def _assert_array(path: str, expected: np.ndarray, name: str = "x") -> None:
    values, attributes = _read_back(path, name)
    assert values.shape == expected.shape
    assert values.dtype == expected.dtype
    assert attributes["units"] == "K"
    np.testing.assert_array_equal(values, expected)


@pytest.mark.parametrize("written", [False, True], ids=["never-written", "written"])
@pytest.mark.parametrize(("dtype", "fill"), FILLS)
def test_array_of_fill_values_is_in_the_file(output_path: str, dtype, fill, written):
    expected = np.full((3, 4), fill, dtype=dtype)

    with TensogramStore(output_path, mode="w") as store:
        array = _create(store, shape=expected.shape, dtype=dtype, fill_value=fill)
        if written:
            array[:] = expected

    _assert_array(output_path, expected)


def test_filled_arrays_beside_written_ones(output_path: str):
    with TensogramStore(output_path, mode="w") as store:
        _create(store, "zeros", shape=(4,), dtype="float32", fill_value=0.0)
        ones = _create(
            store, "ones", shape=(4,), dtype="float32", fill_value=0.0, compressors=None
        )
        ones[:] = 1.0

    _assert_array(output_path, np.zeros(4, dtype="float32"), "zeros")
    _assert_array(output_path, np.ones(4, dtype="float32"), "ones")


def test_array_overwritten_with_the_fill_value(output_path: str):
    """Zarr then deletes the chunk it had stored."""
    with TensogramStore(output_path, mode="w") as store:
        array = _create(store, shape=(4,), dtype="int32", fill_value=0, compressors=None)
        array[:] = 5
        array[:] = 0

    _assert_array(output_path, np.zeros(4, dtype="int32"))


@pytest.mark.parametrize("fill", [np.nan, np.inf])
def test_partial_write_keeps_the_non_finite_fill_value(output_path: str, fill):
    with TensogramStore(output_path, mode="w") as store:
        array = _create(
            store, shape=(4,), chunks=(4,), dtype="float64", fill_value=fill, compressors=None
        )
        array[1:3] = 2.0

    _assert_array(output_path, np.array([fill, 2.0, 2.0, fill]))


def test_several_chunks_none_of_them_stored(output_path: str):
    with TensogramStore(output_path, mode="w") as store:
        _create(store, shape=(5, 6), chunks=(2, 4), dtype="int16", fill_value=3)

    _assert_array(output_path, np.full((5, 6), 3, dtype="int16"))


@pytest.mark.parametrize(
    ("shape", "chunks", "region"),
    [
        ((4,), (2,), slice(0, 2)),
        # The one stored chunk has as many values as the array, but other ones.
        ((2, 3), (3, 2), (slice(None), slice(0, 2))),
    ],
    ids=["fewer-bytes", "as-many-bytes"],
)
def test_several_chunks_partly_stored_are_refused(output_path: str, shape, chunks, region):
    def write() -> None:
        with TensogramStore(output_path, mode="w") as store:
            array = _create(store, shape=shape, chunks=chunks, dtype="float32", compressors=None)
            array[region] = 1.0

    with pytest.raises(ValueError, match="single-chunk"):
        write()


@pytest.mark.parametrize(("value", "expected"), [(None, 0.0), (0.0, 0.0), (7.0, 7.0)])
def test_zero_dimensional_array(output_path: str, value, expected):
    with TensogramStore(output_path, mode="w") as store:
        array = _create(store, shape=(), dtype="float32", fill_value=0.0, compressors=None)
        if value is not None:
            array[()] = value

    _assert_array(output_path, np.array(expected, dtype="float32"))


@pytest.mark.parametrize("shape", [(0,), (0, 3)])
def test_empty_array(output_path: str, shape):
    with TensogramStore(output_path, mode="w") as store:
        _create(store, shape=shape, dtype="float32")

    _assert_array(output_path, np.zeros(shape, dtype="float32"))


@pytest.mark.parametrize(
    "encoding",
    [
        {"name": "default", "separator": "."},
        {"name": "v2", "separator": "."},
        {"name": "v2", "separator": "/"},
    ],
    ids=["default-dot", "v2-dot", "v2-slash"],
)
def test_chunk_under_any_chunk_key_encoding(output_path: str, encoding):
    expected = np.arange(6, dtype="float32").reshape(2, 3)

    with TensogramStore(output_path, mode="w") as store:
        array = _create(
            store,
            shape=expected.shape,
            chunks=expected.shape,
            dtype="float32",
            compressors=None,
            chunk_key_encoding=encoding,
        )
        array[:] = expected

    _assert_array(output_path, expected)


def test_appending_changed_attributes_keeps_the_data(output_path: str):
    """The array's chunk is then the one the file already holds, not a filled one."""
    with TensogramStore(output_path, mode="w") as store:
        array = _create(store, shape=(3,), dtype="int32", compressors=None)
        array[:] = [1, 2, 3]

    with TensogramStore(output_path, mode="a") as store:
        zarr.open_group(store=store, mode="a")["x"].attrs["units"] = "degC"

    with tensogram.TensogramFile.open(output_path) as file:
        meta, [(_, values)] = file.decode_message(1)
    assert meta.base[0]["units"] == "degC"
    np.testing.assert_array_equal(values, [1, 2, 3])


@pytest.mark.parametrize("dtype", ["bool", "float16", "complex64"])
def test_unsupported_dtype_is_an_error_without_a_chunk_too(output_path: str, dtype):
    def write() -> None:
        with TensogramStore(output_path, mode="w") as store:
            _create(store, shape=(3,), dtype=dtype)

    with pytest.raises(ValueError, match=r"unsupported Zarr dtype|must be a numpy array"):
        write()


def _peak_memory_of_writing(path: str, value: float | None) -> int:
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        before = tracemalloc.get_traced_memory()[0]
        with TensogramStore(path, mode="w") as store:
            array = _create(
                store,
                shape=(128 * 1024,),  # 1 MiB
                chunks=(128 * 1024,),
                dtype="float64",
                fill_value=0.0,
                compressors=None,
            )
            if value is not None:
                array[:] = value
        return tracemalloc.get_traced_memory()[1] - before
    finally:
        if not was_tracing:
            tracemalloc.stop()


def test_filled_array_takes_no_more_memory_than_a_written_one(output_path: str):
    written = _peak_memory_of_writing(output_path, 1.0)

    assert _peak_memory_of_writing(output_path, None) <= written
