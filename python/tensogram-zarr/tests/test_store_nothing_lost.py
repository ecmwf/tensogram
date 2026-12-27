# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""A write through the store is in the file as written, or it is an error."""

from __future__ import annotations

import gc
import logging
import pickle

import numpy as np
import pytest
import tensogram
import zarr
from tensogram_zarr import TensogramStore
from zarr.core.buffer import default_buffer_prototype
from zarr.core.group import GroupMetadata
from zarr.core.sync import sync
from zarr.storage import MemoryStore


def _write(path: str, create, mode: str = "w") -> None:
    with TensogramStore(path, mode=mode) as store:
        create(zarr.open_group(store=store, mode=mode))


def _message(path: str, index: int = 0):
    """The message's metadata and its arrays by name."""
    with tensogram.TensogramFile.open(path) as file:
        meta, objects = file.decode_message(index)
    return meta, {
        base.get("name", i): values
        for i, (base, (_, values)) in enumerate(zip(meta.base, objects, strict=True))
    }


def _messages(path: str) -> int:
    with tensogram.TensogramFile.open(path) as file:
        return len(file)


def _assert_written(path: str, expected: np.ndarray) -> None:
    values = _message(path)[1]["x"]
    assert values.shape == expected.shape
    assert values.dtype == expected.dtype
    np.testing.assert_array_equal(values, expected)


# ── Chunks that zarr's codecs have encoded ───────────────────────────────────


def _array(data: np.ndarray, **options):
    def create(root) -> None:
        options.setdefault("chunks", data.shape)
        array = root.create_array(
            "x", shape=data.shape, dtype=data.dtype, attributes={"name": "x"}, **options
        )
        array[...] = data

    return create


VALUES = np.arange(24, dtype="int32").reshape(2, 3, 4)

CODECS = {
    "zarr-defaults": {},
    "zstd": {"compressors": zarr.codecs.ZstdCodec(level=5)},
    "gzip": {"compressors": zarr.codecs.GzipCodec()},
    "blosc": {"compressors": zarr.codecs.BloscCodec()},
    "crc32c-after-zstd": {"compressors": [zarr.codecs.ZstdCodec(), zarr.codecs.Crc32cCodec()]},
    "big-endian": {"serializer": zarr.codecs.BytesCodec(endian="big")},
    "transpose": {"filters": [zarr.codecs.TransposeCodec(order=(2, 0, 1))]},
    "two-transposes": {
        "filters": [
            zarr.codecs.TransposeCodec(order=(1, 0, 2)),
            zarr.codecs.TransposeCodec(order=(0, 2, 1)),
        ]
    },
    "sharded": {"chunks": (1, 3, 2), "shards": (2, 3, 4)},
    "chunk-larger-than-the-array": {"chunks": (4, 4, 4)},
    "chunk-larger-uncompressed": {"chunks": (4, 4, 4), "compressors": None},
}


@pytest.mark.parametrize("codecs", CODECS)
def test_values_are_what_the_codecs_encode(output_path: str, codecs: str):
    _write(output_path, _array(VALUES, **CODECS[codecs]))

    _assert_written(output_path, VALUES)


def test_chunk_that_compresses_to_its_raw_size(output_path: str):
    """18 bytes that zstd packs into 18 bytes: they used to be stored packed."""
    data = np.array([1] * 17 + [37], dtype="uint8")
    packed = zarr.storage.MemoryStore()
    zarr.create_array(packed, name="x", data=data, chunks=data.shape)
    chunk = sync(packed.get("x/c/0", default_buffer_prototype()))
    assert len(chunk) == data.nbytes, "zarr's default no longer gives the case"

    _write(output_path, _array(data))

    _assert_written(output_path, data)


def test_shard_with_chunks_that_were_never_written(output_path: str):
    def create(root) -> None:
        array = root.create_array(
            "x",
            shape=(8,),
            chunks=(2,),
            shards=(8,),
            dtype="float64",
            fill_value=np.nan,
            attributes={"name": "x"},
        )
        array[2:4] = 1.0

    _write(output_path, create)

    expected = np.full(8, np.nan)
    expected[2:4] = 1.0
    _assert_written(output_path, expected)


@pytest.mark.parametrize("compression", ["zstd", "lz4"])
def test_compression_in_the_file_is_asked_for_by_attribute(output_path: str, compression: str):
    data = np.zeros(1000, dtype="float64")

    with TensogramStore(output_path, mode="w") as store:
        zarr.create_array(
            store,
            name="x",
            data=data,
            attributes={"name": "x", "_tensogram_compression": compression},
        )

    with tensogram.TensogramFile.open(output_path) as file:
        _meta, [(descriptor, values)] = file.decode_message(0)
    assert descriptor.compression == compression
    np.testing.assert_array_equal(values, data)


def test_the_most_natural_call(output_path: str):
    data = np.linspace(0.0, 1.0, 100)

    with TensogramStore(output_path, mode="w") as store:
        zarr.create_array(store, name="x", data=data, attributes={"name": "x"})

    _assert_written(output_path, data)


# ── Mode "a": what the file holds cannot change ──────────────────────────────


@pytest.fixture
def held(output_path: str) -> str:
    """A file with one array, ``x``."""
    _write(output_path, _array(np.array([1, 2, 3], dtype="int32"), compressors=None))
    return output_path


def _overwrite(root) -> None:
    root.create_array("x", shape=(2,), dtype="int32", overwrite=True)


def _resize_and_write(root) -> None:
    root["x"].resize((5,))
    root["x"][:] = 9


CHANGES = {
    "write": lambda root: root["x"].__setitem__(slice(None), [7, 8, 9]),
    "write-one": lambda root: root["x"].__setitem__(0, 7),
    "write-fill-value": lambda root: root["x"].__setitem__(slice(None), 0),
    "attributes-then-write": lambda root: (
        root["x"].attrs.update({"units": "K"}),
        root["x"].__setitem__(slice(None), 9),
    ),
    "resize-and-write": _resize_and_write,
    "shrink": lambda root: root["x"].resize((2,)),
    "delete": lambda root: root.__delitem__("x"),
    "overwrite": _overwrite,
}


@pytest.mark.parametrize("zarr_mode", ["a", "r+"])
@pytest.mark.parametrize("change", CHANGES)
def test_changing_what_the_file_holds_is_an_error(held: str, change: str, zarr_mode: str):
    def write() -> None:
        with TensogramStore(held, mode="a") as store:
            CHANGES[change](zarr.open_group(store=store, mode=zarr_mode))

    with pytest.raises(ValueError, match="mode 'a'"):
        write()

    np.testing.assert_array_equal(_message(held)[1]["x"], [1, 2, 3])


def test_replacing_the_group_is_an_error(held: str):
    def write() -> None:
        with TensogramStore(held, mode="a") as store:
            zarr.open_group(store=store, mode="w")

    with pytest.raises(ValueError, match="mode 'a'"):
        write()

    assert _messages(held) == 1


def test_an_array_can_be_added_and_changed_until_the_store_closes(held: str):
    def create(root) -> None:
        array = root.create_array("y", shape=(2,), dtype="int32", attributes={"name": "y"})
        array[:] = 1
        array[:] = [5, 6]
        root.create_array("z", shape=(1,), dtype="int32")
        del root["z"]

    _write(held, create, mode="a")

    assert _messages(held) == 2
    np.testing.assert_array_equal(_message(held, 1)[1]["y"], [5, 6])
    assert len(_message(held, 1)[1]) == 1


def test_attributes_of_an_empty_array_the_file_holds(output_path: str):
    _write(output_path, _array(np.zeros((0, 3), dtype="float32"), chunks=(1, 3)))

    _write(output_path, lambda root: root["x"].attrs.update({"units": "K"}), mode="a")

    assert _message(output_path, 1)[1]["x"].shape == (0, 3)


def test_group_attributes_alone_are_appended(held: str):
    _write(held, lambda root: root.attrs.update({"title": "t"}), mode="a")

    meta, arrays = _message(held, 1)
    assert meta.extra["title"] == "t"
    assert arrays == {}


def test_a_group_with_nothing_in_it_leaves_an_existing_file(held: str):
    """A script that stops before it writes anything does not empty the file."""
    _write(held, lambda root: None)

    np.testing.assert_array_equal(_message(held)[1]["x"], [1, 2, 3])


def test_zarr_mode_r_plus_on_a_read_only_store_is_an_error(held: str):
    with TensogramStore(held, mode="r") as store, pytest.raises(ValueError, match="read-only"):
        zarr.open_group(store=store, mode="r+")


def test_the_store_has_no_mode_r_plus(held: str):
    with pytest.raises(ValueError, match="invalid mode"):
        TensogramStore(held, mode="r+")


# ── Other writes that could be lost ──────────────────────────────────────────


def test_group_attributes_without_arrays_are_written(output_path: str):
    _write(output_path, lambda root: root.attrs.update({"title": "t"}))

    meta, arrays = _message(output_path)
    assert meta.extra["title"] == "t"
    assert arrays == {}


ROOT_ARRAYS = {
    "create_array": lambda store: zarr.create_array(store, shape=(3,), dtype="int32"),
    "save": lambda store: zarr.save(store, np.arange(3)),
    "open": lambda store: zarr.open(store, mode="w", shape=(3,), dtype="int32"),
}


@pytest.mark.parametrize("create", ROOT_ARRAYS)
def test_array_at_the_root_of_the_store_is_an_error(output_path: str, create: str):
    with TensogramStore(output_path, mode="w") as store, pytest.raises(ValueError, match="name"):
        ROOT_ARRAYS[create](store)


def test_array_in_a_nested_group_is_written(output_path: str):
    def create(root) -> None:
        array = root.create_group("g").create_array(
            "x", shape=(2,), dtype="int32", attributes={"name": "x"}
        )
        array[:] = [1, 2]

    _write(output_path, create)

    _assert_written(output_path, np.array([1, 2], dtype="int32"))


def test_attributes_of_a_nested_group_are_an_error(output_path: str):
    def write() -> None:
        _write(output_path, lambda root: root.create_group("g", attributes={"units": "K"}))

    with pytest.raises(ValueError, match="group 'g'"):
        write()


@pytest.mark.parametrize("name", ["base", "extra", "_extra_", "_reserved_", "_tensogram_mine"])
def test_group_attribute_under_a_name_the_store_uses_is_an_error(output_path: str, name: str):
    def write() -> None:
        _write(output_path, lambda root: root.attrs.update({name: "mine"}))

    with pytest.raises(ValueError, match=name):
        write()


@pytest.mark.parametrize("name", ["_reserved_", "_tensogram_mine"])
def test_array_attribute_under_a_name_the_store_uses_is_an_error(output_path: str, name: str):
    def write() -> None:
        _write(
            output_path,
            lambda root: root.create_array("x", shape=(1,), dtype="int32", attributes={name: 1}),
        )

    with pytest.raises(ValueError, match=name):
        write()


def test_attributes_of_a_copy_leave_out_what_reading_added(held: str, tmp_path):
    """The new file has its own: a copied value would be dropped."""
    with TensogramStore(held, mode="r") as store:
        source = zarr.open_group(store=store, mode="r")
        group_attributes = source.attrs.asdict()
        array_attributes = source["x"].attrs.asdict()
    copy = str(tmp_path / "copy.tgm")

    def create(root) -> None:
        root.attrs.update(group_attributes)
        root.create_array("x", shape=(1,), dtype="int32", attributes=array_attributes)

    with pytest.raises(ValueError, match="_tensogram_"):
        _write(copy, create)

    added = {"_tensogram_wire_version", "_tensogram_variables", "_tensogram_hash"}
    group_attributes = {k: v for k, v in group_attributes.items() if k not in added}
    array_attributes = {k: v for k, v in array_attributes.items() if k not in added}
    _write(copy, create)

    assert _message(copy)[0].base[0]["name"] == "x"


def test_dimension_names_are_written_and_read_back(output_path: str):
    _write(
        output_path,
        _array(VALUES, dimension_names=["step", "lat", "lon"]),
    )

    assert _message(output_path)[0].base[0]["dim_names"] == ["step", "lat", "lon"]
    with TensogramStore(output_path, mode="r") as store:
        array = zarr.open_group(store=store, mode="r")["x"]
        assert array.metadata.dimension_names == ("step", "lat", "lon")


def test_dimension_names_that_contradict_dim_names_are_an_error(output_path: str):
    def write() -> None:
        with TensogramStore(output_path, mode="w") as store:
            zarr.open_group(store=store).create_array(
                "x",
                shape=(1,),
                dtype="int32",
                dimension_names=["a"],
                attributes={"dim_names": ["b"]},
            )

    with pytest.raises(ValueError, match="dim_names"):
        write()


def test_xarray_dataset_written_to_the_store(output_path: str):
    xr = pytest.importorskip("xarray")
    dataset = xr.Dataset(
        {"t": (("y", "x"), np.arange(6.0).reshape(2, 3), {"name": "t", "units": "K"})},
        attrs={"title": "d"},
    )

    with TensogramStore(output_path, mode="w") as store:
        dataset.to_zarr(store, consolidated=False)

    with TensogramStore(output_path, mode="r") as store:
        read = xr.open_zarr(store, consolidated=False).load()
    assert read["t"].dims == ("y", "x")
    np.testing.assert_array_equal(read["t"].values, dataset["t"].values)
    assert read["t"].attrs["units"] == "K"
    assert read.attrs["title"] == "d"


@pytest.mark.parametrize(
    "change",
    [
        lambda array: array.__setitem__(slice(None), [4, 5, 6]),
        lambda array: array.__setitem__(slice(None), 0),
        lambda array: array.attrs.update({"units": "K"}),
    ],
    ids=["data", "fill-value", "attributes"],
)
def test_writing_after_close_is_an_error(output_path: str, change):
    with TensogramStore(output_path, mode="w") as store:
        array = zarr.open_group(store=store).create_array("x", shape=(3,), dtype="int32")
        array[:] = [1, 2, 3]

    with pytest.raises(ValueError, match="closed"):
        change(array)


@pytest.mark.parametrize("mode", ["w", "a"])
def test_writable_store_cannot_be_pickled(held: str, mode: str):
    """The copy, in another process say, would collect writes that no one flushes."""
    with pytest.raises(TypeError, match="pickle"):
        pickle.dumps(TensogramStore(held, mode=mode))


def test_read_only_store_can_be_pickled(held: str):
    assert pickle.loads(pickle.dumps(TensogramStore(held, mode="r"))) == TensogramStore(held)


def _write_and_forget(path: str) -> None:
    store = TensogramStore(path, mode="w")
    zarr.open_group(store=store).create_array("x", shape=(1,), dtype="int32")


def test_store_that_is_never_closed_says_so(output_path: str, caplog):
    with caplog.at_level(logging.ERROR, logger="tensogram_zarr"):
        _write_and_forget(output_path)
        gc.collect()

    assert "never reached the file" in caplog.text


# ── Grids and chunks ─────────────────────────────────────────────────────────


def _write_uneven_chunks(path: str, chunks: tuple, compressors) -> None:
    with TensogramStore(path, mode="w") as store:
        array = zarr.open_group(store=store).create_array(
            "x", shape=(3, 4), chunks=chunks, dtype="int32", compressors=compressors
        )
        array[:2] = [[1, 2, 3, 4], [5, 6, 7, 8]]


@pytest.mark.skipif(
    not hasattr(zarr.core.metadata.v3, "RectilinearChunkGridMetadata"),
    reason="this Zarr has no rectilinear grids",
)
@pytest.mark.parametrize("compressors", ["auto", None])
def test_rectilinear_grid_is_an_error(output_path: str, compressors):
    with (
        zarr.config.set({"array.rectilinear_chunks": True}),
        pytest.raises(ValueError, match="chunk grid"),
    ):
        _write_uneven_chunks(output_path, ((1, 2), (4,)), compressors)


@pytest.mark.parametrize("compressors", ["auto", None])
def test_padded_chunk_is_not_taken_for_the_array(output_path: str, compressors):
    """Its first chunk has as many values as the array, but other ones.

    Which grid these chunks make, and whether Zarr takes them at all, differs
    between Zarr releases; each way it is an error.
    """
    with (
        zarr.config.set({"array.rectilinear_chunks": True}),
        pytest.raises((ValueError, TypeError), match=r"chunk|iterable"),
    ):
        _write_uneven_chunks(output_path, ((2, 1), 6), compressors)


@pytest.mark.parametrize("size", [2, 0])
def test_chunk_left_outside_the_array_by_a_resize_is_an_error(output_path: str, size: int):
    """What was resized away must not come back in place of the fill value."""

    def write() -> None:
        with TensogramStore(output_path, mode="w") as store:
            array = zarr.open_group(store=store).create_array(
                "x", shape=(4,), chunks=(2,), dtype="int32", compressors=None
            )
            array[2:] = [3, 4]
            # ``async_array`` is ``_async_array`` in older Zarr releases.
            inner = array.async_array if hasattr(array, "async_array") else array._async_array
            sync(inner.resize((size,), delete_outside_chunks=False))

    with pytest.raises(ValueError, match="x/c/1"):
        write()


@pytest.mark.parametrize("another", [False, True], ids=["alone", "beside-another"])
def test_write_through_a_deleted_array_is_an_error(output_path: str, another: bool):
    with TensogramStore(output_path, mode="w") as store:
        root = zarr.open_group(store=store)
        array = root.create_array("x", shape=(3,), dtype="int32")
        if another:
            root.create_array("y", data=np.arange(3))
        del root["x"]

        with pytest.raises(ValueError, match="no array"):
            array[:] = 9


def test_key_that_belongs_to_no_array_is_an_error(output_path: str):
    text = default_buffer_prototype().buffer.from_bytes(b"text")
    with (
        TensogramStore(output_path, mode="w") as store,
        pytest.raises(ValueError, match="no array"),
    ):
        sync(store.set("notes", text))


# ── Attributes that reading adds ─────────────────────────────────────────────


@pytest.mark.parametrize(
    ("name", "value"),
    [("_tensogram_variables", ["mine"]), ("_tensogram_wire_version", 99)],
)
def test_group_attribute_added_by_reading_cannot_be_given(output_path: str, name, value):
    with pytest.raises(ValueError, match=name):
        _write(output_path, lambda root: root.attrs.update({name: value}))


@pytest.mark.parametrize(
    ("name", "value"),
    [("_tensogram_params", {"zstd_level": 19}), ("_tensogram_hash", "mine")],
)
def test_array_attribute_added_by_reading_cannot_be_given(output_path: str, name, value):
    with pytest.raises(ValueError, match=name):
        _write(
            output_path,
            lambda root: root.create_array(
                "x", shape=(1,), dtype="int32", attributes={name: value}
            ),
        )


@pytest.fixture
def held_with_parameters(output_path: str) -> str:
    descriptor = {"type": "ntensor", "shape": [3], "dtype": "int32", "mine": 1}
    with tensogram.TensogramFile.create(output_path) as file:
        file.append({"base": [{"name": "x"}]}, [(descriptor, np.arange(3, dtype="int32"))])
    return output_path


@pytest.mark.parametrize(
    "change",
    [
        lambda root: root.attrs.update({"_tensogram_variables": ["y"]}),
        lambda root: root.attrs.update({"_tensogram_wire_version": 99}),
        lambda root: root["x"].attrs.update({"_tensogram_params": {"mine": 2}}),
        lambda root: root["x"].attrs.update({"_tensogram_hash": "other"}),
    ],
    ids=["variables", "wire-version", "params", "hash"],
)
def test_changing_an_attribute_added_by_reading_is_an_error(held_with_parameters: str, change):
    with pytest.raises(ValueError, match="_tensogram_"):
        _write(held_with_parameters, change, mode="a")


def test_unchanged_attributes_added_by_reading_are_accepted(held_with_parameters: str):
    """Zarr writes all of an array's attributes when one of them changes."""

    def change(root) -> None:
        assert root["x"].attrs["_tensogram_params"] == {"mine": 1}
        root["x"].attrs["units"] = "K"
        root.attrs["title"] = "t"

    _write(held_with_parameters, change, mode="a")

    meta, arrays = _message(held_with_parameters, 1)
    assert meta.base[0]["units"] == "K"
    assert meta.extra["title"] == "t"
    np.testing.assert_array_equal(arrays["x"], [0, 1, 2])


# ── Inside an array ──────────────────────────────────────────────────────────


def _store_values(path: str, message: int = 0) -> dict[str, list]:
    """The values of every array of a message, under its path in the store."""
    with TensogramStore(path, message_index=message) as store:
        root = zarr.open_group(store=store, mode="r")
        return {
            name: node[...].tolist()
            for name, node in root.members(max_depth=None)
            if isinstance(node, zarr.Array)
        }


def _session(path: str, mode: str) -> tuple[TensogramStore, zarr.Group]:
    """A store that writes a new file, or one that adds to a file with the array ``old``."""
    if mode == "a":
        _write(path, lambda root: root.create_array("old", data=np.zeros(1)))
    store = TensogramStore(path, mode=mode)
    return store, zarr.open_group(store=store, mode=mode)


def _written_by_session(path: str, mode: str) -> dict[str, list]:
    return _store_values(path, message=1 if mode == "a" else 0)


def _array_metadata():
    """An array of two values, both its fill value 5."""
    return zarr.create_array(MemoryStore(), shape=(2,), dtype="f8", fill_value=5).metadata


def _hierarchy(root, nodes: dict) -> None:
    list(root.create_hierarchy(nodes, overwrite=True))


CREATING_INSIDE_AN_ARRAY = {
    "create_group": lambda store, root: root.create_group("g/x/c", overwrite=True),
    "create_array": lambda store, root: root.create_array(
        "g/x/c", shape=(2,), dtype="f8", overwrite=True
    ),
    "from-the-group": lambda store, root: root["g"].create_group("x/c", overwrite=True),
    "open_group": lambda store, root: zarr.open_group(store, path="g/x/c", mode="w"),
    "open_array": lambda store, root: zarr.open_array(store, path="g/x/c", mode="w", shape=(2,)),
    "hierarchy-group": lambda store, root: _hierarchy(root, {"g/x/c": GroupMetadata()}),
    "hierarchy-array": lambda store, root: _hierarchy(root, {"g/x/c": _array_metadata()}),
    "hierarchy-deeper": lambda store, root: _hierarchy(root, {"g/x/y/z": _array_metadata()}),
}

DELETING_INSIDE_AN_ARRAY = {
    "del": lambda store, root: root.__delitem__("g/x/c"),
    "del-chunk": lambda store, root: root.__delitem__("g/x/c/0"),
    "delete_dir": lambda store, root: sync(store.delete_dir("g/x/c")),
}

# Zarr refuses most of them itself; the store does where Zarr reports success.
REFUSED = "is an array|inside the array"


@pytest.mark.parametrize("mode", ["w", "a"])
@pytest.mark.parametrize(
    "attempt", CREATING_INSIDE_AN_ARRAY.values(), ids=CREATING_INSIDE_AN_ARRAY.keys()
)
def test_creating_inside_an_array_is_an_error(output_path: str, attempt, mode: str):
    store, root = _session(output_path, mode)
    with store:
        root.create_array("g/x", data=np.array([1.0, 2.0, 3.0]))
        with pytest.raises(ValueError, match=REFUSED):
            attempt(store, root)
        assert root["g/x"][...].tolist() == [1.0, 2.0, 3.0]

    assert _written_by_session(output_path, mode) == {"g/x": [1.0, 2.0, 3.0]}


@pytest.mark.parametrize("mode", ["w", "a"])
@pytest.mark.parametrize(
    "attempt", DELETING_INSIDE_AN_ARRAY.values(), ids=DELETING_INSIDE_AN_ARRAY.keys()
)
def test_deleting_inside_an_array_deletes_nothing(output_path: str, attempt, mode: str):
    store, root = _session(output_path, mode)
    with store:
        root.create_array("g/x", data=np.array([1.0, 2.0, 3.0]))
        attempt(store, root)
        assert root["g/x"][...].tolist() == [1.0, 2.0, 3.0]

    assert _written_by_session(output_path, mode) == {"g/x": [1.0, 2.0, 3.0]}


@pytest.mark.parametrize(
    "attempt", CREATING_INSIDE_AN_ARRAY.values(), ids=CREATING_INSIDE_AN_ARRAY.keys()
)
def test_creating_inside_an_array_that_the_file_holds_is_an_error(output_path: str, attempt):
    _write(output_path, lambda root: root.create_array("g/x", data=np.arange(3.0)))

    with TensogramStore(output_path, mode="a") as store:
        root = zarr.open_group(store=store, mode="a")
        with pytest.raises(ValueError, match=REFUSED):
            attempt(store, root)
        assert root["g/x"][...].tolist() == [0.0, 1.0, 2.0]

    assert _messages(output_path) == 1
    assert _store_values(output_path) == {"g/x": [0.0, 1.0, 2.0]}


# The nodes that take the place of the array ``g/x``, by the kind of the child.
REPLACEMENTS = {
    "array-child": (lambda: {"g/x": GroupMetadata(), "g/x/y": _array_metadata()}, [5.0, 5.0]),
    "group-child": (lambda: {"g/x": GroupMetadata(), "g/x/y": GroupMetadata()}, None),
}


def _in_order(nodes: dict, order: str) -> dict:
    return nodes if order == "parent-first" else dict(reversed(nodes.items()))


@pytest.mark.parametrize("mode", ["w", "a"])
@pytest.mark.parametrize("order", ["parent-first", "child-first"])
@pytest.mark.parametrize("kind", REPLACEMENTS)
def test_array_replaced_together_with_new_children(
    output_path: str, kind: str, order: str, mode: str
):
    nodes, child_values = REPLACEMENTS[kind]
    store, root = _session(output_path, mode)
    with store:
        root.create_array("g/x", data=np.array([1.0, 2.0, 3.0]))
        root.create_array("kept", data=np.ones(1))
        _hierarchy(root, _in_order(nodes(), order))
        assert isinstance(root["g/x"], zarr.Group)
        assert "y" in root["g/x"]

    child = {} if child_values is None else {"g/x/y": child_values}
    assert _written_by_session(output_path, mode) == {**child, "kept": [1.0]}


@pytest.mark.parametrize("order", ["parent-first", "child-first"])
@pytest.mark.parametrize("kind", REPLACEMENTS)
def test_array_that_the_file_holds_is_not_replaced(output_path: str, kind: str, order: str):
    nodes, _ = REPLACEMENTS[kind]
    _write(output_path, lambda root: root.create_array("g/x", data=np.arange(3.0)))

    with TensogramStore(output_path, mode="a") as store:
        root = zarr.open_group(store=store, mode="a")
        with pytest.raises(ValueError, match="cannot remove or replace"):
            _hierarchy(root, _in_order(nodes(), order))

    assert _messages(output_path) == 1
    assert _store_values(output_path) == {"g/x": [0.0, 1.0, 2.0]}


@pytest.mark.parametrize("key", ["g/x/c", "g/x/c/zarr.json"])
def test_deleting_a_key_the_array_does_not_have_keeps_its_values(output_path: str, key: str):
    with TensogramStore(output_path, mode="w") as store:
        root = zarr.open_group(store=store, mode="w")
        root.create_array("g/x", data=np.arange(3.0))
        sync(store.delete(key))

    assert _store_values(output_path) == {"g/x": [0.0, 1.0, 2.0]}


def _write_only_fill_values(root) -> None:
    root["g/x"][...] = 0.0


def _write_values_again(root) -> None:
    root["g/x"][...] = 0.0
    root["g/x"][...] = [7.0, 8.0, 9.0]


def _replace_by_hierarchy(root) -> None:
    group = GroupMetadata()
    list(root.create_hierarchy({"g/x": group, "g/x/y": group}, overwrite=True))


@pytest.mark.parametrize("mode", ["w", "a"])
@pytest.mark.parametrize(
    ("change", "left"),
    [
        (_write_only_fill_values, {"g/x": [0.0, 0.0, 0.0]}),
        (_write_values_again, {"g/x": [7.0, 8.0, 9.0]}),
        (lambda root: root["g/x"].resize((2,)), {"g/x": [1.0, 2.0]}),
        (lambda root: root["g/x"].resize((4,)), {"g/x": [1.0, 2.0, 3.0, 0.0]}),
        (
            lambda root: root.create_array("g/x", data=np.array([5.0]), overwrite=True),
            {"g/x": [5.0]},
        ),
        (lambda root: root.create_group("g/x", overwrite=True), {}),
        (_replace_by_hierarchy, {}),
        (lambda root: root.__delitem__("g/x"), {}),
        (lambda root: root.__delitem__("g"), {}),
    ],
    ids=[
        "fill",
        "values",
        "shrink",
        "grow",
        "overwrite",
        "group",
        "hierarchy",
        "delete",
        "delete-group",
    ],
)
def test_the_whole_array_can_still_be_changed(output_path: str, change, left: dict, mode: str):
    store, root = _session(output_path, mode)
    with store:
        # The chunk leaves room to grow: an array of the file has one chunk.
        root.create_array("g/x", data=np.array([1.0, 2.0, 3.0]), chunks=(4,))
        root.create_array("kept", data=np.ones(1))
        change(root)

    assert _written_by_session(output_path, mode) == {**left, "kept": [1.0]}
