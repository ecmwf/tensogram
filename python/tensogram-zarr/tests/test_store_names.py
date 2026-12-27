# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""An array written through the store is read back under the name it was written with."""

from __future__ import annotations

import logging

import numpy as np
import pytest
import tensogram
import zarr
from tensogram_zarr import TensogramStore
from zarr.core.buffer import default_buffer_prototype
from zarr.core.sync import sync

PATH_KEY = "_tensogram_path"
DEEPEST = "/".join("a" * 32)  # as many names as a path may have
LONGEST = "\u00e9" * 512  # as many bytes of UTF-8 as a path may have


def _write(path: str, arrays: dict[str, np.ndarray], mode: str = "w", **attributes) -> None:
    with TensogramStore(path, mode=mode) as store:
        root = zarr.open_group(store=store, mode="a")
        for name, values in arrays.items():
            root.create_array(name, data=values, chunks=values.shape, attributes=attributes)


def _read(path: str, **options) -> dict[str, np.ndarray]:
    """The values of every array of a file, under its path in the store."""
    with TensogramStore(path, mode="r", **options) as store:
        root = zarr.open_group(store=store, mode="r")
        return {
            name: node[...]
            for name, node in root.members(max_depth=None)
            if isinstance(node, zarr.Array)
        }


def _assert_arrays(path: str, expected: dict[str, np.ndarray], **options) -> None:
    found = _read(path, **options)
    assert sorted(found) == sorted(expected)
    for name, values in expected.items():
        np.testing.assert_array_equal(found[name], values)


def _base(path: str, message: int = 0) -> list[dict]:
    with tensogram.TensogramFile.open(path) as file:
        meta, _ = tensogram.decode_descriptors(file.read_message(message))
    return meta.base


def _foreign_file(path: str, base: list[dict]) -> None:
    """A file of another writer: object ``i`` holds the value ``i``."""
    objects = [
        ({"type": "ntensor", "shape": [2], "dtype": "float32"}, np.full(2, i, dtype=np.float32))
        for i in range(len(base))
    ]
    with tensogram.TensogramFile.create(path) as file:
        file.append({"base": base}, objects)


def _values_by_name(path: str, **options) -> dict[str, float]:
    return {name: float(values[0]) for name, values in _read(path, **options).items()}


@pytest.mark.parametrize(
    "names",
    [
        ["temperature"],
        ["g/x"],
        ["a/x", "b/x"],
        ["x", "g/x", "g/h/x"],
        ["é ü/日本", " ", "c", "__x", "x", "X"],
        ["zarr.json/x", "g/zarr.json", "y"],
    ],
)
def test_arrays_come_back_under_their_names(output_path: str, names: list[str]):
    arrays = {name: np.arange(3.0) + 10 * i for i, name in enumerate(names)}
    _write(output_path, arrays)
    _assert_arrays(output_path, arrays)


def test_nested_array_is_in_its_groups(output_path: str):
    _write(output_path, {"g/h/x": np.arange(3.0)})

    with TensogramStore(output_path) as store:
        root = zarr.open_group(store=store, mode="r")
        assert list(root.group_keys()) == ["g"]
        assert list(root.array_keys()) == []
        assert list(root["g"].group_keys()) == ["h"]
        assert list(root["g/h"].array_keys()) == ["x"]
        np.testing.assert_array_equal(root["g"]["h"]["x"][...], np.arange(3.0))


def test_path_is_written_to_the_object_and_is_no_attribute(output_path: str):
    _write(output_path, {"g/x": np.arange(3.0)}, units="K")

    assert _base(output_path)[0][PATH_KEY] == "g/x"
    with TensogramStore(output_path) as store:
        attributes = dict(zarr.open_group(store=store, mode="r")["g/x"].attrs)
    assert attributes["units"] == "K"
    assert PATH_KEY not in attributes


def test_name_in_the_store_wins_over_the_name_attribute(output_path: str):
    _write(output_path, {"temperature": np.arange(3.0)}, name="other")

    with TensogramStore(output_path) as store:
        root = zarr.open_group(store=store, mode="r")
        assert list(root.array_keys()) == ["temperature"]
        assert root["temperature"].attrs["name"] == "other"
    assert _base(output_path)[0]["name"] == "other"


def test_variable_key_still_names_the_objects_that_have_it(output_path: str):
    with TensogramStore(output_path, mode="w") as store:
        root = zarr.open_group(store=store, mode="w")
        root.create_array("g/one", data=np.zeros(2), attributes={"mars": {"param": "2t"}})
        root.create_array("g/two", data=np.ones(2))

    assert sorted(_read(output_path, variable_key="mars.param")) == ["2t", "g/two"]
    assert sorted(_read(output_path)) == ["g/one", "g/two"]


def test_xarray_dataset_keeps_its_names(output_path: str):
    xr = pytest.importorskip("xarray")
    dataset = xr.Dataset(
        {
            "temperature": (("lat", "lon"), np.arange(6.0).reshape(2, 3), {"name": "t2m"}),
            "pressure": (("lat", "lon"), np.arange(6.0).reshape(2, 3) + 100),
        },
        coords={
            "lat": [10.0, 20.0],
            "lon": [1.0, 2.0, 3.0],
            "height": (("lat",), [5.0, 6.0]),
        },
    )
    with TensogramStore(output_path, mode="w") as store:
        dataset.to_zarr(store)

    with TensogramStore(output_path) as store:
        found = xr.open_zarr(store, consolidated=False).load()

    assert sorted(found.data_vars) == ["pressure", "temperature"]
    assert sorted(found.coords) == ["height", "lat", "lon"]
    assert found["temperature"].attrs["name"] == "t2m"
    for name in ("temperature", "pressure", "lat", "lon", "height"):
        assert found[name].dims == dataset[name].dims
        np.testing.assert_array_equal(found[name].values, dataset[name].values)


def test_xarray_dataset_in_a_group_keeps_its_names(output_path: str):
    xr = pytest.importorskip("xarray")
    dataset = xr.Dataset({"temperature": (("x",), np.arange(3.0))}, coords={"x": [1, 2, 3]})
    with TensogramStore(output_path, mode="w") as store:
        dataset.to_zarr(store, group="g")

    with TensogramStore(output_path) as store:
        found = xr.open_zarr(store, group="g", consolidated=False).load()

    xr.testing.assert_equal(found, dataset)


# -- mode "a" --------------------------------------------------------------


def test_append_adds_a_nested_array(output_path: str):
    _write(output_path, {"g/x": np.arange(3.0)})
    _write(output_path, {"g/y": np.arange(3.0) + 1, "new/z": np.arange(3.0) + 2}, mode="a")

    _assert_arrays(output_path, {"g/x": np.arange(3.0)})
    _assert_arrays(
        output_path,
        {"g/y": np.arange(3.0) + 1, "new/z": np.arange(3.0) + 2},
        message_index=1,
    )


def test_append_adds_a_name_that_another_group_has(output_path: str):
    _write(output_path, {"g/x": np.arange(3.0)})
    _write(output_path, {"h/x": np.arange(3.0) + 1, "x": np.arange(3.0) + 2}, mode="a")

    _assert_arrays(
        output_path,
        {"h/x": np.arange(3.0) + 1, "x": np.arange(3.0) + 2},
        message_index=1,
    )


@pytest.mark.parametrize("attributes_first", [False, True])
def test_append_refuses_new_values_of_a_nested_array(output_path: str, attributes_first: bool):
    _write(output_path, {"g/x": np.arange(3.0)})
    with open(output_path, "rb") as file:
        before = file.read()

    with TensogramStore(output_path, mode="a") as store:
        array = zarr.open_group(store=store, mode="a")["g/x"]
        if attributes_first:
            array.attrs["units"] = "K"
        with pytest.raises(ValueError, match="cannot change the values"):
            array[:] = np.arange(3.0) + 5

    if not attributes_first:
        with open(output_path, "rb") as file:
            assert file.read() == before
    else:
        _assert_arrays(output_path, {"g/x": np.arange(3.0)}, message_index=1)


def test_append_refuses_to_replace_or_delete_a_nested_array(output_path: str):
    _write(output_path, {"g/x": np.arange(3.0)})

    with TensogramStore(output_path, mode="a") as store:
        root = zarr.open_group(store=store, mode="a")
        with pytest.raises(ValueError, match="cannot remove or replace"):
            root.create_array("g/x", data=np.zeros(3), overwrite=True)
        with pytest.raises(ValueError, match="cannot remove or replace"):
            del root["g/x"]
        with pytest.raises(ValueError, match="cannot remove or replace"):
            del root["g"]

    _assert_arrays(output_path, {"g/x": np.arange(3.0)})


def test_append_overwrites_and_deletes_the_arrays_it_added(output_path: str):
    _write(output_path, {"g/x": np.arange(3.0)})

    with TensogramStore(output_path, mode="a") as store:
        root = zarr.open_group(store=store, mode="a")
        root.create_array("g/y", data=np.zeros(3))
        root.create_array("g/y", data=np.arange(3.0) + 7, overwrite=True)
        root.create_array("h/x", data=np.zeros(3))
        del root["h/x"]

    _assert_arrays(output_path, {"g/y": np.arange(3.0) + 7}, message_index=1)


def test_append_rewrites_a_nested_array_under_its_name(output_path: str):
    _write(output_path, {"g/x": np.arange(3.0)})

    with TensogramStore(output_path, mode="a") as store:
        zarr.open_group(store=store, mode="a")["g/x"].attrs["units"] = "K"

    _assert_arrays(output_path, {"g/x": np.arange(3.0)}, message_index=1)
    assert _base(output_path, 1)[0]["units"] == "K"


def test_append_writes_the_name_a_file_without_paths_is_read_with(output_path: str):
    _foreign_file(output_path, [{"mars": {"param": "2t"}}])

    with TensogramStore(output_path, mode="a") as store:
        zarr.open_group(store=store, mode="a")["2t"].attrs["units"] = "K"

    assert _base(output_path, 1)[0][PATH_KEY] == "2t"


# -- names that no file should hold ----------------------------------------


@pytest.mark.parametrize(
    ("written", "read"),
    [("a//b", "a/b"), ("/x", "x"), ("x/", "x"), ("a\\b", "a/b")],
)
def test_name_that_zarr_normalises(output_path: str, written: str, read: str):
    _write(output_path, {written: np.arange(3.0)})
    _assert_arrays(output_path, {read: np.arange(3.0)})


def test_name_that_no_file_can_hold_is_an_error(output_path: str):
    with TensogramStore(output_path, mode="w") as store:
        root = zarr.open_group(store=store, mode="w")
        with pytest.raises(ValueError, match="cannot name an array"):
            root.create_array("a\ud800", data=np.arange(3.0))


@pytest.mark.parametrize("name", ["", "/"])
def test_empty_name_is_an_error(output_path: str, name: str):
    with TensogramStore(output_path, mode="w") as store:
        root = zarr.open_group(store=store, mode="w")
        with pytest.raises(ValueError, match="exists in store"):
            root.create_array(name, data=np.arange(3.0))


@pytest.mark.parametrize("key", ["/zarr.json", "a//b/zarr.json", "../zarr.json", "a\\b/zarr.json"])
def test_key_that_is_no_path_is_an_error(output_path: str, key: str):
    document = (
        b'{"zarr_format":3,"node_type":"array","shape":[1],"data_type":"float64",'
        b'"chunk_grid":{"name":"regular","configuration":{"chunk_shape":[1]}},'
        b'"chunk_key_encoding":{"name":"default"},"codecs":[{"name":"bytes"}],'
        b'"fill_value":0.0,"attributes":{}}'
    )
    buffer = default_buffer_prototype().buffer.from_bytes(document)
    with (
        TensogramStore(output_path, mode="w") as store,
        pytest.raises(ValueError, match="cannot name an array"),
    ):
        sync(store.set(key, buffer))


@pytest.mark.parametrize("name", [DEEPEST, LONGEST], ids=["deepest", "longest"])
def test_name_at_the_limits_is_kept(output_path: str, name: str):
    _write(output_path, {name: np.arange(3.0)})
    _assert_arrays(output_path, {name: np.arange(3.0)})


@pytest.mark.parametrize("name", [DEEPEST + "/a", LONGEST + "a"], ids=["deeper", "longer"])
def test_name_beyond_the_limits_is_an_error(output_path: str, name: str):
    with TensogramStore(output_path, mode="w") as store:
        root = zarr.open_group(store=store, mode="w")
        with pytest.raises(ValueError, match="cannot name an array"):
            root.create_array(name, data=np.arange(3.0))


# -- files of other writers -------------------------------------------------


def test_stored_path_of_another_writer_names_the_object(output_path: str):
    _foreign_file(output_path, [{PATH_KEY: "g/x", "name": "other"}, {"name": "y"}])
    assert _values_by_name(output_path) == {"g/x": 0.0, "y": 1.0}


def test_objects_with_the_same_stored_path_are_all_there(output_path: str):
    _foreign_file(output_path, [{PATH_KEY: "g/x"}, {PATH_KEY: "g/x"}, {PATH_KEY: "g/x"}])
    assert _values_by_name(output_path) == {"g/x": 0.0, "g/x_1": 1.0, "g/x_2": 2.0}


def test_object_named_like_a_group_is_still_there(output_path: str):
    _foreign_file(output_path, [{"name": "g"}, {PATH_KEY: "g/x"}, {PATH_KEY: "g_1"}])
    assert _values_by_name(output_path) == {"g_2": 0.0, "g/x": 1.0, "g_1": 2.0}


@pytest.mark.parametrize(
    ("names", "expected"),
    [
        (["x", "x", "x_1"], ["x", "x_2", "x_1"]),
        (["x_1", "x", "x"], ["x_1", "x", "x_2"]),
        (["x", "x", "x_1", "x_1"], ["x", "x_2", "x_1", "x_1_1"]),
    ],
)
def test_suffix_takes_no_name_of_another_object(
    output_path: str, names: list[str], expected: list[str]
):
    _foreign_file(output_path, [{"name": name} for name in names])
    assert _values_by_name(output_path) == {name: float(i) for i, name in enumerate(expected)}


@pytest.mark.parametrize("stored", ["", "/x", "x/", "a//b", "..", "a/./b", "a\\b", 5])
def test_stored_path_that_is_no_path_is_ignored_with_a_warning(
    output_path: str, stored: object, caplog: pytest.LogCaptureFixture
):
    _foreign_file(output_path, [{PATH_KEY: stored, "name": "y"}])

    with caplog.at_level(logging.WARNING, logger="tensogram_zarr"):
        assert _values_by_name(output_path) == {"y": 0.0}
    assert PATH_KEY in caplog.text

    with TensogramStore(output_path) as store:
        assert PATH_KEY not in zarr.open_group(store=store, mode="r")["y"].attrs


@pytest.mark.parametrize(
    "stored",
    [DEEPEST + "/a", LONGEST + "a", "a/" * 10_000 + "a"],
    ids=["deeper", "longer", "much-longer"],
)
def test_stored_path_beyond_the_limits_is_ignored_with_a_warning(
    output_path: str, stored: str, caplog: pytest.LogCaptureFixture
):
    _foreign_file(output_path, [{PATH_KEY: stored, "name": "y"}])

    with caplog.at_level(logging.WARNING, logger="tensogram_zarr"):
        assert _values_by_name(output_path) == {"y": 0.0}
    assert PATH_KEY in caplog.text
    assert len(caplog.text) < 2000
