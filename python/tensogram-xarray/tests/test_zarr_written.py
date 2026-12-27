# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""Files that the Zarr store of ``tensogram-zarr`` wrote, opened in xarray."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from tensogram_xarray import DimensionGuessWarning, open_datasets

zarr = pytest.importorskip("zarr")
tensogram_zarr = pytest.importorskip("tensogram_zarr")


def _single(path):
    return [xr.open_dataset(path, engine="tensogram")]


def _merged(path):
    return [xr.open_dataset(path, engine="tensogram", merge_objects=True)]


def _single_dask(path):
    return [xr.open_dataset(path, engine="tensogram", chunks={})]


def _merged_dask(path):
    return [xr.open_dataset(path, engine="tensogram", merge_objects=True, chunks={})]


#: Every opener, each as a list of Datasets (``open_datasets`` may give several).
OPENERS = [_single, open_datasets, _merged, _single_dask, _merged_dask]


def _opened(open_, path) -> tuple[dict[str, xr.DataArray], dict[str, xr.DataArray]]:
    """The data variables and coordinates of everything opened, without a guess."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", DimensionGuessWarning)
        datasets = open_(path)
    data = {name: var for ds in datasets for name, var in ds.data_vars.items()}
    coords = {name: var for ds in datasets for name, var in ds.coords.items()}
    for ds in datasets:
        for var in (ds, *ds.variables.values()):
            assert "_tensogram_path" not in var.attrs
    return data, coords


def _dataset() -> xr.Dataset:
    return xr.Dataset(
        {
            "temperature": (
                ("time", "latitude", "longitude"),
                np.arange(24.0).reshape(2, 3, 4),
                {"units": "K"},
            ),
            "station_name": (("station",), np.arange(5)),
        },
        coords={
            "time": ("time", np.array(["2026-01-01", "2026-01-02"], dtype="datetime64[ns]")),
            "latitude": ("latitude", np.array([10.0, 20.0, 30.0])),
            "longitude": ("longitude", np.arange(4.0)),
            "member": ("member", np.array([1, 2])),
        },
    )


@pytest.mark.parametrize("open_", OPENERS)
def test_a_dataset_written_with_to_zarr(tmp_path: Path, open_):
    path = str(tmp_path / "f.tgm")
    written = _dataset()
    with tensogram_zarr.TensogramStore(path, mode="w") as store:
        written.to_zarr(store, zarr_format=3, consolidated=False)

    data, coords = _opened(open_, path)

    assert sorted(data) == ["station_name", "temperature"]
    # ``member`` has no coordinate name, but xarray shows a variable named like
    # its dimension as a coordinate.
    assert sorted(coords) == ["latitude", "longitude", "member", "time"]
    assert data["temperature"].dims == ("time", "latitude", "longitude")
    assert data["station_name"].dims == ("station",)
    assert data["temperature"].attrs["units"] == "K"
    np.testing.assert_array_equal(data["temperature"].values, written["temperature"].values)
    np.testing.assert_array_equal(coords["latitude"].values, [10, 20, 30])
    np.testing.assert_array_equal(coords["time"].values, [0, 1])  # days, not decoded


@pytest.mark.parametrize("open_", OPENERS)
def test_arrays_of_nested_groups_without_attributes(tmp_path: Path, open_):
    path = str(tmp_path / "f.tgm")
    arrays = {"obs/temperature": 1.0, "model/deep/temperature": 2.0, "obs/humidity": 3.0}
    with tensogram_zarr.TensogramStore(path, mode="w") as store:
        root = zarr.open_group(store=store, mode="w")
        for name, value in arrays.items():
            root.create_array(name, data=np.full(3, value))

    data, coords = _opened(open_, path)

    assert coords == {}
    assert sorted(data) == ["humidity", "model_deep_temperature", "obs_temperature"]
    np.testing.assert_array_equal(data["obs_temperature"].values, [1, 1, 1])
    np.testing.assert_array_equal(data["model_deep_temperature"].values, [2, 2, 2])
    np.testing.assert_array_equal(data["humidity"].values, [3, 3, 3])


@pytest.mark.parametrize("open_", OPENERS)
def test_two_groups_on_the_same_coordinates(tmp_path: Path, open_):
    path = str(tmp_path / "f.tgm")
    written = _dataset()[["temperature"]].drop_vars("time")
    with tensogram_zarr.TensogramStore(path, mode="w") as store:
        zarr.open_group(store=store, mode="w")
        for group, offset in (("a", 0), ("b", 100)):
            (written + offset).to_zarr(
                store, group=group, mode="a", zarr_format=3, consolidated=False
            )

    data, coords = _opened(open_, path)

    assert sorted(data) == ["a_temperature", "b_temperature"]
    assert sorted(coords) == ["latitude", "longitude"]
    assert data["b_temperature"].dims == ("time", "latitude", "longitude")
    np.testing.assert_array_equal(data["b_temperature"].values, written["temperature"] + 100)


def _on_latitudes(latitude: list[float]) -> xr.Dataset:
    values = np.array(latitude)
    return xr.Dataset({"t": (("latitude",), values * 10)}, coords={"latitude": values})


def _groups(path: str, groups: dict[str, xr.Dataset]) -> None:
    with tensogram_zarr.TensogramStore(path, mode="w") as store:
        zarr.open_group(store=store, mode="w")
        for group, ds in groups.items():
            ds.to_zarr(store, group=group, mode="a", zarr_format=3, consolidated=False)


@pytest.mark.parametrize("open_", OPENERS)
def test_two_groups_on_other_coordinates(tmp_path: Path, open_):
    path = str(tmp_path / "f.tgm")
    groups = {"a": _on_latitudes([1, 2, 3]), "m/b": _on_latitudes([4, 5, 6])}
    _groups(path, groups)

    data, coords = _opened(open_, path)

    assert coords == {}
    assert sorted(data) == ["a_latitude", "a_t", "m_b_latitude", "m_b_t"]
    np.testing.assert_array_equal(data["m_b_latitude"].values, [4, 5, 6])

    # The way to the labels that the warning gives.
    for group, written in groups.items():
        opened = xr.open_zarr(tensogram_zarr.TensogramStore(path), group=group, consolidated=False)
        xr.testing.assert_equal(opened.load(), written)


@pytest.mark.parametrize("open_", [_single, open_datasets, _single_dask])
def test_two_groups_of_other_sizes(tmp_path: Path, open_):
    path = str(tmp_path / "f.tgm")
    _groups(path, {"a": _on_latitudes([1, 2, 3]), "b": _on_latitudes([4, 5])})

    data, coords = _opened(open_, path)

    assert coords == {}
    assert sorted(data) == ["a_latitude", "a_t", "b_latitude", "b_t"]
    np.testing.assert_array_equal(data["b_t"].values, [40, 50])


@pytest.mark.parametrize("open_", [_merged, _merged_dask])
def test_groups_of_other_sizes_are_not_one_dataset(tmp_path: Path, open_):
    path = str(tmp_path / "f.tgm")
    _groups(path, {"a": _on_latitudes([1, 2, 3]), "b": _on_latitudes([4, 5])})
    with pytest.raises(ValueError, match=r"'a/latitude'.*'b/latitude'"):
        open_(path)


@pytest.mark.parametrize("open_", OPENERS)
def test_a_group_without_the_coordinate_of_another(tmp_path: Path, open_):
    path = str(tmp_path / "f.tgm")
    other = xr.Dataset({"t": (("latitude",), np.zeros(3))})
    _groups(path, {"a": _on_latitudes([1, 2, 3]), "b": other})
    with pytest.warns(DimensionGuessWarning, match="of a/latitude labels 'b_t'"):
        open_(path)


@pytest.mark.parametrize("open_", OPENERS)
def test_a_coordinate_of_the_root_group_is_shared(tmp_path: Path, open_):
    path = str(tmp_path / "f.tgm")
    field = xr.Dataset({"t": (("latitude",), np.zeros(3))})
    with tensogram_zarr.TensogramStore(path, mode="w") as store:
        xr.Dataset(coords={"latitude": [1.0, 2, 3]}).to_zarr(
            store, mode="w", zarr_format=3, consolidated=False
        )
        for group in ("a", "b"):
            field.to_zarr(store, group=group, mode="a", zarr_format=3, consolidated=False)

    data, coords = _opened(open_, path)

    assert sorted(data) == ["a_t", "b_t"]
    assert list(coords) == ["latitude"]
