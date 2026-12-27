# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""The stored path of an object, ``base[i]["_tensogram_path"]``.

It is never an attribute and never something that objects are stacked on.  It
names an object that nothing else names, and it tells apart data variables of
one name.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import numpy as np
import pytest
import tensogram
import xarray as xr
from tensogram_xarray import DimensionGuessWarning, array, coords, open_datasets
from tensogram_xarray.array import TensogramBackendArray, _same_values

KEY = "_tensogram_path"
VALUES = np.arange(3.0)
FIELD = np.arange(6.0).reshape(2, 3)


def _message(objects, extra=None):
    """One message from ``[(base_entry, array), ...]``."""
    meta = {"version": 3, "base": [b for b, _ in objects], "_extra_": dict(extra or {})}
    payload = [
        (
            {"type": "ntensor", "shape": list(a.shape), "dtype": str(a.dtype)},
            np.ascontiguousarray(a),
        )
        for _, a in objects
    ]
    return tensogram.encode(meta, payload)


def _write(path: Path, *messages: bytes) -> str:
    path.write_bytes(b"".join(messages))
    return str(path)


def _at(path: str, **entry) -> dict:
    return {KEY: path, **entry}


def _single(path, **kwargs):
    return [xr.open_dataset(path, engine="tensogram", **kwargs)]


def _merged(path, **kwargs):
    return _single(path, merge_objects=True, **kwargs)


def _single_dask(path, **kwargs):
    return _single(path, chunks={}, **kwargs)


def _merged_dask(path, **kwargs):
    return _merged(path, chunks={}, **kwargs)


def _grouped(path, **kwargs):
    return open_datasets(path, **kwargs)


#: Every opener, each as a list of Datasets (``open_datasets`` may give several).
OPENERS = [_single, _grouped, _merged, _single_dask, _merged_dask]

#: Openers that read all messages.
ALL_MESSAGES = [_grouped, _merged, _merged_dask]


def _data(datasets) -> dict[str, xr.DataArray]:
    found = {name: var for ds in datasets for name, var in ds.data_vars.items()}
    assert len(found) == sum(len(ds.data_vars) for ds in datasets), "a name in two Datasets"
    return found


def _coords(datasets) -> set[str]:
    return {name for ds in datasets for name in ds.coords}


def _assert_values(datasets, expected: dict) -> None:
    data = _data(datasets)
    assert sorted(data) == sorted(expected)
    for name, values in expected.items():
        np.testing.assert_array_equal(data[name].values, values, err_msg=name)


class TestThePathNamesANamelessObject:
    @pytest.mark.parametrize("open_", OPENERS)
    def test_by_its_last_part(self, tmp_path: Path, open_):
        msg = _message([(_at("obs/temperature"), VALUES), (_at("humidity"), VALUES + 1)])
        datasets = open_(_write(tmp_path / "f.tgm", msg))
        _assert_values(datasets, {"temperature": VALUES, "humidity": VALUES + 1})

    @pytest.mark.parametrize("open_", OPENERS)
    def test_a_coordinate_name_makes_a_coordinate(self, tmp_path: Path, open_):
        msg = _message(
            [(_at("grid/latitude"), VALUES), (_at("obs/t", dim_names=["latitude"]), VALUES + 1)]
        )
        datasets = open_(_write(tmp_path / "f.tgm", msg))
        assert _coords(datasets) == {"latitude"}
        _assert_values(datasets, {"t": VALUES + 1})

    @pytest.mark.parametrize("open_", OPENERS)
    def test_a_field_with_a_coordinate_name_is_data(self, tmp_path: Path, open_):
        msg = _message([(_at("obs/pressure"), FIELD)])
        datasets = open_(_write(tmp_path / "f.tgm", msg))
        assert _coords(datasets) == set()
        _assert_values(datasets, {"pressure": FIELD})

    @pytest.mark.parametrize("open_", OPENERS)
    def test_such_a_field_does_not_take_the_name_of_a_dimension(self, tmp_path: Path, open_):
        msg = _message([(_at("obs/x"), FIELD), (_at("obs/t", dim_names=["y", "x"]), FIELD + 1)])
        datasets = open_(_write(tmp_path / "f.tgm", msg))
        _assert_values(datasets, {"x_field": FIELD, "t": FIELD + 1})

    @pytest.mark.parametrize("open_", OPENERS)
    @pytest.mark.parametrize(
        ("entry", "kwargs"),
        [
            ({"name": "t2m"}, {}),
            ({"param": "t2m"}, {}),
            ({"mars": {"param": "t2m"}}, {}),
            ({"mars": {"shortName": "t2m"}}, {}),
            ({"shortName": "t2m"}, {}),
            ({"id": "t2m"}, {"variable_key": "id"}),
        ],
    )
    def test_any_other_name_comes_first(self, tmp_path: Path, open_, entry, kwargs):
        msg = _message([(_at("obs/latitude", **entry), VALUES)])
        datasets = open_(_write(tmp_path / "f.tgm", msg), **kwargs)
        _assert_values(datasets, {"t2m": VALUES})

    @pytest.mark.parametrize("open_", OPENERS)
    @pytest.mark.parametrize("path", ["", "/t", "a//t", "a/../t", "a\\t", 5])
    def test_what_is_no_path_names_nothing(self, tmp_path: Path, open_, path):
        msg = _message([(_at(path), VALUES)])
        _assert_values(open_(_write(tmp_path / "f.tgm", msg)), {"object_0": VALUES})


class TestOneNameAtSeveralPaths:
    """Each takes its whole path, so that no object is lost."""

    @pytest.mark.parametrize("open_", OPENERS)
    @pytest.mark.parametrize("entry", [{}, {"name": "t"}])
    def test_in_one_message(self, tmp_path: Path, caplog, open_, entry):
        msg = _message([(_at(f"{group}/t", **entry), VALUES + i) for i, group in enumerate("ab")])
        with caplog.at_level(logging.WARNING, logger="tensogram_xarray"):
            datasets = open_(_write(tmp_path / "f.tgm", msg))
        _assert_values(datasets, {"a_t": VALUES, "b_t": VALUES + 1})
        assert _coords(datasets) == set()
        assert not caplog.records

    @pytest.mark.parametrize("open_", [_single, _grouped, _single_dask])
    def test_of_other_shapes(self, tmp_path: Path, open_):
        msg = _message([(_at("a/t"), VALUES), (_at("b/c/t"), FIELD)])
        _assert_values(open_(_write(tmp_path / "f.tgm", msg)), {"a_t": VALUES, "b_c_t": FIELD})

    @pytest.mark.parametrize("open_", OPENERS)
    def test_the_top_level_path_keeps_the_name(self, tmp_path: Path, open_):
        msg = _message([(_at("t"), VALUES), (_at("a/t"), VALUES + 1)])
        _assert_values(open_(_write(tmp_path / "f.tgm", msg)), {"t": VALUES, "a_t": VALUES + 1})

    @pytest.mark.parametrize("open_", OPENERS)
    def test_a_path_that_reads_like_another_name(self, tmp_path: Path, open_):
        msg = _message([(_at("a/t"), VALUES), (_at("b/t"), VALUES + 1), (_at("a_t"), VALUES + 2)])
        datasets = open_(_write(tmp_path / "f.tgm", msg))
        _assert_values(datasets, {"a_t_field": VALUES, "b_t": VALUES + 1, "a_t": VALUES + 2})

    @pytest.mark.parametrize("open_", OPENERS)
    def test_fields_with_a_coordinate_name(self, tmp_path: Path, open_):
        msg = _message(
            [
                (_at("pressure"), VALUES),
                (_at("a/pressure"), FIELD),
                (_at("b/pressure"), FIELD + 1),
            ]
        )
        datasets = open_(_write(tmp_path / "f.tgm", msg), dim_names=None)
        assert _coords(datasets) == {"pressure"}
        data = _data(datasets)
        assert sorted(data) == ["a_pressure", "b_pressure"]
        np.testing.assert_array_equal(data["a_pressure"].values, FIELD)
        np.testing.assert_array_equal(data["b_pressure"].values, FIELD + 1)

    @pytest.mark.parametrize("open_", [_single, _merged])
    def test_drop_variables_takes_these_names(self, tmp_path: Path, open_):
        msg = _message([(_at("a/t"), VALUES), (_at("b/t"), VALUES + 1)])
        datasets = open_(_write(tmp_path / "f.tgm", msg), drop_variables=["a_t"])
        _assert_values(datasets, {"b_t": VALUES + 1})

    @pytest.mark.parametrize("open_", ALL_MESSAGES)
    def test_each_path_is_stacked_over_the_messages(self, tmp_path: Path, open_):
        msgs = [
            _message([(_at("a/t"), VALUES + step), (_at("b/t"), VALUES - step)], {"step": step})
            for step in (0, 6)
        ]
        datasets = open_(_write(tmp_path / "f.tgm", *msgs))
        _assert_values(
            datasets,
            {"a_t": np.stack([VALUES, VALUES + 6]), "b_t": np.stack([VALUES, VALUES - 6])},
        )
        assert _coords(datasets) == {"step"}

    @pytest.mark.parametrize("open_", ALL_MESSAGES)
    def test_paths_in_different_messages(self, tmp_path: Path, open_):
        msgs = [
            _message([(_at(f"{group}/t"), VALUES + i)], {"step": i})
            for i, group in enumerate("ab")
        ]
        datasets = open_(_write(tmp_path / "f.tgm", *msgs))
        _assert_values(datasets, {"a_t": VALUES, "b_t": VALUES + 1})


class TestOnePath:
    @pytest.mark.parametrize("open_", ALL_MESSAGES)
    @pytest.mark.parametrize("second", [_at("g/t", step=6), {"name": "t", "step": 6}])
    def test_the_field_is_stacked_by_the_other_keys(self, tmp_path: Path, open_, second):
        """A message without the key, as other writers make it, stacks too."""
        msgs = [
            _message([(_at("g/t", name="t", step=0), VALUES)]),
            _message([({"name": "t", **second}, VALUES + 6)]),
        ]
        datasets = open_(_write(tmp_path / "f.tgm", *msgs))
        assert _data(datasets)["t"].dims == ("step", "dim_0")
        assert _coords(datasets) == {"step"}


class TestNotAnAttribute:
    @pytest.mark.parametrize("open_", OPENERS)
    def test_of_a_variable_a_coordinate_or_the_dataset(self, tmp_path: Path, open_):
        msg = _message(
            [
                (_at("g/latitude", name="latitude"), VALUES),
                (_at("g/t", name="t", dim_names=["latitude"]), VALUES),
            ],
            extra={KEY: "g", "title": "kept"},
        )
        (ds,) = open_(_write(tmp_path / "f.tgm", msg))
        for attrs in (ds.attrs, ds["latitude"].attrs, ds["t"].attrs):
            assert KEY not in attrs
        assert ds.attrs["title"] == "kept"
        assert ds["t"].attrs["name"] == "t"

    @pytest.mark.parametrize("open_", OPENERS)
    def test_nor_a_variable_key(self, tmp_path: Path, open_):
        msg = _message([(_at("g/t"), VALUES)])
        datasets = open_(_write(tmp_path / "f.tgm", msg), variable_key=KEY)
        _assert_values(datasets, {"t": VALUES})


LAT = np.array([1.0, 2.0, 3.0])


def _group(group: str, latitude: np.ndarray, **entry) -> list:
    """A ``latitude`` and a ``t`` on it, as the Zarr store writes a group."""
    hint = {"dim_names": ["latitude"]}
    return [
        (_at(f"{group}/latitude", **hint, **entry), latitude),
        (_at(f"{group}/t", **hint), latitude * 10),
    ]


class TestCoordinatesThatDifferBetweenPaths:
    """Wrong labels are worse than none: then none of them is a coordinate."""

    @pytest.mark.parametrize("open_", OPENERS)
    def test_other_values(self, tmp_path: Path, caplog, open_):
        msg = _message(_group("a", LAT) + _group("b", LAT + 3))
        with caplog.at_level(logging.WARNING, logger="tensogram_xarray"):
            datasets = open_(_write(tmp_path / "f.tgm", msg))
        assert _coords(datasets) == set()
        _assert_values(
            datasets,
            {"a_latitude": LAT, "b_latitude": LAT + 3, "a_t": LAT * 10, "b_t": (LAT + 3) * 10},
        )
        assert all(var.dims == ("latitude",) for var in _data(datasets).values())
        (record,) = caplog.records
        said = record.getMessage()
        assert "coordinate 'latitude'" in said
        assert "a/latitude" in said
        assert "b/latitude" in said
        assert "have other values" in said
        assert "open_zarr(tensogram_zarr.TensogramStore(" in said

    @pytest.mark.parametrize("open_", [_single, _grouped, _single_dask])
    def test_other_shapes(self, tmp_path: Path, open_):
        msg = _message(_group("a", LAT) + _group("b", LAT[:2]))
        datasets = open_(_write(tmp_path / "f.tgm", msg))
        assert _coords(datasets) == set()
        _assert_values(
            datasets,
            {"a_latitude": LAT, "b_latitude": LAT[:2], "a_t": LAT * 10, "b_t": LAT[:2] * 10},
        )

    @pytest.mark.parametrize("open_", [_merged, _merged_dask])
    def test_sizes_that_do_not_fit_one_dataset_name_the_paths(self, tmp_path: Path, open_):
        msg = _message(_group("a", LAT) + _group("b/c", LAT[:2]))
        with pytest.raises(ValueError, match="not one") as error:
            open_(_write(tmp_path / "f.tgm", msg))
        for path in ("a/latitude", "a/t", "b/c/latitude", "b/c/t"):
            assert f"'{path}'" in str(error.value)

    @pytest.mark.parametrize("open_", [_merged, _merged_dask])
    def test_the_error_names_paths_where_the_names_are_not_them(self, tmp_path: Path, open_):
        msg = _message(
            [
                (_at("a/u", dim_names=["x"]), LAT),
                (_at("b/v", dim_names=["x"]), LAT[:2]),
            ]
        )
        with pytest.raises(ValueError, match=r"\['a/u'\].*\['b/v'\]"):
            open_(_write(tmp_path / "f.tgm", msg))

    @pytest.mark.parametrize("open_", OPENERS)
    def test_equal_coordinates_stay_one(self, tmp_path: Path, caplog, open_):
        msg = _message(_group("a", LAT) + _group("b", LAT.copy()))
        with caplog.at_level(logging.WARNING, logger="tensogram_xarray"):
            datasets = open_(_write(tmp_path / "f.tgm", msg))
        assert _coords(datasets) == {"latitude"}
        _assert_values(datasets, {"a_t": LAT * 10, "b_t": LAT * 10})
        assert not caplog.records

    @pytest.mark.parametrize("open_", OPENERS)
    def test_types_that_round_are_not_equal(self, tmp_path: Path, open_):
        """As ``float64`` the second integer is the first number."""
        as_float = np.array([1.7e18, 1.8e18])
        as_int = np.array([1_700_000_000_000_000_001, 1_800_000_000_000_000_000])
        assert _same_values(as_float, as_int)
        hint = {"dim_names": ["time"]}
        msg = _message([(_at("a/time", **hint), as_float), (_at("b/time", **hint), as_int)])
        datasets = open_(_write(tmp_path / "f.tgm", msg))
        assert _coords(datasets) == set()
        _assert_values(datasets, {"a_time": as_float, "b_time": as_int})

    @pytest.mark.parametrize("open_", OPENERS)
    def test_other_coordinates_stay(self, tmp_path: Path, open_):
        hint = {"dim_names": ["longitude"]}
        msg = _message(
            _group("a", LAT)
            + _group("b", LAT + 3)
            + [(_at(f"{group}/longitude", **hint), LAT[:2]) for group in "ab"]
        )
        datasets = open_(_write(tmp_path / "f.tgm", msg))
        assert _coords(datasets) == {"longitude"}

    @pytest.mark.parametrize("open_", OPENERS)
    def test_the_top_level_group(self, tmp_path: Path, open_):
        """Its path is the name of the dimension, so xarray would take it as labels."""
        hint = {"dim_names": ["latitude"]}
        msg = _message([(_at("latitude", **hint), LAT + 6), *_group("b", LAT)])
        datasets = open_(_write(tmp_path / "f.tgm", msg))
        assert _coords(datasets) == set()
        _assert_values(datasets, {"latitude_field": LAT + 6, "b_latitude": LAT, "t": LAT * 10})

    @pytest.mark.parametrize("open_", OPENERS)
    @pytest.mark.parametrize(
        "entries",
        [
            ({"name": "lat"}, {"name": "latitude"}),
            ({"name": "latitude"}, {"name": "Latitude"}),
        ],
    )
    def test_however_the_name_is_spelt(self, tmp_path: Path, open_, entries):
        first, second = entries
        msg = _message([(_at("a/y", **first), LAT), (_at("b/y", **second), LAT + 1)])
        datasets = open_(_write(tmp_path / "f.tgm", msg))
        assert _coords(datasets) == set()
        _assert_values(datasets, {"a_y": LAT, "b_y": LAT + 1})

    @pytest.mark.parametrize("open_", ALL_MESSAGES)
    def test_in_different_messages(self, tmp_path: Path, open_):
        msgs = [
            _message(_group("a", LAT), {"step": 0}),
            _message(_group("b", LAT + 3), {"step": 6}),
        ]
        datasets = open_(_write(tmp_path / "f.tgm", *msgs))
        assert _coords(datasets) == set()
        assert sorted(_data(datasets)) == ["a_latitude", "a_t", "b_latitude", "b_t"]

    @pytest.mark.parametrize("open_", ALL_MESSAGES)
    def test_one_path_with_other_values_still_raises(self, tmp_path: Path, open_):
        msgs = [_message(_group("a", LAT + step), {"step": step}) for step in (0, 6)]
        with pytest.raises(ValueError, match="coordinate 'latitude' has other values"):
            open_(_write(tmp_path / "f.tgm", *msgs))


class TestValuesAreReadOnlyWhenNeeded:
    """Coordinates are compared by shape first, which reads nothing.

    They lie along ``point``: xarray reads a coordinate named like its
    dimension, whatever is compared.
    """

    @staticmethod
    def _latitudes(**values) -> bytes:
        hint = {"dim_names": ["point"]}
        return _message([(_at(f"{g}/latitude", **hint), v) for g, v in values.items()])

    @staticmethod
    def _reads(monkeypatch) -> list[int]:
        read: list[int] = []
        get = TensogramBackendArray.__getitem__

        def counting(self, key):
            read.append(self.obj_index)
            return get(self, key)

        monkeypatch.setattr(TensogramBackendArray, "__getitem__", counting)
        return read

    @pytest.mark.parametrize("open_", [_single, _grouped])
    def test_not_for_other_shapes(self, tmp_path: Path, monkeypatch, open_):
        read = self._reads(monkeypatch)
        open_(_write(tmp_path / "f.tgm", self._latitudes(a=LAT, b=LAT[:2])))
        assert read == []

    @pytest.mark.parametrize("open_", [_single, _grouped])
    def test_not_for_one_coordinate(self, tmp_path: Path, monkeypatch, open_):
        read = self._reads(monkeypatch)
        open_(_write(tmp_path / "f.tgm", self._latitudes(a=LAT)))
        assert read == []

    @pytest.mark.parametrize("open_", [_single, _grouped])
    def test_once_each_to_compare(self, tmp_path: Path, monkeypatch, open_):
        read = self._reads(monkeypatch)
        msg = self._latitudes(a=LAT, b=LAT, c=LAT)
        open_(_write(tmp_path / "f.tgm", msg))
        assert sorted(read) == [0, 1, 2]


class TestOtherKeysOfTheSamePrefix:
    """Only ``_tensogram_path`` is hidden: a file with another such key opens as before."""

    @pytest.mark.parametrize("open_", OPENERS)
    def test_it_is_an_attribute_and_a_variable_key(self, tmp_path: Path, open_):
        msg = _message(
            [({"_tensogram_id": "sea", "name": "t"}, VALUES)],
            extra={"_tensogram_note": "kept"},
        )
        path = _write(tmp_path / "f.tgm", msg)
        (ds,) = open_(path)
        assert ds["t"].attrs["_tensogram_id"] == "sea"
        assert ds.attrs.get("_tensogram_note") == "kept"
        (ds,) = open_(path, variable_key="_tensogram_id")
        assert list(ds.data_vars) == ["sea"]

    @pytest.mark.parametrize("open_", ALL_MESSAGES)
    def test_it_tells_objects_apart(self, tmp_path: Path, open_):
        msgs = [_message([({"name": "t", "_tensogram_run": run}, VALUES + run)]) for run in (1, 2)]
        (ds,) = open_(_write(tmp_path / "f.tgm", *msgs))
        assert ds["t"].dims == ("_tensogram_run", "dim_0")
        assert list(ds["_tensogram_run"].values) == [1, 2]


class TestBlocksOfTwoPaths:
    """``chunk_offset`` joins the blocks of one array: one path, whatever else is equal."""

    @staticmethod
    def _blocks(name: str, values: np.ndarray, **entry) -> list:
        return [
            (_at(f"{name}", chunk_offset=[start], **entry), values[start : start + 2])
            for start in (0, 2)
        ]

    @pytest.mark.parametrize("open_", ALL_MESSAGES)
    def test_each_path_is_joined_by_itself(self, tmp_path: Path, open_):
        first, second = np.arange(4.0), np.arange(4.0) + 10
        msg = _message(self._blocks("a/t", first) + self._blocks("b/t", second))
        datasets = open_(_write(tmp_path / "f.tgm", msg))
        _assert_values(datasets, {"a_t": first, "b_t": second})

    @pytest.mark.parametrize("open_", ALL_MESSAGES)
    def test_one_path_does_not_fill_the_gap_of_another(self, tmp_path: Path, open_):
        msg = _message(
            [
                (_at("a/t", chunk_offset=[0]), VALUES),
                (_at("b/t", chunk_offset=[3]), VALUES + 3),
            ]
        )
        with pytest.raises(ValueError, match="do not tile"):
            open_(_write(tmp_path / "f.tgm", msg))


class TestTooLargeToCompare:
    """Above a total size the coordinates are not read, and are taken to differ."""

    @pytest.mark.parametrize("open_", [_single, _grouped])
    def test_they_stay_apart_unread(self, tmp_path: Path, monkeypatch, caplog, open_):
        monkeypatch.setattr(coords, "MAX_COMPARED_BYTES", 2 * LAT.nbytes - 1)
        read = TestValuesAreReadOnlyWhenNeeded._reads(monkeypatch)
        msg = TestValuesAreReadOnlyWhenNeeded._latitudes(a=LAT, b=LAT)
        with caplog.at_level(logging.WARNING, logger="tensogram_xarray"):
            datasets = open_(_write(tmp_path / "f.tgm", msg))
        assert read == []
        assert _coords(datasets) == set()
        assert sorted(_data(datasets)) == ["a_latitude", "b_latitude"]
        assert "too large to compare" in caplog.text

    @pytest.mark.parametrize("open_", [_single, _grouped])
    def test_up_to_that_size_they_are_compared(self, tmp_path: Path, monkeypatch, open_):
        monkeypatch.setattr(coords, "MAX_COMPARED_BYTES", 2 * LAT.nbytes)
        msg = TestValuesAreReadOnlyWhenNeeded._latitudes(a=LAT, b=LAT)
        assert _coords(open_(_write(tmp_path / "f.tgm", msg))) == {"latitude"}

    @pytest.mark.parametrize("open_", [_single, _grouped])
    def test_nothing_is_read_after_the_first_difference(self, tmp_path: Path, monkeypatch, open_):
        read = TestValuesAreReadOnlyWhenNeeded._reads(monkeypatch)
        msg = TestValuesAreReadOnlyWhenNeeded._latitudes(a=LAT, b=LAT + 1, c=LAT)
        open_(_write(tmp_path / "f.tgm", msg))
        assert sorted(read) == [0, 1]


class TestValuesAreComparedInSlices:
    @pytest.mark.parametrize(("differs_at", "slices"), [(0, 1), (5, 3), (None, 5)])
    def test_up_to_the_first_difference(self, monkeypatch, differs_at, slices):
        monkeypatch.setattr(array, "_COMPARED_AT_ONCE", 2)
        first = np.arange(10.0).reshape(2, 5)
        second = first.copy()
        if differs_at is not None:
            second.flat[differs_at] = -1
        compared: list[int] = []
        equal = np.array_equal

        def counting(a, b, **kwargs):
            compared.append(a.size)
            return equal(a, b, **kwargs)

        monkeypatch.setattr(np, "array_equal", counting)
        assert _same_values(first, second) is (differs_at is None)
        assert compared == [2] * slices

    def test_shapes_and_nans(self):
        nans = np.array([np.nan, 1.0])
        assert _same_values(nans, nans.copy())
        assert not _same_values(np.zeros((2, 3)), np.zeros((3, 2)))
        assert _same_values(np.zeros(0), np.zeros(0))


def _lat_of(path: str, values: np.ndarray = LAT) -> tuple:
    return (_at(path, dim_names=["latitude"]), values)


def _on_latitude(path: str, values: np.ndarray = LAT) -> tuple:
    return (_at(path, dim_names=["latitude"]), values * 10)


def _guesses(open_, path: str, **kwargs) -> list[str]:
    """The texts of the ``DimensionGuessWarning`` of one opening."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        open_(path, **kwargs)
    return [str(w.message) for w in caught if issubclass(w.category, DimensionGuessWarning)]


class TestLabelsOfAnotherGroup:
    """A group's coordinate labels the fields of a group without one: said once."""

    @pytest.mark.parametrize("open_", OPENERS)
    def test_a_sibling_group(self, tmp_path: Path, open_):
        msg = _message([_lat_of("a/latitude"), _on_latitude("a/t"), _on_latitude("b/t")])
        (said,) = _guesses(open_, _write(tmp_path / "f.tgm", msg))
        assert "coordinate 'latitude' of a/latitude labels 'b_t'" in said
        assert "'a_t'" not in said

    @pytest.mark.parametrize("open_", OPENERS)
    @pytest.mark.parametrize(
        ("coordinate", "field"),
        [("latitude", "a/t"), ("a/latitude", "a/t"), ("a/latitude", "a/b/c/t")],
    )
    def test_a_coordinate_above_the_field_is_shared(
        self, tmp_path: Path, open_, coordinate, field
    ):
        msg = _message([_lat_of(coordinate), _on_latitude(field)])
        assert _guesses(open_, _write(tmp_path / "f.tgm", msg)) == []

    @pytest.mark.parametrize("open_", OPENERS)
    @pytest.mark.parametrize("field", ["t", "ab/t"])
    def test_what_is_not_below_it(self, tmp_path: Path, open_, field):
        msg = _message([_lat_of("a/latitude"), _on_latitude(field)])
        (said,) = _guesses(open_, _write(tmp_path / "f.tgm", msg))
        assert "labels 't'" in said

    @pytest.mark.parametrize("open_", OPENERS)
    def test_each_group_with_the_coordinate_counts(self, tmp_path: Path, open_):
        msg = _message(
            [
                _lat_of("a/latitude"),
                _lat_of("b/latitude"),
                _on_latitude("a/t"),
                _on_latitude("b/t"),
                _on_latitude("c/t"),
            ]
        )
        (said,) = _guesses(open_, _write(tmp_path / "f.tgm", msg))
        assert "of a/latitude, b/latitude labels 'c_t'" in said

    @pytest.mark.parametrize("open_", OPENERS)
    def test_a_scalar_coordinate_labels_every_field(self, tmp_path: Path, open_):
        msg = _message([(_at("a/height"), np.array(2.0)), (_at("b/t", dim_names=["p"]), VALUES)])
        (said,) = _guesses(open_, _write(tmp_path / "f.tgm", msg))
        assert "coordinate 'height' of a/height labels 't'" in said

    @pytest.mark.parametrize("open_", OPENERS)
    def test_a_dimension_coordinate_of_any_name(self, tmp_path: Path, open_):
        """xarray labels by ``member`` too, a name that is not in the table."""
        hint = {"dim_names": ["member"]}
        msg = _message([(_at("a/member", **hint), VALUES), (_at("b/t", **hint), VALUES)])
        (said,) = _guesses(open_, _write(tmp_path / "f.tgm", msg))
        assert "coordinate 'member' of a/member labels 't'" in said

    @pytest.mark.parametrize("open_", [_single, _grouped])
    def test_not_along_another_size(self, tmp_path: Path, open_):
        msg = _message([_lat_of("a/latitude"), _on_latitude("a/t"), _on_latitude("b/t", LAT[:2])])
        assert _guesses(open_, _write(tmp_path / "f.tgm", msg)) == []

    @pytest.mark.parametrize("open_", [_single, _merged])
    @pytest.mark.parametrize("dropped", [["b_t"], ["latitude", "height"]])
    def test_not_of_what_is_dropped(self, tmp_path: Path, open_, dropped):
        msg = _message(
            [
                _lat_of("a/latitude"),
                (_at("a/height"), np.array(2.0)),
                _on_latitude("a/t"),
                _on_latitude("b/t"),
                (_at("b/height"), np.array(2.0)),
                # An unnamed field: a name means what the Dataset shows.
                (_at("a/pressure"), np.zeros((4, 5))),
            ]
        )
        path = _write(tmp_path / "f.tgm", msg)
        assert _guesses(open_, path, drop_variables=dropped) == []

    @pytest.mark.parametrize("open_", OPENERS)
    @pytest.mark.parametrize(
        "entries",
        [
            [({"name": "latitude"}, LAT), _on_latitude("b/t")],
            [_lat_of("a/latitude"), ({"name": "t", "dim_names": ["latitude"]}, LAT)],
        ],
    )
    def test_not_without_a_path_on_both(self, tmp_path: Path, open_, entries):
        assert _guesses(open_, _write(tmp_path / "f.tgm", _message(entries))) == []

    @pytest.mark.parametrize("open_", OPENERS)
    def test_one_warning_with_the_guesses_by_length(self, tmp_path: Path, open_):
        msg = _message([_lat_of("a/latitude"), _on_latitude("b/t"), (_at("a/u"), LAT)])
        (said,) = _guesses(open_, _write(tmp_path / "f.tgm", msg))
        assert "from the length alone" in said
        assert "labels 't'" in said
