# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""Objects with a coordinate name and several dimensions.

Such an object is a coordinate only when every one of its axes has a name;
else it is a data variable, like any other field.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import numpy as np
import pytest
import tensogram
import xarray as xr
from tensogram_xarray import DimensionGuessWarning, open_datasets

SHAPE = (2, 3)
FIELD = np.arange(6.0).reshape(SHAPE) + 1000
OTHER = np.arange(6.0).reshape(SHAPE)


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


def _only(datasets: list[xr.Dataset]) -> xr.Dataset:
    assert len(datasets) == 1, [dict(d.sizes) for d in datasets]
    return datasets[0]


def _single(path, **kwargs):
    return xr.open_dataset(path, engine="tensogram", **kwargs)


def _merged(path, **kwargs):
    return _single(path, merge_objects=True, **kwargs)


def _grouped(path, **kwargs):
    return _only(open_datasets(path, **kwargs))


def _single_dask(path, **kwargs):
    return _single(path, chunks={}, **kwargs)


def _merged_dask(path, **kwargs):
    return _merged(path, chunks={}, **kwargs)


OPENERS = [_single, _grouped, _merged, _single_dask, _merged_dask]

#: Openers whose one Dataset holds objects of several shapes.
ONE_DATASET = [_single, _merged, _single_dask, _merged_dask]

#: Openers that join the blocks of one array (``chunk_offset``).
JOINING = [_grouped, _merged, _merged_dask]


def _two_fields(path: Path, name: str, **entry) -> str:
    return _write(path, _message([({"name": name, **entry}, FIELD), ({"name": "t"}, OTHER)]))


class TestWithoutDimensionNames:
    @pytest.mark.parametrize("open_", OPENERS)
    @pytest.mark.parametrize("name", ["pressure", "level", "time", "latitude", "LAT"])
    def test_the_object_is_a_data_variable(self, tmp_path: Path, open_, name):
        path = _two_fields(tmp_path / "f.tgm", name)
        with warnings.catch_warnings():
            warnings.simplefilter("error", DimensionGuessWarning)
            ds = open_(path)
        assert list(ds.coords) == []
        assert sorted(ds.data_vars) == sorted([name, "t"])
        assert ds[name].dims == ("dim_0", "dim_1")
        np.testing.assert_array_equal(ds[name].values, FIELD)
        np.testing.assert_array_equal(ds["t"].values, OTHER)

    @pytest.mark.parametrize("open_", OPENERS)
    def test_a_part_is_read_from_the_right_place(self, tmp_path: Path, open_):
        ds = open_(_two_fields(tmp_path / "f.tgm", "pressure"))
        np.testing.assert_array_equal(ds["pressure"][1, 1:].values, FIELD[1, 1:])

    @pytest.mark.parametrize("open_", OPENERS)
    @pytest.mark.parametrize("entry", [{"param": "pressure"}, {"mars": {"param": "level"}}])
    def test_the_name_may_come_from_param(self, tmp_path: Path, open_, entry):
        ds = open_(_write(tmp_path / "f.tgm", _message([(entry, FIELD)])))
        assert list(ds.coords) == []
        (field,) = ds.data_vars.values()
        np.testing.assert_array_equal(field.values, FIELD)

    @pytest.mark.parametrize("open_", OPENERS)
    def test_a_curvilinear_grid(self, tmp_path: Path, open_):
        msg = _message(
            [
                ({"name": "latitude"}, FIELD),
                ({"name": "longitude"}, FIELD + 1),
                ({"name": "t"}, OTHER),
            ]
        )
        ds = open_(_write(tmp_path / "f.tgm", msg))
        assert list(ds.coords) == []
        for name, values in (("latitude", FIELD), ("longitude", FIELD + 1), ("t", OTHER)):
            assert ds[name].dims == ("dim_0", "dim_1")
            np.testing.assert_array_equal(ds[name].values, values)

    @pytest.mark.parametrize("open_", OPENERS)
    @pytest.mark.parametrize(
        ("entry", "extra"),
        [
            ({}, {"dim_names": {"3": "values"}}),  # one axis of two is named
            ({"dim_names": ["y"]}, {}),  # not one name per axis
            ({"dim_names": ["y", "y"]}, {}),  # not two different names
        ],
    )
    def test_names_for_some_axes_are_not_enough(self, tmp_path: Path, open_, entry, extra):
        msg = _message([({"name": "pressure", **entry}, FIELD)], extra=extra)
        ds = open_(_write(tmp_path / "f.tgm", msg))
        assert list(ds.data_vars) == ["pressure"]
        np.testing.assert_array_equal(ds["pressure"].values, FIELD)

    def test_a_list_that_cannot_name_by_position(self, tmp_path: Path):
        """``_extra_["dim_names"]`` as a list counts when the rank has one shape."""
        msg = _message(
            [({"name": "pressure"}, FIELD), ({"name": "t"}, np.ones((4, 5)))],
            extra={"dim_names": ["y", "x"]},
        )
        path = _write(tmp_path / "f.tgm", msg)
        # Fields of two shapes take the list's names, so they are two Datasets.
        for ds in (_single(path), open_datasets(path)[0]):
            assert list(ds.coords) == []
            np.testing.assert_array_equal(ds["pressure"].values, FIELD)

    @pytest.mark.parametrize("open_", OPENERS)
    def test_stacked_over_messages(self, tmp_path: Path, open_):
        msgs = [
            _message([({"name": "pressure"}, FIELD + step)], extra={"step": step})
            for step in (0, 6)
        ]
        path = _write(tmp_path / "f.tgm", *msgs)
        ds = open_(path)
        assert list(ds.data_vars) == ["pressure"]
        expected = np.stack([FIELD, FIELD + 6]) if open_ not in (_single, _single_dask) else FIELD
        np.testing.assert_array_equal(ds["pressure"].values, expected)

    @pytest.mark.parametrize("open_", JOINING)
    def test_split_into_blocks(self, tmp_path: Path, open_):
        msgs = [
            _message([({"name": "pressure", "chunk_offset": [row, 0]}, FIELD[row : row + 1])])
            for row in (0, 1)
        ]
        ds = open_(_write(tmp_path / "f.tgm", *msgs))
        assert list(ds.coords) == []
        assert ds["pressure"].shape == SHAPE
        np.testing.assert_array_equal(ds["pressure"][1:, 1:].values, FIELD[1:, 1:])
        np.testing.assert_array_equal(ds["pressure"].values, FIELD)

    @pytest.mark.parametrize("open_", JOINING)
    @pytest.mark.parametrize("key", ["name", "param"])
    def test_blocks_repeated_in_every_message_are_read_once(self, tmp_path: Path, open_, key):
        msg = _message(
            [({key: "latitude", "chunk_offset": [row, 0]}, FIELD[row : row + 1]) for row in (0, 1)]
        )
        ds = open_(_write(tmp_path / "f.tgm", msg, msg))
        np.testing.assert_array_equal(ds["latitude"].values, FIELD)


class TestWithDimensionNames:
    @pytest.mark.parametrize("open_", OPENERS)
    @pytest.mark.parametrize(
        ("entry", "extra"),
        [
            ({"dim_names": ["y", "x"]}, {}),
            ({}, {"dim_names": ["y", "x"]}),
            ({}, {"dim_names": {"2": "y", "3": "x"}}),
        ],
    )
    def test_names_in_the_file_make_a_coordinate(self, tmp_path: Path, open_, entry, extra):
        msg = _message(
            [({"name": "pressure", **entry}, FIELD), ({"name": "t", **entry}, OTHER)], extra=extra
        )
        ds = open_(_write(tmp_path / "f.tgm", msg))
        assert list(ds.coords) == ["pressure"]
        assert ds["pressure"].dims == ds["t"].dims == ("y", "x")
        np.testing.assert_array_equal(ds["pressure"].values, FIELD)

    @pytest.mark.parametrize("open_", OPENERS)
    def test_the_dim_names_argument_makes_a_coordinate(self, tmp_path: Path, open_):
        ds = open_(_two_fields(tmp_path / "f.tgm", "pressure"), dim_names=["y", "x"])
        assert list(ds.coords) == ["pressure"]
        assert ds["pressure"].dims == ds["t"].dims == ("y", "x")
        np.testing.assert_array_equal(ds["pressure"].values, FIELD)

    @pytest.mark.parametrize("open_", OPENERS)
    def test_the_file_names_a_coordinate_before_the_argument(self, tmp_path: Path, open_):
        path = _two_fields(tmp_path / "f.tgm", "pressure", dim_names=["y", "x"])
        ds = open_(path, dim_names=["a", "b"])
        assert ds["pressure"].dims == ("y", "x")
        assert ds["t"].dims == ("a", "b")


class TestTheNameOfACoordinateAndOfAField:
    """A 1-d ``pressure`` coordinate beside a 2-d ``pressure`` field."""

    LEVELS = np.array([1000.0, 850.0, 500.0])

    @pytest.mark.parametrize("open_", OPENERS)
    def test_both_are_in_the_dataset(self, tmp_path: Path, caplog, open_):
        msg = _message([({"name": "pressure"}, self.LEVELS), ({"name": "pressure"}, FIELD)])
        path = _write(tmp_path / "f.tgm", msg)
        with (
            caplog.at_level(logging.WARNING, logger="tensogram_xarray"),
            pytest.warns(DimensionGuessWarning, match="'pressure_field'"),
        ):
            ds = open_(path)
        assert list(ds.coords) == ["pressure"]
        assert list(ds.data_vars) == ["pressure_field"]
        assert ds["pressure_field"].dims == ("dim_0", "pressure")
        np.testing.assert_array_equal(ds["pressure"].values, self.LEVELS)
        np.testing.assert_array_equal(ds["pressure_field"].values, FIELD)
        assert "'pressure_field'" in caplog.text
        assert "message 0, object 1" in caplog.text

    @pytest.mark.parametrize("open_", ONE_DATASET)
    def test_a_name_in_use_is_not_taken(self, tmp_path: Path, open_):
        """An object really named ``pressure_field`` keeps its name."""
        msg = _message(
            [
                ({"name": "pressure", "dim_names": ["p"]}, self.LEVELS),
                ({"name": "pressure"}, FIELD),
                ({"name": "pressure_field", "dim_names": ["p"]}, self.LEVELS + 1),
            ]
        )
        ds = open_(_write(tmp_path / "f.tgm", msg))
        assert sorted(ds.data_vars) == ["pressure_field", "pressure_field_field"]
        np.testing.assert_array_equal(ds["pressure"].values, self.LEVELS)
        np.testing.assert_array_equal(ds["pressure_field"].values, self.LEVELS + 1)
        np.testing.assert_array_equal(ds["pressure_field_field"].values, FIELD)

    def test_a_name_in_use_in_another_group(self, tmp_path: Path):
        """``open_datasets`` keeps the shapes apart; the names still differ."""
        msg = _message(
            [
                ({"name": "pressure", "dim_names": ["p"]}, self.LEVELS),
                ({"name": "pressure"}, FIELD),
                ({"name": "pressure_field", "dim_names": ["p"]}, self.LEVELS + 1),
            ]
        )
        with pytest.warns(DimensionGuessWarning, match="'pressure_field_field'"):
            datasets = open_datasets(_write(tmp_path / "f.tgm", msg))
        found = {name: var.values for ds in datasets for name, var in ds.data_vars.items()}
        assert sorted(found) == ["pressure_field", "pressure_field_field"]
        np.testing.assert_array_equal(found["pressure_field"], self.LEVELS + 1)
        np.testing.assert_array_equal(found["pressure_field_field"], FIELD)
        for ds in datasets:
            np.testing.assert_array_equal(ds["pressure"].values, self.LEVELS)

    @pytest.mark.parametrize("open_", [_single, _merged])
    def test_drop_variables_takes_the_name_shown(self, tmp_path: Path, open_):
        msg = _message(
            [
                ({"name": "pressure", "dim_names": ["p"]}, self.LEVELS),
                ({"name": "pressure"}, FIELD),
            ]
        )
        ds = open_(_write(tmp_path / "f.tgm", msg), drop_variables=["pressure_field"])
        assert list(ds.data_vars) == []
        np.testing.assert_array_equal(ds["pressure"].values, self.LEVELS)

    def test_dropping_the_file_name_drops_the_field_of_one_message(self, tmp_path: Path, caplog):
        """``drop_variables`` leaves coordinates alone when one message is opened."""
        msg = _message(
            [
                ({"name": "latitude"}, self.LEVELS),
                ({"name": "t", "id": "latitude", "dim_names": ["latitude"]}, self.LEVELS),
            ]
        )
        with caplog.at_level(logging.WARNING, logger="tensogram_xarray"):
            ds = _single(
                _write(tmp_path / "f.tgm", msg), variable_key="id", drop_variables=["latitude"]
            )
        assert list(ds.coords) == ["latitude"]
        assert list(ds.data_vars) == []
        assert not caplog.records

    @pytest.mark.parametrize("open_", [_grouped, _merged])
    def test_in_other_messages(self, tmp_path: Path, open_):
        msgs = [
            _message([({"name": "pressure", "dim_names": ["p"]}, self.LEVELS)]),
            _message([({"name": "pressure"}, FIELD)]),
        ]
        with pytest.warns(DimensionGuessWarning):
            ds = open_(
                _write(tmp_path / "f.tgm", *msgs) if False else _write(tmp_path / "g.tgm", *msgs)
            )
        np.testing.assert_array_equal(ds["pressure_field"].values, FIELD)
