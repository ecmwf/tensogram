# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""An axis without a name that gets a coordinate by its length is warned about."""

from __future__ import annotations

import gc
import warnings
import weakref
from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np
import pytest
import tensogram
import xarray as xr
from tensogram_xarray import DimensionGuessWarning, open_datasets


def _object(name: str, shape: tuple[int, ...], dim_names: list[str] | None = None) -> tuple:
    base: dict[str, Any] = {"name": name}
    if dim_names is not None:
        base["dim_names"] = dim_names
    values = np.arange(np.prod(shape), dtype=np.float64).reshape(shape)
    return base, ({"type": "ntensor", "shape": list(shape), "dtype": "float64"}, values)


def _write(path: str, *messages: list[tuple], extra: dict[str, Any] | None = None) -> str:
    with tensogram.TensogramFile.create(path) as f:
        for objects in messages:
            meta: dict[str, Any] = {"base": [base for base, _ in objects]}
            if extra is not None:
                meta["_extra_"] = extra
            f.append(meta, [data for _, data in objects])
    return path


def _stations(*names: str) -> list[tuple]:
    """Fields along one axis of 5 points, with 1-d latitude and longitude."""
    return [_object(n, (5,)) for n in ("latitude", "longitude", *names)]


OPENERS: dict[str, Callable[..., Any]] = {
    "one_message": lambda path, **kw: xr.open_dataset(path, engine="tensogram", **kw),
    "merge_objects": lambda path, **kw: xr.open_dataset(
        path, engine="tensogram", merge_objects=True, **kw
    ),
    "open_datasets": lambda path, **kw: open_datasets(path, **kw),
}


@pytest.fixture(params=list(OPENERS))
def opener(request: pytest.FixtureRequest) -> Callable[..., Any]:
    return OPENERS[request.param]


def _guesses(call: Callable[[], Any]) -> list[warnings.WarningMessage]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    return [w for w in caught if issubclass(w.category, DimensionGuessWarning)]


def test_the_category_is_a_user_warning() -> None:
    assert issubclass(DimensionGuessWarning, UserWarning)


class TestWarns:
    def test_stations_with_two_coordinates_of_one_length(self, tmp_path, opener):
        path = _write(str(tmp_path / "s.tgm"), _stations("t", "q"))
        (warning,) = _guesses(lambda: opener(path))
        text = str(warning.message)
        assert path in text
        assert "'t', 'q'" in text
        assert "axis 0 (length 5)" in text
        assert "dimension 'latitude' of coordinate 'latitude'" in text
        assert "dim_names" in text
        assert warning.filename == __file__

    def test_one_axis_and_one_coordinate(self, tmp_path, opener):
        path = _write(str(tmp_path / "s.tgm"), [_object("latitude", (5,)), _object("t", (5,))])
        assert len(_guesses(lambda: opener(path))) == 1

    def test_two_axes_of_one_length(self, tmp_path, opener):
        objects = [_object("latitude", (4,)), _object("longitude", (4,)), _object("t", (4, 4))]
        (warning,) = _guesses(lambda: opener(_write(str(tmp_path / "g.tgm"), objects)))
        assert "axis 0 (length 4)" in str(warning.message)
        assert "axis 1 (length 4)" in str(warning.message)

    def test_a_coordinate_the_field_does_not_use(self, tmp_path, opener):
        objects = [
            _object("latitude", (4,)),
            _object("longitude", (6,)),
            _object("level", (3,)),
            _object("t", (4, 6)),
        ]
        assert len(_guesses(lambda: opener(_write(str(tmp_path / "g.tgm"), objects)))) == 1

    def test_an_axis_without_a_coordinate(self, tmp_path, opener):
        objects = [_object("latitude", (4,)), _object("t", (4, 6))]
        (warning,) = _guesses(lambda: opener(_write(str(tmp_path / "g.tgm"), objects)))
        assert "axis 0 (length 4)" in str(warning.message)
        assert "axis 1" not in str(warning.message)

    def test_a_dimension_shared_by_two_coordinates(self, tmp_path, opener):
        objects = [
            _object("latitude", (5,), ["point"]),
            _object("longitude", (5,), ["point"]),
            _object("t", (5,)),
        ]
        (warning,) = _guesses(lambda: opener(_write(str(tmp_path / "p.tgm"), objects)))
        assert "dimension 'point' of coordinates 'latitude', 'longitude'" in str(warning.message)

    def test_once_for_a_file_of_several_messages(self, tmp_path):
        path = _write(
            str(tmp_path / "m.tgm"),
            _stations("t"),
            [_object("q", (5,))],  # takes the coordinate of the first message
            [_object("r", (5,))],
        )
        for name in ("merge_objects", "open_datasets"):
            (warning,) = _guesses(partial(OPENERS[name], path))
            assert "'t', 'q', 'r'" in str(warning.message)

    def test_many_variables_are_counted_not_listed(self, tmp_path):
        path = _write(str(tmp_path / "s.tgm"), _stations(*(f"v{i}" for i in range(50))))
        (warning,) = _guesses(lambda: open_datasets(path))
        assert "'v0'" in str(warning.message)
        assert "and 42 more" in str(warning.message)
        assert "'v49'" not in str(warning.message)

    def test_at_open_time_only(self, tmp_path, opener):
        path = _write(str(tmp_path / "s.tgm"), _stations("t"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DimensionGuessWarning)
            opened = opener(path)
        ds = opened[0] if isinstance(opened, list) else opened
        assert not _guesses(lambda: ds["t"].load())

    def test_the_category_silences_it(self, tmp_path, opener):
        path = _write(str(tmp_path / "s.tgm"), _stations("t"))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            warnings.filterwarnings("ignore", category=DimensionGuessWarning)
            opener(path)

    def test_a_dropped_variable_is_not_named(self, tmp_path):
        path = _write(str(tmp_path / "s.tgm"), _stations("t", "q"))
        for name in ("one_message", "merge_objects"):
            (warning,) = _guesses(partial(OPENERS[name], path, drop_variables=["q"]))
            assert "'q'" not in str(warning.message)
            assert not _guesses(partial(OPENERS[name], path, drop_variables=["t", "q"]))


class TestSilent:
    @pytest.mark.parametrize("shape", [(4, 6), (6, 4)], ids=["lat_lon", "lon_lat"])
    def test_axes_and_coordinates_pair_off(self, tmp_path, opener, shape):
        objects = [_object("latitude", (4,)), _object("longitude", (6,)), _object("t", shape)]
        assert not _guesses(lambda: opener(_write(str(tmp_path / "g.tgm"), objects)))

    def test_per_object_names(self, tmp_path, opener):
        objects = [*_stations(), _object("t", (5,), ["station"])]
        assert not _guesses(lambda: opener(_write(str(tmp_path / "s.tgm"), objects)))

    def test_per_object_names_of_a_coordinate(self, tmp_path, opener):
        objects = [*_stations(), _object("t", (5,), ["latitude"])]
        assert not _guesses(lambda: opener(_write(str(tmp_path / "s.tgm"), objects)))

    @pytest.mark.parametrize(
        "hint", [["latitude"], {"5": "latitude"}, ["station"]], ids=["list", "sizes", "other"]
    )
    def test_extra_names(self, tmp_path, opener, hint):
        path = _write(str(tmp_path / "s.tgm"), _stations("t"), extra={"dim_names": hint})
        assert not _guesses(lambda: opener(path))

    def test_the_argument(self, tmp_path, opener):
        path = _write(str(tmp_path / "s.tgm"), _stations("t"))
        assert not _guesses(lambda: opener(path, dim_names=["station"]))

    def test_the_coordinates_themselves(self, tmp_path, opener):
        assert not _guesses(lambda: opener(_write(str(tmp_path / "s.tgm"), _stations())))

    def test_no_coordinates(self, tmp_path, opener):
        assert not _guesses(lambda: opener(_write(str(tmp_path / "n.tgm"), [_object("t", (5,))])))

    def test_a_name_from_another_object_of_a_stack(self, tmp_path):
        first = [_object("latitude", (5,)), _object("t", (5,), ["latitude"])]
        second = [_object("t", (5,))]
        first[1][0]["step"], second[0][0]["step"] = 0, 1
        path = _write(str(tmp_path / "m.tgm"), first, second)
        assert not _guesses(lambda: open_datasets(path))

    def test_disagreeing_names_leave_nothing_guessed(self, tmp_path):
        # Both are "t" with nothing to stack them on: one is shown, on dim_0.
        objects = [_object("latitude", (5,)), _object("t", (5,), ["a"]), _object("t", (5,), ["b"])]
        path = _write(str(tmp_path / "d.tgm"), objects)
        assert not _guesses(lambda: open_datasets(path))


def _netcdf(name: str, shape: tuple[int, ...], *dims: str) -> tuple:
    """An object as the NetCDF importer writes it: its dimensions in ``netcdf._dims``."""
    base, data = _object(name, shape)
    base["netcdf"] = {"_dims": list(dims)}
    return base, data


class TestNetcdfNames:
    """``netcdf._dims`` confirms a match by length; it never changes it."""

    def test_a_time_series_is_quiet(self, tmp_path, opener):
        objects = [_netcdf("time", (5,), "time"), _netcdf("t", (5,), "time")]
        assert not _guesses(lambda: opener(_write(str(tmp_path / "t.tgm"), objects)))

    def test_names_of_one_dimension_are_quiet_and_change_nothing(self, tmp_path):
        objects = [_netcdf(n, (5,), "station") for n in ("latitude", "longitude", "t")]
        path = _write(str(tmp_path / "s.tgm"), objects)
        assert not _guesses(lambda: open_datasets(path))
        assert open_datasets(path)[0]["t"].dims == ("latitude",)

    def test_a_disagreement_is_named(self, tmp_path, opener):
        objects = [_netcdf("latitude", (5,), "lat"), _netcdf("t", (5,), "station")]
        (warning,) = _guesses(lambda: opener(_write(str(tmp_path / "d.tgm"), objects)))
        text = str(warning.message)
        assert "netcdf._dims names the axis 'station' and the coordinate's 'lat'" in text

    @pytest.mark.parametrize(
        "objects",
        [
            [_object("latitude", (5,)), _netcdf("t", (5,), "lat")],
            [_netcdf("latitude", (5,), "lat"), _object("t", (5,))],
            [_netcdf("latitude", (5,), "lat"), _netcdf("t", (5,), "lat", "extra")],
        ],
        ids=["coordinate_unnamed", "field_unnamed", "wrong_length"],
    )
    def test_missing_names_confirm_nothing(self, tmp_path, opener, objects):
        (warning,) = _guesses(lambda: opener(_write(str(tmp_path / "m.tgm"), objects)))
        assert "netcdf" not in str(warning.message)

    def test_each_axis_on_its_own(self, tmp_path, opener):
        # Both of one length, the names the other way round from the dict order
        # for the second axis only.
        objects = [
            _netcdf("latitude", (4,), "y"),
            _netcdf("longitude", (4,), "lon"),
            _netcdf("t", (4, 4), "y", "x"),
        ]
        (warning,) = _guesses(lambda: opener(_write(str(tmp_path / "g.tgm"), objects)))
        assert "axis 1" in str(warning.message)
        assert "axis 0" not in str(warning.message)

    def test_a_disagreement_warns_where_the_lengths_pair_off(self, tmp_path, opener):
        objects = [
            _netcdf("latitude", (4,), "lat"),
            _netcdf("longitude", (6,), "lon"),
            _netcdf("t", (4, 6), "y", "lon"),
        ]
        path = _write(str(tmp_path / "d.tgm"), objects)
        (warning,) = _guesses(lambda: opener(path))
        text = str(warning.message)
        assert "netcdf._dims names the axis 'y' and the coordinate's 'lat'" in text
        assert "axis 1" not in text
        (ds,) = open_datasets(path) if opener is OPENERS["open_datasets"] else [opener(path)]
        assert ds["t"].dims == ("latitude", "longitude")

    @pytest.mark.parametrize("second", ["time", None], ids=["named", "unnamed"])
    def test_every_array_of_a_stack_must_say_it(self, tmp_path, second):
        first = [_netcdf("time", (5,), "time"), _netcdf("t", (5,), "time")]
        other = [_netcdf("t", (5,), second) if second else _object("t", (5,))]
        first[1][0]["step"], other[0][0]["step"] = 0, 1
        path = _write(str(tmp_path / "m.tgm"), first, other)
        assert len(_guesses(lambda: open_datasets(path))) == (0 if second else 1)


def _grid(*field_dims: str, latitude: str = "latitude") -> list[tuple]:
    """A (3, 4) field and its coordinates, with NetCDF names."""
    return [
        _netcdf("latitude", (3,), latitude),
        _netcdf("longitude", (4,), "longitude"),
        _netcdf("t", (3, 4), *field_dims) if field_dims else _object("t", (3, 4)),
    ]


class TestEveryNetcdfNameCounts:
    """A name that is there is compared, whichever object holds it."""

    @pytest.mark.parametrize("first_axis", ["station", "latitude"], ids=["differs", "agrees"])
    def test_a_stack_with_an_unnamed_array(self, tmp_path, first_axis):
        first = _grid(first_axis, "longitude")
        other = [_object("t", (3, 4))]
        first[2][0]["step"], other[0][0]["step"] = 0, 1
        path = _write(str(tmp_path / "m.tgm"), first, other)
        for name in ("merge_objects", "open_datasets"):
            caught = _guesses(partial(OPENERS[name], path))
            if first_axis == "latitude":
                assert not caught
                continue
            (warning,) = caught
            text = str(warning.message)
            assert "names the axis 'station' and the coordinate's 'latitude'" in text

    def test_a_copy_of_a_coordinate_in_the_message(self, tmp_path, opener):
        copy = _netcdf("latitude", (3,), "station")
        path = _write(str(tmp_path / "c.tgm"), [*_grid("lat", "longitude", latitude="lat"), copy])
        (warning,) = _guesses(lambda: opener(path))
        assert "the coordinate's 'lat', 'station'" in str(warning.message)
        opened = opener(path)
        ds = opened[0] if isinstance(opened, list) else opened
        assert list(ds["latitude"].attrs["netcdf"]["_dims"]) == ["lat"]

    def test_a_copy_of_a_coordinate_in_a_later_message(self, tmp_path):
        path = _write(
            str(tmp_path / "c.tgm"),
            _grid("lat", "longitude", latitude="lat"),
            [_netcdf("latitude", (3,), "station")],
        )
        for name in ("merge_objects", "open_datasets"):
            (warning,) = _guesses(partial(OPENERS[name], path))
            assert "the coordinate's 'lat', 'station'" in str(warning.message)


class _Handle:
    """A ``TensogramFile`` that a weak reference can watch."""

    def __init__(self, file: Any) -> None:
        self._file = file

    def __getattr__(self, name: str) -> Any:
        return getattr(self._file, name)

    def __len__(self) -> int:
        return len(self._file)

    def __enter__(self) -> _Handle:
        return self

    def __exit__(self, *exc: object) -> None:
        self._file.__exit__(*exc)


@pytest.mark.parametrize(
    ("name", "kwargs"),
    [
        ("one_message", {}),
        ("one_message", {"drop_variables": ["q"]}),
        ("merge_objects", {}),
        ("merge_objects", {"drop_variables": ["q"]}),
        ("open_datasets", {}),
    ],
)
def test_as_an_error_it_leaves_no_file_open(tmp_path, monkeypatch, name, kwargs):
    path = _write(str(tmp_path / "s.tgm"), _stations("t", "q"))
    handles: list[weakref.ref[_Handle]] = []
    real = tensogram.TensogramFile

    class Watched:
        @staticmethod
        def open(file_path: str) -> _Handle:
            handle = _Handle(real.open(file_path))
            handles.append(weakref.ref(handle))
            return handle

    monkeypatch.setattr(tensogram, "TensogramFile", Watched)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DimensionGuessWarning)
        # The exception, and with it every frame it passed, stays alive.
        with pytest.raises(DimensionGuessWarning) as failed:
            OPENERS[name](path, **kwargs)
    gc.collect()
    assert failed.value is not None
    assert handles
    assert [ref() for ref in handles if ref() is not None] == []


def _levels_and_surface(*extra: tuple) -> list[tuple]:
    return [
        _object("latitude", (4,)),
        _object("longitude", (6,)),
        _object("level", (3,)),
        _object("t", (3, 4, 6)),
        _object("t2m", (4, 6)),
        *extra,
    ]


class TestCoordinatesUsedTogether:
    """Fields that pair off are quiet when no coordinate is left over by all of them."""

    def test_a_surface_field_beside_a_field_on_levels(self, tmp_path, opener):
        path = _write(str(tmp_path / "l.tgm"), _levels_and_surface())
        assert not _guesses(lambda: opener(path))

    def test_across_messages(self, tmp_path):
        objects = _levels_and_surface()
        path = _write(str(tmp_path / "m.tgm"), [*objects[:3], objects[4]], [objects[3]])
        for name in ("merge_objects", "open_datasets"):
            assert not _guesses(partial(OPENERS[name], path))

    def test_a_field_of_one_axis_uses_a_coordinate_and_still_warns(self, tmp_path, opener):
        objects = [
            _object("latitude", (4,)),
            _object("longitude", (6,)),
            _object("level", (3,)),
            _object("t2m", (4, 6)),
            _object("profile", (3,)),
        ]
        (warning,) = _guesses(lambda: opener(_write(str(tmp_path / "p.tgm"), objects)))
        assert "'profile'" in str(warning.message)
        assert "'t2m'" not in str(warning.message)

    def test_two_coordinates_of_one_length_are_not_one_to_one(self, tmp_path, opener):
        objects = [
            _object("latitude", (4,)),
            _object("level", (4,)),
            _object("longitude", (6,)),
            _object("named", (4, 4, 6), ["level", "latitude", "longitude"]),
            _object("t2m", (4, 6)),
        ]
        (warning,) = _guesses(lambda: opener(_write(str(tmp_path / "a.tgm"), objects)))
        assert "'t2m'" in str(warning.message)

    def test_a_name_that_does_not_fit_uses_nothing(self, tmp_path, opener):
        objects = [
            _object("latitude", (4,)),
            _object("longitude", (6,)),
            _object("level", (3,)),
            _object("t2m", (4, 6)),
            _object("odd", (5,), ["level"]),
        ]
        (warning,) = _guesses(lambda: opener(_write(str(tmp_path / "o.tgm"), objects)))
        assert "'t2m'" in str(warning.message)

    def test_a_dropped_field_still_uses_its_coordinates(self, tmp_path):
        path = _write(str(tmp_path / "l.tgm"), _levels_and_surface())
        for name in ("one_message", "merge_objects"):
            assert not _guesses(partial(OPENERS[name], path, drop_variables=["t"]))

    def test_a_dropped_field_of_another_rank_and_the_argument(self, tmp_path):
        objects = [_object("t", (4, 6)), _object("other", (5,))]
        path = _write(str(tmp_path / "d.tgm"), objects)
        ds = xr.open_dataset(
            path, engine="tensogram", dim_names=["a", "b"], drop_variables=["other"]
        )
        assert ds["t"].dims == ("a", "b")
