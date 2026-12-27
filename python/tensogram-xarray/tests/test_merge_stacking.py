# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""How ``open_datasets`` stacks the objects of a variable, and joins chunked arrays.

The last part builds files the way a feature-extraction producer does (one
message per (member, step) coverage, lat/lon repeated, fields split into
blocks) and checks the user-facing result.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path

import numpy as np
import pytest
import tensogram
import xarray as xr
from tensogram_xarray import open_datasets


def _message(objects, extra=None, compression="none"):
    """One message from ``[(base_entry, array), ...]``."""
    meta = {"version": 3, "base": [b for b, _ in objects], "_extra_": dict(extra or {})}
    payload = []
    for _, a in objects:
        desc = {"type": "ntensor", "shape": list(a.shape), "dtype": str(a.dtype)}
        if compression != "none":
            desc["compression"] = compression
        payload.append((desc, np.ascontiguousarray(a)))
    return tensogram.encode(meta, payload)


def _write(path: Path, *messages: bytes) -> str:
    path.write_bytes(b"".join(messages))
    return str(path)


def _one(path: str) -> xr.Dataset:
    datasets = open_datasets(path)
    assert len(datasets) == 1, [dict(d.sizes) for d in datasets]
    return datasets[0]


class TestOuterDimensions:
    def test_scalar_selection_drops_the_outer_dim(self, tmp_path: Path):
        msgs = [_message([({"name": "v", "step": s}, np.full(3, float(s)))]) for s in (0, 6, 12)]
        ds = _one(_write(tmp_path / "f.tgm", *msgs))
        sel = ds["v"].sel(step=6)
        assert sel.shape == sel.values.shape == (3,)
        np.testing.assert_array_equal(sel.values, [6, 6, 6])
        assert ds["v"].isel(step=-1).values.shape == (3,)

    def test_nested_extra_and_base_maps_are_merged(self, tmp_path: Path):
        """``mars`` in ``_extra_`` and in ``base[i]`` both count: ``mars.step`` stacks."""
        msgs = [
            _message(
                [({"name": "v", "mars": {"param": "167"}}, np.full(3, float(s)))],
                extra={"mars": {"step": s}},
            )
            for s in (0, 6, 12)
        ]
        ds = _one(_write(tmp_path / "f.tgm", *msgs))
        assert ds["v"].dims == ("mars.step", "dim_0")
        assert list(ds["mars.step"].values) == [0, 6, 12]
        assert ds["v"].attrs["mars.param"] == "167"

    def test_keys_changing_together_are_one_dim(self, tmp_path: Path):
        """An index, a namespaced key and a list label vary together: one dim, the rest coords."""
        msgs = [
            _message(
                [({"name": "v"}, np.full(3, float(s)))],
                extra={"coverage": i, "mars": {"step": s}, "times": [f"t{s}"]},
            )
            for i, s in enumerate((0, 6, 12))
        ]
        ds = _one(_write(tmp_path / "f.tgm", *msgs))
        assert ds["v"].dims == ("mars.step", "dim_0")
        assert list(ds["coverage"].values) == [0, 1, 2]
        assert ds["coverage"].dims == ("mars.step",)
        assert list(ds["times"].values) == [["t0"], ["t6"], ["t12"]]
        np.testing.assert_array_equal(ds["v"].sel({"mars.step": 12}).values, [12, 12, 12])

    def test_running_index_is_a_label_not_an_axis(self, tmp_path: Path):
        """``coverage`` numbers (member, step) pairs; the axes are member and step."""
        msgs, i = [], 0
        for number in (0, 1, 2):
            for step in (0, 6):
                extra = {
                    "coverage": i,
                    "mars": {"number": number, "step": step, "type": "pf" if number else "cf"},
                }
                msgs.append(
                    _message([({"name": "v"}, np.full(2, 10.0 * number + step))], extra=extra)
                )
                i += 1
        ds = _one(_write(tmp_path / "f.tgm", *msgs))
        assert ds["v"].dims == ("mars.number", "mars.step", "dim_0")
        assert ds["coverage"].dims == ("mars.number", "mars.step")
        assert ds["mars.type"].dims == ("mars.number",)
        assert list(ds["mars.type"].values) == ["cf", "pf", "pf"]
        np.testing.assert_array_equal(
            ds["v"].sel({"mars.number": 2, "mars.step": 6}).values, [26, 26]
        )

    def test_incomplete_grid_keeps_the_first_object_with_a_warning(self, tmp_path: Path, caplog):
        combos = [("d1", "L1"), ("d1", "L2"), ("d2", "L1")]
        msgs = [
            _message([({"name": "v", "date": d, "lev": lv}, np.full(2, float(i)))])
            for i, (d, lv) in enumerate(combos)
        ]
        with caplog.at_level(logging.WARNING, logger="tensogram_xarray"):
            ds = _one(_write(tmp_path / "f.tgm", *msgs))
        assert ds["v"].dims == ("dim_0",)
        np.testing.assert_array_equal(ds["v"].values, [0, 0])
        assert any("cannot form a hypercube" in r.message for r in caplog.records)

    def test_axis_keys_name_the_dimension(self, tmp_path: Path):
        """A control and one perturbed member: type and number change together."""
        msgs = [
            _message(
                [({"name": "v"}, np.full(2, float(number * 10 + step)))],
                extra={
                    "mars": {"type": "cf" if number == 0 else "pf", "number": number, "step": step}
                },
            )
            for number in (0, 1)
            for step in (0, 6)
        ]
        ds = _one(_write(tmp_path / "f.tgm", *msgs))
        assert ds["v"].dims == ("mars.number", "mars.step", "dim_0")
        assert ds["mars.type"].dims == ("mars.number",)
        assert float(ds["v"].sel({"mars.number": 1, "mars.step": 6})[0]) == 16.0


class TestChunkOffset:
    @pytest.mark.parametrize("compression", ["none", "zstd"])
    def test_blocks_across_messages_are_joined(self, tmp_path: Path, compression):
        full = np.arange(10.0)
        msgs = [
            _message(
                [({"name": "v", "chunk_offset": [start]}, full[start : start + 4])],
                compression=compression,
            )
            for start in (8, 0, 4)  # out of order on purpose
        ]
        ds = _one(_write(tmp_path / "f.tgm", *msgs))
        assert ds["v"].shape == (10,)
        assert "chunk_offset" not in ds["v"].attrs
        np.testing.assert_array_equal(ds["v"].values, full)
        np.testing.assert_array_equal(ds["v"][3:9:2].values, full[3:9:2])
        assert float(ds["v"][-1]) == 9.0

    def test_2d_blocks_are_joined(self, tmp_path: Path):
        full = np.arange(4 * 6.0).reshape(4, 6)
        blocks = [((r, c), full[r : r + 2, c : c + 3]) for r in (0, 2) for c in (0, 3)]
        msg = _message([({"name": "v", "chunk_offset": list(off)}, b) for off, b in blocks])
        ds = _one(_write(tmp_path / "f.tgm", msg))
        np.testing.assert_array_equal(ds["v"].values, full)
        np.testing.assert_array_equal(ds["v"][1:3, 2:5].values, full[1:3, 2:5])
        np.testing.assert_array_equal(ds["v"][3, :].values, full[3, :])

    def test_blocks_that_do_not_tile_raise(self, tmp_path: Path):
        msgs = [
            _message([({"name": "v", "chunk_offset": [start]}, np.ones(4))]) for start in (0, 2)
        ]
        with pytest.raises(ValueError, match="do not tile"):
            _one(_write(tmp_path / "f.tgm", *msgs))

    def test_staggered_2d_blocks_are_joined(self, tmp_path: Path):
        """Rows of blocks with edges at different columns (bricks)."""
        full = np.arange(4 * 6.0).reshape(4, 6)
        cuts = {0: (0, 2, 6), 1: (0, 4, 6), 2: (0, 3, 6), 3: (0, 1, 6)}
        blocks = [
            ((r, a), full[r : r + 1, a:b]) for r, c in cuts.items() for a, b in zip(c, c[1:])
        ]
        msg = _message([({"name": "v", "chunk_offset": list(off)}, b) for off, b in blocks])
        ds = _one(_write(tmp_path / "f.tgm", msg))
        np.testing.assert_array_equal(ds["v"].values, full)
        np.testing.assert_array_equal(ds["v"][::-1, 4:0:-2].values, full[::-1, 4:0:-2])

    def test_overlapping_2d_blocks_raise(self, tmp_path: Path):
        full = np.arange(4 * 6.0).reshape(4, 6)
        blocks = [((0, 0), full[:2, :4]), ((0, 3), full[:2, 3:]), ((2, 0), full[2:, :])]
        msg = _message([({"name": "v", "chunk_offset": list(off)}, b) for off, b in blocks])
        with pytest.raises(ValueError, match="do not tile"):
            _one(_write(tmp_path / "f.tgm", msg))

    def test_coordinates_that_differ_between_messages_raise(self, tmp_path: Path):
        """Each message repeats its latitude; the second one has other values."""
        msgs = [
            _message(
                [
                    ({"name": "latitude", "dim_names": ["point"]}, lat),
                    ({"name": "t", "dim_names": ["point"]}, np.full(3, float(step))),
                ],
                extra={"mars": {"step": step}},
            )
            for step, lat in ((0, np.array([46.0, 47.0, 48.0])), (6, np.array([50.0, 51.0, 52.0])))
        ]
        with pytest.raises(ValueError, match="'latitude' has other values"):
            open_datasets(_write(tmp_path / "f.tgm", *msgs))

    def test_repeated_coordinates_are_read_once(self, tmp_path: Path):
        lat = np.array([46.0, 47.0, 48.0])
        msgs = [
            _message(
                [
                    ({"name": "latitude", "dim_names": ["point"]}, lat),
                    ({"name": "t", "dim_names": ["point"]}, np.full(3, float(step))),
                ],
                extra={"mars": {"step": step}},
            )
            for step in (0, 6)
        ]
        ds = _one(_write(tmp_path / "f.tgm", *msgs))
        assert ds["t"].dims == ("mars.step", "point")
        np.testing.assert_array_equal(ds["latitude"].values, lat)


class TestUnstructuredPoints:
    def _points(self):
        lat = np.array([46.0, 46.5, 47.0])
        lon = np.array([7.0, 8.5, 6.0])
        return lat, lon

    def test_single_message_coords_share_the_point_dim(self, tmp_path: Path):
        lat, lon = self._points()
        hint = {"dim_names": ["point"]}
        msg = _message(
            [
                ({"name": "latitude", **hint}, lat),
                ({"name": "longitude", **hint}, lon),
                ({"name": "t", **hint}, lat * 2),
            ]
        )
        ds = xr.open_dataset(_write(tmp_path / "f.tgm", msg), engine="tensogram")
        assert ds["t"].dims == ds["latitude"].dims == ds["longitude"].dims == ("point",)
        np.testing.assert_array_equal(ds["longitude"].values, lon)

    def test_merged_coords_share_the_point_dim(self, tmp_path: Path):
        lat, lon = self._points()
        hint = {"dim_names": ["point"]}
        msgs = [
            _message(
                [
                    ({"name": "latitude", **hint}, lat),
                    ({"name": "longitude", **hint}, lon),
                    ({"name": "t", **hint}, lat + s),
                ],
                extra={"mars": {"step": s}},
            )
            for s in (0, 1)
        ]
        ds = _one(_write(tmp_path / "f.tgm", *msgs))
        assert ds["t"].dims == ("mars.step", "point")
        assert ds["latitude"].dims == ds["longitude"].dims == ("point",)


def _packed(values: np.ndarray, pipeline: str) -> tuple[dict, np.ndarray]:
    """Descriptor whose storage parameters depend on the values."""
    desc = {"type": "ntensor", "shape": list(values.shape), "dtype": "float64"}
    if pipeline == "simple_packing":
        desc["encoding"] = "simple_packing"
        desc.update(tensogram.compute_packing_params(values, 16, 0))
    else:
        desc.update(
            compression="szip",
            filter="shuffle",
            shuffle_element_size=8,
            szip_rsi=128,
            szip_block_size=16,
            szip_flags=8,
        )
    return desc, values


class TestStorageParameters:
    """How a payload is stored does not change what the object is."""

    @pytest.mark.parametrize("pipeline", ["simple_packing", "szip"])
    def test_blocks_are_joined_whatever_their_storage_parameters(self, tmp_path: Path, pipeline):
        full = np.random.default_rng(0).uniform(200, 300, 3 * 4096)
        msgs = [
            tensogram.encode(
                {"base": [{"name": "v", "chunk_offset": [start]}]},
                [_packed(full[start : start + 4096], pipeline)],
            )
            for start in (0, 4096, 8192)
        ]
        ds = _one(_write(tmp_path / "f.tgm", *msgs))
        assert ds["v"].shape == full.shape
        np.testing.assert_allclose(ds["v"].values, full, atol=0.01)
        assert not {"sp_reference_value", "szip_block_offsets"} & set(ds["v"].attrs)

    def test_storage_parameters_are_never_dimensions(self, tmp_path: Path):
        """Reference values and scale factors here form a 2 x 2 grid of their own."""
        fields = [np.linspace(low, low + span, 64) for low in (0, 5) for span in (1, 1000)]
        msgs = [
            tensogram.encode(
                {"base": [{"name": "v"}], "_extra_": {"step": step}},
                [_packed(values, "simple_packing")],
            )
            for step, values in enumerate(fields)
        ]
        ds = _one(_write(tmp_path / "f.tgm", *msgs))
        assert ds["v"].dims == ("step", "dim_0")
        assert list(ds.coords) == ["step"]
        assert ds["v"].attrs["sp_bits_per_value"] == 16  # shared by all: still an attribute


class TestWhatIsNotShownIsNamed:
    def test_the_warning_names_the_objects_left_out(self, tmp_path: Path, caplog):
        msgs = [_message([({"name": "v"}, np.full(2, float(i)))]) for i in range(3)]
        with caplog.at_level(logging.WARNING, logger="tensogram_xarray"):
            _one(_write(tmp_path / "f.tgm", *msgs))
        assert "messages 1-2, object 0" in caplog.text
        assert "f.tgm" in caplog.text

    def test_the_error_names_a_missing_combination(self, tmp_path: Path):
        combos = [(0, 500), (6, 500), (0, 850), (0, 850)]
        msgs = [
            _message([({"name": "v", "step": step, "level": level}, np.ones(2))])
            for step, level in combos
        ]
        with pytest.raises(ValueError, match="no object for level=850, step=6"):
            open_datasets(_write(tmp_path / "f.tgm", *msgs))


class TestNameClashes:
    def test_a_metadata_key_named_like_a_variable(self, tmp_path: Path):
        msgs = [
            _message(
                [({"name": "t", "u": label}, np.ones(2)), ({"name": "u"}, np.zeros(2))],
                extra={"step": step},
            )
            for step, label in ((0, "p"), (6, "q"))
        ]
        ds = _one(_write(tmp_path / "f.tgm", *msgs))
        assert sorted(ds.data_vars) == ["t", "u"]
        assert list(ds["u_t"].values) == ["p", "q"]

    def test_an_outer_key_named_like_an_inner_dim(self, tmp_path: Path):
        msgs = [
            _message([({"name": "t", "dim_names": ["point"]}, np.ones(3))], extra={"point": p})
            for p in (0, 1)
        ]
        ds = _one(_write(tmp_path / "f.tgm", *msgs))
        assert ds["t"].dims == ("point_t", "point")


class TestMergeObjects:
    """``merge_objects=True`` puts everything in one Dataset when it fits."""

    def _open(self, path: str) -> xr.Dataset:
        return xr.open_dataset(path, engine="tensogram", merge_objects=True)

    def test_variables_of_several_dtypes(self, tmp_path: Path):
        msg = _message([({"name": "t"}, np.full(3, 1.5)), ({"name": "mask"}, np.arange(3))])
        ds = self._open(_write(tmp_path / "f.tgm", msg))
        assert sorted(ds.data_vars) == ["mask", "t"]
        np.testing.assert_array_equal(ds["mask"].values, [0, 1, 2])

    def test_variables_on_some_of_the_dims(self, tmp_path: Path):
        msg = _message(
            [
                ({"name": "t", "dim_names": ["y", "x"]}, np.ones((3, 5))),
                ({"name": "zonal", "dim_names": ["y"]}, np.zeros(3)),
            ]
        )
        ds = self._open(_write(tmp_path / "f.tgm", msg))
        assert ds["t"].dims == ("y", "x")
        assert ds["zonal"].dims == ("y",)

    def test_unnamed_dims_of_other_sizes_get_their_own_name(self, tmp_path: Path):
        msgs = [
            _message([({"name": "t"}, np.ones(3))], extra={"source": "s"}),
            _message([({"name": "aux"}, np.zeros(7))], extra={"source": "s"}),
        ]
        ds = self._open(_write(tmp_path / "f.tgm", *msgs))
        assert dict(ds.sizes) == {"t_dim_0": 3, "aux_dim_0": 7}
        assert ds.attrs["source"] == "s"

    def test_an_attribute_of_one_variable_only_is_not_a_dataset_attribute(self, tmp_path: Path):
        msg = _message(
            [({"name": "t", "a": 1}, np.ones(3)), ({"name": "n", "a": 2}, np.arange(3))]
        )
        ds = self._open(_write(tmp_path / "f.tgm", msg))
        assert "a" not in ds.attrs
        assert (ds["t"].attrs["a"], ds["n"].attrs["a"]) == (1, 2)

    def test_one_name_with_two_shapes_raises(self, tmp_path: Path):
        msgs = [_message([({"name": "t"}, np.ones(n))]) for n in (3, 5)]
        with pytest.raises(ValueError, match=r"'t'.*open_datasets"):
            self._open(_write(tmp_path / "f.tgm", *msgs))

    def test_one_dim_with_other_labels_raises(self, tmp_path: Path):
        msgs = [
            _message([({"name": name}, np.ones(3, dtype=dtype))], extra={"step": step})
            for name, dtype, steps in (("t", "float64", (0, 6)), ("n", "int32", (0, 12)))
            for step in steps
        ]
        with pytest.raises(ValueError, match="open_datasets"):
            self._open(_write(tmp_path / "f.tgm", *msgs))


class TestHandles:
    def test_a_merged_dataset_can_be_pickled(self, tmp_path: Path):
        """Dask sends Datasets to other processes; the file is reopened there."""
        msgs = [_message([({"name": "v", "step": s}, np.full(3, float(s)))]) for s in (0, 6)]
        ds = _one(_write(tmp_path / "f.tgm", *msgs))
        copy = pickle.loads(pickle.dumps(ds))
        np.testing.assert_array_equal(copy["v"].values, ds["v"].values)

    def test_a_damaged_repeated_coordinate_is_reported_as_damaged(self, tmp_path: Path):
        lat = np.array([46.25, 47.25, 48.25])
        msg = _message([({"name": "latitude", "chunk_offset": [0]}, lat)])
        damaged = bytearray(msg)
        damaged[msg.find(lat.tobytes()) + 3] ^= 0xFF
        path = _write(tmp_path / "f.tgm", msg, bytes(damaged))
        with pytest.raises(tensogram.HashMismatchError):
            open_datasets(path, verify_hash=True)


def _single(path: str, **kwargs) -> xr.Dataset:
    return xr.open_dataset(path, engine="tensogram", **kwargs)


def _merged(path: str) -> xr.Dataset:
    return _single(path, merge_objects=True)


class TestHintsWinOverSizes:
    """A coordinate of the same size does not rename a hinted axis."""

    VALUES = np.arange(3.0)
    LATITUDE = ({"name": "latitude", "dim_names": ["point"]}, VALUES + 40)

    @pytest.mark.parametrize("open_", [_single, _merged])
    @pytest.mark.parametrize(
        ("own", "extra"),
        [
            ({"dim_names": ["station"]}, {}),
            ({}, {"dim_names": ["station"]}),
            ({}, {"dim_names": {"3": "station"}}),
        ],
    )
    def test_the_hinted_name_is_used(self, tmp_path: Path, open_, own, extra):
        msg = _message([self.LATITUDE, ({"name": "f", **own}, self.VALUES)], extra=extra)
        ds = open_(_write(tmp_path / "f.tgm", msg))
        assert ds["f"].dims == ("station",)
        assert ds["latitude"].dims == ("point",)

    def test_a_hint_naming_a_coordinate_by_an_alias_shares_its_dim(self, tmp_path: Path):
        msg = _message(
            [
                ({"name": "latitude"}, self.VALUES),
                ({"name": "f", "dim_names": ["lat"]}, self.VALUES),
            ]
        )
        ds = _single(_write(tmp_path / "f.tgm", msg))
        assert ds["f"].dims == ("latitude",)

    @pytest.mark.parametrize("open_", [_single, _merged])
    def test_a_message_hint_names_coordinates_too(self, tmp_path: Path, open_):
        msg = _message(
            [({"name": "latitude"}, self.VALUES + 40), ({"name": "f"}, self.VALUES)],
            extra={"dim_names": ["values"]},
        )
        ds = open_(_write(tmp_path / "f.tgm", msg))
        assert ds["f"].dims == ds["latitude"].dims == ("values",)

    @pytest.mark.parametrize("open_", [_single, _merged])
    def test_one_message_name_for_several_sizes_does_not_clash(self, tmp_path: Path, open_):
        """The list names the axis of every 1-d object, but they differ in size."""
        msg = _message(
            [
                ({"name": "latitude"}, self.VALUES),
                ({"name": "level"}, np.arange(5.0)),
                ({"name": "f"}, self.VALUES),
            ],
            extra={"dim_names": ["values"]},
        )
        ds = open_(_write(tmp_path / "f.tgm", msg))
        assert ds["f"].dims == ("values",)
        assert ds["latitude"].dims == ("latitude",)
        assert ds["level"].dims == ("level",)

    def test_blocks_on_other_dims_are_not_joined(self, tmp_path: Path):
        msgs = [
            _message([({"name": "f", "chunk_offset": [start], "dim_names": [dim]}, self.VALUES)])
            for start, dim in ((0, "station"), (3, "point"))
        ]
        with pytest.raises(ValueError, match=r"dim_names \('point',\).*do not tile"):
            open_datasets(_write(tmp_path / "f.tgm", *msgs))

    def test_blocks_agreeing_through_the_message_hint_are_joined(self, tmp_path: Path):
        msgs = [
            _message([({"name": "f", "chunk_offset": [0], "dim_names": ["p"]}, np.ones(3))]),
            _message(
                [({"name": "f", "chunk_offset": [3]}, np.ones(2))], extra={"dim_names": ["p"]}
            ),
        ]
        ds = _one(_write(tmp_path / "f.tgm", *msgs))
        assert ds["f"].shape == (5,)

    def test_repeated_coordinates_on_other_dims_raise(self, tmp_path: Path):
        msgs = [
            _message(
                [
                    ({"name": "latitude", "dim_names": [dim]}, self.VALUES),
                    ({"name": "f", "dim_names": [dim]}, self.VALUES + step),
                ],
                extra={"step": step},
            )
            for step, dim in ((0, "point"), (1, "station"))
        ]
        with pytest.raises(ValueError, match=r"'latitude' lies along \('station',\)"):
            open_datasets(_write(tmp_path / "f.tgm", *msgs))


class TestOneNameTwiceInAMessage:
    """The first object is shown; the others are named, not silently replaced."""

    @pytest.mark.parametrize("kwargs", [{}, {"message_index": 0}])
    def test_variables(self, tmp_path: Path, caplog, kwargs):
        msg = _message([({"name": "t"}, np.full(3, float(i))) for i in range(3)])
        with caplog.at_level(logging.WARNING, logger="tensogram_xarray"):
            ds = _single(_write(tmp_path / "f.tgm", msg), **kwargs)
        np.testing.assert_array_equal(ds["t"].values, [0, 0, 0])
        assert "message 0, objects 1-2" in caplog.text
        assert "decode_object" in caplog.text
        assert "variable_key" in caplog.text

    def test_variable_key_tells_them_apart(self, tmp_path: Path, caplog):
        msg = _message([({"name": "t", "id": f"t{i}"}, np.full(3, float(i))) for i in range(2)])
        with caplog.at_level(logging.WARNING, logger="tensogram_xarray"):
            ds = _single(_write(tmp_path / "f.tgm", msg), variable_key="id")
        assert sorted(ds.data_vars) == ["t0", "t1"]
        assert not caplog.records

    def test_coordinates_with_other_values(self, tmp_path: Path, caplog):
        msg = _message(
            [
                ({"name": "latitude"}, np.arange(3.0)),
                ({"name": "lat"}, np.arange(3.0) + 1),
                ({"name": "t"}, np.ones(3)),
            ]
        )
        with caplog.at_level(logging.WARNING, logger="tensogram_xarray"):
            ds = _single(_write(tmp_path / "f.tgm", msg))
        np.testing.assert_array_equal(ds["latitude"].values, [0, 1, 2])
        assert "coordinate 'latitude'" in caplog.text
        assert "message 0, object 1" in caplog.text

    def test_identical_copies_of_a_coordinate_are_one(self, tmp_path: Path, caplog):
        lat = ({"name": "latitude"}, np.arange(3.0))
        msg = _message([lat, lat, ({"name": "t"}, np.ones(3))])
        with caplog.at_level(logging.WARNING, logger="tensogram_xarray"):
            ds = _single(_write(tmp_path / "f.tgm", msg))
        assert list(ds.coords) == ["latitude"]
        assert not caplog.records

    def test_dropped_variables_are_not_reported(self, tmp_path: Path, caplog):
        msg = _message([({"name": "t"}, np.ones(3)), ({"name": "t"}, np.zeros(3))])
        with caplog.at_level(logging.WARNING, logger="tensogram_xarray"):
            ds = _single(_write(tmp_path / "f.tgm", msg), drop_variables=["t"])
        assert not ds.data_vars
        assert not caplog.records


class TestEveryOmittedObjectIsNamed:
    def test_more_than_ten_objects_over_several_messages(self, tmp_path: Path, caplog):
        msgs = [_message([({"name": "t"}, np.ones(2)) for _ in range(20)]) for _ in range(3)]
        with caplog.at_level(logging.WARNING, logger="tensogram_xarray"):
            _one(_write(tmp_path / "f.tgm", *msgs))
        assert "message 0, objects 1-19; messages 1-2, objects 0-19" in caplog.text

    def test_every_block_of_an_omitted_array(self, tmp_path: Path, caplog):
        """Two arrays that only their dimensions tell apart, each in two blocks."""
        msgs = [
            _message(
                [
                    ({"name": "t", "chunk_offset": [start], "dim_names": [dim]}, np.ones(2))
                    for start in (0, 2)
                ]
            )
            for dim in ("p", "q")
        ]
        with caplog.at_level(logging.WARNING, logger="tensogram_xarray"):
            _one(_write(tmp_path / "f.tgm", *msgs))
        assert "message 1, objects 0-1" in caplog.text


class TestCoordinateNames:
    """An object named ``pressure``, ``level``, … with several dimensions is a
    coordinate when all of them have names."""

    def test_several_dimensions_without_names_are_data(self, tmp_path: Path):
        msg = _message([({"name": "pressure"}, np.ones((2, 3))), ({"name": "t"}, np.ones((2, 3)))])
        ds = _single(_write(tmp_path / "f.tgm", msg))
        assert list(ds.coords) == []
        assert list(ds.data_vars) == ["pressure", "t"]

    def test_several_named_dimensions(self, tmp_path: Path):
        hint = {"dim_names": ["y", "x"]}
        msg = _message(
            [
                ({"name": "pressure", **hint}, np.ones((2, 3))),
                ({"name": "t", **hint}, np.ones((2, 3))),
            ]
        )
        ds = _single(_write(tmp_path / "f.tgm", msg))
        assert list(ds.coords) == ["pressure"]
        assert ds["pressure"].dims == ("y", "x")


class TestStackedObjectsAgreeOnDims:
    """Objects are stacked only when the hints that apply to each one agree."""

    VALUES = np.arange(3.0)

    def _two_steps(self, tmp_path: Path, first: tuple, second: tuple) -> str:
        """One ``t`` per step, each with its ``(base entry hint, message hint)``."""
        msgs = [
            _message([({"name": "t", "step": step, **own}, self.VALUES + step)], extra=extra)
            for step, (own, extra) in zip((0, 6), (first, second))
        ]
        return _write(tmp_path / "f.tgm", *msgs)

    @pytest.mark.parametrize("open_", [open_datasets, _merged])
    @pytest.mark.parametrize(
        ("first", "second"),
        [
            (({"dim_names": ["point"]}, {}), ({}, {"dim_names": ["station"]})),
            (({}, {"dim_names": ["point"]}), ({"dim_names": ["station"]}, {})),
            (({"dim_names": ["point"]}, {}), ({"dim_names": ["station"]}, {})),
            (({}, {"dim_names": ["point"]}), ({}, {"dim_names": {"3": "station"}})),
        ],
    )
    def test_other_names_are_refused(self, tmp_path: Path, open_, first, second):
        path = self._two_steps(tmp_path, first, second)
        with pytest.raises(ValueError, match=r"'station',\) in message 1, object 0"):
            open_(path)

    @pytest.mark.parametrize(
        ("first", "second"),
        [
            (({"dim_names": ["point"]}, {}), ({}, {"dim_names": ["point"]})),
            (({"dim_names": ["point"]}, {}), ({}, {})),
            (({}, {}), ({}, {"dim_names": {"3": "point"}})),
        ],
    )
    def test_agreeing_or_missing_hints_are_stacked(self, tmp_path: Path, first, second):
        ds = _one(self._two_steps(tmp_path, first, second))
        assert ds["t"].dims == ("step", "point")

    def test_two_names_for_one_coordinate_agree(self, tmp_path: Path):
        msgs = [
            _message(
                [
                    ({"name": "latitude"}, self.VALUES),
                    ({"name": "t", "step": step, "dim_names": [dim]}, self.VALUES + step),
                ]
            )
            for step, dim in ((0, "lat"), (6, "latitude"))
        ]
        ds = _one(_write(tmp_path / "f.tgm", *msgs))
        assert ds["t"].dims == ("step", "latitude")

    def test_an_object_left_out_does_not_name_the_one_shown(self, tmp_path: Path):
        msgs = [
            _message([({"name": "t"}, self.VALUES)]),
            _message([({"name": "t", "dim_names": ["station"]}, self.VALUES)]),
        ]
        ds = _one(_write(tmp_path / "f.tgm", *msgs))
        assert ds["t"].dims == ("dim_0",)


def test_two_outer_dims_of_one_variable_never_share_a_name(tmp_path: Path):
    """``step`` is another variable's axis; its suffix ``step_t`` is a key of ``t`` too."""
    msgs = [
        _message([({"name": "t", "step": i, "step_t": j}, np.full(3, 10.0 * i + j))])
        for i in (0, 1)
        for j in (0, 1)
    ]
    msgs.append(_message([({"name": "u", "dim_names": ["step"]}, np.zeros(3))]))
    ds = _merged(_write(tmp_path / "f.tgm", *msgs))
    assert ds["t"].dims == ("step_t_t", "step_t", "dim_0")
    assert float(ds["t"].sel(step_t_t=1, step_t=0)[0]) == 10.0
    assert ds["u"].dims == ("step",)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ({}, {"dim_names": {"6": "station"}}),  # names the joined size, later block only
        ({"dim_names": {"3": "station"}}, {"dim_names": {"3": "station"}}),  # the blocks' size
    ],
)
def test_the_hints_of_every_block_name_the_joined_array(tmp_path: Path, first, second):
    blocks = [
        _message([({"name": "v", "step": 0, "chunk_offset": [start]}, np.ones(3))], extra=extra)
        for start, extra in ((0, first), (3, second))
    ]
    alone = _one(_write(tmp_path / "alone.tgm", *blocks))
    assert alone["v"].dims == ("station",)

    other = _message([({"name": "v", "step": 6, "dim_names": ["point"]}, np.ones(6))])
    with pytest.raises(ValueError, match="dimensions differently"):
        open_datasets(_write(tmp_path / "f.tgm", *blocks, other))


def test_a_hint_is_bound_to_a_coordinate_once(tmp_path: Path):
    """``latitude`` lies along ``lon``, itself an alias of the ``longitude`` coordinate."""
    msgs = [
        _message(
            [
                ({"name": "latitude", "dim_names": ["lon"]}, np.arange(3.0)),
                ({"name": "longitude", "dim_names": ["point"]}, np.arange(3.0)),
                ({"name": "f", "step": step, "dim_names": ["latitude"]}, np.full(3, float(step))),
            ]
        )
        for step in (0, 6)
    ]
    ds = _one(_write(tmp_path / "f.tgm", *msgs))
    assert ds["f"].dims == ("step", "lon")


def test_a_size_to_name_hint_is_not_metadata(tmp_path: Path):
    """``{size: name}`` is a map, and must not be flattened into ``dim_names.3``."""
    msgs = [
        _message([({"name": "t"}, np.ones(3))], extra={"dim_names": {"3": "cell"}, "step": step})
        for step in (0, 6)
    ]
    ds = _one(_write(tmp_path / "f.tgm", *msgs))
    assert ds["t"].dims == ("step", "cell")
    assert not [key for key in [*ds.attrs, *ds["t"].attrs] if key.startswith("dim_names")]


def test_blocks_naming_the_whole_axis_differently_are_refused(tmp_path: Path):
    """``{size: name}`` hints for the joined size only show once the blocks are joined."""
    msgs = [
        _message(
            [({"name": "v", "chunk_offset": [start]}, np.ones(3))],
            extra={"dim_names": {"6": name}},
        )
        for start, name in ((0, "point"), (3, "station"))
    ]
    with pytest.raises(ValueError, match=r"dimensions differently.*'station'"):
        open_datasets(_write(tmp_path / "f.tgm", *msgs))


class TestOuterDimsAreTheirOwn:
    """A dimension made by stacking never takes the name of another axis."""

    STEPS = (0, 6, 12)

    def _stacked(self, extra_object, key: str = "step") -> list[bytes]:
        msgs = [
            _message([({"name": "t", key: value}, np.full(5, float(value)))])
            for value in self.STEPS
        ]
        return [*msgs, _message([extra_object])]

    @pytest.mark.parametrize("dtype", ["float64", "int32"])  # same group, another group
    def test_another_variables_inner_dim(self, tmp_path: Path, dtype):
        shape = 5 if dtype == "float64" else 3
        other = ({"name": "u", "dim_names": ["step"]}, np.arange(shape, dtype=dtype))
        path = _write(tmp_path / "f.tgm", *self._stacked(other))
        ds = _merged(path)
        assert ds["t"].dims == ("step_t", "dim_0")
        assert ds["u"].dims == ("step",)
        assert "step" not in ds.coords
        assert list(ds["step_t"].values) == list(self.STEPS)
        for part in open_datasets(path):
            assert "step" not in part.coords

    def test_a_coordinates_dim(self, tmp_path: Path):
        latitude = ({"name": "latitude", "dim_names": ["point"]}, np.arange(3.0))
        path = _write(tmp_path / "f.tgm", *self._stacked(latitude, key="point"))
        ds = _one(path)
        assert ds["t"].dims == ("point_t", "dim_0")
        assert ds["latitude"].dims == ("point",)
        assert "point" not in ds.coords


def test_a_message_hint_places_coords_whatever_other_messages_hold(tmp_path: Path):
    hint = {"dim_names": ["values"]}
    msgs = [
        _message(
            [({"name": "latitude"}, np.arange(3.0)), ({"name": "f"}, np.ones(3))], extra=hint
        ),
        _message([({"name": "g"}, np.ones(5))], extra={"dim_names": ["cell"]}),
    ]
    for ds in open_datasets(_write(tmp_path / "f.tgm", *msgs)):
        assert ds["latitude"].dims == ("values",)


class TestFeatureExtractionLayout:
    """Files shaped like polytope-mars' ``format: tensogram`` output."""

    N = 10
    BLOCK = 4  # values per object: every field is split in three blocks

    def _write_stream(self, path: Path, numbers=(0, 1), steps=(0, 3), levels=(500, 850)):
        rng = np.random.default_rng(0)
        lat = np.sort(rng.uniform(45, 48, self.N))
        lon = rng.uniform(5, 11, self.N)
        common = {"schema": "polytope-feature-extraction", "domain_type": "MultiPoint"}
        msgs = [_message([], extra={**common, "parameters": [{"id": "130", "shortname": "t"}]})]
        truth, coverage = {}, 0
        for number in numbers:
            for step in steps:
                extra = {
                    **common,
                    "coverage": coverage,
                    "mars": {"class": "od", "number": number, "step": step},
                    "time_values": [f"2026-01-01T{step:02d}:00:00Z"],
                    "levels": list(levels),
                    "n_points": self.N,
                }
                objects = []
                arrays = [("latitude", None, lat), ("longitude", None, lon)]
                for level in levels:
                    v = rng.normal(280, 5, self.N)
                    truth[(number, step, level)] = v
                    arrays.append(("t", level, v))
                for name, level, values in arrays:
                    for start in range(0, self.N, self.BLOCK):
                        base = {"name": name, "dim_names": ["point"], "chunk_offset": [start]}
                        if level is not None:
                            base["mars"] = {"param": "130", "levelist": level}
                        objects.append((base, values[start : start + self.BLOCK]))
                # one message per block, as a producer bounding its message size writes
                msgs += [_message([o], extra=extra) for o in objects]
                coverage += 1
        msgs.append(_message([], extra={**common, "end_of_stream": True}))
        return _write(path, *msgs), lat, lon, truth

    def test_opens_as_one_hypercube_on_points(self, tmp_path: Path):
        path, lat, lon, truth = self._write_stream(tmp_path / "fe.tgm")
        ds = _one(path)
        assert ds["t"].dims == ("mars.number", "mars.step", "mars.levelist", "point")
        assert ds["t"].shape == (2, 2, 2, self.N)
        assert ds["latitude"].dims == ds["longitude"].dims == ("point",)
        np.testing.assert_array_equal(ds["latitude"].values, lat)
        np.testing.assert_array_equal(ds["longitude"].values, lon)
        for (number, step, level), values in truth.items():
            got = (
                ds["t"]
                .sel({"mars.number": number, "mars.step": step, "mars.levelist": level})
                .values
            )
            np.testing.assert_array_equal(got, values)
        assert ds["coverage"].dims == ("mars.number", "mars.step")
        assert ds["time_values"].dims == ("mars.step",)

    def test_a_point_slice_reads_across_blocks(self, tmp_path: Path):
        path, _, _, truth = self._write_stream(tmp_path / "fe.tgm")
        ds = _one(path)
        got = (
            ds["t"]
            .isel({"mars.number": 1, "mars.step": 0, "mars.levelist": 1, "point": slice(3, 9)})
            .values
        )
        np.testing.assert_array_equal(got, truth[(1, 0, 850)][3:9])
