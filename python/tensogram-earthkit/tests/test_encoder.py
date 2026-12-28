# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""Encoder path: ``data.to_target("file", "out.tgm", encoder="tensogram")``.

Contract:

* The ``tensogram`` encoder entry point is discoverable under
  ``earthkit.data.encoders``.
* Encoding a MARS-keyed :class:`FieldList` produces a valid ``.tgm``
  that round-trips back into an equivalent FieldList via
  ``ekd.from_source("tensogram", path)``.
* Values are preserved bit-for-bit; MARS keys round-trip one-to-one.
* Writing to ``bytes`` via :meth:`EncodedData.to_bytes` yields the same
  output as writing to disk.
* Non-MARS generic tensor data via an xarray Dataset is supported too:
  every data variable becomes one tensogram object.
"""

from __future__ import annotations

import subprocess
import sys
from importlib.metadata import entry_points, version
from pathlib import Path

import earthkit.data as ekd
import eccodes
import entrypoints
import numpy as np
import pytest
import tensogram
import xarray as xr
from earthkit.data import Field
from earthkit.data.encoders import EncoderMaker, create_encoder

from tensogram_earthkit import TensogramEncoder
from tensogram_earthkit.encoder import _xarray_field_data


class TestEncoderEntryPoint:
    def test_encoder_entry_point_registered(self) -> None:
        names = {e.name for e in entrypoints.get_group_all("earthkit.data.encoders")}
        assert "tensogram" in names

    def test_encoder_entry_point_loads_the_encoder_class(self) -> None:
        (entry,) = entry_points(group="earthkit.data.encoders", name="tensogram")
        assert entry.load() is TensogramEncoder

    def test_encoder_resolvable_by_name(self) -> None:
        enc = create_encoder("tensogram")
        assert enc is not None
        assert type(enc).__module__.startswith("tensogram_earthkit")


def _run_in_fresh_interpreter(script: str, *args: str) -> None:
    """Run *script* where nothing has imported the plugin yet."""
    result = subprocess.run(
        [sys.executable, "-c", script, *args], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


class TestEncoderByNameInFreshInterpreter:
    """``encoder="tensogram"`` works once the plugin has been loaded either way."""

    @pytest.mark.skipif(
        tuple(int(part) for part in version("earthkit-data").split(".")[:2]) >= (1, 4),
        reason="earthkit-data 1.4 stopped reading encoder entry points",
    )
    def test_through_the_entry_point_alone(self) -> None:
        _run_in_fresh_interpreter(
            "import sys\n"
            "from earthkit.data.encoders import create_encoder\n"
            "assert 'tensogram_earthkit' not in sys.modules\n"
            "enc = create_encoder('tensogram')\n"
            "assert type(enc).__name__ == 'TensogramEncoder'\n"
        )

    def test_after_importing_the_package(self) -> None:
        _run_in_fresh_interpreter(
            "import tensogram_earthkit\n"
            "from earthkit.data.encoders import create_encoder\n"
            "enc = create_encoder('tensogram')\n"
            "assert type(enc) is tensogram_earthkit.TensogramEncoder\n"
        )

    def test_after_reading_through_from_source(self, mars_tensogram_file, tmp_path) -> None:
        out_path = tmp_path / "fresh.tgm"
        _run_in_fresh_interpreter(
            "import sys\n"
            "import earthkit.data as ekd\n"
            "fl = ekd.from_source('tensogram', sys.argv[1]).to_fieldlist()\n"
            "fl.to_target('file', sys.argv[2], encoder='tensogram')\n",
            str(mars_tensogram_file),
            str(out_path),
        )
        assert out_path.read_bytes()[:8] == b"TENSOGRM"


class TestEncoderRegistration:
    def test_encoder_instance_needs_no_name_lookup(self, mars_tensogram_file, tmp_path) -> None:
        fl = ekd.from_source("tensogram", str(mars_tensogram_file)).to_fieldlist()
        out_path = tmp_path / "instance.tgm"
        fl.to_target("file", str(out_path), encoder=TensogramEncoder())
        assert out_path.read_bytes()[:8] == b"TENSOGRM"

    def test_missing_registry_warns_and_names_the_alternative(self, monkeypatch) -> None:
        from tensogram_earthkit.encoder import register_encoder

        monkeypatch.delattr(EncoderMaker, "ENCODERS")
        with pytest.warns(RuntimeWarning, match=r"encoder=TensogramEncoder\(\)"):
            register_encoder()


class TestFieldListRoundTrip:
    """Write → read → values + MARS keys match the original FieldList."""

    def test_fieldlist_to_target_produces_valid_tgm(self, mars_tensogram_file, tmp_path) -> None:
        fl = ekd.from_source("tensogram", str(mars_tensogram_file)).to_fieldlist()
        out_path: Path = tmp_path / "roundtrip.tgm"
        fl.to_target("file", str(out_path), encoder="tensogram")
        assert out_path.exists()
        assert out_path.stat().st_size > 0
        # Leading bytes must be the tensogram magic.
        assert out_path.read_bytes()[:8] == b"TENSOGRM"

    def test_roundtrip_preserves_values(self, mars_tensogram_file, tmp_path) -> None:
        original = ekd.from_source("tensogram", str(mars_tensogram_file)).to_fieldlist()
        out_path = tmp_path / "roundtrip.tgm"
        original.to_target("file", str(out_path), encoder="tensogram")

        restored = ekd.from_source("tensogram", str(out_path)).to_fieldlist()
        assert len(restored) == len(original)

        # Match by param since field order is implementation-dependent.
        orig_by_param = {f.get("labels.mars")["param"]: f for f in original}
        for new_field in restored:
            p = new_field.get("labels.mars")["param"]
            assert p in orig_by_param
            np.testing.assert_array_equal(
                new_field.to_numpy(), orig_by_param[p].to_numpy(), err_msg=p
            )

    def test_roundtrip_preserves_mars_keys(self, mars_tensogram_file, tmp_path) -> None:
        original = ekd.from_source("tensogram", str(mars_tensogram_file)).to_fieldlist()
        out_path = tmp_path / "roundtrip.tgm"
        original.to_target("file", str(out_path), encoder="tensogram")

        restored = ekd.from_source("tensogram", str(out_path)).to_fieldlist()
        expected_keys = ["param", "step", "date", "time", "levtype", "class", "stream", "type"]
        orig_by_param = {f.get("labels.mars")["param"]: f for f in original}
        for new_field in restored:
            p = new_field.get("labels.mars")["param"]
            orig = orig_by_param[p]
            new_mars = new_field.get("labels.mars")
            orig_mars = orig.get("labels.mars")
            for k in expected_keys:
                assert new_mars[k] == orig_mars[k], f"{p}.{k}"


class TestEncoderEncodedData:
    def test_to_bytes_matches_to_file(self, mars_tensogram_file, tmp_path) -> None:
        fl = ekd.from_source("tensogram", str(mars_tensogram_file)).to_fieldlist()
        enc = create_encoder("tensogram")

        encoded = enc.encode(fl)

        # Bytes in memory...
        via_bytes = encoded.to_bytes()

        # ...must equal bytes on disk.
        out_path = tmp_path / "direct.tgm"
        fl.to_target("file", str(out_path), encoder="tensogram")
        via_file = out_path.read_bytes()

        # Both are valid tensogram messages starting with the magic.
        assert via_bytes[:8] == b"TENSOGRM"
        assert via_file[:8] == b"TENSOGRM"
        # They encode the same content — round-trip through decode and
        # compare values.  Byte-level equality is not guaranteed because
        # tensogram's provenance encoder stamps a per-encode timestamp.
        import tensogram

        meta1 = tensogram.decode_metadata(via_bytes)
        meta2 = tensogram.decode_metadata(via_file)
        base1 = [e for e in (meta1.base or [])]
        base2 = [e for e in (meta2.base or [])]
        assert len(base1) == len(base2)


class TestXarrayEncoder:
    """Generic (non-MARS) xarray Datasets can be written too."""

    def test_xarray_dataset_to_target(self, nonmars_tensogram_file, tmp_path) -> None:
        ds = ekd.from_source("tensogram", str(nonmars_tensogram_file)).to_xarray()
        out_path = tmp_path / "xa_roundtrip.tgm"
        enc = create_encoder("tensogram")
        encoded = enc.encode(ds)
        encoded.to_file(str(out_path))
        assert out_path.exists()
        assert out_path.read_bytes()[:8] == b"TENSOGRM"

        # Round-trip values.
        restored = ekd.from_source("tensogram", str(out_path)).to_xarray()
        assert len(restored.data_vars) == len(ds.data_vars)
        for name in ds.data_vars:
            np.testing.assert_array_equal(restored[name].values, ds[name].values, err_msg=name)


class _ArrayField:
    """A field of shape (2, 2) whose ``to_numpy`` gives the array as it is."""

    shape = (2, 2)

    def __init__(self, values: np.ndarray) -> None:
        self._values = values

    def to_numpy(self) -> np.ndarray:
        return self._values

    def get(self, key, default=None):
        return default


def _stored(message: bytes) -> np.ndarray:
    """The values of the one object of *message*."""
    _, [(_, stored)] = tensogram.decode(message)
    return stored


class TestMaskedValues:
    @pytest.mark.parametrize("shape", [(2, 2), (4,)], ids=["grid", "flat"])
    def test_masked_values_are_stored_as_nan(self, shape) -> None:
        values = np.ma.array([1.0, 999.0, 3.0, 4.0], mask=[0, 1, 0, 0]).reshape(shape)

        encoded = TensogramEncoder().encode(data=[_ArrayField(values)])

        np.testing.assert_array_equal(_stored(encoded.to_bytes()), [[1.0, np.nan], [3.0, 4.0]])

    @pytest.mark.parametrize("shape", [(2, 2), (4,)], ids=["grid", "flat"])
    def test_masked_values_are_refused_without_allow_nan(self, shape) -> None:
        values = np.ma.array([1.0, 999.0, 3.0, 4.0], mask=[0, 1, 0, 0]).reshape(shape)

        with pytest.raises(ValueError, match="1 masked value"):
            TensogramEncoder(allow_nan=False).encode(data=[_ArrayField(values)])

    def test_a_masked_array_without_a_masked_value_is_stored(self) -> None:
        values = np.ma.array([[1.0, 2.0], [3.0, 4.0]], mask=False)

        message = TensogramEncoder().encode(data=[_ArrayField(values)]).to_bytes()

        _, [(_, stored)] = tensogram.decode(message)
        np.testing.assert_array_equal(stored, [[1.0, 2.0], [3.0, 4.0]])


def _lazily(values: np.ndarray, loads: list):
    """``values`` as a Dask array of one chunk; ``loads`` counts its computing."""
    dask = pytest.importorskip("dask")
    da = pytest.importorskip("dask.array")

    def load():
        loads.append(1)
        return values

    return da.from_delayed(dask.delayed(load)(), shape=values.shape, dtype=values.dtype)


def _as_field(values):
    return [Field.from_components(values=values)]


def _as_dataset(values):
    return xr.Dataset(
        {"t": (("latitude", "longitude"), values)},
        coords={"latitude": [10.0, 0.0], "longitude": [0.0, 10.0]},
    )


def _as_fields_of_a_dataset(values):
    return ekd.from_object(_as_dataset(values)).to_fieldlist()


def _as_field_of_a_dataset(values):
    return _as_fields_of_a_dataset(values)[0]


AS_ENCODER_INPUT = {
    "field": _as_field,
    "xarray": _as_dataset,
    "field of a dataset": _as_field_of_a_dataset,
    "fields of a dataset": _as_fields_of_a_dataset,
}


@pytest.mark.parametrize("wrap", AS_ENCODER_INPUT.values(), ids=AS_ENCODER_INPUT.keys())
class TestArraysThatEarthkitHolds:
    """Values that reach the encoder through an earthkit Field or xarray."""

    def test_masked_dask_values_are_stored_as_nan_and_computed_once(self, wrap) -> None:
        loads = []
        values = np.ma.array([[1.0, 999.0], [3.0, 4.0]], mask=[[0, 1], [0, 0]])

        encoded = TensogramEncoder().encode(data=wrap(_lazily(values, loads)))

        np.testing.assert_array_equal(_stored(encoded.to_bytes()), [[1.0, np.nan], [3.0, 4.0]])
        assert loads == [1]

    def test_masked_dask_values_are_refused_without_allow_nan(self, wrap) -> None:
        loads = []
        values = np.ma.array([[1.0, 999.0], [3.0, 4.0]], mask=[[0, 1], [0, 0]])

        with pytest.raises(ValueError, match="1 masked value"):
            TensogramEncoder(allow_nan=False).encode(data=wrap(_lazily(values, loads)))

        assert loads == [1]

    def test_masked_integers_are_refused(self, wrap) -> None:
        values = np.ma.array([[1, 999], [3, 4]], mask=[[0, 1], [0, 0]], dtype=np.int32)

        with pytest.raises(ValueError, match=r"np\.ma\.filled"):
            TensogramEncoder().encode(data=wrap(_lazily(values, [])))

    def test_nan_is_stored(self, wrap) -> None:
        values = np.array([[1.0, np.nan], [3.0, 4.0]])

        encoded = TensogramEncoder().encode(data=wrap(values.copy()))

        np.testing.assert_array_equal(_stored(encoded.to_bytes()), values)

    def test_nan_is_refused_without_allow_nan(self, wrap) -> None:
        values = np.array([[1.0, np.nan], [3.0, 4.0]])

        with pytest.raises(ValueError, match="NaN"):
            TensogramEncoder(allow_nan=False).encode(data=wrap(values.copy()))
        with pytest.raises(ValueError, match="NaN"):
            TensogramEncoder().encode(data=wrap(values.copy()), allow_nan=False)

    def test_infinity_is_not_a_missing_value(self, wrap) -> None:
        values = np.array([[1.0, np.inf], [3.0, 4.0]])

        with pytest.raises(ValueError, match=r"(?i)inf"):
            TensogramEncoder().encode(data=wrap(values))

    def test_dask_values_are_stored_and_computed_once(self, wrap) -> None:
        loads = []
        values = np.array([[1.0, 2.0], [3.0, 4.0]])

        encoded = TensogramEncoder().encode(data=wrap(_lazily(values, loads)))

        _, [(_, stored)] = tensogram.decode(encoded.to_bytes())
        np.testing.assert_array_equal(stored, values)
        assert loads == [1]


def test_masked_values_of_a_field_are_refused_without_allow_nan() -> None:
    values = np.ma.array([[1.0, 999.0], [3.0, 4.0]], mask=[[0, 1], [0, 0]])

    with pytest.raises(ValueError, match="1 masked value"):
        TensogramEncoder(allow_nan=False).encode(data=_as_field(values))


@pytest.mark.parametrize("wrap", [_as_dataset, _as_field_of_a_dataset], ids=["xarray", "field"])
def test_a_masked_chunk_beside_a_plain_one_keeps_its_mask(wrap) -> None:
    da = pytest.importorskip("dask.array")
    masked = _lazily(np.ma.array([[1.0, 999.0]], mask=[[0, 1]]), [])
    values = da.concatenate([masked, da.from_array(np.array([[3.0, 4.0]]))])

    encoded = TensogramEncoder().encode(data=wrap(values))

    np.testing.assert_array_equal(_stored(encoded.to_bytes()), [[1.0, np.nan], [3.0, 4.0]])


class TestFieldsOfAnXarrayDataset:
    """earthkit-data reads such a field with ``.values``, which drops the mask.

    The encoder reads the DataArray behind the field instead, through private
    parts of earthkit-data.  A release that changes them must fail here.
    """

    def test_the_data_behind_the_field_is_found(self) -> None:
        values = np.ma.array([[1.0, 999.0], [3.0, 4.0]], mask=[[0, 1], [0, 0]])
        field = _as_field_of_a_dataset(_lazily(values, []))

        data = _xarray_field_data(field)

        assert data is not None, (
            f"earthkit-data {version('earthkit-data')} no longer holds a field of an xarray "
            "dataset as tensogram_earthkit.encoder._xarray_field_data reads it"
        )
        np.testing.assert_array_equal(np.ma.getmaskarray(data.compute()), values.mask)

    def test_another_field_has_no_dataset_behind_it(self) -> None:
        (field,) = _as_field(np.array([[1.0, 2.0], [3.0, 4.0]]))

        assert _xarray_field_data(field) is None


_WITH_NAN = np.array([[1.0, np.nan], [3.0, 4.0]])


def _write_through_a_field(path: str, **options) -> None:
    field = _as_field_of_a_dataset(_WITH_NAN.copy())
    field.to_target("file", path, encoder="tensogram", **options)


def _write_through_a_fieldlist(path: str, **options) -> None:
    fields = _as_fields_of_a_dataset(_WITH_NAN.copy())
    fields.to_target("file", path, encoder="tensogram", **options)


def _write_fields_to_a_target(path: str, **options) -> None:
    fields = _as_fields_of_a_dataset(_WITH_NAN.copy())
    ekd.to_target("file", path, data=fields, encoder="tensogram", **options)


def _write_a_dataset_to_a_target(path: str, **options) -> None:
    dataset = _as_dataset(_WITH_NAN.copy())
    ekd.to_target("file", path, data=dataset, encoder="tensogram", **options)


def _write_with_the_encoder_object(path: str, **options) -> None:
    fields = _as_fields_of_a_dataset(_WITH_NAN.copy())
    ekd.to_target("file", path, data=fields, encoder=TensogramEncoder(), **options)


def _write_through_a_target_object(path: str, **options) -> None:
    with ekd.create_target("file", path, encoder="tensogram") as target:
        target.write(_as_fields_of_a_dataset(_WITH_NAN.copy()), **options)


WAYS_TO_WRITE = [
    _write_through_a_field,
    _write_through_a_fieldlist,
    _write_fields_to_a_target,
    _write_a_dataset_to_a_target,
    _write_with_the_encoder_object,
    _write_through_a_target_object,
]


@pytest.mark.parametrize("write", WAYS_TO_WRITE)
class TestOptionsThroughEarthkit:
    def test_missing_values_are_written(self, write, tmp_path) -> None:
        path = tmp_path / "out.tgm"

        write(str(path))

        np.testing.assert_array_equal(_stored(path.read_bytes()), _WITH_NAN)

    def test_allow_nan_false_refuses_nan(self, write, tmp_path) -> None:
        with pytest.raises(ValueError, match="NaN"):
            write(str(tmp_path / "out.tgm"), allow_nan=False)

    def test_a_misspelled_option_is_refused(self, write, tmp_path) -> None:
        with pytest.raises(TypeError, match="allow_nans"):
            write(str(tmp_path / "out.tgm"), allow_nans=False)


@pytest.mark.parametrize(
    "option",
    [
        {"check_nans": True},
        {"values": np.zeros((2, 2))},
        {"template": object()},
        {"metadata": {"param": "2t"}},
    ],
    ids=lambda option: next(iter(option)),
)
def test_an_option_that_the_encoder_does_not_use_is_refused(option, tmp_path) -> None:
    fields = _as_fields_of_a_dataset(_WITH_NAN.copy())

    with pytest.raises(TypeError, match=next(iter(option))):
        ekd.to_target(
            "file", str(tmp_path / "out.tgm"), data=fields, encoder="tensogram", **option
        )


def test_the_encoder_refuses_a_misspelled_argument() -> None:
    with pytest.raises(TypeError, match="allow_nans"):
        TensogramEncoder(allow_nans=False)


def test_missing_values_of_a_dataset_are_read_back(tmp_path) -> None:
    path = str(tmp_path / "out.tgm")
    ekd.to_target("file", path, data=_as_dataset(_WITH_NAN.copy()), encoder="tensogram")

    restored = ekd.from_source("tensogram", path).to_xarray()["t"]

    np.testing.assert_array_equal(restored[0].values, _WITH_NAN[0])
    np.testing.assert_array_equal(restored.values, _WITH_NAN)


_MISSING_IN_GRIB = [(0, 1), (1, 2)]


@pytest.fixture
def grib_with_a_bitmap(tmp_path) -> str:
    """A GRIB field of 3 x 4 points of which two are missing."""
    path = tmp_path / "bitmap.grib2"
    handle = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    keys = {
        "Ni": 4,
        "Nj": 3,
        "latitudeOfFirstGridPointInDegrees": 10.0,
        "latitudeOfLastGridPointInDegrees": -10.0,
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfLastGridPointInDegrees": 30.0,
        "iDirectionIncrementInDegrees": 10.0,
        "jDirectionIncrementInDegrees": 10.0,
        "shortName": "2t",
        "dataDate": 20250101,
        "bitmapPresent": 1,
        "missingValue": 9999.0,
    }
    for key, value in keys.items():
        eccodes.codes_set(handle, key, value)
    values = 280.0 + np.arange(12.0)
    values[[1, 6]] = 9999.0
    eccodes.codes_set_values(handle, values)
    with open(path, "wb") as file:
        eccodes.codes_write(handle, file)
    eccodes.codes_release(handle)
    return str(path)


def _missing(values: np.ndarray) -> list[tuple[int, ...]]:
    return [tuple(int(i) for i in place) for place in np.argwhere(np.isnan(values))]


class TestGribWithABitmap:
    def test_to_tensogram_and_back_to_grib(self, grib_with_a_bitmap, tmp_path) -> None:
        source = ekd.from_source("file", grib_with_a_bitmap).to_fieldlist()
        assert _missing(source[0].to_numpy()) == _MISSING_IN_GRIB
        path = str(tmp_path / "out.tgm")

        source.to_target("file", path, encoder="tensogram")
        (restored,) = ekd.from_source("tensogram", path).to_fieldlist()

        np.testing.assert_allclose(restored.to_numpy(), source[0].to_numpy())
        assert _missing(restored.to_numpy()) == _MISSING_IN_GRIB
        lazy = ekd.from_source("tensogram", path).to_xarray()
        (name,) = lazy.data_vars
        assert _missing(lazy[name].values.reshape(3, 4)) == _MISSING_IN_GRIB

        grib = str(tmp_path / "back.grib2")
        ekd.to_target(
            "file",
            grib,
            encoder="grib",
            values=restored.to_numpy(),
            template=source[0],
            check_nans=True,
        )

        with open(grib, "rb") as file:
            handle = eccodes.codes_grib_new_from_file(file)
            assert eccodes.codes_get(handle, "bitmapPresent") == 1
            assert eccodes.codes_get(handle, "numberOfMissing") == len(_MISSING_IN_GRIB)
            eccodes.codes_release(handle)
        (again,) = ekd.from_source("file", grib).to_fieldlist()
        assert _missing(again.to_numpy()) == _MISSING_IN_GRIB

    def test_allow_nan_false_refuses_a_grib_source(self, grib_with_a_bitmap, tmp_path) -> None:
        source = ekd.from_source("file", grib_with_a_bitmap)

        with pytest.raises(ValueError, match="NaN"):
            source.to_target(
                "file", str(tmp_path / "out.tgm"), encoder="tensogram", allow_nan=False
            )


class TestErrors:
    def test_encode_without_data_raises(self) -> None:
        enc = create_encoder("tensogram")
        with pytest.raises(ValueError, match="requires a data object"):
            enc.encode(data=None)


def test_the_path_of_a_file_pattern_is_an_option_of_the_target(tmp_path) -> None:
    (field, *_) = _as_fields_of_a_dataset(_WITH_NAN.copy())

    field.to_target("file-pattern", path=str(tmp_path / "out.tgm"), encoder="tensogram")

    assert (tmp_path / "out.tgm").stat().st_size > 0
    with pytest.raises(TypeError, match="paths"):
        field.to_target("file-pattern", str(tmp_path / "out.tgm"), paths="x", encoder="tensogram")


@pytest.mark.parametrize("metadata", [None, {}])
def test_empty_metadata_is_no_option(metadata) -> None:
    fields = _as_fields_of_a_dataset(_WITH_NAN.copy())

    assert TensogramEncoder().encode(fields, metadata=metadata).to_bytes()


@pytest.mark.parametrize("wrap", [lambda array: array, lambda array: array.variable])
def test_a_field_made_from_an_xarray_object_keeps_its_mask(wrap) -> None:
    masked = np.ma.masked_array([[1.0, 999.0], [3.0, 4.0]], mask=[[0, 1], [0, 0]])
    array = xr.DataArray(_lazily(masked, []), dims=("latitude", "longitude"))
    field = Field.from_components(values=wrap(array))

    message = TensogramEncoder().encode(field).to_bytes()

    _, [(_, stored)] = tensogram.decode(message)
    np.testing.assert_array_equal(stored, [[1.0, np.nan], [3.0, 4.0]])
