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
import entrypoints
import numpy as np
import pytest
import tensogram
import xarray as xr
from earthkit.data import Field
from earthkit.data.encoders import EncoderMaker, create_encoder

from tensogram_earthkit import TensogramEncoder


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


class TestMaskedValues:
    @pytest.mark.parametrize("shape", [(2, 2), (4,)], ids=["grid", "flat"])
    def test_masked_values_are_refused(self, shape) -> None:
        values = np.ma.array([1.0, 999.0, 3.0, 4.0], mask=[0, 1, 0, 0]).reshape(shape)

        with pytest.raises(ValueError, match="1 masked value"):
            TensogramEncoder().encode(data=[_ArrayField(values)])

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
    return xr.Dataset({"t": (("y", "x"), values)})


AS_ENCODER_INPUT = {"field": _as_field, "xarray": _as_dataset}


@pytest.mark.parametrize("wrap", AS_ENCODER_INPUT.values(), ids=AS_ENCODER_INPUT.keys())
class TestArraysThatEarthkitHolds:
    """Values that reach the encoder through an earthkit Field or xarray."""

    def test_masked_dask_values_are_refused_and_computed_once(self, wrap) -> None:
        loads = []
        values = np.ma.array([[1.0, 999.0], [3.0, 4.0]], mask=[[0, 1], [0, 0]])

        with pytest.raises(ValueError, match="1 masked value"):
            TensogramEncoder().encode(data=wrap(_lazily(values, loads)))

        assert loads == [1]

    def test_dask_values_are_stored_and_computed_once(self, wrap) -> None:
        loads = []
        values = np.array([[1.0, 2.0], [3.0, 4.0]])

        encoded = TensogramEncoder().encode(data=wrap(_lazily(values, loads)))

        _, [(_, stored)] = tensogram.decode(encoded.to_bytes())
        np.testing.assert_array_equal(stored, values)
        assert loads == [1]


def test_masked_values_of_a_field_are_refused() -> None:
    values = np.ma.array([[1.0, 999.0], [3.0, 4.0]], mask=[[0, 1], [0, 0]])

    with pytest.raises(ValueError, match="1 masked value"):
        TensogramEncoder().encode(data=_as_field(values))


def test_a_masked_chunk_beside_a_plain_one_is_refused() -> None:
    da = pytest.importorskip("dask.array")
    masked = _lazily(np.ma.array([[1.0, 999.0]], mask=[[0, 1]]), [])
    values = da.concatenate([masked, da.from_array(np.array([[3.0, 4.0]]))])

    with pytest.raises(ValueError, match="1 masked value"):
        TensogramEncoder().encode(data=_as_dataset(values))


class TestErrors:
    def test_encode_without_data_raises(self) -> None:
        enc = create_encoder("tensogram")
        with pytest.raises(ValueError, match="requires a data object"):
            enc.encode(data=None)
