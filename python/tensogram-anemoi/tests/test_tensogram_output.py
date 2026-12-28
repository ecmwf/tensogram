# (C) Copyright 2025 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.

"""Tests for TensogramOutput."""

from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest
from tensogram_anemoi import output as output_module
from tensogram_anemoi.output import TensogramOutput

tensogram = pytest.importorskip("tensogram", reason="tensogram not installed")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

N_GRID = 100
FIELD_NAMES = ["2t", "10u", "10v"]


def _make_variable(param=None, levtype=None, level=None):
    grib = {"param": param} if param is not None else {}
    if levtype is not None:
        grib["levtype"] = levtype
    if level is not None:
        grib["level"] = level
    is_pl = levtype is not None and level is not None
    return SimpleNamespace(
        grib_keys=grib,
        is_computed_forcing=False,
        is_pressure_level=is_pl,
        param=param,
        level=level,
    )


def _make_context(field_names=FIELD_NAMES):
    typed_variables = {name: _make_variable(param=name) for name in field_names}

    checkpoint = SimpleNamespace(
        typed_variables=typed_variables,
    )
    context = SimpleNamespace(
        checkpoint=checkpoint,
        reference_date=datetime(2024, 1, 1),
        write_initial_state=False,
        output_frequency=None,
        typed_variables={},
    )
    return context


def _make_state(step_hours=1, field_names=FIELD_NAMES, n_grid=N_GRID, seed=0):
    rng = np.random.default_rng(seed)
    date = datetime(2024, 1, 1) + timedelta(hours=step_hours)
    return {
        "date": date,
        "step": timedelta(hours=step_hours),
        "latitudes": np.linspace(-90, 90, n_grid, dtype=np.float64),
        "longitudes": np.linspace(0, 360, n_grid, dtype=np.float64),
        "fields": {name: rng.random(n_grid).astype(np.float32) for name in field_names},
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_write_step_before_open_raises(tmp_path):
    """write_step raises RuntimeError when called before open()."""
    context = _make_context()
    output = TensogramOutput(context, str(tmp_path / "never.tgm"))
    with pytest.raises(RuntimeError, match="open"):
        output.write_step(_make_state())


def test_write_initial_state_reduces_multistep(tmp_path):
    """write_initial_state reduces a multi-step field array to its last step."""
    from unittest.mock import patch

    path = tmp_path / "init.tgm"
    context = _make_context(["2t"])
    output = TensogramOutput(context, str(path), write_initial_state=True)

    rng = np.random.default_rng(1)
    multi_step_values = rng.random((3, N_GRID)).astype(np.float32)
    state = {
        "date": datetime(2024, 1, 1),
        "step": timedelta(0),
        "latitudes": np.linspace(-90, 90, N_GRID, dtype=np.float64),
        "longitudes": np.linspace(0, 360, N_GRID, dtype=np.float64),
        "fields": {"2t": multi_step_values},
    }

    written_states = []

    def capture_write_step(s):
        written_states.append(s)

    output.open(state)
    with patch.object(output, "write_step", side_effect=capture_write_step):
        output.write_initial_state(state)
    output.close()

    assert written_states, "write_step was not called by write_initial_state"
    written_field = written_states[0]["fields"]["2t"]
    np.testing.assert_array_equal(written_field, multi_step_values[-1])


def test_write_and_read_local(tmp_path):
    """Write 3 steps to a local .tgm file and verify round-trip."""
    path = tmp_path / "forecast.tgm"
    context = _make_context()
    output = TensogramOutput(context, str(path))

    states = [_make_state(h) for h in range(1, 4)]
    output.open(states[0])
    for state in states:
        output.write_step(state)
    output.close()

    assert path.exists()

    tgm_file = tensogram.TensogramFile.open(str(path))
    assert len(tgm_file) == 3

    for i, msg in enumerate(tgm_file):
        meta, objects = msg

        assert len(objects) == 5

        assert meta.base[0]["name"] == "grid_latitude"
        assert meta.base[1]["name"] == "grid_longitude"
        assert meta.base[0]["anemoi"]["variable"] == "latitude"
        assert meta.base[1]["anemoi"]["variable"] == "longitude"
        lat_desc, lat_arr = objects[0]
        lon_desc, lon_arr = objects[1]
        assert lat_desc.dtype == "float64"
        assert lon_desc.dtype == "float64"
        np.testing.assert_allclose(lat_arr, states[i]["latitudes"])
        np.testing.assert_allclose(lon_arr, states[i]["longitudes"])

        expected_step = int(states[i]["step"].total_seconds() / 3600)
        base_dt = states[i]["date"] - states[i]["step"]
        expected_date = base_dt.strftime("%Y%m%d")
        expected_time = base_dt.strftime("%H%M")
        for j, name in enumerate(FIELD_NAMES):
            obj_idx = 2 + j
            assert meta.base[obj_idx]["name"] == name
            assert meta.base[obj_idx]["anemoi"]["variable"] == name
            assert meta.base[obj_idx]["mars"]["param"] == name
            assert meta.base[obj_idx]["mars"]["step"] == expected_step
            assert meta.base[obj_idx]["mars"]["date"] == expected_date
            assert meta.base[obj_idx]["mars"]["time"] == expected_time
            _, field_arr = objects[obj_idx]
            np.testing.assert_allclose(field_arr, states[i]["fields"][name], rtol=1e-6)


def _gaps_output(tmp_path, names, **kwargs):
    """An output for pressure-level fields named ``names``."""
    context = kwargs.pop("context", None) or _make_context(names)
    context.checkpoint.typed_variables = {
        name: _make_variable(param="t", levtype="pl", level=level)
        for name, level in zip(names, [500, 850], strict=True)
    }
    return TensogramOutput(context, str(tmp_path / "gaps.tgm"), **kwargs)


def _state_with_gaps(names, masked):
    """A state with a NaN in the first field and a gap in ``masked``."""
    state = _make_state(field_names=names)
    state["fields"][names[0]][7] = np.nan
    target = state if masked == "latitudes" else state["fields"]
    target[masked] = np.ma.array(target[masked], mask=np.arange(N_GRID) == 3)
    return state


def _write(output, state):
    output.open(state)
    try:
        output.write_step(state)
    finally:
        output.close()


@pytest.mark.parametrize("masked", ["t_850", "latitudes"])
@pytest.mark.parametrize("stacked", [False, True], ids=["flat", "stacked"])
@pytest.mark.parametrize("encoding", ["none", "simple_packing"])
def test_nan_and_masked_values_come_back_as_nan(tmp_path, stacked, masked, encoding):
    names = ["t_500", "t_850"]
    state = _state_with_gaps(names, masked)
    expected = {name: np.ma.filled(state["fields"][name], np.nan) for name in names}
    latitudes = np.ma.filled(state["latitudes"], np.nan)
    output = _gaps_output(
        tmp_path, names, stack_pressure_levels=stacked, encoding=encoding, bits=16
    )

    _write(output, state)

    message = (tmp_path / "gaps.tgm").read_bytes()
    _, objects = tensogram.decode(message)
    arrays = [array for _, array in objects]
    np.testing.assert_array_equal(arrays[0], latitudes)
    fields = np.column_stack(arrays[2:]) if not stacked else arrays[2]
    wanted = np.column_stack([expected[name] for name in names])
    # 16 bits over a range below 1: steps of 2**-15 at most.
    tolerance = 0 if encoding == "none" else 2.0**-15
    np.testing.assert_allclose(fields, wanted, rtol=0, atol=tolerance)


@pytest.mark.parametrize("masked", ["t_850", "latitudes"])
@pytest.mark.parametrize("stacked", [False, True], ids=["flat", "stacked"])
def test_without_allow_nan_gaps_are_refused(tmp_path, stacked, masked):
    """A masked value is never stored as what lies below the mask."""
    names = ["t_500", "t_850"]
    state = _state_with_gaps(names, masked)
    state["fields"]["t_500"][7] = 0.5
    output = _gaps_output(tmp_path, names, stack_pressure_levels=stacked, allow_nan=False)

    with pytest.raises(ValueError, match="NaN at element"):
        _write(output, state)


@pytest.mark.parametrize(
    ("allow_nans", "option", "accepted"),
    [
        (None, None, True),
        (True, None, True),
        (False, None, False),
        (False, True, True),
        (True, False, False),
    ],
)
def test_the_run_decides_unless_the_option_is_given(tmp_path, allow_nans, option, accepted):
    names = ["t_500", "t_850"]
    context = _make_context(names)
    context.allow_nans = allow_nans
    options = {} if option is None else {"allow_nan": option}
    output = _gaps_output(tmp_path, names, context=context, **options)
    state = _state_with_gaps(names, "t_850")

    if accepted:
        _write(output, state)
        _, objects = tensogram.decode((tmp_path / "gaps.tgm").read_bytes())
        assert np.isnan(objects[-1][1][3])
    else:
        with pytest.raises(ValueError, match="NaN at element"):
            _write(output, state)


def test_the_option_comes_from_the_run_configuration(tmp_path):
    from anemoi.inference.outputs import create_output

    config = {"tensogram": {"path": str(tmp_path / "c.tgm"), "allow_nan": False}}

    output = create_output(_make_context(), config)

    assert type(output).__name__ == "TensogramOutput"
    assert output.allow_nan is False


def test_variable_filter(tmp_path):
    """Only the selected variable and coordinates are written."""
    path = tmp_path / "filtered.tgm"
    context = _make_context()
    output = TensogramOutput(context, str(path), variables=["2t"])

    state = _make_state()
    output.open(state)
    output.write_step(state)
    output.close()

    tgm_file = tensogram.TensogramFile.open(str(path))
    msg = tgm_file[0]
    meta, objects = msg

    assert len(objects) == 3
    assert meta.base[2]["anemoi"]["variable"] == "2t"


def test_simple_packing_encoding(tmp_path):
    """simple_packing round-trip stays within expected quantisation error."""
    path = tmp_path / "packed.tgm"
    context = _make_context(["2t"])
    output = TensogramOutput(
        context, str(path), encoding="simple_packing", bits=16, compression="zstd"
    )

    rng = np.random.default_rng(42)
    values = (rng.random(N_GRID) * 50 + 250).astype(np.float32)
    state = {
        "date": datetime(2024, 1, 1, 1),
        "step": timedelta(hours=1),
        "latitudes": np.linspace(-90, 90, N_GRID, dtype=np.float64),
        "longitudes": np.linspace(0, 360, N_GRID, dtype=np.float64),
        "fields": {"2t": values},
    }

    output.open(state)
    output.write_step(state)
    output.close()

    tgm_file = tensogram.TensogramFile.open(str(path))
    _, objects = tgm_file[0]
    _, decoded = objects[2]

    expected = np.float32 if output_module._has_new_packing() else np.float64
    assert decoded.dtype == expected
    np.testing.assert_allclose(decoded, values, atol=0.002)


def _write_one_packed_field(tmp_path, values, **kwargs):
    """Write one float32 field with 16-bit packing; return its descriptor and data."""
    path = tmp_path / "packed32.tgm"
    output = TensogramOutput(
        _make_context(["2t"]), str(path), encoding="simple_packing", bits=16, **kwargs
    )
    state = _make_state(field_names=["2t"], n_grid=values.shape[0])
    state["fields"]["2t"] = values
    output.open(state)
    output.write_step(state)
    output.close()
    _, objects = tensogram.TensogramFile.open(str(path))[0]
    return objects[2]


@pytest.mark.parametrize("stacked", [False, True])
def test_simple_packing_keeps_float32_where_tensogram_can(tmp_path, stacked):
    """With a tensogram that packs float32, a float32 field stays float32."""
    if not output_module._has_new_packing():
        pytest.skip("the installed tensogram packs float64 only")
    values = (np.random.default_rng(7).random(N_GRID) * 50 + 250).astype(np.float32)

    desc, decoded = _write_one_packed_field(tmp_path, values, stack_pressure_levels=stacked)

    assert desc.encoding == "simple_packing"
    assert desc.dtype == "float32"
    assert decoded.dtype == np.float32
    assert decoded.shape == (N_GRID,)
    np.testing.assert_allclose(decoded, values, atol=0.002)


def test_simple_packing_uses_float64_where_tensogram_cannot_pack_float32(tmp_path, monkeypatch):
    """With tensogram 0.24.0, which refuses float32 packing, the field is float64."""
    monkeypatch.setattr(output_module, "_has_new_packing", lambda: False)
    values = (np.random.default_rng(7).random(N_GRID) * 50 + 250).astype(np.float32)

    desc, decoded = _write_one_packed_field(tmp_path, values)

    assert desc.encoding == "simple_packing"
    assert desc.dtype == "float64"
    assert decoded.dtype == np.float64
    assert decoded.shape == (N_GRID,)
    np.testing.assert_allclose(decoded, values, atol=0.002)


def test_new_packing_is_asked_of_the_installed_tensogram(tmp_path, monkeypatch):
    """A tensogram that refuses float32 packing is recognised by its refusal,
    and is not given szip at a bit count that it would store wrong."""

    def refuse(*_args, **_kwargs):
        raise ValueError("encoding error: simple_packing only supports float64 dtype")

    monkeypatch.setattr(tensogram, "encode", refuse)
    output_module._has_new_packing.cache_clear()
    try:
        assert not output_module._has_new_packing()
        with pytest.raises(ValueError, match="update tensogram"):
            _szip_output(tmp_path / "old.tgm", bits=12)
    finally:
        output_module._has_new_packing.cache_clear()


def _szip_output(path, *, bits, context=None, **kwargs):
    return TensogramOutput(
        context or _make_context(["2t"]),
        str(path),
        encoding="simple_packing",
        bits=bits,
        compression="szip",
        **kwargs,
    )


@pytest.mark.parametrize("bits", [1, 4, 12, 20, 31])
def test_szip_at_a_bit_count_of_parts_of_bytes_needs_new_packing(tmp_path, monkeypatch, bits):
    """tensogram 0.24.0 takes these settings and stores wrong values: the plugin
    refuses them before it writes anything."""
    monkeypatch.setattr(output_module, "_has_new_packing", lambda: False)
    path = tmp_path / "never.tgm"

    with pytest.raises(ValueError, match=f"bits={bits}.*update tensogram.*8, 16, 24 or 32"):
        _szip_output(path, bits=bits)

    assert not path.exists()


@pytest.mark.parametrize(
    ("bits", "compression"), [(8, "szip"), (16, "szip"), (24, "szip"), (12, "zstd")]
)
def test_other_settings_are_written_with_an_older_tensogram(
    tmp_path, monkeypatch, bits, compression
):
    """Whole bytes with szip, and any bit count without it, are stored right."""
    monkeypatch.setattr(output_module, "_has_new_packing", lambda: False)
    values = (np.random.default_rng(7).random(N_GRID) * 50 + 250).astype(np.float32)
    path = tmp_path / "old.tgm"
    output = TensogramOutput(
        _make_context(["2t"]),
        str(path),
        encoding="simple_packing",
        bits=bits,
        compression=compression,
    )
    state = _make_state(field_names=["2t"])
    state["fields"]["2t"] = values

    output.open(state)
    output.write_step(state)
    output.close()

    _, objects = tensogram.TensogramFile.open(str(path))[0]
    desc, decoded = objects[2]
    assert (desc.encoding, desc.compression) == ("simple_packing", compression)
    assert desc.dtype == "float64"
    # The values span 50; the coarsest step here is that of 8 bits.
    np.testing.assert_allclose(decoded, values, rtol=0, atol=0.2)


def test_simple_packing_accepts_a_strided_field(tmp_path):
    """A field that is a view with strides is written with its own values."""
    values = (np.random.default_rng(7).random(2 * N_GRID) * 50 + 250).astype(np.float32)[::2]

    _, decoded = _write_one_packed_field(tmp_path, values)

    np.testing.assert_allclose(decoded, values, atol=0.002)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("stacked", [False, True])
def test_simple_packing_with_szip_at_12_bits(tmp_path, dtype, stacked):
    """12 bits with szip are stored as simple_packing_aligned, one field or the
    stacked levels of a parameter."""
    path = tmp_path / "szip12.tgm"
    rng = np.random.default_rng(7)

    def field():
        return (rng.random(N_GRID) * 50 + 250).astype(dtype)

    if stacked:
        context = _make_pl_context(params=["t"], levels=[850, 500, 1000])
        state = _make_pl_state(params=["t"], levels=[850, 500, 1000])
        state["fields"] = {name: field() for name in state["fields"]}
        values = np.column_stack([state["fields"][name] for name in ("t500", "t850", "t1000")])
    else:
        context = _make_context(["2t"])
        state = _make_state(field_names=["2t"])
        values = state["fields"]["2t"] = field()
    output = _szip_output(
        path, bits=12, context=context, dtype=dtype, stack_pressure_levels=stacked
    )
    output.open(state)
    output.write_step(state)
    output.close()

    file = tensogram.TensogramFile.open(str(path))
    meta, objects = file[0]
    assert len(objects) == 3
    desc, decoded = objects[2]
    if stacked:
        assert meta.base[2]["mars"]["levelist"] == [500, 850, 1000]
    assert (desc.encoding, desc.compression) == ("simple_packing_aligned", "szip")
    assert desc.params["sp_bits_per_value"] == 12
    assert (desc.dtype, desc.shape) == (dtype, list(values.shape))
    assert decoded.dtype == np.dtype(dtype)
    # The values span 50, so a 12-bit step is at most 2**-6.
    np.testing.assert_allclose(decoded, values, rtol=0, atol=2.0**-7 + 2.0**-16)
    # A range counts elements in C order: in a stacked object, across levels.
    part = file.file_decode_range(0, 2, [(10, 4)], join=True)
    np.testing.assert_array_equal(part, decoded.ravel()[10:14])


def test_simple_packing_requires_bits(tmp_path):
    """encoding='simple_packing' without bits raises ValueError immediately."""
    context = _make_context(["2t"])
    with pytest.raises(ValueError, match="bits must be set"):
        TensogramOutput(context, str(tmp_path / "out.tgm"), encoding="simple_packing")


def test_mars_metadata_forwarded(tmp_path):
    """grib_keys appear in per-object 'mars' namespace, following tensogram-grib convention."""
    path = tmp_path / "levs.tgm"
    typed_variables = {
        "t500": _make_variable(param="t", levtype="pl", level=500),
    }
    checkpoint = SimpleNamespace(typed_variables=typed_variables)
    context = SimpleNamespace(
        checkpoint=checkpoint,
        reference_date=datetime(2024, 1, 1),
        write_initial_state=False,
        output_frequency=None,
        typed_variables={},
    )

    output = TensogramOutput(context, str(path))
    state = {
        "date": datetime(2024, 1, 1, 6),
        "step": timedelta(hours=6),
        "latitudes": np.zeros(10, dtype=np.float64),
        "longitudes": np.zeros(10, dtype=np.float64),
        "fields": {"t500": np.ones(10, dtype=np.float32)},
    }
    output.open(state)
    output.write_step(state)
    output.close()

    tgm_file = tensogram.TensogramFile.open(str(path))
    meta, _ = tgm_file[0]
    mars = meta.base[2]["mars"]
    assert mars["param"] == "t"
    assert mars["levtype"] == "pl"
    assert mars["level"] == 500
    assert mars["step"] == 6
    assert mars["date"] == "20240101"
    assert mars["time"] == "0000"
    assert meta.base[2]["anemoi"]["variable"] == "t500"


def test_remote_write_via_memory_fs():
    """Write to fsspec memory filesystem and read back valid tensogram messages."""
    import fsspec

    url = "memory://test_forecast.tgm"
    context = _make_context()
    output = TensogramOutput(context, url)

    states = [_make_state(h) for h in range(1, 3)]
    output.open(states[0])
    for state in states:
        output.write_step(state)
    output.close()

    fs = fsspec.filesystem("memory")
    raw = fs.open(url, "rb").read()

    messages = tensogram.scan(raw)
    assert len(messages) == 2

    for offset, length in messages:
        msg_bytes = raw[offset : offset + length]
        _, objects = tensogram.decode(msg_bytes)
        assert len(objects) == 5


def test_dtype_float64(tmp_path):
    """dtype=float64 stores field arrays as float64."""
    path = tmp_path / "f64.tgm"
    context = _make_context(["2t"])
    output = TensogramOutput(context, str(path), dtype="float64")

    state = _make_state(field_names=["2t"])
    output.open(state)
    output.write_step(state)
    output.close()

    tgm_file = tensogram.TensogramFile.open(str(path))
    _, objects = tgm_file[0]
    desc, arr = objects[2]
    assert desc.dtype == "float64"
    assert arr.dtype == np.float64


def test_close_is_idempotent(tmp_path):
    """close() can be called multiple times without error."""
    path = tmp_path / "idem.tgm"
    context = _make_context()
    output = TensogramOutput(context, str(path))
    output.open(_make_state())
    output.write_step(_make_state())
    output.close()
    output.close()


def test_dim_names_in_metadata(tmp_path):
    """Dim-name hints are written into both _extra_ (message-level) and
    per-object base[i]['dim_names'] so xarray readers on either convention
    resolve meaningful dim names without explicit kwargs."""
    path = tmp_path / "dimnames.tgm"
    context = _make_context()
    output = TensogramOutput(context, str(path))
    state = _make_state()
    output.open(state)
    output.write_step(state)
    output.close()

    tgm_file = tensogram.TensogramFile.open(str(path))
    meta, _ = tgm_file[0]
    dim_names = meta.extra["dim_names"]
    assert str(N_GRID) in dim_names
    assert dim_names[str(N_GRID)] == "values"

    # Coord entries lie along the grid dimension of the fields.
    coord_entries = {
        entry.get("anemoi", {}).get("variable"): entry
        for entry in meta.base
        if entry.get("anemoi", {}).get("variable") in {"latitude", "longitude"}
    }
    assert coord_entries.get("latitude", {}).get("dim_names") == ["values"]
    assert coord_entries.get("longitude", {}).get("dim_names") == ["values"]

    # Flat field entries use the 'values' dim.
    field_entries = [
        entry
        for entry in meta.base
        if entry.get("anemoi", {}).get("variable") not in {"latitude", "longitude"}
    ]
    assert field_entries, "expected at least one field entry"
    for entry in field_entries:
        assert entry.get("dim_names") == ["values"], entry


@pytest.mark.parametrize("merge_objects", [False, True])
def test_xarray_shows_the_grid_along_the_fields(tmp_path, merge_objects):
    """Opened with tensogram-xarray, latitude, longitude and fields share one dim."""
    xr = pytest.importorskip("xarray")
    pytest.importorskip("tensogram_xarray")
    path = tmp_path / "grid.tgm"
    output = TensogramOutput(_make_context(), str(path))
    states = [_make_state(h, seed=h) for h in (1, 2)]
    output.open(states[0])
    for state in states:
        output.write_step(state)
    output.close()

    ds = xr.open_dataset(path, engine="tensogram", merge_objects=merge_objects)

    for name, key in [("grid_latitude", "latitudes"), ("grid_longitude", "longitudes")]:
        assert ds[name].dims == ("values",)
        np.testing.assert_array_equal(ds[name].values, states[0][key])
    field = ds["2t"].isel({"mars.step": -1}) if merge_objects else ds["2t"]
    assert field.dims == ("values",)
    np.testing.assert_array_equal(field.values, states[-1 if merge_objects else 0]["fields"]["2t"])

    # So a selection on the grid applies to the fields, point by point ...
    north = field.where(ds["grid_latitude"] > 0, drop=True)
    assert north.dims == ("values",)
    assert north.size == int((states[0]["latitudes"] > 0).sum())
    # ... and both can be attached to them as coordinates.
    attached = ds.set_coords(["grid_latitude", "grid_longitude"])["2t"]
    assert {"grid_latitude", "grid_longitude"} <= set(attached.coords)


def test_stacked_dim_names_in_metadata(tmp_path):
    """Stacked fields write size-based 'values'/'level' hints into _extra_
    AND a ['values', 'level'] per-object list on each stacked base entry."""
    path = tmp_path / "stacked_dims.tgm"
    context = _make_pl_context(params=["t"], levels=[500, 850, 1000])
    output = TensogramOutput(context, str(path), stack_pressure_levels=True)
    state = _make_pl_state(params=["t"], levels=[500, 850, 1000])
    output.open(state)
    output.write_step(state)
    output.close()

    tgm_file = tensogram.TensogramFile.open(str(path))
    meta, _ = tgm_file[0]
    dim_names = meta.extra["dim_names"]
    assert str(N_GRID) in dim_names
    assert dim_names[str(N_GRID)] == "values"
    assert str(3) in dim_names
    assert dim_names[str(3)] == "level"

    stacked_entries = [
        entry for entry in meta.base if entry.get("anemoi", {}).get("variable") == "t"
    ]
    assert stacked_entries, "expected stacked pressure-level entry"
    for entry in stacked_entries:
        assert entry.get("dim_names") == ["values", "level"], entry


# ---------------------------------------------------------------------------
# Pressure-level stacking tests
# ---------------------------------------------------------------------------

PL_LEVELS = [500, 850, 1000]
PL_PARAMS = ["t", "u"]


def _make_pl_context(params=PL_PARAMS, levels=PL_LEVELS, extra_fields=None):
    """Context with pressure-level variables plus optional non-PL extras."""
    typed_variables = {}
    for param in params:
        for level in levels:
            name = f"{param}{level}"
            typed_variables[name] = _make_variable(param=param, levtype="pl", level=level)
    for name in extra_fields or []:
        typed_variables[name] = _make_variable(param=name)

    checkpoint = SimpleNamespace(typed_variables=typed_variables)
    return SimpleNamespace(
        checkpoint=checkpoint,
        reference_date=datetime(2024, 1, 1),
        write_initial_state=False,
        output_frequency=None,
        typed_variables={},
    )


def _make_pl_state(params=PL_PARAMS, levels=PL_LEVELS, extra_fields=None, n_grid=N_GRID, seed=0):
    rng = np.random.default_rng(seed)
    fields = {}
    for param in params:
        for level in levels:
            fields[f"{param}{level}"] = rng.random(n_grid).astype(np.float32)
    for name in extra_fields or []:
        fields[name] = rng.random(n_grid).astype(np.float32)
    return {
        "date": datetime(2024, 1, 1, 1),
        "step": timedelta(hours=1),
        "latitudes": np.linspace(-90, 90, n_grid, dtype=np.float64),
        "longitudes": np.linspace(0, 360, n_grid, dtype=np.float64),
        "fields": fields,
    }


def test_stack_object_count(tmp_path):
    """With stacking: one object per param, not per level."""
    path = tmp_path / "stacked.tgm"
    context = _make_pl_context()
    output = TensogramOutput(context, str(path), stack_pressure_levels=True)

    state = _make_pl_state()
    output.open(state)
    output.write_step(state)
    output.close()

    tgm_file = tensogram.TensogramFile.open(str(path))
    _, objects = tgm_file[0]

    assert len(objects) == 2 + len(PL_PARAMS)


def test_stack_shape(tmp_path):
    """Stacked objects have shape (n_grid, n_levels) -- grid axis first."""
    path = tmp_path / "stacked.tgm"
    context = _make_pl_context()
    output = TensogramOutput(context, str(path), stack_pressure_levels=True)

    state = _make_pl_state()
    output.open(state)
    output.write_step(state)
    output.close()

    tgm_file = tensogram.TensogramFile.open(str(path))
    _, objects = tgm_file[0]

    for obj_idx in range(2, 2 + len(PL_PARAMS)):
        _, arr = objects[obj_idx]
        assert arr.shape == (N_GRID, len(PL_LEVELS)), (
            f"expected ({N_GRID}, {len(PL_LEVELS)}), got {arr.shape}"
        )


def test_stack_levels_metadata(tmp_path):
    """Stacked objects store 'levelist' sorted ascending; no scalar 'level'."""
    path = tmp_path / "stacked.tgm"
    context = _make_pl_context()
    output = TensogramOutput(context, str(path), stack_pressure_levels=True)

    state = _make_pl_state()
    output.open(state)
    output.write_step(state)
    output.close()

    tgm_file = tensogram.TensogramFile.open(str(path))
    meta, _ = tgm_file[0]

    for obj_idx in range(2, 2 + len(PL_PARAMS)):
        entry = meta.base[obj_idx]
        anemoi = entry["anemoi"]
        mars = entry["mars"]
        assert "levelist" not in anemoi
        assert "level" not in anemoi
        assert "level" not in mars
        assert mars["levelist"] == sorted(PL_LEVELS)
        assert mars["levtype"] == "pl"
        assert "name" in entry
        assert entry["name"] == mars["param"]


def test_stack_values_round_trip(tmp_path):
    """Stacked values decode to the same data as the input, in level-sorted order."""
    path = tmp_path / "stacked.tgm"
    context = _make_pl_context(params=["t"], levels=[850, 500, 1000])
    output = TensogramOutput(context, str(path), stack_pressure_levels=True)

    rng = np.random.default_rng(7)
    fields = {f"t{lv}": rng.random(N_GRID).astype(np.float32) for lv in [850, 500, 1000]}
    state = {
        "date": datetime(2024, 1, 1, 1),
        "step": timedelta(hours=1),
        "latitudes": np.linspace(-90, 90, N_GRID, dtype=np.float64),
        "longitudes": np.linspace(0, 360, N_GRID, dtype=np.float64),
        "fields": fields,
    }

    output.open(state)
    output.write_step(state)
    output.close()

    tgm_file = tensogram.TensogramFile.open(str(path))
    meta, objects = tgm_file[0]

    mars = meta.base[2]["mars"]
    assert mars["levelist"] == [500, 850, 1000]

    _, arr = objects[2]
    np.testing.assert_allclose(arr[:, 0], fields["t500"], rtol=1e-6)
    np.testing.assert_allclose(arr[:, 1], fields["t850"], rtol=1e-6)
    np.testing.assert_allclose(arr[:, 2], fields["t1000"], rtol=1e-6)


def test_stack_non_pl_fields_written_flat(tmp_path):
    """Non-PL fields are written as individual objects even with stacking enabled."""
    path = tmp_path / "mixed.tgm"
    context = _make_pl_context(params=["t"], levels=[500, 850], extra_fields=["2t"])
    output = TensogramOutput(context, str(path), stack_pressure_levels=True)

    state = _make_pl_state(params=["t"], levels=[500, 850], extra_fields=["2t"])
    output.open(state)
    output.write_step(state)
    output.close()

    tgm_file = tensogram.TensogramFile.open(str(path))
    meta, objects = tgm_file[0]

    assert len(objects) == 4

    flat_entries = [
        meta.base[i]["anemoi"]
        for i in range(2, len(objects))
        if meta.base[i]["anemoi"].get("variable") == "2t"
    ]
    assert len(flat_entries) == 1
    assert "levels" not in flat_entries[0]
    assert "level" not in flat_entries[0]


def test_no_stack_level_metadata_correct(tmp_path):
    """Without stacking, each PL field stores scalar 'level' and 'levtype'."""
    path = tmp_path / "flat_pl.tgm"
    context = _make_pl_context(params=["t"], levels=[500, 850])
    output = TensogramOutput(context, str(path), stack_pressure_levels=False)

    state = _make_pl_state(params=["t"], levels=[500, 850])
    output.open(state)
    output.write_step(state)
    output.close()

    tgm_file = tensogram.TensogramFile.open(str(path))
    meta, objects = tgm_file[0]

    assert len(objects) == 4

    for obj_idx in range(2, 4):
        mars = meta.base[obj_idx]["mars"]
        anemoi = meta.base[obj_idx]["anemoi"]
        assert "level" in mars
        assert "levtype" in mars
        assert mars["levtype"] == "pl"
        assert mars["param"] == "t"
        assert "levels" not in anemoi
