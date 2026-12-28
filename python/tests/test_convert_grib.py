# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""Tests for the PyO3 wrappers ``tensogram.convert_grib()`` and
``tensogram.convert_grib_buffer()``.

These exercise the Python-binding code path added in v0.15 that wraps
``tensogram-grib::convert_grib_file`` / ``convert_grib_buffer``. When
the wheel was compiled without the ``grib`` feature, every test in this
module (except the stub-behaviour test at the bottom) is skipped — the
public API still exists but raises ``RuntimeError`` on call, which is
what the stub test verifies.

The committed GRIB fixtures under ``rust/tensogram-grib/testdata/`` are
real ECMWF opendata byte-range downloads (IFS 0.25 deg operational,
2026-04-04 00z, step 0h) — see ``download.sh`` in that directory for
the exact URLs.
"""

from __future__ import annotations

import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

tensogram = pytest.importorskip("tensogram")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _testdata(name: str) -> Path:
    """Path to a committed GRIB fixture."""
    return _repo_root() / "rust" / "tensogram-grib" / "testdata" / name


def _has_grib_feature() -> bool:
    """True when the bindings were compiled with ``--features grib``."""
    return bool(getattr(tensogram, "__has_grib__", False))


requires_grib = pytest.mark.skipif(
    not _has_grib_feature(),
    reason="tensogram was built without the 'grib' feature",
)


# ── Happy paths ─────────────────────────────────────────────────────────────


@requires_grib
def test_convert_grib_file_returns_bytes_list() -> None:
    """``convert_grib()`` returns ``list[bytes]`` with at least one entry."""
    messages = tensogram.convert_grib(str(_testdata("2t.grib2")))
    assert isinstance(messages, list)
    assert messages, "at least one message expected"
    # PyO3 returns Python `bytes` objects — never `bytearray` or any
    # other byte-like.  Be explicit so the test catches an API drift.
    assert all(isinstance(m, bytes) for m in messages)


@requires_grib
def test_convert_grib_buffer_matches_file() -> None:
    """File and buffer paths must produce payload-identical output."""
    path = _testdata("2t.grib2")
    from_file = tensogram.convert_grib(str(path))
    with open(path, "rb") as fh:
        from_buffer = tensogram.convert_grib_buffer(fh.read())

    assert len(from_file) == len(from_buffer)
    # Hashes and UUID stamps differ per call, so we compare decoded payloads
    # + descriptor shape / pipeline rather than byte-for-byte.
    for a, b in zip(from_file, from_buffer):
        _, objs_a = tensogram.decode(a)
        _, objs_b = tensogram.decode(b)
        assert len(objs_a) == len(objs_b)
        for (desc_a, arr_a), (desc_b, arr_b) in zip(objs_a, objs_b):
            assert desc_a.shape == desc_b.shape
            assert desc_a.dtype == desc_b.dtype
            assert desc_a.encoding == desc_b.encoding
            np.testing.assert_array_equal(arr_a, arr_b)


@requires_grib
def test_convert_grib_decoded_payload_is_f64_and_sane() -> None:
    """Decoded 2m-temperature values are plausible Kelvin readings."""
    messages = tensogram.convert_grib(str(_testdata("2t.grib2")))
    _meta, objects = tensogram.decode(messages[0])
    _desc, arr = objects[0]

    assert arr.dtype == np.float64
    assert arr.ndim == 2, "2D lat/lon grid"
    # 2m temperature on an Earth-covering grid: physically valid range
    # is roughly [180 K, 330 K]. We use a slightly wider tolerance.
    assert arr.min() > 150.0, f"min {arr.min()} too cold for a 2m-temp field"
    assert arr.max() < 360.0, f"max {arr.max()} too hot for a 2m-temp field"


@requires_grib
def test_convert_grib_mars_keys_present() -> None:
    """The ``base[i]["mars"]`` sub-map contains the expected key names."""
    messages = tensogram.convert_grib(str(_testdata("2t.grib2")))
    meta = tensogram.decode_metadata(messages[0])
    assert meta.base, "base array must have at least one entry"
    mars = meta.base[0].get("mars")
    assert isinstance(mars, dict)
    # These keys are present on every GRIB2 message from IFS opendata.
    for required in ("class", "stream", "date", "step", "levtype", "param"):
        assert required in mars, f"missing MARS key: {required}"


@requires_grib
def test_convert_grib_emits_mars_area_for_regular_ll() -> None:
    """``regular_ll`` files carry a canonical ``mars.area = [N, W, S, E]``.

    The Tensoscope viewer consumes this tuple to place data on a map.
    Without it, Tensoscope renders ECMWF open-data files 180° off —
    this test pins the converter-side fix (see
    ``rust/tensogram-grib/src/area.rs``).

    Bundled fixtures are all dateline-first full-global scans, so the
    normalisation path turns raw ``lon_first = 180`` into ``W = -180``.
    """
    messages = tensogram.convert_grib(str(_testdata("2t.grib2")))
    meta = tensogram.decode_metadata(messages[0])
    mars = meta.base[0].get("mars")
    assert isinstance(mars, dict)
    assert "area" in mars, "regular_ll fixture must emit mars.area"
    area = mars["area"]
    assert isinstance(area, list), f"mars.area must be a list, got {type(area).__name__}"
    assert len(area) == 4, f"mars.area must have 4 elements, got {len(area)}"
    assert area == [90.0, -180.0, -90.0, 179.75]


@requires_grib
def test_preserve_all_keys_populates_grib_namespace() -> None:
    """``preserve_all_keys=True`` lifts non-MARS namespaces into ``base[i]["grib"]``."""
    messages = tensogram.convert_grib(
        str(_testdata("2t.grib2")),
        preserve_all_keys=True,
    )
    meta = tensogram.decode_metadata(messages[0])
    grib_entries = [entry.get("grib") for entry in meta.base if "grib" in entry]
    assert grib_entries, "preserve_all_keys should populate a 'grib' sub-map"
    assert isinstance(grib_entries[0], dict)
    # ls / geography / parameter / statistics are always populated by ecCodes.
    for ns in ("ls", "geography", "parameter"):
        assert ns in grib_entries[0], f"expected ecCodes namespace '{ns}' under grib"


@requires_grib
def test_grouping_one_to_one() -> None:
    """``grouping='one_to_one'`` produces one message per GRIB message."""
    # 2t.grib2 has a single GRIB message — verify we get a single output
    # from the one_to_one path too.
    messages = tensogram.convert_grib(
        str(_testdata("2t.grib2")),
        grouping="one_to_one",
    )
    assert len(messages) == 1


@requires_grib
def test_grouping_merge_all() -> None:
    """Default ``grouping='merge_all'`` returns a single Tensogram message."""
    messages = tensogram.convert_grib(
        str(_testdata("2t.grib2")),
        grouping="merge_all",
    )
    assert len(messages) == 1
    _meta, objects = tensogram.decode(messages[0])
    assert len(objects) == 1


@requires_grib
def test_pipeline_simple_packing_and_zstd() -> None:
    """The full encoding pipeline passes through the Python API unchanged."""
    path = _testdata("2t.grib2")
    plain = tensogram.convert_grib(str(path))
    packed = tensogram.convert_grib(
        str(path),
        encoding="simple_packing",
        bits=16,
        compression="zstd",
    )

    # Packed + zstd should be strictly smaller than uncompressed f64.
    assert len(packed[0]) < len(plain[0]), (
        f"packed+zstd ({len(packed[0])} B) should be smaller than "
        f"raw f64 ({len(plain[0])} B) for a 2m-temperature field"
    )

    # Decode the packed version and verify shape + low-entropy dtype.
    _meta, objects = tensogram.decode(packed[0])
    desc, arr = objects[0]
    assert desc.encoding == "simple_packing"
    assert desc.compression == "zstd"
    # GRIB data is float64, so the round-trip returns float64.
    assert arr.dtype == np.float64


@requires_grib
def test_pipeline_szip_at_12_bits() -> None:
    path = str(_testdata("2t.grib2"))
    _, plain = tensogram.decode(tensogram.convert_grib(path)[0])
    messages = tensogram.convert_grib(path, encoding="simple_packing", bits=12, compression="szip")

    _, packed = tensogram.decode(messages[0])

    (desc, values), (_, expected) = packed[0], plain[0]
    assert (desc.encoding, desc.compression) == ("simple_packing_aligned", "szip")
    assert desc.params["sp_bits_per_value"] == 12
    assert (values.dtype, values.shape) == (expected.dtype, expected.shape)
    step = 2.0 ** desc.params["sp_binary_scale_factor"]
    np.testing.assert_allclose(values, expected, rtol=0, atol=step / 2 + 1e-9)


@requires_grib
def test_simple_packing_of_missing_points() -> None:
    """A field with a bitmap is packed, and its missing points stay NaN."""
    path = str(_testdata("small_bitmap.grib2"))
    _, plain = tensogram.decode(tensogram.convert_grib(path)[0])

    _, packed = tensogram.decode(tensogram.convert_grib(path, encoding="simple_packing")[0])

    (desc, values), (_, expected) = packed[0], plain[0]
    assert desc.encoding == "simple_packing"
    assert np.isnan(expected).any()
    # The valid values are 0 to 495: 16 bits hold each of them within 0.01.
    np.testing.assert_allclose(values, expected, rtol=0, atol=0.01, equal_nan=True)


@requires_grib
def test_pipeline_bits_default_is_16() -> None:
    """``encoding='simple_packing'`` + ``bits=None`` defaults to 16 bits.

    This is the contract documented on ``tensogram.convert_grib`` and shared
    with the ``tensogram convert-grib`` CLI. A regression here would silently
    change the byte layout of every ``.tgm`` produced without an explicit
    ``bits`` argument.
    """
    path = str(_testdata("2t.grib2"))
    no_bits = tensogram.convert_grib(path, encoding="simple_packing")
    bits_16 = tensogram.convert_grib(path, encoding="simple_packing", bits=16)

    # Same size — both hit the 16-bit code path.
    assert len(no_bits[0]) == len(bits_16[0]), (
        f"bits=None should default to 16; got no_bits={len(no_bits[0])}  bits_16={len(bits_16[0])}"
    )

    # Decoded metadata should show simple_packing applied.
    meta = tensogram.decode_metadata(no_bits[0])
    descriptor = meta.base[0]["_reserved_"]["tensor"]
    assert descriptor is not None


@requires_grib
def test_pipeline_bits_out_of_range_hard_fails() -> None:
    """Out-of-range ``bits`` is a hard ``ValueError``.

    ``apply_pipeline`` rejects bit widths outside ``1..=64`` by surfacing
    the ``simple_packing::compute_params`` error all the way to the
    Python caller, rather than soft-downgrading to ``encoding="none"``
    with a stderr warning.  The strictening was a conscious 0.17
    decision (the earlier soft-fallback path hid data-quality issues
    from automated callers); this test pins the hard-fail contract.
    """
    path = str(_testdata("2t.grib2"))
    with pytest.raises(ValueError, match="bits_per_value 65 exceeds maximum of 64"):
        tensogram.convert_grib(path, encoding="simple_packing", bits=65)


@requires_grib
def test_convert_grib_buffer_handles_trailing_garbage() -> None:
    """ecCodes reads through valid GRIB messages and stops at non-GRIB tail bytes.

    Pin this behaviour: a producer that accidentally appends whitespace or
    EOF markers after a valid GRIB should still succeed rather than erroring.
    """
    with open(_testdata("2t.grib2"), "rb") as fh:
        valid = fh.read()

    messages = tensogram.convert_grib_buffer(valid + b"\x00" * 1024 + b"JUNK")
    assert len(messages) == 1


@requires_grib
def test_convert_grib_buffer_handles_leading_garbage() -> None:
    """ecCodes skips non-GRIB bytes and finds the GRIB magic in the middle.

    This supports concatenated-stream use cases where a GRIB message is
    embedded in a larger byte sequence.
    """
    with open(_testdata("2t.grib2"), "rb") as fh:
        valid = fh.read()

    messages = tensogram.convert_grib_buffer(b"PREFIX\x00" * 100 + valid)
    assert len(messages) == 1


@requires_grib
def test_convert_grib_unknown_compression_is_actionable() -> None:
    """An unknown compression name raises ValueError and lists the valid choices.

    Bad pipeline input is a caller-provided value, so it routes through
    :class:`ValueError`, not :class:`RuntimeError`.
    """
    with pytest.raises(ValueError, match="unknown compression"):
        tensogram.convert_grib(str(_testdata("2t.grib2")), compression="snappy")


@requires_grib
def test_threads_argument_accepted() -> None:
    """``threads=0`` and ``threads=N`` both produce valid output."""
    path = str(_testdata("2t.grib2"))
    sequential = tensogram.convert_grib(
        path,
        encoding="simple_packing",
        bits=16,
        compression="zstd",
    )
    parallel = tensogram.convert_grib(
        path,
        encoding="simple_packing",
        bits=16,
        compression="zstd",
        threads=2,
    )
    # The two should round-trip to the same float64 values.
    _, objs_seq = tensogram.decode(sequential[0])
    _, objs_par = tensogram.decode(parallel[0])
    np.testing.assert_array_equal(objs_seq[0][1], objs_par[0][1])


# ── Buffer variants ─────────────────────────────────────────────────────────


@requires_grib
def test_convert_grib_buffer_accepts_bytes() -> None:
    """``bytes`` is the most common form — sanity round-trip."""
    with open(_testdata("2t.grib2"), "rb") as fh:
        data = fh.read()
    messages = tensogram.convert_grib_buffer(data)
    assert messages
    assert isinstance(messages[0], bytes)


@requires_grib
def test_convert_grib_buffer_accepts_bytearray() -> None:
    """``bytearray`` is accepted via the Python buffer protocol."""
    with open(_testdata("2t.grib2"), "rb") as fh:
        data = bytearray(fh.read())
    messages = tensogram.convert_grib_buffer(data)
    assert messages


@requires_grib
def test_convert_grib_buffer_accepts_memoryview() -> None:
    """``memoryview`` is accepted via the Python buffer protocol."""
    with open(_testdata("2t.grib2"), "rb") as fh:
        data = fh.read()
    messages = tensogram.convert_grib_buffer(memoryview(data))
    assert messages


@requires_grib
def test_convert_grib_buffer_accepts_numpy_uint8() -> None:
    """``numpy.uint8[:]`` is accepted via the Python buffer protocol."""
    with open(_testdata("2t.grib2"), "rb") as fh:
        data = fh.read()
    messages = tensogram.convert_grib_buffer(np.frombuffer(data, dtype=np.uint8))
    assert messages


# ── Error paths ─────────────────────────────────────────────────────────────


@requires_grib
def test_convert_grib_missing_file_errors(tmp_path: Path) -> None:
    """A missing path raises :class:`FileNotFoundError` (subclass of :class:`OSError`).

    The converter pre-checks path existence so callers can rely on a
    standard Python I/O exception regardless of what ecCodes returns
    from its own `new_from_file`.
    """
    with pytest.raises(FileNotFoundError):
        tensogram.convert_grib(str(tmp_path / "does_not_exist.grib2"))


@requires_grib
def test_convert_grib_buffer_rejects_garbage() -> None:
    """Non-GRIB bytes surface a typed exception rather than a panic.

    The exact exception depends on whether ecCodes rejects the buffer
    outright (RuntimeError from `CodesError`) or accepts it and returns
    zero messages (`ValueError` from `GribError::NoMessages`) — assert
    on the base class that covers both.
    """
    with pytest.raises((ValueError, RuntimeError)):
        tensogram.convert_grib_buffer(b"this is clearly not a GRIB message")


@requires_grib
def test_convert_grib_buffer_rejects_non_bytes() -> None:
    """Passing something clearly not a bytes-like object raises from the extractor.

    PyO3's ``Vec<u8>`` extraction goes through the buffer protocol first and
    then falls back to iterable-of-u8, so a ``list[int]`` with valid u8
    values is accepted (and then rejected as "no GRIB messages" downstream).
    The types we test here are the ones that cannot be coerced at all.
    """
    for bad in (42, None, "hello", 3.14):
        with pytest.raises((ValueError, TypeError)):
            tensogram.convert_grib_buffer(bad)


@requires_grib
def test_convert_grib_invalid_grouping() -> None:
    """Unknown grouping raises ValueError before touching the C library."""
    with pytest.raises(ValueError, match="grouping"):
        tensogram.convert_grib(
            str(_testdata("2t.grib2")),
            grouping="invalid_value",
        )


@requires_grib
def test_convert_grib_invalid_hash() -> None:
    """Unknown hash name raises ValueError."""
    with pytest.raises(ValueError, match="hash"):
        tensogram.convert_grib(str(_testdata("2t.grib2")), hash="sha256")


# ── Strict-finite flag parity with CLI convert-grib ─────────────────────────


@pytest.fixture(scope="module")
def non_finite_grib(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """GRIB files whose first value is NaN, or +Inf.

    IEEE packing stores the floats as they are, so the value is written over
    the first one of the data section.
    """
    if shutil.which("grib_set") is None:
        pytest.skip("grib_set (ecCodes tools) is not installed")
    directory = tmp_path_factory.mktemp("grib_non_finite")
    ieee = directory / "ieee.grib2"
    subprocess.run(
        [
            "grib_set",
            "-r",
            "-s",
            "packingType=grid_ieee",
            str(_testdata("lsm.grib2")),
            str(ieee),
        ],
        check=True,
    )
    message = ieee.read_bytes()
    # Section 0 takes 16 bytes; every later one starts with its length and number.
    position = 16
    while message[position + 4] != 7:
        position += int.from_bytes(message[position : position + 4], "big")
    first = position + 5

    paths = {}
    for name, value in (("nan", float("nan")), ("inf", float("inf"))):
        patched = bytearray(message)
        patched[first : first + 4] = struct.pack(">f", value)
        paths[name] = directory / f"{name}.grib2"
        paths[name].write_bytes(bytes(patched))
    return paths


def _convert(source: str, path: Path, **kwargs) -> np.ndarray:
    """Convert from the file or from a buffer and return the decoded field."""
    if source == "file":
        messages = tensogram.convert_grib(str(path), **kwargs)
    else:
        messages = tensogram.convert_grib_buffer(path.read_bytes(), **kwargs)
    return tensogram.decode(messages[0]).objects[0][1].ravel()


@requires_grib
@pytest.mark.parametrize("source", ["file", "buffer"])
def test_convert_grib_allow_nan(source: str, non_finite_grib: dict[str, Path]) -> None:
    path = non_finite_grib["nan"]
    with pytest.raises(ValueError, match="NaN"):
        _convert(source, path)
    with pytest.raises(ValueError, match="NaN"):
        _convert(source, path, allow_inf=True)

    values = _convert(source, path, allow_nan=True)

    assert np.isnan(values[0])
    assert np.isfinite(values[1:]).all()


@requires_grib
@pytest.mark.parametrize("source", ["file", "buffer"])
def test_convert_grib_allow_inf(source: str, non_finite_grib: dict[str, Path]) -> None:
    path = non_finite_grib["inf"]
    with pytest.raises(ValueError, match="Inf"):
        _convert(source, path)
    with pytest.raises(ValueError, match="Inf"):
        _convert(source, path, allow_nan=True)

    values = _convert(source, path, allow_inf=True)

    assert values[0] == np.inf
    assert np.isfinite(values[1:]).all()


@requires_grib
@pytest.mark.parametrize(("name", "flag"), [("nan", "allow_nan"), ("inf", "allow_inf")])
def test_convert_grib_simple_packing_leaves_out_non_finite(
    name: str, flag: str, non_finite_grib: dict[str, Path]
) -> None:
    """The packing parameters are computed from the finite values."""
    path = non_finite_grib[name]
    with pytest.raises(ValueError, match="NaN" if name == "nan" else "Inf"):
        _convert("file", path, encoding="simple_packing")
    plain = _convert("file", path, **{flag: True})

    packed = _convert("file", path, encoding="simple_packing", **{flag: True})

    assert packed[0] == plain[0] or np.isnan(packed[0])
    # `lsm` is a land fraction: 16 bits hold it within 1e-4.
    np.testing.assert_allclose(packed[1:], plain[1:], rtol=0, atol=1e-4)


def test_convert_grib_stub_when_feature_missing() -> None:
    """When the build lacks the 'grib' feature, the stub explains how to fix it."""
    if _has_grib_feature():
        pytest.skip("feature is enabled in this build")
    with pytest.raises(RuntimeError, match="built without GRIB support"):
        tensogram.convert_grib("anything.grib2")
    with pytest.raises(RuntimeError, match="built without GRIB support"):
        tensogram.convert_grib_buffer(b"anything", allow_nan=True, allow_inf=True)
