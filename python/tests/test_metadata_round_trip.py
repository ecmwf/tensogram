# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

import enum
import struct

import numpy as np
import pytest
import tensogram

_DESCRIPTOR = {
    "type": "ntensor",
    "shape": [1],
    "dtype": "int32",
    "encoding": "none",
    "filter": "none",
    "compression": "none",
}
_DATA = np.array([1], dtype=np.int32)


def test_streaming_metadata_only_includes_completed_objects():
    stream = tensogram.StreamingEncoder({})
    stream.write_object(_DESCRIPTOR, _DATA)
    message = stream.finish()

    full = tensogram.decode(message).metadata
    assert full.num_objects == 1
    assert tensogram.decode_metadata(message).base == full.base


@pytest.mark.parametrize("value", [2**63 + 1, 2**64 + 1, -(2**63) - 1])
def test_large_metadata_integer_is_exact_or_rejected(value):
    try:
        message = tensogram.encode({"serial": value}, [(_DESCRIPTOR, _DATA)])
    except (OverflowError, ValueError):
        return

    actual = tensogram.decode_metadata(message)["serial"]
    assert type(actual) is int, f"{value} became {actual!r}"
    assert actual == value


# ── Which integers metadata holds ────────────────────────────────────────────
#
# Every reader has to get an integer back exactly: from -2**63 (the smallest a
# signed 64-bit reader holds) to 2**64 - 1 (the largest CBOR and an unsigned
# 64-bit reader hold).

_SMALLEST = -(2**63)
_LARGEST = 2**64 - 1

_HELD = [
    0,
    -1,
    2**53 + 1,
    -(2**53) - 1,
    2**63 - 1,
    2**63,
    2**63 + 1,
    _LARGEST,
    _SMALLEST,
    _SMALLEST + 1,
]

_TOO_LARGE = {
    "2**64": 2**64,
    "2**64+1": 2**64 + 1,
    "-2**63-1": _SMALLEST - 1,
    "-2**64": -(2**64),
    "2**127": 2**127,
    "-2**127-1": -(2**127) - 1,
    "10**5000": 10**5000,
}


def _encode(metadata, descriptor=_DESCRIPTOR):
    return tensogram.encode(metadata, [(descriptor, _DATA)])


def _assert_int(actual, expected):
    assert type(actual) is int, f"{expected} became {actual!r}"
    assert actual == expected


@pytest.mark.parametrize("value", _HELD)
def test_integer_in_range_is_exact_everywhere(value):
    message = _encode(
        {
            "base": [{"serial": value}],
            "_extra_": {"counter": value},
            "mars": {"list": [value, {"deep": value}]},
        },
        {**_DESCRIPTOR, "serial_param": value},
    )

    decoded = tensogram.decode(message)
    meta = decoded.metadata
    _assert_int(meta.base[0]["serial"], value)
    _assert_int(meta.extra["counter"], value)
    _assert_int(meta["mars"]["list"][0], value)
    _assert_int(meta["mars"]["list"][1]["deep"], value)
    _assert_int(decoded.objects[0][0].params["serial_param"], value)


@pytest.mark.parametrize("value", _TOO_LARGE.values(), ids=_TOO_LARGE.keys())
def test_integer_out_of_range_is_rejected_with_advice(value):
    with pytest.raises(ValueError, match=r"'serial'.*store it as text") as excinfo:
        _encode({"serial": value})

    if value.bit_length() < 1000:
        assert str(value) in str(excinfo.value)


@pytest.mark.parametrize(
    ("metadata", "key"),
    [
        ({"mars": {"list": [1, {"serial": 2**64}]}}, "mars.list[1].serial"),
        ({"base": [{"serial": 2**64}]}, "base[0].serial"),
        ({"base": [{"mars": {"serial": 2**64}}]}, "base[0].mars.serial"),
        ({"_extra_": {"serial": 2**64}}, "_extra_.serial"),
        ({"extra": {"serial": 2**64}}, "extra.serial"),
        ({"ids": [[2**64]]}, "ids[0][0]"),
        ({"ids": {2**64: "name"}}, "ids"),
    ],
)
def test_rejected_nested_integer_names_its_key(metadata, key):
    with pytest.raises(ValueError, match="is out of range") as excinfo:
        _encode(metadata)

    assert f"'{key}'" in str(excinfo.value)
    assert str(2**64) in str(excinfo.value)


def test_descriptor_parameter_out_of_range_is_rejected():
    descriptor = {**_DESCRIPTOR, "serial_param": [2**64]}

    with pytest.raises(ValueError, match=r"'serial_param\[0\]'"):
        _encode({}, descriptor)
    with pytest.raises(ValueError, match=r"'serial_param\[0\]'"):
        tensogram.encode_pre_encoded({}, [(descriptor, _DATA.tobytes())])


def test_file_append_rejects_integer_out_of_range(tmp_path):
    with tensogram.TensogramFile.create(str(tmp_path / "integers.tgm")) as file:
        with pytest.raises(ValueError, match="'serial'"):
            file.append({"serial": 2**64}, [(_DESCRIPTOR, _DATA)])
        assert len(file) == 0


def test_streaming_encoder_keeps_integers_exact():
    stream = tensogram.StreamingEncoder({"serial": _LARGEST})
    stream.write_object({**_DESCRIPTOR, "serial_param": _SMALLEST}, _DATA)

    decoded = tensogram.decode(stream.finish())

    _assert_int(decoded.metadata["serial"], _LARGEST)
    _assert_int(decoded.objects[0][0].params["serial_param"], _SMALLEST)


def test_streaming_encoder_rejects_integer_out_of_range():
    with pytest.raises(ValueError, match="'serial'"):
        tensogram.StreamingEncoder({"serial": 2**64})

    stream = tensogram.StreamingEncoder({})
    descriptor = {**_DESCRIPTOR, "serial_param": 2**64}
    with pytest.raises(ValueError, match="'serial_param'"):
        stream.write_object(descriptor, _DATA)
    with pytest.raises(ValueError, match="'serial_param'"):
        stream.write_object_pre_encoded(descriptor, _DATA.tobytes())

    # A rejected object leaves the stream usable and writes nothing.
    stream.write_object(_DESCRIPTOR, _DATA)
    assert len(tensogram.decode(stream.finish()).objects) == 1


class _Parameter(enum.IntEnum):
    LARGE = 2**63


@pytest.mark.parametrize(
    "value",
    [
        np.int8(-128),
        np.uint8(255),
        np.int32(-(2**31)),
        np.int64(_SMALLEST),
        np.int64(2**63 - 1),
        np.uint64(2**63),
        np.uint64(_LARGEST),
        np.array(_LARGEST, dtype=np.uint64),
        _Parameter.LARGE,
    ],
    ids=repr,
)
def test_integer_like_value_is_written_as_an_exact_integer(value):
    meta = tensogram.decode_metadata(_encode({"serial": value, "list": [value]}))

    _assert_int(meta["serial"], int(value))
    _assert_int(meta["list"][0], int(value))


def test_booleans_stay_booleans():
    meta = tensogram.decode_metadata(
        _encode({"yes": True, "no": False, "numpy": [np.bool_(True), np.bool_(False)]})
    )

    assert meta["yes"] is True
    assert meta["no"] is False
    assert meta["numpy"][0] is True
    assert meta["numpy"][1] is False


@pytest.mark.parametrize("value", [2.0**64, np.float64(2.0**64), np.float32(0.5)], ids=repr)
def test_floats_stay_floats(value):
    actual = tensogram.decode_metadata(_encode({"serial": value}))["serial"]

    assert type(actual) is float
    assert actual == float(value)


def test_reader_returns_the_smallest_cbor_integer_exactly():
    # Python does not write below -2**63, but CBOR holds down to -2**64 and the
    # Rust library writes it.  Put that integer in place of a float of the same
    # encoded length (one head byte and eight payload bytes).
    placeholder = b"\xfb" + struct.pack(">d", 0.1)
    message = bytes(tensogram.encode({"serial": 0.1}, [(_DESCRIPTOR, _DATA)], hash=None))
    assert message.count(placeholder) == 1
    patched = message.replace(placeholder, b"\x3b" + b"\xff" * 8)

    _assert_int(tensogram.decode_metadata(patched)["serial"], -(2**64))


# ── The other writers of metadata hold the same integers ─────────────────────


def test_compute_common_keeps_large_integers_exact():
    entries = [{"id": _LARGEST, "low": _SMALLEST, "n": i} for i in range(2)]
    common, remaining = tensogram.compute_common(entries)
    assert common == {"id": _LARGEST, "low": _SMALLEST}
    assert remaining == [{"n": 0}, {"n": 1}]
    with pytest.raises(ValueError, match=r"integer at key 'base\[1\]\.id' is out of range"):
        tensogram.compute_common([{"id": 0}, {"id": 2**64}])


def test_preceder_keeps_large_integers_exact():
    encoder = tensogram.StreamingEncoder({})
    encoder.write_object(_DESCRIPTOR, _DATA)
    with pytest.raises(ValueError, match=r"integer at key 'base\[1\]\.id' is out of range"):
        encoder.write_preceder({"id": 2**64})
    encoder.write_preceder({"id": _LARGEST})
    encoder.write_object(_DESCRIPTOR, _DATA)
    assert tensogram.decode_metadata(encoder.finish()).base[1]["id"] == _LARGEST


@pytest.mark.asyncio
async def test_async_preceder_keeps_large_integers_exact():
    encoder = await tensogram.AsyncStreamingEncoder.create({})
    with pytest.raises(ValueError, match=r"integer at key 'base\[0\]\.id' is out of range"):
        encoder.write_preceder({"id": 2**64})
    await encoder.write_preceder({"id": _LARGEST})
    await encoder.write_object(_DESCRIPTOR, _DATA)
    message = await encoder.finish()
    assert tensogram.decode_metadata(message).base[0]["id"] == _LARGEST
