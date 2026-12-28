# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""The masked values of a ``numpy.ma`` array are never stored as what lies
below the mask: floats get NaN there with ``allow_nan``, anything else is
refused."""

from __future__ import annotations

import asyncio
import re

import numpy as np
import pytest
import tensogram

# What lies below the mask, so that a message that holds it is easy to see.
BELOW = 77


def _masked(values, mask, dtype):
    data = np.array(values, dtype=dtype)
    data[np.asarray(mask, dtype=bool)] = BELOW
    return np.ma.array(data, mask=mask)


# ── Every way an array comes in ──────────────────────────────────────────────


def _encode(descriptor, data, _tmp_path, **options):
    return bytes(tensogram.encode({}, [(descriptor, data)], **options))


def _append(descriptor, data, tmp_path, **options):
    path = str(tmp_path / "f.tgm")
    with tensogram.TensogramFile.create(path) as file:
        file.append({}, [(descriptor, data)], **options)
    with tensogram.TensogramFile.open(path) as file:
        return bytes(file.read_message(0))


def _streaming(descriptor, data, _tmp_path, **options):
    encoder = tensogram.StreamingEncoder({}, **options)
    encoder.write_object(descriptor, data)
    return bytes(encoder.finish())


def _async_streaming(descriptor, data, _tmp_path, **options):
    async def write():
        encoder = await tensogram.AsyncStreamingEncoder.create({}, **options)
        await encoder.write_object(descriptor, data)
        return await encoder.finish()

    return asyncio.run(write())


ENTRY_POINTS = {
    "encode": _encode,
    "append": _append,
    "streaming": _streaming,
    "async_streaming": _async_streaming,
}


@pytest.fixture(params=ENTRY_POINTS, ids=str)
def write(request, tmp_path):
    entry_point = ENTRY_POINTS[request.param]
    return lambda descriptor, data, **options: entry_point(descriptor, data, tmp_path, **options)


def _descriptor(dtype, shape, **more):
    return {"type": "ntensor", "shape": list(shape), "dtype": dtype, **more}


def _decoded(message):
    _, [(_, decoded)] = tensogram.decode(message)
    return np.asarray(decoded)


def _assert_stored_as(message, expected):
    """``message`` holds what ``expected`` does, NaN at the same places."""
    decoded = _decoded(message)
    assert decoded.shape == expected.shape
    np.testing.assert_array_equal(decoded, expected)


# ── Floats, with allow_nan ───────────────────────────────────────────────────

VALUES = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]
SOME = [[0, 1, 0, 0], [0, 0, 0, 1]]

FLOAT_ARRAYS = {
    "plain": lambda dtype: _masked(VALUES, SOME, dtype),
    "all-masked": lambda dtype: _masked(VALUES, np.ones((2, 4)), dtype),
    "already-NaN-beside-masked": lambda dtype: _masked(
        [[np.nan, 2.0, 3.0, 4.0], [5.0, 6.0, np.nan, 8.0]], SOME, dtype
    ),
    "hard-mask": lambda dtype: np.ma.array(_masked(VALUES, SOME, dtype), hard_mask=True),
    "other-byte-order": lambda dtype: _masked(VALUES, SOME, np.dtype(dtype).newbyteorder()),
    # `np.asfortranarray` would drop the mask.
    "fortran-order": lambda dtype: np.asanyarray(_masked(VALUES, SOME, dtype), order="F"),
    "non-contiguous": lambda dtype: _masked(
        np.repeat(VALUES, 2, axis=1), np.repeat(SOME, 2, axis=1), dtype
    )[:, ::2],
}


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("make", FLOAT_ARRAYS.values(), ids=FLOAT_ARRAYS.keys())
def test_masked_floats_are_stored_as_nan(make, dtype, write):
    data = make(dtype)
    below, mask = np.ma.getdata(data).copy(), np.ma.getmaskarray(data).copy()

    message = write(_descriptor(dtype, data.shape), data, allow_nan=True)

    _assert_stored_as(message, np.ma.filled(data, np.nan))
    assert np.array_equal(np.isnan(_decoded(message)), mask | np.isnan(below))
    # The caller's array is left as it was.
    np.testing.assert_array_equal(np.ma.getdata(data), below)
    np.testing.assert_array_equal(np.ma.getmaskarray(data), mask)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_message_is_that_of_the_filled_array(dtype, write):
    data = _masked(VALUES, SOME, dtype)
    descriptor = _descriptor(dtype, data.shape)

    given = write(descriptor, data, allow_nan=True)
    filled = write(descriptor, np.ma.filled(data, np.nan), allow_nan=True)

    # Equal payloads, masks and descriptor.
    assert tensogram.object_inline_hashes(given) == tensogram.object_inline_hashes(filled)


def test_masked_constant_is_stored_as_nan(write):
    message = write(_descriptor("float64", []), np.ma.masked, allow_nan=True)

    assert np.isnan(_decoded(message))


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_masked_parts_of_complex_values_are_stored_as_nan(dtype, write):
    part = "float32" if dtype == "complex64" else "float64"
    parts = _masked([[1.0, 2.0], [3.0, 4.0]], [[0, 0], [1, 1]], part)

    message = write(_descriptor(dtype, [2]), parts, allow_nan=True)

    decoded = _decoded(message)
    assert decoded[0] == 1 + 2j
    assert np.isnan(decoded[1].real)
    assert np.isnan(decoded[1].imag)


PACKED = {
    "encoding": "simple_packing",
    "compression": "szip",
    "szip_rsi": 128,
    "szip_block_size": 16,
    "szip_flags": 8,
}


def _field_with_gaps():
    """A field with a netCDF fill value below the mask, and the field itself."""
    values = np.linspace(250.0, 300.0, 4096)
    mask = np.arange(values.size) % 7 == 0
    return np.ma.array(np.where(mask, 9.96921e36, values), mask=mask), values, mask


def test_masked_values_round_trip_through_packing_and_compression(write):
    data, values, mask = _field_with_gaps()
    params = tensogram.compute_packing_params(np.ma.compressed(data), 16, 0)
    descriptor = _descriptor("float64", data.shape, **PACKED, **params)

    decoded = _decoded(write(descriptor, data, allow_nan=True))

    assert np.array_equal(np.isnan(decoded), mask)
    # 16 bits over a range of 50: steps of 2**-10.
    np.testing.assert_allclose(decoded[~mask], values[~mask], rtol=0, atol=2**-10)


@pytest.mark.parametrize("by_hand", [False, True], ids=["masked", "filled"])
def test_packing_computes_its_parameters_from_the_values_that_are_not_masked(by_hand, write):
    """As for NaN that the caller passes."""
    data, values, mask = _field_with_gaps()
    if by_hand:
        data = np.ma.filled(data, np.nan)
    descriptor = _descriptor("float64", values.shape, **PACKED, sp_bits_per_value=16)

    decoded = _decoded(write(descriptor, data, allow_nan=True))

    assert np.array_equal(np.isnan(decoded), mask)
    # The fill value below the mask plays no part in the steps.
    np.testing.assert_allclose(decoded[~mask], values[~mask], rtol=0, atol=2**-10)


# ── Everything else is refused ───────────────────────────────────────────────

# dtype, the array's type, and the options under which it is refused.
REFUSED = [
    ("float32", "float32", {}),
    ("float64", "float64", {"allow_inf": True}),
    ("complex64", "float32", {}),
    ("int32", "int32", {"allow_nan": True}),
    ("int64", "int64", {}),
    ("uint64", "uint64", {"allow_nan": True}),
    ("float16", "uint16", {"allow_nan": True}),
    ("bfloat16", "uint16", {"allow_nan": True}),
    ("uint8", "uint8", {"allow_nan": True}),
    ("bitmask", "uint8", {"allow_nan": True}),
    ("float32", "uint8", {"allow_nan": True}),
]


def _refused_array(dtype, array_type):
    """Eight bytes or more of masked values that fit ``dtype``."""
    data = _masked([1, 0, 1, 1, 0, 0, 1, 0] * 2, [0, 1, 0, 0, 1, 0, 0, 0] * 2, array_type)
    widths = {
        "float16": 2,
        "bfloat16": 2,
        "float32": 4,
        "complex64": 8,
        "bitmask": None,
    }
    widths |= {"float64": 8, "int32": 4, "int64": 8, "uint64": 8, "uint8": 1}
    width = widths[dtype]
    shape = [data.nbytes * 8] if width is None else [data.nbytes // width]
    return data, _descriptor(dtype, shape)


@pytest.mark.parametrize(("dtype", "array_type", "options"), REFUSED)
def test_masked_value_is_refused(dtype, array_type, options, write):
    data, descriptor = _refused_array(dtype, array_type)

    with pytest.raises(ValueError, match="masked array with 4 masked value") as refusal:
        write(descriptor, data, **options)

    message = str(refusal.value)
    floats = data.dtype.kind == "f"
    assert ("allow_nan=True" in message) == floats
    assert ("np.ma.filled(a, np.nan)" in message) == floats
    assert "np.ma.filled(a, value)" in message
    # The method, which an ordinary array does not have.
    assert " a.filled(" not in message

    # The advice works as printed, and for arrays without a mask as well.
    given = eval("np.ma.filled(a, value)", {"np": np, "a": data, "value": 0})
    assert not np.ma.isMaskedArray(given)
    write(descriptor, given, **options)
    write(descriptor, eval("np.ma.filled(a, value)", {"np": np, "a": given, "value": 0}))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_the_advice_for_floats_works_as_printed(dtype, write):
    data = _masked(VALUES, SOME, dtype)
    descriptor = _descriptor(dtype, data.shape)

    with pytest.raises(ValueError, match=re.escape("np.ma.filled(a, np.nan)")):
        write(descriptor, data)

    expected = np.ma.filled(data, np.nan)
    _assert_stored_as(write(descriptor, expected, allow_nan=True), expected)
    _assert_stored_as(write(descriptor, data, allow_nan=True), expected)


def test_type_that_does_not_fit_is_refused_before_the_mask(write):
    data = _masked([1, 2, 3], [0, 1, 0], "int32")

    with pytest.raises(ValueError, match="'int32' does not fit"):
        write(_descriptor("float32", [3]), data, allow_nan=True)


def _pre_encode(descriptor, data):
    return tensogram.encode_pre_encoded({}, [(descriptor, data)])


def _pre_streaming(descriptor, data):
    encoder = tensogram.StreamingEncoder({}, allow_nan=True)
    encoder.write_object_pre_encoded(descriptor, data)
    return encoder.finish()


def _pre_async_streaming(descriptor, data):
    async def write():
        encoder = await tensogram.AsyncStreamingEncoder.create({}, allow_nan=True)
        await encoder.write_object_pre_encoded(descriptor, data)
        return await encoder.finish()

    return asyncio.run(write())


PRE_ENCODED = [_pre_encode, _pre_streaming, _pre_async_streaming]


@pytest.mark.parametrize("pre_encode", PRE_ENCODED)
def test_masked_pre_encoded_bytes_are_refused(pre_encode):
    data = _masked([1, 2, 3, 4], [0, 1, 0, 0], "uint8")
    descriptor = _descriptor("uint8", [4])

    with pytest.raises(ValueError, match=r"1 masked value.*pass np\.ma\.filled\(a, value\)"):
        pre_encode(descriptor, data)

    _assert_stored_as(bytes(pre_encode(descriptor, np.ma.filled(data, 0))), np.array([1, 0, 3, 4]))


def test_packing_parameters_are_not_computed_from_masked_values():
    data = _masked([1.0, 2.0, 3.0], [0, 1, 0], "float64")

    with pytest.raises(ValueError, match=r"1 masked value.*np\.ma\.compressed\(a\)"):
        tensogram.compute_packing_params(data, 16, 0)

    others = np.ma.compressed(data)
    assert tensogram.compute_packing_params(others, 16, 0) == (
        tensogram.compute_packing_params(np.array([1.0, 3.0]), 16, 0)
    )


# ── No masked value: stored as before ────────────────────────────────────────


@pytest.mark.parametrize("options", [{}, {"allow_nan": True}])
@pytest.mark.parametrize("dtype", ["float32", "int32", "uint8"])
@pytest.mark.parametrize("mask", [np.ma.nomask, np.zeros(4, dtype=bool)], ids=["nomask", "False"])
def test_array_without_a_masked_value_is_stored_as_it_is(mask, dtype, options, write):
    values = np.arange(1, 5, dtype=dtype)
    data = np.ma.array(values, mask=mask)

    message = write(_descriptor(dtype, [4]), data, **options)

    _assert_stored_as(message, values)


@pytest.mark.parametrize("mask", [np.ma.nomask, np.zeros(4, dtype=bool)], ids=["nomask", "False"])
def test_pre_encoded_array_without_a_masked_value_is_stored_as_it_is(mask):
    data = np.ma.array(np.arange(4, dtype=np.uint8), mask=mask)

    message = bytes(_pre_encode(_descriptor("uint8", [4]), data))

    _assert_stored_as(message, np.arange(4))


def test_the_data_of_a_masked_array_is_the_callers_word(write):
    data = _masked([1, 2, 3], [0, 1, 0], "uint8")

    for view in [data.data, memoryview(data.data), np.asarray(data)]:
        _assert_stored_as(write(_descriptor("uint8", [3]), view), np.array([1, BELOW, 3]))
