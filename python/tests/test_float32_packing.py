# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""``simple_packing`` of float32 data through every reading call of Python.

A float32 object is packed like the same values in float64 and decodes to
float32.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pytest
import tensogram

SHAPE = (6, 40)
PARAM_KEYS = (
    "sp_reference_value",
    "sp_binary_scale_factor",
    "sp_decimal_scale_factor",
    "sp_bits_per_value",
)


def _field() -> np.ndarray:
    index = np.arange(SHAPE[0] * SHAPE[1])
    return (273.15 + 20.0 * np.sin(index / 7.0)).astype(np.float32).reshape(SHAPE)


def _descriptor(dtype: str = "float32", **extra) -> dict:
    return {
        "type": "ntensor",
        "shape": list(SHAPE),
        "dtype": dtype,
        "encoding": "simple_packing",
        "sp_bits_per_value": 16,
        **extra,
    }


def _bound() -> float:
    """Half a packing step plus the rounding to float32."""
    params = tensogram.compute_packing_params(_field().ravel(), 16, 0)
    return 2.0 ** params["sp_binary_scale_factor"] / 2.0 + 2.0**-16


def _expect(decoded: np.ndarray, expected: np.ndarray) -> None:
    assert decoded.dtype == np.float32
    assert decoded.shape == expected.shape
    np.testing.assert_allclose(decoded, expected, rtol=0, atol=_bound())


def _message() -> bytes:
    return tensogram.encode({}, [(_descriptor(), _field())])


# ── Parameters ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("bits", "decimal"), [(1, 0), (16, 0), (24, 2), (32, -1), (0, 0)])
def test_parameters_are_those_of_the_same_values_as_float64(bits, decimal):
    narrow = _field().ravel()
    wide = narrow.astype(np.float64)

    assert tensogram.compute_packing_params(
        narrow, bits, decimal
    ) == tensogram.compute_packing_params(wide, bits, decimal)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_parameters_refuse_non_finite_values(dtype):
    with pytest.raises(ValueError, match=r"[Nn]a[Nn]"):
        tensogram.compute_packing_params(np.array([1.0, np.nan], dtype=dtype), 16, 0)
    with pytest.raises(ValueError, match="infinite"):
        tensogram.compute_packing_params(np.array([1.0, np.inf], dtype=dtype), 16, 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_parameters_of_strided_values(dtype):
    strided = np.arange(10, dtype=dtype)[1::2]
    assert tensogram.compute_packing_params(strided, 16, 0) == (
        tensogram.compute_packing_params(strided.copy(), 16, 0)
    )


@pytest.mark.parametrize(
    "values",
    [np.arange(4, dtype=np.int32), np.zeros((2, 2), dtype=np.float32), [1.0, 2.0]],
    ids=["int32", "2d", "list"],
)
def test_parameters_take_a_1d_float_array_only(values):
    with pytest.raises(TypeError, match="float32 or float64"):
        tensogram.compute_packing_params(values, 16, 0)


def test_stored_parameters_and_integers_are_those_of_float64():
    narrow = _field()
    wide = narrow.astype(np.float64)

    [(desc32, out32)] = tensogram.decode(tensogram.encode({}, [(_descriptor(), narrow)])).objects
    [(desc64, out64)] = tensogram.decode(
        tensogram.encode({}, [(_descriptor("float64"), wide)])
    ).objects

    for key in PARAM_KEYS:
        assert desc32.params[key] == desc64.params[key], key
    np.testing.assert_array_equal(out32, out64.astype(np.float32))


def test_explicit_parameters_are_kept():
    params = tensogram.compute_packing_params(_field().ravel(), 16, 0)
    message = tensogram.encode({}, [(_descriptor(**params), _field())])

    [(desc, out)] = tensogram.decode(message).objects

    assert {key: desc.params[key] for key in PARAM_KEYS} == params
    _expect(out, _field())


# ── Reading calls ────────────────────────────────────────────────────────────


def test_decode_whole_message_and_single_object():
    message = _message()

    [(desc, out)] = tensogram.decode(message).objects
    assert desc.dtype == "float32"
    _expect(out, _field())

    _, desc, out = tensogram.decode_object(message, 0)
    assert desc.dtype == "float32"
    _expect(out, _field())

    [(_, out)] = tensogram.objects(message)
    _expect(out, _field())


def test_decode_ranges():
    message = _message()
    flat = _field().ravel()

    first, second = tensogram.decode_range(message, 0, [(0, 3), (100, 5)])
    _expect(first, flat[0:3])
    _expect(second, flat[100:105])

    joined = tensogram.decode_range(message, 0, [(10, 4), (14, 4)], join=True)
    _expect(joined, flat[10:18])


def test_decode_with_masks_and_nan_restoration():
    values = _field()
    values[1, 7] = np.nan
    # NaN is stored in the mask and 0 takes its place, so the parameters are
    # computed with 0 there.  (Auto-computed parameters refuse NaN.)
    params = tensogram.compute_packing_params(np.nan_to_num(values).ravel(), 16, 0)
    message = tensogram.encode({}, [(_descriptor(**params), values)], allow_nan=True)

    [(_, restored)] = tensogram.decode(message).objects
    assert restored.dtype == np.float32
    assert restored.shape == SHAPE
    assert np.isnan(restored[1, 7])
    assert np.isnan(restored).sum() == 1
    step = 2.0 ** params["sp_binary_scale_factor"]
    finite = ~np.isnan(restored)
    np.testing.assert_allclose(restored[finite], values[finite], rtol=0, atol=step)

    [(_, substituted, masks)] = tensogram.decode_with_masks(message).objects
    assert substituted.dtype == np.float32
    assert substituted.shape == SHAPE
    assert masks["nan"].sum() == 1


def test_pre_encoded_packed_integers_decode_to_float32():
    # 8 bits, step 1: each byte is one value above the reference.
    descriptor = {
        "type": "ntensor",
        "shape": [4],
        "dtype": "float32",
        "encoding": "simple_packing",
        "sp_reference_value": 10.0,
        "sp_binary_scale_factor": 0,
        "sp_decimal_scale_factor": 0,
        "sp_bits_per_value": 8,
    }
    message = tensogram.encode_pre_encoded({}, [(descriptor, bytes([0, 1, 2, 3]))])

    [(_, out)] = tensogram.decode(message).objects

    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, [10.0, 11.0, 12.0, 13.0])


# ── Files and streaming ──────────────────────────────────────────────────────


def test_file_reads_give_float32(tmp_path):
    path = str(tmp_path / "packed.tgm")
    flat = _field().ravel()
    with tensogram.TensogramFile.create(path) as out:
        out.append({}, [(_descriptor(), _field())])

    with tensogram.TensogramFile.open(path) as file:
        [(_, whole)] = file.decode_message(0).objects
        _expect(whole, _field())
        _expect(file.file_decode_object(0, 0)["data"], _field())
        part = file.file_decode_range(0, 0, [(10, 4)], join=True)
        _expect(part, flat[10:14])
        for message in file:
            _expect(message.objects[0][1], _field())


def test_streaming_encoder_gives_float32():
    encoder = tensogram.StreamingEncoder({})
    encoder.write_object(_descriptor(), _field())
    message = encoder.finish()

    [(desc, out)] = tensogram.decode(message).objects

    assert desc.dtype == "float32"
    _expect(out, _field())


@pytest.mark.skipif(not getattr(tensogram, "__has_async__", True), reason="built without async")
def test_async_streaming_encoder_and_file_give_float32(tmp_path):
    path = tmp_path / "async.tgm"

    async def run() -> np.ndarray:
        encoder = await tensogram.AsyncStreamingEncoder.create({})
        await encoder.write_object(_descriptor(), _field())
        path.write_bytes(await encoder.finish())
        file = await tensogram.AsyncTensogramFile.open(str(path))
        message = await file.decode_message(0)
        part = await file.file_decode_range(0, 0, [(10, 4)], join=True)
        _expect(part, _field().ravel()[10:14])
        return message.objects[0][1]

    _expect(asyncio.run(run()), _field())


@pytest.mark.parametrize("dtype", ["int32", "float16", "complex64"])
def test_other_dtypes_are_refused(dtype):
    data = np.zeros(SHAPE, dtype=np.dtype(dtype)).tobytes()
    with pytest.raises(ValueError, match="float32 and float64"):
        tensogram.encode({}, [(_descriptor(dtype), data)])
