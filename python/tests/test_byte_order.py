# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""An array is stored in the byte order of its descriptor, whatever its own.

``bytes`` are stored as they are: the descriptor says what they hold.
"""

from __future__ import annotations

import array
import asyncio

import numpy as np
import pytest
import tensogram

MULTI_BYTE_DTYPES = [
    "uint16",
    "uint32",
    "uint64",
    "int16",
    "int32",
    "int64",
    "float32",
    "float64",
]
#: ``None``: the descriptor has no ``byte_order``, which means native.
DESCRIPTOR_ORDERS = [None, "little", "big"]
NUMPY_ORDER = {None: "=", "little": "<", "big": ">"}


def _values(dtype, shape=(3, 4)):
    """Distinct values whose bytes are not the same in both orders."""
    return (np.arange(np.prod(shape)) + 1).reshape(shape).astype(dtype)


def _array_in(values, order):
    """``values`` as an array of the byte order ``order`` (``"<"`` or ``">"``)."""
    return values.astype(values.dtype.newbyteorder(order))


def _descriptor(values, byte_order, **extra):
    descriptor = {
        "type": "ntensor",
        "shape": list(values.shape),
        "dtype": values.dtype.name,
        **extra,
    }
    if byte_order is not None:
        descriptor["byte_order"] = byte_order
    return descriptor


# ── Ways in: each returns the message ────────────────────────────────────────


def _through_encode(descriptor, data, tmp_path, **options):
    return bytes(tensogram.encode({}, [(descriptor, data)], **options))


def _through_file_append(descriptor, data, tmp_path, **options):
    path = str(tmp_path / "appended.tgm")
    with tensogram.TensogramFile.create(path) as file:
        file.append({}, [(descriptor, data)], **options)
        return bytes(file.read_message(0))


def _through_streaming_encoder(descriptor, data, tmp_path, **options):
    encoder = tensogram.StreamingEncoder({}, **options)
    encoder.write_object(descriptor, data)
    return bytes(encoder.finish())


def _through_async_streaming_encoder(descriptor, data, tmp_path, **options):
    async def run():
        encoder = await tensogram.AsyncStreamingEncoder.create({}, **options)
        await encoder.write_object(descriptor, data)
        return await encoder.finish()

    return bytes(asyncio.run(run()))


WAYS = {
    "encode": _through_encode,
    "file-append": _through_file_append,
    "streaming-encoder": _through_streaming_encoder,
}
if hasattr(tensogram, "AsyncStreamingEncoder"):
    WAYS["async-streaming-encoder"] = _through_async_streaming_encoder


def _decoded(message):
    [(_, out)] = tensogram.decode(message).objects
    return out


def _stored_bytes(message):
    [(_, out)] = tensogram.decode(message, native_byte_order=False).objects
    return out.tobytes()


# ── NumPy arrays ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("descriptor_order", DESCRIPTOR_ORDERS)
@pytest.mark.parametrize("array_order", ["<", ">"])
@pytest.mark.parametrize("way", WAYS)
def test_array_is_stored_in_the_byte_order_of_the_descriptor(
    way, array_order, descriptor_order, tmp_path
):
    for dtype in MULTI_BYTE_DTYPES:
        values = _values(dtype)
        source = _array_in(values, array_order)
        strided = np.repeat(source, 2, axis=1)[:, ::2]
        assert not strided.flags.c_contiguous
        assert not strided.flags.f_contiguous
        assert strided.dtype == source.dtype
        for data in (source, np.asfortranarray(source), strided):
            message = WAYS[way](_descriptor(values, descriptor_order), data, tmp_path)

            out = _decoded(message)
            assert np.array_equal(out, values), f"{dtype}: {out.tolist()}"
            expected = _array_in(values, NUMPY_ORDER[descriptor_order]).tobytes()
            assert _stored_bytes(message) == expected, dtype
        # The caller's array is left as it was.
        assert np.array_equal(source, values), dtype


@pytest.mark.parametrize("shape", [(), (0,), (0, 3)])
def test_zero_dimensional_and_empty_arrays(shape, tmp_path):
    values = _values("float64", shape)
    for array_order in ("<", ">"):
        data = _array_in(values, array_order)
        out = _decoded(_through_encode(_descriptor(values, "big"), data, tmp_path))
        assert out.shape == shape
        assert np.array_equal(out, values)


@pytest.mark.parametrize("descriptor_order", ["little", "big"])
@pytest.mark.parametrize("array_order", ["<", ">"])
def test_simple_packing_reads_the_values(array_order, descriptor_order, tmp_path):
    values = _values("float64")
    descriptor = _descriptor(
        values, descriptor_order, encoding="simple_packing", sp_bits_per_value=24
    )

    message = _through_encode(descriptor, _array_in(values, array_order), tmp_path)

    np.testing.assert_allclose(_decoded(message), values, rtol=0, atol=1e-5)


@pytest.mark.parametrize(
    "pipeline",
    [
        {"compression": "lz4"},
        {"compression": "zstd", "filter": "shuffle", "shuffle_element_size": 8},
        {"compression": "zfp", "zfp_mode": "fixed_accuracy", "zfp_tolerance": 1e-9},
        {"compression": "sz3", "sz3_error_bound_mode": "abs", "sz3_error_bound": 1e-9},
    ],
    ids=lambda pipeline: pipeline["compression"],
)
@pytest.mark.parametrize("array_order", ["<", ">"])
def test_compressed_big_endian_objects(array_order, pipeline, tmp_path):
    values = _values("float64", (8, 16))
    descriptor = _descriptor(values, "big", **pipeline)

    message = _through_encode(descriptor, _array_in(values, array_order), tmp_path)

    np.testing.assert_allclose(_decoded(message), values, rtol=0, atol=1e-8)


@pytest.mark.parametrize("descriptor_order", ["little", "big"])
@pytest.mark.parametrize("array_order", ["<", ">"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_nan_and_inf_are_found_in_either_order(dtype, array_order, descriptor_order, tmp_path):
    values = _values(dtype)
    values[0, 1] = np.nan
    values[2, 0] = -np.inf
    descriptor = _descriptor(values, descriptor_order)

    message = _through_encode(
        descriptor,
        _array_in(values, array_order),
        tmp_path,
        allow_nan=True,
        allow_inf=True,
    )

    [(_, _, masks)] = tensogram.decode_with_masks(message).objects
    assert np.array_equal(np.ravel(masks["nan"]), np.isnan(values).ravel())
    assert np.array_equal(np.ravel(masks["inf-"]), np.isneginf(values).ravel())
    assert np.array_equal(_decoded(message), values, equal_nan=True)


@pytest.mark.parametrize("array_order", ["<", ">"])
def test_a_value_that_is_a_nan_when_swapped_is_not_taken_for_one(array_order, tmp_path):
    """Read in the wrong order, its bytes are a NaN."""
    values = np.frombuffer(bytes([0x7F, 0xC0, 0x80, 0x3F]), dtype="<f4").astype("float32")
    for descriptor_order in ("little", "big"):
        descriptor = _descriptor(values, descriptor_order)

        message = _through_encode(descriptor, _array_in(values, array_order), tmp_path)

        assert np.array_equal(_decoded(message), values)


@pytest.mark.parametrize("descriptor_order", ["little", "big"])
@pytest.mark.parametrize("array_order", ["<", ">"])
@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_complex_values_through_a_view_of_their_parts(
    dtype, array_order, descriptor_order, tmp_path
):
    values = (_values("float64") * (1 - 2j)).astype(dtype)
    part = np.dtype("float32" if dtype == "complex64" else "float64")
    parts = _array_in(values, array_order).view(part.newbyteorder(array_order))
    descriptor = _descriptor(values, descriptor_order)

    message = _through_encode(descriptor, parts, tmp_path)

    assert np.array_equal(_decoded(message), values)


@pytest.mark.parametrize("array_order", ["<", ">"])
def test_float16_values_through_a_view_of_their_bits(array_order, tmp_path):
    values = _values("float16")
    bits = _array_in(values, array_order).view(np.dtype("uint16").newbyteorder(array_order))

    message = _through_encode(_descriptor(values, "big"), bits, tmp_path)

    assert np.array_equal(_decoded(message), values)


def test_compute_packing_params_reads_either_byte_order():
    values = np.linspace(200.0, 300.0, 101)
    expected = tensogram.compute_packing_params(values, 16, 0)

    for array_order in ("<", ">"):
        data = _array_in(values, array_order)
        assert tensogram.compute_packing_params(data, 16, 0) == expected


@pytest.mark.parametrize("descriptor_order", DESCRIPTOR_ORDERS)
@pytest.mark.parametrize("array_order", ["<", ">"])
@pytest.mark.parametrize(
    ("array_dtype", "dtype"),
    [
        ("int32", "uint8"),
        ("float64", "float32"),
        ("float32", "float64"),
        ("uint64", "complex64"),
        ("uint16", "bitmask"),
    ],
)
def test_array_of_another_width_than_the_descriptor_is_refused(
    array_dtype, dtype, array_order, descriptor_order, tmp_path
):
    """Three ``int32`` values used to be stored as twelve ``uint8`` values."""
    data = _array_in(np.arange(8).astype(array_dtype), array_order)
    widths = {"uint8": 1, "float32": 4, "float64": 8, "complex64": 8}
    shape = [data.nbytes * 8] if dtype == "bitmask" else [data.nbytes // widths[dtype]]
    descriptor = {"type": "ntensor", "shape": shape, "dtype": dtype}
    if descriptor_order is not None:
        descriptor["byte_order"] = descriptor_order

    with pytest.raises(ValueError, match="another width"):
        _through_encode(descriptor, data, tmp_path)


@pytest.mark.parametrize("descriptor_order", ["little", "big"])
@pytest.mark.parametrize("array_dtype", ["uint8", "int8"])
def test_arrays_of_bytes_fit_any_dtype(array_dtype, descriptor_order, tmp_path):
    values = _values("float32")
    raw = _array_in(values, NUMPY_ORDER[descriptor_order]).tobytes()
    data = np.frombuffer(raw, dtype=array_dtype)

    message = _through_encode(_descriptor(values, descriptor_order), data, tmp_path)

    assert _stored_bytes(message) == raw
    assert np.array_equal(_decoded(message), values)


def test_bitmask_is_given_as_bytes(tmp_path):
    data = np.array([0b10110000, 0b01000000], dtype=np.uint8)
    for descriptor_order in ("little", "big"):
        descriptor = {
            "type": "ntensor",
            "shape": [10],
            "dtype": "bitmask",
            "byte_order": descriptor_order,
        }

        message = _through_encode(descriptor, data, tmp_path)

        assert _stored_bytes(message) == data.tobytes()


@pytest.mark.parametrize("descriptor_order", ["little", "big"])
@pytest.mark.parametrize("array_order", ["<", ">"])
def test_bfloat16_values_through_a_view_of_their_bits(array_order, descriptor_order, tmp_path):
    bits = np.array([0x3F80, 0x4000, 0xC040], dtype="uint16")  # 1.0, 2.0, -3.0
    descriptor = {
        "type": "ntensor",
        "shape": [3],
        "dtype": "bfloat16",
        "byte_order": descriptor_order,
    }

    message = _through_encode(descriptor, _array_in(bits, array_order), tmp_path)

    assert _stored_bytes(message) == _array_in(bits, NUMPY_ORDER[descriptor_order]).tobytes()


# ── Bytes are stored as they are ─────────────────────────────────────────────


@pytest.mark.parametrize("wrap", [bytes, bytearray, memoryview, "uint8 array"])
def test_bytes_are_taken_as_the_descriptor_says(wrap, tmp_path):
    values = _values("float32")
    raw = _array_in(values, ">").tobytes()
    data = np.frombuffer(raw, dtype=np.uint8) if wrap == "uint8 array" else wrap(raw)

    message = _through_encode(_descriptor(values, "big"), data, tmp_path)

    assert _stored_bytes(message) == raw
    assert np.array_equal(_decoded(message), values)


# ── Buffers of wider elements are not bytes ──────────────────────────────────

WIDE_BUFFERS = {
    "memoryview-of-array.array": memoryview(array.array("i", [1, 2, 3])),
    "array.array": array.array("i", [1, 2, 3]),
    "memoryview-of-numpy": memoryview(np.arange(3, dtype="uint16")),
}


def _pre_encode(data, descriptor):
    return tensogram.encode_pre_encoded({}, [(descriptor, data)])


def _write_pre_encoded(data, descriptor):
    tensogram.StreamingEncoder({}).write_object_pre_encoded(descriptor, data)


def _encode(data, descriptor):
    return tensogram.encode({}, [(descriptor, data)])


def _write(data, descriptor):
    tensogram.StreamingEncoder({}).write_object(descriptor, data)


@pytest.mark.parametrize("call", [_encode, _write, _pre_encode, _write_pre_encoded])
@pytest.mark.parametrize("data", WIDE_BUFFERS.values(), ids=WIDE_BUFFERS.keys())
def test_buffer_of_wide_elements_is_not_read_as_one_byte_each(data, call):
    """Three elements of 4 or 2 bytes used to pass as three ``uint8`` values."""
    descriptor = {"type": "ntensor", "shape": [3], "dtype": "uint8"}

    with pytest.raises(ValueError, match="-byte elements"):
        call(data, descriptor)


@pytest.mark.parametrize("call", [_encode, _pre_encode])
def test_buffer_of_bytes_is_taken(call):
    descriptor = {"type": "ntensor", "shape": [3], "dtype": "uint8"}
    for data in (memoryview(b"abc"), array.array("B", b"abc")):
        assert _decoded(bytes(call(data, descriptor))).tobytes() == b"abc"
