# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""A NumPy array is stored in the order of its shape, whatever its memory layout."""

from __future__ import annotations

import asyncio
import tracemalloc

import numpy as np
import pytest
import tensogram

DTYPES = [
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "int8",
    "int16",
    "int32",
    "int64",
    "float32",
    "float64",
]
SHAPES = [(12,), (3, 4), (2, 3, 4), (2, 3, 4, 5)]


# ── Layouts ──────────────────────────────────────────────────────────────────
#
# Each function returns an array equal to ``a`` with another memory layout.


def _fortran(a):
    return np.asfortranarray(a)


def _swapped_axes(a):
    return np.ascontiguousarray(a.swapaxes(0, -1)).swapaxes(0, -1)


def _permuted_axes(a):
    """Contiguous in neither order from three dimensions on."""
    order = (*range(1, a.ndim), 0)
    return np.ascontiguousarray(a.transpose(order)).transpose(np.argsort(order))


def _strided_last(a):
    return np.repeat(a, 2, axis=-1)[..., ::2]


def _strided_first(a):
    return np.repeat(a, 2, axis=0)[::2]


def _reversed(a):
    return np.flip(np.flip(a).copy())


def _offset_slice(a):
    wide = np.zeros((*a.shape[:-1], a.shape[-1] + 1), dtype=a.dtype)
    wide[..., 1:] = a
    return wide[..., 1:]


def _misaligned(a):
    """One byte off the alignment of the dtype (no effect on 1-byte dtypes)."""
    buffer = bytearray(a.nbytes + 1)
    out = np.frombuffer(buffer, dtype=a.dtype, offset=1).reshape(a.shape)
    out[...] = a
    return out


def _read_only_fortran(a):
    out = np.asfortranarray(a).copy(order="F")
    out.flags.writeable = False
    return out


def _read_only(a):
    out = a.copy()
    out.flags.writeable = False
    return out


LAYOUTS = {
    "c": np.ascontiguousarray,
    "fortran": _fortran,
    "swapped-axes": _swapped_axes,
    "permuted-axes": _permuted_axes,
    "strided-last-axis": _strided_last,
    "strided-first-axis": _strided_first,
    "reversed": _reversed,
    "offset-slice": _offset_slice,
    "misaligned": _misaligned,
    "read-only": _read_only,
    "read-only-fortran": _read_only_fortran,
}


# ── Ways in ──────────────────────────────────────────────────────────────────


def _descriptor(array, **extra):
    return {
        "type": "ntensor",
        "shape": list(array.shape),
        "dtype": array.dtype.name,
        **extra,
    }


def _decoded(message):
    [(_, out)] = tensogram.decode(message).objects
    return out


def _through_encode(array, tmp_path):
    return _decoded(tensogram.encode({}, [(_descriptor(array), array)]))


def _through_file_append(array, tmp_path):
    path = str(tmp_path / "appended.tgm")
    with tensogram.TensogramFile.create(path) as file:
        file.append({}, [(_descriptor(array), array)])
        [(_, out)] = file.decode_message(0).objects
    return out


def _through_streaming_encoder(array, tmp_path):
    encoder = tensogram.StreamingEncoder({})
    encoder.write_object(_descriptor(array), array)
    return _decoded(encoder.finish())


def _through_async_streaming_encoder(array, tmp_path):
    async def run():
        encoder = await tensogram.AsyncStreamingEncoder.create({})
        await encoder.write_object(_descriptor(array), array)
        return await encoder.finish()

    return _decoded(asyncio.run(run()))


WAYS = {
    "encode": _through_encode,
    "file-append": _through_file_append,
    "streaming-encoder": _through_streaming_encoder,
}
if hasattr(tensogram, "AsyncStreamingEncoder"):
    WAYS["async-streaming-encoder"] = _through_async_streaming_encoder


def _values(shape, dtype):
    """Distinct values, so that any reordering shows."""
    return (np.arange(np.prod(shape)) + 1).reshape(shape).astype(dtype)


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_array_is_stored_in_the_order_of_its_shape(way, layout, tmp_path):
    for dtype in DTYPES:
        for shape in SHAPES:
            expected = _values(shape, dtype)
            array = LAYOUTS[layout](expected)
            np.testing.assert_array_equal(array, expected)

            out = WAYS[way](array, tmp_path)

            what = f"{dtype} {shape}"
            assert out.dtype == expected.dtype, what
            assert out.shape == expected.shape, what
            assert np.array_equal(out, expected), f"{what}: {out.tolist()}"


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("shape", [(), (0,), (0, 3), (3, 0, 2), (1, 5), (5, 1), (1, 5, 1)])
def test_zero_dimensional_empty_and_single_row_or_column(way, shape, tmp_path):
    for dtype in ("uint8", "int32", "float64"):
        expected = _values(shape, dtype)
        for array in (expected, np.asfortranarray(expected).reshape(shape, order="A")):
            out = WAYS[way](array, tmp_path)
            assert out.shape == shape
            assert np.array_equal(out, expected)


def test_single_row_and_column_views_of_a_fortran_array(tmp_path):
    matrix = np.asfortranarray(_values((4, 5), "float32"))
    for view in (matrix[1:2], matrix[:, 2:3], matrix[1], matrix[:, 2], matrix[1:, 1:]):
        assert np.array_equal(_through_encode(view, tmp_path), view.copy(order="C"))


def test_objects_of_one_message_with_different_layouts():
    first = _values((3, 4), "int16")
    second = _values((2, 3, 4), "float64")
    pairs = [
        (_descriptor(first), np.asfortranarray(first)),
        (_descriptor(second), _strided_last(second)),
    ]

    objects = tensogram.decode(tensogram.encode({}, pairs)).objects

    assert np.array_equal(objects[0][1], first)
    assert np.array_equal(objects[1][1], second)


@pytest.mark.parametrize("layout", ["fortran", "strided-last-axis", "reversed", "misaligned"])
def test_nan_and_inf_masks_are_in_the_order_of_the_shape(layout):
    for dtype in ("float32", "float64"):
        expected = _values((3, 4), dtype)
        expected[0, 1] = np.nan
        expected[2, 0] = np.inf
        array = LAYOUTS[layout](expected)

        message = tensogram.encode(
            {}, [(_descriptor(array), array)], allow_nan=True, allow_inf=True
        )

        [(_, _, masks)] = tensogram.decode_with_masks(message).objects
        assert np.array_equal(np.ravel(masks["nan"]), np.isnan(expected).ravel())
        assert np.array_equal(np.ravel(masks["inf+"]), np.isposinf(expected).ravel())
        assert np.array_equal(_decoded(message), expected, equal_nan=True)


def test_simple_packing_of_a_fortran_array():
    expected = _values((3, 4), "float64")
    descriptor = _descriptor(expected, encoding="simple_packing", sp_bits_per_value=24)

    out = _decoded(tensogram.encode({}, [(descriptor, np.asfortranarray(expected))]))

    np.testing.assert_allclose(out, expected, rtol=0, atol=1e-5)


@pytest.mark.parametrize("layout", ["strided-last-axis", "reversed", "offset-slice", "misaligned"])
def test_compute_packing_params_reads_any_layout(layout):
    values = np.linspace(200.0, 300.0, 101)[::-1].copy()
    array = LAYOUTS[layout](values)

    assert tensogram.compute_packing_params(array, 16, 0) == (
        tensogram.compute_packing_params(values, 16, 0)
    )


# ── Byte order ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("dtype", ["uint16", "int32", "int64", "float32", "float64"])
@pytest.mark.parametrize("way", WAYS)
def test_byte_swapped_arrays_are_refused_with_their_reason(way, dtype, tmp_path):
    native = _values((3, 4), dtype)
    swapped = native.astype(native.dtype.newbyteorder("S"))
    for array in (swapped, np.asfortranarray(swapped), swapped[0]):
        with pytest.raises(ValueError, match="native byte order"):
            WAYS[way](array, tmp_path)


def test_byte_swapped_array_is_not_read_as_byte_values():
    """It used to be taken element by element, one byte each, as ``uint8``."""
    swapped = np.arange(3, dtype=np.dtype("int32").newbyteorder("S"))
    with pytest.raises(ValueError, match="native byte order"):
        tensogram.encode({}, [({"type": "ntensor", "shape": [3], "dtype": "uint8"}, swapped)])


def test_compute_packing_params_refuses_a_byte_swapped_array():
    swapped = np.arange(3.0).astype(np.dtype("float64").newbyteorder("S"))
    with pytest.raises(ValueError, match="native byte order"):
        tensogram.compute_packing_params(swapped, 16, 0)


# ── Pre-encoded payloads are bytes ───────────────────────────────────────────


def _pre_encode(data, descriptor):
    return tensogram.encode_pre_encoded({}, [(descriptor, data)])


def _pre_stream(data, descriptor):
    encoder = tensogram.StreamingEncoder({})
    encoder.write_object_pre_encoded(descriptor, data)
    return encoder.finish()


def _pre_async_stream(data, descriptor):
    async def run():
        encoder = await tensogram.AsyncStreamingEncoder.create({})
        await encoder.write_object_pre_encoded(descriptor, data)
        return await encoder.finish()

    return asyncio.run(run())


PRE_ENCODED_WAYS = {"encode_pre_encoded": _pre_encode, "streaming": _pre_stream}
if hasattr(tensogram, "AsyncStreamingEncoder"):
    PRE_ENCODED_WAYS["async-streaming"] = _pre_async_stream


@pytest.mark.parametrize("way", PRE_ENCODED_WAYS)
def test_pre_encoded_takes_a_1d_uint8_array_as_its_bytes_in_order(way):
    expected = _values((12,), "uint8")
    descriptor = _descriptor(expected)
    for layout in ("c", "strided-last-axis", "reversed", "read-only"):
        out = _decoded(PRE_ENCODED_WAYS[way](LAYOUTS[layout](expected), descriptor))
        assert np.array_equal(out, expected), layout


@pytest.mark.parametrize("way", PRE_ENCODED_WAYS)
@pytest.mark.parametrize(
    "array",
    [
        np.arange(3, dtype=np.int32),
        np.arange(3, dtype=np.float32),
        np.asfortranarray(np.arange(6, dtype=np.uint8).reshape(2, 3)),
        np.arange(6, dtype=np.uint8).reshape(2, 3),
    ],
    ids=["int32", "float32", "uint8-2d-fortran", "uint8-2d"],
)
def test_pre_encoded_refuses_other_arrays(way, array):
    """An ``int32`` array used to be taken as one byte per element."""
    descriptor = {"type": "ntensor", "shape": [array.size], "dtype": "uint8"}
    with pytest.raises(ValueError, match="requires bytes data"):
        PRE_ENCODED_WAYS[way](array, descriptor)


# ── No copy of a C-contiguous array ──────────────────────────────────────────


def _numpy_bytes_allocated_by(array):
    """Peak of the memory Python traces while the array is written.

    NumPy reports its buffers to ``tracemalloc``; the encoder's own memory is
    not traced, so what shows is a copy that NumPy made of ``array``.
    """
    encoder = tensogram.StreamingEncoder({})
    descriptor = _descriptor(array)
    was_tracing = tracemalloc.is_tracing()  # a session of the caller is left running
    if not was_tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        before = tracemalloc.get_traced_memory()[0]
        encoder.write_object(descriptor, array)
        return tracemalloc.get_traced_memory()[1] - before
    finally:
        if not was_tracing:
            tracemalloc.stop()


def test_c_contiguous_array_is_not_copied():
    array = np.zeros((128, 1024), dtype=np.float64)  # 1 MiB

    assert _numpy_bytes_allocated_by(array) < array.nbytes // 4
    assert _numpy_bytes_allocated_by(np.asfortranarray(array)) >= array.nbytes
