# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""``simple_packing`` with szip at a bit count that does not fill whole bytes.

12 bits are stored as the encoding ``simple_packing_aligned``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tensogram

SHAPE = (6, 40)
BITS = 12
STORED = "simple_packing_aligned"
DTYPES = [np.float32, np.float64]
# Intervals of 64 values: three whole ones and a short one of 48.
RANGES = [(0, 3), (60, 10), (10, 150), (232, 8)]


def _field(dtype: type) -> np.ndarray:
    index = np.arange(SHAPE[0] * SHAPE[1])
    return (273.15 + 20.0 * np.sin(index / 7.0)).astype(dtype).reshape(SHAPE)


def _descriptor(dtype: type, bits: int = BITS, **extra) -> dict:
    return {
        "type": "ntensor",
        "shape": list(SHAPE),
        "dtype": np.dtype(dtype).name,
        "encoding": "simple_packing",
        "compression": "szip",
        "szip_rsi": 4,
        "szip_block_size": 16,
        "szip_flags": 8,
        "sp_bits_per_value": bits,
        **extra,
    }


def _bound(dtype: type) -> float:
    """Half a packing step plus the rounding to float32."""
    values = _field(dtype).ravel().astype(np.float64)
    params = tensogram.compute_packing_params(values, BITS, 0)
    return 2.0 ** params["sp_binary_scale_factor"] / 2.0 + 2.0**-16


def _expect(decoded: np.ndarray, expected: np.ndarray) -> None:
    assert decoded.dtype == expected.dtype
    assert decoded.shape == expected.shape
    np.testing.assert_allclose(decoded, expected, rtol=0, atol=_bound(expected.dtype.type))


def _expect_stored(desc, dtype: type) -> None:
    assert desc.encoding == STORED
    assert desc.compression == "szip"
    assert desc.dtype == np.dtype(dtype).name
    assert desc.shape == list(SHAPE)
    assert desc.params["sp_bits_per_value"] == BITS


@pytest.mark.parametrize("dtype", DTYPES)
def test_values_and_parts_come_back(dtype):
    message = tensogram.encode({}, [(_descriptor(dtype), _field(dtype))])

    [(desc, out)] = tensogram.decode(message).objects
    _expect_stored(desc, dtype)
    _expect(out, _field(dtype))

    _, desc, out = tensogram.decode_object(message, 0)
    _expect(out, _field(dtype))

    [(_, out)] = tensogram.objects(message)
    _expect(out, _field(dtype))

    flat = _field(dtype).ravel()
    parts = tensogram.decode_range(message, 0, RANGES)
    for part, (offset, count) in zip(parts, RANGES, strict=True):
        _expect(part, flat[offset : offset + count])


@pytest.mark.parametrize("dtype", DTYPES)
def test_streaming_and_file_reads(dtype, tmp_path: Path):
    encoder = tensogram.StreamingEncoder({})
    encoder.write_object(_descriptor(dtype), _field(dtype))
    [(desc, out)] = tensogram.decode(encoder.finish()).objects
    _expect_stored(desc, dtype)
    _expect(out, _field(dtype))

    path = str(tmp_path / "szip12.tgm")
    with tensogram.TensogramFile.create(path) as file:
        file.append({}, [(_descriptor(dtype), _field(dtype))])
    with tensogram.TensogramFile.open(path) as file:
        [(desc, out)] = file.decode_message(0).objects
        _expect_stored(desc, dtype)
        _expect(out, _field(dtype))
        part = file.file_decode_range(0, 0, [(60, 10)], join=True)
        _expect(part, _field(dtype).ravel()[60:70])


def test_whole_bytes_keep_the_name():
    message = tensogram.encode({}, [(_descriptor(np.float64, bits=16), _field(np.float64))])

    [(desc, _)] = tensogram.decode(message).objects

    assert desc.encoding == "simple_packing"


@pytest.mark.parametrize("dtype", DTYPES)
def test_what_szip_cannot_take_is_refused(dtype):
    with pytest.raises(ValueError, match="values of 40 bits"):
        tensogram.encode({}, [(_descriptor(dtype, bits=40), _field(dtype))])
    shuffled = _descriptor(dtype, filter="shuffle", shuffle_element_size=2)
    with pytest.raises(ValueError, match="values of 12 bits"):
        tensogram.encode({}, [(shuffled, _field(dtype))])
