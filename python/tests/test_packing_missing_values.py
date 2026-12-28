# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""``allow_nan`` and ``allow_inf`` work with ``simple_packing`` parameters that
the encoder computes: it computes them from the other values.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tensogram

KEYS = ["sp_reference_value", "sp_binary_scale_factor", "sp_decimal_scale_factor"]
OPTIONS = {"allow_nan": True, "allow_inf": True}

VALUES = 250.0 + 50.0 * (np.arange(1000) * 7919 % 2003) / 2002.0
VALUES[::7] = np.nan
VALUES[2] = np.inf
VALUES[3] = -np.inf
VALID = VALUES[np.isfinite(VALUES)]


def _descriptor(values: np.ndarray) -> dict:
    return {
        "type": "ntensor",
        "shape": list(values.shape),
        "dtype": values.dtype.name,
        "encoding": "simple_packing",
        "compression": "szip",
        "sp_bits_per_value": 16,
    }


def _check(message: bytes, values: np.ndarray) -> None:
    """``message`` holds what writing only the finite ``values`` gives, and NaN
    and ±Inf where ``values`` has them."""
    valid = values[np.isfinite(values)]
    alone = tensogram.encode({}, [(_descriptor(valid), valid)])
    [(expected_desc, expected)] = tensogram.decode(alone).objects
    [(desc, decoded)] = tensogram.decode(message).objects
    assert [desc.params[key] for key in KEYS] == [expected_desc.params[key] for key in KEYS]
    finite = np.isfinite(values)
    np.testing.assert_array_equal(decoded[finite], expected)
    np.testing.assert_array_equal(decoded[~finite], values[~finite])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_encode_and_streaming_encoder(dtype, tmp_path: Path):
    values = VALUES.astype(dtype)

    _check(tensogram.encode({}, [(_descriptor(values), values)], **OPTIONS), values)

    encoder = tensogram.StreamingEncoder({}, **OPTIONS)
    encoder.write_object(_descriptor(values), values)
    _check(encoder.finish(), values)

    path = tmp_path / "gaps.tgm"
    with tensogram.TensogramFile.create(str(path)) as file:
        file.append({}, [(_descriptor(values), values)], **OPTIONS)
        _check(file.read_message(0), values)


@pytest.mark.asyncio
async def test_async_streaming_encoder():
    encoder = await tensogram.AsyncStreamingEncoder.create({}, **OPTIONS)
    await encoder.write_object(_descriptor(VALUES), VALUES)
    _check(await encoder.finish(), VALUES)


def test_a_masked_array():
    """What lies below the mask plays no part."""
    mask = ~np.isfinite(VALUES)
    data = np.ma.array(np.where(mask, 9.969e36, VALUES), mask=mask)

    message = tensogram.encode({}, [(_descriptor(VALUES), data)], allow_nan=True)

    _check(message, np.ma.filled(data, np.nan))


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_no_valid_value(value):
    values = np.full(100, value)

    message = tensogram.encode({}, [(_descriptor(values), values)], **OPTIONS)

    [(desc, decoded)] = tensogram.decode(message).objects
    assert desc.params["sp_reference_value"] == 0.0
    np.testing.assert_array_equal(decoded, values)


def test_without_the_option_the_error_names_the_element():
    with pytest.raises(ValueError, match="NaN at element 0"):
        tensogram.encode({}, [(_descriptor(VALUES), VALUES)])
    with pytest.raises(ValueError, match=r"\+Inf at element 2"):
        tensogram.encode({}, [(_descriptor(VALUES), VALUES)], allow_nan=True)


def test_compute_packing_params_still_refuses_nan():
    with pytest.raises(ValueError, match="NaN value encountered at index 0"):
        tensogram.compute_packing_params(VALUES, 16, 0)
