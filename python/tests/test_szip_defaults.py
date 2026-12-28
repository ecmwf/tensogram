# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""``szip_rsi``, ``szip_block_size`` and ``szip_flags`` have defaults for encoding.

The values used are written into the object, so reading, and writing bytes
that are already encoded, still need all three.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tensogram

DEFAULTS = {"szip_rsi": 128, "szip_block_size": 16, "szip_flags": 8}
# One setting at a time: the other two take their defaults.
GIVEN = [{}, {"szip_rsi": 64}, {"szip_block_size": 32}, {"szip_flags": 8 | 64}]

VALUES = (250.0 + 23.0 * np.sin(np.arange(5000) * 0.01)).astype(np.float32)


def _descriptor(**extra) -> dict:
    return {
        "type": "ntensor",
        "shape": list(VALUES.shape),
        "dtype": "float32",
        "compression": "szip",
        **extra,
    }


def _packed(**extra) -> dict:
    return _descriptor(encoding="simple_packing", **extra)


DESCRIPTORS = [
    _descriptor(),
    _packed(sp_bits_per_value=16),
    _packed(sp_bits_per_value=12),
]


def _uncompressed(descriptor: dict) -> np.ndarray:
    """The values of ``descriptor`` as they come back without compression."""
    message = tensogram.encode({}, [({**descriptor, "compression": "none"}, VALUES)])
    [(_, values)] = tensogram.decode(message).objects
    return values


def _check(message: bytes, descriptor: dict, given: dict) -> None:
    [(stored, values)] = tensogram.decode(message).objects
    assert {key: stored.params[key] for key in DEFAULTS} == {**DEFAULTS, **given}
    np.testing.assert_array_equal(values, _uncompressed(descriptor))


@pytest.mark.parametrize("given", GIVEN)
@pytest.mark.parametrize("descriptor", DESCRIPTORS)
def test_encode(descriptor, given):
    message = tensogram.encode({}, [({**descriptor, **given}, VALUES)])
    _check(message, descriptor, given)


@pytest.mark.parametrize("given", GIVEN)
@pytest.mark.parametrize("descriptor", DESCRIPTORS)
def test_streaming_encoder(descriptor, given):
    encoder = tensogram.StreamingEncoder({})
    encoder.write_object({**descriptor, **given}, VALUES)
    _check(encoder.finish(), descriptor, given)


@pytest.mark.asyncio
@pytest.mark.parametrize("given", GIVEN)
@pytest.mark.parametrize("descriptor", DESCRIPTORS)
async def test_async_streaming_encoder(descriptor, given):
    encoder = await tensogram.AsyncStreamingEncoder.create({})
    await encoder.write_object({**descriptor, **given}, VALUES)
    _check(await encoder.finish(), descriptor, given)


def test_file_append(tmp_path: Path):
    path = tmp_path / "szip.tgm"
    with tensogram.TensogramFile.create(str(path)) as file:
        file.append({}, [(_descriptor(), VALUES)])
        _check(file.read_message(0), _descriptor(), {})


@pytest.mark.parametrize("missing", DEFAULTS)
def test_pre_encoded_bytes_need_the_three_settings(missing):
    settings = {key: value for key, value in DEFAULTS.items() if key != missing}
    descriptor = _descriptor(**settings)
    with pytest.raises(ValueError, match=missing):
        tensogram.encode_pre_encoded({}, [(descriptor, VALUES.tobytes())])
    with pytest.raises(ValueError, match=missing):
        tensogram.StreamingEncoder({}).write_object_pre_encoded(descriptor, VALUES.tobytes())


@pytest.mark.parametrize("missing", DEFAULTS)
def test_reading_needs_the_three_settings(missing):
    message = tensogram.encode({}, [(_descriptor(), VALUES)])
    # The object holds the key under another name of the same length.
    key = missing.encode()
    assert message.count(key) == 1
    renamed = message.replace(key, key[:-1] + b"_")
    with pytest.raises(ValueError, match=missing):
        tensogram.decode(renamed)
    with pytest.raises(ValueError, match=missing):
        tensogram.decode_range(renamed, 0, [(0, 1)])


@pytest.mark.asyncio
async def test_a_missing_number_of_bits_says_what_to_add():
    expected = "add sp_bits_per_value to the descriptor"
    with pytest.raises(ValueError, match=expected):
        tensogram.encode({}, [(_packed(), VALUES)])
    with pytest.raises(ValueError, match=expected):
        tensogram.StreamingEncoder({}).write_object(_packed(), VALUES)
    encoder = await tensogram.AsyncStreamingEncoder.create({})
    with pytest.raises(ValueError, match=expected):
        await encoder.write_object(_packed(), VALUES)
