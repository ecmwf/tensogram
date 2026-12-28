# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""``DataObjectDescriptor.hash`` is the stored hash on every read path."""

from __future__ import annotations

import numpy as np
import pytest
import tensogram

# A small object, and one whose frame is too large to be fetched whole from a
# remote source when only its descriptor is read.
_ARRAYS = [np.arange(4, dtype=np.float32), np.arange(40_000, dtype=np.float32)]


def _message(hashed: bool) -> bytes:
    objects = [
        ({"type": "ntensor", "shape": list(a.shape), "dtype": "float32"}, a) for a in _ARRAYS
    ]
    return bytes(tensogram.encode({}, objects, hash="xxh3" if hashed else None))


def _expected(message: bytes, hashed: bool) -> list:
    if not hashed:
        return [None, None]
    digests = tensogram.object_inline_hashes(message)
    assert all(digests)
    return [{"type": "xxh3", "value": digest} for digest in digests]


@pytest.mark.parametrize("hashed", [True, False])
def test_from_a_buffer(hashed: bool) -> None:
    msg = _message(hashed)
    expected = _expected(msg, hashed)

    assert [d.hash for d, _ in tensogram.decode(msg).objects] == expected
    assert [o[0].hash for o in tensogram.decode_with_masks(msg).objects] == expected
    assert [d.hash for d in tensogram.decode_descriptors(msg)[1]] == expected
    assert [tensogram.decode_object(msg, i)[1].hash for i in range(2)] == expected
    assert [d.hash for d, _ in tensogram.objects(msg)] == expected
    assert [d.hash for d in tensogram.objects_metadata(msg)] == expected
    for message in tensogram.iter_messages(msg + msg):
        assert [d.hash for d, _ in message.objects] == expected


def _check_file(file, expected: list) -> None:
    assert [d.hash for d in file.file_decode_descriptors(0)["descriptors"]] == expected
    assert [file.file_decode_object(0, i)["descriptor"].hash for i in range(2)] == expected
    assert [d.hash for d, _ in file.decode_message(0).objects] == expected
    assert [d.hash for d, _ in file[0].objects] == expected


@pytest.mark.parametrize("hashed", [True, False])
def test_from_a_local_file(tmp_path, hashed: bool) -> None:
    msg = _message(hashed)
    path = tmp_path / "hash.tgm"
    path.write_bytes(msg)
    expected = _expected(msg, hashed)

    with tensogram.TensogramFile.open(str(path)) as file:
        _check_file(file, expected)
        for message in file:
            assert [d.hash for d, _ in message.objects] == expected


@pytest.mark.parametrize("hashed", [True, False])
def test_from_a_remote_file(serve_tgm_bytes, hashed: bool) -> None:
    msg = _message(hashed)
    expected = _expected(msg, hashed)

    with tensogram.TensogramFile.open_remote(serve_tgm_bytes(msg), {}) as file:
        _check_file(file, expected)
        batch = file.file_decode_object_batch([0], 1)
        assert [r["descriptor"].hash for r in batch] == expected[1:]


@pytest.mark.asyncio
@pytest.mark.parametrize("remote", [False, True])
async def test_from_an_async_file(tmp_path, serve_tgm_bytes, remote: bool) -> None:
    msg = _message(hashed=True)
    expected = _expected(msg, hashed=True)
    path = tmp_path / "hash.tgm"
    path.write_bytes(msg)
    source = serve_tgm_bytes(msg) if remote else str(path)
    file = await tensogram.AsyncTensogramFile.open(source)

    descriptors = (await file.file_decode_descriptors(0))["descriptors"]
    assert [d.hash for d in descriptors] == expected
    one = await file.file_decode_object(0, 1)
    assert one["descriptor"].hash == expected[1]
    assert [d.hash for d, _ in (await file.decode_message(0)).objects] == expected
    if remote:
        batch = await file.file_decode_object_batch([0], 1)
        assert [r["descriptor"].hash for r in batch] == expected[1:]
    else:
        await file.message_count()
        async for message in file:
            assert [d.hash for d, _ in message.objects] == expected
