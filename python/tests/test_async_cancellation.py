# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""Cancelling a running asynchronous write or read.

Cancellation stops the wait, not work that has started: no operation deadlocks
and the encoder or file stays usable.  ``docs/src/guide/python-api.md``
describes what each one leaves behind.
"""

# pyright: basic, reportAttributeAccessIssue=false, reportMissingTypeStubs=false

from __future__ import annotations

import asyncio

import numpy as np
import pytest
import tensogram

# Large and hard to compress, so that the operation is still running when it is
# cancelled.
_N = 4_000_000
_BIG = np.random.default_rng(0).standard_normal(_N)
_BIG_DESCRIPTOR = {
    "type": "ntensor",
    "shape": [_N],
    "dtype": "float64",
    "compression": "zstd",
}
_SMALL = np.arange(4, dtype=np.float32)
_SMALL_DESCRIPTOR = {"type": "ntensor", "shape": [4], "dtype": "float32"}
_DEADLOCK = 60


async def _until_busy(encoder, running) -> None:
    """Wait until *running* holds the encoder."""
    while True:
        assert not running.done(), "the write ended before it could be cancelled"
        try:
            encoder.object_count()
        except RuntimeError:
            return
        await asyncio.sleep(0)


async def _cancel(*futures) -> None:
    for future in futures:
        assert future.cancel(), "the operation had already ended"
    for future in futures:
        with pytest.raises(asyncio.CancelledError):
            await future


@pytest.mark.asyncio
async def test_cancelled_write_completes_and_a_waiting_one_writes_nothing() -> None:
    enc = await tensogram.AsyncStreamingEncoder.create({})
    running = enc.write_object(_BIG_DESCRIPTOR, _BIG)
    await _until_busy(enc, running)
    waiting = enc.write_object(_SMALL_DESCRIPTOR, _SMALL)
    await asyncio.sleep(0.01)
    with pytest.raises(RuntimeError, match="busy"):
        enc.object_count()
    await _cancel(running, waiting)

    later = enc.write_object(_SMALL_DESCRIPTOR, _SMALL + 1)
    await asyncio.wait_for(later, _DEADLOCK)
    assert enc.object_count() == 2
    message = await asyncio.wait_for(enc.finish(), _DEADLOCK)

    objects = tensogram.decode(message, verify_hash=True).objects
    assert len(objects) == 2
    np.testing.assert_array_equal(objects[0][1], _BIG)
    np.testing.assert_array_equal(objects[1][1], _SMALL + 1)


@pytest.mark.asyncio
async def test_cancelled_finish_leaves_the_encoder_finished() -> None:
    enc = await tensogram.AsyncStreamingEncoder.create({})
    await enc.write_object(_SMALL_DESCRIPTOR, _SMALL)
    finishing = enc.finish()
    # Cancelled before the event loop has run again, so it cannot have ended.
    await _cancel(finishing)

    with pytest.raises(RuntimeError, match="finished"):
        await asyncio.wait_for(enc.write_object(_SMALL_DESCRIPTOR, _SMALL), _DEADLOCK)


@pytest.mark.asyncio
async def test_cancelled_read_leaves_the_file_usable(tmp_path) -> None:
    path = str(tmp_path / "big.tgm")
    with tensogram.TensogramFile.create(path) as f:
        f.append({}, [(_BIG_DESCRIPTOR, _BIG)])
    file = await tensogram.AsyncTensogramFile.open(path)

    reading = file.decode_message(0)
    await asyncio.sleep(0.005)
    await _cancel(reading)

    first, second = await asyncio.wait_for(
        asyncio.gather(file.decode_message(0), file.decode_message(0)), _DEADLOCK
    )
    np.testing.assert_array_equal(first.objects[0][1], _BIG)
    np.testing.assert_array_equal(second.objects[0][1], _BIG)
    assert await file.message_count() == 1
