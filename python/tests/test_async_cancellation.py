# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""Cancelling an asynchronous write or read.

Cancellation stops the wait.  It may or may not stop the operation: one that is
running goes on, and one that waits for the encoder may still get its turn
after Python has cancelled it.  What holds either way is that no operation
deadlocks, the encoder never holds part of an object, and the file stays
usable.  ``docs/src/guide/python-api.md`` says the same to users.

Nothing here depends on how fast the machine is: every test accepts each
outcome that cancellation allows.
"""

# pyright: basic, reportAttributeAccessIssue=false, reportMissingTypeStubs=false

from __future__ import annotations

import asyncio
import contextlib

import numpy as np
import pytest
import tensogram

# Large and hard to compress, so that the operation is usually still running
# when it is cancelled.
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


async def _until_busy_or_done(encoder, running) -> None:
    """Wait until *running* holds the encoder, or has already ended."""
    while not running.done():
        try:
            encoder.object_count()
        except RuntimeError:
            return
        await asyncio.sleep(0)


async def _cancel(future) -> None:
    """Cancel *future*, which may have ended already."""
    future.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await future


def _holds(message: bytes, expected: list) -> bool:
    """Whether the objects of *message* are exactly *expected*, in order."""
    objects = tensogram.decode(message, verify_hash=True).objects
    return len(objects) == len(expected) and all(
        np.array_equal(data, array) for (_, data), array in zip(objects, expected)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled", ["running", "waiting"])
async def test_a_cancelled_write_leaves_a_whole_message(cancelled) -> None:
    enc = await tensogram.AsyncStreamingEncoder.create({})
    await enc.write_object(_SMALL_DESCRIPTOR, _SMALL)
    running = enc.write_object(_BIG_DESCRIPTOR, _BIG)
    await _until_busy_or_done(enc, running)
    waiting = enc.write_object(_SMALL_DESCRIPTOR, _SMALL + 1)

    dropped, kept = (running, waiting) if cancelled == "running" else (waiting, running)
    await _cancel(dropped)
    await asyncio.wait_for(kept, _DEADLOCK)
    await asyncio.wait_for(enc.write_object(_SMALL_DESCRIPTOR, _SMALL + 2), _DEADLOCK)
    message = await asyncio.wait_for(enc.finish(), _DEADLOCK)

    everything = [_SMALL, _BIG, _SMALL + 1, _SMALL + 2]
    without = list(everything)
    del without[1 if cancelled == "running" else 2]
    assert _holds(message, everything) or _holds(message, without)
    # A streamed message without preceders has a flag warning of its own.
    issues = tensogram.validate(message)["issues"]
    assert [issue for issue in issues if issue["severity"] == "error"] == []


@pytest.mark.asyncio
async def test_finish_can_be_called_again_after_a_cancelled_one() -> None:
    enc = await tensogram.AsyncStreamingEncoder.create({})
    await enc.write_object(_SMALL_DESCRIPTOR, _SMALL)
    await _cancel(enc.finish())

    (again,) = await asyncio.wait_for(
        asyncio.gather(enc.finish(), return_exceptions=True), _DEADLOCK
    )
    if isinstance(again, RuntimeError):
        # The cancelled call finished the encoder: the message is lost.
        assert "finished" in str(again)
    else:
        assert _holds(again, [_SMALL])


@pytest.mark.asyncio
async def test_a_cancelled_read_leaves_the_file_usable(tmp_path) -> None:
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


def test_the_class_documents_it() -> None:
    assert "**Cancellation.**" in (tensogram.AsyncStreamingEncoder.__doc__ or "")
