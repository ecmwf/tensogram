# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""A program that used the asynchronous functions ends cleanly.

A Rust thread hands each result to the event loop with ``call_soon_threadsafe``.
The loop can act on it, and the program end, before that call has returned.
CPython before 3.14 ends a thread that asks for the GIL of a finalising
interpreter, which aborts the process when the thread is inside Rust frames.

In a real program that race is rare, so the programs here make it certain.
Their event loop holds the thread inside the call, after the loop was woken,
until the interpreter finalises or ``HOLD`` seconds have passed.  The
``__del__`` of an object of the program announces the finalisation and then
sleeps, which lets the held thread run into it.

Every program runs in a process of its own: its exit code is what is tested.
"""

from __future__ import annotations

import socket
import subprocess
import sys

import numpy as np
import pytest
import tensogram

PRELUDE = """
import asyncio
import sys
import threading
import time

HOLD = 1.0
finalising = threading.Event()


def hold():
    finalising.wait(HOLD)


class HoldingLoop(asyncio.SelectorEventLoop):
    def call_soon_threadsafe(self, callback, *args, context=None):
        handle = super().call_soon_threadsafe(callback, *args, context=context)
        if threading.current_thread() is not threading.main_thread():
            hold()
        return handle


class Finaliser:
    def __del__(self, finalising=finalising, sleep=time.sleep, seconds=HOLD):
        finalising.set()
        sleep(seconds)



# Only `sys.modules` holds it, which the interpreter clears while finalising.
# The frames of a held thread would keep a global of the program alive.
sys.modules["exit_finaliser"] = Finaliser()


def run(main):
    with asyncio.Runner(loop_factory=HoldingLoop) as runner:
        runner.run(main())
"""

ENCODER = """
import numpy as np
import tensogram

DESCRIPTOR = {"type": "ntensor", "shape": [4], "dtype": "float32"}


async def main():
    enc = await tensogram.AsyncStreamingEncoder.create({})
    await enc.write_preceder({"step": 1})
    await enc.write_object(DESCRIPTOR, np.zeros(4, dtype=np.float32))
    await enc.write_object_pre_encoded(DESCRIPTOR, bytes(16))
    assert len(await enc.finish_backfilled()) > 32
    other = await tensogram.AsyncStreamingEncoder.create({})
    assert len(await other.finish()) > 32


run(main)
print("done")
"""

FILE = """
import tensogram


async def main():
    async with await tensogram.AsyncTensogramFile.open(sys.argv[1]) as f:
        assert await f.message_count() == 2
        assert await f.message_count() == 2
        await f.file_decode_metadata(0)
        assert len((await f.file_decode_descriptors(0))["descriptors"]) == 1
        assert (await f.file_decode_object(0, 0))["data"].shape == (4,)
        assert len((await f.decode_message(1)).objects) == 1
        assert len(await f.file_decode_range(0, 0, [(0, 2)])) == 1
        assert await f.read_message(0) == (await f.messages())[0]
        assert len([message async for message in f]) == 2


run(main)
print("done")
"""

REMOTE = """
import tensogram


async def main():
    f = await tensogram.AsyncTensogramFile.open_remote(sys.argv[1])
    await f.prefetch_layouts([0])
    assert len(await f.file_decode_object_batch([0], 0)) == 1
    assert len(await f.file_decode_range_batch([0], 0, [(0, 2)])) == 1
    g = await tensogram.AsyncTensogramFile.open(sys.argv[1])
    assert len((await g.decode_message(0)).objects) == 1


run(main)
print("done")
"""

FAILURES = """
import tensogram


async def main():
    f = await tensogram.AsyncTensogramFile.open(sys.argv[1])
    try:
        await f.decode_message(0, verify_hash=True)
    except tensogram.HashMismatchError as error:
        assert error.object_index == 0
        assert error.expected != error.actual
    else:
        raise AssertionError("the damaged object was accepted")
    g = await tensogram.AsyncTensogramFile.open(sys.argv[2])
    try:
        await g.decode_message(0, verify_hash=True)
    except tensogram.MissingHashError as error:
        assert error.object_index == 0
    else:
        raise AssertionError("the message without hashes was accepted")
    try:
        await f.read_message(99)
    except ValueError:
        pass
    else:
        raise AssertionError("there is no message 99")


run(main)
print("done")
"""

# The exit function is registered before the import, so it runs after every
# exit function that the import of tensogram could have registered.
AWAIT_AT_EXIT = """
import atexit


async def main():
    enc = await tensogram.AsyncStreamingEncoder.create({})
    await enc.finish()


def last():
    run(main)
    print("done")


atexit.register(last)

import tensogram
"""

# `atexit._run_exitfuncs()` releases every exit function while the program
# goes on.
EXIT_FUNCTIONS_RUN_EARLY = """
import atexit

import tensogram


async def main():
    enc = await tensogram.AsyncStreamingEncoder.create({})
    await enc.finish()


atexit._run_exitfuncs()
run(main)
atexit._run_exitfuncs()
run(main)
print("done")
"""

# A forked child has the parent's memory, not its threads.
FORK = """
import os
import signal

import tensogram


async def main():
    await tensogram.AsyncStreamingEncoder.create({})


run(main)
child = os.fork()
if child == 0:
    sys.exit(0)
deadline = time.monotonic() + 20
while True:
    ended, status = os.waitpid(child, os.WNOHANG)
    if ended:
        break
    if time.monotonic() > deadline:
        os.kill(child, signal.SIGKILL)
        sys.exit("the forked child did not end")
    time.sleep(0.01)
assert os.waitstatus_to_exitcode(status) == 0, status
print("done")
"""

# The loop of a daemon thread is inside an asynchronous function of tensogram,
# which asks it for a future, when the main program ends.
DAEMON_LOOP = """
import tensogram

inside = threading.Event()


class Slow(HoldingLoop):
    def create_future(self):
        inside.set()
        hold()
        return super().create_future()


async def main():
    await tensogram.AsyncStreamingEncoder.create({})


def background():
    with asyncio.Runner(loop_factory=Slow) as runner:
        runner.get_loop()
        inside_tensogram = runner.get_loop().create_task(main())
        runner.get_loop().run_until_complete(inside_tensogram)


threading.Thread(target=background, daemon=True).start()
inside.wait()
print("done")
"""

# Results that never come: the server accepts the connection and says nothing.
CANCELLED = """
import tensogram


async def main():
    task = asyncio.ensure_future(tensogram.AsyncTensogramFile.open_remote(sys.argv[1]))
    await asyncio.sleep(0.1)
    task.cancel()


run(main)
print("done")
"""

STILL_RUNNING = """
import tensogram


async def main():
    tensogram.AsyncTensogramFile.open_remote(sys.argv[1])
    await asyncio.sleep(0.1)


HoldingLoop().run_until_complete(main())
print("done")
"""


def assert_ends_cleanly(program: str, *args: str, timeout: float = 60) -> None:
    result = subprocess.run(
        [sys.executable, "-c", PRELUDE + program, *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    assert result.returncode == 0, f"exit code {result.returncode}\n{result.stderr}"
    assert result.stdout == "done\n", result.stderr


def message(**options) -> bytes:
    descriptor = {"type": "ntensor", "shape": [4], "dtype": "float32"}
    return tensogram.encode({}, [(descriptor, np.arange(4, dtype=np.float32))], **options)


@pytest.fixture
def silent_url():
    with socket.create_server(("127.0.0.1", 0)) as server:
        yield f"http://127.0.0.1:{server.getsockname()[1]}/never.tgm"


def test_after_the_streaming_encoder():
    assert_ends_cleanly(ENCODER)


def test_after_reading_a_file(tmp_path):
    path = tmp_path / "two.tgm"
    path.write_bytes(message() * 2)
    assert_ends_cleanly(FILE, str(path))


def test_after_remote_reads(serve_tgm_bytes):
    assert_ends_cleanly(REMOTE, serve_tgm_bytes(message()))


def test_after_results_that_are_exceptions(tmp_path):
    intact = message()
    payload = np.arange(4, dtype=np.float32).tobytes()
    assert intact.count(payload) == 1
    damaged = tmp_path / "damaged.tgm"
    damaged.write_bytes(intact.replace(payload, bytes(len(payload))))
    unhashed = tmp_path / "unhashed.tgm"
    unhashed.write_bytes(message(hash=None))
    assert_ends_cleanly(FAILURES, str(damaged), str(unhashed))


def test_an_exit_function_can_await():
    assert_ends_cleanly(AWAIT_AT_EXIT)


def test_after_the_program_ran_the_exit_functions_itself():
    assert_ends_cleanly(EXIT_FUNCTIONS_RUN_EARLY)


def test_a_forked_child_does_not_wait_for_the_threads_of_its_parent():
    assert_ends_cleanly(FORK)


def test_with_a_loop_in_a_daemon_thread():
    assert_ends_cleanly(DAEMON_LOOP)


@pytest.mark.parametrize("program", [CANCELLED, STILL_RUNNING], ids=["cancelled", "still-running"])
def test_does_not_wait_for_a_result_that_never_comes(program, silent_url):
    # The request itself would be given up only after half a minute or more.
    assert_ends_cleanly(program, silent_url, timeout=20)
