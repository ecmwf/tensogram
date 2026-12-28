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
Such a thread then asks for the GIL of a finalising interpreter.  CPython up to
3.13.7 ends it, which aborts the process when the thread is inside Rust frames.
From 3.13.8 on, and in 3.14, CPython parks it for ever instead.

In a real program that race is rare, so the programs here make it certain.
Their event loop holds the thread inside the call, after the loop was woken,
until ``atexit`` lets go of its functions, which it does once all of them ran.
The ``__del__`` of an object that the interpreter releases while finalising
then reports how many threads were held and how many of them got on before:
shutdown has to wait for all of them, whether CPython ends or parks a thread.

Every program runs in a process of its own: its exit code and its report are
what is tested.
"""

from __future__ import annotations

import re
import subprocess
import sys
import sysconfig

import numpy as np
import pytest
import tensogram

PRELUDE = """
import asyncio
import atexit
import os
import signal
import sys
import threading
import time

# A thread gets the GIL only when the one that has it gives it up.
sys.setswitchinterval(60)

exit_functions_done = threading.Event()
held = []
returned = []


class ExitSignal:
    def __call__(self):
        pass

    def __del__(self, done=exit_functions_done):
        done.set()


def signal_at_exit():
    atexit.register(ExitSignal())


def import_tensogram():
    # The order in which `atexit` lets go of its functions differs between
    # versions of CPython: one of the two goes before what the import registers.
    signal_at_exit()
    import tensogram

    signal_at_exit()
    return tensogram


def hold(announce=None):
    held.append(None)
    if announce:
        announce.set()
    exit_functions_done.wait()
    returned.append(None)


class Finaliser:
    def __del__(self, write=os.write, held=held, returned=returned):
        write(1, f"finalising: {len(held)} held, {len(returned)} returned\\n".encode())


# Only `sys.modules` holds it, which the interpreter clears while finalising.
# The frames of a held thread would keep a global of the program alive.
sys.modules["exit_finaliser"] = Finaliser()


class HoldingLoop(asyncio.SelectorEventLoop):
    def call_soon_threadsafe(self, callback, *args, context=None):
        handle = super().call_soon_threadsafe(callback, *args, context=context)
        if threading.current_thread() is not threading.main_thread():
            hold()
        return handle


def run(main):
    with asyncio.Runner(loop_factory=HoldingLoop) as runner:
        runner.run(main())


def wait_for(child):
    deadline = time.monotonic() + 30
    while True:
        ended, status = os.waitpid(child, os.WNOHANG)
        if ended:
            break
        if time.monotonic() > deadline:
            os.kill(child, signal.SIGKILL)
            sys.exit("the forked child did not end")
        time.sleep(0.01)
    code = os.waitstatus_to_exitcode(status)
    assert code == 0, f"the forked child ended with {code}"
"""

ENCODER = """
import numpy as np

tensogram = import_tensogram()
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
print("done", flush=True)
"""

FILE = """
tensogram = import_tensogram()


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
print("done", flush=True)
"""

REMOTE = """
tensogram = import_tensogram()


async def main():
    f = await tensogram.AsyncTensogramFile.open_remote(sys.argv[1])
    await f.prefetch_layouts([0])
    assert len(await f.file_decode_object_batch([0], 0)) == 1
    assert len(await f.file_decode_range_batch([0], 0, [(0, 2)])) == 1
    g = await tensogram.AsyncTensogramFile.open(sys.argv[1])
    assert len((await g.decode_message(0)).objects) == 1


run(main)
print("done", flush=True)
"""

FAILURES = """
tensogram = import_tensogram()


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
print("done", flush=True)
"""

# NumPy's C interface is looked up when the first array is built, and the
# lookup panics when it fails.
PANIC = """
import numpy

tensogram = import_tensogram()
sys.modules["numpy._core.multiarray"] = None


async def main():
    f = await tensogram.AsyncTensogramFile.open(sys.argv[1])
    try:
        await asyncio.wait_for(f.file_decode_object(0, 0), 20)
    except Exception as error:
        assert type(error).__name__ == "RustPanic", repr(error)
        assert str(error).startswith("rust future panicked: "), error
    else:
        raise AssertionError("the array was built")


run(main)
print("done", flush=True)
"""

# The exit function is registered before the import, so it runs after every
# exit function that the import of tensogram could have registered.
AWAIT_AT_EXIT = """
async def main():
    enc = await tensogram.AsyncStreamingEncoder.create({})
    await enc.finish()


def last():
    run(main)
    print("done", flush=True)


atexit.register(last)
tensogram = import_tensogram()
"""

# `atexit._run_exitfuncs()` releases every exit function while the program
# goes on.
EXIT_FUNCTIONS_RUN_EARLY = """
tensogram = import_tensogram()


async def main():
    enc = await tensogram.AsyncStreamingEncoder.create({})
    signal_at_exit()
    await enc.finish()


atexit._run_exitfuncs()
exit_functions_done.clear()
signal_at_exit()
run(main)
print("done", flush=True)
"""

# `atexit` releases one of the two objects after what the import registered:
# by then no result can be delivered any more.
CALLS_WHILE_SHUTTING_DOWN = """
async def main():
    await tensogram.AsyncStreamingEncoder.create({})


class CallAtRelease:
    def __call__(self):
        pass

    def __del__(self, run=asyncio.run, write=os.write):
        try:
            run(main())
        except RuntimeError as error:
            write(1, f"refused: {error}\\n".encode())
        else:
            write(1, b"delivered\\n")


atexit.register(CallAtRelease())
tensogram = import_tensogram()
atexit.register(CallAtRelease())
print("done", flush=True)
"""

# A daemon thread that calls then is not told: it would report the exception
# while the interpreter finalises, which can abort CPython.
DAEMON_CALLS_WHILE_SHUTTING_DOWN = """
go = threading.Event()
made = threading.Event()
outcome = []


async def main():
    await tensogram.AsyncStreamingEncoder.create({})


async def late():
    go.wait()
    try:
        future = tensogram.AsyncStreamingEncoder.create({})
    except RuntimeError as error:
        outcome.append(f"the exception {error}")
        made.set()
    else:
        outcome.append("a future")
        made.set()
        await future


class AskOnceRefused:
    def __call__(self):
        pass

    def __del__(self, run=asyncio.run, write=os.write):
        try:
            run(main())
        except RuntimeError:
            go.set()
            made.wait()
            write(1, f"the daemon thread got {outcome[0]}\\n".encode())


atexit.register(AskOnceRefused())
tensogram = import_tensogram()
atexit.register(AskOnceRefused())
threading.Thread(target=asyncio.run, args=(late(),), daemon=True).start()
print("done", flush=True)
"""

# A forked child has the parent's memory, not its threads.
FORK_WITH_DELIVERIES_UNDER_WAY = """
tensogram = import_tensogram()


async def main():
    await tensogram.AsyncStreamingEncoder.create({})


run(main)
child = os.fork()
if child == 0:
    held.clear()
    sys.exit(0)
wait_for(child)
print("done", flush=True)
"""

# A child forked before the first asynchronous call has a working runtime.
CHILD_CALLS_FIRST = """
tensogram = import_tensogram()


async def main():
    enc = await tensogram.AsyncStreamingEncoder.create({})
    signal_at_exit()
    await enc.finish()


child = os.fork()
if child == 0:
    run(main)
    sys.exit(0)
wait_for(child)
print("done", flush=True)
"""

# Forks one child that ends as a child of `multiprocessing` does.  It writes to
# a pipe as soon as `os.fork` has returned in it, and should it crash, it says
# where on stderr.
FORK_ONE = """
import faulthandler
import select

faulthandler.enable()


def fork_one():
    from_child, to_parent = os.pipe()
    child = os.fork()
    if child == 0:
        os.write(to_parent, b".")
        atexit._clear()
        os._exit(0)
    os.close(to_parent)
    forked = ended = False
    # The pipe reads as closed once the child has ended.
    while not ended and select.select([from_child], [], [], 10)[0]:
        if os.read(from_child, 1):
            forked = True
        else:
            ended = True
    os.close(from_child)
    if not ended:
        os.kill(child, signal.SIGKILL)
    code = os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])
    assert ended, f"a forked child hung, {forked=}"
    assert code == 0, f"a forked child ended with {code}, {forked=}"
"""

# PyO3 keeps the references that threads of the runtime release under a lock,
# which one of them may hold at the moment of any fork.  A child that runs code
# of PyO3 then hangs, so it must run none unless it calls tensogram itself.
MANY_FORKS = (
    FORK_ONE
    + """
import gc

tensogram = import_tensogram()
sys.setswitchinterval(0.005)
# A collection in a child could free objects of PyO3 that the parent left.
gc.disable()
busy = threading.Event()
stop = threading.Event()


async def churn():
    f = await tensogram.AsyncTensogramFile.open(sys.argv[1])
    await f.message_count()
    while not stop.is_set():
        # A thread of the runtime releases the references of a cancelled call.
        # No result is delivered, so the parent leaves no object of PyO3 behind.
        for future in [f.message_count() for _ in range(50)]:
            future.cancel()
        await asyncio.sleep(0)
        busy.set()


thread = threading.Thread(target=asyncio.run, args=(churn(),))
thread.start()
busy.wait()
try:
    for _ in range(300):
        fork_one()
finally:
    stop.set()
thread.join()
print("done", flush=True)
"""
)

# In free-threaded CPython a fork made while a thread of an extension attaches to
# Python, or leaves it, can crash or hang the child inside `os.fork`: CPython
# clears the state of that thread once more, half done.  No code of the child
# has run by then, so no extension can prevent it.  Here every thread that
# delivers a result is held inside the event loop while the forks are made.
QUIET_FORKS = (
    FORK_ONE
    + """
tensogram = import_tensogram()
CALLS = 50
under_way = threading.Semaphore(0)
resume = threading.Event()
forks_made = threading.Event()


class Held(asyncio.SelectorEventLoop):
    def call_soon_threadsafe(self, callback, *args, context=None):
        handle = super().call_soon_threadsafe(callback, *args, context=context)
        if threading.current_thread() is not thread:
            under_way.release()
            resume.wait()
        return handle


async def calls():
    f = await tensogram.AsyncTensogramFile.open(sys.argv[1])
    await f.message_count()
    await asyncio.gather(*[f.message_count() for _ in range(CALLS)])
    # The loop's thread does not end while the forks are made either.
    forks_made.wait()


def loop_thread():
    with asyncio.Runner(loop_factory=Held) as runner:
        runner.run(calls())


thread = threading.Thread(target=loop_thread)
thread.start()
# The opening, the first count and the calls made together.
for _ in range(2 + CALLS):
    under_way.acquire()
try:
    for _ in range(50):
        fork_one()
finally:
    resume.set()
    forks_made.set()
thread.join()
print("done", flush=True)
"""
)

# What `atexit` holds for tensogram calls into it in this process only.
HOOK_IN_A_CHILD = """
registered = []
register = atexit.register
atexit.register = lambda function: registered.append(function) or register(function)
import tensogram

atexit.register = register
[hook] = [function for function in registered if type(function).__name__ == "ExitHook"]
calls = []
hook.released = calls.append
child = os.fork()
if child == 0:
    hook.__del__()
    os._exit(len(calls))
wait_for(child)
hook.__del__()
assert calls == [True], calls
print("done", flush=True)
"""

# A child forked after it has the runtime of its parent, without its threads.
CHILD_OF_A_RUNNING_RUNTIME = """
tensogram = import_tensogram()


async def main():
    await tensogram.AsyncStreamingEncoder.create({})


run(main)
child = os.fork()
if child == 0:
    held.clear()
    try:
        asyncio.run(asyncio.wait_for(main(), 20))
    except RuntimeError as error:
        print(f"refused: {error}", flush=True)
    sys.exit(0)
wait_for(child)
print("done", flush=True)
"""

MULTIPROCESSING = """
import multiprocessing

tensogram = import_tensogram()


async def main():
    enc = await tensogram.AsyncStreamingEncoder.create({})
    await enc.finish()


def work():
    asyncio.run(main())


process = multiprocessing.get_context("fork").Process(target=work)
process.start()
process.join(30)
assert process.exitcode == 0, process.exitcode
print("done", flush=True)
"""

# A subinterpreter that shares the GIL, as `mod_wsgi` uses them, imports
# tensogram first and ends before the main interpreter imports it.
SUBINTERPRETER = """
if sys.version_info >= (3, 13):
    import _interpreters as interpreters

    other = interpreters.create("legacy")
else:
    import _xxsubinterpreters as interpreters

    other = interpreters.create(isolated=False)

assert interpreters.run_string(other, '''
import asyncio
import tensogram


async def main():
    await asyncio.wait_for(tensogram.AsyncStreamingEncoder.create({}), 20)


try:
    asyncio.run(main())
except RuntimeError as error:
    assert "main interpreter" in str(error), error
else:
    raise AssertionError("a result was delivered to a subinterpreter")
''') is None
interpreters.destroy(other)

tensogram = import_tensogram()


async def main():
    await asyncio.wait_for(tensogram.AsyncStreamingEncoder.create({}), 20)


run(main)
print("done", flush=True)
"""

# The loop of a daemon thread is inside an asynchronous function of tensogram,
# which asks it for a future, when the main program ends.
DAEMON_LOOP = """
tensogram = import_tensogram()
inside = threading.Event()


class Slow(asyncio.SelectorEventLoop):
    def create_future(self):
        hold(announce=inside)
        return super().create_future()


async def main():
    await tensogram.AsyncStreamingEncoder.create({})


def background():
    with asyncio.Runner(loop_factory=Slow) as runner:
        runner.run(main())


threading.Thread(target=background, daemon=True).start()
inside.wait()
print("done", flush=True)
"""

# `requested()` returns a future whose request a server has taken and will
# never answer.
NEVER_ANSWERED = """
tensogram = import_tensogram()


async def requested():
    arrived = asyncio.Event()

    async def take(reader, writer):
        await reader.readline()
        arrived.set()
        await reader.read()

    server = await asyncio.start_server(take, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    future = tensogram.AsyncTensogramFile.open_remote(f"http://127.0.0.1:{port}/never.tgm")
    await arrived.wait()
    assert not future.done()
    return future
"""

CANCELLED = (
    NEVER_ANSWERED
    + """

async def main():
    future = await requested()
    future.cancel()


asyncio.run(main())
print("done", flush=True)
"""
)

STILL_RUNNING = (
    NEVER_ANSWERED
    + """

loop = asyncio.new_event_loop()
future = loop.run_until_complete(requested())
assert not future.done()
print("done", flush=True)
"""
)


def output_of(program: str, *args: str, timeout: float = 60) -> str:
    """Runs `program`, which has to end with exit code 0, and returns its output."""
    result = subprocess.run(
        [sys.executable, "-c", PRELUDE + program, *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    assert result.returncode == 0, f"exit code {result.returncode}\n{result.stdout}{result.stderr}"
    return result.stdout


def report(held: int) -> str:
    """What a process says when shutdown waited for all `held` threads."""
    return f"finalising: {held} held, {held} returned\n"


def assert_shutdown_waited(output: str) -> None:
    found = re.fullmatch(r"done\nfinalising: (\d+) held, \1 returned\n", output)
    assert found, output
    assert int(found[1]) > 0, output


def message(**options) -> bytes:
    descriptor = {"type": "ntensor", "shape": [4], "dtype": "float32"}
    return tensogram.encode({}, [(descriptor, np.arange(4, dtype=np.float32))], **options)


@pytest.fixture
def two_messages(tmp_path):
    path = tmp_path / "two.tgm"
    path.write_bytes(message() * 2)
    return str(path)


def test_after_the_streaming_encoder():
    assert_shutdown_waited(output_of(ENCODER))


def test_after_reading_a_file(two_messages):
    assert_shutdown_waited(output_of(FILE, two_messages))


def test_after_remote_reads(serve_tgm_bytes):
    assert_shutdown_waited(output_of(REMOTE, serve_tgm_bytes(message())))


def test_after_results_that_are_exceptions(tmp_path):
    intact = message()
    payload = np.arange(4, dtype=np.float32).tobytes()
    assert intact.count(payload) == 1
    damaged = tmp_path / "damaged.tgm"
    damaged.write_bytes(intact.replace(payload, bytes(len(payload))))
    unhashed = tmp_path / "unhashed.tgm"
    unhashed.write_bytes(message(hash=None))
    assert_shutdown_waited(output_of(FAILURES, str(damaged), str(unhashed)))


def test_a_panic_while_a_result_is_built_reaches_the_caller(two_messages):
    assert_shutdown_waited(output_of(PANIC, two_messages))


def test_an_exit_function_can_await():
    assert_shutdown_waited(output_of(AWAIT_AT_EXIT))


def test_after_the_program_ran_the_exit_functions_itself():
    assert_shutdown_waited(output_of(EXIT_FUNCTIONS_RUN_EARLY))


def test_a_call_that_could_get_no_result_is_refused():
    lines = output_of(CALLS_WHILE_SHUTTING_DOWN, timeout=30).splitlines()
    assert lines[:2] == ["done", "delivered"], lines
    assert lines[2].startswith("refused: "), lines
    assert "shutting down" in lines[2], lines


def test_a_daemon_thread_that_calls_while_shutting_down_is_left_alone():
    output = output_of(DAEMON_CALLS_WHILE_SHUTTING_DOWN, timeout=30)
    assert output == "done\nthe daemon thread got a future\n" + report(0)


def test_a_forked_child_does_not_wait_for_the_threads_of_its_parent():
    output = output_of(FORK_WITH_DELIVERIES_UNDER_WAY)
    assert output == report(0) + "done\n" + report(1)


def test_a_forked_child_runs_no_code_of_the_binding_as_it_ends():
    assert output_of(HOOK_IN_A_CHILD) == "done\n" + report(0)


def test_forked_children_end_while_the_parent_has_work_under_way(two_messages):
    # Free-threaded CPython promises that only for a fork made while the threads
    # of the runtime stay where they are.
    free_threaded = sysconfig.get_config_var("Py_GIL_DISABLED")
    program = QUIET_FORKS if free_threaded else MANY_FORKS
    output = output_of(program, two_messages, timeout=120)
    assert output == "done\n" + report(0)


def test_a_child_forked_before_the_first_call_is_waited_for_too():
    assert output_of(CHILD_CALLS_FIRST) == report(2) + "done\n" + report(0)


def test_a_child_forked_from_a_running_runtime_is_refused():
    output = output_of(CHILD_OF_A_RUNNING_RUNTIME)
    refusal, _, rest = output.partition("\n")
    assert refusal.startswith("refused: "), output
    assert "fork" in refusal, output
    assert rest == report(0) + "done\n" + report(1)


def test_a_multiprocessing_child_can_await():
    assert output_of(MULTIPROCESSING) == "done\n" + report(0)


def test_a_subinterpreter_does_not_stop_the_deliveries_of_the_main_one():
    assert_shutdown_waited(output_of(SUBINTERPRETER))


def test_with_a_loop_in_a_daemon_thread():
    assert output_of(DAEMON_LOOP) == "done\n" + report(1)


@pytest.mark.parametrize("program", [CANCELLED, STILL_RUNNING], ids=["cancelled", "still-running"])
def test_does_not_wait_for_a_result_that_never_comes(program):
    # The request itself would be given up only after half a minute or more.
    assert output_of(program, timeout=20) == "done\n" + report(0)
