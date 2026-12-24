# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""``restore_non_finite`` and ``verify_hash`` on every decode entry point
that reads an object or a range of it."""

from __future__ import annotations

import asyncio
import inspect

import numpy as np
import pytest
import tensogram

DESCRIPTOR = {"type": "ntensor", "shape": [4], "dtype": "float32"}
RANGES = [(0, 4)]


def _message(*, hashed: bool = True) -> bytes:
    """``[1, NaN, 3, 4]`` with the NaN kept in a mask."""
    data = np.array([1.0, np.nan, 3.0, 4.0], dtype=np.float32)
    return bytes(
        tensogram.encode(
            {},
            [(DESCRIPTOR, data)],
            hash="xxh3" if hashed else None,
            allow_nan=True,
            small_mask_threshold_bytes=0,
        )
    )


def _tampered(message: bytes) -> bytes:
    """Change a byte of the first object's payload."""
    frame = next(f for f in tensogram.frames(message) if f.is_data_object)
    changed = bytearray(message)
    changed[frame.offset + 16] ^= 0xFF
    return bytes(changed)


# ── In memory ────────────────────────────────────────────────────────

IN_MEMORY = {
    "decode_with_masks": lambda m, **kw: tensogram.decode_with_masks(m, **kw),
    "decode_range": lambda m, **kw: tensogram.decode_range(m, 0, RANGES, **kw),
    "objects": lambda m, **kw: list(tensogram.objects(m, **kw)),
}


@pytest.mark.parametrize("name", IN_MEMORY)
def test_in_memory_entry_points_verify_hashes(name):
    decode = IN_MEMORY[name]
    decode(_message(), verify_hash=True)

    unhashed = _message(hashed=False)
    decode(unhashed)
    with pytest.raises(tensogram.MissingHashError) as missing:
        decode(unhashed, verify_hash=True)
    assert missing.value.object_index == 0

    tampered = _tampered(_message())
    decode(tampered)
    with pytest.raises(tensogram.HashMismatchError) as mismatch:
        decode(tampered, verify_hash=True)
    assert mismatch.value.object_index == 0


# ── Files, local and remote, sync and async ──────────────────────────


def _element_of_object(result) -> float:
    return float(result["data"][1])


def _element_of_parts(parts) -> float:
    return float(parts[0][1])


# name -> (call on a file, read element 1, remote only)
FILE_READS = {
    "decode_message": (
        lambda f, **kw: f.decode_message(0, **kw),
        lambda message: float(message.objects[0][1][1]),
        False,
    ),
    "file_decode_object": (
        lambda f, **kw: f.file_decode_object(0, 0, **kw),
        _element_of_object,
        False,
    ),
    "file_decode_range": (
        lambda f, **kw: f.file_decode_range(0, 0, RANGES, **kw),
        _element_of_parts,
        False,
    ),
    "file_decode_object_batch": (
        lambda f, **kw: f.file_decode_object_batch([0], 0, **kw),
        lambda batch: _element_of_object(batch[0]),
        True,
    ),
    "file_decode_range_batch": (
        lambda f, **kw: f.file_decode_range_batch([0], 0, RANGES, **kw),
        lambda batch: _element_of_parts(batch[0]),
        True,
    ),
}


def _sync_read(source: str, name: str, **options) -> float:
    call, element, _ = FILE_READS[name]
    with tensogram.TensogramFile.open(source) as file:
        return element(call(file, **options))


def _async_read(source: str, name: str, **options) -> float:
    call, element, _ = FILE_READS[name]

    async def read():
        file = await tensogram.AsyncTensogramFile.open(source)
        return element(await call(file, **options))

    return asyncio.run(read())


@pytest.fixture(params=["local", "remote"])
def source_of(request, tmp_path, serve_tgm_bytes):
    """Give the message a path or a URL."""

    def _source(message: bytes, name: str) -> str:
        if request.param == "remote":
            return serve_tgm_bytes(message)
        if FILE_READS[name][2]:
            pytest.skip("batches need a remote file")
        path = tmp_path / "message.tgm"
        path.write_bytes(message)
        return str(path)

    return _source


@pytest.mark.parametrize("read", [_sync_read, _async_read])
@pytest.mark.parametrize("name", FILE_READS)
def test_file_reads_restore_non_finite_by_choice(source_of, name, read):
    source = source_of(_message(), name)
    assert np.isnan(read(source, name))
    assert read(source, name, restore_non_finite=False) == 0.0


@pytest.mark.parametrize("read", [_sync_read, _async_read])
@pytest.mark.parametrize("name", FILE_READS)
def test_file_reads_verify_hashes(source_of, name, read):
    intact = source_of(_message(), name)
    read(intact, name, verify_hash=True)

    unhashed = source_of(_message(hashed=False), name)
    read(unhashed, name)
    with pytest.raises(tensogram.MissingHashError):
        read(unhashed, name, verify_hash=True)

    tampered = source_of(_tampered(_message()), name)
    read(tampered, name)
    with pytest.raises(tensogram.HashMismatchError) as mismatch:
        read(tampered, name, verify_hash=True)
    assert mismatch.value.object_index == 0


# ── The two file classes ─────────────────────────────────────────────


def test_the_file_classes_take_the_same_arguments():
    def methods(cls) -> set[str]:
        return {name for name in dir(cls) if not name.startswith("_")}

    sync, asynchronous = tensogram.TensogramFile, tensogram.AsyncTensogramFile
    for name in methods(sync) & methods(asynchronous):
        # The same options and defaults.  The order may differ, because each
        # class keeps the order it has had for positional calls.
        expected = dict(inspect.signature(getattr(sync, name)).parameters)
        found = dict(inspect.signature(getattr(asynchronous, name)).parameters)
        assert {k: v.default for k, v in found.items()} == {
            k: v.default for k, v in expected.items()
        }, name

    # The Rust core has no asynchronous form of append, create and open_mmap.
    # It has one of message_layouts, which is a gap listed in plans/TODO.md.
    # Prefetching prepares concurrent reads.
    assert methods(sync) - methods(asynchronous) == {
        "append",
        "create",
        "message_layouts",
        "open_mmap",
    }
    assert methods(asynchronous) - methods(sync) == {"prefetch_layouts"}


def test_the_fourth_position_of_the_async_read_is_still_verify_hash(tmp_path) -> None:
    path = tmp_path / "unhashed.tgm"
    descriptor = {"type": "ntensor", "shape": [2], "dtype": "float32"}
    path.write_bytes(
        tensogram.encode({"base": [{}]}, [(descriptor, np.ones(2, dtype=np.float32))], hash=None)
    )

    async def read() -> None:
        file = await tensogram.AsyncTensogramFile.open(str(path))
        await file.decode_message(0, True, 0, True)

    with pytest.raises(tensogram.MissingHashError):
        asyncio.run(read())
