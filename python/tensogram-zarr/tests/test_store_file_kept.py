# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""A ``close()`` that fails leaves the file as it was."""

from __future__ import annotations

import contextlib
import os
import stat
from pathlib import Path

import numpy as np
import pytest
import tensogram
import zarr
from tensogram_zarr import TensogramStore

#: Floats in an array of 1 MiB, far above the file size limit of the tests.
LARGE = 128 * 1024


def _write(path, data: np.ndarray, mode: str = "w", name: str = "x") -> None:
    with TensogramStore(str(path), mode=mode) as store:
        array = zarr.open_group(store=store, mode=mode).create_array(
            name,
            shape=data.shape,
            chunks=data.shape,
            dtype=data.dtype,
            compressors=None,
            attributes={"name": name},
        )
        array[:] = data


def _values(path, message: int = 0) -> list:
    with tensogram.TensogramFile.open(str(path)) as file:
        return file.decode_message(message).objects[0][1].tolist()


@pytest.fixture
def old(tmp_path: Path) -> Path:
    """A file with one message, alone in its folder."""
    folder = tmp_path / "files"
    folder.mkdir()
    _write(folder / "a.tgm", np.arange(3, dtype="int32"))
    return folder / "a.tgm"


@contextlib.contextmanager
def _files_no_larger_than(size: int):
    """Writes beyond ``size`` bytes of a file fail, as they do on a full disk."""
    resource = pytest.importorskip("resource")
    signal = pytest.importorskip("signal")
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    handler = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    try:
        resource.setrlimit(resource.RLIMIT_FSIZE, (size, hard))
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
        signal.signal(signal.SIGXFSZ, handler)


@contextlib.contextmanager
def _encoding_fails():
    """The store is given a dtype that the encoder refuses at ``close()``."""

    def write(path, mode: str) -> None:
        with TensogramStore(str(path), mode=mode) as store:
            zarr.open_group(store=store, mode=mode).create_array("y", shape=(3,), dtype="float16")

    yield write


@pytest.mark.parametrize("mode", ["w", "a"])
def test_encoding_error_leaves_the_file_as_it_was(old: Path, mode: str):
    before = old.read_bytes()

    with _encoding_fails() as write, pytest.raises(ValueError, match="numpy array or bytes"):
        write(old, mode)

    assert old.read_bytes() == before
    assert os.listdir(old.parent) == [old.name]


@pytest.mark.parametrize("mode", ["w", "a"])
def test_write_that_fails_partway_leaves_the_file_as_it_was(old: Path, mode: str):
    before = old.read_bytes()

    with _files_no_larger_than(64 * 1024), pytest.raises(OSError, match=r"(?i)too large"):
        _write(old, np.ones(LARGE), mode=mode, name="y")

    assert old.read_bytes() == before
    assert os.listdir(old.parent) == [old.name]


def test_write_that_fails_partway_leaves_no_new_file(tmp_path: Path):
    with _files_no_larger_than(64 * 1024), pytest.raises(OSError, match=r"(?i)too large"):
        _write(tmp_path / "new.tgm", np.ones(LARGE))

    assert os.listdir(tmp_path) == []


@pytest.mark.parametrize("mode", ["w", "a"])
def test_data_that_cannot_be_flushed_to_disk_leaves_the_file_as_it_was(
    old: Path, mode: str, monkeypatch
):
    """Network file systems may report a full disk only then."""
    before = old.read_bytes()

    def fail(_fd):
        raise OSError("no space left on device")

    monkeypatch.setattr(os, "fsync", fail)
    with pytest.raises(OSError, match="no space left"):
        _write(old, np.ones(3), mode=mode, name="y")

    assert old.read_bytes() == before
    assert os.listdir(old.parent) == [old.name]


def test_close_can_be_tried_again(old: Path, monkeypatch):
    store = TensogramStore(str(old), mode="w")
    zarr.open_group(store=store).create_array("y", data=np.ones(3), attributes={"name": "y"})
    monkeypatch.setattr(os, "fsync", lambda _fd: (_ for _ in ()).throw(OSError("full")))
    with pytest.raises(OSError, match="full"):
        store.close()

    monkeypatch.undo()
    store.close()

    assert _values(old) == [1.0, 1.0, 1.0]


@pytest.mark.parametrize("mode", ["w", "a"])
def test_successful_write_leaves_nothing_beside_the_file(old: Path, mode: str):
    _write(old, np.ones(3), mode=mode, name="y")

    assert os.listdir(old.parent) == [old.name]
    assert _values(old, message=1 if mode == "a" else 0) == [1.0, 1.0, 1.0]


@pytest.mark.parametrize("permissions", [0o600, 0o640, 0o664])
def test_replaced_file_keeps_its_permissions(old: Path, permissions: int):
    old.chmod(permissions)

    _write(old, np.ones(3))

    assert stat.S_IMODE(old.stat().st_mode) == permissions


def test_a_private_file_is_not_readable_by_others_while_it_is_replaced(old: Path, monkeypatch):
    old.chmod(0o600)
    seen = []
    fsync = os.fsync

    def look(fd):
        seen.append(stat.S_IMODE(os.fstat(fd).st_mode))
        fsync(fd)

    monkeypatch.setattr(os, "fsync", look)
    _write(old, np.ones(3))

    assert seen == [0o600]


def test_new_file_has_the_usual_permissions(tmp_path: Path):
    (tmp_path / "plain").write_bytes(b"")

    _write(tmp_path / "new.tgm", np.ones(3))

    assert (tmp_path / "new.tgm").stat().st_mode == (tmp_path / "plain").stat().st_mode


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root may write it")
@pytest.mark.parametrize("mode", ["w", "a"])
def test_file_without_write_permission_is_not_replaced(old: Path, mode: str):
    before = old.read_bytes()
    old.chmod(0o400)

    with pytest.raises(OSError, match=r"(?i)permission denied"):
        _write(old, np.ones(3), mode=mode, name="y")

    assert old.read_bytes() == before
    assert stat.S_IMODE(old.stat().st_mode) == 0o400


@pytest.mark.parametrize("mode", ["w", "a"])
def test_symbolic_link_stays_and_its_target_is_written(old: Path, tmp_path: Path, mode: str):
    link = tmp_path / "link.tgm"
    link.symlink_to(old)

    _write(link, np.ones(3), mode=mode, name="y")

    assert link.is_symlink()
    assert _values(old, message=1 if mode == "a" else 0) == [1.0, 1.0, 1.0]
    assert os.listdir(old.parent) == [old.name]


# ── Another writer ───────────────────────────────────────────────────────────


def _append_directly(path, value: int) -> None:
    """What another writer of the file does."""
    descriptor = {"type": "ntensor", "shape": [1], "dtype": "int32"}
    with tensogram.TensogramFile.open(str(path)) as file:
        file.append({}, [(descriptor, np.array([value], dtype="int32"))])


def _all_values(path) -> list:
    with tensogram.TensogramFile.open(str(path)) as file:
        return [file.decode_message(i).objects[0][1].tolist() for i in range(len(file))]


def test_failure_after_another_writer_appended_leaves_its_message(old: Path, monkeypatch):
    """Cutting the file back would erase what it wrote after ours."""

    def fail(_fd):
        _append_directly(old, 7)
        raise OSError("no space left on device")

    monkeypatch.setattr(os, "fsync", fail)
    with pytest.raises(OSError, match="no space left") as error:
        _write(old, np.ones(3), mode="a", name="y")

    assert _all_values(old)[-1] == [7]
    assert "left as it is" in " ".join(error.value.__notes__)


def _while_encoding(monkeypatch, then):
    """Call ``then`` once the store's message is encoded, before it is written."""
    encode = tensogram.encode

    def encode_then(*args, **kwargs):
        message = encode(*args, **kwargs)
        monkeypatch.setattr(tensogram, "encode", encode)
        then()
        return message

    monkeypatch.setattr(tensogram, "encode", encode_then)


def test_failed_write_takes_back_only_its_own_message(old: Path, monkeypatch):
    """Another writer appended between the encoding and the write."""

    def fail(_fd):
        raise OSError("no space left on device")

    def other_writer_then_full_disk() -> None:
        _append_directly(old, 7)
        monkeypatch.setattr(os, "fsync", fail)

    _while_encoding(monkeypatch, other_writer_then_full_disk)

    with pytest.raises(OSError, match="no space left"):
        _write(old, np.ones(3), mode="a", name="y")

    assert _all_values(old) == [[0, 1, 2], [7]]


def test_encoding_error_does_not_touch_the_file(old: Path, monkeypatch):
    """Nothing was written, so nothing is cut: another writer's message stays."""

    def refuse(*_args, **_kwargs):
        _append_directly(old, 7)
        raise ValueError("cannot encode")

    monkeypatch.setattr(tensogram, "encode", refuse)

    with pytest.raises(ValueError, match="cannot encode"):
        _write(old, np.ones(3), mode="a", name="y")

    assert _all_values(old) == [[0, 1, 2], [7]]


# ── Paths ────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("path", ["missing/../a.tgm", "a.tgm/", "a.tgm/../a.tgm"])
def test_path_that_cannot_be_opened_does_not_replace_a_file(old: Path, path: str):
    before = old.read_bytes()

    with pytest.raises((FileNotFoundError, NotADirectoryError)):
        _write(f"{old.parent}/{path}", np.ones(3))

    assert old.read_bytes() == before
    assert os.listdir(old.parent) == [old.name]


def test_missing_folders_of_a_new_file_are_made(tmp_path: Path):
    path = tmp_path / "one" / "two" / "new.tgm"

    _write(path, np.ones(3))

    assert _values(path) == [1.0, 1.0, 1.0]


def test_link_to_a_file_that_is_not_there_yet_stays_a_link(tmp_path: Path):
    link = tmp_path / "link.tgm"
    link.symlink_to("target.tgm")

    _write(link, np.ones(3))

    assert link.is_symlink()
    assert _values(tmp_path / "target.tgm") == [1.0, 1.0, 1.0]


# ── Steps of the replacement that fail ───────────────────────────────────────


def test_failure_to_replace_leaves_the_file_as_it_was(old: Path, monkeypatch):
    before = old.read_bytes()

    def fail(*_args):
        raise OSError("cannot replace")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="cannot replace"):
        _write(old, np.ones(3))

    assert old.read_bytes() == before
    assert os.listdir(old.parent) == [old.name]


@pytest.mark.skipif(not hasattr(os, "chown"), reason="no owners here")
def test_owner_that_cannot_be_kept_does_not_stop_the_write(old: Path, monkeypatch):
    old.chmod(0o640)

    def fail(*_args):
        raise PermissionError("not the owner")

    monkeypatch.setattr(os, "chown", fail)
    _write(old, np.ones(3))

    assert _values(old) == [1.0, 1.0, 1.0]
    assert stat.S_IMODE(old.stat().st_mode) == 0o640
