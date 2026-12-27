# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""Zarr v3 Store backed by Tensogram .tgm files.

``TensogramStore`` implements the ``zarr.abc.store.Store`` abstract base class,
allowing Zarr to read from and write to ``.tgm`` files transparently.

Virtual filesystem layout (read path)::

    zarr.json                     # root group — from GlobalMetadata
    <group>/zarr.json             # a group that a nested array is in
    <variable>/zarr.json          # array metadata — from DataObjectDescriptor
    <variable>/c/0/0              # single chunk — decoded object data (2-D example)

``<variable>`` is the array's path in the store, such as ``x`` or ``g/x``.  The
write path keeps it in ``base[i]``, so an array is read back under the name it
was written with.

Write path: chunk data is buffered in memory and flushed to a ``.tgm`` file
when the store is closed.  Whatever cannot reach the file is refused when it is
written.
"""

from __future__ import annotations

import contextlib
import errno
import io
import logging
import math
import os
import stat
import sys
import uuid
import weakref
from collections.abc import AsyncIterator, Iterable
from pathlib import Path
from typing import Any

import numpy as np

from tensogram_zarr.mapping import (
    ARRAY_PATH_KEY,
    MAX_PATH_BYTES,
    MAX_PATH_NAMES,
    build_array_zarr_json,
    build_group_zarr_json,
    deserialize_zarr_json,
    has_metadata_value,
    is_array_path,
    parse_array_zarr_json,
    resolve_variable_name,
    serialize_zarr_json,
    tgm_dtype_to_numpy,
)

try:
    from zarr.abc.store import ByteRequest, OffsetByteRequest, RangeByteRequest, SuffixByteRequest
    from zarr.abc.store import Store as ZarrStore
    from zarr.core.array import create_codec_pipeline
    from zarr.core.array_spec import ArrayConfig, ArraySpec
    from zarr.core.buffer import Buffer, BufferPrototype, default_buffer_prototype
    from zarr.core.metadata.v3 import ArrayV3Metadata
    from zarr.core.sync import sync
except ImportError as exc:
    raise ImportError(
        "tensogram-zarr requires zarr>=3.1.3. Install with: pip install 'zarr>=3.1.3'"
    ) from exc

_log = logging.getLogger(__name__)

# Characters forbidden in Zarr key path segments.  If a resolved variable
# name contains any of these, they are replaced with "_" to prevent
# the virtual key space from creating spurious nested directories.
_FORBIDDEN_KEY_CHARS = frozenset("/\\")

# The metadata documents of Zarr format 2.  The write path builds the file from
# the ``zarr.json`` documents of format 3, so a format 2 write would be lost.
_ZARR_V2_DOCUMENTS = frozenset({".zgroup", ".zarray", ".zattrs", ".zmetadata"})

# Attribute names that cannot be written: the message's own keys.  The
# ``_tensogram_`` names are the store's: these choose how an array is stored, and
# the others are added when a file is read, so they are accepted only unchanged.
_MESSAGE_KEYS = frozenset({"base", "_extra_", "extra", "_reserved_"})
_ARRAY_SETTINGS = frozenset({"_tensogram_encoding", "_tensogram_filter", "_tensogram_compression"})


class TensogramStore(ZarrStore):
    """Zarr v3 Store backed by a Tensogram ``.tgm`` file.

    Supports read and write modes:

    - **Read** (``mode="r"``): opens an existing ``.tgm`` file and exposes
      each data object as a Zarr array with a single chunk.
    - **Write** (``mode="w"``): creates a new ``.tgm`` file. Chunk data is
      buffered in memory and flushed when the store is closed.
    - **Append** (``mode="a"``): adds one message to the file, with the arrays
      created in the session. What the file holds cannot be changed or removed.

    A store that was closed refuses further writes, and a writable store cannot
    be pickled: in both cases the writes would never reach the file.

    Parameters
    ----------
    path : str
        Path or remote URL (S3, GCS, Azure, HTTP) to the ``.tgm`` file.
        Remote URLs are detected automatically by scheme.
    mode : str
        ``"r"`` for read-only, ``"w"`` for write, ``"a"`` for append.
        Remote URLs only support ``"r"``.
    message_index : int
        Which message to read (default ``0``). Only used in read mode.
    variable_key : str | None
        Dotted metadata path for variable naming (e.g. ``"mars.param"``).
        It names the objects that have it, also those written by this store.
    storage_options : dict[str, Any] | None
        Key-value pairs forwarded to the object store backend for
        remote URLs.  Used for credentials, region, endpoint overrides,
        etc.  Ignored for local files.
    """

    def __init__(
        self,
        path: str,
        *,
        mode: str = "r",
        message_index: int = 0,
        variable_key: str | None = None,
        storage_options: dict[str, Any] | None = None,
    ) -> None:
        if not isinstance(path, str) or not path:
            raise ValueError(f"path must be a non-empty string, got {path!r}")
        if mode not in ("r", "w", "a"):
            raise ValueError(f"invalid mode {mode!r}; expected 'r', 'w', or 'a'")
        if message_index < 0:
            raise ValueError(f"message_index must be >= 0, got {message_index}")
        import tensogram

        is_remote = tensogram.is_remote_url(path)
        if is_remote and mode in ("w", "a"):
            raise ValueError(f"remote URLs do not support mode={mode!r}; use mode='r'")
        read_only = mode == "r"
        super().__init__(read_only=read_only)
        self._path = path
        self._mode = mode
        self._storage_options = storage_options
        self._message_index = message_index
        self._variable_key = variable_key

        self._keys: dict[str, bytes] = {}
        self._variable_names: list[str] = []

        # Remote lazy chunk index: chunk_key -> obj_index.
        # Empty for local reads (chunks go directly into _keys) and writes.
        self._chunk_index: dict[str, int] = {}
        self._file: Any = None

        # Write-path state
        self._write_arrays: dict[str, dict[str, Any]] = {}  # var → zarr_meta
        self._write_chunks: dict[str, bytes] = {}  # "var/c/0/0" → raw bytes
        self._write_group_attrs: dict[str, Any] = {}
        self._closed = False  # what was written has been dealt with

        # Mode "a": the keys and the arrays of the message that was read.
        self._held_keys: frozenset[str] = frozenset()
        self._held_arrays: frozenset[str] = frozenset()

        # Shared with the finalizer, which must not hold the store.
        self._pending = {"dirty": False}
        if not read_only:
            weakref.finalize(self, _report_unwritten, path, self._pending)

    @property
    def _dirty(self) -> bool:
        """Whether something was written that is not in the file yet."""
        return self._pending["dirty"]

    @_dirty.setter
    def _dirty(self, value: bool) -> None:
        self._pending["dirty"] = value

    def __getstate__(self) -> dict[str, Any]:
        if not self.read_only:
            raise TypeError(
                f"cannot pickle a writable TensogramStore ({self._path!r}): writes to "
                "the copy would never reach the file. Write from one process"
            )
        return self.__dict__.copy()

    # ------------------------------------------------------------------
    # Factory methods
    # ------------------------------------------------------------------

    @classmethod
    def open_tgm(
        cls,
        path: str,
        *,
        message_index: int = 0,
        variable_key: str | None = None,
        storage_options: dict[str, Any] | None = None,
    ) -> TensogramStore:
        """Open a ``.tgm`` file as a read-only Zarr store (synchronous).

        This is a convenience wrapper that creates the store, scans the
        file, and returns a ready-to-use instance.
        """
        store = cls(
            path,
            mode="r",
            message_index=message_index,
            variable_key=variable_key,
            storage_options=storage_options,
        )
        store._open_sync()
        return store

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def _open(self) -> None:
        """Open the store and scan the TGM file if in read mode."""
        self._do_open()

    def _open_sync(self) -> None:
        """Synchronous open — avoids async overhead for simple use cases."""
        self._do_open()

    def _do_open(self) -> None:
        """Shared open logic for async and sync paths."""
        if self._is_open:
            raise ValueError("store is already open")
        if self._mode in ("r", "a"):
            self._scan_tgm_file()
        self._is_open = True

    def close(self) -> None:
        """Close the store. Flushes pending writes in write/append mode."""
        flush_failed = False
        try:
            if self._dirty and self._mode in ("w", "a"):
                self._flush_to_tgm()
        except Exception:
            flush_failed = True
            raise
        finally:
            self._file = None
            self._chunk_index.clear()
            if not flush_failed:
                self._keys.clear()
                self._closed = True
            self._is_open = False

    def __enter__(self):
        if not self._is_open:
            self._open_sync()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None:
            try:
                if self._dirty and self._mode in ("w", "a"):
                    self._flush_to_tgm()
            except Exception:
                _log.warning(
                    "flush to %r failed during exception handling; data may be lost",
                    self._path,
                    exc_info=True,
                )
            finally:
                self._file = None
                self._chunk_index.clear()
                self._keys.clear()
                self._closed = True
                self._dirty = False  # said above, if it could not be written
                self._is_open = False
        else:
            self.close()

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def supports_writes(self) -> bool:
        return self._mode in ("w", "a")

    @property
    def supports_deletes(self) -> bool:
        return self._mode in ("w", "a")

    @property
    def supports_listing(self) -> bool:
        return True

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TensogramStore):
            return NotImplemented
        return self._path == other._path and self._mode == other._mode

    def __repr__(self) -> str:
        return f"TensogramStore({self._path!r}, mode={self._mode!r})"

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    async def get(
        self,
        key: str,
        prototype: BufferPrototype,
        byte_range: ByteRequest | None = None,
    ) -> Buffer | None:
        await self._ensure_open()
        return self._get_sync(key, prototype, byte_range)

    def _get_sync(
        self,
        key: str,
        prototype: BufferPrototype,
        byte_range: ByteRequest | None = None,
    ) -> Buffer | None:
        """Synchronous get — the actual implementation."""
        data = self._keys.get(key)
        if data is None and key in self._chunk_index:
            data = self._decode_chunk(key)
        if data is None:
            return None
        if byte_range is not None:
            data = _apply_byte_range(data, byte_range)
        return prototype.buffer.from_bytes(data)

    async def get_partial_values(
        self,
        prototype: BufferPrototype,
        key_ranges: Iterable[tuple[str, ByteRequest | None]],
    ) -> list[Buffer | None]:
        await self._ensure_open()
        return [self._get_sync(key, prototype, br) for key, br in key_ranges]

    async def exists(self, key: str) -> bool:
        await self._ensure_open()
        return key in self._keys or key in self._chunk_index

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    async def set(self, key: str, value: Buffer) -> None:
        self._check_writable()
        if key.rsplit("/", 1)[-1] in _ZARR_V2_DOCUMENTS:
            raise ValueError(
                f"TensogramStore cannot write Zarr format 2 (key {key!r}): nothing would "
                "reach the file. Use zarr_format=3, the default"
            )
        self._check_not_closed()
        await self._ensure_open()
        of_held_array = any(key.startswith(f"{name}/") for name in self._held_arrays)
        if of_held_array and not key.endswith("zarr.json"):
            raise ValueError(
                f"TensogramStore in mode 'a' cannot change the values the file holds "
                f"({key!r}): they would not reach it. Mode 'a' only adds arrays; to change "
                "values, write a new file with mode 'w'"
            )
        data = value.to_bytes()

        # Track array metadata and chunk data for TGM flush.  What would not be
        # written is refused before anything is kept of it.
        if key == "zarr.json":
            meta = deserialize_zarr_json(data)
            if meta.get("node_type") == "array":
                raise ValueError(
                    "TensogramStore writes arrays inside a group, not at its root: give "
                    "the array a name, as in zarr.create_array(store, name='x', ...)"
                )
            _check_group_attributes(meta.get("attributes", {}), self._attributes_of(key))
            self._write_group_attrs = meta.get("attributes", {})
        elif key.endswith("/zarr.json"):
            var_name = key[: -len("/zarr.json")]
            meta = deserialize_zarr_json(data)
            self._check_no_array_in_the_way(var_name, meta.get("node_type"))
            if meta.get("node_type") == "array":
                if not is_array_path(var_name):
                    raise ValueError(
                        f"{var_name!r} cannot name an array of the file: it would not be read "
                        f"back under it. Use at most {MAX_PATH_NAMES} names separated by '/', "
                        f"{MAX_PATH_BYTES} bytes of UTF-8 in all, none of them empty, '.' or "
                        "'..', without backslashes and lone surrogates"
                    )
                if var_name in self._held_arrays:
                    held = deserialize_zarr_json(self._keys[key])
                    if meta.get("shape") != held["shape"]:
                        raise ValueError(
                            f"TensogramStore in mode 'a' cannot resize {var_name!r}, which "
                            "the file holds. Write a new file with mode 'w'"
                        )
                _check_array_metadata(var_name, meta, self._attributes_of(key))
                self._write_arrays[var_name] = meta
            elif meta.get("attributes"):
                raise ValueError(
                    f"attributes of group {var_name!r} would not be written: the file "
                    "has one group. Put them on the root group or on the arrays"
                )
        else:
            # A chunk, under whatever key the array's chunk key encoding gives it
            if not self._belongs_to_an_array(key):
                raise ValueError(
                    f"chunk {key!r} belongs to no array of the store (was it deleted?): it "
                    "would not reach the file"
                )
            self._write_chunks[key] = data

        self._keys[key] = data
        self._dirty = True

    async def set_if_not_exists(self, key: str, value: Buffer) -> None:
        if not await self.exists(key):
            await self.set(key, value)

    async def _set_many(self, values: Iterable[tuple[str, Buffer]]) -> None:
        for key, value in values:
            await self.set(key, value)

    async def delete(self, key: str) -> None:
        self._check_writable()
        self._check_not_closed()
        await self._ensure_open()
        if key in self._held_keys:
            raise ValueError(
                f"TensogramStore in mode 'a' cannot remove or replace what the file holds "
                f"({key!r}): the file would keep it. To change it, write a new file with "
                "mode 'w'"
            )
        self._keys.pop(key, None)
        if key == "zarr.json":
            # Clear stale group attributes to keep flush state consistent
            self._write_group_attrs = {}
        elif key.endswith("/zarr.json"):
            self._write_arrays.pop(key[: -len("/zarr.json")], None)
        self._write_chunks.pop(key, None)
        self._dirty = True

    async def delete_dir(self, prefix: str) -> None:
        """Delete a node and what it holds; inside an array there is nothing to delete.

        To overwrite or delete ``x/c``, Zarr deletes that directory before it
        looks for an array above it.  Under an array are only its chunks, so
        nothing is done: they stay.  It is not an error, because Zarr also does
        this while it replaces ``x`` itself by a group with a child ``c``.
        """
        self._check_writable()
        self._check_not_closed()
        await self._ensure_open()
        if self._array_above(prefix.rstrip("/")) is None:
            await super().delete_dir(prefix)

    def _array_above(self, path: str) -> str | None:
        """The array that ``path`` is inside of, ``None`` if it is in none."""
        arrays = (*self._write_arrays, *self._held_arrays)
        return next((name for name in arrays if path.startswith(f"{name}/")), None)

    def _check_no_array_in_the_way(self, path: str, node_type: str | None) -> None:
        """Refuse a node inside an array, and a group written over one.

        Zarr refuses both in most calls, but ``create_hierarchy(overwrite=True)``
        does them for a new node under an array.  An array that is replaced is
        deleted before anything is written in its place.
        """
        array = self._array_above(path)
        if array is not None:
            raise ValueError(
                f"TensogramStore cannot create {path!r}, which is inside the array {array!r}: "
                "an array holds no groups or arrays"
            )
        if node_type != "array" and (path in self._write_arrays or path in self._held_arrays):
            raise ValueError(
                f"TensogramStore cannot create a group at {path!r}, which is an array. To "
                "replace the array, create the group with overwrite=True"
            )

    def _attributes_of(self, key: str) -> dict[str, Any]:
        """The attributes that the metadata document ``key`` has now."""
        data = self._keys.get(key)
        return {} if data is None else deserialize_zarr_json(data).get("attributes", {})

    def _belongs_to_an_array(self, key: str) -> bool:
        return any(key.startswith(f"{name}/") for name in self._write_arrays)

    def _check_not_closed(self) -> None:
        if self._closed:
            raise ValueError(
                f"TensogramStore({self._path!r}) is closed: nothing written now would reach "
                "the file. Create a new store (mode 'a' adds to the file)"
            )

    # ------------------------------------------------------------------
    # Listing
    # ------------------------------------------------------------------

    def _all_keys(self) -> list[str]:
        return list(self._keys) + list(self._chunk_index)

    async def list(self) -> AsyncIterator[str]:
        await self._ensure_open()
        for key in self._all_keys():
            yield key

    async def list_prefix(self, prefix: str) -> AsyncIterator[str]:
        await self._ensure_open()
        for key in self._all_keys():
            if key.startswith(prefix):
                yield key

    async def list_dir(self, prefix: str) -> AsyncIterator[str]:
        await self._ensure_open()
        if prefix and not prefix.endswith("/"):
            prefix = prefix + "/"

        seen: set[str] = set()
        for key in self._all_keys():
            if not key.startswith(prefix):
                continue
            suffix = key[len(prefix) :]
            slash_pos = suffix.find("/")
            if slash_pos == -1:
                if suffix and suffix not in seen:
                    seen.add(suffix)
                    yield suffix
            else:
                dir_name = suffix[: slash_pos + 1]
                if dir_name not in seen:
                    seen.add(dir_name)
                    yield dir_name

    # ------------------------------------------------------------------
    # Internal: TGM scanning (read path)
    # ------------------------------------------------------------------

    def _scan_tgm_file(self) -> None:
        """Scan the .tgm file and build the virtual key space.

        For local files, all chunk data is decoded eagerly into
        ``_keys``.  For remote files, only metadata is fetched eagerly;
        chunk data is decoded lazily on first access via
        ``_chunk_index``.
        """
        import tensogram

        is_remote = tensogram.is_remote_url(self._path)

        try:
            if is_remote:
                f = tensogram.TensogramFile.open_remote(self._path, self._storage_options or {})
            else:
                f = tensogram.TensogramFile.open(self._path)
        except Exception as exc:
            raise OSError(f"failed to open TGM file {self._path!r}: {exc}") from exc

        if is_remote:
            try:
                self._scan_remote(f)
            except Exception:
                f.__exit__(None, None, None)
                raise
        else:
            msg_count = len(f)
            if msg_count == 0:
                self._keys["zarr.json"] = serialize_zarr_json(
                    {
                        "zarr_format": 3,
                        "node_type": "group",
                        "attributes": {},
                    }
                )
                return

            if self._message_index >= msg_count:
                raise IndexError(
                    f"message_index {self._message_index} out of range "
                    f"(file has {msg_count} message(s))"
                )
            self._scan_local(f)

    def _scan_local(self, f: Any) -> None:
        """Eager scan: read full message and decode all chunks."""
        import tensogram

        with f:
            raw_msg = f.read_message(self._message_index)

        try:
            meta, descriptors = tensogram.decode_descriptors(raw_msg)
        except Exception as exc:
            raise ValueError(
                f"failed to decode message {self._message_index} in {self._path!r}: {exc}"
            ) from exc

        base = meta.base if hasattr(meta, "base") else []
        names = self._resolve_names(descriptors, base)
        self._variable_names = names

        self._add_groups(meta, names)

        for i, (desc, name) in enumerate(zip(descriptors, names, strict=True)):
            per_obj = _array_attributes(base[i]) if i < len(base) else {}
            array_meta = build_array_zarr_json(desc, per_obj)
            self._keys[f"{name}/zarr.json"] = serialize_zarr_json(array_meta)

            try:
                _, _, arr = tensogram.decode_object(raw_msg, i)
            except Exception as exc:
                raise ValueError(
                    f"failed to decode object {i} ({name!r}) "
                    f"in message {self._message_index} of {self._path!r}: {exc}"
                ) from exc
            if arr.dtype.byteorder == ">" or (arr.dtype.byteorder == "=" and _native_is_big()):
                arr = arr.byteswap().view(arr.dtype.newbyteorder("<"))
            chunk_key = _chunk_key_for_shape(desc.shape)
            self._keys[f"{name}/{chunk_key}"] = arr.tobytes()

        if self._mode == "a":
            self._held_keys = frozenset(self._keys)
            self._held_arrays = frozenset(names)

    def _scan_remote(self, f: Any) -> None:
        """Lazy scan: fetch only descriptors, decode chunks on demand."""
        try:
            result = f.file_decode_descriptors(self._message_index)
            meta = result["metadata"]
            descriptors = result["descriptors"]
        except Exception as exc:
            raise ValueError(
                f"failed to decode descriptors for message {self._message_index} "
                f"in {self._path!r}: {exc}"
            ) from exc

        self._file = f

        base = meta.base if hasattr(meta, "base") else []
        names = self._resolve_names(descriptors, base)
        self._variable_names = names

        self._add_groups(meta, names)

        for i, (desc, name) in enumerate(zip(descriptors, names, strict=True)):
            per_obj = _array_attributes(base[i]) if i < len(base) else {}
            array_meta = build_array_zarr_json(desc, per_obj)
            self._keys[f"{name}/zarr.json"] = serialize_zarr_json(array_meta)

            chunk_key = _chunk_key_for_shape(desc.shape)
            self._chunk_index[f"{name}/{chunk_key}"] = i

    def _add_groups(self, meta: Any, names: list[str]) -> None:
        """Add the root group and the groups that nested arrays are in."""
        self._keys["zarr.json"] = serialize_zarr_json(build_group_zarr_json(meta, names))
        nested = serialize_zarr_json({"zarr_format": 3, "node_type": "group", "attributes": {}})
        for group in sorted(_groups_of(names)):
            self._keys[f"{group}/zarr.json"] = nested

    def _resolve_names(self, descriptors: list, base: list) -> list[str]:
        wanted = [
            self._wanted_name(i, desc, base[i] if i < len(base) else {})
            for i, desc in enumerate(descriptors)
        ]
        return _unique_names(wanted)

    def _wanted_name(self, index: int, desc: Any, base_entry: Any) -> str:
        """The name of an object, before names that are taken are told apart.

        It is the path the object was written under, unless ``variable_key``
        names the object.  Without a path, the metadata names it.
        """
        merged_meta = _merge_base_with_desc_params(base_entry, desc)
        key = self._variable_key
        if not (key and has_metadata_value(merged_meta, key)):
            path = self._stored_path(index, base_entry)
            if path is not None:
                return path
        return _sanitize_key_segment(resolve_variable_name(index, merged_meta, None, key))

    def _stored_path(self, index: int, base_entry: Any) -> str | None:
        """The array path in ``base[i]``, ``None`` if it holds none that can be used."""
        if not isinstance(base_entry, dict) or ARRAY_PATH_KEY not in base_entry:
            return None
        path = base_entry[ARRAY_PATH_KEY]
        if is_array_path(path):
            return path
        _log.warning(
            "object %d of %r: %s %.100r is not the path of an array, so the object is named "
            "from its other metadata",
            index,
            self._path,
            ARRAY_PATH_KEY,
            path,
        )
        return None

    def _decode_chunk(self, chunk_key: str) -> bytes | None:
        """Decode a single chunk on demand, caching for repeat access."""
        obj_index = self._chunk_index.get(chunk_key)
        if obj_index is None or self._file is None:
            return None
        result = self._file.file_decode_object(self._message_index, obj_index)
        arr = result["data"]
        if arr.dtype.byteorder == ">" or (arr.dtype.byteorder == "=" and _native_is_big()):
            arr = arr.byteswap().view(arr.dtype.newbyteorder("<"))
        data = arr.tobytes()
        self._keys[chunk_key] = data
        self._chunk_index.pop(chunk_key, None)
        return data

    # ------------------------------------------------------------------
    # Internal: TGM writing (write path)
    # ------------------------------------------------------------------

    def _flush_to_tgm(self) -> None:
        """Assemble buffered data into a TGM message and write to file."""
        # Build global metadata from group attributes.
        # In the free-form metadata model, message-level annotations
        # go into ``_extra_`` (any unknown top-level keys flow there
        # automatically on encode), and per-object metadata goes into
        # ``base`` (list of dicts, one per object).  The wire-format
        # version is NOT included here — it lives in the preamble
        # exclusively (see ``plans/WIRE_FORMAT.md`` §3).
        global_meta: dict[str, Any] = {}
        # Library-managed top-level keys that must not be overwritten
        # by user-provided group attrs.  Note: ``version`` is NOT in
        # this set — it is a free-form key like any other now.
        _reserved_top = {"base", "_extra_", "extra", "_reserved_"}
        clean_attrs = {
            k: v
            for k, v in self._write_group_attrs.items()
            if not k.startswith("_tensogram_") and k not in _reserved_top
        }
        if clean_attrs:
            # Put message-level metadata as extra (unknown keys at top level)
            global_meta.update(clean_attrs)

        # Every chunk that was written has to reach the file with its array.
        strays = [key for key in self._write_chunks if not self._belongs_to_an_array(key)]
        if strays:
            raise ValueError(
                f"chunks {strays} belong to no array of the store: they would not reach the file"
            )

        # Collect arrays ordered by name
        array_names = sorted(self._write_arrays.keys())
        if not array_names and not clean_attrs:
            _log.warning("flush to %r skipped: no arrays registered", self._path)
            return

        descriptors_and_data: list[tuple[dict[str, Any], np.ndarray | bytes]] = []
        base_entries: list[dict[str, Any]] = []

        for var_name in array_names:
            zarr_meta = self._write_arrays[var_name]
            parsed = parse_array_zarr_json(dict(zarr_meta))  # copy to avoid mutation

            shape = parsed["shape"]
            tgm_dtype = parsed["dtype"]

            # Use the proper TGM→NumPy dtype mapping (handles bfloat16 etc.)
            try:
                np_dtype = tgm_dtype_to_numpy(tgm_dtype)
            except ValueError as exc:
                raise ValueError(f"unsupported dtype for variable {var_name!r}: {exc}") from exc

            metadata = _array_metadata(var_name, zarr_meta)
            chunk_shape = _regular_chunk_shape(var_name, metadata)
            only_key = _only_chunk_key(var_name, metadata, shape)
            chunk_data = _find_chunk_data(var_name, self._write_chunks, only_key)
            if chunk_data is None and only_key:
                # In mode "a" it may be a chunk that the file already holds.
                chunk_data = self._keys.get(only_key)

            if chunk_data is None:
                # Zarr stores no chunk that holds only the fill value, and none
                # for an array never written: every element is the fill value.
                arr = np.full(shape, metadata.fill_value, dtype=np_dtype)
            else:
                _check_single_chunk(var_name, chunk_shape, shape)
                codecs = [codec.get("name") for codec in zarr_meta.get("codecs", [])]
                if codecs in ([], ["bytes"]):
                    byte_order = parsed.get("byte_order", "little")
                    values = _values_of_bytes(
                        var_name, chunk_shape, np_dtype, byte_order, chunk_data
                    )
                else:
                    values = _decode_with_zarr_codecs(var_name, metadata, chunk_shape, chunk_data)
                # A chunk may be larger than the array.
                within = tuple(slice(size) for size in shape)
                arr = np.asarray(values[within], dtype=np_dtype, order="C")
            desc_dict: dict[str, Any] = {
                "type": "ntensor",
                "shape": list(arr.shape),
                "dtype": tgm_dtype,
                "byte_order": "little",
                "encoding": parsed.get("encoding", "none"),
                "filter": parsed.get("filter", "none"),
                "compression": parsed.get("compression", "none"),
            }

            descriptors_and_data.append((desc_dict, arr))

            base_entry: dict[str, Any] = {}
            if parsed.get("attrs"):
                # Filter out _reserved_ — the encoder auto-populates it
                # and user-set values would collide.
                base_entry.update({k: v for k, v in parsed["attrs"].items() if k != "_reserved_"})
            if dimension_names := _dimension_names(zarr_meta):
                base_entry["dim_names"] = dimension_names
            base_entry[ARRAY_PATH_KEY] = var_name
            base_entries.append(base_entry)

        if base_entries:
            global_meta["base"] = base_entries

        if self._mode == "a":
            _append_or_leave(self._path, global_meta, descriptors_and_data)
        else:
            _replace_or_leave(self._path, global_meta, descriptors_and_data)

        self._dirty = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _filter_reserved(entry: dict) -> dict:
    """Return a base entry dict with the ``_reserved_`` key removed."""
    if not isinstance(entry, dict):
        return {}
    return {k: v for k, v in entry.items() if k != "_reserved_"}


def _array_attributes(entry: dict) -> dict:
    """What a base entry says about its array, but for the keys that are not attributes."""
    attributes = _filter_reserved(entry)
    attributes.pop(ARRAY_PATH_KEY, None)
    return attributes


def _groups_of(names: list[str]) -> set[str]:
    """The paths of the groups that the arrays of these paths are in."""
    return {name[:end] for name in names for end, char in enumerate(name) if char == "/"}


def _unique_names(wanted: list[str]) -> list[str]:
    """Give every object a name of its own, so that none hides another.

    A name that an earlier object or a group has gets the next suffix ``_1``,
    ``_2``, ... that no object or group asks for.
    """
    groups = _groups_of(wanted)
    asked = groups.union(wanted)
    taken = set(groups)
    last_suffix: dict[str, int] = {}
    names = []
    for name in wanted:
        unique = name
        if unique in taken:
            number = last_suffix.get(name, 0)
            while unique in taken or unique in asked:
                number += 1
                unique = f"{name}_{number}"
            last_suffix[name] = number
        taken.add(unique)
        names.append(unique)
    return names


def _merge_base_with_desc_params(base_entry: Any, desc: Any) -> dict:
    """Combine ``base[i]`` (filtered) with ``desc.params``; base wins same-key.

    Mirrors ``tensogram_xarray.scanner._merge_per_object_meta``.  Used only
    for variable-name resolution so that naming-chain keys accidentally
    placed in the descriptor dict (see issue #67) are still surfaced.
    Array attributes continue to use ``base[i]`` alone — descriptor params
    remain available under the ``_tensogram_params`` prefix.
    """
    result = _filter_reserved(base_entry)
    params = getattr(desc, "params", None)
    if params and isinstance(params, dict):
        for k, v in params.items():
            if k not in result:
                result[k] = v
    return result


def _apply_byte_range(data: bytes, byte_range: ByteRequest) -> bytes:
    """Apply a Zarr ByteRequest to raw bytes."""
    if isinstance(byte_range, RangeByteRequest):
        return data[byte_range.start : byte_range.end]
    if isinstance(byte_range, OffsetByteRequest):
        return data[byte_range.offset :]
    if isinstance(byte_range, SuffixByteRequest):
        if byte_range.suffix <= 0:
            return b""
        return data[-byte_range.suffix :]
    raise TypeError(f"unsupported ByteRequest type: {type(byte_range).__name__}")


def _find_chunk_data(
    var_name: str, chunks: dict[str, bytes], only_key: str | None = None
) -> bytes | None:
    """Find the single chunk data for a variable in the write buffer.

    Matches any key under ``<var_name>/`` but its ``zarr.json``: the key of a
    chunk depends on the array's chunk key encoding.  Since we only support
    single-chunk arrays, there must be at most one match, and with ``only_key``
    it must be that one (``""`` for an array without values, which has none).

    Raises
    ------
    ValueError
        If multiple chunk keys are found for the same variable (Tensogram
        only supports single-chunk arrays).
    """
    prefix = f"{var_name}/"
    matches = [
        (key, data)
        for key, data in chunks.items()
        if key.startswith(prefix) and key != f"{prefix}zarr.json"
    ]
    if not matches:
        return None
    if len(matches) > 1:
        keys = [m[0] for m in matches]
        raise ValueError(
            f"variable {var_name!r} has {len(matches)} chunk keys {keys}; "
            f"TensogramStore only supports single-chunk arrays: create it with chunks=shape"
        )
    key, data = matches[0]
    if only_key is not None and key != only_key:
        raise ValueError(
            f"array {var_name!r} has the chunk {key!r}, which is not the one chunk of a "
            "single-chunk array: create it with chunks=shape, and leave no chunk outside "
            "it (resize with delete_outside_chunks=True)"
        )
    return data


def _flush_to_disk(path: str) -> None:
    """Wait until what was written is on disk: a full one may only say so here."""
    with open(path, "rb+") as file:
        os.fsync(file.fileno())


def _existing_file(path: str, flags: int) -> int:
    """An ``opener`` that does not create the file."""
    return os.open(path, flags & ~os.O_CREAT)


def _append_or_leave(path: str, global_meta: dict[str, Any], objects: list) -> None:
    """Append one message to the file, or leave the file as it was.

    Another writer may append while this one works, so the file is cut back only
    when what was added since our write began is the start of our own message.
    """
    import tensogram

    # Encoded before the file is touched.  NaN and infinities are values of a
    # Zarr array like any other.
    message = tensogram.encode(global_meta, objects, allow_nan=True, allow_inf=True)
    with open(path, "a+b", buffering=0, opener=_existing_file) as file:
        size = os.fstat(file.fileno()).st_size
        try:
            rest = memoryview(message)
            while rest:
                rest = rest[file.write(rest) :]
            os.fsync(file.fileno())
        except BaseException as exc:
            try:
                taken_back = _cut_back(file, size, message)
            except OSError:
                taken_back = False
            if not taken_back:
                exc.add_note(
                    f"{path!r} was left as it is: what follows its first {size} bytes is "
                    "not only this store's message, or could not be removed"
                )
            raise


def _cut_back(file: io.FileIO, size: int, message: bytes) -> bool:
    """Remove what a failed write added after ``size``, if all of it is ours."""
    added = file.seek(0, os.SEEK_END) - size
    if not 0 <= added <= len(message):
        return False
    file.seek(size)
    if not message.startswith(file.readall()):
        return False
    file.truncate(size)
    return True


def _target_of(path: str) -> str:
    """The file that writing ``path`` writes, as the system reads the path.

    Missing folders of a new file are made, as ``TensogramFile.create`` does,
    unless the path goes back up (``..``) from one of them.
    """
    try:
        os.stat(path)
        return os.path.realpath(path, strict=True)
    except FileNotFoundError:
        pass
    if os.path.islink(path):  # to a file that is not there yet
        return _target_of(os.path.join(os.path.dirname(path), os.readlink(path)))
    folder, name = os.path.split(path)
    if not name:
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), path)
    folder = folder or "."
    if ".." not in Path(folder).parts:
        os.makedirs(folder, exist_ok=True)
    return os.path.join(os.path.realpath(folder, strict=True), name)


def _replace_or_leave(path: str, global_meta: dict[str, Any], objects: list) -> None:
    """Write a file of one message in place of ``path``, or leave ``path`` as it was.

    The message goes to a temporary file in the same folder, which takes the
    place of the old one only when it is complete and on disk.  As when a file
    is overwritten, a symbolic link stays a link, a file without write
    permission is refused, and the permissions and, where the system allows,
    the owner and group stay.
    """
    import tensogram

    target = _target_of(path)
    try:
        old = os.stat(target)
    except FileNotFoundError:
        old = None
    if old is not None:
        if not stat.S_ISREG(old.st_mode):
            raise OSError(f"cannot write {path!r}: it is not a regular file")
        if not os.access(target, os.W_OK):
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), path)

    folder, name = os.path.split(target)
    temporary = os.path.join(folder, f".{name[:64]}.{uuid.uuid4().hex}.tmp")
    try:
        if old is not None:
            # Never open to more than the old file while it is written.
            permissions = stat.S_IMODE(old.st_mode) | stat.S_IWUSR
            os.close(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, permissions))
        with tensogram.TensogramFile.create(temporary) as file:
            file.append(global_meta, objects, allow_nan=True, allow_inf=True)
        if old is not None and hasattr(os, "chown"):
            try:
                os.chown(temporary, old.st_uid, old.st_gid)
            except OSError:  # only the owner may be out of reach
                with contextlib.suppress(OSError):
                    os.chown(temporary, -1, old.st_gid)
        _flush_to_disk(temporary)
        if old is not None:
            os.chmod(temporary, stat.S_IMODE(old.st_mode))
        os.replace(temporary, target)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.remove(temporary)
        raise


def _report_unwritten(path: str, pending: dict[str, bool]) -> None:
    """Say that a store was dropped with writes that no file has."""
    if pending["dirty"]:
        _log.error(
            "what was written to TensogramStore(%r) never reached the file: the store was "
            "not closed, or closing it failed",
            path,
        )


def _check_attribute(owner: str, name: str, value: Any, before: dict[str, Any]) -> None:
    """Refuse an attribute that would not be written as it is."""
    if name in _MESSAGE_KEYS:
        raise ValueError(
            f"{owner} attribute {name!r} would not be written: the store uses that name "
            "itself. Rename it"
        )
    if name.startswith("_tensogram_") and not (name in before and before[name] == value):
        raise ValueError(
            f"{owner} attribute {name!r} would not be written: the store adds it when it "
            "reads a file, and a new file gets its own. Remove it"
        )


def _check_group_attributes(attrs: dict[str, Any], before: dict[str, Any]) -> None:
    """Refuse root group attributes that the flush would leave out."""
    for name, value in attrs.items():
        _check_attribute("group", name, value, before)


def _check_array_metadata(
    var_name: str, zarr_meta: dict[str, Any], before: dict[str, Any]
) -> None:
    """Refuse an array that the flush could not write as it is."""
    grid = zarr_meta.get("chunk_grid", {}).get("name", "regular")
    if grid != "regular":
        raise ValueError(
            f"array {var_name!r} has a {grid!r} chunk grid, which TensogramStore does not "
            "support: create it with chunks=shape"
        )
    attrs = zarr_meta.get("attributes", {})
    for name, value in attrs.items():
        if name not in _ARRAY_SETTINGS:
            _check_attribute(f"array {var_name!r}", name, value, before)
    dimension_names = _dimension_names(zarr_meta)
    if dimension_names and attrs.get("dim_names", dimension_names) != dimension_names:
        raise ValueError(
            f"array {var_name!r} has dimension_names {dimension_names} and an attribute "
            f"dim_names {attrs['dim_names']}: the file holds one of them. Drop the attribute"
        )


def _dimension_names(zarr_meta: dict[str, Any]) -> list[str | None] | None:
    """The array's dimension names, ``None`` when it names none."""
    names = zarr_meta.get("dimension_names")
    if not names or all(name is None for name in names):
        return None
    return list(names)


def _array_metadata(var_name: str, zarr_meta: dict[str, Any]) -> ArrayV3Metadata:
    """The array's metadata as Zarr itself reads it."""
    try:
        return ArrayV3Metadata.from_dict(dict(zarr_meta))
    except Exception as exc:
        raise ValueError(f"cannot read the metadata of array {var_name!r}: {exc}") from exc


def _regular_chunk_shape(var_name: str, metadata: ArrayV3Metadata) -> tuple[int, ...]:
    """The chunk shape of a regular grid; other grids are refused."""
    chunk_shape = getattr(metadata.chunk_grid, "chunk_shape", None)
    if chunk_shape is None:
        raise ValueError(
            f"array {var_name!r} has a chunk grid that TensogramStore does not support: "
            "create it with chunks=shape"
        )
    return chunk_shape


def _only_chunk_key(var_name: str, metadata: ArrayV3Metadata, shape: list[int]) -> str:
    """The key of the one chunk of a single-chunk array, ``""`` if it has no values."""
    if 0 in shape:
        return ""
    return f"{var_name}/{metadata.chunk_key_encoding.encode_chunk_key((0,) * len(shape))}"


def _check_single_chunk(var_name: str, chunk_shape: tuple[int, ...], shape: list[int]) -> None:
    """Refuse the chunk of an array whose grid has more than one.

    The other chunks may be missing because they hold the fill value, and one
    chunk can have as many bytes as the whole array without being it.
    """
    if any(chunk < size for chunk, size in zip(chunk_shape, shape, strict=True)):
        raise ValueError(
            f"array {var_name!r} has chunks of shape {chunk_shape}, smaller than its shape "
            f"{tuple(shape)}; TensogramStore only supports single-chunk arrays: create it "
            "with chunks=shape"
        )


def _values_of_bytes(
    var_name: str,
    chunk_shape: tuple[int, ...],
    np_dtype: np.dtype,
    byte_order: str,
    chunk_data: bytes,
) -> np.ndarray:
    """The values of a chunk that no codec but ``bytes`` has touched."""
    n_elements = math.prod(chunk_shape)
    expected_bytes = n_elements * np_dtype.itemsize
    if len(chunk_data) != expected_bytes:
        raise ValueError(
            f"chunk data for {var_name!r}: expected {expected_bytes} bytes "
            f"({n_elements} elements x {np_dtype.itemsize} bytes/element), "
            f"got {len(chunk_data)}"
        )
    stored = np_dtype.newbyteorder(">" if byte_order == "big" else "<")
    return np.frombuffer(chunk_data, dtype=stored).reshape(chunk_shape)


def _decode_with_zarr_codecs(
    var_name: str,
    metadata: ArrayV3Metadata,
    chunk_shape: tuple[int, ...],
    chunk_data: bytes,
) -> np.ndarray:
    """Undo the array's codecs (compressors, filters, sharding) with Zarr's own."""
    prototype = default_buffer_prototype()
    spec = ArraySpec(
        shape=chunk_shape,
        dtype=metadata.data_type,
        fill_value=metadata.fill_value,
        config=ArrayConfig.from_dict({}),
        prototype=prototype,
    )
    pipeline = create_codec_pipeline(metadata)
    try:
        [chunk] = sync(pipeline.decode([(prototype.buffer.from_bytes(chunk_data), spec)]))
    except Exception as exc:
        raise ValueError(f"cannot decode the chunk of {var_name!r}: {exc}") from exc
    return chunk.as_numpy_array()


def _chunk_key_for_shape(shape: list[int] | tuple[int, ...]) -> str:
    """Build the Zarr v3 chunk key for a single-chunk array.

    For a 2-D array the key is ``c/0/0``, for 3-D ``c/0/0/0``, etc.
    Scalar arrays (ndim=0) use ``c``.
    """
    return "/".join(["c", *("0" for _ in shape or ())])


def _sanitize_key_segment(name: str) -> str:
    """Replace forbidden characters in a Zarr key segment.

    Slashes and backslashes would create unintended directory nesting
    in the virtual key space.  Replace them with underscores.  Empty
    names fall back to ``_``.
    """
    if not name:
        return "_"
    return "".join("_" if ch in _FORBIDDEN_KEY_CHARS else ch for ch in name)


def _native_is_big() -> bool:
    """Check if the native byte order is big-endian."""
    return sys.byteorder == "big"
