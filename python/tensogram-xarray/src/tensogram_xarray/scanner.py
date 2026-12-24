# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""File scanner: extract metadata from all messages/objects without decoding payloads.

The scanner opens a ``.tgm`` file via ``tensogram.TensogramFile``, reads each
message's metadata, and builds an index of per-object metadata dicts that
downstream merge/split logic can consume.

Per-object metadata is read from ``meta.base[i]`` (with ``_reserved_``
filtered out) and supplemented by ``desc.params`` as fallback.
Message-level metadata comes from ``meta.extra``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

from tensogram_xarray.mapping import strip_structural_keys

# The ``_reserved_`` key in base entries is populated by the encoder
# with tensor info (ndim, shape, strides, dtype).  It must be excluded
# from application-level metadata used for grouping and variable naming.
RESERVED_KEY = "_reserved_"

#: Prefixes of the descriptor parameters that say how a payload is stored
#: (``sp_reference_value``, ``szip_block_offsets``, …).  Their values depend
#: on the data, so they never tell which array an object is.
STORAGE_PARAM_PREFIXES = ("sp_", "szip_", "shuffle_", "blosc2_", "zfp_", "sz3_", "zstd_", "lz4_")


@dataclass
class ObjectInfo:
    """Metadata for a single data object within a message."""

    msg_index: int
    obj_index: int
    ndim: int
    shape: tuple[int, ...]
    dtype: str
    descriptor: Any  # tensogram.DataObjectDescriptor
    per_object_meta: dict[str, Any]  # from meta.base[i] (filtered)
    common_meta: dict[str, Any]  # from meta.extra
    storage_keys: frozenset[str] = frozenset()  # keys of per_object_meta about storage

    @property
    def identity_meta(self) -> dict[str, Any]:
        """:attr:`flat_meta` without structural hints and storage parameters.

        This is what says which array, and which part of it, an object is.
        """
        return {k: v for k, v in self.flat_meta.items() if k not in self.storage_keys}

    @property
    def merged_meta(self) -> dict[str, Any]:
        """Return common + per-object metadata merged (per-object wins).

        Nested maps are merged key by key, so a per-object ``mars`` map such
        as ``{"param": "167"}`` adds to a message-level ``mars`` map holding
        ``date`` and ``step`` instead of replacing it.
        """
        return deep_merge(self.common_meta, self.per_object_meta)

    @property
    def flat_meta(self) -> dict[str, Any]:
        """:attr:`merged_meta` with nested maps flattened to dotted keys (``mars.step``).

        Structural hints are left out first: a ``{size: name}``
        ``dim_names`` map is a hint, not metadata keys ``dim_names.<size>``.
        """
        return flatten_meta(strip_structural_keys(self.merged_meta))


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Merge *override* into a copy of *base*, recursing into maps present in both."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def flatten_meta(meta: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten nested maps to dotted keys; lists and scalars are leaves.

    An empty map is kept as a leaf so that its key is not lost.
    """
    flat: dict[str, Any] = {}
    for key, value in meta.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict) and value:
            flat.update(flatten_meta(value, f"{name}."))
        else:
            flat[name] = value
    return flat


@dataclass
class FileIndex:
    """Index over all messages and objects in a ``.tgm`` file."""

    file_path: str
    objects: list[ObjectInfo] = field(default_factory=list)

    @property
    def message_count(self) -> int:
        if not self.objects:
            return 0
        return max(o.msg_index for o in self.objects) + 1


def _desc_params(desc: Any) -> dict[str, Any]:
    """Extract per-object metadata from a descriptor's params."""
    params = getattr(desc, "params", None)
    if params and isinstance(params, dict):
        return dict(params)
    return {}


def _base_entry_from_meta(meta: Any, obj_index: int) -> dict[str, Any]:
    """Extract per-object metadata from ``meta.base[obj_index]``.

    The ``_reserved_`` key is filtered out since it contains
    encoder-populated tensor info (ndim, shape, strides, dtype).
    """
    base = getattr(meta, "base", None)
    if base and isinstance(base, list) and obj_index < len(base):
        entry = base[obj_index]
        if isinstance(entry, dict):
            return {k: v for k, v in entry.items() if k != RESERVED_KEY}
    return {}


def _merge_per_object_meta(meta: Any, obj_index: int, desc: Any) -> dict[str, Any]:
    """Build per-object metadata from base entry + descriptor params.

    Base entry takes priority; descriptor params fill in any missing keys.
    """
    result = _base_entry_from_meta(meta, obj_index)
    for k, v in _desc_params(desc).items():
        if k not in result:
            result[k] = v
    return result


def _storage_keys(meta: Any, obj_index: int, desc: Any) -> frozenset[str]:
    """Keys that :func:`_merge_per_object_meta` took from the storage parameters."""
    params = _desc_params(desc).keys() - _base_entry_from_meta(meta, obj_index).keys()
    return frozenset(k for k in params if k.startswith(STORAGE_PARAM_PREFIXES))


def _extra_from_meta(meta: Any) -> dict[str, Any]:
    """Extract message-level metadata from ``meta.extra``."""
    result: dict[str, Any] = {}
    extra = getattr(meta, "extra", None)
    if extra and isinstance(extra, dict):
        result.update(extra)
    return result


def scan_file(
    file_path: str,
    storage_options: dict[str, Any] | None = None,
) -> FileIndex:
    """Scan a ``.tgm`` file and return a :class:`FileIndex`.

    Decodes each message to get descriptors, per-object metadata
    (from ``meta.base`` and ``desc.params``), and extra metadata.

    Parameters
    ----------
    file_path
        Path or remote URL to the ``.tgm`` file.
    storage_options
        Key-value pairs forwarded to the object store backend for
        remote URLs.  Ignored for local files.
    """
    import tensogram

    is_remote = tensogram.is_remote_url(file_path)
    resolved = file_path if is_remote else os.path.abspath(file_path)
    index = FileIndex(file_path=resolved)

    if is_remote:
        f = tensogram.TensogramFile.open_remote(resolved, storage_options or {})
    else:
        f = tensogram.TensogramFile.open(resolved)

    with f:
        n_messages = len(f)
        for msg_idx in range(n_messages):
            # Metadata and descriptor frames only: the payloads stay on disk.
            result = f.file_decode_descriptors(msg_idx)
            meta = result["metadata"]
            descriptors = result["descriptors"]

            extra = _extra_from_meta(meta)

            for obj_idx, desc in enumerate(descriptors):
                per_obj = _merge_per_object_meta(meta, obj_idx, desc)
                shape = tuple(desc.shape)
                info = ObjectInfo(
                    msg_index=msg_idx,
                    obj_index=obj_idx,
                    ndim=desc.ndim,
                    shape=shape,
                    dtype=desc.dtype,
                    descriptor=desc,
                    per_object_meta=per_obj,
                    common_meta=dict(extra),
                    storage_keys=_storage_keys(meta, obj_idx, desc),
                )
                index.objects.append(info)

    return index


def scan_message(raw_msg: bytes) -> list[ObjectInfo]:
    """Scan a single in-memory message and return :class:`ObjectInfo` list."""
    import tensogram

    meta = tensogram.decode_metadata(raw_msg)
    extra = _extra_from_meta(meta)

    _, descriptors = tensogram.decode_descriptors(raw_msg)

    result: list[ObjectInfo] = []
    for obj_idx, desc in enumerate(descriptors):
        per_obj = _merge_per_object_meta(meta, obj_idx, desc)
        shape = tuple(desc.shape)
        info = ObjectInfo(
            msg_index=0,
            obj_index=obj_idx,
            ndim=desc.ndim,
            shape=shape,
            dtype=desc.dtype,
            descriptor=desc,
            per_object_meta=per_obj,
            common_meta=dict(extra),
            storage_keys=_storage_keys(meta, obj_idx, desc),
        )
        result.append(info)

    return result
