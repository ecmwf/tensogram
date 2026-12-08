# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""xarray backend entry point for tensogram ``.tgm`` files.

Registers ``engine="tensogram"`` with xarray via the ``xarray.backends``
entry point in ``pyproject.toml``.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from typing import Any

import xarray as xr
from xarray.backends import BackendEntrypoint

from tensogram_xarray.store import TensogramDataStore


class TensogramBackendEntrypoint(BackendEntrypoint):
    """Open tensogram ``.tgm`` files as xarray Datasets.

    Usage::

        import xarray as xr

        # Simple open (single message, generic dim names)
        ds = xr.open_dataset("file.tgm", engine="tensogram")

        # With user-specified dimension names
        ds = xr.open_dataset("file.tgm", engine="tensogram",
                             dim_names=["latitude", "longitude"])

        # With variable naming from metadata
        ds = xr.open_dataset("file.tgm", engine="tensogram",
                             variable_key="mars.param")
    """

    description = "Open tensogram .tgm files in xarray"
    url = "https://github.com/ecmwf/tensogram"

    def open_dataset(  # type: ignore[override]
        self,
        filename_or_obj: str | os.PathLike,
        *,
        drop_variables: Iterable[str] | None = None,
        dim_names: Sequence[str] | None = None,
        variable_key: str | None = None,
        message_index: int = 0,
        merge_objects: bool = False,
        range_threshold: float = 0.5,
        storage_options: dict[str, Any] | None = None,
        verify_hash: bool = False,
    ) -> xr.Dataset:
        """Open a single tensogram message as an :class:`xr.Dataset`.

        Parameters
        ----------
        filename_or_obj
            Path to a ``.tgm`` file.
        drop_variables
            Variable names to exclude from the Dataset.
        dim_names
            Explicit dimension names for data variables. Must have exactly
            as many entries as the tensor has axes.
        variable_key
            Dotted metadata path (e.g. ``"mars.param"``) whose value at each
            data object becomes the xarray variable name.
        message_index
            Which message to open when the file contains multiple messages.
        merge_objects
            If *True*, open all messages with :func:`open_datasets`, which
            stacks objects along the metadata keys that vary.  The objects
            must form one Dataset; if they form several (objects of
            different shapes, say), a :class:`ValueError` names them.  When
            *False* (default), only the message at *message_index* is
            opened.
        range_threshold
            Maximum fraction of total array elements (0.0-1.0) for which
            partial ``decode_range()`` is used instead of a full
            ``decode_object()``.  Default ``0.5`` (50%).
        storage_options
            Key-value pairs forwarded to the object store backend when
            the path is a remote URL.  Ignored for local files.
        verify_hash
            When *True*, every full ``decode_object`` (or
            ``file_decode_object``) call materialised by this Dataset's
            lazy backing arrays is verified against its inline xxh3
            hash; ``MissingHashError`` / ``HashMismatchError`` from
            the underlying tensogram bindings propagate to the
            caller's first read.

            **Caveat — partial-range fast path is unverified.**  Per
            the decode-time verification contract (see
            ``plans/DESIGN.md`` §"Integrity Hashing" and
            ``plans/WIRE_FORMAT.md`` §11.1), ``decode_range`` reads
            only a slice of the encoded payload and cannot meaningfully
            verify a whole-frame hash.  When ``verify_hash=True`` and
            the lazy reader chooses ``file_decode_range`` (because
            the requested slice is below ``range_threshold``), no
            verification happens for that read.  Set
            ``range_threshold=0`` to force every read through the
            full-decode path if you need consistent integrity
            coverage.

        Returns
        -------
        xr.Dataset
        """
        file_path = str(filename_or_obj)

        if message_index < 0:
            msg = f"message_index must be >= 0, got {message_index}"
            raise ValueError(msg)

        if merge_objects:
            # Delegate to open_datasets and return the first result.
            from tensogram_xarray.merge import open_datasets

            datasets = open_datasets(
                file_path,
                dim_names=dim_names,
                variable_key=variable_key,
                range_threshold=range_threshold,
                storage_options=storage_options,
                verify_hash=verify_hash,
            )
            if not datasets:
                return xr.Dataset()
            if len(datasets) > 1:
                sizes = [dict(ds.sizes) for ds in datasets]
                for ds in datasets:
                    ds.close()
                msg = (
                    f"{file_path}: the objects form {len(datasets)} Datasets ({sizes}), not one; "
                    "use tensogram_xarray.open_datasets() for all of them, or "
                    "message_index= for one message"
                )
                raise ValueError(msg)
            (ds,) = datasets
            if drop_variables:
                merged = ds
                ds = merged.drop_vars(list(drop_variables), errors="ignore")
                ds.set_close(merged.close)  # drop_vars does not keep it
            return ds

        store = TensogramDataStore(
            file_path=file_path,
            msg_index=message_index,
            dim_names=dim_names,
            variable_key=variable_key,
            range_threshold=range_threshold,
            storage_options=storage_options,
            verify_hash=verify_hash,
        )

        drop_set = set(drop_variables) if drop_variables else None
        ds = store.build_dataset(drop_variables=drop_set)
        ds.set_close(store.close)
        return ds

    def guess_can_open(self, filename_or_obj: str) -> bool:  # type: ignore[override]
        """Return *True* for files with ``.tgm`` extension."""
        try:
            _, ext = os.path.splitext(filename_or_obj)
        except (TypeError, AttributeError):
            return False
        return ext.lower() == ".tgm"
