# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""The ``compression_backend`` of the streaming encoders reaches the core.

Only ``"auto"`` consults ``TENSOGRAM_COMPRESSION_BACKEND``, so with an unusable
value in it an explicit choice still writes and ``"auto"`` is refused.  The
value is read once per process, hence the child process.
"""

# pyright: basic, reportAttributeAccessIssue=false, reportMissingTypeStubs=false

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest
import tensogram

_CHILD = """
import asyncio
import numpy as np
import tensogram

descriptor = {"type": "ntensor", "shape": [256], "dtype": "float32", "compression": "zstd"}
data = np.arange(256, dtype=np.float32)


def sync(**kwargs):
    enc = tensogram.StreamingEncoder({}, **kwargs)
    enc.write_object(descriptor, data)


def asynchronous(**kwargs):
    async def write():
        enc = await tensogram.AsyncStreamingEncoder.create({}, **kwargs)
        await enc.write_object(descriptor, data)

    asyncio.run(write())


for write in (sync, asynchronous):
    for kwargs in ({}, {"compression_backend": "auto"},
                   {"compression_backend": "ffi"}, {"compression_backend": "pure"}):
        try:
            write(**kwargs)
            outcome = "written"
        except Exception as error:
            if "TENSOGRAM_COMPRESSION_BACKEND" not in str(error):
                raise
            outcome = "refused"
        print(write.__name__, kwargs.get("compression_backend", "default"), outcome)
"""


def test_an_explicit_backend_overrides_the_environment():
    env = {**os.environ, "TENSOGRAM_COMPRESSION_BACKEND": "not-a-backend"}
    child = subprocess.run(
        [sys.executable, "-c", _CHILD],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert child.returncode == 0, child.stderr
    assert child.stdout.splitlines() == [
        f"{encoder} {backend} {outcome}"
        for encoder in ("sync", "asynchronous")
        for backend, outcome in (
            ("default", "refused"),
            ("auto", "refused"),
            ("ffi", "written"),
            ("pure", "written"),
        )
    ]


def _zstd_payload(backend: str) -> bytes:
    enc = tensogram.StreamingEncoder({}, compression_backend=backend)
    enc.write_object(
        {"type": "ntensor", "shape": [256], "dtype": "float32", "compression": "zstd"},
        np.arange(256, dtype=np.float32),
    )
    return next(f.payload for f in tensogram.frames(enc.finish()) if f.is_data_object)


def test_a_backend_that_is_not_built_in_is_replaced_by_the_one_that_is():
    features = {f["name"]: f["state"] for f in tensogram.doctor()["features"]}
    if features["zstd-pure"] != "off":
        pytest.skip("both zstd implementations are built into this module")
    # The frame payload ends with the CBOR descriptor, which is the same too.
    assert _zstd_payload("pure") == _zstd_payload("ffi")
