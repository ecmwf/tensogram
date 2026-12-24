# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""Every function that takes ``threads`` also takes ``parallel_threshold_bytes``.

The threshold decides whether the thread budget is used at all, so it never
changes a result: ``0`` always uses the budget, a huge value never does.
"""

# pyright: basic, reportAttributeAccessIssue=false, reportMissingTypeStubs=false

from __future__ import annotations

import numpy as np
import pytest
import tensogram

_N = 1024
_DESCRIPTOR = {
    "type": "ntensor",
    "shape": [_N],
    "dtype": "float64",
    # A codec that range decoding can read.
    "compression": "blosc2",
}
_DATA = np.arange(_N, dtype=np.float64)
_META = {"base": [{}]}
_RAW_DESCRIPTOR = {**_DESCRIPTOR, "compression": "none"}

THRESHOLDS = [None, 0, 2**40]


def _message() -> bytes:
    return tensogram.encode(_META, [(_DESCRIPTOR, _DATA)])


def _check(values) -> None:
    np.testing.assert_array_equal(values, _DATA)


@pytest.mark.parametrize("threshold", THRESHOLDS)
def test_buffer_functions(threshold):
    kwargs = {"threads": 2, "parallel_threshold_bytes": threshold}
    msg = tensogram.encode(_META, [(_DESCRIPTOR, _DATA)], **kwargs)
    _check(tensogram.decode(msg, **kwargs).objects[0][1])
    _check(tensogram.decode_object(msg, 0, **kwargs)[2])
    _check(tensogram.decode_range(msg, 0, [(0, _N)], join=True, **kwargs))
    _check(tensogram.decode_with_masks(msg, **kwargs)[1][0][1])
    _check(next(iter(tensogram.objects(msg, **kwargs)))[1])

    pre = tensogram.encode_pre_encoded(_META, [(_RAW_DESCRIPTOR, _DATA.tobytes())], **kwargs)
    descriptor = tensogram.decode_descriptors(pre)[1][0]
    _check(
        tensogram.decode_range_from_payload(
            descriptor, _DATA.tobytes(), [(0, _N)], join=True, **kwargs
        )
    )


@pytest.mark.parametrize("threshold", THRESHOLDS)
def test_streaming_encoders_and_file(threshold, tmp_path):
    kwargs = {"threads": 2, "parallel_threshold_bytes": threshold}
    enc = tensogram.StreamingEncoder(_META, **kwargs)
    enc.write_object(_DESCRIPTOR, _DATA)
    _check(tensogram.decode(enc.finish()).objects[0][1])

    path = str(tmp_path / "threshold.tgm")
    with tensogram.TensogramFile.create(path) as f:
        f.append(_META, [(_DESCRIPTOR, _DATA)], **kwargs)
    with tensogram.TensogramFile.open(path) as f:
        _check(f.decode_message(0, **kwargs).objects[0][1])
        _check(f.file_decode_object(0, 0, **kwargs)["data"])
        _check(f.file_decode_range(0, 0, [(0, _N)], join=True, **kwargs))


@pytest.mark.parametrize("threshold", THRESHOLDS)
def test_remote_batches(threshold, serve_tgm_bytes):
    kwargs = {"threads": 2, "parallel_threshold_bytes": threshold}
    f = tensogram.TensogramFile.open(serve_tgm_bytes(_message()))
    _check(f.file_decode_object_batch([0], 0, **kwargs)[0]["data"])
    _check(f.file_decode_range_batch([0], 0, [(0, _N)], join=True, **kwargs)[0])


@pytest.mark.asyncio
@pytest.mark.parametrize("threshold", THRESHOLDS)
async def test_async_functions(threshold, serve_tgm_bytes):
    kwargs = {"threads": 2, "parallel_threshold_bytes": threshold}
    enc = await tensogram.AsyncStreamingEncoder.create(_META, **kwargs)
    await enc.write_object(_DESCRIPTOR, _DATA)
    _check(tensogram.decode(await enc.finish()).objects[0][1])

    f = await tensogram.AsyncTensogramFile.open(serve_tgm_bytes(_message()))
    await f.message_count()
    _check((await f.decode_message(0, **kwargs)).objects[0][1])
    _check((await f.file_decode_object(0, 0, **kwargs))["data"])
    _check(await f.file_decode_range(0, 0, [(0, _N)], join=True, **kwargs))
    _check((await f.file_decode_object_batch([0], 0, **kwargs))[0]["data"])
    _check((await f.file_decode_range_batch([0], 0, [(0, _N)], join=True, **kwargs))[0])


@pytest.mark.parametrize("name", ["convert_grib", "convert_grib_buffer", "convert_netcdf"])
def test_converters_take_the_threshold(name, tmp_path):
    source = b"" if name == "convert_grib_buffer" else str(tmp_path / "missing")
    # Without the converter's Cargo feature the call is a RuntimeError; with
    # it, the missing input is one.  An unknown argument would be a TypeError.
    with pytest.raises((RuntimeError, FileNotFoundError, ValueError)):
        getattr(tensogram, name)(source, threads=2, parallel_threshold_bytes=0)


def test_the_threshold_is_a_byte_count():
    with pytest.raises(OverflowError):
        tensogram.decode(_message(), parallel_threshold_bytes=-1)
    with pytest.raises(TypeError):
        tensogram.decode(_message(), parallel_threshold_bytes=1.5)
