# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""12-bit ``simple_packing`` with szip reads through zarr, whole and in part."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tensogram
import zarr
from tensogram_zarr import TensogramStore

SHAPE = (6, 40)
# The field spans 40 units, so a 12-bit step is at most 2**-6.
BOUND = 2.0**-7 + 2.0**-16


def _field(dtype: type) -> np.ndarray:
    index = np.arange(SHAPE[0] * SHAPE[1])
    return (273.15 + 20.0 * np.sin(index / 7.0)).astype(dtype).reshape(SHAPE)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_reads_values_and_names_the_stored_encoding(dtype, tmp_path: Path) -> None:
    path = str(tmp_path / "szip12.tgm")
    descriptor = {
        "type": "ntensor",
        "shape": list(SHAPE),
        "dtype": np.dtype(dtype).name,
        "encoding": "simple_packing",
        "compression": "szip",
        "szip_rsi": 4,
        "szip_block_size": 16,
        "szip_flags": 8,
        "sp_bits_per_value": 12,
    }
    with tensogram.TensogramFile.create(path) as file:
        file.append({"base": [{"name": "t"}]}, [(descriptor, _field(dtype))])

    with TensogramStore(path, mode="r") as store:
        array = zarr.open_group(store=store, mode="r")["t"]
        assert array.dtype == dtype
        assert array.attrs["_tensogram_encoding"] == "simple_packing_aligned"
        assert array.attrs["_tensogram_compression"] == "szip"
        values = array[:]
        part = array[2:4, 5:9]

    assert values.dtype == dtype
    assert values.shape == SHAPE
    np.testing.assert_allclose(values, _field(dtype), rtol=0, atol=BOUND)
    assert part.shape == (2, 4)
    np.testing.assert_allclose(part, _field(dtype)[2:4, 5:9], rtol=0, atol=BOUND)
