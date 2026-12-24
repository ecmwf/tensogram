# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""12-bit ``simple_packing`` with szip reads through xarray, whole and in slices."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tensogram
import xarray as xr

# Large enough for a lazy read of a slice to decode a range, not the whole object.
SHAPE = (100, 200)
DTYPES = [np.float32, np.float64]
# The field spans 40 units, so a 12-bit step is at most 2**-6.
BOUND = 2.0**-7 + 2.0**-16


def _field(dtype: type) -> np.ndarray:
    index = np.arange(SHAPE[0] * SHAPE[1])
    return (273.15 + 20.0 * np.sin(index / 700.0)).astype(dtype).reshape(SHAPE)


def _write(path: str, dtype: type) -> None:
    descriptor = {
        "type": "ntensor",
        "shape": list(SHAPE),
        "dtype": np.dtype(dtype).name,
        "encoding": "simple_packing",
        "compression": "szip",
        "szip_rsi": 128,
        "szip_block_size": 16,
        "szip_flags": 8,
        "sp_bits_per_value": 12,
    }
    with tensogram.TensogramFile.create(path) as file:
        file.append({"base": [{"name": "t"}]}, [(descriptor, _field(dtype))])
    with tensogram.TensogramFile.open(path) as file:
        _, [stored] = tensogram.decode_descriptors(file.read_message(0))
    assert stored.encoding == "simple_packing_aligned"
    assert stored.compression == "szip"


@pytest.mark.parametrize("dtype", DTYPES)
def test_whole_variable(dtype, tmp_path: Path) -> None:
    path = str(tmp_path / "szip12.tgm")
    _write(path, dtype)

    with xr.open_dataset(path, engine="tensogram") as dataset:
        assert dataset["t"].dtype == dtype
        values = dataset["t"].values

    assert values.dtype == dtype
    assert values.shape == SHAPE
    np.testing.assert_allclose(values, _field(dtype), rtol=0, atol=BOUND)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("key", [{"dim_0": 3}, {"dim_0": slice(40, 42), "dim_1": slice(5, 9)}])
def test_slices(dtype, key: dict, tmp_path: Path) -> None:
    path = str(tmp_path / "szip12.tgm")
    _write(path, dtype)

    with xr.open_dataset(path, engine="tensogram") as dataset:
        part = dataset["t"].isel(key).values

    expected = xr.DataArray(_field(dtype), dims=("dim_0", "dim_1")).isel(key).values
    assert part.dtype == dtype
    assert part.shape == expected.shape
    np.testing.assert_allclose(part, expected, rtol=0, atol=BOUND)
