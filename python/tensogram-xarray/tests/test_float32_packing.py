# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""float32 data packed with ``simple_packing`` reads as float32 through xarray."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tensogram
import xarray as xr

# Large enough for a lazy read of a slice to decode a range, not the whole object.
SHAPE = (100, 200)


def _field() -> np.ndarray:
    index = np.arange(SHAPE[0] * SHAPE[1])
    return (273.15 + 20.0 * np.sin(index / 700.0)).astype(np.float32).reshape(SHAPE)


@pytest.fixture
def packed_path(tmp_path: Path) -> str:
    """A file with one packed float32 field; skips where tensogram cannot write it."""
    path = str(tmp_path / "packed.tgm")
    descriptor = {
        "type": "ntensor",
        "shape": list(SHAPE),
        "dtype": "float32",
        "encoding": "simple_packing",
        "sp_bits_per_value": 16,
    }
    try:
        with tensogram.TensogramFile.create(path) as file:
            file.append({"base": [{"name": "t"}]}, [(descriptor, _field())])
    except ValueError:
        pytest.skip("the installed tensogram packs float64 only")
    return path


def test_whole_variable_is_float32(packed_path: str) -> None:
    with xr.open_dataset(packed_path, engine="tensogram") as dataset:
        assert dataset["t"].dtype == np.float32
        values = dataset["t"].values

    assert values.dtype == np.float32
    assert values.shape == SHAPE
    np.testing.assert_allclose(values, _field(), rtol=0, atol=1e-3)


@pytest.mark.parametrize("key", [{"dim_0": 3}, {"dim_0": slice(10, 12), "dim_1": slice(5, 9)}])
def test_slices_are_float32(packed_path: str, key: dict) -> None:
    with xr.open_dataset(packed_path, engine="tensogram") as dataset:
        part = dataset["t"].isel(key).values

    expected = xr.DataArray(_field(), dims=("dim_0", "dim_1")).isel(key).values
    assert part.dtype == np.float32
    assert part.shape == expected.shape
    np.testing.assert_allclose(part, expected, rtol=0, atol=1e-3)
