# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""float32 data packed with ``simple_packing`` reads as float32 through earthkit."""

from __future__ import annotations

from pathlib import Path

import earthkit.data as ekd
import numpy as np
import pytest
import tensogram

SHAPE = (4, 6)


def _field() -> np.ndarray:
    return (273.15 + np.arange(24) / 7.0).astype(np.float32).reshape(SHAPE)


def _write(path: Path, name_entry: dict) -> str:
    descriptor = {
        "type": "ntensor",
        "shape": list(SHAPE),
        "dtype": "float32",
        "encoding": "simple_packing",
        "sp_bits_per_value": 16,
    }
    try:
        message = tensogram.encode({"base": [name_entry]}, [(descriptor, _field())])
    except ValueError:
        pytest.skip("the installed tensogram packs float64 only")
    path.write_bytes(message)
    return str(path)


def test_xarray_path_is_float32(tmp_path: Path) -> None:
    path = _write(tmp_path / "packed.tgm", {"name": "t"})

    dataset = ekd.from_source("tensogram", path).to_xarray()
    values = dataset["t"].values

    assert values.dtype == np.float32
    assert values.shape == SHAPE
    np.testing.assert_allclose(values, _field(), rtol=0, atol=1e-3)


def test_fieldlist_path_is_float32(tmp_path: Path) -> None:
    mars = {"param": "2t", "date": "2025-01-01", "time": "0000", "step": 0, "levtype": "sfc"}
    path = _write(tmp_path / "packed_mars.tgm", {"mars": mars})

    [field] = list(ekd.from_source("tensogram", path).to_fieldlist())
    values = field.to_numpy()

    assert values.dtype == np.float32
    assert values.shape == SHAPE
    np.testing.assert_allclose(values, _field(), rtol=0, atol=1e-3)
