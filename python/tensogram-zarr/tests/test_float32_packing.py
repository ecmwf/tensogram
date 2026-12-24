# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""float32 data packed with ``simple_packing`` reads as float32 through zarr."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tensogram
import zarr
from tensogram_zarr import TensogramStore

SHAPE = (6, 40)


def _field() -> np.ndarray:
    index = np.arange(SHAPE[0] * SHAPE[1])
    return (273.15 + 20.0 * np.sin(index / 7.0)).astype(np.float32).reshape(SHAPE)


def test_packed_float32_reads_as_float32(tmp_path: Path) -> None:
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

    with TensogramStore(path, mode="r") as store:
        array = zarr.open_group(store=store, mode="r")["t"]
        assert array.dtype == np.float32
        values = array[:]
        part = array[2:4, 5:9]

    assert values.dtype == np.float32
    assert values.shape == SHAPE
    np.testing.assert_allclose(values, _field(), rtol=0, atol=1e-3)
    assert part.shape == (2, 4)
    np.testing.assert_allclose(part, _field()[2:4, 5:9], rtol=0, atol=1e-3)
