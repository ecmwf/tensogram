# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""``to_xarray()`` on a file of several messages covers every message."""

from __future__ import annotations

from pathlib import Path

import earthkit.data as ekd
import numpy as np
import pytest
import tensogram


def _message(name: str, values: np.ndarray, extra: dict) -> bytes:
    desc = {"type": "ntensor", "shape": list(values.shape), "dtype": str(values.dtype)}
    meta = {"base": [{"name": name, "dim_names": ["point"]}], "_extra_": extra}
    return tensogram.encode(meta, [(desc, values)])


@pytest.fixture
def steps_file(tmp_path: Path) -> Path:
    """A header without objects, then one message per step."""
    path = tmp_path / "steps.tgm"
    msgs = [tensogram.encode({"base": [], "_extra_": {"source": "test"}}, [])]
    msgs += [
        _message("t", np.full(5, float(step)), {"mars": {"step": step}}) for step in (0, 6, 12)
    ]
    path.write_bytes(b"".join(msgs))
    return path


def test_to_xarray_stacks_all_messages(steps_file: Path) -> None:
    ds = ekd.from_source("tensogram", str(steps_file)).to_xarray()
    assert ds["t"].dims == ("mars.step", "point")
    assert list(ds["mars.step"].values) == [0, 6, 12]
    np.testing.assert_array_equal(ds["t"].sel({"mars.step": 12}).values, np.full(5, 12.0))


def test_message_index_still_reads_one_message(steps_file: Path) -> None:
    ds = ekd.from_source("tensogram", str(steps_file)).to_xarray(message_index=2)
    np.testing.assert_array_equal(ds["t"].values, np.full(5, 6.0))


def test_messages_that_do_not_merge_raise(tmp_path: Path) -> None:
    path = tmp_path / "mixed.tgm"
    path.write_bytes(
        _message("a", np.zeros(3), {}) + _message("b", np.zeros(4, dtype=np.int32), {})
    )
    with pytest.raises(ValueError, match="open_datasets"):
        ekd.from_source("tensogram", str(path)).to_xarray()


def test_xarray_options_apply_to_all_messages(steps_file: Path) -> None:
    pytest.importorskip("dask")
    ds = ekd.from_source("tensogram", str(steps_file)).to_xarray(chunks={}, drop_variables=["t"])
    assert "t" not in ds.data_vars
    ds = ekd.from_source("tensogram", str(steps_file)).to_xarray(chunks={})
    assert ds["t"].chunks is not None


def test_one_message_of_several_dtypes_and_shapes_opens_whole(tmp_path: Path) -> None:
    """Reading all messages does not narrow what one message gives."""
    path = tmp_path / "one.tgm"
    arrays = {"t": np.zeros(3), "mask": np.zeros(3, dtype=np.int32), "aux": np.zeros(7)}
    path.write_bytes(
        tensogram.encode(
            {"base": [{"name": name} for name in arrays]},
            [
                ({"type": "ntensor", "shape": list(a.shape), "dtype": str(a.dtype)}, a)
                for a in arrays.values()
            ],
        )
    )
    ds = ekd.from_source("tensogram", str(path)).to_xarray()
    assert sorted(ds.data_vars) == ["aux", "mask", "t"]


def test_message_layout_does_not_depend_on_the_message_count(tmp_path: Path) -> None:
    """One message opens like each message of a file of several."""
    one = tmp_path / "one.tgm"
    one.write_bytes(_message("t", np.full(5, 0.0), {"mars": {"step": 0, "class": "od"}}))
    ds = ekd.from_source("tensogram", str(one)).to_xarray()
    assert ds["t"].attrs["mars.step"] == 0
    assert ds["t"].dims == ("point",)
