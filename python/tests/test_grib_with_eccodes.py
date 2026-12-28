# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""GRIB conversion and the ``eccodes`` package from PyPI in one process.

Both bring an ecCodes library and libaec of their own.  Each import order runs
in a fresh interpreter, so that the order is the one of the test.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

tensogram = pytest.importorskip("tensogram")
pytest.importorskip("eccodes")

pytestmark = pytest.mark.skipif(
    not tensogram.__has_grib__, reason="tensogram built without the 'grib' feature"
)

TESTDATA = Path(__file__).resolve().parents[2] / "rust" / "tensogram-grib" / "testdata"

# CCSDS from ECMWF open data and from the fixtures, and simple packing.
FIXTURES = ["2t.grib2", "reduced_o8_ccsds.grib2", "small.grib2", "q_150.grib2"]

SCRIPT = """
import sys

import numpy as np

order, fixtures = sys.argv[1], sys.argv[2:]
if order == "eccodes-first":
    import eccodes

    eccodes.codes_get_api_version()
    import tensogram
else:
    import tensogram

    tensogram.convert_grib(fixtures[0])
    import eccodes


def read_with_eccodes(path):
    with open(path, "rb") as stream:
        handle = eccodes.codes_grib_new_from_file(stream)
        try:
            return eccodes.codes_get(handle, "shortName"), eccodes.codes_get_values(handle)
        finally:
            eccodes.codes_release(handle)


for path in fixtures:
    short_name, expected = read_with_eccodes(path)
    message = tensogram.convert_grib(path, preserve_all_keys=True)[0]
    stored = tensogram.decode_metadata(message).base[0]["grib"]["parameter"]["shortName"]
    assert stored == short_name, (path, stored, short_name)
    np.testing.assert_array_equal(tensogram.decode(message).objects[0][1].ravel(), expected)

    # CCSDS of GRIB was read above; now szip of Tensogram in the same process.
    packed = tensogram.convert_grib(
        path, encoding="simple_packing", bits=16, compression="szip"
    )[0]
    np.testing.assert_allclose(
        tensogram.decode(packed).objects[0][1].ravel(),
        expected,
        rtol=0,
        atol=np.ptp(expected) / 2**15 + 1e-12,
    )
    np.testing.assert_array_equal(read_with_eccodes(path)[1], expected)
"""


@pytest.mark.parametrize("order", ["eccodes-first", "tensogram-first"])
def test_both_packages_read_right_values(order: str) -> None:
    paths = [str(TESTDATA / name) for name in FIXTURES]
    run = subprocess.run(
        [sys.executable, "-c", SCRIPT, order, *paths],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr
