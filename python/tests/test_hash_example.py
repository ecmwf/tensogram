# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

import runpy
from pathlib import Path


def test_hash_and_errors_example_runs_to_completion():
    example = Path(__file__).resolve().parents[2] / "examples/python/06_hash_and_errors.py"
    runpy.run_path(str(example), run_name="__main__")
