# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""Which documentation examples count as passed, skipped or failed."""

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "test_doc_examples.py"


@pytest.fixture
def harness(monkeypatch):
    spec = importlib.util.spec_from_file_location("doc_examples", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "doc_examples", module)
    spec.loader.exec_module(module)
    return module


def _page(harness, monkeypatch, tmp_path, code: str) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "page.md").write_text(f"```python\n{code}\n```\n", encoding="utf-8")
    monkeypatch.setattr(harness, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(harness, "DOCS_SRC", docs)


@pytest.mark.parametrize("module", ["no_such_package", "tensogram_no_such_plugin"])
def test_a_missing_optional_package_is_a_skip(
    harness, monkeypatch, tmp_path, capsys, module
) -> None:
    _page(harness, monkeypatch, tmp_path, f"import {module}")

    assert harness.main([]) == 0
    assert "ran 0, passed 0, failed 0, skipped 1" in capsys.readouterr().out
    assert harness.main(["--no-skips"]) == 1
    assert f"No module named '{module}'" in capsys.readouterr().out


def test_an_example_that_runs_passes_in_both_modes(harness, monkeypatch, tmp_path, capsys) -> None:
    _page(harness, monkeypatch, tmp_path, "import math\nassert math.pi > 3")

    assert harness.main([]) == 0
    assert harness.main(["--no-skips"]) == 0
    assert "ran 1, passed 1, failed 0, skipped 0" in capsys.readouterr().out


@pytest.mark.parametrize(
    "code", ["import math\nassert math.pi > 4", "import math\nimport tensogram.no_such_part"]
)
def test_a_broken_example_fails(harness, monkeypatch, tmp_path, code) -> None:
    _page(harness, monkeypatch, tmp_path, code)

    assert harness.main([]) == 1


def test_help_starts_no_example(harness, capsys) -> None:
    with pytest.raises(SystemExit) as stop:
        harness.main(["--help"])

    assert stop.value.code == 0
    assert "--no-skips" in capsys.readouterr().out
