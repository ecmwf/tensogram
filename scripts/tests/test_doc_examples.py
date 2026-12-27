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


def test_dask_that_xarray_misses_is_a_skip(harness, monkeypatch, tmp_path, capsys) -> None:
    # What xarray raises for `chunks=` without Dask: not a ModuleNotFoundError.
    message = "chunk manager 'dask' is not available. Please make sure 'dask' is installed"
    _page(harness, monkeypatch, tmp_path, f"import math\nraise ImportError({message!r})")

    assert harness.main([]) == 0
    assert "ran 0, passed 0, failed 0, skipped 1" in capsys.readouterr().out
    assert harness.main(["--no-skips"]) == 1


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


def _readme(harness, monkeypatch, tmp_path, *blocks: str, where: str = "README.md") -> None:
    """A repository with no documentation pages and one README of Python blocks."""
    (tmp_path / "docs").mkdir()
    readme = tmp_path / where
    readme.parent.mkdir(parents=True, exist_ok=True)
    readme.write_text("\n".join(f"```{block}\n```\n" for block in blocks), encoding="utf-8")
    monkeypatch.setattr(harness, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(harness, "DOCS_SRC", tmp_path / "docs")


@pytest.mark.parametrize("where", ["README.md", "python/some-package/README.md"])
def test_a_readme_example_runs_after_those_above_it(
    harness, monkeypatch, tmp_path, capsys, where
) -> None:
    _readme(
        harness,
        monkeypatch,
        tmp_path,
        "python\nimport math\nradius = 2",
        "python\narea = math.pi * radius**2\nassert area > 12",
        where=where,
    )

    assert harness.main([]) == 0
    assert "ran 2, passed 2, failed 0, skipped 0" in capsys.readouterr().out


@pytest.mark.parametrize("block", ["python\nassert False", "python\nvalue = not_imported.pi"])
def test_a_broken_readme_example_fails(harness, monkeypatch, tmp_path, capsys, block) -> None:
    _readme(harness, monkeypatch, tmp_path, block)

    assert harness.main([]) == 1
    assert "FAILED README.md:1" in capsys.readouterr().out


def test_a_readme_example_marked_no_run_is_left_out(
    harness, monkeypatch, tmp_path, capsys
) -> None:
    _readme(harness, monkeypatch, tmp_path, "python no_run\nassert False", "python\nassert True")

    assert harness.main([]) == 0
    assert "ran 1, passed 1, failed 0, skipped 0" in capsys.readouterr().out


def test_readme_examples_write_outside_the_repository(harness, monkeypatch, tmp_path) -> None:
    _readme(harness, monkeypatch, tmp_path, "python\nopen('written.txt', 'w').close()")
    monkeypatch.chdir(tmp_path)

    assert harness.main([]) == 0
    assert not (tmp_path / "written.txt").exists()


def test_a_file_that_a_readme_example_opens_is_written_first(
    harness, monkeypatch, tmp_path
) -> None:
    _readme(harness, monkeypatch, tmp_path, "python\nassert open('file.tgm').read() == 'seeded'")
    monkeypatch.setattr(harness, "WRITE_README_INPUTS", "open('file.tgm', 'w').write('seeded')")

    assert harness.main([]) == 0


def test_help_starts_no_example(harness, capsys) -> None:
    with pytest.raises(SystemExit) as stop:
        harness.main(["--help"])

    assert stop.value.code == 0
    assert "--no-skips" in capsys.readouterr().out
