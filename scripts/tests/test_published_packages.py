"""Every Python package of the repository is built, checked and published.

``python/bindings`` is built by maturin. The pure-Python packages are listed
once, in the ``python-dist-extras`` target of the Makefile, which the publish
and the preflight workflows run.
"""

from __future__ import annotations

import re
import subprocess

import pytest
import tomllib
import yaml
from conftest import REPO, clean_env

PACKAGES = sorted(path.parent for path in REPO.glob("python/*/pyproject.toml"))
PURE = [path for path in PACKAGES if path.name != "bindings"]


def make_commands(target: str) -> str:
    result = subprocess.run(
        ["make", "--no-print-directory", "-n", target],
        check=True,
        cwd=REPO,
        env=clean_env(),
        capture_output=True,
        text=True,
        timeout=120,
    )
    return result.stdout


def job_commands(workflow: str, job: str) -> list[str]:
    path = REPO / ".github" / "workflows" / workflow
    steps = yaml.safe_load(path.read_text())["jobs"][job]["steps"]
    return [step.get("run", "") for step in steps]


def test_python_dist_extras_builds_every_pure_python_package():
    built = re.findall(r"uv build (python/\S+)", make_commands("python-dist-extras"))
    assert sorted(built) == [str(path.relative_to(REPO)) for path in PURE]


@pytest.mark.parametrize(
    ("workflow", "job"),
    [("publish-pypi.yml", "build-extras"), ("release-preflight.yml", "preflight")],
)
def test_the_workflows_build_the_packages_of_that_list(workflow, job):
    runs = "\n".join(job_commands(workflow, job))
    assert re.search(r"^\s*make python-dist-extras$", runs, re.MULTILINE)


def test_the_preflight_checks_what_it_built():
    runs = "\n".join(job_commands("release-preflight.yml", "preflight"))
    assert "twine check --strict" in runs
    assert "dist/extras/*" in runs


@pytest.mark.parametrize("package", PURE, ids=lambda path: path.name)
def test_the_release_guide_names_the_package(package):
    guide = (REPO / "docs" / "src" / "dev" / "releasing.md").read_text()
    assert f"`{package.name}`" in guide


@pytest.mark.parametrize("package", PURE, ids=lambda path: path.name)
def test_the_sdist_leaves_internal_notes_out(package):
    pyproject = tomllib.loads((package / "pyproject.toml").read_text())
    targets = pyproject["tool"]["hatch"]["build"]["targets"]
    excluded = targets.get("sdist", {}).get("exclude", [])
    notes = sorted(p.name for p in package.glob("*.md") if p.name != "README.md")
    assert [name for name in notes if f"/{name}" not in excluded] == []
