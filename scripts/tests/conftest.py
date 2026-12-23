"""Shared fixtures: a throw-away copy of the repository and fake external tools.

The scripts find their inputs relative to their own location, so each test runs
a copy of them inside a temporary tree with its own CODEOWNERS, VERSION files and
exceptions list.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]

EMPTY_EXCEPTIONS = "vulnerabilities: []\n"

_ASSETS = {
    ("Linux", "x86_64"): "Linux-64bit",
    ("Linux", "aarch64"): "Linux-ARM64",
    ("Linux", "arm64"): "Linux-ARM64",
    ("Darwin", "arm64"): "macOS-ARM64",
    ("Darwin", "x86_64"): "macOS-64bit",
}


def trivy_version() -> str:
    text = (REPO / "scripts" / "trivy.sh").read_text()
    return re.search(r"^TRIVY_VERSION=(\S+)$", text, re.MULTILINE).group(1)


def host_asset() -> str:
    return _ASSETS[(platform.system(), platform.machine())]


def write_executable(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return path


def clean_env(**extra: str) -> dict[str, str]:
    """The environment without anything an outer `make` or a user may have set."""
    dropped = {
        "MAKEFLAGS",
        "MFLAGS",
        "MAKELEVEL",
        "MAKEOVERRIDES",
        "CI_IMAGES",
        "IMAGE",
        "FROM",
    }
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in dropped and not key.startswith(("TRIVY_", "TENSOGRAM_TRIVY_"))
    }
    env.update(extra)
    return env


class Tree:
    """A minimal copy of the repository."""

    def __init__(self, root: Path) -> None:
        self.root = root
        shutil.copytree(
            REPO / "scripts",
            root / "scripts",
            ignore=shutil.ignore_patterns("tests", "__pycache__"),
        )
        self.write(".github/CODEOWNERS", "# owners\n* @alice @bob\n/docs/ @carol\n")
        self.write(".github/ci/VERSION", "9.8.7\n")
        self.write(".github/ci-ffi/VERSION", "6.5.4\n")
        self.exceptions(EMPTY_EXCEPTIONS)

    def write(self, relative: str, text: str) -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def exceptions(self, text: str) -> None:
        self.write(".trivyignore.yaml", text)

    def run(self, script: str, *args: str, env: dict[str, str] | None = None):
        return subprocess.run(
            [sys.executable, str(self.root / "scripts" / script), *args],
            env=env if env is not None else clean_env(),
            capture_output=True,
            text=True,
            timeout=120,
        )


@pytest.fixture
def tree(tmp_path: Path) -> Tree:
    return Tree(tmp_path / "repo")
