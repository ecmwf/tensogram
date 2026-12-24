"""The Makefile targets around the image scan."""

from __future__ import annotations

import subprocess

import pytest
from conftest import REPO, clean_env


def make(*args: str, **env: str):
    return subprocess.run(
        ["make", "--no-print-directory", *args],
        cwd=REPO,
        env=clean_env(**env),
        capture_output=True,
        text=True,
        timeout=120,
    )


def scan_lines(output: str) -> list[str]:
    return [line for line in output.splitlines() if "scripts/scan_images.py" in line]


@pytest.mark.parametrize(
    ("args", "env"),
    [
        ((), {}),
        (("CI_IMAGES=local",), {}),
        ((), {"CI_IMAGES": "local"}),
        (("IMAGE=x",), {"IMAGE": "y"}),
    ],
)
def test_release_check_always_scans_the_published_ci_images(args, env):
    result = make("-n", "release-check", *args, **env)
    assert result.returncode == 0, result.stderr
    lines = scan_lines(result.stdout)
    assert len(lines) == 1
    assert lines[0].endswith('scripts/scan_images.py all --ci-images "registry"')


def test_image_scan_checks_exceptions_then_builds_then_scans():
    result = make("-n", "image-scan", "IMAGE=not-this-one")
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert out.index("check_scan_exceptions.py") < out.index("npm run build")
    assert out.index("npm run build") < out.index("scan_images.py")
    assert "not-this-one" not in out


def test_image_scan_passes_the_choice_of_ci_images_on():
    result = make("-n", "image-scan", "CI_IMAGES=local")
    assert scan_lines(result.stdout)[0].endswith('--ci-images "local"')


@pytest.mark.parametrize("args", [(), ("IMAGE=a:1",), ("FROM=local",), ("IMAGE=", "FROM=local")])
def test_image_scan_one_needs_both_variables(args):
    result = make("image-scan-one", *args)
    assert result.returncode != 0
    assert "usage: make image-scan-one IMAGE=<ref> FROM=local|registry" in result.stdout


def test_lint_checks_the_exceptions():
    result = make("-n", "lint")
    assert "scripts/check_scan_exceptions.py" in result.stdout
