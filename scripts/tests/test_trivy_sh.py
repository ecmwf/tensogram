"""`scripts/trivy.sh` only ever runs a download that matches its SHA-256."""

from __future__ import annotations

import hashlib
import io
import re
import subprocess
import tarfile
from pathlib import Path

import pytest
from conftest import REPO, clean_env, host_asset, trivy_version, write_executable

FAKE_TRIVY = b'#!/bin/sh\necho "fake trivy $*"\n'

# Fake curl: logs the URL, then copies FAKE_ARCHIVE to the `-o` file. With
# FAKE_CURL_FAIL it leaves a partial file and fails, as a broken transfer does.
FAKE_CURL = """#!/usr/bin/env bash
out=""
url=""
while [ $# -gt 0 ]; do
  case "$1" in
    -o) out=$2; shift ;;
    https://*) url=$1 ;;
  esac
  shift
done
echo "$url" >> "$FAKE_LOG"
if [ -n "${FAKE_CURL_FAIL:-}" ]; then
  echo partial > "$out"
  exit 18
fi
cp "$FAKE_ARCHIVE" "$out"
"""


class Sandbox:
    def __init__(self, base: Path) -> None:
        self.base = base
        self.cache = base / "cache"
        self.log = base / "curl.log"
        self.bin = base / "bin"
        write_executable(self.bin / "curl", FAKE_CURL)
        self.archive = base / "trivy.tar.gz"
        with tarfile.open(self.archive, "w:gz") as tar:
            member = tarfile.TarInfo("trivy")
            member.size = len(FAKE_TRIVY)
            tar.addfile(member, io.BytesIO(FAKE_TRIVY))
        self.script = REPO / "scripts" / "trivy.sh"

    def trust_the_fake_archive(self) -> None:
        """Run a copy of the script that expects the SHA-256 of the fake archive."""
        digest = hashlib.sha256(self.archive.read_bytes()).hexdigest()
        text = re.sub(r"sha256=[0-9a-f]{64}", f"sha256={digest}", self.script.read_text())
        self.script = write_executable(self.base / "trivy.sh", text)

    def run(self, *args: str, **env: str):
        import os

        settings = {"TENSOGRAM_TRIVY_DIR": str(self.cache), **env}
        return subprocess.run(
            [str(self.script), *args],
            env=clean_env(
                PATH=f"{self.bin}:{os.environ['PATH']}",
                FAKE_LOG=str(self.log),
                FAKE_ARCHIVE=str(self.archive),
                **settings,
            ),
            capture_output=True,
            text=True,
            timeout=60,
        )

    def downloads(self) -> list[str]:
        return self.log.read_text().splitlines() if self.log.exists() else []

    def cached_files(self) -> list[Path]:
        return [p for p in self.cache.rglob("*") if p.is_file()]


@pytest.fixture
def sandbox(tmp_path):
    return Sandbox(tmp_path)


def test_download_is_verified_once_and_then_reused(sandbox):
    sandbox.trust_the_fake_archive()
    first = sandbox.run("image", "x y")
    assert first.returncode == 0, first.stderr
    assert first.stdout == "fake trivy image x y\n"
    second = sandbox.run("--version")
    assert second.stdout == "fake trivy --version\n"
    version = trivy_version()
    assert sandbox.downloads() == [
        "https://github.com/aquasecurity/trivy/releases/download/"
        f"v{version}/trivy_{version}_{host_asset()}.tar.gz"
    ]
    assert sandbox.cached_files() == [sandbox.cache / version / host_asset() / "trivy"]


def test_checksum_mismatch_stops_and_keeps_nothing(sandbox):
    for _ in range(2):
        result = sandbox.run("--version")
        assert result.returncode != 0
        assert "checksum mismatch" in result.stderr
        assert "fake trivy" not in result.stdout
        assert sandbox.cached_files() == []
    assert len(sandbox.downloads()) == 2


def test_broken_download_is_not_used_later(sandbox):
    sandbox.trust_the_fake_archive()
    broken = sandbox.run("--version", FAKE_CURL_FAIL="1")
    assert broken.returncode != 0
    assert "download failed" in broken.stderr
    assert sandbox.cached_files() == []
    good = sandbox.run("--version")
    assert good.returncode == 0, good.stderr
    assert len(sandbox.downloads()) == 2


def fake_uname(sandbox, system: str, machine: str) -> None:
    write_executable(
        sandbox.bin / "uname",
        f'#!/bin/sh\ncase "$1" in -s) echo {system} ;; -m) echo {machine} ;; esac\n',
    )


@pytest.mark.parametrize(
    ("system", "machine", "asset"),
    [
        ("Linux", "x86_64", "Linux-64bit"),
        ("Linux", "aarch64", "Linux-ARM64"),
        ("Darwin", "arm64", "macOS-ARM64"),
        ("Darwin", "x86_64", "macOS-64bit"),
    ],
)
def test_each_platform_has_its_own_archive(sandbox, system, machine, asset):
    fake_uname(sandbox, system, machine)
    sandbox.run("--version", FAKE_CURL_FAIL="1")
    assert sandbox.downloads()[0].endswith(f"_{asset}.tar.gz")


def test_every_platform_has_a_different_checksum():
    text = (REPO / "scripts" / "trivy.sh").read_text()
    digests = re.findall(r"sha256=([0-9a-f]{64})", text)
    assert len(digests) == len(set(digests)) == 4


@pytest.mark.parametrize(("system", "machine"), [("Linux", "riscv64"), ("FreeBSD", "x86_64")])
def test_unsupported_platform_stops(sandbox, system, machine):
    fake_uname(sandbox, system, machine)
    result = sandbox.run("--version")
    assert result.returncode != 0
    assert "platform" in result.stderr
    assert sandbox.downloads() == []


@pytest.mark.parametrize(
    ("env", "folder"),
    [
        ({"XDG_CACHE_HOME": "{base}/xdg"}, "xdg/tensogram/trivy"),
        ({"XDG_CACHE_HOME": "", "HOME": "{base}/home"}, "home/.cache/tensogram/trivy"),
        (
            {"XDG_CACHE_HOME": "relative", "HOME": "{base}/home"},
            "home/.cache/tensogram/trivy",
        ),
    ],
)
def test_cache_folder_follows_xdg(sandbox, env, folder):
    sandbox.trust_the_fake_archive()
    settings = {key: value.format(base=sandbox.base) for key, value in env.items()}
    result = sandbox.run("--version", TENSOGRAM_TRIVY_DIR="", **settings)
    assert result.returncode == 0, result.stderr
    assert (sandbox.base / folder / trivy_version() / host_asset() / "trivy").is_file()
