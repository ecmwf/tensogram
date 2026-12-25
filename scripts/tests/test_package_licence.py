"""Every package that we publish carries the licences that belong to it.

The Python packages: a build backend takes licence files only from the
package's own folder, and hatchling keeps a symbolic link as a link in the
sdist, which then cannot be built. So each package folder holds a copy, and
these tests keep the copies equal to the files at the root.

A binary package that holds third-party code also carries
``THIRD_PARTY_LICENSES``: the ``tensogram`` wheel, the C library tarball, the
npm package and the Tensoscope image.
"""

from __future__ import annotations

import json
import subprocess
import tarfile

import pytest
import tomllib
import yaml
from conftest import REPO, clean_env

THIRD_PARTY = "THIRD_PARTY_LICENSES"
PACKAGES = sorted(path.parent for path in REPO.glob("python/*/pyproject.toml"))


def licence_files(package) -> list[str]:
    ours = ["LICENSE", "NOTICE"]
    # Only the binding is compiled; the other packages hold our own code.
    return [*ours, THIRD_PARTY] if package.name == "bindings" else ours


COPIES = [(package, name) for package in PACKAGES for name in licence_files(package)]


def test_the_packages_are_found():
    assert REPO / "python" / "bindings" in PACKAGES
    assert len(PACKAGES) > 1


IDS = [f"{package.name}-{name}" for package, name in COPIES]


@pytest.mark.parametrize(("package", "name"), COPIES, ids=IDS)
def test_the_copy_is_the_file_at_the_root(package, name):
    copy = package / name
    again = f"copy it again: cp {name} {package.relative_to(REPO)}/"
    assert copy.is_file(), again
    assert not copy.is_symlink(), "an sdist with a link cannot be built; " + again
    assert copy.read_bytes() == (REPO / name).read_bytes(), again


@pytest.mark.parametrize("package", PACKAGES, ids=lambda path: path.name)
def test_the_package_declares_its_licence_once(package):
    project = tomllib.loads((package / "pyproject.toml").read_text())["project"]
    assert project["license"] == "Apache-2.0"
    assert project["license-files"] == licence_files(package)
    # The licence expression replaces these classifiers (PEP 639).
    assert not [c for c in project["classifiers"] if c.startswith("License ::")]


def test_the_c_library_tarball_carries_the_licences(tmp_path):
    library = tmp_path / "staging" / "usr" / "local" / "lib" / "libtensogram.a"
    library.parent.mkdir(parents=True)
    library.write_bytes(b"")
    asset = tmp_path / "ffi.tar.gz"
    script = REPO / ".github" / "scripts" / "pack-ffi-tarball.sh"
    subprocess.run(
        ["bash", str(script), str(tmp_path / "staging"), "1.2.3", "test", str(asset)],
        check=True,
        env=clean_env(TMPDIR=str(tmp_path)),
        capture_output=True,
        timeout=120,
    )
    with tarfile.open(asset) as tarball:
        for name in ("LICENSE", THIRD_PARTY):
            member = tarball.extractfile(f"./share/doc/tensogram/{name}")
            assert member.read() == (REPO / name).read_bytes()


def test_the_npm_package_carries_the_third_party_licences():
    package = json.loads((REPO / "typescript" / "package.json").read_text())
    assert THIRD_PARTY in package["files"]
    path = REPO / ".github" / "workflows" / "publish-npm.yml"
    steps = yaml.safe_load(path.read_text())["jobs"]["build"]["steps"]
    pack = next(step["run"] for step in steps if "npm pack" in step.get("run", ""))
    assert pack.index(f"cp ../{THIRD_PARTY} ") < pack.index("npm pack")
    checks = "\n".join(step.get("run", "") for step in steps)
    assert f"package/{THIRD_PARTY}" in checks


def test_the_tensoscope_image_carries_the_third_party_licences():
    dockerfile = (REPO / "tensoscope" / "Dockerfile").read_text()
    served = dockerfile.split("\nFROM ")[-1]  # the image that is published
    assert f"\nCOPY {THIRD_PARTY} /usr/share/doc/tensogram/\n" in served
    ignored = (REPO / ".dockerignore").read_text().splitlines()
    assert THIRD_PARTY not in ignored
