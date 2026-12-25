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

import shutil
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


# Older releases of these tools leave the licences out, of the metadata or of a
# wheel built from the sdist.
MATURIN = "maturin>=1.9.3,<2.0"
HATCHLING = "hatchling>=1.27.0"


@pytest.mark.parametrize("package", PACKAGES, ids=lambda path: path.name)
def test_the_build_backend_knows_the_licence_metadata(package):
    pyproject = tomllib.loads((package / "pyproject.toml").read_text())
    wanted = MATURIN if package.name == "bindings" else HATCHLING
    assert pyproject["build-system"]["requires"] == [wanted]


def test_the_maturin_that_builds_what_we_publish_is_new_enough():
    # `maturin build` is run directly, so `build-system.requires` does not count.
    installed = MATURIN.replace("maturin", "maturin[patchelf]")
    commands = make("-n", "python-dist", cwd=REPO).stdout
    commands += make("-n", "python-build", cwd=REPO).stdout
    assert commands.count(f"uv pip install '{installed}'") == 2
    path = REPO / ".github" / "workflows" / "release-preflight.yml"
    assert f'"{installed}"' in path.read_text()


def make(*args: str, cwd):
    return subprocess.run(
        ["make", "--no-print-directory", *args],
        check=False,
        cwd=cwd,
        env=clean_env(),
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.fixture
def typescript_tree(tmp_path):
    """What `make npm-pack` needs, with stand-ins for the build output."""
    for name in ("Makefile", "LICENSE", THIRD_PARTY):
        shutil.copyfile(REPO / name, tmp_path / name)
    package = tmp_path / "typescript"
    for folder in ("dist", "wasm"):
        (package / folder).mkdir(parents=True)
    for name in ("package.json", "README.md", ".gitignore"):
        shutil.copyfile(REPO / "typescript" / name, package / name)
    (package / "dist" / "index.js").write_text("")
    (package / "wasm" / "tensogram_wasm_bg.wasm").write_bytes(b"\0asm")
    (package / "wasm" / ".gitignore").write_text("*\n")  # as wasm-pack leaves it
    return tmp_path


def test_the_npm_tarball_is_packed_with_the_licences(typescript_tree):
    out = typescript_tree / "out"
    result = make("npm-pack", f"NPM_DIST={out}", cwd=typescript_tree)
    assert result.returncode == 0, result.stdout + result.stderr
    (tarball,) = out.glob("*.tgz")
    with tarfile.open(tarball) as packed:
        assert "package/wasm/tensogram_wasm_bg.wasm" in packed.getnames()
        for name in ("LICENSE", THIRD_PARTY):
            member = packed.extractfile(f"package/{name}")
            assert member.read() == (REPO / name).read_bytes()


@pytest.mark.parametrize("missing", ["wasm/tensogram_wasm_bg.wasm", THIRD_PARTY])
def test_packing_fails_when_a_file_is_not_in_the_tarball(typescript_tree, missing):
    if missing == THIRD_PARTY:
        package = typescript_tree / "typescript" / "package.json"
        package.write_text(package.read_text().replace(f'"{THIRD_PARTY}"', '"none"'))
    else:
        (typescript_tree / "typescript" / missing).unlink()
    out = typescript_tree / "out"
    result = make("npm-pack", f"NPM_DIST={out}", cwd=typescript_tree)
    assert result.returncode != 0
    assert f"{missing} is missing from the npm tarball" in result.stderr


def test_the_publication_and_the_local_check_pack_in_the_same_way():
    path = REPO / ".github" / "workflows" / "publish-npm.yml"
    steps = yaml.safe_load(path.read_text())["jobs"]["build"]["steps"]
    runs = "\n".join(step.get("run", "") for step in steps)
    assert 'make npm-pack NPM_DIST="$GITHUB_WORKSPACE/npm-dist"' in runs
    assert "npm pack" not in runs.replace("make npm-pack", "")
    local = make("-n", "npm-pack-check", cwd=REPO).stdout
    assert "npm pack --pack-destination" in local


def test_the_tensoscope_image_carries_the_third_party_licences():
    dockerfile = (REPO / "tensoscope" / "Dockerfile").read_text()
    served = dockerfile.split("\nFROM ")[-1]  # the image that is published
    assert f"\nCOPY {THIRD_PARTY} /usr/share/doc/tensogram/\n" in served
    ignored = (REPO / ".dockerignore").read_text().splitlines()
    assert THIRD_PARTY not in ignored
