"""The version bump and the version check, on copies of the real files."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys

import pytest
from conftest import REPO, Tree, clean_env

sys.path.insert(0, str(REPO / "scripts"))
import bump_version

SCRIPT = "bump_version.py"
CURRENT = bump_version.read_current_version()
MAJOR, MINOR, MICRO = (int(part) for part in CURRENT.split("."))
NEXT_MINOR = f"{MAJOR}.{MINOR + 1}.0"
NEXT_MICRO = f"{MAJOR}.{MINOR}.{MICRO + 1}"
NEXT_RANGE = f">={NEXT_MINOR},<{MAJOR}.{MINOR + 2}"

LOCKS = [rel for rel, _ in bump_version.LOCK_TARGETS]
VERSIONED = sorted(
    {rel for rel, _ in bump_version.TARGETS + bump_version.LOCK_TARGETS}
    | {path.relative_to(REPO).as_posix() for path in bump_version.range_files()}
    | {"VERSION"}
)


@pytest.fixture
def copy(tree: Tree) -> Tree:
    for rel in VERSIONED:
        target = tree.root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / rel, target)
    return tree


def read(tree: Tree, rel: str) -> str:
    return (tree.root / rel).read_text(encoding="utf-8")


def corrupt(tree: Tree, rel: str, after: str, old: str, new: str) -> int:
    """Replace the first ``old`` at or after the line holding ``after``.

    Returns the number of the changed line.
    """
    lines = read(tree, rel).splitlines(keepends=True)
    start = next(i for i, line in enumerate(lines) if after in line)
    index = next(i for i in range(start, len(lines)) if old in lines[i])
    lines[index] = lines[index].replace(old, new, 1)
    tree.write(rel, "".join(lines))
    return index + 1


def changed_lines(before: str, after: str) -> list[tuple[str, str]]:
    old, new = before.splitlines(keepends=True), after.splitlines(keepends=True)
    assert len(old) == len(new)
    return [(a, b) for a, b in zip(old, new) if a != b]


def make(tree: Tree, *args: str):
    return subprocess.run(
        ["make", "--no-print-directory", "-f", str(REPO / "Makefile"), *args],
        check=False,
        cwd=tree.root,
        env=clean_env(),
        capture_output=True,
        text=True,
        timeout=120,
    )


# ── The repository itself ────────────────────────────────────────────────


def test_the_repository_passes_the_check():
    result = subprocess.run(
        [sys.executable, str(REPO / "scripts" / SCRIPT), "--check"],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


def test_every_tracked_lock_file_is_listed():
    result = subprocess.run(
        ["git", "ls-files", "--", "*Cargo.lock", "*package-lock.json"],
        check=True,
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    assert sorted(result.stdout.split()) == sorted(LOCKS)


# ── Bumping ──────────────────────────────────────────────────────────────


def test_bump_with_ranges_leaves_nothing_for_the_check(copy):
    result = copy.run(SCRIPT, NEXT_MINOR, "--ranges")
    assert result.returncode == 0, result.stdout + result.stderr
    assert read(copy, "VERSION") == NEXT_MINOR + "\n"

    check = copy.run(SCRIPT, "--check")
    assert check.returncode == 0, check.stderr
    ranges = [
        match["spec"]
        for rel in VERSIONED
        for line in read(copy, rel).splitlines()
        for match in bump_version.RANGE_RE.finditer(line)
    ]
    assert ranges
    assert set(ranges) == {NEXT_RANGE}


def test_bump_changes_only_our_own_lock_entries(copy):
    assert copy.run(SCRIPT, NEXT_MINOR).returncode == 0
    for rel in LOCKS:
        before = (REPO / rel).read_text(encoding="utf-8")
        after = read(copy, rel)
        lines = after.splitlines()
        changes = changed_lines(before, after)
        assert changes, rel
        for old, new in changes:
            assert old.replace(CURRENT, NEXT_MINOR) == new, rel
        for number, line in enumerate(lines):
            if NEXT_MINOR not in line:
                continue
            # The top of an npm lock file and its blocks name the package on
            # the line above, as a `[[package]]` of a Cargo lock file does.
            assert re.search(r"tensogram|tensoscope", lines[number - 1]), (rel, line)


def test_third_party_entries_at_the_same_version_are_byte_identical(copy):
    crates = (
        f'\n[[package]]\nname = "other"\nversion = "{CURRENT}"\n'
        'source = "registry+https://example.invalid/index"\n'
        f'\n[[package]]\nname = "tensogram"\nversion = "{CURRENT}"\n'
        'source = "registry+https://example.invalid/index"\n'
    )
    copy.write("Cargo.lock", read(copy, "Cargo.lock") + crates)
    rel = "typescript/package-lock.json"
    npm = f'"node_modules/other": {{\n      "version": "{CURRENT}"\n    }},\n    '
    text = read(copy, rel).replace('"node_modules/', npm + '"node_modules/', 1)
    copy.write(rel, text)

    assert copy.run(SCRIPT, NEXT_MINOR).returncode == 0

    assert read(copy, "Cargo.lock").endswith(crates)
    assert npm in read(copy, rel)
    assert copy.run(SCRIPT, "--check").returncode == 1  # only for the ranges


def test_bump_without_ranges_keeps_them_and_names_those_that_exclude(copy):
    environment = "examples/jupyter/environment.yml"
    before = read(copy, environment)

    result = copy.run(SCRIPT, NEXT_MINOR)
    assert result.returncode == 0, result.stderr
    assert read(copy, environment) == before
    assert "RANGES=1" in result.stdout

    check = copy.run(SCRIPT, "--check")
    assert check.returncode == 1
    assert re.search(rf"{environment}:\d+: .*does not admit {NEXT_MINOR}", check.stderr)
    assert "python/tensogram-zarr/pyproject.toml:" in check.stderr
    # Manifests and lock files are right: only the ranges are reported.
    problems = [line for line in check.stderr.splitlines() if line.startswith("  ")]
    assert all("does not admit" in line for line in problems)


def test_ranges_can_be_rewritten_after_the_version_was_bumped(copy):
    assert copy.run(SCRIPT, NEXT_MINOR).returncode == 0
    assert copy.run(SCRIPT, NEXT_MINOR, "--ranges").returncode == 0
    check = copy.run(SCRIPT, "--check")
    assert check.returncode == 0, check.stderr


def test_a_micro_bump_stays_inside_the_ranges(copy):
    assert copy.run(SCRIPT, NEXT_MICRO).returncode == 0
    check = copy.run(SCRIPT, "--check")
    assert check.returncode == 0, check.stderr


def test_bump_says_when_it_cannot_search_for_other_uses(copy):
    result = copy.run(SCRIPT, NEXT_MINOR, env=clean_env(GIT_DIR="/nonexistent"))
    assert "did not search" in result.stdout


# ── Checking ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("rel", "after", "old", "new"),
    [
        # Manifests.
        ("Cargo.toml", "[workspace.package]", CURRENT, "0.0.1"),
        ("Cargo.toml", "tensogram-szip = {", CURRENT, "0.0.1"),
        ("python/tensogram-zarr/pyproject.toml", "[project]", CURRENT, "0.0.1"),
        ("typescript/package.json", "{", CURRENT, "0.0.1"),
        ("fortran/CMakeLists.txt", "project(", CURRENT, "0.0.1"),
        # Lock entries.
        ("Cargo.lock", 'name = "tensogram-ffi"', CURRENT, "0.0.1"),
        (
            "rust/tensogram-wasm/Cargo.lock",
            'name = "tensogram-wasm"',
            CURRENT,
            "0.0.1",
        ),
        (
            "tests/remote-parity/drivers/rust_driver/Cargo.lock",
            'name = "tensogram-sz3"',
            CURRENT,
            "0.0.1",
        ),
        ("typescript/package-lock.json", '"packages"', CURRENT, "0.0.1"),
        (
            "examples/typescript/package-lock.json",
            '"../../typescript"',
            CURRENT,
            "0.0.1",
        ),
        (
            "tests/remote-parity/drivers/package-lock.json",
            '"../../../typescript"',
            CURRENT,
            "0.0.1",
        ),
        ("tensoscope/package-lock.json", '"../typescript"', CURRENT, "0.0.1"),
        # Ranges.
        ("examples/jupyter/environment.yml", "- pip:", f"<{MAJOR}.{MINOR + 1}", "<0.1"),
        (
            "python/bindings/pyproject.toml",
            "zarr = [",
            f">={CURRENT}",
            f">={NEXT_MINOR}",
        ),
        (
            "python/tensogram-xarray/pyproject.toml",
            "dependencies",
            f">={CURRENT},<{MAJOR}.{MINOR + 1}",
            "==0.0.1",
        ),
    ],
)
def test_check_names_the_file_and_line_that_is_wrong(copy, rel, after, old, new):
    number = corrupt(copy, rel, after, old, new)
    result = copy.run(SCRIPT, "--check")
    assert result.returncode == 1, result.stdout
    assert f"{rel}:{number}: " in result.stderr


def test_check_reports_a_range_that_it_cannot_read(copy):
    rel = "examples/jupyter/environment.yml"
    number = corrupt(copy, rel, "- pip:", f">={CURRENT}", "==1.0rc1,")
    result = copy.run(SCRIPT, "--check")
    assert result.returncode == 1
    assert f"{rel}:{number}: cannot read the range" in result.stderr


def test_check_finds_a_new_requirements_file(copy):
    copy.write("examples/new/requirements.txt", "numpy\ntensogram<0.1  # too old\n")
    result = copy.run(SCRIPT, "--check")
    assert result.returncode == 1
    assert "examples/new/requirements.txt:2: " in result.stderr


def test_check_ignores_ranges_in_comments_and_on_other_packages(copy):
    copy.write(
        "examples/new/requirements.txt",
        "# tensogram<0.1\nnumpy>=1  # tensogram<0.1\nnot-tensogram<0.1\n",
    )
    result = copy.run(SCRIPT, "--check")
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("rel", "old"),
    [
        ("fortran/fpm.toml", f'version = "{CURRENT}"'),
        ("tensoscope/package-lock.json", '"name": "tensoscope"'),
    ],
)
def test_check_fails_when_an_expected_entry_is_gone(copy, rel, old):
    copy.write(rel, read(copy, rel).replace(old, ""))
    result = copy.run(SCRIPT, "--check")
    assert result.returncode == 1
    assert f"{rel}: no " in result.stderr


def test_check_fails_when_a_listed_file_is_gone(copy):
    (copy.root / "Cargo.lock").unlink()
    result = copy.run(SCRIPT, "--check")
    assert result.returncode == 1
    assert "Cargo.lock: listed file is missing" in result.stderr


@pytest.mark.parametrize(
    ("spec", "version", "expected"),
    [
        (">=7.4.0,<7.5", "7.4.0", True),
        (">=7.4.0,<7.5", "7.4.9", True),
        (">=7.4.0,<7.5", "7.5.0", False),
        (">=7.5.0,<7.6", "7.4.9", False),
        (">= 7.9, < 8", "7.10.0", True),
        (">7.4,<=7.5", "7.5.0", True),
        ("==7.4.0", "7.4.1", False),
        ("==7.4.*", "7.4.1", True),
        ("!=7.4.*", "7.4.1", False),
        ("=7.4", "7.4.3", True),
        ("~=7.4", "7.30.0", True),
        ("~=7.4.1", "7.5.0", False),
    ],
)
def test_admits(spec, version, expected):
    assert bump_version.admits(spec, version) is expected


@pytest.mark.parametrize("spec", ["===7.4.0", ">=7.4.0rc1", "~=7", "<7.5.*"])
def test_admits_refuses_what_it_cannot_judge(spec):
    with pytest.raises(ValueError, match=r"."):
        bump_version.admits(spec, "7.4.0")


# ── The Makefile targets ─────────────────────────────────────────────────


def test_make_bumps_ranges_only_when_asked(copy):
    plain = make(copy, "-n", "bump-version", f"VERSION={NEXT_MINOR}")
    asked = make(copy, "-n", "bump-version", f"VERSION={NEXT_MINOR}", "RANGES=1")
    assert "--ranges" not in plain.stdout
    assert f"bump_version.py {NEXT_MINOR} --ranges" in asked.stdout


def test_make_refuses_another_value_of_ranges(copy):
    result = make(copy, "bump-version", f"VERSION={NEXT_MINOR}", "RANGES=0")
    assert result.returncode != 0
    assert "usage: make bump-version VERSION=X.Y.Z [RANGES=1]" in result.stdout
    assert read(copy, "VERSION") == CURRENT + "\n"


def test_make_version_check_runs_the_check(copy):
    corrupt(copy, "Cargo.lock", 'name = "tensogram"', CURRENT, "0.0.1")
    result = make(copy, "version-check")
    assert result.returncode != 0
    assert "Cargo.lock:" in result.stderr
