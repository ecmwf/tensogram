"""The version bump and the version check, on copies of the real files."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from conftest import REPO, Tree, clean_env

sys.path.insert(0, str(REPO / "scripts"))
import bump_version

SCRIPT = "bump_version.py"
CURRENT = bump_version.read_current_version()
MAJOR, MINOR, MICRO = (int(part) for part in CURRENT.split("."))
NEXT_MICRO = f"{MAJOR}.{MINOR}.{MICRO + 1}"
NEXT_MINOR = f"{MAJOR}.{MINOR + 1}.0"
NEXT_MAJOR = f"{MAJOR + 1}.0.0"
NEXT_RANGE = f">={NEXT_MINOR},<{MAJOR}.{MINOR + 2}"

LOCKS = [rel for rel, _ in bump_version.LOCK_TARGETS]
CRATE_MANIFESTS = sorted(
    path.relative_to(REPO).as_posix()
    for pattern in ("rust/*/Cargo.toml", "*/*/Cargo.toml", "fuzz/Cargo.toml")
    for path in REPO.glob(pattern)
    if "target" not in path.parts
)
VERSIONED = sorted(
    {rel for rel, _ in bump_version.TARGETS + bump_version.LOCK_TARGETS}
    | {path.relative_to(REPO).as_posix() for path in bump_version.range_files()}
    | set(CRATE_MANIFESTS)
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


def corrupt_range(tree: Tree, rel: str, after: str, spec: str) -> int:
    """Give the first range at or after the line holding ``after`` the range ``spec``.

    Whatever the range was: its lower limit follows the minor version, not the
    current version, and a maintainer may have raised it.
    """
    lines = read(tree, rel).splitlines(keepends=True)
    start = next(i for i, line in enumerate(lines) if after in line)
    index, found = next(
        (i, match)
        for i in range(start, len(lines))
        if (match := bump_version.RANGE_RE.search(lines[i]))
    )
    begin, end = found.span("spec")
    lines[index] = lines[index][:begin] + spec + lines[index][end:]
    tree.write(rel, "".join(lines))
    return index + 1


def changed_lines(before: str, after: str) -> list[tuple[int, str, str]]:
    """The lines that differ, as (index, old, new)."""
    old, new = before.splitlines(keepends=True), after.splitlines(keepends=True)
    assert len(old) == len(new)
    return [(i, a, b) for i, (a, b) in enumerate(zip(old, new)) if a != b]


def snapshot(tree: Tree) -> dict[str, bytes]:
    return {
        path.relative_to(tree.root).as_posix(): path.read_bytes()
        for path in tree.root.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    }


def add_third_party_npm_entry(tree: Tree, rel: str, version: str) -> str:
    entry = f'"node_modules/other": {{\n      "version": "{version}"\n    }},\n    '
    text = read(tree, rel).replace('"node_modules/', entry + '"node_modules/', 1)
    tree.write(rel, text)
    return entry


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


@pytest.mark.parametrize("target", [NEXT_MICRO, NEXT_MINOR, NEXT_MAJOR])
def test_bump_changes_only_our_own_lock_entries(copy, target):
    # A third-party package may already have the version that we move to.
    add_third_party_npm_entry(copy, "typescript/package-lock.json", target)
    before = {rel: read(copy, rel) for rel in LOCKS}
    assert copy.run(SCRIPT, target).returncode == 0
    for rel in LOCKS:
        after = read(copy, rel)
        lines = after.splitlines()
        changes = changed_lines(before[rel], after)
        assert changes, rel
        for index, old, new in changes:
            assert old.replace(CURRENT, target) == new, rel
            # The top of an npm lock file and its blocks name the package on
            # the line above, as a `[[package]]` of a Cargo lock file does.
            assert re.search(r"tensogram|tensoscope", lines[index - 1]), (rel, new)


@pytest.mark.parametrize("rel", ["Cargo.toml", "rust/tensogram-cli/Cargo.toml"])
def test_a_third_party_exact_pin_is_left_alone(copy, rel):
    pins = (
        f'\nother = {{ version = "={CURRENT}" }}\n'
        f'tensogramish = {{ version = "={CURRENT}", features = [] }}\n'
        f'\n[dependencies.other-table]\nversion = "={CURRENT}"\n'
    )
    copy.write(rel, read(copy, rel) + pins)

    result = copy.run(SCRIPT, NEXT_MINOR, "--ranges")
    assert result.returncode == 0, result.stdout + result.stderr
    assert read(copy, rel).endswith(pins)

    check = copy.run(SCRIPT, "--check")
    assert check.returncode == 0, check.stderr


def test_a_pin_of_our_own_crate_is_bumped_in_a_multi_line_inline_table(copy):
    rel = "rust/tensogram-cli/Cargo.toml"
    pin = (
        "\n[target.'cfg(windows)'.dependencies]\n"
        f'tensogram-szip = {{ path = "x", features = [\n  "a",\n], version = "={CURRENT}" }}\n'
    )
    copy.write(rel, read(copy, rel) + pin)
    assert copy.run(SCRIPT, NEXT_MINOR).returncode == 0
    assert read(copy, rel).endswith(pin.replace(CURRENT, NEXT_MINOR))


def test_the_crates_of_the_workspace_say_which_pins_are_ours(copy):
    header = "[workspace.dependencies]\n"
    pin = f'tensogram-new = {{ path = "rust/new", version = "={CURRENT}" }}\n'
    before = read(copy, "Cargo.toml")
    with_member = before.replace("members = [", 'members = [\n    "rust/new",', 1)
    copy.write("Cargo.toml", with_member.replace(header, header + pin, 1))
    copy.write("rust/new/Cargo.toml", '[package]\nname = "tensogram-new"\n')
    assert copy.run(SCRIPT, NEXT_MINOR).returncode == 0
    assert pin.replace(CURRENT, NEXT_MINOR) in read(copy, "Cargo.toml")


# A dependency written as its own table has its `version` on a line by itself.
DEPENDENCY_TABLES = [
    ("rust/tensogram-wasm/Cargo.toml", "dependencies"),
    ("Cargo.toml", "workspace.dependencies"),
    ("rust/tensogram-wasm/Cargo.toml", "target.'cfg(unix)'.dependencies"),
    # Manifests that pin none of our crates today.
    ("python/bindings/Cargo.toml", "dev-dependencies"),
    ("rust/tensogram-encodings/Cargo.toml", "target.'cfg(unix)'.build-dependencies"),
]


@pytest.mark.parametrize("version", [CURRENT, f"={CURRENT}", "7.7.7", "=7.7.7"])
@pytest.mark.parametrize(("rel", "table"), DEPENDENCY_TABLES)
def test_a_third_party_dependency_table_is_left_alone(copy, rel, table, version):
    entry = f'\n[{table}.other]\nversion = "{version}"\n'
    copy.write(rel, read(copy, rel) + entry)

    result = copy.run(SCRIPT, NEXT_MINOR, "--ranges")
    assert result.returncode == 0, result.stdout + result.stderr
    assert read(copy, rel).endswith(entry)

    check = copy.run(SCRIPT, "--check")
    assert check.returncode == 0, check.stderr


@pytest.mark.parametrize("operator", ["=", ""])
@pytest.mark.parametrize("version", [CURRENT, "0.0.1"])
@pytest.mark.parametrize(("rel", "table"), DEPENDENCY_TABLES)
def test_an_own_dependency_table_is_bumped(copy, rel, table, version, operator):
    entry = f'\n[{table}.tensogram-ffi]\nversion = "{operator}{version}"\n'
    copy.write(rel, read(copy, rel) + entry)

    check = copy.run(SCRIPT, "--check")
    if version == CURRENT:
        assert check.returncode == 0, check.stderr
    else:
        line = read(copy, rel).count("\n")
        assert check.returncode == 1
        assert f"{rel}:{line}: " in check.stderr

    result = copy.run(SCRIPT, NEXT_MINOR, "--ranges")
    assert result.returncode == 0, result.stdout + result.stderr
    assert read(copy, rel).endswith(entry.replace(version, NEXT_MINOR))


def test_the_package_key_says_whose_a_renamed_dependency_is(copy):
    rel = "rust/tensogram-wasm/Cargo.toml"
    entry = '\n[dependencies.{}]\npackage = "{}"\nversion = "={}"\n'
    ours = entry.format("alias", "tensogram-ffi", CURRENT)
    theirs = entry.format("tensogram-ffi", "other", CURRENT)
    copy.write(rel, read(copy, rel) + ours + theirs)
    assert copy.run(SCRIPT, NEXT_MINOR).returncode == 0
    assert read(copy, rel).endswith(ours.replace(CURRENT, NEXT_MINOR) + theirs)


@pytest.mark.parametrize(
    ("rel", "table"),
    [
        ("Cargo.toml", "workspace.metadata.other"),
        ("rust/tensogram-grib/Cargo.toml", "package.metadata.other"),
        ("python/tensogram-zarr/pyproject.toml", "tool.other"),
        ("fortran/fpm.toml", "dependencies.other"),
    ],
)
def test_a_version_in_another_section_is_left_alone(copy, rel, table):
    entry = f'\n[{table}]\nversion = "{CURRENT}"\n'
    copy.write(rel, read(copy, rel) + entry)
    assert copy.run(SCRIPT, NEXT_MINOR, "--ranges").returncode == 0
    assert read(copy, rel).endswith(entry)
    check = copy.run(SCRIPT, "--check")
    assert check.returncode == 0, check.stderr


def test_a_manifest_that_is_not_toml_stops_the_bump(copy):
    rel = "fortran/fpm.toml"
    copy.write(rel, read(copy, rel) + "[broken\n")
    before = snapshot(copy)
    result = copy.run(SCRIPT, NEXT_MINOR)
    assert result.returncode == 1
    assert f"{rel}: not valid TOML" in result.stderr
    assert snapshot(copy) == before


def test_a_file_with_the_name_of_a_temporary_file_is_left_alone(copy):
    theirs = ["fortran/fpm.toml.bump-tmp", "VERSION.bump-tmp"]
    for rel in theirs:
        copy.write(rel, "mine\n")
    assert copy.run(SCRIPT, NEXT_MINOR).returncode == 0
    assert [read(copy, rel) for rel in theirs] == ["mine\n", "mine\n"]
    left = [path.name for path in copy.root.rglob("*.bump-tmp")]
    assert sorted(left) == ["VERSION.bump-tmp", "fpm.toml.bump-tmp"]


def test_bump_covers_the_earthkit_package(copy):
    rel = "python/tensogram-earthkit/pyproject.toml"
    assert copy.run(SCRIPT, NEXT_MINOR, "--ranges").returncode == 0
    text = read(copy, rel)
    assert f'\nversion = "{NEXT_MINOR}"\n' in text
    assert f'"tensogram{NEXT_RANGE}"' in text
    assert f'"tensogram-xarray{NEXT_RANGE}"' in text


def test_third_party_entries_at_the_same_version_are_byte_identical(copy):
    crates = (
        f'\n[[package]]\nname = "other"\nversion = "{CURRENT}"\n'
        'source = "registry+https://example.invalid/index"\n'
        f'\n[[package]]\nname = "tensogram"\nversion = "{CURRENT}"\n'
        'source = "registry+https://example.invalid/index"\n'
    )
    copy.write("Cargo.lock", read(copy, "Cargo.lock") + crates)
    rel = "typescript/package-lock.json"
    npm = add_third_party_npm_entry(copy, rel, CURRENT)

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


# ── A bump that cannot be completed ──────────────────────────────────────


@pytest.fixture
def in_copy(copy: Tree, monkeypatch: pytest.MonkeyPatch) -> Tree:
    """The copy, for calling the script in this process."""
    monkeypatch.setattr(bump_version, "REPO", copy.root)
    return copy


def intercept_writes(monkeypatch: pytest.MonkeyPatch, before_write) -> None:
    for method in ("write_text", "write_bytes"):
        real = getattr(Path, method)

        def write(path, data, *args, real=real, **kwargs):
            before_write(path)
            return real(path, data, *args, **kwargs)

        monkeypatch.setattr(Path, method, write)


def failing_on(name: str, error: BaseException):
    def before_write(path: Path) -> None:
        if path.name.startswith(name):
            raise error

    return before_write


@pytest.mark.parametrize(
    ("rel", "damage"),
    [
        ("fortran/fpm.toml", lambda path: path.write_text("name = 'x'\n")),
        ("Cargo.lock", lambda path: path.unlink()),
        ("examples/jupyter/environment.yml", lambda path: path.write_bytes(b"\xff\n")),
    ],
    ids=["no version entry", "missing file", "unreadable file"],
)
def test_a_tree_that_cannot_be_bumped_is_left_alone(in_copy, capsys, rel, damage):
    damage(in_copy.root / rel)
    before = snapshot(in_copy)

    assert bump_version.run_bump(CURRENT, NEXT_MINOR, ranges=True) == 1

    assert snapshot(in_copy) == before
    err = capsys.readouterr().err
    assert "Nothing was changed" in err
    assert Path(rel).name in err


def test_a_write_error_leaves_every_file_as_it_was(in_copy, monkeypatch, capsys):
    before = snapshot(in_copy)
    intercept_writes(monkeypatch, failing_on("fpm.toml", OSError("disk full")))

    assert bump_version.run_bump(CURRENT, NEXT_MINOR, ranges=True) == 1

    assert snapshot(in_copy) == before
    err = capsys.readouterr().err
    assert "Could not write fortran/fpm.toml: disk full" in err
    assert "Every file is as it was before" in err


def test_an_interrupted_bump_leaves_every_file_as_it_was(in_copy, monkeypatch, capsys):
    before = snapshot(in_copy)
    intercept_writes(monkeypatch, failing_on("fpm.toml", KeyboardInterrupt()))

    with pytest.raises(KeyboardInterrupt):
        bump_version.run_bump(CURRENT, NEXT_MINOR, ranges=True)

    assert snapshot(in_copy) == before
    assert "Interrupted while writing fortran/fpm.toml" in capsys.readouterr().err


def test_files_that_cannot_be_put_back_are_named(in_copy, monkeypatch, capsys):
    writes_of_cargo_toml: list[Path] = []

    def before_write(path: Path) -> None:
        if path.name.startswith("fpm.toml"):
            raise OSError("disk full")
        if path.parent == in_copy.root and path.name.startswith("Cargo.toml"):
            writes_of_cargo_toml.append(path)
            if len(writes_of_cargo_toml) > 1:
                raise OSError("disk full")

    intercept_writes(monkeypatch, before_write)

    assert bump_version.run_bump(CURRENT, NEXT_MINOR, ranges=True) == 1

    err = capsys.readouterr().err
    assert "could not be put back:\n  Cargo.toml\n" in err
    assert "git restore -- Cargo.toml\n" in err
    assert read(in_copy, "VERSION") == CURRENT + "\n"


def test_version_is_written_last(in_copy, monkeypatch):
    written: list[str] = []
    intercept_writes(monkeypatch, lambda path: written.append(path.name))

    assert bump_version.run_bump(CURRENT, NEXT_MINOR, ranges=True) == 0

    assert [name for name in written if name.startswith("VERSION")] == written[-1:]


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
    ],
)
def test_check_names_the_file_and_line_that_is_wrong(copy, rel, after, old, new):
    number = corrupt(copy, rel, after, old, new)
    result = copy.run(SCRIPT, "--check")
    assert result.returncode == 1, result.stdout
    assert f"{rel}:{number}: " in result.stderr


@pytest.mark.parametrize(
    ("rel", "after", "spec"),
    [
        ("examples/jupyter/environment.yml", "- pip:", "<0.1"),
        ("python/bindings/pyproject.toml", "zarr = [", f">={NEXT_MAJOR}"),
        ("python/tensogram-xarray/pyproject.toml", "dependencies", "==0.0.1"),
    ],
)
def test_check_names_the_file_and_line_of_a_wrong_range(copy, rel, after, spec):
    number = corrupt_range(copy, rel, after, spec)
    result = copy.run(SCRIPT, "--check")
    assert result.returncode == 1, result.stdout
    assert f"{rel}:{number}: " in result.stderr


def test_check_reports_a_range_that_it_cannot_read(copy):
    rel = "examples/jupyter/environment.yml"
    number = corrupt_range(copy, rel, "- pip:", "==1.0rc1")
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


# ── The release preflight ────────────────────────────────────────────────


def test_the_preflight_installs_python_before_the_version_check():
    """The CI image has no Python of its own: `make version-check` needs one."""
    path = REPO / ".github" / "workflows" / "release-preflight.yml"
    steps = yaml.safe_load(path.read_text())["jobs"]["preflight"]["steps"]
    runs = [step.get("run", "") for step in steps]
    check = next(i for i, run in enumerate(runs) if "make version-check" in run)
    installed = " ".join(run for run in runs[:check] if "apt-get install" in run)
    assert "python3" in installed.split()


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
