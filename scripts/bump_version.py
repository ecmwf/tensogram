#!/usr/bin/env python3
# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.
"""Bump the project version across every file that carries it.

The ``VERSION`` file at the repo root is the single source of truth. This
script rewrites it, every manifest, and the entries of the project's own
packages in the lock files. It then lists the other lines that still mention
the old version.

Usage:
    python3 scripts/bump_version.py X.Y.Z [--ranges]
    python3 scripts/bump_version.py --check

Dependency ranges on a tensogram package (``tensogram>=X.Y.0,<X.(Y+1)``) are
rewritten only with ``--ranges``, because the ``<`` ceiling is a compatibility
policy and not a copy of the version.

``--check`` edits nothing. It fails if a manifest or a lock entry differs from
``VERSION``, or if a dependency range does not admit it.

Lock files are edited as text: no network, no build, and the entries of other
packages are not touched.

The set of edited locations mirrors the "SINGLE SOURCE OF TRUTH FOR VERSION"
section of ``AGENTS.md``. Generated/git-ignored manifests (e.g.
``typescript/wasm/package.json``, produced by wasm-pack) are deliberately
NOT edited here — they are regenerated from the crate version at build time.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from functools import partial
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")

# Workspace members inherit the version from the root Cargo.toml
# [workspace.package] block, so a single edit there covers all of them.
# The lists below name the files that carry an *independent* version string.
#
# Each entry is (path, [(label, regex with a group named "version")]). Only the
# "version" group is rewritten, so an unrelated version string (e.g. a
# dependency on a third-party package) is never touched.
Spec = tuple[str, str]

_VERSION = r"(?P<version>\d+\.\d+\.\d+)"


def _cargo_workspace_version() -> list[Spec]:
    # root [workspace.package] version = "X.Y.Z"
    return [("[workspace.package] version", rf'(?m)^version\s*=\s*"{_VERSION}"')]


def _cargo_pinned_internal_deps() -> list[Spec]:
    # Pinned internal workspace deps: version = "=X.Y.Z"
    return [("pin of an internal crate", rf'version\s*=\s*"={_VERSION}"')]


def _toml_version() -> list[Spec]:
    return [("package version", rf'(?m)^version\s*=\s*"{_VERSION}"')]


def _json_version() -> list[Spec]:
    return [("package version", rf'"version"\s*:\s*"{_VERSION}"')]


def _cmake_project_version() -> list[Spec]:
    return [("project() version", rf"project\([^)]*VERSION\s+{_VERSION}")]


def _npm_lock_versions(*names: str) -> list[Spec]:
    # An npm `package-lock.json` contains a `"version"` for EVERY dependency, so
    # anchor on the `"name"` that precedes the version of one of our packages:
    # the lock's own two self-referential blocks, and the block of a package
    # linked with `file:`.
    return [
        (
            f"lock entry of {name}",
            rf'"name"\s*:\s*"{re.escape(name)}"\s*,\s*\n\s*"version"\s*:\s*"{_VERSION}"',
        )
        for name in names
    ]


def _cargo_lock_versions() -> list[Spec]:
    # A `[[package]]` named tensogram* without a `source` is one of the crates
    # in this tree. One with a `source` comes from a registry and keeps its own
    # version.
    pattern = (
        r'(?m)^\[\[package\]\]\nname = "(?P<name>tensogram(?:-[a-z0-9-]+)?)"\n'
        r'version = "(?P<version>[^"\n]+)"\n(?!source = )'
    )
    return [("lock entry", pattern)]


# Every Cargo.toml that pins an internal workspace crate does so with
# `version = "=X.Y.Z"`. Those pins live in member *and* excluded crates, so
# we rewrite the `=`-pin token in all of them. The root Cargo.toml also
# carries the [workspace.package] version that the members inherit.
_INTERNAL_CARGO_TOMLS = [
    "rust/tensogram/Cargo.toml",
    "rust/tensogram-cli/Cargo.toml",
    "rust/tensogram-ffi/Cargo.toml",
    "rust/tensogram-sz3/Cargo.toml",
    "rust/tensogram-grib/Cargo.toml",
    "rust/tensogram-netcdf/Cargo.toml",
    "rust/tensogram-wasm/Cargo.toml",
]

# Manifests.
TARGETS: list[tuple[str, list[Spec]]] = [
    # Root Cargo.toml carries BOTH the [workspace.package] version (covers all
    # inheriting members) AND the pinned internal dependency strings.
    ("Cargo.toml", _cargo_workspace_version() + _cargo_pinned_internal_deps()),
    # Cargo packages excluded from the default workspace (own version field).
    ("python/bindings/Cargo.toml", _toml_version()),
    ("rust/tensogram-grib/Cargo.toml", _toml_version()),
    ("rust/tensogram-netcdf/Cargo.toml", _toml_version()),
    ("rust/tensogram-wasm/Cargo.toml", _toml_version()),
    # Internal `version = "=X.Y.Z"` pins in every crate that references a
    # sibling crate (covers tensogram-cli/ffi/sz3/grib/netcdf/wasm/tensogram).
    *((p, _cargo_pinned_internal_deps()) for p in _INTERNAL_CARGO_TOMLS),
    # Python packages.
    ("python/bindings/pyproject.toml", _toml_version()),
    ("python/tensogram-xarray/pyproject.toml", _toml_version()),
    ("python/tensogram-zarr/pyproject.toml", _toml_version()),
    ("python/tensogram-anemoi/pyproject.toml", _toml_version()),
    ("python/tensogram-earthkit/pyproject.toml", _toml_version()),
    ("examples/jupyter/pyproject.toml", _toml_version()),
    # JS packages that are version-controlled (NOT the generated wasm output).
    ("typescript/package.json", _json_version()),
    ("examples/typescript/package.json", _json_version()),
    # Tensoscope (standalone viewer app) follows the project version like the
    # other subpackages.
    ("tensoscope/package.json", _json_version()),
    # Fortran binding.
    ("fortran/fpm.toml", _toml_version()),
    ("fortran/CMakeLists.txt", _cmake_project_version()),
]

# Committed lock files. A test fails if a tracked lock file is missing here.
LOCK_TARGETS: list[tuple[str, list[Spec]]] = [
    ("Cargo.lock", _cargo_lock_versions()),
    ("rust/tensogram-wasm/Cargo.lock", _cargo_lock_versions()),
    ("tests/remote-parity/drivers/rust_driver/Cargo.lock", _cargo_lock_versions()),
    ("typescript/package-lock.json", _npm_lock_versions("@ecmwf.int/tensogram")),
    (
        "examples/typescript/package-lock.json",
        _npm_lock_versions("tensogram-typescript-examples", "@ecmwf.int/tensogram"),
    ),
    (
        "tests/remote-parity/drivers/package-lock.json",
        _npm_lock_versions("@ecmwf.int/tensogram"),
    ),
    (
        "tensoscope/package-lock.json",
        _npm_lock_versions("tensoscope", "@ecmwf.int/tensogram"),
    ),
]

# Files that may require a tensogram package by a version range. These are
# patterns, so a new package or example is covered without being listed.
RANGE_FILES = (
    "python/*/pyproject.toml",
    "examples/*/pyproject.toml",
    "examples/*/environment.yml",
    "examples/*/requirements*.txt",
)

_CLAUSE = r"(?:===|==|~=|!=|<=|>=|<|>|=)\s*[0-9][\w.*+!-]*"
# A requirement on `tensogram` or `tensogram-<name>` that limits the version.
RANGE_RE = re.compile(
    r"(?<![\w.-])tensogram(?:[-_][a-z0-9]+)*(?![\w-])\s*(?:\[[^\]\n]*\])?\s*"
    rf"(?P<spec>{_CLAUSE}(?:\s*,\s*{_CLAUSE})*)",
    re.IGNORECASE,
)
_COMMENT_RE = re.compile(r"(?:^|(?<=\s))#.*")


def read_current_version() -> str:
    return (REPO / "VERSION").read_text().strip()


def _line_of(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _with_version(match: re.Match[str], new: str) -> str:
    start, end = (i - match.start() for i in match.span("version"))
    return match[0][:start] + new + match[0][end:]


def apply_edits(new: str) -> list[str]:
    """Rewrite manifests and lock files. Returns the files actually changed.

    A missing file or entry is left to :func:`check_versions` to report.
    """
    changed: list[str] = []
    for rel, specs in TARGETS + LOCK_TARGETS:
        path = REPO / rel
        if not path.exists():
            continue
        text = original = path.read_text(encoding="utf-8")
        for _, pattern in specs:
            text = re.sub(pattern, partial(_with_version, new=new), text)
        if text != original:
            path.write_text(text, encoding="utf-8")
            if rel not in changed:
                changed.append(rel)
    return changed


def check_versions(current: str) -> list[str]:
    """Problems in the manifests and lock files, as ``file:line: message``."""
    problems: list[str] = []
    for rel, specs in TARGETS + LOCK_TARGETS:
        path = REPO / rel
        if not path.exists():
            problems.append(f"{rel}: listed file is missing")
            continue
        text = path.read_text(encoding="utf-8")
        for label, pattern in specs:
            matches = list(re.finditer(pattern, text))
            if not matches:
                problems.append(f"{rel}: no {label} found")
            for match in matches:
                if match["version"] == current:
                    continue
                name = f" of {match['name']}" if "name" in match.groupdict() else ""
                line = _line_of(text, match.start("version"))
                problems.append(
                    f"{rel}:{line}: {label}{name} is {match['version']}, expected {current}"
                )
    return problems


def range_files() -> list[Path]:
    return sorted({path for pattern in RANGE_FILES for path in REPO.glob(pattern)})


def find_ranges() -> list[tuple[str, int, re.Match[str]]]:
    """Every range on a tensogram package, as (file, line number, match)."""
    found: list[tuple[str, int, re.Match[str]]] = []
    for path in range_files():
        rel = path.relative_to(REPO).as_posix()
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for match in RANGE_RE.finditer(_COMMENT_RE.sub("", line)):
                found.append((rel, number, match))
    return found


def _release(text: str) -> tuple[int, ...]:
    """``X[.Y[.Z]]`` as three numbers."""
    if not re.fullmatch(r"\d+(\.\d+){0,2}", text):
        raise ValueError(f"not a release version: {text!r}")
    parts = [int(part) for part in text.split(".")]
    return tuple(parts + [0] * (3 - len(parts)))


def admits(spec: str, version: str) -> bool:
    """Whether the version range ``spec`` allows ``version``.

    Knows the PEP 440 operators on release versions, and conda's ``=`` prefix
    match. Raises ``ValueError`` for anything else, so that a range that cannot
    be judged is reported instead of being passed.
    """
    wanted = _release(version)
    allowed = True
    for clause in spec.split(","):
        parsed = re.fullmatch(r"\s*(==|~=|!=|<=|>=|<|>|=)\s*(\S+)\s*", clause)
        if not parsed:
            raise ValueError(f"unknown clause: {clause!r}")
        operator, text = parsed.groups()
        wildcard = text.endswith(".*")
        if wildcard and operator not in ("==", "!=", "="):
            raise ValueError(f"wildcard not allowed: {clause!r}")
        text = text.removesuffix(".*")
        bound = _release(text)
        size = len(text.split("."))
        prefix = wanted[:size] == bound[:size]
        equal = prefix if wildcard else wanted == bound
        if operator == "~=":
            if size < 2:
                raise ValueError(f"'~=' needs two numbers: {clause!r}")
            matches = wanted >= bound and wanted[: size - 1] == bound[: size - 1]
        else:
            matches = {
                "==": equal,
                "!=": not equal,
                "=": prefix,
                ">=": wanted >= bound,
                "<=": wanted <= bound,
                ">": wanted > bound,
                "<": wanted < bound,
            }[operator]
        allowed = allowed and matches
    return allowed


def check_ranges(version: str) -> list[str]:
    """Ranges that do not admit ``version``, as ``file:line: message``."""
    problems: list[str] = []
    for rel, line, match in find_ranges():
        try:
            if not admits(match["spec"], version):
                problems.append(f"{rel}:{line}: `{match[0]}` does not admit {version}")
        except ValueError:
            problems.append(f"{rel}:{line}: cannot read the range in `{match[0]}`")
    return problems


def policy_range(version: str) -> str:
    major, minor, _ = version.split(".")
    return f">={major}.{minor}.0,<{major}.{int(minor) + 1}"


def rewrite_ranges(new: str) -> list[str]:
    """Set every range on a tensogram package to the range of ``new``."""
    spec = policy_range(new)
    rewritten: list[str] = []
    for path in range_files():
        rel = path.relative_to(REPO).as_posix()
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        for index, line in enumerate(lines):
            # From the right, so that the offsets of earlier matches stay true.
            matches = list(RANGE_RE.finditer(_COMMENT_RE.sub("", line)))
            for match in reversed(matches):
                if match["spec"] == spec:
                    continue
                start, end = match.span("spec")
                lines[index] = lines[index][:start] + spec + lines[index][end:]
                rewritten.append(f"{rel}:{index + 1}")
        text = "".join(lines)
        if text != path.read_text(encoding="utf-8"):
            path.write_text(text, encoding="utf-8")
    return rewritten


def scan_for_stragglers(old: str) -> list[str] | None:
    """Lines outside the checked places that still mention ``old``.

    Lock entries and ranges are left out: they are checked exactly. Returns
    ``None`` if the tree cannot be searched.
    """
    try:
        out = subprocess.run(
            ["git", "grep", "-n", "-I", "--fixed-strings", old],
            check=False,
            cwd=REPO,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        return None
    # git grep exits 1 when there are no matches — that's success for us.
    if out.returncode not in (0, 1):
        return None
    ignored_files = (
        "CHANGELOG.md",  # historical release entries legitimately mention old versions
        "Cargo.lock",  # other crates may have the same version number
        "package-lock.json",  # likewise
        "/SZ3/",  # vendored upstream sources
        "scripts/bump_version.py",  # this script's own doc examples
    )
    ranges = {(rel, line) for rel, line, _ in find_ranges()}
    left: list[str] = []
    for entry in out.stdout.splitlines():
        path, line, _ = entry.split(":", 2)
        if any(name in path for name in ignored_files) or (path, int(line)) in ranges:
            continue
        left.append(entry)
    return left


def _print_list(title: str, lines: list[str], *, file=None) -> None:
    print(title, file=file)
    for line in lines:
        print(f"  {line}", file=file)


def run_check(current: str) -> int:
    ranges = check_ranges(current)
    problems = check_versions(current) + ranges
    if problems:
        title = f"Version check failed (VERSION is {current}):"
        _print_list(title, problems, file=sys.stderr)
        if ranges:
            print(
                f"Rewrite the ranges with: make bump-version VERSION={current} RANGES=1",
                file=sys.stderr,
            )
        return 1
    print(f"All manifests, lock files and dependency ranges match VERSION ({current}).")
    return 0


def run_bump(current: str, new: str, *, ranges: bool) -> int:
    print(f"Bumping version {current} -> {new}")
    (REPO / "VERSION").write_text(new + "\n")
    changed = apply_edits(new)
    _print_list(f"Updated {len(changed)} manifest(s) and lock file(s):", changed)
    if ranges:
        rewritten = rewrite_ranges(new)
        _print_list(
            f"Rewrote {len(rewritten)} dependency range(s) to {policy_range(new)}:",
            rewritten,
        )
    print()

    if current != new:
        left = scan_for_stragglers(current)
        if left is None:
            print(f"Not a Git work tree: did not search for other uses of {current}.")
        elif left:
            _print_list(
                f"Other lines that still say {current} (check that each one is history "
                "and not a version to update):",
                left,
            )
        else:
            print(f"No other line says {current}.")
        print()

    problems = check_versions(new)
    if problems:
        _print_list("NOT bumped, fix these by hand:", problems, file=sys.stderr)

    excluded = check_ranges(new)
    if excluded:
        _print_list(
            "Dependency ranges that exclude the new version "
            "(`make version-check` fails until they admit it):",
            excluded,
        )
        print(
            f"Rewrite every tensogram range to {policy_range(new)} with:\n"
            f"  make bump-version VERSION={new} RANGES=1"
        )
        print()

    print("Next steps (not done automatically):")
    print("  - add a new release entry header to CHANGELOG.md")
    print("  - run `make version-check`, review the diff and commit")
    return 1 if problems else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("version", nargs="?", help="new version X.Y.Z")
    ap.add_argument(
        "--ranges",
        action="store_true",
        help="also rewrite every dependency range on a tensogram package",
    )
    ap.add_argument(
        "--check",
        action="store_true",
        help="edit nothing: check manifests, lock files and ranges against VERSION",
    )
    args = ap.parse_args()

    current = read_current_version()

    if args.check:
        if args.ranges:
            ap.error("--check edits nothing and takes no --ranges")
        return run_check(current)

    if not args.version:
        ap.error("a new version is required unless --check is given")
    if not SEMVER_RE.match(args.version):
        ap.error(f"version must be MAJOR.MINOR.MICRO (got {args.version!r})")
    return run_bump(current, args.version, ranges=args.ranges)


if __name__ == "__main__":
    raise SystemExit(main())
