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

All new contents are worked out and checked before the first file is written,
and ``VERSION`` is written last. If a write fails or is interrupted, the files
are put back.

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

In a TOML manifest a version counts only in the section that holds ours: the
package's own version, and dependencies on the crates of this tree. Needs
Python 3.11 or newer (``tomllib``).

The set of edited locations mirrors the "SINGLE SOURCE OF TRUTH FOR VERSION"
section of ``AGENTS.md``. Generated/git-ignored manifests (e.g.
``typescript/wasm/package.json``, produced by wasm-pack) are deliberately
NOT edited here — they are regenerated from the crate version at build time.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

REPO = Path(__file__).resolve().parent.parent

SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")

# Workspace members inherit the version from the root Cargo.toml
# [workspace.package] block, so a single edit there covers all of them.
# The lists below name the files that carry an *independent* version string.
#
# Each entry is (path, [Spec]). A spec finds matches with a group named
# "version". Only that group is rewritten, so an unrelated version string (e.g.
# a dependency on a third-party package) is never touched.
Finder = Callable[[str], list[re.Match[str]]]


class Spec(NamedTuple):
    label: str
    find: Finder
    required: bool = True  # whether a file without any match is a problem


_VERSION = r"(?P<version>\d+\.\d+\.\d+)"

# A quoted `X.Y.Z` or `=X.Y.Z` anywhere in a TOML file.
_QUOTED_VERSION = re.compile(rf"""(["'])(?:=\s*)?{_VERSION}\1""")
_MARK = "@bumped-here@"
_DEPENDENCY_TABLES = ("dependencies", "dev-dependencies", "build-dependencies")


def _matching(pattern: str) -> Finder:
    return lambda text: list(re.finditer(pattern, text))


def _path_of(node: object, mark: str) -> tuple | None:
    """The keys that lead to the string holding ``mark`` in parsed TOML."""
    if isinstance(node, str):
        return () if mark in node else None
    if isinstance(node, dict):
        items = node.items()
    elif isinstance(node, list):
        items = enumerate(node)
    else:
        return None
    for key, value in items:
        rest = _path_of(value, mark)
        if rest is not None:
            return (key, *rest)
    return None


def _toml_versions(wanted: Callable[[tuple, dict], bool]) -> Finder:
    """Find the quoted versions of a TOML text that stand where ``wanted`` says.

    Each one is marked in turn and the text parsed, so that ``tomllib``, not a
    pattern, says which section and key it belongs to.
    """

    def find(text: str) -> list[re.Match[str]]:
        found = []
        for match in _QUOTED_VERSION.finditer(text):
            start, end = match.span("version")
            data = tomllib.loads(text[:start] + _MARK + text[end:])
            path = _path_of(data, _MARK)  # None: in a comment, for instance
            if path is not None and wanted(path, data):
                found.append(match)
        return found

    return find


def _toml_version(*keys: str) -> list[Spec]:
    """The version at exactly ``keys``, such as ``("package", "version")``."""
    label = f"[{'.'.join(keys[:-1])}] version" if keys[:-1] else "version"
    return [Spec(label, _toml_versions(lambda path, data: path == keys))]


def _read_toml(rel: str) -> dict:
    return tomllib.loads((REPO / rel).read_text(encoding="utf-8"))


def crate_manifests() -> list[str]:
    """The manifest of every crate that the root ``Cargo.toml`` lists."""
    workspace = _read_toml("Cargo.toml")["workspace"]
    folders = workspace.get("members", []) + workspace.get("exclude", [])
    return [f"{folder}/Cargo.toml" for folder in folders]


def own_crates() -> set[str]:
    """The names of the crates in this tree, as their manifests give them."""
    manifests = [rel for rel in crate_manifests() if (REPO / rel).exists()]
    return {_read_toml(rel)["package"]["name"] for rel in manifests}


def _cargo_internal_deps(*, required: bool) -> list[Spec]:
    # The requirement of a dependency on one of our crates, written as
    # `name = "=X.Y.Z"`, `name = { version = "=X.Y.Z" }` or as its own table.
    ours = own_crates()

    def wanted(path: tuple, data: dict) -> bool:
        if path[-1] == "version":
            path = path[:-1]
        *table, name = path
        if not table or table[-1] not in _DEPENDENCY_TABLES:
            return False
        above = table[:-1]  # what the dependency table itself stands in
        for_a_target = len(above) == 2 and above[0] == "target"
        if above not in ([], ["workspace"]) and not for_a_target:
            return False
        entry = data
        for key in path:
            entry = entry[key]
        # A renamed dependency says which crate it is in `package`.
        if isinstance(entry, dict):
            name = entry.get("package", name)
        return name in ours

    return [Spec("pin of an internal crate", _toml_versions(wanted), required)]


def _json_version() -> list[Spec]:
    pattern = rf'"version"\s*:\s*"{_VERSION}"'
    return [Spec("package version", _matching(pattern))]


def _cmake_project_version() -> list[Spec]:
    pattern = rf"project\([^)]*VERSION\s+{_VERSION}"
    return [Spec("project() version", _matching(pattern))]


def _npm_lock_versions(*names: str) -> list[Spec]:
    # An npm `package-lock.json` contains a `"version"` for EVERY dependency, so
    # anchor on the `"name"` that precedes the version of one of our packages:
    # the lock's own two self-referential blocks, and the block of a package
    # linked with `file:`.
    return [
        Spec(
            f"lock entry of {name}",
            _matching(
                rf'"name"\s*:\s*"{re.escape(name)}"\s*,\s*\n\s*"version"\s*:\s*"{_VERSION}"'
            ),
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
    return [Spec("lock entry", _matching(pattern))]


# The crates that pin a sibling today: each of these must hold such a pin. The
# others are looked at too, so that a new pin is bumped wherever it is added.
_INTERNAL_CARGO_TOMLS = [
    "rust/tensogram/Cargo.toml",
    "rust/tensogram-cli/Cargo.toml",
    "rust/tensogram-ffi/Cargo.toml",
    "rust/tensogram-sz3/Cargo.toml",
    "rust/tensogram-grib/Cargo.toml",
    "rust/tensogram-netcdf/Cargo.toml",
    "rust/tensogram-wasm/Cargo.toml",
]

_PINS = _cargo_internal_deps(required=True)
_PINS_IF_ANY = _cargo_internal_deps(required=False)

# Manifests.
TARGETS: list[tuple[str, list[Spec]]] = [
    # Root Cargo.toml carries BOTH the [workspace.package] version (covers all
    # inheriting members) AND the pinned internal dependency strings.
    ("Cargo.toml", _toml_version("workspace", "package", "version") + _PINS),
    # Cargo packages excluded from the default workspace (own version field).
    ("python/bindings/Cargo.toml", _toml_version("package", "version")),
    ("rust/tensogram-grib/Cargo.toml", _toml_version("package", "version")),
    ("rust/tensogram-netcdf/Cargo.toml", _toml_version("package", "version")),
    ("rust/tensogram-wasm/Cargo.toml", _toml_version("package", "version")),
    # Internal `version = "=X.Y.Z"` pins of every crate on a sibling crate.
    *((p, _PINS) for p in _INTERNAL_CARGO_TOMLS),
    *((p, _PINS_IF_ANY) for p in crate_manifests() if p not in _INTERNAL_CARGO_TOMLS),
    # Python packages.
    ("python/bindings/pyproject.toml", _toml_version("project", "version")),
    ("python/tensogram-xarray/pyproject.toml", _toml_version("project", "version")),
    ("python/tensogram-zarr/pyproject.toml", _toml_version("project", "version")),
    ("python/tensogram-anemoi/pyproject.toml", _toml_version("project", "version")),
    ("python/tensogram-earthkit/pyproject.toml", _toml_version("project", "version")),
    ("examples/jupyter/pyproject.toml", _toml_version("project", "version")),
    # JS packages that are version-controlled (NOT the generated wasm output).
    ("typescript/package.json", _json_version()),
    ("examples/typescript/package.json", _json_version()),
    # Tensoscope (standalone viewer app) follows the project version like the
    # other subpackages.
    ("tensoscope/package.json", _json_version()),
    # Fortran binding.
    ("fortran/fpm.toml", _toml_version("version")),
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


def _find(rel: str, spec: Spec, text: str) -> list[re.Match[str]]:
    try:
        return spec.find(text)
    except tomllib.TOMLDecodeError as error:
        raise OSError(f"{rel}: not valid TOML: {error}") from error


def _text(rel: str, planned: dict[str, str]) -> str:
    """The content of ``rel``: the planned one if it is to be rewritten."""
    if rel in planned:
        return planned[rel]
    try:
        return (REPO / rel).read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise OSError(f"{rel} is not UTF-8: {error.reason}") from error


def apply_edits(new: str, planned: dict[str, str]) -> list[str]:
    """Plan the new manifests and lock files. Returns the files that change.

    A missing file or entry is left to :func:`check_versions` to report.
    """
    changed: list[str] = []
    for rel, specs in TARGETS + LOCK_TARGETS:
        if not (REPO / rel).exists():
            continue
        text = original = _text(rel, planned)
        for spec in specs:
            # From the end, so that the offsets of earlier matches stay true.
            for match in reversed(_find(rel, spec, text)):
                start, end = match.span("version")
                text = text[:start] + new + text[end:]
        if text != original:
            planned[rel] = text
            if rel not in changed:
                changed.append(rel)
    return changed


def check_versions(current: str, planned: dict[str, str] | None = None) -> list[str]:
    """Problems in the manifests and lock files, as ``file:line: message``."""
    problems: list[str] = []
    for rel, specs in TARGETS + LOCK_TARGETS:
        if not (REPO / rel).exists():
            problems.append(f"{rel}: listed file is missing")
            continue
        try:
            text = _text(rel, planned or {})
            found = [(spec, _find(rel, spec, text)) for spec in specs]
        except OSError as error:
            problems.append(str(error))
            continue
        for spec, matches in found:
            if not matches and spec.required:
                problems.append(f"{rel}: no {spec.label} found")
            for match in matches:
                if match["version"] == current:
                    continue
                name = f" of {match['name']}" if "name" in match.groupdict() else ""
                line = _line_of(text, match.start("version"))
                problems.append(
                    f"{rel}:{line}: {spec.label}{name} is {match['version']}, expected {current}"
                )
    return problems


def range_files() -> list[Path]:
    return sorted({path for pattern in RANGE_FILES for path in REPO.glob(pattern)})


def find_ranges(
    planned: dict[str, str] | None = None,
) -> list[tuple[str, int, re.Match[str]]]:
    """Every range on a tensogram package, as (file, line number, match)."""
    found: list[tuple[str, int, re.Match[str]]] = []
    for path in range_files():
        rel = path.relative_to(REPO).as_posix()
        for number, line in enumerate(_text(rel, planned or {}).splitlines(), 1):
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


def rewrite_ranges(new: str, planned: dict[str, str]) -> list[str]:
    """Plan the range of ``new`` for every range on a tensogram package."""
    spec = policy_range(new)
    rewritten: list[str] = []
    for path in range_files():
        rel = path.relative_to(REPO).as_posix()
        original = _text(rel, planned)
        lines = original.splitlines(keepends=True)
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
        if text != original:
            planned[rel] = text
    return rewritten


def _replace(path: Path, data: bytes) -> None:
    """Give ``path`` new content in one step, so it is never half written."""
    # A name of its own, so that no existing file is overwritten.
    prefix = f"{path.name}."
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=prefix, suffix=".bump-tmp")
    temporary = Path(name)
    try:
        os.close(handle)
        temporary.write_bytes(data)
        shutil.copymode(path, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _put_back(originals: dict[str, bytes]) -> list[str]:
    """Restore the files that differ from before. Returns those that could not."""
    stuck: list[str] = []
    for rel, data in originals.items():
        try:
            if (REPO / rel).read_bytes() != data:
                _replace(REPO / rel, data)
        except OSError:
            stuck.append(rel)
    return stuck


def write_files(planned: dict[str, str]) -> None:
    """Write every planned file, in order, or leave all of them as they were."""
    originals = {rel: (REPO / rel).read_bytes() for rel in planned}
    writing = ""
    try:
        for writing, text in planned.items():
            _replace(REPO / writing, text.encode("utf-8"))
    except BaseException as error:
        stuck = _put_back(originals)
        if isinstance(error, KeyboardInterrupt):
            print(f"Interrupted while writing {writing}.", file=sys.stderr)
        else:
            print(f"Could not write {writing}: {error}", file=sys.stderr)
        if stuck:
            _print_list(
                "These files are changed and could not be put back:",
                stuck,
                file=sys.stderr,
            )
            print(
                "Put them back with this (it also drops your other uncommitted "
                f"changes in them):\n  git restore -- {' '.join(stuck)}",
                file=sys.stderr,
            )
        else:
            print("Every file is as it was before the bump.", file=sys.stderr)
        raise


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
    planned: dict[str, str] = {}
    try:
        changed = apply_edits(new, planned)
        rewritten = rewrite_ranges(new, planned) if ranges else []
        problems = check_versions(new, planned)
    except OSError as error:
        problems = [str(error)]
    if problems:
        _print_list("Nothing was changed. Fix these first:", problems, file=sys.stderr)
        return 1

    # Last, so that a bump that was cut short still reads as the old version.
    planned["VERSION"] = new + "\n"
    try:
        write_files(planned)
    except OSError:
        return 1

    _print_list(f"Updated {len(changed)} manifest(s) and lock file(s):", changed)
    if ranges:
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
    return 0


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
