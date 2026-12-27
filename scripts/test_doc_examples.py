#!/usr/bin/env python3
# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""Run the code examples in ``docs/src/**/*.md`` and in the READMEs.

mdBook code blocks are not exercised by ``cargo test`` (only ``///`` doctests
are) or by ``mdbook build``, so a broken example — e.g. one whose assertion is
wrong on little-endian hosts — can sit in the docs indefinitely. This harness
closes that gap by extracting fenced blocks and *running* the ones that are
self-contained, so CI fails when a documented example stops working.

Classification of the blocks in ``docs/src`` (deliberately conservative — only
obviously-runnable blocks run; everything else is skipped, so partial snippets
never cause false failures):

  * ``rust``   runnable  iff the block contains ``fn main(`` (a complete program)
  * ``python`` runnable  iff the block has a top-level ``import``/``from`` line
  * a block is SKIPPED when its info string carries an opt-out tag
    (``ignore`` / ``no_run`` / ``text`` / ``compile_fail`` / ``no-doctest`` /
    ``skip`` / ``console``), when it contains a bare ``...`` or ``# ...`` line,
    or — for Python — when it references user-supplied files / remote stores /
    optional build features (it would need data or a feature we cannot assume
    here).  The blocks left out are counted by reason.

The READMEs (the repository's and those of the packages under ``python/``) are
meant to run as printed.  Every Python block runs unless it carries an opt-out
tag.  A reader follows a README from the top, so each block runs after the ones
above it, in a directory of its own, which first receives the files that they
open.  A line that opens a Python fence in a form that is not read (quoted, on
the line of a list item, never closed, a ``pycon`` session) is listed, and
``--no-skips`` makes it an error: nothing drops out unnoticed.  The complete
Rust programs of the READMEs run as those of ``docs/src`` do.

Rust blocks compile against the in-tree ``tensogram`` crate (path dependency)
and are executed; Python blocks run under this interpreter (which must have the
``tensogram`` binding importable — ``make doc-examples`` arranges that).  A
block whose optional package is not installed is skipped, among them the sister
packages such as ``tensogram_earthkit``.  CI installs them all and passes
``--no-skips``, so that every runnable block is run there.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

_BUILTINS = set(dir(builtins)) | {"__name__", "__file__", "__doc__", "__spec__"}


def free_names(code: str) -> set[str]:
    """Module-level names a Python block *reads* but never imports/assigns.

    A non-empty result means the block depends on context from a preceding
    block (a continuation) and is therefore not self-contained — so it is not
    run standalone. Order is ignored (use-before-assign is treated as defined),
    which is fine: a genuinely runnable example defines its inputs.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {"<syntax-error>"}
    assigned: set[str] = set()
    loaded: set[str] = set()

    class V(ast.NodeVisitor):
        def visit_Name(self, node: ast.Name) -> None:
            (assigned if isinstance(node.ctx, ast.Store) else loaded).add(node.id)

        def visit_arg(self, node: ast.arg) -> None:
            assigned.add(node.arg)

        def visit_Import(self, node: ast.Import) -> None:
            for a in node.names:
                assigned.add((a.asname or a.name).split(".")[0])

        def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
            for a in node.names:
                assigned.add(a.asname or a.name)

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            assigned.add(node.name)
            self.generic_visit(node)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            assigned.add(node.name)
            self.generic_visit(node)

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            assigned.add(node.name)
            self.generic_visit(node)

        def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
            if node.name:
                assigned.add(node.name)
            self.generic_visit(node)

        def visit_Global(self, node: ast.Global) -> None:
            assigned.update(node.names)

        def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
            assigned.update(node.names)

    V().visit(tree)
    return loaded - assigned - _BUILTINS


REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_SRC = REPO_ROOT / "docs" / "src"
TENSOGRAM_CRATE = REPO_ROOT / "rust" / "tensogram"

SKIP_TAGS = {
    "ignore",
    "no_run",
    "text",
    "compile_fail",
    "no-doctest",
    "skip",
    "console",
}

# The files that README examples open as the reader's own, and the script that
# writes them: a temperature field over time on a grid, and one MARS field.
README_INPUTS = ("data.tgm", "forecast.tgm", "file.tgm")
WRITE_README_INPUTS = """\
import numpy as np
import tensogram


def write(path, base, values):
    descriptor = {"type": "ntensor", "shape": list(values.shape), "dtype": "float32"}
    with open(path, "wb") as file:
        file.write(tensogram.encode({"base": [base]}, [(descriptor, values)]))


temperature = (250 + np.arange(2 * 20 * 30).reshape(2, 20, 30) / 100).astype(np.float32)
write("data.tgm", {"name": "temperature"}, temperature)
write("forecast.tgm", {"name": "temperature"}, temperature)
mars = {"class": "od", "stream": "oper", "type": "fc", "param": "2t", "levtype": "sfc"}
mars |= {"date": "2025-01-01", "time": "0000", "step": 6}
write("file.tgm", {"mars": mars}, temperature[0])
"""

# Python blocks touching any of these need data, a network, or an optional
# build feature we cannot assume in a generic CI job — skip them.
PY_DENY = (
    ".tgm",
    ".nc",
    ".grib",
    ".grib2",
    ".h5",
    "s3://",
    "gs://",
    "az://",
    "http://",
    "https://",
    "requests.",
    "open_remote",
    "convert_grib",
    "convert_netcdf",
    "AsyncTensogramFile",
    "data.ecmwf.int",
    "/path/to",
    "model.run",
    "model(",
    "_is_gil_enabled",
)

# How an example says that an optional package is absent: Python's own error,
# or the one of xarray for the Dask that `chunks=` needs.
MISSING_PACKAGE_RE = re.compile(
    r"ModuleNotFoundError: No module named '([\w.]+)'"
    r"|ImportError: chunk manager '(dask)' is not available"
)

PYTHON_LANGS = ("python", "py", "python3")

# The opening line of a fenced block, also an indented one (in a list).
FENCE_RE = re.compile(r"^([ \t]*)(`{3,}|~{3,})(.*)$")
# A line that opens a Python example in any form, also one that is not read.
PYTHON_FENCE_RE = re.compile(
    r"(?:`{3,}|~{3,})[ \t]*\{?[ \t]*\.?(?:ipython|python|pycon|py)(?![a-z-])", re.IGNORECASE
)


@dataclass
class Block:
    path: Path
    line: int
    end: int
    lang: str
    tags: set[str]
    code: str


def iter_blocks(md: Path) -> list[Block]:
    """The fenced blocks of a page that name a language, without their indent."""
    lines = md.read_text(encoding="utf-8").split("\n")
    out: list[Block] = []
    at = 0
    while at < len(lines):
        start, opening = at, FENCE_RE.match(lines[at])
        at += 1
        if not opening:
            continue
        indent, fence, info = opening.groups()
        if fence[0] == "`" and "`" in info:  # inline code, not a fence
            continue
        closing = re.compile(rf"[ \t]*{fence[0]}{{{len(fence)},}}[ \t]*$")
        end = next((n for n in range(at, len(lines)) if closing.match(lines[n])), None)
        if end is None:
            continue
        toks = re.split(r"[ ,]+", info.strip())
        if toks[0]:
            code = "".join(
                line[min(len(indent), len(line) - len(line.lstrip(" \t"))) :] + "\n"
                for line in lines[at:end]
            )
            tags = {t.lower() for t in toks[1:]}
            out.append(Block(md, start + 1, end + 1, toks[0].lower(), tags, code))
        at = end + 1
    return out


def has_ellipsis(code: str) -> bool:
    return any(ln.strip() == "..." or ln.strip() == "# ..." for ln in code.splitlines())


def left_out_reason(b: Block) -> str | None:
    """Why a Rust or Python block of a documentation page is not run, or None."""
    if b.tags & SKIP_TAGS:
        return "tagged to be left out"
    if has_ellipsis(b.code):
        return "with a `...` or `# ...` line"
    if b.lang == "rust":
        return None if "fn main(" in b.code else "with no fn main"
    if not re.search(r"(?m)^(import |from \w[\w.]* import )", b.code):
        return "with no top-level import"
    if re.search(r"(?m)^await ", b.code):  # top-level await needs a runner
        return "with a top-level await"
    if any(d in b.code for d in PY_DENY):
        return "needing data, a network or a build feature"
    # Self-contained only: no names borrowed from a preceding block.
    names = free_names(b.code)
    if "<syntax-error>" in names:
        return "that do not parse"
    return "using names that it does not define" if names else None


def readme_examples(blocks: list[Block]) -> list[Block]:
    """The Python examples of a README, each with the code of those above it."""
    examples: list[Block] = []
    above = ""
    for b in blocks:
        if b.lang not in PYTHON_LANGS or b.tags & SKIP_TAGS:
            continue
        above += b.code
        examples.append(replace(b, code=above))
    return examples


def unread_python_fences(md: Path, blocks: list[Block]) -> list[Block]:
    """The lines of a README that open a Python example which is neither one of
    its Python blocks, nor tagged, nor shown inside a block of another kind."""
    unread: list[Block] = []
    for n, line in enumerate(md.read_text(encoding="utf-8").split("\n"), start=1):
        if PYTHON_FENCE_RE.search(line) and not any(
            b.line < n <= b.end or (b.line == n and (b.lang in PYTHON_LANGS or b.tags & SKIP_TAGS))
            for b in blocks
        ):
            unread.append(Block(md, n, n, "", set(), line))
    return unread


def _run(cmd: list[str], timeout: int, cwd: Path | None = None) -> tuple[int, str]:
    """Run a subprocess, returning (returncode, combined-output). A timeout is
    a failure (124), not a harness crash — so a runaway example is reported."""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return 124, f"timed out after {timeout}s"


def _run_readme_example(script: Path, code: str, cwd: Path) -> tuple[int, str]:
    """Run a README example in the new directory ``cwd``, with the files it opens."""
    cwd.mkdir()
    if any(name in code for name in README_INPUTS):
        seed = script.with_suffix(".inputs.py")
        seed.write_text(WRITE_README_INPUTS, encoding="utf-8")
        rc, output = _run([sys.executable, str(seed)], timeout=90, cwd=cwd)
        if rc != 0:
            return rc, output
    return _run([sys.executable, str(script)], timeout=90, cwd=cwd)


def run_python(
    blocks: list[Block], readmes: list[Block]
) -> tuple[list[tuple[Block, str]], list[tuple[Block, str]]]:
    """Run each documentation block and each README example; return the failures
    and those skipped for a missing package."""
    fails: list[tuple[Block, str]] = []
    skips: list[tuple[Block, str]] = []
    with tempfile.TemporaryDirectory() as td:
        for i, b in enumerate([*blocks, *readmes]):
            f = Path(td) / f"block_{i}.py"
            f.write_text(b.code, encoding="utf-8")
            if i < len(blocks):
                rc, output = _run([sys.executable, str(f)], timeout=90)
            else:
                rc, output = _run_readme_example(f, b.code, Path(td) / f"readme_{i}")
            tag = f"{b.path.relative_to(REPO_ROOT)}:{b.line}"
            if rc == 0:
                print(f"  pass  {tag}")
                continue
            out = output.strip()
            # An optional doc dependency that isn't installed here is a skip,
            # not a failure — keeps the gate robust as the docs grow. A missing
            # `tensogram` (or any logic error) still fails.
            mod = MISSING_PACKAGE_RE.search(out)
            name = mod and (mod.group(1) or mod.group(2))
            if name and name.split(".")[0] != "tensogram":
                skips.append((b, out[-1500:]))
                print(f"  skip  {tag}  (optional dep '{name}' absent)")
            else:
                fails.append((b, out[-1500:]))
                print(f"  FAIL  {tag}")
    return fails, skips


def run_rust(blocks: list[Block]) -> list[tuple[Block, str]]:
    if not blocks:
        return []
    fails: list[tuple[Block, str]] = []
    with tempfile.TemporaryDirectory() as td:
        proj = Path(td)
        (proj / "src" / "bin").mkdir(parents=True)
        names = [f"doc_{i}" for i in range(len(blocks))]
        for name, b in zip(names, blocks):
            (proj / "src" / "bin" / f"{name}.rs").write_text(b.code, encoding="utf-8")
        (proj / "src" / "main.rs").write_text("fn main() {}\n", encoding="utf-8")
        (proj / "Cargo.toml").write_text(
            '[package]\nname = "doc-examples"\nversion = "0.0.0"\nedition = "2021"\n'
            "[workspace]\n"
            f'[dependencies]\ntensogram = {{ path = "{TENSOGRAM_CRATE}" }}\nciborium = "0.2"\n',
            encoding="utf-8",
        )
        # Compile every block once (shared target), then run each so that
        # runtime assertions (not just compile errors) are exercised.
        manifest = str(proj / "Cargo.toml")
        rc, build_out = _run(
            ["cargo", "build", "--manifest-path", manifest], timeout=900
        )
        if rc != 0:
            # A compile error names the offending bin; report the whole batch.
            for b in blocks:
                tag = f"{b.path.relative_to(REPO_ROOT)}:{b.line}"
                print(f"  FAIL  {tag}  (compile)")
                fails.append((b, build_out.strip()[-1500:]))
            return fails
        for name, b in zip(names, blocks):
            tag = f"{b.path.relative_to(REPO_ROOT)}:{b.line}"
            rc, output = _run(
                ["cargo", "run", "--quiet", "--manifest-path", manifest, "--bin", name],
                timeout=120,
            )
            if rc != 0:
                fails.append((b, output.strip()[-1500:]))
                print(f"  FAIL  {tag}")
            else:
                print(f"  pass  {tag}")
    return fails


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the code examples of docs/src and READMEs.")
    parser.add_argument(
        "--no-skips",
        action="store_true",
        help="fail if an example is skipped because a package is missing, "
        "or if a Python fence of a README is not run",
    )
    args = parser.parse_args(argv)

    mds = sorted(DOCS_SRC.rglob("*.md"))
    all_blocks = [b for md in mds for b in iter_blocks(md)]
    rust: list[Block] = []
    py: list[Block] = []
    left_out: Counter[tuple[str, str]] = Counter()
    for b in all_blocks:
        if b.lang != "rust" and b.lang not in PYTHON_LANGS:
            continue
        language, runnable = ("Rust", rust) if b.lang == "rust" else ("Python", py)
        reason = left_out_reason(b)
        if reason is None:
            runnable.append(b)
        else:
            left_out[language, reason] += 1

    readmes: list[Block] = []
    readme_rust: list[Block] = []
    unread: list[Block] = []
    for md in [REPO_ROOT / "README.md", *sorted(REPO_ROOT.glob("python/*/README.md"))]:
        if not md.is_file():
            continue
        blocks = iter_blocks(md)
        readmes += readme_examples(blocks)
        programs = [b for b in blocks if b.lang == "rust" and "fn main(" in b.code]
        readme_rust += [b for b in programs if not b.tags & SKIP_TAGS]
        unread += unread_python_fences(md, blocks)

    print(f"docs/src: {len(mds)} files, {len(all_blocks)} fenced blocks")
    print(f"runnable: {len(rust)} Rust, {len(py)} Python")
    of = Counter()
    for (language, _), count in left_out.items():
        of[language] += count
    print(f"left out of docs/src: {of['Python']} Python, {of['Rust']} Rust")
    for (language, reason), count in sorted(left_out.items()):
        print(f"  {language}: {count} {reason}")
    print(f"READMEs: {len(readmes)} Python examples, {len(readme_rust)} Rust programs")
    for b in unread:
        tag = f"{b.path.relative_to(REPO_ROOT)}:{b.line}"
        print(f"  left  {tag}  (a Python fence that is not read)")

    print("\nPython examples:")
    py_fails, skips = run_python(py, readmes)
    print("\nRust examples:")
    rust += readme_rust
    rust_fails = run_rust(rust)

    fails = py_fails + rust_fails
    ran = len(rust) + len(py) + len(readmes) - len(skips)
    print("\n" + "=" * 60)
    print(f"ran {ran}, passed {ran - len(fails)}, failed {len(fails)}, skipped {len(skips)}")
    if args.no_skips:
        advice = "not run: write it as a `python` fence of its own, or tag it `no_run`"
        fails += skips + [(b, f"{b.code}\n{advice}") for b in unread]
    for b, log in fails:
        print(f"\n--- FAILED {b.path.relative_to(REPO_ROOT)}:{b.line} ---\n{log}")
    return 1 if fails else 0


if __name__ == "__main__":
    os.chdir(REPO_ROOT)
    sys.exit(main())
