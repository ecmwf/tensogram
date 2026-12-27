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
    ``skip``), when it contains a bare ``...`` placeholder line, or — for
    Python — when it references user-supplied files / remote stores / optional
    build features (it would need data or a feature we cannot assume here).

The Python blocks of the READMEs (the repository's and those of the packages
under ``python/``) are meant to run as printed: every one runs, unless it
carries an opt-out tag or a ``...`` line.  A reader follows a README from the
top, so each block runs after the ones above it.  They run in a directory of
their own, which first receives the files that they open.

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

BLOCK_RE = re.compile(r"^```([^\n`]*)\n(.*?)^```\s*$", re.MULTILINE | re.DOTALL)


@dataclass
class Block:
    path: Path
    line: int
    lang: str
    tags: set[str]
    code: str


def iter_blocks(md: Path) -> list[Block]:
    text = md.read_text(encoding="utf-8")
    out: list[Block] = []
    for m in BLOCK_RE.finditer(text):
        info = m.group(1).strip()
        if not info:
            continue
        toks = re.split(r"[ ,]+", info)
        lang = toks[0].lower()
        tags = {t.lower() for t in toks[1:]}
        line = text.count("\n", 0, m.start()) + 1
        out.append(Block(md, line, lang, tags, m.group(2)))
    return out


def has_ellipsis(code: str) -> bool:
    return any(ln.strip() == "..." or ln.strip() == "# ..." for ln in code.splitlines())


def is_runnable(b: Block) -> bool:
    if b.tags & SKIP_TAGS or has_ellipsis(b.code):
        return False
    if b.lang == "rust":
        return "fn main(" in b.code
    if b.lang in ("python", "py"):
        if not re.search(r"(?m)^(import |from \w[\w.]* import )", b.code):
            return False
        if re.search(r"(?m)^await ", b.code):  # top-level await needs a runner
            return False
        if any(d in b.code for d in PY_DENY):
            return False
        # Self-contained only: no names borrowed from a preceding block.
        return not free_names(b.code)
    return False


def readme_examples(md: Path) -> list[Block]:
    """The Python examples of a README, each with the code of those above it."""
    examples: list[Block] = []
    above = ""
    for b in iter_blocks(md):
        if b.lang not in ("python", "py") or b.tags & SKIP_TAGS or has_ellipsis(b.code):
            continue
        above += b.code
        examples.append(replace(b, code=above))
    return examples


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
        help="fail if a runnable example is skipped because a package is missing",
    )
    args = parser.parse_args(argv)

    mds = sorted(DOCS_SRC.rglob("*.md"))
    all_blocks = [b for md in mds for b in iter_blocks(md)]
    rust = [b for b in all_blocks if b.lang == "rust" and is_runnable(b)]
    py = [b for b in all_blocks if b.lang in ("python", "py") and is_runnable(b)]

    readme_files = [REPO_ROOT / "README.md", *sorted(REPO_ROOT.glob("python/*/README.md"))]
    readmes = [b for md in readme_files if md.is_file() for b in readme_examples(md)]

    total = len(all_blocks)
    print(f"docs/src: {len(mds)} files, {total} fenced blocks")
    print(f"runnable: {len(rust)} Rust, {len(py)} Python (others skipped)")
    print(f"READMEs: {len(readmes)} Python examples\n")

    print("Python examples:")
    py_fails, skips = run_python(py, readmes)
    print("\nRust examples:")
    rust_fails = run_rust(rust)

    fails = py_fails + rust_fails
    ran = len(rust) + len(py) + len(readmes) - len(skips)
    print("\n" + "=" * 60)
    print(f"ran {ran}, passed {ran - len(fails)}, failed {len(fails)}, skipped {len(skips)}")
    if args.no_skips:
        fails += skips
    for b, log in fails:
        print(f"\n--- FAILED {b.path.relative_to(REPO_ROOT)}:{b.line} ---\n{log}")
    return 1 if fails else 0


if __name__ == "__main__":
    os.chdir(REPO_ROOT)
    sys.exit(main())
