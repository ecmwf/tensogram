# Releasing

This page is the canonical procedure for cutting a Tensogram release. It is
written for both human maintainers and coding agents. The short version lives
in `AGENTS.md`; this page adds the per-step detail, the rationale, and the
prerequisites.

## The gate model

A release passes through three gates, in order:

1. **`make all`** — the everyday build/test/lint gate. Compiles every language
   surface (Rust, Python, TypeScript, C++, WASM, cargo-c, Fortran) and runs the
   Rust/Python/TS test suites plus all lints.
2. **`make release-check`** — the *release-only* gates that `make all` does not
   run: version consistency, crate packaging, the C header-drift diff, Python
   wheel metadata, and the npm tarball contents. Run it **after** a green
   `make all`.
3. **`release-preflight.yml`** (GitHub Actions, `workflow_dispatch`) — the
   authoritative pre-tag gate. It runs the same checks on a clean checkout and
   additionally covers GRIB and NetCDF and real dry-run publishes. It runs on
   Linux only; macOS is tested by `ci.yml`. Local `make release-check` is the
   fast, locally-runnable subset of this.

`make release-check` is not folded into `make all` because it is slower
(it builds distributable wheels, dry-run-publishes crates, and builds the
cargo-c C library) and only relevant when preparing a release.

## Prerequisites

`make release-check` needs more than the core Rust toolchain:

| Tool | Used by | Install |
| --- | --- | --- |
| `cargo-c` | `cargo-c-header-check`, the cargo-c leg of `make all` | `cargo install cargo-c --locked` (CI pins `0.10.21 --features vendored-openssl`) |
| `uv` | Python build/test, wheel build, `twine` | see `astral.sh/uv` |
| Node ≥ 20 | TypeScript build, `npm-pack-check` | nodejs.org |
| `wasm-pack` | WASM build | `cargo install wasm-pack` |
| `gfortran` + `pkg-config` | Fortran leg of `make all` | system package manager |

`maturin` and `patchelf` are installed automatically into `.venv` by the
Python targets (`maturin[patchelf]`).

## Step-by-step

### 1. Confirm the work is landed and recorded

`main` must be green, and every user-facing change must already be in
`CHANGELOG.md` under the `[Unreleased]` section. The changelog is the single
backward-looking record — there is no separate status file.

### 2. Bump the version

```bash
make bump-version VERSION=X.Y.Z
```

The `VERSION` file at the repo root is the **single source of truth**. This
command (wrapping `scripts/bump_version.py`) rewrites every manifest that
carries a version string and then greps the tree for stragglers. Never
hand-edit individual manifests.

SemVer rules:

- **MAJOR** — never bump without the user explicitly asking.
- **MINOR** — new features.
- **MICRO** — bug fixes and documentation.

Then, **by hand**, move the `[Unreleased]` changelog entries under a new
`## [X.Y.Z] - YYYY-MM-DD` heading. The bump script deliberately does not touch
`CHANGELOG.md` or the Python dependency *constraint ranges*
(`tensogram>=X.Y.Z,<X.Y+1`) — the `<` ceiling is a compatibility policy that is
surfaced for review rather than rewritten.

Verify everything is consistent at any time with:

```bash
make version-check
```

Why it matters: the provenance encoder reads the version via
`env!("CARGO_PKG_VERSION")`, so a manifest out of sync with `VERSION` stamps the
wrong provenance into encoded messages.

### 3. Run the full gate

```bash
make all
```

This must be green. It is now comprehensive across all languages, so it needs
the full toolchain (see Prerequisites). It is also idempotent — safe to re-run.

### 4. Run the release-readiness gate

```bash
make release-check
```

This runs, in order:

| Sub-target | Checks |
| --- | --- |
| `version-check` | Every manifest matches the `VERSION` file. |
| `feature-tests` | The optional-feature test surface (`remote`, `remote,async`) that `make all`'s default-feature run skips. |
| `crates-verify` | `cargo package --list` for every workspace crate + a real `cargo publish --dry-run` of the leaf crates (`tensogram-szip`, `tensogram-sz3-sys`), which compiles the packaged tarball and catches missing `include` files or bad metadata. |
| `cargo-c-header-check` | Diffs the in-tree `rust/tensogram-ffi/tensogram.h` against the header `cargo-c` generates — a drift guard for C/C++ consumers. |
| `python-release-check` | Builds the binding wheel for every discovered interpreter plus the pure-Python extra packages, then validates their metadata with `twine check`. |
| `npm-pack-check` | Verifies the published npm tarball would include `wasm/tensogram_wasm_bg.wasm` (wasm-pack writes a `.gitignore` that npm otherwise honours, silently dropping the wasm blob). |

`make release-check` may be run on a working tree that still has the
version-bump/changelog edits uncommitted — the packaging checks pass
`--allow-dirty` for exactly this reason. The *real* publish always runs on the
clean tagged commit.

### 5. Open a release PR and merge it

Releases land on `main` through a PR like every other change (see the
"Review & merge" policy in `AGENTS.md`) — do not push the release commit
directly. Branch as `chore/release-X.Y.Z`, commit, push, open the PR, get it
green/reviewed, then merge and delete the branch. Releases default to a
**rebase merge** (`gh pr merge --rebase`); `/make-release` takes an optional
`merge|squash|rebase` argument to override. Sync `main` before tagging. **If
anything is uncommitted, STOP** — the tag must point at a clean tree on `main`.

### 6. (Optional but recommended) Dispatch the CI preflight

Run the `release-preflight` workflow (`workflow_dispatch`, with the expected
version as input). It re-runs the gates on a clean checkout and adds GRIB and
NetCDF coverage plus real dry-run publishes — things the local gate cannot
fully cover.

### 7. Tag and publish

```bash
git tag X.Y.Z          # NO leading 'v'
git push origin X.Y.Z
```

Then create the GitHub release. Pushing the tag starts these workflows:

- `publish-ffi.yml` — builds the C/C++ library for Linux x86_64 and macOS
  arm64 and attaches both tarballs to the GitHub release. If there is no
  release yet, it creates one with empty notes.
- `build-tensoscope.yml` — builds and pushes the Tensoscope image.
- `docs-sites.yaml` — publishes the documentation.

The registry workflows do **not** start by themselves. Run each one by hand,
from the version tag, so that it publishes the tagged commit:

```bash
gh workflow run publish-crates.yml --ref X.Y.Z
gh workflow run publish-pypi.yml --ref X.Y.Z -f use_test_pypi=false
gh workflow run publish-npm.yml --ref X.Y.Z
```

- `publish-crates.yml` — crates.io, in dependency order. It skips versions that
  are already there, so it is safe to run again.
- `publish-pypi.yml` — the binding wheels + pure-Python packages. With
  `use_test_pypi=true` it uploads to Test PyPI instead, and skips files that are
  already there.
- `publish-npm.yml` — `@ecmwf.int/tensogram` (with the wasm-blob guard). It
  skips a version that is already on npm. With `dry_run=true` it builds, packs
  and tests the token exchange with npm, but publishes nothing.

### Rebuilding the C/C++ tarballs

`publish-ffi.yml` can also be run by hand. Its `version` input must name an
existing `X.Y.Z` tag. Start it from `main` or from a version tag. It always
builds the exact commit of the tag in `version`, and replaces files of the same
name on the release.

```bash
gh workflow run publish-ffi.yml --ref main -f version=X.Y.Z
```

`--ref` chooses which copy of the workflow and which build image are used. Use
`main` for an old tag, whose own copy of the workflow may no longer run.

The macOS files need macOS 14 or later.

## Trusted publishing and environments

GitHub stores no token for crates.io, PyPI, Test PyPI or npm. These registries
use **trusted publishing**: for each package, the registry records which
repository, workflow file and environment may publish it. During a run, the
workflow proves its identity and gets a short-lived token. If you rename a
workflow file or an environment, change the registry settings too.

Jobs that publish something use a GitHub environment. Each environment only
admits runs from `main` and from `X.Y.Z` tags.

The tag limits are patterns without `*`, such as `[0-9].[0-9][0-9].[0-9]`,
because `*` would also admit tags like `1.2.3.dev1`. They cover one digit for
the major version and one or two digits for the others. Add a pattern to every
environment before a version outgrows this, for example `10.0.0`.

| Environment | Workflows | Publishes |
| --- | --- | --- |
| `crates-io` | `publish-crates.yml` | Rust crates |
| `pypi` | `publish-pypi.yml` | Python packages to PyPI |
| `test-pypi` | `publish-pypi.yml` with `use_test_pypi=true` | Python packages to Test PyPI |
| `npm` | `publish-npm.yml` | the npm package |
| `github-release` | `publish-ffi.yml` | C/C++ tarballs on the GitHub release |
| `eccr-publish` | `ci-image.yml`, `ci-image-ffi.yml`, `build-tensoscope.yml` | container images |
| `docs-sites` | `docs-sites.yaml` | the documentation site |

Pull requests do not publish a documentation preview. The built site is the
`tensogram-docs` artifact of the `docs-sites.yaml` run. Only `main` and version
tags publish by themselves; a manual run publishes only if you set its
`publish` input.

## Registering a new package or crate

A new package needs a trusted publisher on its registry:

| Field | Value |
| --- | --- |
| Owner | `ecmwf` |
| Repository | `tensogram` |
| Workflow file | `publish-crates.yml`, `publish-pypi.yml` or `publish-npm.yml` |
| Environment | `crates-io`, `pypi`, `test-pypi` or `npm` |

- **crates.io** — you can only add a trusted publisher to a crate that exists.
  Publish the first version by hand with an API token, add the trusted publisher
  in the crate's settings, then revoke the token. Also add the crate to
  `publish-crates.yml` (one token step and one publish step), after the crates
  it depends on.
- **PyPI and Test PyPI** — they are separate sites, so register on both. For a
  project that does not exist yet, add a *pending publisher* in your account
  settings. Also make sure the workflow builds the package (pure-Python
  packages are listed in the `python-dist-extras` target of the `Makefile`).
- **npm** — publish the first version by hand, then add the trusted publisher in
  the package settings.
  - Tick **`npm publish`** under "Allowed actions". Without it, npm refuses the
    publish, and a dry run does not show this.
  - A new trusted publisher **expires** if no real publish uses it within 2
    days. Create it on the day you publish. A dry run or a skipped version does
    not count.
  - `publish-npm.yml` publishes only `@ecmwf.int/tensogram`. Another npm package
    needs its own build and publish steps.

## CI runners and images

In `ci.yml`, Linux jobs run on ECMWF runners labelled
`platform-builder-docker`. Pull requests from forks and from Dependabot run the
same jobs on GitHub's machines, without secrets or the shared compiler cache.
macOS jobs use `macos-15`.

CI uses two container images built from this repository. Both can be pulled
without login.

| Image | Sources and version file | How workflows name it |
| --- | --- | --- |
| `eccr.ecmwf.int/tensogram/ci` | `.github/ci/`, `.github/ci/VERSION` | the tag is written in each workflow that uses it |
| `eccr.ecmwf.int/tensogram/ci-ffi` | `.github/ci-ffi/`, `.github/ci-ffi/VERSION` | `publish-ffi.yml` reads `VERSION` when it runs |

### Changing an image

- Any change under `.github/ci/` needs a higher number in `.github/ci/VERSION`.
  The same goes for `.github/ci-ffi/` and its `VERSION`.
- A change to `rust-toolchain.toml` needs a higher number in **both** files.
  Set `ARG RUST_VERSION` in both Dockerfiles to the same Rust version.
- For `ci`, change the image tag in the workflow files to the new number. The
  `CI image tag` job in `ci.yml` checks that they agree. To find them:

  ```bash
  grep -rn 'tensogram/ci:' .github/workflows
  ```

A pull request builds the image but does not push it. Images are pushed from
`main` after the merge, or by hand by a maintainer.

So a pull request with a new `ci` version cannot pass until someone has pushed
that image. A maintainer with write access to the registry reads the image
changes first (building a Dockerfile runs its commands), then builds it from the
branch and pushes the new tag once:

```bash
version=$(cat .github/ci/VERSION)
docker login eccr.ecmwf.int
docker build --platform linux/amd64 -t "eccr.ecmwf.int/tensogram/ci:$version" .github/ci/
docker push "eccr.ecmwf.int/tensogram/ci:$version"
```

A push replaces whatever has that tag, so first check that no one else is using
the number. Then run the pull request's checks again. After the merge,
`ci-image.yml` rebuilds the image from `main` and pushes it under the same tag.

Merging the image change first and updating the workflows later does not work
for `ci`, because the `CI image tag` job would fail. A new `ci-ffi` version
needs no push by hand: the merge to `main` pushes it. Wait for
`ci-image-ffi.yml` to finish before you release.

## Pinned versions

- **Actions** are pinned to a commit SHA, with the version in a comment.
  Dependabot (`.github/dependabot.yml`) proposes updates once a week, in one
  pull request, for releases at least 7 days old. Some actions are pinned to a
  branch commit instead, and the comment names the branch and a date. Check
  that comment when such a pin changes.
- **The two manylinux images** in `publish-pypi.yml` are pinned by digest.
  Update them by hand (tag and digest together).
- **Downloads in the CI Dockerfiles** are checked with SHA-256. Change each
  version and its checksum together.

## Troubleshooting

- **`cargo package`/`publish` aborts on "uncommitted changes"** — expected on a
  dirty tree; `make release-check` already passes `--allow-dirty`. If you call
  the cargo commands directly, add `--allow-dirty` or commit first.
- **`maturin failed … Object is too small`** — a stale/zeroed binding cdylib
  from a previous `maturin develop`. `make python-build` removes the artifact
  before building to force a clean relink; if you hit it outside make, delete
  `python/bindings/target/release/libtensogram*.so` and rebuild.
- **Fortran configure fails with a non-existent include path** — a stale
  `build/fortran` CMake cache pinned an old prefix. `make build` wipes
  `build/fortran` first; otherwise `rm -rf build/fortran` and re-run.
- **`cargo cinstall: no such subcommand`** — `cargo-c` is not installed (see
  Prerequisites).
