# Releasing

This page is the canonical procedure for cutting a Tensogram release. It is
written for both human maintainers and coding agents. The short version lives
in `AGENTS.md`; this page adds the per-step detail, the rationale, and the
prerequisites.

## The gate model

A release passes through three gates, in order. All three are required.

1. **`make all`** — the everyday build/test/lint gate. Compiles every language
   surface (Rust, Python, TypeScript, C++, WASM, cargo-c, Fortran) and runs the
   Rust/Python/TS test suites plus all lints.
2. **`make release-check`** — the *release-only* gates that `make all` does not
   run: version consistency, crate packaging, the C header-drift diff, Python
   wheel metadata, the npm tarball contents, and the
   [container image scan](#the-container-image-scan). Run it **after** a green
   `make all`.
3. **`release-preflight.yml`** (GitHub Actions, `workflow_dispatch`) — the
   authoritative pre-tag gate. On a clean checkout, it checks that `VERSION`
   holds the version you give it and runs `make version-check`. It builds and
   tests, covers GRIB and NetCDF, and does a real dry-run publish of the two
   leaf crates, `tensogram-szip` and `tensogram-sz3-sys`. The other crates are
   only listed (`cargo package --list`). It runs on Linux only; macOS is tested
   by `ci.yml`. It must be green before the tag.

The image scan is a required step of every release. **A red scan stops the
release.**

`make release-check` is not folded into `make all` because it is slower
(it builds distributable wheels, dry-run-publishes crates, builds the
cargo-c C library, and scans the container images) and only relevant when
preparing a release.

## Prerequisites

`make release-check` needs more than the core Rust toolchain:

| Tool | Used by | Install |
| --- | --- | --- |
| `cargo-c` | `cargo-c-header-check`, the cargo-c leg of `make all` | `cargo install cargo-c --locked` (CI pins `0.10.21 --features vendored-openssl`) |
| `uv` | Python build/test, wheel build, `twine`, the image scan | see `astral.sh/uv` |
| Node ≥ 20 | TypeScript build, `npm-pack-check`, the image scan | nodejs.org |
| `wasm-pack` | WASM build | `cargo install wasm-pack` |
| `gfortran` + `pkg-config` | Fortran leg of `make all` | system package manager |
| `docker` or `podman` | the image scan | system package manager |

`maturin` and `patchelf` are installed automatically into `.venv` by the
Python targets (`maturin[patchelf]`). The image scan also needs network access.
`scripts/trivy.sh` downloads the pinned Trivy by itself.

## Step-by-step

### 1. Confirm the work is landed and recorded

`main` must be green, and every user-facing change must already be in
`CHANGELOG.md` under the `[Unreleased]` section. The changelog is the single
backward-looking record — there is no separate status file.

A green `main` includes the `ci.yml` job `Build (latest and oldest Rust)`. The
other Linux jobs use the pinned Rust version, so this one shows whether users
with a newer Rust, or with the oldest version we support, can build the crates.

### 2. Bump the version

SemVer rules:

- **MAJOR** — never bump without the user explicitly asking.
- **MINOR** — new features.
- **MICRO** — bug fixes and documentation.

For a new MAJOR or MINOR version:

```bash
make bump-version VERSION=X.Y.Z RANGES=1
```

For a new MICRO version:

```bash
make bump-version VERSION=X.Y.Z
```

The `VERSION` file at the repo root is the **single source of truth**. This
command (wrapping `scripts/bump_version.py`) rewrites:

- `VERSION` and every manifest that carries a version string;
- the entries of the project's own packages in the committed lock files (three
  `Cargo.lock` and four `package-lock.json`). It edits them as text: it needs no
  network and no build, and it changes no other entry;
- with `RANGES=1` only, every dependency range on a tensogram package, in
  `python/*/pyproject.toml` and in the `pyproject.toml`, `environment.yml` and
  `requirements*.txt` files of `examples/*/`, to `>=X.Y.0,<X.(Y+1)`.

In a TOML manifest it changes only the package's own version and the
requirements on the project's own crates; a version anywhere else stays. It
needs Python 3.11 or newer.

It works out and checks every new content before it writes the first file, so a
tree with a missing file or version entry is left as it is. It writes `VERSION`
last. If a write fails or you interrupt it, it puts the files back, and names
any that it could not. If the process is killed, run the same command again.

It then lists the other lines that still mention the old version. Check that
each one is history, such as "files written by versions up to X.Y.Z". Do not
edit version strings or lock files by hand. A new file that carries the version
must be added to the script; a test fails if a committed lock file is missing
from it.

The ranges are only rewritten on request, because the `<` ceiling is a
compatibility policy. A new MINOR version needs it: with the old ceiling,
installing a sister package fetches the previous release from PyPI instead of
using the local build. `RANGES=1` also resets a lower bound that someone raised
by hand.

Then, **by hand**, move the `[Unreleased]` changelog entries under a new
`## [X.Y.Z] - YYYY-MM-DD` heading. This is the only edit left to you.

Verify everything is consistent at any time with:

```bash
make version-check
```

It fails, and names the file and line, if a manifest or one of the project's
lock entries differs from `VERSION`, or if a dependency range does not admit
`VERSION`.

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
| `version-check` | Every manifest and own lock entry matches the `VERSION` file, and every dependency range admits it. |
| `feature-tests` | The optional-feature test surface (`remote`, `remote,async`) that `make all`'s default-feature run skips. |
| `crates-verify` | `cargo package --list` for every workspace crate + a real `cargo publish --dry-run` of the leaf crates (`tensogram-szip`, `tensogram-sz3-sys`), which compiles the packaged tarball and catches missing `include` files or bad metadata. |
| `cargo-c-header-check` | Diffs the in-tree `rust/tensogram-ffi/tensogram.h` against the header `cargo-c` generates — a drift guard for C/C++ consumers. |
| `python-release-check` | Builds the binding wheel for every discovered interpreter plus the pure-Python extra packages, then validates their metadata with `twine check`. |
| `npm-pack-check` | Builds and packs the npm tarball with `make npm-pack`, the target that `publish-npm.yml` uses, into `dist/npm/`. It fails unless the tarball holds `LICENSE`, `THIRD_PARTY_LICENSES` and `wasm/tensogram_wasm_bg.wasm` (wasm-pack writes a `.gitignore` that npm otherwise honours, silently dropping the wasm blob). |
| `image-scan` | Scans the Tensoscope image, built from the tree, and the published `ci` and `ci-ffi` images. See [The container image scan](#the-container-image-scan). |

`make release-check` may be run on a working tree that still has the
version-bump/changelog edits uncommitted — the packaging checks pass
`--allow-dirty` for exactly this reason. The *real* publish always runs on the
clean tagged commit.

### 5. Open a release PR and merge it

Releases land on `main` through a PR like every other change (see the
"Review & merge" policy in `AGENTS.md`) — do not push the release commit
directly. Branch as `chore/release-X.Y.Z`, commit, push, open the PR, get it
green/reviewed, then merge and delete the branch. The release commit holds what
`make bump-version` changed (`VERSION`, the manifests, the lock files and, with
`RANGES=1`, the ranges) and the CHANGELOG heading. Releases default to a
**rebase merge** (`gh pr merge --rebase`); `/make-release` takes an optional
`merge|squash|rebase` argument to override. Sync `main` before tagging. **If
anything is uncommitted, STOP** — the tag must point at a clean tree on `main`.

### 6. Run the CI preflight

This step is required. Do not tag before the `release-preflight` workflow is
green on the merged `main`.

```bash
gh workflow run release-preflight.yml --ref main -f version=X.Y.Z
```

It builds and tests on a clean checkout and adds GRIB and NetCDF coverage and a
dry-run publish of the two leaf crates (see [The gate model](#the-gate-model)
for what it leaves out). Its job `Scan container images` runs
`make image-scan`.

### 7. Tag and publish

```bash
git tag X.Y.Z          # NO leading 'v'
git push origin X.Y.Z
```

Then create the GitHub release. Pushing the tag starts these workflows:

- `publish-ffi.yml` — builds the C/C++ library for Linux x86_64 and macOS
  arm64 and attaches both tarballs to the GitHub release. If there is no
  release yet, it creates one with empty notes.
- `build-tensoscope.yml` — builds, scans and pushes the Tensoscope image. If
  the scan fails, it pushes nothing. A red scan stops the release here too: do
  not run the registry workflows until you have [dealt with
  it](#when-the-scan-is-red).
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
- `publish-pypi.yml` — the binding wheels (`tensogram`) and the pure-Python
  packages `tensogram-xarray`, `tensogram-zarr`, `tensogram-anemoi` and
  `tensogram-earthkit`. With `use_test_pypi=true` it uploads to Test PyPI
  instead, and skips files that are already there. If an upload to PyPI stops
  part way, fix the cause and use **Re-run failed jobs** on the same run: it
  uploads the same files, and PyPI accepts a file that it already has if it is
  identical. A new run builds new files, which PyPI may refuse.
- `publish-npm.yml` — `@ecmwf.int/tensogram` (with the wasm-blob guard). It
  skips a version that is already on npm. With `dry_run=true` it builds, packs
  and tests the token exchange with npm, but publishes nothing. Its publish job
  runs in the `npm` environment. If that environment has required reviewers
  (see the repository's Settings → Environments), every run, a dry run too,
  waits until one of them approves it.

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

## The container image scan

The project has three container images: Tensoscope, `ci` and `ci-ffi`. Trivy
(pinned in `scripts/trivy.sh`) looks for known security problems in them. The
scan is a required step of every release, and a red scan stops the release.

- A HIGH or CRITICAL finding that has a fix fails the scan.
- Findings without a fix are counted and shown. They do not block.
- An image that cannot be checked also fails the scan.

| Command | What it does |
| --- | --- |
| `make image-scan` | Checks the exceptions, builds the Tensoscope image from the tree, and scans it and the published `ci` and `ci-ffi` images. |
| `make image-scan CI_IMAGES=local` | The same, but builds `ci` and `ci-ffi` from the tree and scans those. |
| `make image-scan-one IMAGE=<ref> FROM=local\|registry` | Scans one image: on your machine, or in the registry. |
| `make scan-exceptions-check` | Checks `.trivyignore.yaml`. Also part of `make lint`. |
| `make scripts-test` | Tests the scripts in `scripts/`, the scan and the version bump among them. Also part of `make test`. |

The scan also runs in GitHub Actions:

| Workflow | What it scans | When it is red |
| --- | --- | --- |
| `release-preflight.yml`, job `Scan container images` | All three images (`make image-scan`). | No release tag. |
| `ci-image.yml`, `ci-image-ffi.yml` | The `ci` or `ci-ffi` image it has built. | Nothing is pushed. |
| `build-tensoscope.yml` | The Tensoscope image it has built. | Nothing is pushed. |
| `ci.yml`, job `Image scan scripts` | No image. It checks the exceptions and tests the scripts, on every pull request. | Do not merge the pull request. |

The three image workflows log in to the registry only after a green scan. They
push the very image that they scanned, and then check that the registry holds
it. For this reason, these images carry no build provenance attestation.

The registry also scans each image when it is pushed, and shows a report there.
That report does not block anything.

### When the scan is red

1. Read the `=== summary ===` at the end. It has one verdict for each image:
   `PASS`, `FAIL` or `ERROR`. (`make image-scan-one` prints one verdict and no
   summary.)
2. If nothing was scanned because of the exceptions, each `FAIL:` line names an
   entry of `.trivyignore.yaml` and what is wrong with it. If the entry has
   ended, see [When an exception ends](#when-an-exception-ends).
3. `ERROR` means that the image was not checked. Fix the cause and run the scan
   again. The message says what failed. Common causes: no `docker` or `podman`;
   the tag in a `VERSION` file is not in the registry yet (see
   [Changing an image](#changing-an-image)); the registry or Trivy's database
   cannot be reached.
4. `FAIL` means that there are findings to fix. The table above the verdict
   gives the severity, the package, the installed version, the fixed version and
   the id.
5. Find where the package is. The table does not show the path, so ask Trivy
   for it:

   ```bash
   scripts/trivy.sh image --image-src remote --platform linux/amd64 \
     --scanners vuln --severity HIGH,CRITICAL --ignore-unfixed --format json \
     eccr.ecmwf.int/tensogram/ci:<tag> |
     jq -r '.Results[].Vulnerabilities[]? | [.VulnerabilityID, .PkgName, .PkgPath] | @tsv'
   ```

   For an image on your machine, leave out `--image-src remote`. The scan names
   the images it builds `tensogram-image-scan/tensoscope`,
   `tensogram-image-scan/ci` and `tensogram-image-scan/ci-ffi`. System packages
   have no path.
6. Fix the image. This always comes first:
   - take a newer base image (for Tensoscope, change the version and the digest
     together in `tensoscope/Dockerfile`);
   - take a newer release of the tool that brings the package;
   - upgrade the package.

   For `ci` and `ci-ffi`, follow [Changing an image](#changing-an-image). If the
   finding is in a system package of a published CI image, and the distribution
   already has the fix, a rebuild may be enough. A maintainer can run
   `ci-image.yml` or `ci-image-ffi.yml` by hand from `main`: it builds, scans and
   pushes the image again under the same tags.
7. Run the scan again. Use `CI_IMAGES=local` to test a change to a CI image that
   is not pushed yet. A build on your machine may reuse old layers, with old
   packages in them. If in doubt, remove the build cache first.
8. Only if the fix cannot be taken yet, ask for an exception.

### Exceptions

An exception is only for a fix that cannot be taken yet. It **always** needs:

- the approval of a maintainer (an owner on the `*` line of
  `.github/CODEOWNERS`);
- a reason;
- an end date at most 90 days ahead.

AI agents never add, change or extend an exception, or remove its limits, on
their own, and they never weaken the scan.

To get an exception:

1. Show a maintainer the finding, the affected package and path, why the fix
   cannot be taken, how the code is used, and the options.
2. Wait until the maintainer has clearly approved it. An agent writes an entry
   only after a maintainer has clearly approved it in the conversation.
3. Add the entry to `.trivyignore.yaml`. The top of the file explains the keys
   and has an example. The `statement` holds the reason and
   `Approved by @name`. Keep the entry narrow with `purls` and `paths`: without
   them, it covers that id everywhere, in all images.
4. Run `make scan-exceptions-check`.
5. Open a pull request.

What enforces this:

- `make scan-exceptions-check` checks the form of each entry, its date, and that
  the name is a maintainer's.
- GitHub requires a code-owner approval of the pull request, from someone other
  than its author.
- The name in the file is only a record. **The reviewer must confirm that the
  approval is real**, for example by asking the person who is named.
- Organisation admins could bypass the review. This part rests on people.

Delete an entry once the fix is in the image.

### When an exception ends

An exception ends on its `expired_at` date. From that day,
`make scan-exceptions-check` fails. So do `make lint`, `make all`, the scan, and
the `Image scan scripts` job on every pull request.

Look at the finding again. Take the fix if you can. If you cannot, ask a
maintainer for a new approval, as for a new exception.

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

> **Before the first release that uses trusted publishing**, every existing
> package must be registered once, or its publish step fails: the ten crates on
> crates.io and the four Python packages that are on PyPI (and on Test PyPI, if
> you use it). Only the owner of a package can do this. These entries do not
> expire. For npm, do it on the day of the release.
>
> **`tensogram-earthkit` is not on PyPI yet.** Before its first release, add a
> *pending publisher* for it (see below), on PyPI and, if you use it, on Test
> PyPI. PyPI removes a pending publisher that is not used within 30 days, and it
> does not reserve the name. Without it, the upload stops at
> `tensogram-earthkit`, and the files after it (`tensogram-xarray`,
> `tensogram-zarr` and the source distributions) are not published.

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

A pull request builds and [scans](#the-container-image-scan) the image but does
not push it. Images are pushed from `main` after the merge, or by hand by a
maintainer.

So a pull request with a new `ci` version cannot pass until someone has pushed
that image. A maintainer with write access to the registry reads the image
changes first (building a Dockerfile runs its commands). A push replaces
whatever has that tag, so also check that no one else is using the number. Then,
from the branch:

1. Build the image for `linux/amd64`, and keep its id. The id belongs to this
   exact image; a name could be moved to another one.

   ```bash
   image="eccr.ecmwf.int/tensogram/ci:$(cat .github/ci/VERSION)"
   docker build --platform linux/amd64 --provenance=false -t tensogram-ci:new .github/ci/
   id=$(docker image inspect --format '{{.Id}}' tensogram-ci:new)
   ```

2. Scan it. If the scan is red, stop: do not push.

   ```bash
   make image-scan-one IMAGE="$id" FROM=local
   ```

3. Push that same image, by its id. Do not build it again. Note the digest that
   the push shows.

   ```bash
   docker login eccr.ecmwf.int
   docker tag "$id" "$image"
   docker push "$image"
   ```

4. Compare that digest with the `Digest` in the registry. They must be the same.

   ```bash
   docker buildx imagetools inspect "$image"
   ```

5. Scan the image in the registry.

   ```bash
   make image-scan-one IMAGE="$image" FROM=registry
   ```

Then run the pull request's checks again. After the merge, `ci-image.yml`
rebuilds the image from `main`, scans it and pushes it under the same tag.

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
- **The base images of Tensoscope** are pinned to a version and a digest in
  `tensoscope/Dockerfile`. Dependabot proposes updates once a week.
- **The CI Dockerfiles** are not covered by Dependabot. Update them by hand:
  see [Changing an image](#changing-an-image).
- **Trivy** is pinned in `scripts/trivy.sh`. Change the version and the
  SHA-256 of each platform together.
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
