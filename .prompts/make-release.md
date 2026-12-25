---
description: "Cut a new release — usage: /make-release <X.Y.Z> [merge|squash|rebase]"
agent: build
---

# Make Release

Create a new release of Tensogram.

## Arguments

Provide the version as the first argument, e.g. `/make-release 0.14.0`.
If no version given, auto-increment MINOR from the current VERSION file.

An optional second argument selects the merge strategy for the release PR —
one of `merge`, `squash`, or `rebase`. It defaults to **`rebase`**
(e.g. `/make-release 0.14.0 squash`). Pass it as the `--<strategy>` flag in the
`gh pr merge` step below.

> **Canonical procedure:** `docs/src/dev/releasing.md`. This skill automates it;
> keep the two in sync.

## Pre-release Checks

Run these in order. If ANY step fails, STOP and prompt the user.

### 1. Clean working tree
```bash
git status                    # must be clean — all changes committed
git diff --stat origin/main   # must be empty (also pushed)
```

### 2. Full gate
```bash
make all            # build + test + lint across every language
make release-check  # version-check, crate packaging + leaf dry-run publish,
                    # cargo-c header-drift diff, wheels + twine, npm wasm-blob guard,
                    # container image scan (needs docker or podman)
```

`make all` + `make release-check` are the single source of truth for the local
release gate — do not re-list the underlying `cargo` / `ruff` / `pytest`
commands here. The GRIB and NetCDF checks, and a real dry-run publish of the two
leaf crates, run on a clean checkout in the `release-preflight` CI workflow (see
*Release Process* below).

**A red image scan stops the release.** First fix the image. NEVER write or
change an exception in `.trivyignore.yaml`, and never weaken the scan, without
the clear approval of a maintainer: see the rules in `AGENTS.md` and
"The container image scan" in `docs/src/dev/releasing.md`.

## Release Process

### 1. Version bump

`VERSION` is the single source of truth. Bump with the tooling — never hand-edit
manifests, lock files or dependency ranges:

```bash
make bump-version VERSION=X.Y.Z RANGES=1   # leave out RANGES=1 for a MICRO release
make version-check                         # manifests, lock entries and ranges
```

`make bump-version` (wrapping `scripts/bump_version.py`) is the authoritative
list of what carries a version string — including the workspace `version`, the
excluded-crate Cargo.tomls, the internal `version = "=X.Y.Z"` pins, every Python
`pyproject.toml`, the `package.json` files, `fortran/`, and the project's own
entries in the Cargo and npm lock files. It already knows to skip the vendored
`rust/tensogram-sz3-sys/SZ3/.../pyproject.toml`. `RANGES=1` rewrites every
dependency range on a tensogram package to `>=X.Y.0,<X.(Y+1)`. The full
contract is in AGENTS.md "Version control".

Read the lines that it lists as still saying the old version: each should be
history. It deliberately does NOT touch `CHANGELOG.md` (next step).

### 2. Write CHANGELOG Entry

Add an entry to `CHANGELOG.md` following the existing format (Keep a Changelog).
Summarize changes since the last release using `git log <last-tag>..HEAD --oneline`.
Organize into Added / Changed / Fixed / Removed sections.
Include a Stats section with test counts and coverage.

### 3. Commit and open a release PR

Releases land on `main` through a PR like every other change (see AGENTS.md
"Review & merge") — NEVER push the release commit straight to `main`.

The release commit holds what `make bump-version` changed and the CHANGELOG
entry.

```bash
git checkout -b chore/release-X.Y.Z
git add -A                              # but NOT build artifacts (dist/, build/, target/)
git commit -m "chore: release X.Y.Z"
git push -u origin chore/release-X.Y.Z
gh pr create --base main --title "chore: release X.Y.Z" --body "release X.Y.Z"
```

Get it green/reviewed, then merge with the chosen strategy (default
**rebase**) and delete the branch (add `--admin` only to bypass a check that
is red for known-infra reasons):

```bash
gh pr merge --rebase --delete-branch     # or --merge / --squash per the strategy arg
git checkout main && git pull            # sync before tagging
```

### 4. Preflight and Tag

With the release PR merged and `main` checked out. The preflight is required:
do not tag before it is green.

```bash
gh workflow run release-preflight.yml --ref main -f version=X.Y.Z
# Wait for it to pass — all green required.
# release-preflight also exercises `cargo cbuild -p tensogram-ffi` and the
# C-API smoke test, so broken cargo-c metadata or header drift is caught
# here before tagging. It also scans the container images.
git tag X.Y.Z                            # on main, NO 'v' prefix
git push origin X.Y.Z
```

Pushing the tag also triggers `publish-ffi.yml`, which builds the two C/C++
tarballs (Linux x86_64, macOS arm64 for macOS 14 or later) and attaches them to
the GitHub Release. It **creates the release** if there is none. This runs in
parallel with the registry publishes below; you must wait for it to
finish before editing release notes (step 6).

The tag push also starts `build-tensoscope.yml`, which scans the Tensoscope
image before it pushes it. Wait for it. If its scan is red, STOP: do not publish
to the registries, and tell the user.

### 5. Publish to Registries

Trigger each workflow manually and wait for completion between steps.
All three registry workflows are `workflow_dispatch` only — none triggers
the next automatically. Run them from the version tag (`--ref X.Y.Z`), so that
they publish the tagged commit. Their environments only admit `main` and
`X.Y.Z` tags.

No registry token is stored in GitHub: all three use trusted publishing. A new
package or crate must be registered on its registry first, and changes to the
CI image have their own steps: see `docs/src/dev/releasing.md`.

1. Run `publish-crates.yml` (`gh workflow run publish-crates.yml --ref X.Y.Z`,
   environment `crates-io`) — publishes 10 Rust crates
   in strict dependency order: tensogram-szip → tensogram-sz3-sys →
   tensogram-sz3 → tensogram-encodings → tensogram → tensogram-grib →
   tensogram-netcdf → tensogram-ffi → tensogram-cli → tensogram-wasm.
   The workflow skips any crate whose version is already on crates.io,
   so it is safe to re-run.
2. Smoke test: `cargo add tensogram@X.Y.Z` in a fresh project, `cargo build`
3. Run `publish-pypi.yml`
   (`gh workflow run publish-pypi.yml --ref X.Y.Z -f use_test_pypi=false`;
   `true` for Test PyPI). This single workflow builds
   and publishes ALL Python packages in one run:
   - native `tensogram` wheels (Linux x86_64 + aarch64 and macOS arm64, CPython
     3.11 / 3.12 / 3.13 / 3.14 + free-threaded 3.14t)
   - pure-Python extras: `tensogram-xarray`, `tensogram-zarr`,
     `tensogram-anemoi`, `tensogram-earthkit` (built via
     `make python-dist-extras`)
   The publish job runs in the `pypi` environment, or `test-pypi` for Test
   PyPI.
4. Wait for PyPI propagation (~1–2 min), then smoke test each package:
   ```bash
   pip install tensogram==X.Y.Z
   pip install tensogram-xarray==X.Y.Z
   pip install tensogram-zarr==X.Y.Z
   pip install tensogram-anemoi==X.Y.Z
   pip install tensogram-earthkit==X.Y.Z
   ```
5. Run `publish-npm.yml` (`gh workflow run publish-npm.yml --ref X.Y.Z`) —
   publishes `@ecmwf.int/tensogram` to npmjs.com. A first job builds and packs
   the tarball in the CI image (`make ts-install`, `make ts-build`,
   `npm pack`). A second job, on a GitHub-hosted runner in the `npm`
   environment, publishes that tarball, and only if the version is not on npm
   yet (safe to re-run). With `-f dry_run=true` it only tests the token
   exchange with npm and publishes nothing.
6. Wait for npm propagation (~1 min), then smoke test:
   ```bash
   npm view @ecmwf.int/tensogram@X.Y.Z version
   # optionally in a throwaway project:
   npm install @ecmwf.int/tensogram@X.Y.Z
   ```

### 6. Edit GitHub Release notes

`publish-ffi.yml` (started by the tag push) creates the release if needed and attaches the two
binary tarballs. **Wait for that specific run to finish**
before editing notes (`gh release edit` fails if the release does not
yet exist):

```bash
# Identify the publish-ffi.yml run for THIS tag's commit, not just the
# latest run on the workflow (which could be a run for another tag).
# Filter by --commit so we watch the run for this tag whether it was
# triggered by 'git push --tags' (event=push) or re-triggered manually
# via 'gh workflow run' (event=workflow_dispatch). The '// empty' jq
# fallback makes the variable empty (rather than the literal string
# "null") when no run exists yet, so the -z guard fires correctly.
TAG_SHA=$(git rev-list -n1 X.Y.Z)
RUN_ID=$(gh run list --workflow=publish-ffi.yml \
    --commit "$TAG_SHA" \
    --limit 1 --json databaseId --jq '.[0].databaseId // empty')
test -n "$RUN_ID" || { echo "no publish-ffi.yml run for $TAG_SHA"; exit 1; }
gh run watch "$RUN_ID"

# Verify the two expected assets are attached (linux-x86_64, macos-aarch64).
gh release view X.Y.Z --json assets --jq '.assets[].name'

# Now add release notes (Highlights, Added/Changed/Fixed, Stats,
# link to the full CHANGELOG entry).
gh release edit X.Y.Z --title "X.Y.Z" --notes-file <(cat <<'EOF'
## Highlights
...
EOF
)
```

If the FFI binary release workflow failed, re-trigger it manually
before editing notes. The `version` input must be an existing `X.Y.Z` tag, and
the run must start from `main` or a version tag. It builds the exact commit of
the `version` tag. `--ref` only chooses which copy of the workflow and which
build image are used; pass the tag so that the command above finds the run:
```bash
gh workflow run publish-ffi.yml --ref X.Y.Z -f version=X.Y.Z
```
To rebuild an older tag, use `--ref main` (see `docs/src/dev/releasing.md`).

**IMPORTANT:** Version tags are bare semver (e.g. `0.14.0`), NEVER prefixed with `v`.
**IMPORTANT:** NEVER bump MAJOR unless the user explicitly says so.
**IMPORTANT:** NEVER push to remote without explicit user approval.
