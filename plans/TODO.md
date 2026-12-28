# Features Decided to Implement

Accepted features that are planned but not yet implemented.
They should contain some notes about the intended aims and direction of implementation.
Code Agents are very much encouraged to ask questions to get the design correct, seeking also  clarifications and sorting out ambiguities.

For speculative ideas, see `IDEAS.md`.

## C++ Async API

The core async C++ surface has shipped — callback / `std::future` /
C++20 coroutine frontends over a callback-based FFI core, cancellation
+ timeouts, remote reads via `open_remote`, and a local-file async
streaming encoder.  See the *Asynchronous C++ API* entry in
`../CHANGELOG.md` and the *Asynchronous frontends* section of
`ARCHITECTURE.md`.  Open follow-ups:

- [ ] **cpp-async follow-up: object-store / remote streaming *writes***
    The streaming-async **write** path shipped as local-file only
    (`tokio::fs::File`).  The object-store producer path (streaming a
    `.tgm` straight to `s3://` / `gs://` / `az://` so an HPC producer's
    network write overlaps the next step's compute) was descoped during
    implementation — documented in `docs/src/guide/cpp-async.md`
    "What's not in scope (v1)".  Remote *reads* (`open_remote`) are
    already shipped; this entry is the write half.

    Pickup notes:
    - **Core is already sink-agnostic.**
      `AsyncStreamingEncoder<W: AsyncWrite + Unpin>` in
      `rust/tensogram/src/streaming_async.rs` is generic over the sink;
      the FFI wrapper in `rust/tensogram-ffi/src/async_streaming.rs`
      hardwires `tokio::fs::File::create`.  Work needed: (a) an
      `AsyncWrite` adapter over `object_store`'s multipart-upload API,
      and (b) URL-scheme dispatch in
      `tgm_async_streaming_encoder_create`, which already accepts
      `path_or_url` + `storage_keys` / `storage_values`.
    - **Part buffering:** `object_store::MultipartUpload` takes
      whole parts; S3 enforces a 5 MiB minimum part size (final part
      exempt).  Maintain an internal part-buffer of
      `multipart_part_size_bytes` — already plumbed through
      `tgm_runtime_configure` (default 8 MiB) but currently stored-and-
      unused on the write side — flush a part at the threshold, upload
      the residual on `finish()`, then `CompleteMultipartUpload`.
    - **Retry / idempotency:** the inline xxh3-64 frame hash is
      computed once per frame in the calling thread *before* upload;
      hold each part-buffer until `put_part` returns `Ok`; never re-hash
      on a transient retry so the landed bytes match the installed hash
      slot bit-for-bit.  Non-transient (4xx) failures surface as
      `TGM_ERROR_REMOTE` and leave the upload unfinalised.
    - **Backfill:** object stores cannot seek, so `backfill=true`
      is silently ignored — the message ships `total_length = 0`
      (forward-scan only) with a one-shot `tracing::warn!`; local-file
      backfill semantics are unchanged.
    - **Tests:** `rust/tensogram/tests/streaming_async_object_store.rs`
      (S3-mock + GCS-mock via `object_store` test fixtures; happy path +
      one transient-retry scenario) and
      `cpp/tests/test_async_streaming_remote.cpp` (in-process HTTP
      fixture, no external network).  Assert remote-written
      bytes round-trip through the sync decoder and are byte-identical
      to local-file output for the same sequence of writes.
    - **Done when:** a producer example writing to `s3://` / `gs://` /
      `az://` round-trips; the "What's not in scope (v1)" remote-write
      caveat is removed from `docs/src/guide/cpp-async.md`; and the
      local-file-only notes in `streaming_async.rs` /
      `async_streaming.rs` are lifted.  Main risk: per-backend
      `MultipartUpload` differences — S3 5 MiB min part, GCS resumable
      upload, Azure block blob.

- [ ] **cpp-async follow-up: close mutation-test gaps in
      `streaming_async.rs` and `tensogram-ffi/src/async_*.rs`**
    A mutation run over the remote async write changes surfaced ~150
    MISSED mutants concentrated in:
    - `rust/tensogram/src/streaming_async.rs`: most accessor /
      finish / write helpers can be replaced with `Ok(())` or
      `Default::default()` and the existing round-trip tests still
      pass.  Need targeted unit tests on `object_count`,
      `bytes_written`, `write_padding`, `write_footer_frames_and_postamble`,
      and the `+= -=`/`< >=` arithmetic-flag mutations on the byte
      counter logic.
    - `rust/tensogram/src/streaming.rs:779` (`padding_for`): the
      arithmetic body has 8 missed mutations (% → +/-, padding-for → 0/1,
      etc.).  A direct unit test on `padding_for(n, align)` covering
      `align = 1, 8, 64` and `n = 0, align - 1, align, align + 1`
      would close all of these.
    - `rust/tensogram-ffi/src/async_streaming.rs`: 9 null-arg
      mutations are now killed by tests in
      `async_streaming_tests.rs` (see commit `8a10037`); remaining
      mutations are largely in the descriptor / metadata parsing
      paths.

    Each individual fix is small (5-15 lines of test code per missed
    mutant), but the volume justifies a separate hardening PR rather
    than blocking this one.

- [ ] **cpp-async follow-up: cross-language async parity test**
    The cross-language parity goal: a C++ async **producer**
    feeding a Python async **consumer** through a shared in-process HTTP
    fixture, proving the async streaming encoder's wire output is
    decodable by a different language's async reader.  Only the
    single-process C++ producer/consumer integration test
    (`cpp/tests/test_async_producer_consumer.cpp`) shipped; the
    cross-language half is still open.  The `cpp-async` /
    `cpp-streaming-async` guides and the README / ARCHITECTURE
    entries are already done.

    Pickup notes:
    - **Shape:** C++ side writes a multi-message `.tgm` via the async
      streaming encoder; Python side reads it back with
      `AsyncTensogramFile` and asserts decoded-array + metadata
      equality.  Reuse the in-process Range-capable HTTP fixture from
      the remote-read tests as the transport.
    - **Where it lives:** either a new `tests/cpp_async_parity/`
      directory driven from CI, or fold it into the
      existing `tests/remote-parity/` harness, which already spins up a
      mock HTTP server and cross-language drivers.
    - **Gating:** the producer currently writes local files only, so a
      first version can hand off a local `.tgm` path (or `file://`).
      The full "producer streams to a store, consumer reads from the
      store" shape depends on the object-store-write entry above.

## Multi-Language Support

  - [ ] **fortran-interface — follow-ups (synchronous binding DELIVERED)**
    The shallow `iso_c_binding` binding over the C FFI has **shipped**: the
    `fortran/` Fortran 2008 library (Path A — a hand-written module over the
    existing `libtensogram`, no new C/Rust code), with generic encode/decode,
    the file API, metadata + the encoding pipeline, and the streaming encoder;
    the column-major contract (reversed on-wire shape/strides); examples;
    tests; the user guide (`docs/src/guide/fortran-api.md`); and CI — CMake +
    fpm, the `fortran-f2008-check` conformance gate, bidirectional
    Fortran↔C/C++ and Fortran↔Python parity, and the error-enum↔`tensogram.h`
    consistency check. `fortran/fpm.toml` is on the VERSION-sync list. See
    the `CHANGELOG` for the delivered scope.
    Remaining, demand-driven follow-ups:
    - **Extra dtypes** — `int8`/`int16`/`complex` in the encode and decode
      generics. Each needs a deliberate representation decision. (The async API,
      half precision and unsigned integers are accepted language limits, see
      `plans/DESIGN.md`.)
    - **Zero-copy non-contiguous input** via `CFI_cdesc_t` / TS 29113 — only
      worth it if a concrete need appears; the contiguous-gather path (a
      caller-side contiguous copy before the FFI call) covers today's usage.

  - [ ] **typescript-wrapper (Scope C.3) — distribution & CI maturity**
    Three intertwined tasks that all touch the build, pack, and publish
    pipeline. Best done together so we don't re-open CI config three
    times.
    - **npm publish pipeline.** Choose an npm org (`@ecmwf.int/tensogram`
      already exists in `package.json`), wire a GitHub Actions job that
      publishes on tagged releases and enforces semver lock-step with
      the root `VERSION` file. `typescript/package.json` is already on the
      VERSION-sync list (kept in step by `make bump-version` /
      `make version-check`); the remaining work is the CI lock-step gate
      on tagged releases.
    - **Browser-environment CI.** Today the `typescript` CI job runs
      Vitest in Node only. Add a browser lane (Vitest `browser` mode
      via Playwright, or a dedicated Playwright job) so regressions
      that only surface in a real browser (`import.meta.url` resolution,
      streams API, `fetch` semantics) can't slip through.
    - **Bundle-size budget via `size-limit`.** Track the produced
      `dist/*.js` + `wasm/tensogram_wasm_bg.wasm` size deltas on every
      PR. Fail CI if the growth exceeds a documented threshold
      (e.g. WASM ≤ 1.5 MiB, JS glue ≤ 30 KiB).
    - **Micro-benchmarks on hot paths.** Add `vitest bench` runs for
      `encode`, `decode`, and `decodeStream` so allocation regressions
      can be spotted without running full load-test scenarios.

  - [ ] **typescript-wrapper (Scope C.4) — Zarr.js integration**
    JavaScript mirror of the `tensogram-zarr` package. Lets downstream
    JS tooling (browser-based data explorers, notebook viewers)
    consume Tensogram-backed Zarr stores without re-implementing the
    chunk-store contract. Ships as a separate `@ecmwf.int/tensogram-zarr`
    npm package that depends on `@ecmwf.int/tensogram`.
    - Implement the Zarr v3 chunk-store trait against a `TensogramFile`
      backend.
    - 14 bidirectional dtype mappings to match the Python
      `tensogram-zarr` test matrix.
    - Smoke-test from a notebook-style fetch scenario
      (`zarr-js` reading a `.tgm`-backed store over HTTPS).
    - Standalone CI job; does not block the main `@ecmwf.int/tensogram`
      pipeline.

  - [ ] **`tensogram-convert-ffi` — opt-in C ABI for GRIB/NetCDF convert**
    (the way forward if the accepted convert difference has to end — see
    `plans/DESIGN.md` § *Cross-Language Interface Symmetry*). Rationale: the core C ABI (`tensogram-ffi`) is
    deliberately **lean — it links no system C libraries** — and lowering
    `libeccodes` / `libnetcdf` / `libhdf5` into it would break the
    self-contained C-API tarball and force native-lib linkage on every
    C-family build (`cargo-c`, `cpp`, `fortran`, `publish-ffi`). Instead,
    expose convert through a **separate, opt-in** cdylib + header that isolates
    the native deps and leaves the default C API untouched.
    - [ ] New feature-gated crate `rust/tensogram-convert-ffi` (own `capi`
      cargo-c target, own `tensogram_convert.h`, own `tensogram_convert.pc`),
      depending on `tensogram-grib` / `tensogram-netcdf`.
    - [ ] C functions `tgm_convert_grib` / `tgm_to_grib` / `tgm_convert_netcdf`
      / `tgm_to_netcdf`, with `ConvertOptions` / `SplitBy` / `Grouping` as C
      structs or JSON-string options mirroring the CLI pipeline flags.
    - [ ] Thin C++ (`tensogram/convert.hpp`) + Fortran wrappers, degrading
      gracefully when the extra library is absent.
    - [ ] A dedicated, separately-published release artifact
      `tensogram-convert-ffi-<ver>-<plat>` that documents its
      `libeccodes`/`libnetcdf`/`libhdf5` runtime requirement; the lean
      `tensogram-ffi` tarball stays unchanged.
    - **Trigger:** build this only if a concrete C/C++/Fortran convert consumer
      appears; until then conversion stays in the command line and Python only,
      which is an accepted difference.

## Cross-language interface symmetry

The matrix, the classes [O], [B], [L] and [A], and the way to add a function to
all bindings are in `plans/DESIGN.md` § *Cross-Language Interface Symmetry*.
Remove an entry here and update the matrix when a gap is closed.

- [ ] **C ABI: decode functions** — descriptors without decoding
  (`decode_descriptors`), range decoding from a bare payload
  (`decode_range_from_payload`), then wrap them in C++ and Fortran.
  `restore_non_finite` and `verify_hash` for the async range read.
- [ ] **C++ async decode options** — the async frontends decode with fixed
  options.
- [ ] **C ABI: parallel threshold** — `parallel_threshold_bytes` for encode and
  decode.
- [ ] **C ABI: object descriptor iterator** — the counterpart of
  `objects_metadata`, then in C++ and Fortran.
- [ ] **C ABI: file functions** — on the synchronous file, decoding of the
  metadata, descriptors, one object and a range, and batch decoding; message
  layouts; memory-mapped open. On the async file, descriptors, message layouts,
  batch and prefetch.
- [ ] **Streaming encoder** — in the C ABI, and so in C++ and Fortran: finish
  with back-fill, finish and reset, bytes written. In TypeScript: finish with
  back-fill, finish and reset. In the C async streaming encoder: the mask,
  aggregate-hash and backend options.
- [ ] **Aggregate hash choice for pre-encoded encoding** — in C, C++, Python,
  TypeScript and Fortran.
- [ ] **Typed validation report** in C, C++ and Fortran, which return JSON text.
- [ ] **Fortran: bind what the C ABI has** — the thread budget;
  `restore_non_finite` and, for range reads, `verify_hash` (the
  `_with_options` functions); message, file and object iterators; file path and raw append; preceder and pre-encoded writes of the
  streaming encoder.
- [ ] **TypeScript gaps** — an async streaming encoder (`onBytes` is
  synchronous); scanning a file without reading it whole; range decoding from a
  bare payload; byte-order, restore and `verifyHash` options of `decodeRange`;
  `verifyCanonicalCbor`; `isRemoteUrl`.
- [ ] **Python gaps** — `verify_canonical_cbor`;
  `AsyncTensogramFile.message_layouts`.
- [ ] **Examples for what is already there** — Rust: doctor, `float16`,
  `bfloat16` and complex data, masks, scan options and files, metadata access by
  path, `compute_common`. C++: `float16`, `bfloat16` and complex data,
  `compute_common`. Python: doctor, `decode_with_masks`, metadata access by
  path. TypeScript: doctor, `float16`, `bfloat16` and complex data.
  Fortran: doctor, the metadata value cursor,
  remote open, range decoding.

## Integration with other software

- [ ] **earthkit-data-integration follow-ups** — scope notes carried
    over from PR #88; intentionally deferred so each can land as its
    own small PR.
    - **upstream-readers-relocation** — open a PR against
      [`ecmwf/earthkit-data`](https://github.com/ecmwf/earthkit-data)
      moving the reader callables (`reader` / `memory_reader` /
      `stream_reader`) from
      `python/tensogram-earthkit/src/tensogram_earthkit/readers/`
      into earthkit-data's own `readers/tensogram/` tree.  The
      current layout was deliberately mirrored (one-to-one file
      shape, identical callable signatures) so the upstream change
      is a verbatim directory copy plus an entry-point adjustment.
    - **progressive-stream-reader** — replace the current
      drain-to-bytes path in
      `tensogram_earthkit/readers/stream.py` with a true
      yield-as-each-message-arrives reader.  Today the stream is
      drained into a `bytes` buffer and dispatched through the
      memory path because the xarray backend needs a concrete file
      and the FieldList contract requires `__len__` up-front;
      progressive yields will need either a streaming xarray
      adapter or a two-pass FieldList that lets length resolve
      lazily.
    - **earthkit-encoder-pipelines** — let
      `TensogramEncoder.encode` / `to_target` accept a tuned
      encoding pipeline (`encoding`, `filter`, `compression`,
      `bits_per_value`, …) instead of the current lossless
      pass-through (`encoding=filter=compression="none"`).  The
      Python `tensogram.encode` API already exposes these knobs;
      the earthkit encoder should thread them through end-to-end so
      the earthkit surface is feature-equivalent to the native
      Python API.
- [ ] **torch**
    - convenience methods for tensogram as/from torch, to avoid the numpy intermediary. Wilder ideas and optimizations are additionally given in IDEAS.md
- [ ] **nvidia stack**
    - cuFile or similar interface
- [ ] **arrow/parquet**
    - analyze where we can integrate with arrow/parquet stack and implement: file reading, streaming data conversion (in both directions -- offering tensogram via arrow streaming api, as well as converting arrow streams into tensogram messages)
- [ ] **mlx**
    - similarly to torch, conveninece methods for tensogram as/from mlx frame, to avoid the numpy intermediary


## GRIB & NetCDF Round-Trip

Make `tensogram-grib` / `tensogram-netcdf` reversible: import **and** export
with measured fidelity. Full design in `plans/GRIB_NETCDF_ROUNDTRIP.md`; test
methodology in `plans/TEST.md` ("Round-trip conversion testing"). Clean-design
rule: all GRIB / NetCDF code stays in those crates; the core stays
format-agnostic; export is exposed only through feature-gated `to-grib` /
`to-netcdf` CLI subcommands. Two parallel workstreams on a shared harness.

- [ ] **shared — round-trip harness**: fidelity report types (max abs / max
  rel error + metadata diff), `verify_roundtrip`, and the
  `convert-FORMAT → to-FORMAT → native-tool compare` test scaffold
  (`grib_compare`, `nccmp`).
- [ ] **grib — full key capture**: capture the complete reconstruct key-set
  (stop dropping arrays / `Bytes` / local sections), bitmap/missing values,
  and packing params; keep the origin codec (`grid_simple`→`simple_packing`,
  `grid_ccsds`→`szip`, `grid_ieee`→`none`), lossless default + warning else.
- [ ] **grib — `to-grib` export**: reconstruct messages from captured keys via
  an ecCodes sample clone + `write_key_unchecked` + values; new feature-gated
  `tensogram to-grib` subcommand mirroring `convert-grib`.
- [ ] **grib — spike/hardening**: `packingType`-set onto a sample (esp.
  `grid_ccsds`), product-template / local-section / bitmap key ordering,
  end-to-end with injected values (residual risks #1–2 in the design doc).
- [ ] **netcdf — full structural capture**: dims + coordinate variables +
  groups + exact attribute types + per-var storage (endianness, chunking,
  compression state); native dtype preserved, CF scale/offset unpacked to f64.
- [ ] **netcdf — `to-netcdf` export**: reconstruct via the **safe** `netcdf`
  crate (no `netcdf-sys` FFI); classic targets byte-identical, nc4 best-effort;
  new feature-gated `tensogram to-netcdf` subcommand mirroring `convert-netcdf`.
- [ ] **fixtures**: source GRIB `grid_simple` / `grid_ieee` / bitmap (+ jpeg /
  complex if available) and a compressed NetCDF-4 (deflate + shuffle + chunk)
  fixture — the shipped set under-covers the encoding matrix.

- [ ] **netcdf — pack variables with missing values**: the importer stores a
  variable with NaN without `simple_packing`, with a warning. The encoder can
  pack such data with `allow_nan`: it computes the parameters from the valid
  values. The importer computes the parameters itself, from all the values
  (`apply_pipeline` in `rust/tensogram/src/pipeline.rs`, which refuses NaN):
  give it the valid values only, or leave `sp_reference_value` and
  `sp_binary_scale_factor` to the encoder. The warning and
  `docs/src/guide/convert-netcdf.md` change with it.

### Progress (branch `feat/grib-netcdf-roundtrip`, PR #147)

Landed and green (full suite + clippy + fmt on each crate):

- [x] **grib import/export + CLI**: keep arrays / local-section Bytes; capture
  reconstruct key-set into `base[i].grib_repro`; `to_grib` clones an ecCodes
  sample, sets keys + values, re-emits.  `to-grib` CLI subcommand + e2e.
- [x] **grib round-trip lossless**: `grid_simple` / `grid_ieee` / `grid_ccsds`
  value round-trip `max_abs=0` (real ECMWF CCSDS field carries losslessly).
- [x] **grib full `grib_compare`**: identification + ECMWF local section
  (`setLocalDefinition` trigger → section 2, `grib2LocalSectionNumber`,
  `marsClass/marsType/marsStream/experimentVersionNumber`) reconstructed; all
  keys clean on `2t.grib2` (test skips when `grib_compare` absent).
- [x] **netcdf import/export + CLI**: dim registry `_file` + per-var `_dims`;
  `to_netcdf` rebuilds via the safe crate; classic round-trip byte-equal;
  `to-netcdf` CLI subcommand + ncdump e2e.
- [x] **netcdf exact attribute types**: `_attr_types` / `_global_types` sidecar
  restores float-vs-double, short/int/byte-vs-int64, etc. exactly.

Next (needs a design call — see below):

- [ ] **netcdf groups**: importer is intentionally root-only today and there
  are tests asserting that contract (`n_warns_and_converts_root_only`, CLI
  `convert_n_root_only`).  Supporting groups (`nc4_groups.nc`: root `n` + group
  `forecast` with its own `n`) is a behaviour change — recursive extraction,
  per-group dim scoping, group-path capture (`_group`), and `add_group` on
  export — that updates those tests and the "root-only" doc contract.
- [x] **netcdf NaN masks**: the converter now encodes with `allow_nan` so NaNs
  (genuine stored NaNs and fill/missing → NaN from unpacking) are recorded in a
  companion mask and restored by `decode`; `multi_dtype.nc` round-trips
  `ncdump`-identical (all dtypes + scalar + NaN).  Finite data is unaffected.
- [x] **python parity for `to-grib` / `to-netcdf`**: PyO3 wrappers added —
  `tensogram.to_grib(messages: list[bytes]) -> bytes` (concatenates the
  reconstructed GRIB) and `tensogram.to_netcdf(messages: list[bytes], path)`
  (reassembles every message into one file), both feature-gated with the same
  stub/error-mapping convention as `convert_*`.  Multi-message by design.
  Validated by `python/tests/test_reconstruct.py` (round-trip via tensogram's
  own converters, no `netCDF4` dependency).  (C FFI / C++ expose neither the
  import nor the export side, so they remain consistent.)
- [x] **`to_netcdf` library-level atomicity**: `to_netcdf` /
  `to_netcdf_messages` write to a sibling temp file and `rename` into place on
  success, so a failure never leaves a partial `.nc` and never clobbers an
  existing target.  The CLI no longer needs manual cleanup.
- [x] **repo-wide rustfmt skew**: diagnosed in `plans/RUSTFMT_SKEW.md`
  (edition-2024 crates + floating stable rustfmt → mixed 2021/2024 formatting).
  Fixed with a pinned toolchain, `rustfmt.toml` and one `cargo fmt --all`.


## Documentation

- [ ] interactive-docs:
  - make the docs interactive.
  - since we have WASM, you can embed demos in the docs

## Remote Access

- [ ] **remote 7 — TS lazy scan: 256 KB forward-chunk variant**:
  - during `lazyScanMessages`, fetch one 256 KB chunk per message instead of 24 bytes
  - for header-indexed messages, parse metadata + index inline via `parse_header_chunk`
    (saves the second round trip `#ensureLayout` would otherwise do)
  - gated by a benchmark that shows the round-trip saving outweighs the larger
    per-message fetches on realistic server latencies (RTT ≥ 20 ms)
  - requires the current preamble-only walk to remain as the fallback when any
    chunk-parse fails (bail-to-eager path should stay identical)

## Code Quality

- [ ] **mutation-testing rollout — ongoing**:
    `cargo-mutants` (pinned 27.0.0) measures test depth on critical-path
    Rust modules.  Process reference: `docs/src/dev/mutation-testing.md`;
    per-mutant exemptions live in `.cargo/mutants.toml`; the test-shape
    map is `plans/TEST.md`.  Remaining work:
    - **Finish critical-path coverage.** The manual critical-path sweep
      covered `hash.rs`, `error.rs`, `wire.rs`, `metadata.rs`,
      `dtype.rs`, `validate/integrity.rs`, `decode.rs`; `framing.rs`
      (frame ordering, scan recovery, `decode_message`) is still to do.
      Sweep it by hand until it has zero unexempted survivors: genuine
      survivors get a test, equivalent/cosmetic ones get an `exclude_re`
      entry with a one-line rationale (no mass suppression).

## Compression codecs

- [ ] **Native float32 support for ZFP and SZ3**:
    Both codecs accept `float64` only; other dtypes are refused on encode and
    decode. libzfp and SZ3 both compress `float32` natively. Add the typed
    paths, keyed on the descriptor's `dtype`, for both byte orders and for
    partial decoding, and define how a `float32` stream is told apart from the
    refused data that older releases wrote with a `float32` descriptor.

- [ ] **c-blosc2 3.x**: `blosc2-rs-sys` 0.1.7, the newest version of that crate,
    always builds c-blosc2 2.23.1. 3.10.1 has the corrections for wrong blocks
    in partial reads (3.5.0) and for a crash in `blosc2_schunk_from_buffer`
    (3.0.0). Our reader works around both (`compression/blosc2.rs`,
    `blosc2_frame.rs`). Move to a crate that brings 3.x when there is one, and
    check that old files still read the same. A chunk of zeros whose size is no
    multiple of the item size is still not readable in 3.10.1.

## Viewer

- [ ] Wire LevelSelector into the UI for 3D pressure-level fields
- [ ] Cache rendered frames client-side for instant scrubbing through previously viewed steps
- [ ] OffscreenCanvas in worker to avoid main-thread canvas.toDataURL
- [ ] Cache decoded Float32Arrays to skip WASM decode when revisiting fields
- [ ] Pre-fetch next N frames during animation playback
- [ ] URL state persistence (selected file, field, colour scale)
- [ ] Keyboard shortcuts: space play/pause, arrow keys step
- [ ] Resizable sidebar (drag handle)
- [ ] Handle polar stereographic projections and single-point fields
