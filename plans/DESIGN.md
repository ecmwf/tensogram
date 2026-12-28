# Design: Tensogram — Binary N-Tensor Message Format Library

Repo: ecmwf/tensogram

> For **why** Tensogram exists and what problem it solves, see `MOTIVATION.md`.
> For the **wire format specification**, see `WIRE_FORMAT.md`.
> For **release history and merged-but-unreleased work**, see `../CHANGELOG.md`.

## Design Premises

1. **CBOR for all metadata** — free-form string keys, strongly-typed values (RFC 8949). The library is vocabulary-agnostic; domain vocabularies (MARS at ECMWF, CF conventions, BIDS in neuroimaging, DICOM in medical imaging, in-house taxonomies) are the application layer's concern. CBOR chosen for flexibility over fixed binary structs because messages are tens to hundreds of MiB where CBOR parsing overhead is negligible compared to payload decode. The CBOR metadata frame has **no required top-level keys**; the wire-format version lives exclusively in the 24-byte preamble (see `WIRE_FORMAT.md` §3) and is never written to CBOR. A stray legacy `"version"` key from a pre-0.17 producer is tolerated and routed into `_extra_` on decode.

2. **Self-describing messages, externally-managed vocabulary** — each message carries enough CBOR metadata to be interpreted, but the library doesn't validate or interpret vocabulary semantics.

3. **Encoding pipeline per object** — tensor payloads flow through a configurable per-object pipeline: encode → filter → compress. Each step is independently selectable and fully described in the DataObjectDescriptor metadata.

4. **Frame-based message framing** — preamble opens with `TENSOGRM` (8 bytes), postamble closes with `39277777` (8 bytes). Internal structure uses typed frames (`FR` + type marker / `ENDF`). Mixed-pattern terminator for corruption resistance. Each message is independently parseable. Multiple messages are appendable to files.

5. **Self-contained data objects** — each data object frame carries its own CBOR DataObjectDescriptor alongside the binary-encoded payload. No external index is needed to decode an individual object.

6. **Minimise memory allocations** — Tensogram should minimise large memory allocations or unnecessary decoding of data where possible. Decoding of actual data into tensors should be delayed until absolutely necessary (when data is actually accessed for caller usage). Use the metadata for dims, sizes, and shapes to prepare lazy objects where necessary. Zero-copy where possible (mmap, buffer iterators), streaming encode without full-message buffering. See the [Memory Strategy](#memory-strategy) section below for the concrete implementation of this premise.

## Approach Decision

Three approaches were considered:

- **A: Pure C99** (tinycbor + libaec) — maximum portability but tedious buffer management and no higher-level language support.
- **B: C++17 core with C API** — RAII buffer management, easy extensibility; comfortable for teams already invested in C++ build infrastructure. Adds C++ build complexity.
- **C: Rust core with multi-language APIs** — memory safety guaranteed by compiler, excellent tooling, exposes Rust native + C FFI + Python (PyO3) APIs.

**Chosen: Approach C (Rust core).** The value of memory safety for a binary format library running in production pipelines outweighs adoption friction. The multi-language API surface (Rust + C FFI for C++ interop + Python via PyO3, plus WebAssembly/TypeScript) covers common scientific-computing language stacks.

**Adoption risk mitigation:** The wire format and CBOR metadata schema are language-agnostic. A reimplementation in C++17 or any other language would produce identical output if it passes the cross-language golden test files shipped alongside the Rust implementation.

## Architecture

### Crate Structure

Default Rust workspace:

- `tensogram` — message encode/decode, CBOR metadata, framing, buffer + file API, iterators, validation (Levels 1-4), remote object-store access
- `tensogram-encodings` — encoding pipeline, filters, compression codecs (all feature-gated, both C-FFI and pure-Rust variants)
- `tensogram-ffi` — C-compatible FFI surface, auto-generated `tensogram.h` via cbindgen
- `tensogram-cli` — CLI binary (`tensogram` command with subcommands)
- `tensogram-szip` — pure-Rust CCSDS 121.0-B-3 szip codec (used via the `szip-pure` feature)
- `tensogram-sz3` — high-level Rust API for SZ3
- `tensogram-sz3-sys` — clean-room FFI shim wrapping the BSD-licensed SZ3 C++ library (Apache-2.0 / MIT)
- `tensogram-benchmarks` — benchmark suite (under `rust/benchmarks/`)
- `tensogram-rust-examples` — runnable Rust examples (under `examples/rust/`)

Excluded from the default workspace (opt-in):

- `python/bindings` (Cargo `tensogram-python`, PyPI `tensogram`) — PyO3/maturin Python bindings with NumPy integration
- `tensogram-grib` — GRIB-to-Tensogram converter via ecCodes (built from source, or an installed one)
- `tensogram-netcdf` — NetCDF-to-Tensogram converter via libnetcdf (needs `libnetcdf`)
- `tensogram-wasm` — WebAssembly bindings via `wasm-pack`

Separate pure-Python packages (not part of the Cargo workspace):

- `tensogram-xarray` — xarray backend engine
- `tensogram-zarr` — Zarr v3 store backend

See `ARCHITECTURE.md` for the full layout and build recipes.

### Core API — Buffer Interface (Primary)

The buffer interface operates on in-memory byte slices — the most common usage path for pipeline components receiving data over the network or from shared memory.

- `encode(metadata, data_objects) → Vec<u8>` — encode a complete message
- `decode(bytes) → (metadata, data_objects)` — decode all data objects
- `decode_metadata(bytes) → metadata` — decode only GlobalMetadata, skip payloads
- `decode_object(bytes, index) → data_object` — decode a single object by index (O(1) via index frame)
- `decode_range(bytes, object_index, ranges, options) → Vec<Vec<u8>>` — decode partial sample ranges. Returns one buffer per range. Python bindings add an extra `join` parameter for concatenation.
- `scan(bytes) → Vec<(usize, usize)>` — scan a multi-message buffer, returning (offset, length) pairs

### Core API — File Interface

- `File::open/create(path) → TensogramFile` — open or create a file
- `file.message_count()` — count messages without decoding (lazy scan on first call)
- `file.read_message(index)` — random access to raw message bytes by index
- `file.decode_message(index)` — decode a specific message by index
- `file.append(metadata, data_objects)` — encode and append a message

### Core API — Streaming Encoder

`StreamingEncoder<W: Write>` writes frames progressively to any sink without buffering the full message in memory. Writes header metadata immediately, accepts objects one-at-a-time, then writes footer index/hash on `finish()`.

### CLI Tool — `tensogram`

A single binary with subcommands, inspired by ecCodes' grib_* tools.

Common options:
- `-w key=value` — where-clause filter (supports `!=`, `/` for OR, dot-notation for namespaced keys)
- `-p key1,key2,...` — select metadata keys to display
- `-j` — JSON output

| Subcommand | Description |
|-----------|-------------|
| `info <file>` | File-level summary: message count, size, version |
| `ls [options] <files>` | List metadata in tabular format |
| `dump [options] <files>` | Full dump of all metadata keys and object descriptors |
| `get [options] <files>` | Extract specific key values (strict: errors on missing key) |
| `set -s key=val,... <in> <out>` | Modify metadata (immutable key protection for shape/dtype/encoding/hash) |
| `copy [options] <in> <out>` | Copy/split with `[keyName]` filename placeholders |
| `merge <files>... -o <out> [--strategy first\|last\|error]` | Merge messages from multiple files, with per-key conflict resolution |
| `split [options] <in> <out>` | Split multi-object messages into singles |
| `reshuffle [options] <in> <out>` | Convert streaming to random-access mode |
| `validate [--quick\|--checksum\|--full] [--canonical] [--json] <files>` | Validate `.tgm` files (Levels 1-4) |
| `convert-grib [--all-keys] <in> -o <out>` | GRIB-to-Tensogram conversion (feature-gated on `grib`) |
| `convert-netcdf [--cf] [--split-by file\|variable\|record] <in> -o <out>` | NetCDF-to-Tensogram conversion (feature-gated on `netcdf`) |

`convert-grib` and `convert-netcdf` share a common pipeline flag set
(`--encoding/--bits/--filter/--compression/--compression-level`) via
`tensogram::pipeline::apply_pipeline`, so both converters produce
byte-identical descriptors for the same options.

## Cross-Language Interface Symmetry

**Goal: every language binding exposes the same user-facing capabilities, with
the Rust core (`rust/tensogram/src/lib.rs`) as the single reference.** A user
should find the same features in Rust, C, C++, Python, TypeScript and Fortran,
differing only in idiom (Python mappings, TypeScript promises, C out-params).
Every difference must be written down here, with its class.

This section is the one place that records the state of the bindings. Work
that closes a gap is listed in `plans/TODO.md`, *Cross-language interface
symmetry*.

### Why the C ABI matters

Python and TypeScript bind the Rust **core** directly (PyO3, wasm-bindgen), so
they can expose anything the core has. C++ and Fortran go through the C ABI
(`rust/tensogram-ffi`), so **they can only be as complete as the C ABI**.
Closing a gap in the C family usually means widening the C ABI first and then
wrapping it.

### Classes of difference

- **[O] Omission.** The layer the binding uses (the core for Python and
  TypeScript, the C ABI for C++ and Fortran) has the function. The binding does
  not expose it. Fix it in the binding.
- **[B] Backend gap.** That layer does not have it either. For the C family,
  widen the C ABI first.
- **[L] Language limit.** The language or its runtime cannot express it.
  Accepted.
- **[A] Architecture decision.** Possible, but we decided not to do it.
  Accepted.

[O] and [B] are gaps to close. Only [L] and [A] are accepted differences.

### Accepted differences

| Class | Binding | Difference | Reason |
|---|---|---|---|
| [L] | Fortran | no async API | Fortran has no coroutines, futures or event loop. A caller could only block on a task, which is the synchronous API again. |
| [L] | Fortran | no conversion to or from `float16`, `bfloat16` and unsigned arrays | Fortran has no half-precision type and no unsigned integers. The payloads pass as raw bytes. |
| [L] | Fortran | the metadata builder writes only `base` entries | Fortran has no standard JSON library. Other keys are written as raw JSON. |
| [L] | TypeScript | no thread budget or parallel threshold | The WASM build has one thread. |
| [L] | TypeScript | `compressionBackend` is accepted and has no effect | The WASM build contains only the pure-Rust codecs. |
| [L] | TypeScript | no memory-mapped open | JavaScript has no memory mapping. |
| [L] | TypeScript, in a browser | remote files over HTTP(S) only, not `s3://`, `gs://` or `az://` | The `fetch` of a browser speaks only HTTP(S). AWS requests can be signed with `createAwsSigV4Fetch`. |
| [A] | TypeScript, in Node | remote files over HTTP(S) only, as in a browser | The package is one WASM build for the browser and Node, which reads remote data through `fetch` and has no native object-store client. |
| [A] | C, C++, TypeScript, Fortran | no GRIB or NetCDF conversion; it is in the command line and Python only | See below. |
| [A] | Python | data types and byte order are text, not enums | Strings are the Python (and NumPy) idiom. |

**GRIB and NetCDF conversion.** It lives in the crates `tensogram-grib` and
`tensogram-netcdf`, which link the native libraries libeccodes, libnetcdf and
libhdf5. Putting it into the C ABI would tie the self-contained C library to
them: the C-API tarball would no longer stand alone, and every C-family build
(`cargo-c`, `cpp`, `fortran`, `publish-ffi`) would need them. C and Fortran
users who handle GRIB or NetCDF usually link ecCodes or netCDF already. The
converters are behind Cargo features, so a build without them has stubs that
report the missing feature. If a C-family user needs conversion, the way is a
separate, optional `tensogram-convert-ffi` library (`plans/TODO.md`).

Differences of idiom are not gaps. For example, C, C++ and Fortran read
metadata through a typed value cursor, while Python and TypeScript return
native objects.

### Feature × language matrix

● full · ◐ partial · ○ absent · — not in the core crate. A cell that is not
full names the classes of what is missing. Async and remote access are Cargo
features; a feature-gated function counts as present.

| # | Capability | Rust | C | C++ | Python | TS | Fortran |
|---|------------|:----:|:-:|:---:|:------:|:--:|:-------:|
| 1 | Encode (buffer) | ● | ● | ● | ● | ● | ● |
| 2 | Encode pre-encoded | ● | ● | ● | ● | ● | ● |
| 3 | Encode options (hash, aggregate hash, backend, threads, byte order, masks, simple packing) | ● | ◐ B | ◐ B | ◐ O | ◐ L O | ◐ O B |
| 4 | Decode (full) and its options | ● | ◐ B | ◐ B | ● | ◐ L | ◐ O B |
| 5 | Decode variants (object, range, descriptors, masks, metadata) | ● | ◐ B | ◐ O B | ● | ◐ O | ◐ O B |
| 6 | Metadata read (value cursor, dot path) | ● | ● | ● | ● | ● | ● |
| 7 | Metadata build and write | ● | ● | ● | ● | ● | ◐ L |
| 8 | Object access (shape, dtype, strides, byte order, hash) | ● | ● | ● | ● | ● | ● |
| 9 | Data types, including `float16`, `bfloat16`, complex | ● | ● | ● | ● | ● | ◐ L O |
| 10 | File API | ● | ◐ B | ◐ B | ● | ◐ L | ◐ O B |
| 11 | Streaming encoder | ● | ◐ B | ◐ B | ● | ◐ O | ◐ O B |
| 12 | Reading a source message by message | ● | ● | ● | ● | ● | ◐ O |
| 13 | Async file reading and streaming encoder | ● | ◐ B | ◐ B | ◐ O | ◐ O | ○ L |
| 14 | Iterators (messages, objects, object descriptors) | ● | ◐ B | ◐ B | ● | ● | ○ O B |
| 15 | Scan (buffer, file, options, inline hashes) | ● | ● | ● | ● | ◐ O | ● |
| 16 | Hash (compute, read inline hashes) | ● | ● | ● | ● | ● | ● |
| 17 | Validate (message, file, buffer, typed report) | ● | ◐ B | ◐ B | ● | ● | ◐ B |
| 18 | Doctor (diagnostics) | ● | ● | ● | ● | ● | ● |
| 19 | Remote access | ● | ● | ● | ● | ◐ L A O | ◐ L |
| 20 | Convert GRIB and NetCDF | — | ○ A | ○ A | ● | ○ A | ○ A |
| 21 | Masks (encode, `decode_with_masks`) | ● | ● | ● | ● | ● | ● |
| 22 | Version (wire and package) | ● | ● | ● | ● | ● | ● |
| 23 | Typed errors, with the object index | ● | ● | ● | ● | ● | ◐ O |
| 24 | Frame, envelope and file-layout introspection | ● | ◐ B | ◐ B | ● | ● | ◐ B |

The package version is read through `doctor` in every language.

### Gaps that remain

Each line has an entry in `plans/TODO.md`, *Cross-language interface symmetry*.
The numbers are matrix rows.

- **3, C ABI [B]:** no parallel threshold for encode or decode (C, C++,
  Fortran). The async streaming encoder takes no mask, aggregate-hash or
  backend options.
- **3, pre-encoded [B for C++ and Fortran, O for Python and TypeScript]:** no
  function lets the caller choose the aggregate hash frame.
- **3, Fortran [O]:** no thread budget.
- **4, Fortran [O]:** no decode function has a thread budget or can turn off
  the restoring of NaN and Inf.
- **5, C ABI [B]:** no descriptors without decoding, no range decoding from a
  bare payload. The async range read takes no `restore_non_finite` or
  `verify_hash`.
- **5, C++ [O]:** the async frontends take no decode options.
- **5, TypeScript [O]:** no range decoding from a bare payload; `decodeRange`
  has no byte-order, restore or `verify_hash` option.
- **5, Fortran [O]:** `tensogram_decode_range` has no `verify_hash`.
- **9, Fortran [O]:** the array generics cover 32-bit and 64-bit reals and
  integers, not `int8`, `int16` or complex.
- **10, C ABI [B]:** the synchronous file cannot decode the metadata,
  descriptors, one object or a range; no batch decoding, message layouts or
  memory-mapped open.
- **10, Fortran [O]:** no file path, no raw append.
- **11:** C, C++ and Fortran cannot back-fill the length, reuse the encoder or
  read the byte count [B]. TypeScript cannot back-fill or reuse [O]. Fortran
  has no preceder or pre-encoded writes [O].
- **12 and 14, Fortran [O, B for descriptors]:** no message, file or object
  iterators.
- **13:** the async file of the C ABI has no descriptors, message layouts,
  batch or prefetch [B]. Python's `AsyncTensogramFile` has no
  `message_layouts` [O]. TypeScript has no async streaming encoder [O].
- **14, C ABI [B]:** no iterator over object descriptors.
- **15, TypeScript [O]:** a file cannot be scanned without reading it whole.
- **17, C ABI [B]:** the report is JSON text, not a typed structure (C, C++,
  Fortran).
- **19, TypeScript [O]:** no `isRemoteUrl`.
- **23, Fortran [O]:** the index of the object that failed a hash check is not
  available.
- **24, C ABI [B]:** no message layouts of a file (`scan_file` gives offsets
  and lengths).
- **Small helpers [O]:** Python and TypeScript have no
  `verify_canonical_cbor` (`validate` with the canonical check covers whole
  messages).

### How to compare the bindings

Read the interface code, not documents or docstrings.

| Binding | What it exposes |
|---|---|
| Rust (reference) | the exports in `rust/tensogram/src/lib.rs`; the public methods of `TensogramFile`, `StreamingEncoder` and `AsyncStreamingEncoder` |
| C | `rust/tensogram-ffi/tensogram.h` |
| C++ | `cpp/include/` |
| Python | the functions and classes registered at the end of `python/bindings/src/lib.rs` |
| TypeScript | `typescript/src/index.ts`, the classes it exports, and `rust/tensogram-wasm/src/` below them |
| Fortran | the `public ::` lists in `fortran/src/tensogram.F90` |

- Compare options as well as functions. Every field of `EncodeOptions` and
  `DecodeOptions` must reach every entry point that takes options. An option
  that is accepted and has no effect is a defect, unless it is listed above.
- A `tgm_*` function of the header that C++ or Fortran never names is a
  candidate gap.
- Compare the matrix again at each release.

### How to add a function to all the bindings

1. Rust core: implement it, test it and export it from `lib.rs`.
2. C ABI: add it to `rust/tensogram-ffi/src/lib.rs`. The build writes
   `tensogram.h`; commit it (`make cargo-c-header-check` finds drift). A new C
   enum needs a guard script like those in `fortran/test/check_*_enum.sh`.
3. C++: wrap it in `cpp/include/`, with a test in `cpp/tests/`.
4. Fortran: wrap it in `fortran/src/tensogram.F90`, with a test in
   `fortran/test/`. C++ and Fortran both build the C library, so build them
   one after the other.
5. Python: bind it in `python/bindings/src/lib.rs` and register it in the
   module.
6. TypeScript: export it from `rust/tensogram-wasm`, wrap it in
   `typescript/src/` and export it from `index.ts`.
7. Add an example in `examples/<lang>/` for each language, a guide section in
   `docs/`, a `CHANGELOG.md` entry, and update the matrix.

If a binding cannot follow in the same change, add it to *Gaps that remain*
and to `plans/TODO.md` with its class.

## Key Design Decisions

### Per-Object Metadata

- **GlobalMetadata** (in header/footer metadata frame):
  - `base` — per-object metadata array, one entry per data object, each entry holds ALL structured metadata for that object independently (no tracking of commonalities)
  - `_reserved_` — library internals (provenance: encoder info, time, uuid). Client code can read but MUST NOT write.
  - `_extra_` — client-writable catch-all for ad-hoc message-level annotations, plus a catch-all for any unknown top-level CBOR keys routed here on decode.
  - The CBOR metadata frame has **no required top-level keys**. The wire-format version lives exclusively in the preamble (see `WIRE_FORMAT.md` §3) — it is never written to CBOR.

- **DataObjectDescriptor** (per data object frame) — encoding parameters only:
  - Tensor description: `obj_type`, `ndim`, `shape`, `strides`, `dtype`, `byte_order`
  - Encoding pipeline: `encoding`, `filter`, `compression`
  - Encoding-specific parameters (in `params` map)
  - Optional integrity `hash`

Application metadata (for example MARS keys, CF attributes, BIDS entities, or any domain-specific namespace) lives in `base[i][<namespace>]` per-object. The encoder auto-populates `_reserved_.tensor` (ndim/shape/strides/dtype) in each `base[i]` entry. The descriptor carries only what's needed to decode the payload. A `compute_common()` utility can extract shared keys from base entries when needed (e.g. for display or merge operations) — commonalities are computed in software, not encoded in the wire format.

### Data Types

15 supported types, unbounded number of dimensions (`ndim` is `u64`):

| dtype | Byte width | Description |
|-------|-----------|-------------|
| `float16` | 2 | IEEE 754 half precision |
| `bfloat16` | 2 | Brain floating point |
| `float32` | 4 | IEEE 754 single precision |
| `float64` | 8 | IEEE 754 double precision |
| `complex64` | 8 | Two float32 (real, imaginary) |
| `complex128` | 16 | Two float64 (real, imaginary) |
| `int8`..`int64` | 1-8 | Signed integers |
| `uint8`..`uint64` | 1-8 | Unsigned integers |
| `bitmask` | 1/8 | Packed bits, MSB-first |

Data objects may exceed 4 GiB — all offsets and lengths are uint64.

### Encoding Pipeline

Each data object specifies an independent pipeline: **encode → filter → compress**. Every step is fully described in the DataObjectDescriptor.

**Encoding:**
- `none` — raw bytes in the logical dtype
- `simple_packing` — GRIB-style lossy quantization: `value = reference_value + 2^E * 10^(-D) * packed_integer`. Supports 0-64 bits per value. Takes `float32` and `float64` objects: a `float32` value is widened to `float64` (exact) before packing and rounded to the nearest `float32` after decoding, so the packed integers and `sp_*` parameters are those of the same values as `float64`, the object decodes to `float32`, and every size rule counts 4 bytes per element. Parameters that no reader accepts are refused on encode. NaN / Inf inputs rejected with EncodingError. Descriptor params use the `sp_*` prefix (`sp_bits_per_value`, `sp_reference_value`, `sp_binary_scale_factor`, `sp_decimal_scale_factor`); supplying only `sp_bits_per_value` makes the encoder auto-compute the reference value and scale factors and stamp the full set, so the encoded message stays self-describing.

- `simple_packing_aligned` — the layout of `simple_packing` for szip, which reads each sample from whole bytes: at 1 to 32 bits other than 8, 16, 24 and 32 each packed integer takes its own `ceil(B / 8)` bytes, as GRIB 2 CCSDS packing hands integers to libaec. Users ask for `simple_packing`; the writers choose the name. It is a new **encoding name** rather than a parameter because every release refuses an unknown encoding, while an unknown parameter is ignored: 0.24.0 would return wrong values. Whole-byte bit counts keep `simple_packing`, so their files are unchanged and older releases still read them.

**Filters:**
- `none` — no pre-processing
- `shuffle` — byte-level shuffle (HDF5-style). Groups first byte of every element together, etc. Dramatically improves compressibility for float types.

**Compression (6 codecs, all feature-gated):**

| Codec | Type | Partial Range Decode | Notes |
|-------|------|---------------------|-------|
| `szip` | Lossless | Yes (RSI block offsets) | CCSDS 121.0-B-3 via libaec |
| `zstd` | Lossless | No (stream) | Excellent ratio/speed tradeoff |
| `lz4` | Lossless | No (stream) | Fastest decompression |
| `blosc2` | Lossless | Yes (SChunk random access) | Multi-codec meta-compressor |
| `zfp` | Lossy | Yes (fixed-rate mode) | Purpose-built for floating-point; `float64` only |
| `sz3` | Lossy | No (stream) | Error-bounded scientific compression; `float64` only |

**szip offsets** are checked wherever an object is read, validated or written from already encoded bytes, as far as that is possible without decompressing: their number, the first at 0, strictly increasing, the last inside the payload. A wrong offset at an interval boundary cannot be told apart from a right one that way, so it is not checked (see `plans/WIRE_FORMAT.md` §6.5.7).

**Important limitation:** Shuffle and partial range decode do not compose. Byte rearrangement means RSI/chunk block boundaries don't correspond to contiguous sample ranges. Partial range decode works for: `simple_packing+szip`, `blosc2`, `zfp` (fixed-rate), and uncompressed data.

### Integrity Hashing

- **Algorithm:** xxh3 (64-bit, non-cryptographic, ~30 GB/s)
- **Scope:** Per-object payload, computed over final encoded bytes (after full pipeline)
- **Encoding:** Hash computation is on by default (negligible overhead vs compression).  The hash is produced **inline with encoding** — the pipeline drives an `Xxh3Default` streaming hasher in lockstep with codec output, so the encoded payload is walked exactly once for both encoding and hashing.  `encode_pre_encoded` hashes the caller's opaque bytes in a single pass (no pipeline to fuse with).
- **Decoding:** Hash verification is **off by default** and **opt-in** via `DecodeOptions::verify_hash = true` (or its equivalent kwarg/field in every binding).  Off by default because most transports already provide error correction (TCP, HTTPS, object-store ETag validation); enable it when the consumer wants end-to-end integrity.

  Verification is fused with decode — bytes are hashed while hot in cache/buffer, so the cost is one extra walk over the post-encoding payload (typically a small fraction of decode time, dominated by decompression).  This is materially cheaper than running `tensogram validate --checksum` as a pre-flight pass and then decoding, which reads every byte twice.

  **Per-frame contract.** Hash presence is signalled by the `FrameFlags::HASH_PRESENT` bit in the frame header's `flags` field (bit 1; common to all frame types — see `plans/WIRE_FORMAT.md` §2.5).  When set, the inline 8-byte slot in the frame footer holds the xxh3-64 digest of the frame body, including legitimate zero digests.  When clear, the slot is *undefined* — encoders write `0` by convention, but decoders MUST NOT inspect the value.  The preamble's `MessageFlags::HASHES_PRESENT` is retained as a coarse-grained advisory ("every frame in this message has a hash" by encoder invariant); per-frame `HASH_PRESENT` is authoritative for individual decoder decisions.

  **Strict-input rules** (errors include `object_index` so the caller can act on the failure):
  * `verify_hash=true` and `HASH_PRESENT` is clear on object *i* → `TensogramError::MissingHash { object_index: i }`.
  * `verify_hash=true` and `HASH_PRESENT` is set on object *i* but the slot disagrees with the recomputed digest → `TensogramError::HashMismatch { object_index: Some(i), expected, actual }`.
  * `verify_hash=false` (default) → no verification, decode is pure deserialisation; the per-frame flag and the slot value are both ignored.

  **Every entry point that has the frame verifies it.**  This includes `decode_with_masks`, the object iterator and the range reads.  The inline hash covers the whole post-encoding payload of the source frame, so a verified range read hashes all of it.  File and indexed remote range reads fetch the whole frame anyway, so verification costs them only that computation, with no second read or download.  The one exception is `decode_range_from_payload`, which is given the payload alone and has no hash to compare with; the option reaches it only inside `DecodeOptions`, so it is documented there rather than refused.
- **Threading invariant:** hashing runs in the calling thread *after* any intra-codec parallelism (axis B) has joined, and each object's hasher is owned by one thread (axis A).  Transparent codecs produce byte-identical hashes across thread counts; opaque codecs (blosc2, zstd with workers) hash their worker-completion-ordered output and round-trip losslessly.  This matches the determinism contract of the multi-threaded pipeline itself.

### Multi-Threaded Pipeline

Encoding and decoding accept an optional `threads: u32` budget on
`EncodeOptions` / `DecodeOptions`, off by default (the env var
`TENSOGRAM_THREADS` fills in when `threads = 0`).  `threads = 0` matches
the sequential path **byte-for-byte**, so golden files are unchanged.

Work is dispatched along one of two axes, chosen once per call from the
object descriptors:

- **Axis B (intra-object)** — parallelise *within* an object's codec
  (chunked `simple_packing`, byte-plane `shuffle`, blosc2 / zstd worker
  threads).  Preferred so that a few very large objects still scale.
- **Axis A (inter-object)** — parallelise *across* objects; the fallback
  when no object has an axis-B-friendly codec, to avoid N×M thread
  over-subscription.

**Determinism contract.** Transparent codecs (`none`, `lz4`, `szip`,
`zfp`, `sz3`, `simple_packing`, `shuffle`) produce **byte-identical**
output at any thread count.  Opaque codecs (`blosc2`, `zstd` with
workers) may emit different compressed bytes — block boundaries land in
worker-completion order — but always **round-trip losslessly**.  Hashing
follows the same rule (see the Integrity Hashing threading invariant
above).  This is what lets the hash-while-encoding fusion and the
golden-file tests stay valid across thread counts.

### Per-Object Byte Order

Each data object specifies `byte_order` (`big` or `little`) in the wire format, declaring the endianness of the stored payload bytes. Framing fields remain big-endian (network byte order).

**On decode**, the library **automatically converts decoded bytes to the caller's native byte order** by default (`native_byte_order: true` in `DecodeOptions`). Callers never need to inspect `byte_order` or manually byteswap — they can use `from_ne_bytes()`, `data_as<T>()`, or numpy arrays directly. The `native_byte_order: false` opt-out returns raw wire-order bytes for zero-copy forwarding.

**On encode**, callers provide data in their native byte order. The `byte_order` field in the descriptor should match the byte order of the provided bytes (defaults to native in Python bindings).

### Deterministic CBOR

All CBOR output uses RFC 8949 Section 4.2 deterministic encoding with canonical key ordering. Two messages with identical content produce byte-identical bytes, enabling deduplication and cross-language golden file tests.

### Strided Memory Layout

Each data object describes its tensor via `shape` + `strides`, separating logical structure from memory layout (as in NumPy/PyTorch/ndarray). Flat index: `sum(I[k] * strides[k] for k in 0..ndim)`. Enables non-contiguous views, transposed tensors, and sliced sub-tensors without copying.

## Version Compatibility

- Version is a single unsigned 16-bit integer carried **only in the 24-byte
  preamble** (see `WIRE_FORMAT.md` §3).  Currently `3`.  The CBOR metadata
  frame is free-form and never carries `version`.
- **Minor evolution (same version):** New CBOR keys or encoding types don't bump the version. Decoders ignore unknown keys (including a stray legacy `"version"` in old CBOR, which is routed to `_extra_`) and reject unknown encodings gracefully.
- **Version bump:** Only for wire-format structural changes. Decoders reject unrecognized preamble versions.
- **No backward compatibility obligation across version bumps.** The preamble version field exists to fail fast.

## Error Handling & Recovery

- **Framing validation:** Decoder verifies `TENSOGRM` magic. If missing, scanner advances byte-by-byte to find next marker (skip-to-next-marker recovery).
- **Corrupted messages:** Inconsistent total_length or missing end magic → message rejected, scanner continues.
- **Partial reads:** Messages without postamble are never valid. Partial messages at end-of-stream are reported as truncated.
- **Unknown CBOR keys:** Decoders MUST ignore unknown keys (forward compatibility). Unknown encoding types are rejected with clear error.
- **Frame-level corruption:** Each frame's FR/ENDF markers and length are verified. Corrupted object frames are rejected but other objects remain accessible via index frame.
- **Hostile descriptor sizes:** every decode-path allocation derived from a descriptor's claimed tensor size is *fallible* (`try_reserve`), and every size multiplication is checked (`u128` promotion / `checked_mul`). A malformed descriptor claiming a terabyte-scale tensor returns a structured error instead of aborting the process via OOM. No static size cap is imposed — legitimate multi-GiB objects (ERA5, ML weights) must pass — so fallible allocation, not a ceiling, is the guard.
- **Descriptor ↔ payload size consistency:** for the two decode pipelines whose decoded size is *exactly* determined by the descriptor — uncompressed `encoding=none` (`num_values × dtype_width`, or `ceil(num_values / 8)` for `bitmask`) and uncompressed `encoding=simple_packing` (`ceil(num_values × bits_per_value / 8)`) — the decoder checks the claimed size against the actual payload length **before** any decode work and rejects a mismatch in either direction (`PipelineError::DescriptorSizeMismatch`). This catches truncation, trailing junk, and hostile descriptors structurally, with a precise error, and never allocates for an impossible size. **Compressed codecs are deliberately not gated by a size heuristic.** Their decoded size is not derivable from the payload without decompressing, and a fixed compression-ratio ceiling was rejected as a design option: scientific data (constant fields, all-zero masks) can be legitimately compressible past any chosen ratio, so a ceiling risks false-rejecting valid operational data — a worse failure than the one it prevents. The fallible-allocation guard above is the backstop for compressed pipelines: the contract is "fail gracefully with a correct error", not "predict the decoded size".
- **API error surface:** All functions return Result (Rust), error codes (C FFI), exceptions (C++/Python) with categories: Framing, Metadata, Encoding, Compression, Object, IO, HashMismatch.

## Testing Strategy

- **Round-trip correctness:** Bit-exact for lossless, quantization tolerance for lossy
- **Cross-language golden files:** canonical `.tgm` files decoded identically by Rust, C++, Python, and TypeScript
- **Multi-object, multi-message, multi-dtype** parametrized tests
- **Corruption injection:** Framing marker corruption, payload corruption, hash mismatch
- **Decode-time integrity:** every binding asserts the same `MissingHash` / `HashMismatch` semantics under `verify_hash=true`, including the `object_index` payload that names *which* object failed
- **Edge cases:** Zero-object messages, scalars (ndim=0), non-byte-aligned bit packing, >4 GiB offsets, shuffle + partial range rejection
- **CI:** All language test suites run on every commit

## Encoding Capability Note

Producers must not assume receivers support encodings, filters, or compressions added after the initial release. These are capability concerns, not version concerns. Out-of-band capability negotiation (or sticking to baseline encodings) is the producer's responsibility.

## Dependencies

- **ciborium** — CBOR encode/decode (RFC 8949)
- **serde** — serialization framework
- **thiserror** — error derive macros
- **xxhash-rust** — xxh3 payload integrity hashing (pure Rust)
- **libaec-sys** — szip compression (CCSDS 121.0-B-3)
- **zstd** — Zstandard compression
- **lz4_flex** — LZ4 compression (pure Rust)
- **blosc2** — Blosc2 meta-compressor
- **zfp-sys-cc** — ZFP floating-point compression
- **sz3** — SZ3 error-bounded compression
- **clap** — CLI argument parsing
- **PyO3 + maturin** — Python bindings
- **cbindgen** — C header generation

## Memory Strategy

Tensogram minimises large memory allocations as a strategic design choice.
Decoding of actual data into tensors is delayed until absolutely necessary.

### Current Allocation Patterns

| Operation | Allocation Strategy |
|-----------|-------------------|
| `decode()` | Decodes all objects into owned `Vec<u8>`. Pipeline uses `Cow<[u8]>` — zero-copy when encoding=none, filter=none, compression=none. |
| `decode_metadata()` | Parses only the CBOR metadata frame. Does not touch payload bytes. |
| `decode_descriptors()` | Reads metadata + per-object CBOR descriptors. No payload decode. |
| `decode_object()` | Decodes a single object by index. Other objects' payloads are skipped. |
| `decode_range()` | Decodes a sub-range of a single object. Avoids full payload decode when possible. |
| `scan()` / `scan_file()` | Scans message boundaries by reading magic/terminator bytes without decoding payloads. Worst-case time is linear in the scanned buffer/file region, with a fast-path when total message length is available. |
| `TensogramFile::read_message()` | Reads raw bytes for one message. |
| `TensogramFile::open()` | Reads file metadata only. Message data stays on disk. |
| Mmap (`feature = "mmap"`) | Memory-mapped I/O — no buffer allocation for file contents. OS pages in on demand. |
| `iter_messages()` | Copies the input buffer. For large files, use `TensogramFile` iteration instead. |
| Streaming encoder | Writes frames directly to the output. No full-message buffer. |

### xarray / Zarr Lazy Loading

- **xarray backend**: `BackendArray` wraps tensogram decode. Data is read lazily on `.values` access, not at `open_dataset()` time. Slice-to-range mapping converts N-D array slices to flat byte ranges for partial decode.
- **Zarr backend**: `TensogramStore` maps Zarr array chunks to tensogram messages. Chunk data is decoded on demand.

### Design Rules

1. **Metadata-only operations** (`decode_metadata`, `decode_descriptors`, `scan`) must never touch payload bytes.
2. **Partial decode** (`decode_object`, `decode_range`) must skip non-requested objects.
3. **Pipeline zero-copy**: when no encoding, filtering, or compression is applied, the decode pipeline borrows the input buffer via `Cow::Borrowed` rather than allocating.
4. **Streaming encode** must never buffer the full message — each object frame is written immediately.
5. **File iteration** opens an independent file handle per iterator — no shared mutable state.

## Distribution

- **Rust crate:** [crates.io](https://crates.io/crates/tensogram)
- **Python package:** PyPI via maturin (wheel with compiled Rust core)
- **C/C++ library:** Static/shared library + headers via CMake
- **CLI binary:** cargo install, GitHub Releases, optionally Homebrew
- **CI/CD:** GitHub Actions for multi-platform builds + automated testing
