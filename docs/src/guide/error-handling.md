# Error Handling

Tensogram uses typed errors across all language bindings. Every fallible
operation returns a `Result` (Rust), raises an exception (Python / C++ /
TypeScript), or returns an error code (C). No library code panics.

## Error Categories

| Category | Trigger | Rust | Python | C++ | TypeScript | C Code |
|----------|---------|------|--------|-----|------------|--------|
| **Framing** | Invalid magic bytes, truncated message, bad terminator | `TensogramError::Framing` | `ValueError` | `framing_error` | `FramingError` | `TGM_ERROR_FRAMING (1)` |
| **Metadata** | CBOR parse failure, missing required field, schema violation | `TensogramError::Metadata` | `ValueError` | `metadata_error` | `MetadataError` | `TGM_ERROR_METADATA (2)` |
| **Encoding** | Encoding pipeline failure (e.g. NaN in simple\_packing) | `TensogramError::Encoding` | `ValueError` | `encoding_error` | `EncodingError` | `TGM_ERROR_ENCODING (3)` |
| **Compression** | Decompression failure, unknown codec | `TensogramError::Compression` | `ValueError` | `compression_error` | `CompressionError` | `TGM_ERROR_COMPRESSION (4)` |
| **Object** | Invalid descriptor, object index out of range | `TensogramError::Object` | `ValueError` | `object_error` | `ObjectError` | `TGM_ERROR_OBJECT (5)` |
| **I/O** | File not found, permission denied, disk full | `TensogramError::Io` | `OSError` | `io_error` | `IoError` | `TGM_ERROR_IO (6)` |
| **Hash Mismatch** | Hash verification on decode: the stored hash differs from the data | `TensogramError::HashMismatch` | `tensogram.HashMismatchError` | `hash_mismatch_error` | `HashMismatchError` | `TGM_ERROR_HASH_MISMATCH (7)` |
| **Missing Hash** | Hash verification on decode: the object was written without a hash | `TensogramError::MissingHash` | `tensogram.MissingHashError` | `missing_hash_error` | `MissingHashError` | `TGM_ERROR_MISSING_HASH (11)` |
| **Invalid Arg** | NULL pointer or invalid argument at the API boundary | — | `ValueError` | `invalid_arg_error` | `InvalidArgumentError` | `TGM_ERROR_INVALID_ARG (8)` |
| **Remote** | S3 / GCS / Azure / HTTP(S) object-store failure | `TensogramError::Remote` | `OSError` | `remote_error` | `RemoteError` | `TGM_ERROR_REMOTE (10)` |
| **Streaming Limit** | `decodeStream` internal buffer exceeded the configured maximum | — | — | — | `StreamingLimitError` | — |

Notes on the two hash errors:

- Rust: the variants are `HashMismatch { object_index: Option<usize>,
  expected: String, actual: String }` and `MissingHash { object_index:
  usize }`.
- Python: both classes are subclasses of `tensogram.IntegrityError`,
  which derives directly from `Exception`. `except ValueError` and
  `except RuntimeError` do **not** catch them. Both have
  `e.object_index`; `HashMismatchError` also has `e.expected` and
  `e.actual`.
- C++: both classes derive from `tensogram::integrity_error`.
- TypeScript: both classes extend `IntegrityError` and have
  `err.objectIndex`; `HashMismatchError` also has `err.expected` and
  `err.actual`.
- Fortran: the status codes are `TGM_ERROR_HASH_MISMATCH` and
  `TGM_ERROR_MISSING_HASH`.
- CLI: check hashes with `tensogram validate` (see
  [Hash Mismatch After Corruption](#hash-mismatch-after-corruption)).

Notes on the TypeScript column:

- All TypeScript errors extend the abstract `TensogramError` base class,
  so a single `catch (err) { if (err instanceof TensogramError) … }`
  handles every library-raised error.
- `StreamingLimitError` is TS-specific and is raised only from
  `decodeStream` when the internal buffer would grow past
  `maxBufferBytes` (default 256 MiB).

## Error Paths by Operation

### Encoding

```
Input data + metadata dict
  │
  ├─ Missing 'version' ──────────► Metadata error
  ├─ Missing 'type'/'shape'/'dtype' ► Metadata error
  ├─ Unknown dtype string ────────► Metadata error
  ├─ Unknown byte_order ──────────► Metadata error
  ├─ Data size ≠ shape × dtype ───► Metadata error
  ├─ Shape product overflow ──────► Metadata error
  ├─ NaN or Inf without allow_* ──► Encoding error
  ├─ Inf reference_value ─────────► Metadata error
  ├─ Client wrote _reserved_ ─────► Metadata error (message or base[i])
  ├─ base.len() > descriptors ────► Metadata error (extra entries would be lost)
  ├─ emit_preceders in buffered ──► Encoding error (use StreamingEncoder)
  ├─ Param out of range (i32/u32) ► Metadata error (zstd_level, szip_rsi, etc.)
  ├─ Unknown compression codec ───► Encoding error
  ├─ Compression codec failure ───► Compression error
  └─ File I/O failure ────────────► I/O error
```

### Decoding

```
Raw bytes
  │
  ├─ No magic bytes / truncated ──► Framing error
  ├─ Bad frame type codes ────────► Framing error
  ├─ Frame total_length overflow ─► Framing error
  ├─ Frame ordering violation ────► Framing error (header→data→footer)
  ├─ cbor_offset out of range ────► Framing error
  ├─ CBOR parse failure ──────────► Metadata error
  ├─ Preceder base ≠ 1 entry ─────► Metadata error
  ├─ Dangling preceder (no obj) ──► Framing error
  ├─ Consecutive preceders ────────► Framing error
  ├─ base.len() > object count ───► Metadata error
  ├─ Object index out of range ───► Object error
  ├─ Shape product overflow ──────► Metadata error
  ├─ Decompression failure ───────► Compression error
  ├─ Decoding pipeline failure ───► Encoding error
  ├─ Stored hash differs ─────────► HashMismatch error (only with verify_hash)
  └─ Object has no hash ──────────► MissingHash error (only with verify_hash)
```

With hash verification on, the hashes are checked first, before the
CBOR descriptor is parsed.

### File Operations

```
TensogramFile.open(path)
  │
  ├─ File not found ──────────────► I/O error
  ├─ Permission denied ───────────► I/O error
  └─ Invalid file content ────────► Framing error

TensogramFile.decode_message(index)
  │
  ├─ Index out of range ──────────► Object error / IndexError
  └─ Corrupt message at offset ───► Framing error
```

### Streaming Encoder

```
StreamingEncoder
  │
  ├─ write_preceder(_reserved_) ──► Metadata error
  ├─ write_preceder twice ─────────► Framing error (no intervening write_object)
  ├─ finish() with pending prec ──► Framing error (dangling preceder)
  ├─ base.len() > objects written ► Metadata error (finish; nothing written)
  ├─ Call after a failed write ───► Framing error (output ends inside an object)
  ├─ write_object invalid shape ──► Metadata error
  ├─ Encoding pipeline failure ───► Encoding error
  └─ I/O write failure ───────────► I/O error
```

After an I/O write failure, part of a frame may already be in the sink,
and the encoder refuses every later call.

### CLI Operations

```
set command
  │
  ├─ Immutable key (shape, dtype) ► Error (cannot modify structural key)
  ├─ _reserved_ namespace ────────► Error (library-managed)
  └─ Invalid object index ────────► Error (out of range)

merge command
  │
  ├─ No input files ──────────────► Error
  ├─ Invalid strategy name ───────► Error
  └─ Conflicting keys (error mode) ► Error (use first/last to resolve)

split command
  │
  └─ Single-object: pass through; multi-object: split per-object base metadata
```

### Importer Operations (convert-grib / convert-netcdf)

Both importer crates (`tensogram-grib`, `tensogram-netcdf`) use typed
error enums and never panic on invalid or exotic input. Anything the
importer can't represent cleanly is either surfaced as a typed error
or skipped with a `warning: …` line on stderr so the operator can see
what was dropped.

```
tensogram-netcdf errors (rust/tensogram-netcdf/src/error.rs)
  │
  ├─ NetcdfError::Netcdf(netcdf::Error)
  │     Low-level failure from libnetcdf — file missing, permission
  │     denied, format error, truncated file, HDF5 error.
  │
  ├─ NetcdfError::NoVariables
  │     Input file has zero supported numeric variables after skipping
  │     char/string/compound/vlen. Empty files also hit this.
  │
  ├─ NetcdfError::NoUnlimitedDimension { file }
  │     --split-by=record requested but the file has no unlimited
  │     dimension. Contains the file path for diagnostics.
  │
  ├─ NetcdfError::UnsupportedType { name, reason }
  │     Variable has a type we can't represent (e.g. compound,
  │     enum, opaque, vlen). Currently only the char / string
  │     variants hit this path — the other complex types are
  │     downgraded to a stderr warning and skipped because they
  │     frequently coexist with valid numeric variables.
  │
  ├─ NetcdfError::InvalidData(String)
  │     Catch-all for:
  │       - low-level read errors on a specific variable
  │       - unknown --encoding / --filter / --compression names
  │       - a number of bits for simple_packing outside 1 to 64, or settings
  │         that the encoder refuses
  │       - extract_variable_record invariant violations (should be
  │         unreachable; if it fires the importer is buggy)
  │
  ├─ NetcdfError::Encode(String)
  │     tensogram rejected the pipeline or the data, for
  │     example NaN or Inf without the matching allow flag.
  │
  └─ NetcdfError::Io(std::io::Error)
        Used by to-netcdf when the finished file cannot be renamed
        into place. The importer reads through libnetcdf, so its
        file errors arrive as NetcdfError::Netcdf.
```

Soft warnings (stderr, exit 0):

```
warning: {file}: sub-groups found; only root-group variables are converted
warning: skipping variable '{name}': Char variables are not supported
warning: skipping variable '{name}': complex type Compound(_) is not supported
warning: variable '{name}': failed to read attribute '{attr}': {cause}
warning: failed to read global attribute '{name}': {cause}
```

A variable that `simple_packing` cannot take is also a warning, not an error
(see
[NetCDF Importer — variables that are not packed](#netcdf-importer--variables-that-are-not-packed)).

The last two lines above are rare — they only fire on corrupt
attribute values or unsupported upstream AttributeValue variants —
but they surface instead of dropping data silently so operators can
trace unexpected missing metadata.

```
tensogram-grib errors (rust/tensogram-grib/src/error.rs)
  │
  ├─ GribError::EcCodes(eccodes::Error) — ecCodes C library error; the text
  │     names ECCODES_DEFINITION_PATH and its like when one is set
  ├─ GribError::UnsuitableLibrary(String) — the ecCodes in use is older than
  │     2.46.0 or has no MEMFS
  ├─ GribError::NoMessages — no GRIB messages in the input
  ├─ GribError::InvalidData(String) — bad grid dimension, bad pipeline
  │     option, simple_packing failure; in to-grib, a message that cannot
  │     be exported
  ├─ GribError::Encode(String) — tensogram encode failure
  └─ GribError::Io(std::io::Error) — I/O error (to-grib temporary file)
```

## Language-Specific Patterns

### Rust

```rust
use tensogram::{decode, DecodeOptions, TensogramError};

let options = DecodeOptions { verify_hash: true, ..Default::default() };

match decode(&buffer, &options) {
    Ok((meta, objects)) => { /* use data */ }
    Err(TensogramError::Framing(msg)) => eprintln!("bad format: {msg}"),
    Err(TensogramError::HashMismatch { object_index, expected, actual }) =>
        eprintln!("integrity, object {object_index:?}: {expected} ≠ {actual}"),
    Err(TensogramError::MissingHash { object_index }) =>
        eprintln!("object {object_index} has no hash"),
    Err(e) => eprintln!("error: {e}"),
}
```

### Python

```python
import tensogram

# Decode errors
try:
    msg = tensogram.decode(buf, verify_hash=True)
except tensogram.HashMismatchError as e:
    # The stored hash differs from the data
    print(f"object {e.object_index}: expected {e.expected}, got {e.actual}")
except tensogram.MissingHashError as e:
    # The object was encoded without a hash (hash=None)
    print(f"object {e.object_index} has no hash")
except ValueError as e:
    # Framing, Metadata, Encoding, Compression, Object errors
    print(f"decode failed: {e}")
except OSError as e:
    # File I/O and Remote (S3/GCS/Azure/HTTP) errors
    print(f"I/O error: {e}")

# File errors
try:
    f = tensogram.TensogramFile.open("missing.tgm")
except OSError:
    print("file not found")

# Index errors
with tensogram.TensogramFile.open("data.tgm") as f:
    try:
        msg = f[999]
    except IndexError:
        print("message index out of range")

# Packing errors
try:
    tensogram.compute_packing_params(nan_array, 16, 0)
except ValueError as e:
    print(f"NaN rejected: {e}")
```

### C++

```cpp
#include <tensogram.hpp>

tensogram::decode_options opts;
opts.verify_hash = true;

try {
    auto msg = tensogram::decode(buf, len, opts);
} catch (const tensogram::framing_error& e) {
    // Invalid message structure
    std::cerr << "framing: " << e.what() << " (code " << e.code() << ")\n";
} catch (const tensogram::hash_mismatch_error& e) {
    // The stored hash differs from the data
    std::cerr << "hash: " << e.what() << "\n";
} catch (const tensogram::missing_hash_error& e) {
    // The object was encoded without a hash
    std::cerr << "no hash: " << e.what() << "\n";
} catch (const tensogram::error& e) {
    // Any Tensogram error (base class)
    std::cerr << "error: " << e.what() << "\n";
}
```

### C

```c
#include "tensogram.h"

tgm_message_t *msg = NULL;
tgm_error rc = tgm_decode(buf, len,
                          /*native_byte_order=*/1, /*threads=*/0,
                          /*verify_hash=*/1, &msg);
/* A hash failure returns TGM_ERROR_HASH_MISMATCH or TGM_ERROR_MISSING_HASH. */
if (rc != TGM_ERROR_OK) {
    const char *kind = tgm_error_string(rc);
    const char *message = tgm_last_error();
    fprintf(stderr, "%s (%d): %s\n", kind, (int)rc, message);
}
```

> **Note:** `tgm_last_error()` returns a thread-local string valid until the
> next FFI call on the same thread. Copy it if you need to keep it.

### TypeScript

Every error thrown by `@ecmwf.int/tensogram` is an instance of the abstract
`TensogramError` base class. The concrete subclasses match the Rust
variants one-to-one, plus a TS-specific `InvalidArgumentError` and
`StreamingLimitError`. The two hash errors share the abstract base
`IntegrityError`.

```ts
import {
  decode,
  TensogramError,
  FramingError,
  HashMismatchError,
  MissingHashError,
  ObjectError,
  StreamingLimitError,
} from '@ecmwf.int/tensogram';

try {
  const { metadata, objects } = decode(buf, { verifyHash: true });
  // ...
} catch (err) {
  if (err instanceof HashMismatchError) {
    console.error('integrity failure:', err.objectIndex, err.expected, err.actual);
  } else if (err instanceof MissingHashError) {
    console.error('object has no hash:', err.objectIndex);
  } else if (err instanceof FramingError) {
    console.error('bad wire format:', err.message);
  } else if (err instanceof ObjectError) {
    console.error('object index error:', err.message);
  } else if (err instanceof TensogramError) {
    console.error('tensogram error:', err.name, err.message);
  } else {
    throw err;
  }
}
```

All concrete classes expose:

- `err.rawMessage` — the untruncated string from the WASM / Rust side,
  including any error-variant prefix (`"framing error: ..."`).
- `err.message` — the human-readable message with the prefix stripped.
- `err.name` — stable string name (`"FramingError"`, etc.).

`HashMismatchError` also exposes the `expected` and `actual` hex
digests.

Streaming decode does **not** throw on a single corrupt message — the
iterator skips and continues. Register an `onError` callback to observe
the skips:

```ts
import { decodeStream, StreamingLimitError } from '@ecmwf.int/tensogram';

try {
  for await (const frame of decodeStream(res.body!, {
    maxBufferBytes: 64 * 1024 * 1024,
    onError: ({ message, skippedCount }) => {
      console.warn(`skipped corrupt message (#${skippedCount}): ${message}`);
    },
  })) {
    render(frame.descriptor.shape, frame.data());
    frame.close();
  }
} catch (err) {
  if (err instanceof StreamingLimitError) {
    // Stream exceeded maxBufferBytes; configure a larger limit or split.
  } else {
    throw err;
  }
}
```

> **Note:** `decodeStream` does throw for infrastructure-level failures
> (buffer limit exceeded, `AbortSignal` fired, non-`ReadableStream`
> input). Only per-message corruption is routed through `onError`.

## Common Error Scenarios

### Garbage or Truncated Input

Any non-Tensogram bytes passed to `decode()` produce a **Framing error**.
The decoder looks for the 8-byte magic `TENSOGRM` and a matching terminator.

### Hash Mismatch After Corruption

By default, decode does **not** check hashes. A corrupted payload can
decode without an error. There are two ways to detect it.

**1. Verify while decoding.** Turn the option on:

| Language | Option |
|----------|--------|
| Rust | `DecodeOptions { verify_hash: true, .. }` |
| Python | `verify_hash=True` |
| C | the `verify_hash` argument of the decode functions, set to `1` |
| C++ | `decode_options::verify_hash = true` |
| Fortran | `verify_hash = .true.` |
| TypeScript | `{ verifyHash: true }` |

The decoder then checks every data object that it decodes. It fails with
a hash mismatch error if the stored hash differs, and with a missing hash
error if the object has no hash. It does not check header or footer
frames.

This holds for every decode function that has the whole message or the
whole frame, `decode_with_masks` and the object iterators included. A
range decode (`decode_range`) checks the whole object first, because the
hash covers all of it. That costs the computation of the hash and nothing
else: a range read from a file already has the whole frame, and a remote
range read through the index fetches the whole frame of the object anyway.
There is no second read or download. Two cases cannot check:

- Rust `decode_range_from_payload` is given the payload alone, which holds
  no hash. It ignores `verify_hash`.
- The range functions of TypeScript and Fortran (and the C++ and C async
  range reads) have no option to ask for it. To verify there, decode the
  whole object, or use the validator below.

**2. Validate the message.** Run it through `tensogram validate
--checksum` (CLI), `validate_message` (Rust), `tgm_validate` (C), or the
equivalent Python / TypeScript helpers. The validator reports problems
in its result instead of raising a hash error; the CLI exits with code 1
when validation fails. The validator:

1. Walks every frame and recomputes the xxh3-64 of its body
   (payload + masks + CBOR; `cbor_offset`, the hash slot, and
   ENDF are excluded — see `plans/WIRE_FORMAT.md` §2.4).
2. Compares the recomputed digest to the inline hash slot at
   `frame_end − 12`.  A mismatch emits a **HashMismatch**
   validation issue carrying the `expected` and `actual` hex
   values plus the frame offset.
3. When both a `HeaderHash` and a `FooterHash` aggregate frame
   are present, cross-checks them against each other and against
   the inline slots.  Disagreement also surfaces as a
   **HashMismatch**.
4. An `UnknownHashAlgorithm` warning fires when the aggregate
   `HashFrame.algorithm` is not `"xxh3"` — the inline slots are
   still verified (they're authoritative); only the aggregate's
   algorithm identifier is advisory.

Messages encoded without hashing (`hashing: false` in Rust,
`hash=None` in Python) clear the `HASHES_PRESENT` preamble flag and
leave every inline slot at `0x00…00`.  On such messages, `validate
--checksum` emits `NoHashAvailable` at warning level and cannot detect
corruption beyond structural errors — re-encode with hashing on to
enable integrity checking.

### Object Index Out of Range

Accessing `decode_object(buf, index=N)` where N ≥ number of objects
produces an **Object error** (Rust/C/C++) or **ValueError** (Python).
File indexing `file[N]` raises **IndexError** for out-of-range N.

### NaN / Inf in Simple Packing

`compute_packing_params()` rejects both **NaN** and **±Inf** values
with a **ValueError** that includes the index of the first offending
sample. It takes `float32` or `float64` values; other data types raise
**TypeError**. `simple_packing`'s scale-factor derivation has no meaningful
value for non-finite input — rejecting them up front prevents the
silent corruption path where an `i32::MAX`-saturated
`binary_scale_factor` decodes to NaN everywhere.

0.17+ extends this contract to every pipeline: `encoding="none"`
(and every compressor) rejects NaN / ±Inf input by default.  The
[NaN / Inf Handling](nan-inf-handling.md) guide covers the
`allow_nan` / `allow_inf` opt-in that substitutes non-finite values
with `0.0` and records their positions in a bitmask companion
section. With it, `encode()` also computes the simple_packing
parameters from the other values.

### Payload of Another Size Than the Descriptor Says

The descriptor (`shape`, `dtype`, and `sp_bits_per_value` for
`simple_packing`) says how many bytes a payload decompresses to. The result of
decoding never holds more, and a payload found to hold another number of bytes
is an error, from `decode`, `decode_object`, `decode_range` and the iterators.
It reaches callers as `TensogramError::Encoding`. The reason says one of:

- `descriptor claims … decoded byte(s) but frame payload is …`: an
  uncompressed, unfiltered payload, compared before decoding.
- `decoded size mismatch: …`: a compressed or filtered payload.
- an `szip error`: an szip stream that ends before the last value.

`validate` reports such an object as `DecodedSizeMismatch` from the integrity
level (the default) up, except in these cases (a quick or checksum-only
validation decodes nothing):

| Case | What `validate` reports |
|---|---|
| object stored as it is (no encoding, filter or compression), integrity level | nothing: only the fidelity level compares its size, as `DecodedSizeMismatch` |
| uncompressed, unfiltered `simple_packing` | `DecodePipelineFailed` |
| szip stream that ends before the last value | `DecodePipelineFailed` |
| payload that the decompressor cannot read (most truncated or damaged ones) | `DecodePipelineFailed` |
| NaN or Infinity mask that cannot be read, fidelity level | `DecodeObjectFailed` |

A size or a count that a payload records itself (the LZ4, RLE and Roaring
prefixes, blosc2 chunk headers, the SZ3 value count) is compared with the
descriptor before Tensogram reserves memory for it. The SZ3, c-blosc2 and pure
Rust zstd libraries also reserve memory of their own from numbers in the
payload, which this does not limit.

szip and ZFP streams record no number of values, so some differences cannot be
seen. The limits, and the library allocations, are listed in
[the edge cases](../edge-cases.md#descriptor-size-inconsistent-with-payload).

### Malformed Descriptor — Pathological Tensor Size

A corrupted or hostile `.tgm` file whose tensor descriptor declares an
unrealistic element count (for example, `shape: [2^40]`) drives
`num_values × dtype_byte_width` to a multi-terabyte value on decode.

The memory Tensogram's own code reserves follows from the descriptor and the
length of the payload. The codec libraries have buffers of their own (see
above). There is **no limit on what the descriptor may say**: a size that the system grants is used, and a small payload can be valid
for a large one (a constant field compresses very well, and `simple_packing`
with 0 bits has no payload). A service that reads untrusted files should look
at the shapes with `decode_descriptors` before it decodes.

The allocations derived from the descriptor are fallible:

- **szip** (both C FFI and pure-Rust backends): `Vec::try_reserve_exact`
  on the output buffer, the per-RSI scratch buffer and the sample
  serialisation buffer; `checked_mul` on the sample-count → byte-count
  conversion; `checked_sub` on the FFI bytes-written arithmetic that
  drives `set_len`. The FFI backend additionally runs the same
  `AecParams` validation as the pure-Rust backend (rejects
  `bits_per_sample ∉ [1..=32]`, `block_size == 0`, invalid block sizes
  without `AEC_NOT_ENFORCE`, `block_size > 64`, `rsi ∉ [1..=4096]`, and
  `AEC_RESTRICTED` with `bits_per_sample > 4`).
- **simple_packing** decode: `try_reserve_exact` on the output
  `Vec<f64>` (and, for a float32 object, on its float32 bytes) in both aligned and generic paths (sequential and
  rayon-parallel); `checked_mul` on `num_values × bits_per_value`
  (promoted to `u128`) and on the range-decode `bit_offset + num_values × bpv`
  arithmetic.
- **Bitmask decoders** (`packing::unpack`, `rle::decode`,
  `roaring::decode`): shared `try_reserve_mask` helper reserves the
  output `Vec<bool>` fallibly. The RLE path's run-length overflow
  check was also reworked so `run + out.len() > n_elements` cannot
  itself overflow on hostile input.
- **zfp**: `zfp_ffi::zfp_decompress_f64` reserves the output buffer
  via `try_reserve_exact`; serialisation back to bytes uses
  `checked_mul` on `values.len() × 8` and fallible reservation for
  the byte buffer.
- **Shuffle filter**: `unshuffle` reserves its output buffer fallibly
  so a large decompressed stage cannot abort the shuffle stage even
  when the host is close to OOM.
- **lz4, zstd, blosc2**: the output buffer is reserved fallibly and is never
  larger than the descriptor says. LZ4 and blosc2 compare the size in the
  payload first. The C zstd library's buffer is also no larger than the payload
  can fill; the pure Rust decoder's grows with what it decodes.

A size that cannot be reserved therefore surfaces through the normal error channel as
a typed error. The specific variants and their message prefixes:

| Codec / stage | Error variant (as seen from `TensogramError`) | Prefix |
|---|---|---|
| szip (both backends, via FFI wrapper) | `CompressionError::Szip` | `"failed to reserve"` |
| simple_packing | `PackingError::AllocationFailed` / `BitCountOverflow` / `OutputSizeOverflow` | `"failed to reserve"` / `"bit-count overflow"` / `"output size overflow"` |
| bitmask decoders | `MaskError::AllocationFailed` | `"failed to reserve"` |
| zfp | `CompressionError::Zfp` | `"failed to reserve"` |
| sz3 | `CompressionError::Sz3` | `"failed to reserve"` |
| blosc2 | `CompressionError::Blosc2` | `"failed to reserve"` |
| lz4 | `CompressionError::Lz4` | `"failed to reserve"` |
| zstd | `CompressionError::Zstd` | `"failed to reserve"` |
| shuffle | `ShuffleError::AllocationFailed` | `"failed to reserve"` |
| pipeline f64↔bytes + range math | `PipelineError::Range` | `"failed to reserve"` / `"overflow"` / `"exceeds usize"` |

Note: the `szip (pure)` backend surfaces `AecError::Data` internally,
but the wrapper in `tensogram-encodings/src/compression/szip_pure.rs`
converts it to `CompressionError::Szip` at the trait boundary, so
callers always see the FFI form.

These errors use the normal `Result<_, TensogramError>` / exception channel.
They do not replace a limit on the size of untrusted input: where the system
grants more memory than it has, a large reservation succeeds and the process
can be stopped for lack of memory when the values are written.

### File Not Found / Permission Denied

`TensogramFile.open()` raises **OSError** (Python), **io\_error** (C++),
or returns `TGM_ERROR_IO` (C) for any file system failure.

### NetCDF Importer — `--split-by=record` on Files Without Unlimited Dim

`tensogram convert-netcdf --split-by record foo.nc` where `foo.nc` has
no unlimited dimension hard-errors with
`NetcdfError::NoUnlimitedDimension { file }` (exit code 1). The error
message includes the path so the caller can identify which file in a
multi-input batch triggered it.

### NetCDF Importer — variables that are not packed

With `--encoding simple_packing` (`encoding="simple_packing"` in Python), only
`float32` and `float64` data variables are packed. A mixed file converts:
coordinate variables are left as they are, and a data variable that cannot be
packed is stored without `simple_packing`, with one warning on standard error
that names it, and the conversion goes on. This covers integer variables,
variables with NaN, fill values or an accepted ±Inf, and variables with
unusable packing attributes. See
[Which variables are packed](convert-netcdf.md#which-variables-are-packed).

±Inf without `--allow-inf` (`allow_inf=True`) still stops the conversion with an
error. A number of bits outside 1 to 64, and any other setting the encoder
refuses, is an error even if no variable would be packed.

### NetCDF Importer — Unknown Codec Name

`--encoding foo`, `--filter bar`, `--compression baz` all hard-error
with `NetcdfError::InvalidData` listing the expected values. The
pre-validation fires inside `apply_pipeline` so the error surfaces
immediately, before any data is read from disk.

### Importers — `szip` and bit widths

szip takes samples of whole bytes, at most 32 bits. With
`--encoding simple_packing`, `--compression szip` takes any `--bits` up to 32
(see [With szip](../encodings/simple-packing.md#with-szip)). `convert-netcdf`
uses the `shuffle` filter by itself for 8-byte variables that are not packed,
such as raw `f64`. Both importers refuse, and write nothing for:

- `--bits` above 32 with `--compression szip`;
- `--filter shuffle` with a `--bits` other than 8, 16, 24 or 32;
- `convert-grib` only: `--compression szip` on unencoded `f64`.

Fix:

- Combine with `--encoding simple_packing --bits N` (N up to 32), or
- Combine with `--filter shuffle` (which makes the element size 8 bits), or
- Use `zstd`, `lz4` or `blosc2`.

### Unknown Hash Algorithm (Forward Compatibility)

The decoder does not read a hash algorithm name. With hash verification
on, it always compares the inline slot of each data object with the
xxh3-64 of the frame body. An unknown algorithm name in an aggregate
`HashFrame` is reported only by the validator, as an
`UnknownHashAlgorithm` warning. On the encode side, an unknown hash name
is rejected with an error.

## No-Panic Guarantee

All Rust library code in `tensogram`, `tensogram-encodings`, and
`tensogram-ffi` is free from `panic!()`, `unwrap()`, `expect()`, `todo!()`,
and `unimplemented!()` in non-test code paths. The library guarantees:

- All fallible operations return `Result<T, TensogramError>`.
- Integer arithmetic uses checked operations (`checked_mul`, `try_from`)
  to prevent overflow and truncation.
- `u64 → usize` conversions use `usize::try_from()` to prevent truncation
  on 32-bit platforms.
- Array indexing is guarded by prior bounds checks.
- **Untrusted sizes derived from the wire format** (the descriptor's
  `num_values × dtype_byte_width`, range-decode lengths, per-codec
  internal size hints, bitmask element counts) are reserved via
  `Vec::try_reserve_exact` on every decode path, so allocation failure
  surfaces as a typed error rather than aborting the process. Size
  arithmetic that could overflow `usize` (`num_values × bits_per_value`,
  `samples × byte_width`) is guarded by `checked_mul` / `u128`
  promotion. See [Malformed Descriptor — Pathological Tensor
  Size](#malformed-descriptor--pathological-tensor-size) for the
  per-codec error variants.
- FFI boundary code returns error codes instead of panicking, and uses
  `unwrap_or_default()` only for `CString::new()` (interior null fallback).
- The scan functions (`scan`, `scan_file`) tolerate truncation of
  `total_length as usize` because the subsequent bounds check catches it.
- The streaming encoder computes each data object frame's length with
  checked arithmetic *before* writing any bytes of the frame, and
  returns `TensogramError::Framing` if it would overflow.
