# Pre-Encoded Data API (Advanced)

## When to use this API

The `encode_pre_encoded` API is for **advanced callers** whose data is already
encoded by an external pipeline (e.g., a GPU kernel that emits packed bytes,
or a streaming receiver passing payloads through). It bypasses Tensogram's
internal encoding pipeline and uses the supplied bytes verbatim.

Do NOT use this API for ordinary encoding. Use `encode()` instead.

## ⚠️ The bit-vs-byte trap

> **WARNING**: When using `compression="szip"`, the `szip_block_offsets` parameter
> contains **bit offsets**, not byte offsets. The first offset must be 0 and
> every offset must satisfy `offset < encoded_bytes_len * 8`. This matches
> the libaec/szip wire format. See [cbor-metadata.md](../format/cbor-metadata.md#szip-block-offsets)
> for the format reference.
>
> Getting this wrong is the #1 caller mistake. Tensogram validates the offsets
> structurally (monotonicity, bounds) but cannot detect a byte-instead-of-bit
> mistake until decode_range fails.

## API surface

### Rust
```rust
pub fn encode_pre_encoded(
    metadata: &GlobalMetadata,
    descriptors_and_data: &[(&DataObjectDescriptor, &[u8])],
    options: &EncodeOptions,
) -> Result<Vec<u8>, TensogramError>
```

### Python
```python
import tensogram

msg: bytes = tensogram.encode_pre_encoded(
    global_meta_dict={},
    descriptors_and_data=[(descriptor_dict, raw_bytes)],
    hash="xxh3",
)
```

### C
```c
tgm_error tgm_encode_pre_encoded(
    const char *metadata_json,
    const uint8_t *const *data_ptrs,
    const size_t *data_lens,
    size_t num_objects,
    const char *hash_algo,
    tgm_bytes_t *out
);
```

### C++
```cpp
std::vector<std::uint8_t> tensogram::encode_pre_encoded(
    const std::string& metadata_json,
    const std::vector<std::pair<const std::uint8_t*, std::size_t>>& objects,
    const encode_options& opts = {}
);
```

## Hash semantics

With `EncodeOptions.hashing` on (the default), the library computes the
xxh3-64 hash of each frame body itself, including the pre-encoded bytes, and
stores it in the frame's inline slot. The descriptor has no hash field, so the
caller cannot supply a hash. With `hashing: false`, no hash is stored.

## Provenance semantics

The encoded message is byte-format-indistinguishable from one produced by
`encode()`. The decoder cannot tell which API produced it. The provenance
fields `_reserved_.encoder.name`, `_reserved_.time`, and `_reserved_.uuid`
are populated identically.

## Self-consistency checks

Before encoding, the library validates:
1. Caller has not set `EncodeOptions.emit_preceders` (rejected).
2. Caller has not put `_reserved_` in their metadata (rejected).
3. Each descriptor passes the standard `validate_object` checks.
4. If `compression="szip"` and `szip_block_offsets` is supplied:
   - It's a CBOR Array of u64.
   - First offset is 0.
   - Strictly monotonically increasing.
   - All bit offsets `< bytes_len * 8`.
   - One offset for each reference sample interval.
5. If `szip_block_offsets` is supplied but `compression != "szip"`, rejected.

These are **structural** checks only. The library does NOT trial-decode the
bytes to verify they actually decode correctly.

### Limitation: encoding="none" size check

When `encoding="none"`, the `validate_object` check enforces
`payload_len == shape_product * dtype_byte_width`. This means you cannot pass
compression-only payloads (e.g., zstd-compressed raw bytes) with
`encoding="none"` because the compressed size will not match the expected raw
size. Wrap such payloads in at least `simple_packing` or another encoding.

### szip offsets

`szip_block_offsets` holds the bit position, in the compressed bytes, of each
reference sample interval of `szip_rsi * szip_block_size` values. It is needed
for `decode_range` only. When you give it, it must have one offset for each
interval, start at 0, increase, and stay inside your bytes; otherwise the object
is refused. With `simple_packing` at a bit count from 1 to 31 other than 8, 16
or 24, pack each value into `ceil(bits / 8)` bytes before szip and give the
encoding `simple_packing_aligned` (see
[With szip](../encodings/simple-packing.md#with-szip)). At 0 bits there is
nothing to compress: the encoding stays `simple_packing`, and your bytes and
offsets are empty.

Give all of `szip_rsi`, `szip_block_size` and `szip_flags`: they say how your
bytes were compressed, so the
[default settings](../encodings/compression.md#default-settings) of `encode` do
not apply here. They must be values that szip takes (see
[What szip takes](../encodings/compression.md#what-szip-takes)).

**Say that they are exact.** A position that is not exactly where its interval
starts makes a partial read return wrong values. So the library does not trust
your positions unless you say they are exact, with
`"szip_block_offsets_exact": true` next to them. The library does not store that
parameter: it sets a bit in the header of the object's frame
(`SZIP_OFFSETS_EXACT`). Without it, `decode_range` still returns right values:
it finds the positions in the stream, which is slower.

A decoded descriptor therefore does not carry the parameter. If you copy a
descriptor and its bytes into a new message, say it again when the frame you
read had the bit (the frame walker shows its `flags`).

Give `true` only for positions that are exact. The positions that libaec's
encoder returns (`aec_encode_get_offsets`) are **not** always exact; those its
decoder records (`aec_decode_enable_offsets`) and those of `tensogram-szip` are.

## Worked example: simple_packing + szip with decode_range

```rust
use tensogram::{
    encode_pre_encoded, DataObjectDescriptor, EncodeOptions,
    GlobalMetadata, ByteOrder, Dtype,
};
use std::collections::BTreeMap;
use ciborium::Value;

// Pre-encoded bytes from a GPU kernel + szip block offsets in BITS
let pre_encoded_bytes: Vec<u8> = /* from GPU */;
let szip_offsets_bits: Vec<u64> = vec![0, 8192, 16384, /* ... */];

let mut params: BTreeMap<String, ciborium::Value> = BTreeMap::new();
params.insert("sp_bits_per_value".into(), Value::Integer(24u64.into()));
params.insert("sp_reference_value".into(), Value::Float(0.0));
params.insert("sp_binary_scale_factor".into(), Value::Integer((-10i64).into()));
params.insert("sp_decimal_scale_factor".into(), Value::Integer(0i64.into()));
params.insert("szip_rsi".into(), Value::Integer(128i64.into()));
params.insert("szip_block_size".into(), Value::Integer(16i64.into()));
params.insert("szip_flags".into(), Value::Integer(8i64.into()));
params.insert("szip_block_offsets".into(),
    Value::Array(szip_offsets_bits.into_iter()
        .map(|o| Value::Integer(o.into()))
        .collect()));
// Only if these positions are exactly where the intervals start: then
// `decode_range` seeks to them. Without this line it finds them itself.
params.insert("szip_block_offsets_exact".into(), Value::Bool(true));

let desc = DataObjectDescriptor {
    obj_type: "ntensor".into(),
    ndim: 2,
    shape: vec![1024, 1024],
    strides: vec![1024, 1],
    dtype: Dtype::Float32,
    byte_order: ByteOrder::Big,
    encoding: "simple_packing".into(),
    filter: "none".into(),
    compression: "szip".into(),
    masks: None,
    params,
};

let msg = encode_pre_encoded(
    &GlobalMetadata::default(),
    &[(&desc, &pre_encoded_bytes)],
    &EncodeOptions::default(),
)?;

// decode_range works because szip_block_offsets is present.
```

## How it works

```mermaid
flowchart TD
    subgraph pre["encode_pre_encoded path"]
        A[Caller bytes] --> B[validate_object]
        B --> C[validate_szip_block_offsets]
        C --> D[Recompute hash]
    end

    subgraph normal["encode path"]
        G[Caller bytes] --> H[Run encoding pipeline]
        H --> D
    end

    D --> E[Wrap in CBOR framing]
    E --> F[Wire message]
```

The pre-encoded path skips the pipeline entirely. The wire format is identical.

## Byte order

When using `encoding="none"`, the caller's bytes are stored **verbatim** — the
library does NOT validate or flip byte order on encode. The bytes must be in
the byte order declared in the descriptor's `byte_order` field.

For example, if `byte_order="big"` and `encoding="none"`, the caller must
provide big-endian bytes.

On decode, the library **automatically converts to native byte order** by
default (`native_byte_order=true`). Callers can use `from_ne_bytes()` or
`data_as<T>()` directly without worrying about which byte order was used on
the wire. Set `native_byte_order=false` to get the raw wire-order bytes.

## Streaming API

`StreamingEncoder::write_object_pre_encoded()` is the streaming counterpart of
`encode_pre_encoded()`. It writes a single pre-encoded object to the stream.
It can be interleaved freely with `write_object()` (normal encode) calls.

### Rust
```rust
let mut enc = StreamingEncoder::new(output, &metadata, &options)?;
enc.write_object_pre_encoded(&descriptor, &pre_encoded_bytes)?;
enc.finish()?;
```

### Python
```python
enc = tensogram.StreamingEncoder({})
enc.write_object_pre_encoded(descriptor_dict, raw_bytes)
msg = enc.finish()
```

### C++
```cpp
tensogram::streaming_encoder enc(path, metadata_json);
enc.write_object_pre_encoded(descriptor_json, data_ptr, data_len);
enc.finish();
```

## Error reference

`encode_pre_encoded` can raise the following errors:

| Error condition | Message contains |
|---|---|
| `obj_type` is empty | `"obj_type must not be empty"` |
| `ndim` doesn't match `shape.len()` | `"ndim … does not match shape.len()"` |
| `strides.len()` doesn't match `shape.len()` | `"strides.len() … does not match shape.len()"` |
| `encoding="none"` and data size wrong | `"data_len … does not match expected … bytes"` |
| `emit_preceders=true` in buffered mode | `"emit_preceders is not supported"` |
| Caller set `_reserved_` in metadata | `"_reserved_"` |
| `szip_block_offsets` not starting at 0 | `"first offset must be 0"` |
| `szip_block_offsets` not strictly increasing | `"strictly increasing"` |
| `szip_block_offsets` exceeds bit bound | `"exceeds … bit bound"` |
| `szip_block_offsets` with non-szip compression | `"szip_block_offsets provided but compression"` |
| Unknown encoding string | `"encoding"` |
| Unknown dtype | `"unknown dtype"` |

## Array layout

In every language, the descriptor of a pre-encoded object describes the data
that decoding its bytes gives:

- **Row-major** (C order) for `shape`: the last index varies fastest. Element
  `(i, j)` of shape `[2, 3]` is element `i * 3 + j` of the buffer. Column-major
  data is not noticed: its values end up in the wrong places.
- The bytes, once decoded, are in the descriptor's `byte_order`. The library does
  not convert them.
- `strides` are in **elements**, not bytes: `[3, 1]` for shape `[2, 3]`. The
  library checks only that there is one for each dimension.

## Cross-references

- [Encoding](encoding.md) — the normal `encode()` API
- [Decoding](decoding.md) — `decode_range` requirements for partial reads
- [Compression](../encodings/compression.md) — szip details
- [CBOR metadata](../format/cbor-metadata.md) — wire format reference
