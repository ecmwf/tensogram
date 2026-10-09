# Encoding Data

This page covers the `encode()` function and `EncodeOptions` in detail.

## Function Signature

```rust
pub fn encode(
    global_metadata: &GlobalMetadata,
    descriptors: &[(&DataObjectDescriptor, &[u8])],
    options: &EncodeOptions,
) -> Result<Vec<u8>>
```

- `global_metadata` — reference to message-level metadata (`base` entries, `_extra_` fields)
- `descriptors` — a slice of `(descriptor, data)` pairs, one per object
- `options` — controls hashing, the compression backend, threading, NaN / Inf handling and the aggregate hash frame

Returns a complete, self-contained message as a `Vec<u8>`.

## EncodeOptions

```rust
pub struct EncodeOptions {
    /// Compute an xxh3-64 hash of every frame body.
    pub hashing: bool,
    /// Which backend to use for szip / zstd when both FFI and pure-Rust
    /// implementations are compiled in.
    pub compression_backend: CompressionBackend,
    /// Thread budget. 0 = sequential (`TENSOGRAM_THREADS` can override).
    pub threads: u32,
    /// Payload size below which threads are not used. None = 64 KiB.
    pub parallel_threshold_bytes: Option<usize>,
    /// Accept NaN: store 0.0 and record the positions in a mask.
    pub allow_nan: bool,
    /// The same for +Inf and -Inf.
    pub allow_inf: bool,
    /// Compression method of each mask.
    pub nan_mask_method: MaskMethod,
    pub pos_inf_mask_method: MaskMethod,
    pub neg_inf_mask_method: MaskMethod,
    /// Masks of at most this many bytes are stored uncompressed.
    pub small_mask_threshold_bytes: usize,
    /// Where to put the frame that lists all object hashes.
    pub aggregate_hash: AggregateHashPolicy,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            hashing: true,
            compression_backend: CompressionBackend::default(),
            threads: 0,
            parallel_threshold_bytes: None,
            allow_nan: false,
            allow_inf: false,
            nan_mask_method: MaskMethod::default(), // Roaring
            pos_inf_mask_method: MaskMethod::default(),
            neg_inf_mask_method: MaskMethod::default(),
            small_mask_threshold_bytes: 128,
            aggregate_hash: AggregateHashPolicy::Auto, // header frame for encode()
        }
    }
}
```

The default hashes every frame with xxh3-64. Set `hashing: false` to skip hashing:

```rust
let options = EncodeOptions {
    hashing: false,
    ..Default::default()
};
```

See [NaN / Inf Handling](nan-inf-handling.md) and [Multi-threaded Pipeline](multi-threaded-pipeline.md) for the related options.

## What Encode Does

For each object:

1. **Validate** — checks that the descriptor is consistent (`ndim`, `shape`, `strides`) and, for `encoding: "none"`, that the data length matches it
2. **Check for NaN / Inf** — an error by default; with `allow_nan` / `allow_inf`, they are replaced by zero and recorded in masks
3. **Run the encoding pipeline** — applies encoding, filter, compression from the object's `DataObjectDescriptor`

Then, for the whole message:

4. **Complete the metadata** — adds the provenance in `_reserved_` and `_reserved_.tensor` in each `base` entry
5. **Frame** — serializes the metadata and descriptors to canonical CBOR and assembles preamble, header frames (metadata/index/hash), data object frames, optional footer hash frame, and postamble. With `hashing`, each frame's hash goes in its frame footer, not in the descriptor

## Encoding with Simple Packing

`simple_packing` takes `float32` and `float64` objects. A `float32` object is packed with the same integers and parameters as the same values in `float64`, and decodes to `float32`.

To use simple_packing, set `sp_bits_per_value` in the `DataObjectDescriptor`. If `sp_reference_value` and `sp_binary_scale_factor` are both absent, `encode()` computes them from the data, leaving out the NaN and Inf that `allow_nan` / `allow_inf` let through (see [Missing values](nan-inf-handling.md#missing-values-and-simple_packing)). To set them yourself (for example, to use one reference value for many objects), compute them first:

```rust
use tensogram_encodings::simple_packing;
use ciborium::Value;

// The values of a float64 object. For float32 data, keep them as f32, set
// dtype Float32 below and call compute_params_f32: the parameters are the same.
// source_data might be a temperature grid, pressure field, intensity
// image, or any other bounded-range scalar field.
let values: Vec<f64> = source_data.iter().map(|&x| x as f64).collect();

// Compute quantization parameters for 16 bits per value
let params = simple_packing::compute_params(&values, 16, 0)?;

// Put the parameters into the descriptor
let mut packing_params = BTreeMap::new();
packing_params.insert("sp_reference_value".into(),
    Value::Float(params.reference_value));
packing_params.insert("sp_binary_scale_factor".into(),
    Value::Integer((params.binary_scale_factor as i64).into()));
packing_params.insert("sp_decimal_scale_factor".into(),
    Value::Integer((params.decimal_scale_factor as i64).into()));
packing_params.insert("sp_bits_per_value".into(),
    Value::Integer((params.bits_per_value as i64).into()));

let desc = DataObjectDescriptor {
    obj_type: "ntensor".to_string(),
    ndim: 2,
    shape: vec![100, 200],
    strides: vec![200, 1],
    dtype: Dtype::Float64,
    byte_order: ByteOrder::native(), // matches to_ne_bytes below
    encoding: "simple_packing".to_string(),
    filter: "none".to_string(),
    compression: "none".to_string(),
    masks: None,
    params: packing_params,
};
```

Then encode as normal, passing the original raw bytes (as f64 bytes):

```rust
let raw: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();

let global = GlobalMetadata::default();
let message = encode(&global, &[(&desc, &raw)], &EncodeOptions::default())?;
```

The encoder applies simple_packing internally. The payload stored in the message is the packed bits, not the original f64 bytes.

## Encoding Multiple Objects

Pass multiple `(descriptor, data)` pairs:

```rust
let global = GlobalMetadata::default();

let message = encode(
    &global,
    &[(&spectrum_desc, &spectrum_data), (&mask_desc, &land_mask_data)],
    &EncodeOptions::default(),
)?;
```

Each descriptor independently specifies its own encoding, compression, dtype, and byte order. Objects are stored in the order you pass them.

## Progressive Encoding and Late Metadata

`StreamingEncoder` writes frames to any `io::Write` sink as they are
produced, rather than buffering a whole message (see
`examples/rust/src/bin/11_streaming.rs`). Because the header metadata
frame is written before any object exists, the encoder also writes a
footer metadata frame at finish time — and that frame supersedes the
header on decode.

`set_footer_metadata` uses that frame to carry message-level facts a
producer only learns while encoding: which requested parameters
actually had data, an observed value range, a final status.

```rust
use std::collections::BTreeMap;
use ciborium::Value;
use tensogram::streaming::StreamingEncoder;

let header = GlobalMetadata {
    extra: BTreeMap::from([(
        "status".to_string(),
        Value::Text("provisional".to_string()),
    )]),
    ..Default::default()
};
let mut enc = StreamingEncoder::new(Vec::new(), &header, &EncodeOptions::default())?;
enc.write_object(&desc, &raw)?;
enc.set_footer_metadata(BTreeMap::from([(
    "status".to_string(),
    Value::Text("complete".to_string()),
)]));
let message = enc.finish()?;
```

- Keys land in the footer frame's `_extra_` map and override
  same-named header keys, so the header can hold a provisional value
  and the footer the final one.
- Callable at any point before any finish method
  (`finish`, `finish_with_backfill`, `finish_and_reset`,
  `finish_and_reset_with_backfill`); repeated calls accumulate, with a
  repeated key taking the value from the later call.
- The pending map is per-message: a reset clears it.
- `AsyncStreamingEncoder` has the identical method.

A reader that parses only the header frame — `decode_metadata`, or a
forward scan that never reaches the footer — keeps seeing the header
values. See [wire-format.md](../format/wire-format.md) → *Header and
Footer Metadata Frames* for the full merge rule, and
`examples/rust/src/bin/19_footer_metadata.rs` for a runnable producer.

## Error Conditions

| Error | Cause |
|---|---|
| `Encoding` | NaN or Inf in float or complex data, unless `allow_nan` / `allow_inf` is set |
| `Encoding` | simple_packing on a dtype other than `float32` or `float64` |
| `Encoding` | simple_packing parameters that no reader accepts (see [Limits of the parameters](../encodings/simple-packing.md#limits-of-the-parameters)), or a `float32` value that would read back as infinity |
| `Encoding` | `sp_bits_per_value` above 64 (above `u32::MAX` it is a `Metadata` error) |
| `Encoding` | A combination szip cannot take, such as simple_packing of more than 32 bits, or of 12 bits after the shuffle filter (see [What szip takes](../encodings/compression.md#what-szip-takes)) |
| `Encoding` | Unknown encoding, filter or compression (or one not built in), or a compressor failure |
| `Metadata` | Descriptor inconsistent with itself or with the data length |
| `Metadata` | A required parameter is missing or has the wrong type |
| `Metadata` | `_reserved_` set by the caller, or more `base` entries than objects |
| `Metadata` | CBOR serialization failed |
