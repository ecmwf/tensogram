# Decoding Data

Tensogram provides four decode functions for different use cases. Choose the one that does the least work for your situation — they are all zero-copy on the metadata path.

## The DecodedObject Type

Before diving in, it helps to know the common return type:

```rust
type DecodedObject = (DataObjectDescriptor, Vec<u8>);
```

A `DecodedObject` is a tuple of the object's descriptor (shape, dtype, encoding info, etc.) and the decoded raw bytes. You will see this pattern throughout the decode API.

## Four Decode Functions

### `decode` — full message

```rust
pub fn decode(
    message: &[u8],
    options: &DecodeOptions,
) -> Result<(GlobalMetadata, Vec<(DataObjectDescriptor, Vec<u8>)>)>
```

Decodes all objects. Returns the global metadata and a vector of `DecodedObject` tuples — one per object, with raw bytes in the logical dtype after de-quantization.

```rust
let (meta, objects) = decode(&message, &DecodeOptions::default())?;

// Each element is (DataObjectDescriptor, Vec<u8>)
let (ref desc, ref data) = objects[0];
println!("shape: {:?}, dtype: {}, bytes: {}", desc.shape, desc.dtype, data.len());
```

### `decode_metadata` — metadata only

```rust
pub fn decode_metadata(message: &[u8]) -> Result<GlobalMetadata>
```

Reads only the metadata frames. It never decodes a payload. Use this for filtering and listing.

```rust
let meta = decode_metadata(&message)?;
println!("base entries: {}", meta.base.len());
```

The result is the same metadata that `decode` returns. A streamed message has a
metadata frame in its header, written before any object, and a complete one in
its footer. The footer one wins, and per-object entries from preceder frames are
included. To find it, `decode_metadata` steps over the data frames without
reading their contents. A message with neither a footer metadata frame nor
preceders is answered from its header alone.

As with `decode`, `base` has one entry per object: missing entries are empty,
and more entries than objects is an error. The number of objects comes from the
header index, or from counting the data frames when there is no header index.

> **Edge case:** If the bytes are only the start of a stream that is still being
> written, you get the header metadata. Its `base` does not list the objects
> yet. A damaged stream of unknown length cannot be told apart from an
> unfinished one, so it gives the same result.

`TensogramFile::decode_metadata` follows the same rules. For a remote file it
reads the header or the footer with range requests instead of downloading the
whole message. The first and last requests have a fixed size (up to 256 KiB), so
they can include some payload bytes. When it reads the footer, it takes the
per-object entries from the footer metadata frame and does not fetch preceder
frames. The Tensogram encoder writes those entries into the footer frame too.

A message with a header index and both a header and a footer metadata frame is
not allowed by the format, and no Tensogram encoder writes it. A remote read
returns its header metadata, while a read of the complete message returns the
footer metadata. Remote reads need the metadata and the index on the same side:
both in the header, or both in the footer.

### `decode_object` — single object by index

```rust
pub fn decode_object(
    message: &[u8],
    index: usize,
    options: &DecodeOptions,
) -> Result<(GlobalMetadata, DataObjectDescriptor, Vec<u8>)>
```

Decodes one object without decoding the others. It still walks the message's frames and reads every descriptor, but only the requested payload goes through the decoding pipeline.

Returns the global metadata, the object's descriptor, and the decoded bytes as a three-element tuple.

```rust
// Decode only the second object (index 1)
let (meta, descriptor, payload) = decode_object(&message, 1, &DecodeOptions::default())?;
println!("shape: {:?}, dtype: {}", descriptor.shape, descriptor.dtype);
```

> **Edge case:** If `index >= num_objects`, returns `TensogramError::Object` with the message `object index N out of range (num_objects=M)`.

### `decode_range` — partial sub-tensor

```rust
pub fn decode_range(
    message: &[u8],
    object_index: usize,
    ranges: &[(u64, u64)],  // (offset, count) in flattened element order
    options: &DecodeOptions,
) -> Result<(DataObjectDescriptor, Vec<Vec<u8>>)>
```

Decodes one or more contiguous slices of elements from an object. Each `(offset, count)` pair in `ranges` selects a span of elements along the flattened dimension; the function returns **one byte vector per range** by default. This split-result design avoids an unnecessary copy when the caller needs the ranges individually (e.g. to feed separate array slices).

#### Rust — split results (default)

```rust
// Two separate ranges from object 0
let (desc, parts) = decode_range(
    &message, 0,
    &[(100, 50), (300, 25)],
    &DecodeOptions::default(),
)?;
assert_eq!(parts.len(), 2);           // one Vec<u8> per range
println!("first  range bytes: {}", parts[0].len());
println!("second range bytes: {}", parts[1].len());
```

#### Rust — joined result

If you prefer a single contiguous buffer, flatten the results:

```rust
let joined: Vec<u8> = parts.into_iter().flatten().collect();
```

#### Python — split results (default, `join=False`)

```python
import tensogram

parts = tensogram.decode_range(buf, object_index=0, ranges=[(100, 50), (300, 25)])
# parts is a list of numpy arrays, one per range
print(len(parts))        # 2
print(parts[0].shape)    # (50,)
```

#### Python — joined result (`join=True`)

```python
arr = tensogram.decode_range(buf, object_index=0, ranges=[(100, 50), (300, 25)], join=True)
# arr is a single flat numpy array with all ranges concatenated
print(arr.shape)          # (75,)
```

> **N-dimensional slicing:** The xarray backend maps N-dimensional slice notation
> (e.g. `ds["temperature"].sel(lat=slice(10, 20), lon=slice(30, 40))`) into the
> `(offset, count)` pairs that `decode_range` expects, so you rarely need to
> compute flattened offsets by hand when working through xarray.

> **Pre-encoded messages:** `szip` objects produced via `encode_pre_encoded` only support `decode_range` if the caller provided the necessary bit-precise `szip_block_offsets` (see [Pre-encoded Payloads](./encode-pre-encoded.md)).

> **Older `szip` files:** a partial read of an object whose frame lacks the bit `SZIP_OFFSETS_EXACT` (written up to 0.24.0, or with offsets given to `encode_pre_encoded` without `szip_block_offsets_exact`), and every `decode_range_from_payload`, which has no frame, reads the codes of the stream from its beginning up to the range. A range in the first reference sample interval is as fast as ever; one at the end of a field takes much longer than with the mark, though still a fraction of a complete decode. Ask for all ranges of one object in one call: the stream is then read once. See [Partial reads of older szip files](../edge-cases.md#partial-reads-of-older-szip-files).

> **Edge case:** `decode_range` works with all encoding+compression combinations that support random access: uncompressed data, `simple_packing` (bit extraction), `szip` (RSI block seeking), `blosc2` (chunk access), and `zfp` (which today decompresses the whole object and then slices it). It returns an error for the `bitmask` dtype, for the `shuffle` filter (byte rearrangement breaks contiguous sample ranges) and for stream compressors (`zstd`, `lz4`, `sz3`) that don't support partial decode.

## DecodeOptions

```rust
pub struct DecodeOptions {
    /// When true (the default), decoded payloads are converted to the
    /// caller's native byte order. Set to false to receive bytes in the
    /// message's declared wire byte order.
    pub native_byte_order: bool,
    /// Which backend to use for szip / zstd when both FFI and pure-Rust
    /// implementations are compiled in.
    pub compression_backend: CompressionBackend,
    /// Thread budget. 0 = sequential (`TENSOGRAM_THREADS` can override).
    pub threads: u32,
    /// Payload size below which threads are not used. None = 64 KiB.
    pub parallel_threshold_bytes: Option<usize>,
    /// When true (the default), write NaN / Inf back at the positions
    /// that the object's masks record.
    pub restore_non_finite: bool,
    /// If true, verify the hash of each data object frame read from.
    pub verify_hash: bool,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        Self {
            native_byte_order: true,
            compression_backend: CompressionBackend::default(),
            threads: 0,
            parallel_threshold_bytes: None,
            restore_non_finite: true,
            verify_hash: false,
        }
    }
}
```

### Native byte order (default)

By default, all decoded data is returned in the caller's **native byte order** — the library handles any necessary byte-swapping automatically. You never need to check `byte_order` or call `.byteswap()`:

```rust
let (_, objects) = decode(&message, &DecodeOptions::default())?;
let floats: Vec<f32> = objects[0].1
    .chunks_exact(4)
    .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
    .collect();
```

In Python, numpy arrays are always directly usable:

```python
_, objects = tensogram.decode(msg)
arr = objects[0][1]   # numpy array — values are correct, no byteswap needed
```

This applies to all decode functions (`decode`, `decode_object`, `decode_range`), all encodings (`none`, `simple_packing`), all compression codecs, and all language bindings (Rust, Python, C, C++).

### Wire byte order (opt-in)

Set `native_byte_order: false` to receive the raw bytes in the message's declared wire byte order. This is useful for zero-copy forwarding or when you need the exact on-wire representation:

```rust
let opts = DecodeOptions { native_byte_order: false, ..Default::default() };
let (_, objects) = decode(&message, &opts)?;
// objects[0].1 is in the descriptor's declared byte_order (e.g. big-endian)
```

### Hash verification

Hash verification is opt-in. Enable it when data integrity is critical:

```rust
let options = DecodeOptions { verify_hash: true, ..Default::default() };
let result = decode(&message, &options);
// Returns Err(TensogramError::HashMismatch { object_index, expected, actual }) if corrupted
```

> **Edge case:** If the object has no hash (i.e. the message was encoded with `hashing: false`), `verify_hash: true` returns `TensogramError::MissingHash { object_index }`.

> **Range reads:** the hash covers the whole payload of an object, so `decode_range` with `verify_hash: true` hashes all of it before it decodes the ranges. A file or remote range read already has the whole frame (remote reads through the index fetch it anyway), so this costs the computation of the hash and no second read or download. `decode_range_from_payload` is given the payload alone and has no hash to compare with.

## Working with the Decoded Bytes

Decoded bytes are in native byte order (with the default `DecodeOptions`). Cast them as native:

```rust
// float32 object → use from_ne_bytes
let floats: Vec<f32> = data
    .chunks_exact(4)
    .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
    .collect();
```

A `simple_packing` object decodes to its `dtype` like any other: **f32** bytes (4 per element) for a `float32` object, **f64** bytes (8 per element) for a `float64` object. The same holds for `decode_object` and `decode_range`:

```rust
// A float64 object packed with simple_packing
let values: Vec<f64> = data
    .chunks_exact(8)
    .map(|c| f64::from_ne_bytes(c.try_into().unwrap()))
    .collect();
```

## Scanning for Messages First

If you're working with a buffer that might contain multiple messages (e.g. a `.tgm` file loaded into memory), scan it first to get message boundaries:

```rust
let offsets = scan(&big_buffer); // Vec<(usize, usize)> = (start, length)

for (start, len) in offsets {
    let msg = &big_buffer[start..start + len];
    let meta = decode_metadata(msg)?;
    println!("base entries: {}", meta.base.len());
}
```

The `scan` function is tolerant of corruption — it skips invalid regions and continues looking for the next valid `TENSOGRM` marker.
