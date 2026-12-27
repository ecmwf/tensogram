# Compression

Compression is the third stage of the encoding pipeline. It reduces the total byte count of the already-encoded and filtered payload.

## Supported Compressors

| Compressor | Type | Random Access | Notes |
|---|---|---|---|
| `none` | Pass-through | Yes (trivial) | No compression |
| `szip` | Lossless | Yes (RSI blocks) | CCSDS 121.0-B-3 via libaec. Best for integer/packed data; takes samples of at most 32 bits |
| `zstd` | Lossless | No | Zstandard. Excellent ratio/speed tradeoff |
| `lz4` | Lossless | No | Fastest decompression. Good for real-time pipelines |
| `blosc2` | Lossless | Yes (chunks) | Multi-codec meta-compressor with chunk-level access |
| `zfp` | Lossy | Yes (fixed-rate) | Purpose-built for floating-point arrays |
| `sz3` | Lossy | No | Error-bounded lossy compression for scientific data |

## The Compressor Trait

All compressors implement a common interface with three operations:

```rust
pub trait Compressor {
    fn compress(&self, data: &[u8]) -> Result<CompressResult, CompressionError>;
    fn decompress(&self, data: &[u8], expected_size: usize) -> Result<Vec<u8>, CompressionError>;
    fn decompress_range(
        &self,
        data: &[u8],
        block_offsets: &[u64],
        byte_pos: usize,
        byte_size: usize,
    ) -> Result<Vec<u8>, CompressionError>;
}
```

`decompress_range` enables partial decode without decompressing the entire payload. Compressors that don't support it return `CompressionError::RangeNotSupported`.

## Lossless Compressors

### Szip (libaec)

Szip implements CCSDS 121.0-B-3, a lossless compressor designed for scientific data. It works on integer data and exploits the block structure of packed values.

**Random access**: Szip records RSI (Reference Sample Interval) block boundaries during encoding. These offsets are stored in metadata as `szip_block_offsets`, enabling seek-to-block partial decode via `decompress_range`. When using `encode_pre_encoded`, the caller must provide these bit-precise block offsets themselves to enable random access (see [Pre-encoded Payloads](../guide/encode-pre-encoded.md)).

**Exact offsets**: A decode can seek only to an offset that is known to be right. The encoders say so with the bit `SZIP_OFFSETS_EXACT` in the header of the object's frame (WIRE_FORMAT §6.5.7). Without it, as in files written up to 0.24.0, `decode_range` first finds the start of the interval by reading the codes of the stream from its beginning. The values are the same, the read is slower. See [Partial reads of older szip files](../edge-cases.md#partial-reads-of-older-szip-files).

The offsets are needed for partial reads only. Where the array is present, every read, `validate` and `encode_pre_encoded` check that it has one offset for each reference sample interval, that it starts at 0 and increases, and that it stays inside the compressed bytes; otherwise the object is an error. Only `validate`, at the integrity level, also checks that each offset is exactly where its interval starts. An object with nothing to compress (no elements, or `simple_packing` of 0 bits) has an empty payload, and empty or no offsets.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `szip_rsi` | uint | 128 | Reference sample interval, in blocks: 1 to 4096 |
| `szip_block_size` | uint | 16 | Samples per block: 8, 16, 32 or 64; with `AEC_NOT_ENFORCE` (64) in `szip_flags`, any even number from 2 to 64 |
| `szip_flags` | uint | 8 (`AEC_DATA_PREPROCESS`) | AEC encoding flags, as stored. For [some objects the stream needs more](#reading-the-stream-with-libaec) |
| `szip_block_offsets` | array of uint | computed | Bit offsets of RSI block boundaries |

#### Default settings

When you encode values, you can leave out `szip_rsi`, `szip_block_size` and
`szip_flags`, all of them or only some:

```python
import numpy as np
import tensogram

temps = np.linspace(250.0, 300.0, 1000, dtype=np.float32)
desc = {"type": "ntensor", "shape": [1000], "dtype": "float32", "compression": "szip"}
[(stored, decoded)] = tensogram.decode(tensogram.encode({}, [(desc, temps)])).objects

assert np.array_equal(decoded, temps)
assert stored.params["szip_rsi"] == 128
assert stored.params["szip_block_size"] == 16
assert stored.params["szip_flags"] == 8
```

- The buffered, streaming and asynchronous encoders and the file append do
  this, in every language. A value that you give is kept.
- The values used are written into the object's descriptor, so every `szip`
  object holds all three, and readers have no defaults.
- For bytes that are compressed already
  ([Pre-encoded Payloads](../guide/encode-pre-encoded.md)) you must give all
  three, because they say how your bytes were made.
- Reading an object that lacks one of them is an error.
- Releases up to 0.25.0 have no defaults: there you give all three when you
  encode.

> **Floating-point data**: libaec codes integers. An unencoded `float32`,
> `float16` or `bfloat16` object goes to it with the bits of each value read as
> one integer. That is lossless, but how much it gains depends on the data.
> `float64` cannot go this way. To compress better, or to compress `float64`,
> use either:
> - `simple_packing` → `szip` (lossy quantization to integers, then compress)
> - `shuffle` → `szip` (lossless byte rearrangement, then compress as uint8)
>
> Unencoded, unfiltered values of more than one byte are read least significant
> byte first. For `byte_order` `big`, add `AEC_DATA_MSB` (4) to `szip_flags`
> (so 12 instead of 8), or they hardly compress.

#### Reading the stream with libaec

You need this only if you decompress a payload yourself. The stored parameters
are not all that libaec needs: `szip_rsi` and `szip_block_size` are used as they
are, and the rest follows from the object's `encoding`, `filter` and `dtype`.

| `encoding` | `filter` | `bits_per_sample` | `flags` |
|---|---|---|---|
| `none` | `none` | 8, 16 or 32: the bits of one element | `szip_flags` |
| `none` | `shuffle` | 8 | `szip_flags` |
| `simple_packing`, `simple_packing_aligned` | `none` or `shuffle` | `sp_bits_per_value` | `szip_flags`, plus `AEC_DATA_MSB` (4), plus `AEC_DATA_3BYTE` (2) from 17 to 24 bits |

- With only the stored `szip_flags`, a packed object of 9 bits or more gives
  other bytes.
- Each sample comes out in `ceil(bits_per_sample / 8)` bytes.
- The result is what szip was given: the elements in the object's `byte_order`,
  the shuffled bytes, or the packed values, most significant byte first. Then
  undo the filter and the encoding.
- Where the object has `masks`, the stream ends where the first mask starts.
- At 0 bits there is no stream.

#### What szip takes

szip reads every sample from a whole number of bytes, at most four:

| Input to szip | Accepted |
|---|---|
| `simple_packing` | `sp_bits_per_value` of 0 to 32 (see [With szip](simple-packing.md#with-szip)); after the `shuffle` filter, 0, 8, 16, 24 or 32 only |
| Unencoded, unfiltered elements | 1, 2 or 4 bytes each (`int8` to `float32`) |
| Unencoded, unfiltered `float64`, `int64`, `uint64`, complex, `bitmask` | No |
| Any dtype after the `shuffle` filter | Yes (szip sees single bytes) |

Some parameters are refused too:

- `szip_flags` must not contain `AEC_PAD_RSI` (32), because the values would
  come back wrong, nor `AEC_RESTRICTED` (16), which is for samples of up to 4
  bits. A flag libaec does not define, such as 128, has no effect.
- `szip_rsi` is 1 to 4096.
- `szip_block_size` is 8, 16, 32 or 64; with `AEC_NOT_ENFORCE` (64) in
  `szip_flags`, any even number from 2 to 64.
- `simple_packing_aligned`, the name under which the bit counts from 1 to 31
  other than 8, 16 and 24 are stored, takes only `szip_flags` made of 2, 4, 8,
  64 and 128.

Everything else is refused, with an error that says what to use instead: fewer
bits, or `zstd`, `lz4` or `blosc2`.

- `encode`, `encode_pre_encoded`, the streaming encoders and the GRIB and
  NetCDF converters write nothing.
- Decoding such an object returns an error. Its descriptor can still be read.
- `validate` reports it as `unsupported_codec_input` at the metadata level.

> **Files written by versions up to 0.24.0.** Those versions accepted
> `simple_packing` with szip at other bit counts, such as 10 or 12, and stored
> **wrong values** without an error. The values in such files cannot be
> recovered, and reading them is an error. Encode them again from the source.
> (New files at these bit counts are stored as `simple_packing_aligned`, which
> 0.24.0 cannot read.) Files with 8, 16, 24 or 32 bits written through libaec
> (the default on native builds) are correct.
>
> The pure-Rust `szip-pure` writer (WebAssembly, or
> `TENSOGRAM_COMPRESSION_BACKEND=pure`) of those versions also stored wrong
> values for some 32-bit data, both packed and unencoded, which cannot be
> detected from the file. Check such files against their source. Their reader
> could also return wrong values for some single-byte samples written by
> libaec, and for signed 32-bit samples; those files are intact and read
> correctly now.

### Zstd (Zstandard)

General-purpose lossless compression with excellent ratio/speed tradeoff. Widely used and well-optimized.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `zstd_level` | int | 3 | Compression level (1-22). Higher = better ratio, slower |

No random access — `decode_range` is not supported with zstd.

### LZ4

Fastest decompression of any compressor in the library. Slightly lower compression ratio than Zstd, but 3-5x faster to decompress.

No configurable parameters. No random access.

### Blosc2

A meta-compressor that splits data into independently-compressed chunks, then stores them in a frame. Supports multiple internal codecs.

**Random access**: Because each chunk is independent, Blosc2 can decompress only the chunks covering the requested byte range. `decompress_range` works by mapping byte offsets to chunk indices.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `blosc2_codec` | string | `"lz4"` | Internal codec: `blosclz`, `lz4`, `lz4hc`, `zlib`, `zstd` |
| `blosc2_clevel` | int | 5 | Compression level (0-9) |
| `blosc2_typesize` | uint | (auto) | Element byte width for shuffle optimization |

> `blosc2_typesize` is automatically computed from the preceding pipeline stage: dtype byte width for unencoded data, 1 for shuffled bytes, or packed byte width for simple_packing output.

## Lossy Compressors

ZFP and SZ3 work on numbers, not on bytes. They accept **`float64` only**, with
`encoding: "none"` and `filter: "none"`. Anything else would be stored as wrong
values, so it is refused:

- `encode`, `encode_pre_encoded` and the streaming encoders return an encoding
  error and write nothing for that object.
- Decoding a message whose descriptor has such a combination returns an error.
  Its descriptor can still be read.
- `validate` reports it as `unsupported_codec_input` at the metadata level.

For `float32` and other types use `zstd`, `lz4`, `blosc2`, or `szip` after the
`shuffle` filter. To use ZFP or SZ3 on `float32` data, convert it to `float64`
yourself first; the library never converts it for you.

Both codecs read the descriptor's `byte_order`:

- **Encoding**: the input is read as `float64` elements in `byte_order`,
  which must be the order of the bytes you pass in.
- **Decoding**: values come back in the machine's native byte order, or in
  `byte_order` when `native_byte_order` is off. This also holds for
  `decode_range`.
- **Payload**: the compressed stream does not record the input order. The
  same values given as big-endian and as little-endian input produce the same
  payload.

Lossless compressors return the bytes they were given, so byte order does not
change what they store.

### ZFP

Purpose-built compression for floating-point arrays. ZFP compresses data in blocks of 4 elements (1D) and supports three modes:

| Mode | Parameter | Description |
|---|---|---|
| `fixed_rate` | `zfp_rate` (float) | Fixed bits per value. Enables O(1) random access |
| `fixed_precision` | `zfp_precision` (uint) | Fixed number of uncompressed bit planes |
| `fixed_accuracy` | `zfp_tolerance` (float) | Maximum absolute error bound |

**Random access**: In fixed-rate mode, every block compresses to exactly the same number of bits. This means the byte offset of any block is computable from its index, enabling `decompress_range` without stored block offsets.

| Parameter | Type | Description |
|---|---|---|
| `zfp_mode` | string | One of `"fixed_rate"`, `"fixed_precision"`, `"fixed_accuracy"` |
| `zfp_rate` | float | Bits per value (only for `fixed_rate`) |
| `zfp_precision` | uint | Bit planes to keep (only for `fixed_precision`) |
| `zfp_tolerance` | float | Max absolute error (only for `fixed_accuracy`) |

> **Important**: ZFP operates directly on `float64` values. Use `encoding: "none"` and `filter: "none"` — ZFP replaces both encoding and compression.

### SZ3

Error-bounded lossy compression for scientific data. SZ3 uses prediction-based methods (interpolation, Lorenzo, regression) to achieve high compression ratios within strict error bounds.

| Parameter | Type | Description |
|---|---|---|
| `sz3_error_bound_mode` | string | One of `"abs"`, `"rel"`, `"psnr"` |
| `sz3_error_bound` | float | Error bound value (meaning depends on mode) |

Error bound modes:
- **`abs`** — Absolute error: `|original - decompressed| <= bound` for every element
- **`rel`** — Relative error: `|original - decompressed| / value_range <= bound`
- **`psnr`** — Peak signal-to-noise ratio lower bound

No random access — `decode_range` is not supported with SZ3.

Tensogram's binaries contain SZ3, whose licence asks for this acknowledgment:
"This product includes software produced by UChicago Argonne, LLC under Contract
No. DE-AC02-06CH11357 with the Department of Energy."

> **Important**: Like ZFP, SZ3 operates on `float64` values. Use `encoding: "none"` and `filter: "none"`.

## Choosing a Compressor

```mermaid
flowchart TD
    A{"Data type?"}
    A -->|"Integer / packed"| B{"Need random access?"}
    A -->|"float64, lossy OK"| C{"Need random access?"}
    A -->|"Float, lossless"| D{"Speed priority?"}

    B -->|Yes| E["szip"]
    B -->|No| F{"Speed or ratio?"}
    F -->|Speed| G["lz4"]
    F -->|Ratio| H["zstd"]

    C -->|Yes| I["zfp (fixed_rate)"]
    C -->|No| J{"Error bound type?"}
    J -->|"Bits/precision"| K["zfp"]
    J -->|"Absolute/relative"| L["sz3"]

    D -->|"Fastest decompress"| M["lz4"]
    D -->|"Best ratio"| N["blosc2 or zstd"]
    D -->|"Need random access"| O["blosc2"]

    style E fill:#388e3c,stroke:#2e7d32,color:#fff
    style I fill:#388e3c,stroke:#2e7d32,color:#fff
    style O fill:#388e3c,stroke:#2e7d32,color:#fff
```

| Use case | Recommended | Why |
|---|---|---|
| Quantised floats with partial-access support | `simple_packing` (up to 32 bits) + `szip` | RSI-block random access; the method of GRIB 2 CCSDS packing |
| Real-time streaming | `lz4` | Fastest decompression, low latency |
| Archival storage | `zstd` (level 9-15) | Best lossless ratio |
| ML model weights | `blosc2` | Chunk random access, good for large tensors |
| `float64` fields, lossy OK | `zfp` (fixed_rate) | Best lossy ratio with random access |
| Error-bounded science (`float64`) | `sz3` (abs) | Guaranteed error bounds per element |
| Exact integers | `none` or `lz4` | No information loss |

## Invalid Combinations

Some pipeline combinations are rejected at configuration time:

| Combination | Rejected? | Reason |
|---|---|---|
| `szip` + `simple_packing` of more than 32 bits | Yes | szip samples are at most 32 bits |
| `szip` + `shuffle` + `simple_packing` at other than 0, 8, 16, 24 or 32 bits | Yes | szip reads whole bytes |
| `simple_packing_aligned` without `szip`, or with a filter | Yes | It is the layout for szip only |
| `szip` + unencoded 8- or 16-byte elements, or `bitmask`, without `shuffle` | Yes | szip samples are 1 to 4 bytes |
| `zfp`/`sz3` + a dtype other than `float64` | Yes | Both read their input as `float64` values |
| `zfp` + `shuffle` | Yes | ZFP operates on typed floats; shuffle rearranges bytes |
| `zfp` + `simple_packing` | Yes | ZFP IS the encoding for floats |
| `sz3` + `shuffle` | Yes | SZ3 operates on typed data |
| `sz3` + `simple_packing` | Yes | SZ3 IS lossy encoding for floats |
| `shuffle` + `decode_range` | Yes | Byte rearrangement breaks contiguous sample ranges |
| `zstd`/`lz4`/`sz3` + `decode_range` | Yes | Stream compressors don't support partial decode |
