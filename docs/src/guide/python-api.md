# Python API

Tensogram provides native Python bindings via [PyO3](https://pyo3.rs). All tensor data crosses the boundary as NumPy arrays.

## Installation

```bash
# From PyPI (once published)
pip install tensogram

# From source
pip install maturin numpy
cd python/bindings && maturin develop
```

## Quick Start

```python
import numpy as np
import tensogram

# Encode a 2D temperature field
temps = np.random.randn(100, 200).astype(np.float32) + 273.15
meta = {}
desc = {"type": "ntensor", "shape": [100, 200], "dtype": "float32"}

msg = tensogram.encode(meta, [(desc, temps)])

# Decode it back
meta, objects = tensogram.decode(msg)
desc, array = objects[0]
print(array.shape)  # (100, 200)
```

## Encoding

### Basic encoding

`tensogram.encode()` takes metadata, a list of `(descriptor, array)` pairs, and returns wire-format bytes:

```python
msg = tensogram.encode(
    {},
    [({"type": "ntensor", "shape": [3], "dtype": "float32"}, np.array([1, 2, 3], dtype=np.float32))],
    hash="xxh3",  # default; use None to skip hashing
)
```

An array is stored in the order of its shape (C order) whatever its memory
layout, so `a.T`, `np.asfortranarray(a)`, `a[:, ::2]` or `a[::-1]` need no
`np.ascontiguousarray` first; only an array that is not already C-contiguous,
aligned and in native byte order is copied. The same holds for `append` and the
streaming encoders.

**Byte order.** A NumPy array knows its own byte order, and it too does not
matter: the values are stored in the descriptor's `byte_order`, converted if
needed. Without `byte_order` that is the machine's own order, also for an array
such as `>f4`.

`bytes`, `bytearray`, a `memoryview` of bytes and `uint8` or `int8` arrays have
no byte order: they are stored as they are under any dtype, so they must already
be in `byte_order`.

Any other array must hold the values of the dtype, else `encode` raises
`ValueError`. Nothing is converted: an `int32` array under dtype `float32` is an
error. Give `float16` and `bfloat16` values as `uint16`, and complex values as
their parts. Fill masked places and make the array native before you view it:
`np.ma.filled(a, np.nan).astype(np.float16).view(np.uint16)`, or
`np.ravel(np.ma.filled(a, np.nan).astype(np.complex64)).view(np.float32)`, with
`allow_nan=True` if values are masked. Complex, `float16`, `bool` and
`datetime64` arrays are not accepted as they are. See
[Array Types and Dtypes](../edge-cases.md#array-types-and-dtypes).

A `memoryview`, `array.array` or other buffer is taken only if its elements are
plain bytes (format `B`, `b` or `c`). One of multi-byte elements or of `bool` is
refused. Pass multi-byte elements as `np.asarray(data)`, and the bytes of a
`bool` buffer as `bytes(data)`.

**Masked arrays.** What lies below the mask of a `numpy.ma` array is never
stored. With `allow_nan=True` the masked values of float data are stored as NaN.
Any other masked value raises `ValueError`; pass `np.ma.filled(a, value)` with a
value of your choice. An array without a masked value is stored as any other.
See [NumPy masked arrays](nan-inf-handling.md#numpy-masked-arrays).

A `list`, `tuple` or `range` holds numbers, not bytes. It is taken only under
dtype `uint8`. For another dtype make an array first, for example
`np.asarray(data, dtype=np.float32)`, else `encode` raises `ValueError`.

### Descriptor keys

Every object in a message is described by a dict. The three required keys define what the tensor looks like; the optional keys control how it is stored on the wire.

| Key | Required | Default | Description |
|-----|----------|---------|-------------|
| `"type"` | yes | — | Object type, e.g. `"ntensor"` |
| `"shape"` | yes | — | Tensor dimensions, e.g. `[100, 200]` |
| `"dtype"` | yes | — | Data type name (see [Data Types](../format/dtypes.md)) |
| `"strides"` | no | row-major | Element strides; computed automatically if omitted |
| `"byte_order"` | no | native | `"little"` or `"big"`: the order of the stored bytes; defaults to host byte order |
| `"encoding"` | no | `"none"` | Encoding stage — see below |
| `"filter"` | no | `"none"` | Filter stage — see below |
| `"compression"` | no | `"none"` | Compression stage — see below |

Any additional keys (e.g. `"sp_reference_value"`, `"sp_bits_per_value"`) are stored in the descriptor's `.params` dict and passed through to the encoding pipeline.

### The encoding pipeline

Each object passes through a three-stage pipeline before it is stored. You control each stage via descriptor keys:

```
raw bytes → encoding → filter → compression → wire payload
```

**Encoding** transforms the data representation:

| Value | What it does | Use case |
|-------|-------------|----------|
| `"none"` | Pass-through (default) | Exact values, integer data |
| `"simple_packing"` | Quantize floats to packed integers | Bounded-range `float32` or `float64` fields (GRIB-compatible) |

**Filter** rearranges bytes to improve compressibility:

| Value | What it does | Use case |
|-------|-------------|----------|
| `"none"` | Pass-through (default) | Most cases |
| `"shuffle"` | Byte-transpose by element width (requires `"shuffle_element_size"`) | Improves lz4/zstd ratio on typed data |

**Compression** reduces the payload size:

| Value | Random access | Type | Use case |
|-------|--------------|------|----------|
| `"none"` | yes | — | No compression |
| `"zstd"` | no | lossless | General-purpose, best ratio/speed tradeoff |
| `"lz4"` | no | lossless | Fastest decompression |
| `"szip"` | yes (RSI blocks) | lossless | Integer/packed data (CCSDS 121.0-B-3) |
| `"blosc2"` | yes (chunks) | lossless | Large tensors, multi-codec |
| `"zfp"` | yes (fixed-rate) | lossy | `float64` arrays |
| `"sz3"` | no | lossy | Error-bounded `float64` data |

Compression parameters are passed as extra descriptor keys. For example, zstd level:

```python
desc = {
    "type": "ntensor", "shape": [1000], "dtype": "float32",
    "compression": "zstd", "zstd_level": 9,
}
```

For the full list of compressor parameters, see [Compression](../encodings/compression.md).

### Common pipeline combinations

```python
# Lossless, fast decompression
desc = {"type": "ntensor", "shape": shape, "dtype": "float32",
        "compression": "lz4"}

# Lossless, best ratio (shuffle_element_size must match dtype byte width)
desc = {"type": "ntensor", "shape": shape, "dtype": "float32",
        "filter": "shuffle", "shuffle_element_size": 4, "compression": "zstd", "zstd_level": 12}

# Quantise a bounded-range float field to 16-bit packed ints, then compress
# (the same pipeline GRIB 2 uses for simple_packing + CCSDS).
# data is float32 here, and decodes to float32. The encoder computes the
# other parameters from the data.
desc = {"type": "ntensor", "shape": shape, "dtype": "float32",
        "encoding": "simple_packing", "compression": "zstd",
        "sp_bits_per_value": 16}

# To compute them yourself (a flat float32 or float64 array):
params = tensogram.compute_packing_params(data.ravel(), bits_per_value=16, decimal_scale_factor=0)
desc = {"type": "ntensor", "shape": shape, "dtype": "float32",
        "encoding": "simple_packing", "compression": "zstd", **params}

# Lossy float compression with error bound (zfp operates on float64)
desc = {"type": "ntensor", "shape": shape, "dtype": "float64",
        "compression": "zfp", "zfp_mode": "fixed_accuracy", "zfp_tolerance": 0.01}
```

> **Invalid combinations:** Some pipeline combinations are rejected at encode time — e.g. `zfp` + `shuffle` (ZFP operates on typed floats, not byte-shuffled data) or `simple_packing` + `sz3` (both are encoding stages). See [Compression — Invalid Combinations](../encodings/compression.md#invalid-combinations).

### Missing values

Pass `allow_nan=True` (and `allow_inf=True` for ±Inf) and leave the NaN in your
array. A `numpy.ma` array works as well: its masked values are stored as NaN.
`simple_packing` computes its parameters from the other values only.

```python
import numpy as np
import tensogram

# A temperature field with points that have no value.
temperature = (285.0 + 10.0 * np.sin(np.linspace(0.0, 6.0, 10_000))).astype(np.float32)
temperature[::13] = np.nan

desc = {
    "type": "ntensor",
    "shape": [10_000],
    "dtype": "float32",
    "encoding": "simple_packing",
    "sp_bits_per_value": 16,
    "compression": "szip",
}
msg = tensogram.encode({}, [(desc, temperature)], allow_nan=True)

[(stored, decoded)] = tensogram.decode(msg).objects
assert np.array_equal(np.isnan(decoded), np.isnan(temperature))
# The 16 bits cover the 20 K between the smallest and the largest value.
assert stored.params["sp_reference_value"] == np.nanmin(temperature)
np.testing.assert_allclose(decoded, temperature, rtol=0, atol=2**-11)
```

See [NaN / Inf Handling](nan-inf-handling.md) for what is stored.

### Multiple objects per message

A single message can contain multiple tensors, each with its own descriptor:

```python
spectrum = np.random.randn(256).astype(np.float64)
mask = np.array([1, 0, 1, 1, 0], dtype=np.uint8)

msg = tensogram.encode(
    {},
    [
        ({"type": "ntensor", "shape": [256], "dtype": "float64", "compression": "zstd"}, spectrum),
        ({"type": "ntensor", "shape": [5], "dtype": "uint8"}, mask),
    ],
)
```

### Message-level encode options

Two keyword arguments steer the writer rather than a single object's pipeline. Both are accepted by `encode()`, `TensogramFile.append()`, `StreamingEncoder(...)`, and `AsyncStreamingEncoder.create(...)`:

```python
msg = tensogram.encode(
    {},
    [(desc, data)],
    aggregate_hash="both",          # "auto" (default) | "none" | "header" | "footer" | "both"
    compression_backend="pure",     # "auto" (default) | "ffi" | "pure"
)
```

| Argument | What it does |
|-----------|--------------|
| `aggregate_hash` | Where the aggregate hash frame (the redundant list of every per-object digest) is written. `"auto"` resolves to the header when buffering and the footer when streaming; `"none"` omits the frame entirely. Ignored when `hash=None` — there is nothing to aggregate. |
| `compression_backend` | Which implementation to use for `szip` / `zstd` when both a C and a pure-Rust one are compiled in. `"auto"` consults `TENSOGRAM_COMPRESSION_BACKEND`, then the platform default. Purely an implementation choice: the decoded values are identical either way. |

An unknown value for either raises `ValueError`. On a `StreamingEncoder`, `aggregate_hash="header"` / `"both"` also raise `ValueError`: the streaming header is written before any data object exists, so the per-object hashes are not yet known. Use [`frames()`](frame-introspection.md) to see where the frame actually landed.

### Threads

Every function that takes `threads` also takes `parallel_threshold_bytes`: the thread budget is used only for a payload of at least that many bytes. `None` (the default) means 64 KiB and `0` always uses the budget. It changes speed, never results. See [Multi-threaded pipeline](multi-threaded-pipeline.md).

```python
msg = tensogram.encode(meta, [(desc, data)], threads=4, parallel_threshold_bytes=0)
```

### Pre-encoded data

If you already have compressed/packed payloads (e.g. from another system), use `tensogram.encode_pre_encoded()` with the same interface. The library skips the encoding pipeline and writes the bytes as-is:

```python
msg = tensogram.encode_pre_encoded(meta, [(desc, pre_compressed_bytes)])
```

A payload is bytes: `bytes`, `bytearray`, another buffer of plain bytes such as
a `memoryview`, or a one-dimensional `uint8` array. Other NumPy arrays and lists
of numbers are refused.

See [Pre-Encoded Data API](encode-pre-encoded.md) for details.

## Decoding

### Full decode

```python
meta, objects = tensogram.decode(msg)
```

Returns a `Message` namedtuple with `.metadata` and `.objects`. Tuple unpacking works directly.

By default, decoded arrays are in the caller's **native byte order** — the library handles byte-swapping automatically. Pass `native_byte_order=False` to receive the raw wire byte order instead:

```python
meta, objects = tensogram.decode(msg, native_byte_order=False)
```

### Metadata

`meta` is a `Metadata` object:

```python
meta.version     # int — always 3
meta.base        # list[dict] — per-object metadata (one entry per object)
meta.extra       # dict — message-level annotations (_extra_ in CBOR)
meta.reserved    # dict — library internals (_reserved_ in CBOR, read-only)
meta["key"]      # dict-style access (checks base entries, then extra)
```

Integers in metadata and descriptor parameters are exact from -2⁶³ to
2⁶⁴ − 1, NumPy integers included. Encoding an integer outside that range raises
`ValueError`, which names the key and the value. Store such a number as text,
for example `str(value)`. See [Metadata Value Types](../format/metadata-values.md#integer-range).

To read metadata without decoding any payloads:

```python
meta = tensogram.decode_metadata(msg)
```

To read metadata and descriptors (no payload decode):

```python
meta, descriptors = tensogram.decode_descriptors(msg)
for desc in descriptors:
    print(desc.shape, desc.dtype, desc.compression)
```

### Selective decode

Decode a single object without touching the others — O(1) seek via the binary header's offset table:

```python
meta, desc, array = tensogram.decode_object(msg, index=2)
```

Decode a sub-range of elements from one object (for compressors that support random access):

```python
# Elements 100-149 and 300-324 from object 0
parts = tensogram.decode_range(msg, object_index=0, ranges=[(100, 50), (300, 25)])
# parts is a list of numpy arrays, one per range

# Or join into a single contiguous array
joined = tensogram.decode_range(msg, object_index=0, ranges=[(100, 50), (300, 25)], join=True)
# joined is a single flat numpy array of shape (75,)
```

> `decode_range` works with uncompressed data, `simple_packing`, `szip`, `blosc2`, and `zfp` fixed-rate mode. It returns an error for stream compressors (`zstd`, `lz4`, `sz3`) and for the `shuffle` filter. See [Decoding Data](decoding.md) for details.

### Scanning and iteration

To find message boundaries in a buffer without decoding:

```python
offsets = tensogram.scan(buf)  # list of (offset, length) pairs
```

To iterate messages in a multi-message buffer:

```python
for meta, objects in tensogram.iter_messages(buf):
    print(meta.version, len(objects))
```

### Frame introspection

`tensogram.message_header()` and `tensogram.frames()` describe a message's *structure* without decoding a payload or a byte of CBOR. Both take exactly **one** message, so slice a multi-message buffer with `scan()` first:

```python
header = tensogram.message_header(msg)
header.version               # 3
header.total_length          # 0 for a non-back-filled streaming message
header.has_header_index      # True → random-access layout

for frame in tensogram.frames(msg):
    print(frame.frame_type,       # "HeaderMetadata", "NTensorFrame", …
          frame.frame_type_code,  # the numeric wire code
          frame.offset,           # start of the frame within `msg`
          frame.length,           # whole-frame span: header through ENDF
          len(frame.payload),     # content only: header + footer stripped
          frame.has_hash,
          frame.is_data_object)
```

`MessageHeader` also exposes `flags` plus the other seven `has_*` predicates (`has_footer_metadata`, `has_header_hashes`, …). `FrameIter` supports `len()` (frames left to yield) and a readable `repr()`; `Frame.payload` is `bytes`, materialised on access from the buffer the iterator retains, so walking a large message purely for offsets copies nothing. A cut or malformed message raises `ValueError` from `next()` *after* the frames that did parse: a message that ends early, bytes between frames that are not alignment padding, and a frame without its `ENDF` marker are all errors. An unreadable preamble raises from `frames()` itself. See [Frame Introspection](frame-introspection.md) for the full contract and `examples/python/21_frames_and_message_header.py` for a runnable tour.

### Hash verification

```python
meta, objects = tensogram.decode(msg, verify_hash=True)
```

With `verify_hash=True`, the decoder checks the hash of every data object that it decodes:

- `tensogram.HashMismatchError` if the stored hash differs from the data. The exception has `object_index`, `expected` and `actual`.
- `tensogram.MissingHashError` if an object has no hash, for example because the message was encoded with `hash=None`. The exception has `object_index`. The check is never skipped.

Both are subclasses of `tensogram.IntegrityError`. `IntegrityError` derives directly from `Exception`, so `except ValueError` and `except RuntimeError` do not catch it.

```python
try:
    meta, objects = tensogram.decode(msg, verify_hash=True)
except tensogram.IntegrityError as e:
    print(f"object {e.object_index} failed the integrity check: {e}")
```

`decode_object`, `decode_range`, `decode_with_masks`, `objects`, `iter_messages`, `TensogramFile.decode_message`, `file_decode_object`, `file_decode_range` and the two batch methods take `verify_hash` too, on `TensogramFile` and `AsyncTensogramFile` alike. A verified range read checks the whole object first. A file or remote range read has the whole frame already, so this costs only the computation of the hash, with no second download. `decode_range_from_payload` has no hash to check. Indexing and iterating a `TensogramFile` (`f[0]`, `for msg in f`) do not verify hashes.

The `file_decode_*` methods also take `restore_non_finite` (default `True`), like `decode`.

`descriptor.hash` is the stored hash as
`{"type": "xxh3", "value": "<16 hex digits>"}`, or `None` when the message was
written without hashes. Every call that gives a descriptor fills it, from bytes
that it reads anyway. It is what the file says, not a check: for that, use
`verify_hash=True` or `tensogram.validate`.

## File API

### Writing

```python
with tensogram.TensogramFile.create("forecast.tgm") as f:
    for step in range(24):
        data = model.run(step)
        desc = {"type": "ntensor", "shape": list(data.shape), "dtype": "float32",
                "compression": "zstd"}
        f.append({"base": [{"step": step}]}, [(desc, data)])
```

Each `append` encodes one message and writes it to the end of the file. Messages are independent and self-describing.

### Reading

```python
with tensogram.TensogramFile.open("forecast.tgm") as f:
    print(len(f))                    # message count

    meta, objects = f[0]             # index (supports negative indices)
    subset = f[1:10:2]              # slice → list[Message]

    for meta, objects in f:          # iterate all messages
        for desc, array in objects:
            print(desc.shape, array.dtype)

    raw = f.read_message(0)          # raw bytes for forwarding/caching
```

The first access triggers a streaming scan that records message offsets. After that, every read is an O(1) seek.

### Streaming encoder

For building a message one object at a time in memory:

```python
enc = tensogram.StreamingEncoder({}, hash="xxh3")
for desc, data in objects:
    enc.write_object(desc, data)
msg = enc.finish()  # returns complete message as bytes
```

For pre-encoded payloads, use `enc.write_object_pre_encoded(desc, raw_bytes)`.

#### `finish()` vs `finish_backfilled()`

`finish()` produces a streaming-mode message: both the preamble and
postamble carry `total_length = 0`, signalling "unknown length at
write time".  Forward-only readers handle this transparently by
walking the message's `END_MAGIC` trailer, but **backward** readers
cannot O(1)-jump from the postamble to the message start without the
mirrored length.

`finish_backfilled()` seeks back into the in-memory cursor and patches
both length slots with the real message length before returning.  The
produced bytes satisfy the backward-locatability invariant from
wire-format §7 — any reader can read the last 16 bytes of the
postamble, take the mirrored `total_length`, and jump straight to
the message start.  Required for fixtures or workloads that
exercise the bidirectional remote walker (see
[remote-access.md](remote-access.md) → *Bidirectional Scan*).

```python
enc = tensogram.StreamingEncoder({"base": [{"name": "obs"}]})
enc.write_object(desc, payload)
msg = enc.finish_backfilled()  # mirrored total_length in both slots
```

#### Metadata known only at the end

`set_footer_metadata(extra)` records message-level facts that are known
only once the objects are written — which requested parameters had data, a
value range, a final status. They go into the footer metadata frame:

```python
enc = tensogram.StreamingEncoder(
    {"requested_params": ["2t", "10u", "tp"], "status": "provisional"}
)
enc.write_object(desc, payload)                 # "tp" had no data
enc.set_footer_metadata({"status": "complete", "written_params": ["2t", "10u"]})
msg = enc.finish()

tensogram.decode(msg).metadata.extra["status"]     # "complete"
tensogram.decode_metadata(msg).extra["status"]     # "complete"
```

`AsyncStreamingEncoder` has it as a coroutine:
`await enc.set_footer_metadata({...})`. The keys `_reserved_`, `base`,
`_extra_` and `extra` raise `ValueError`. All rules are in
[Metadata known at the end of a stream](../format/wire-format.md#metadata-known-at-the-end-of-a-stream).
See `examples/python/23_footer_metadata.py`.

## Async API

`AsyncTensogramFile` provides the same operations as `TensogramFile` but as
`asyncio` coroutines.  A single handle supports truly concurrent operations
with no per-handle mutex; internal caches are thread-safe.

### Opening and decoding

```python
import asyncio
import tensogram

async def main():
    f = await tensogram.AsyncTensogramFile.open("forecast.tgm")

    meta, objects = await f.decode_message(0)
    result = await f.file_decode_object(0, 0)
    print(result["data"].shape)

asyncio.run(main())
```

For remote files with credentials:

```python
    f = await tensogram.AsyncTensogramFile.open_remote(
        "s3://bucket/data.tgm", {"region": "eu-west-1"}
    )
```

### Concurrent decoding with `asyncio.gather`

Multiple decode calls run concurrently on a single handle:

```python
    results = await asyncio.gather(
        f.file_decode_object(0, 0),
        f.file_decode_object(1, 0),
        f.file_decode_object(2, 0),
    )
```

### Batch decoding from many messages at once

When you need the same data from many messages, for example reading how a
value at one grid point changes over 300 time steps, individual requests
are slow because each one is a separate HTTP round-trip.

`file_decode_range_batch` collects the requested element ranges across
messages and fetches the underlying data in a batched HTTP call.
`file_decode_object_batch` does the same for full frames:

```python
    indices = list(range(300))
    row, col, grid = 100, 200, 528
    offset = row * grid + col

    values = await f.file_decode_range_batch(indices, 0, [(offset, 1)], join=True)

    frames = await f.file_decode_object_batch(indices, 0)
```

For even more speed, split the work into chunks and run them concurrently:

```python
    chunks = [indices[i::16] for i in range(16)]
    batch_results = await asyncio.gather(
        *[f.file_decode_range_batch(chunk, 0, [(offset, 1)], join=True)
          for chunk in chunks]
    )
```

The sync `TensogramFile` also has `file_decode_range_batch` and
`file_decode_object_batch` with the same signatures.  Both batch methods
require a remote backend; calling them on a local file raises `OSError`.

### Layout prefetching

Before running many concurrent decodes on a remote file, prefetch
the internal layout metadata to avoid repeated discovery requests:

```python
    count = await f.message_count()
    await f.prefetch_layouts(list(range(count)))
```

### Async streaming encoder

`AsyncStreamingEncoder` is the `asyncio` form of `StreamingEncoder`, with the
same arguments:

```python
    enc = await tensogram.AsyncStreamingEncoder.create({})
    await enc.write_object(desc, data)
    msg = await enc.finish()  # or finish_backfilled()
```

One encoder holds one message, and its operations run one after another.
`object_count()` and `bytes_written()` raise `RuntimeError` while an
operation holds the encoder.

### Cancellation

Cancelling an `await` stops the wait. It may not stop the operation: one that
is running goes on, and a write that waits for the encoder may still get its
turn and complete, even after Python has cancelled it.

You can rely on this:

- Nothing deadlocks. Later calls on the same encoder or file work.
- The message never holds part of an object.
- A cancelled read on `AsyncTensogramFile` changes nothing. A decode that is
  already running on a worker thread finishes, and its result is dropped.

You cannot know this from the cancelled call:

- **Whether a cancelled write is in the message.** This holds for
  `write_object`, `write_object_pre_encoded` and `write_preceder`. Do not just
  write it again: it could end up there twice. The keys of a
  `write_preceder` that did run are held for the next object. `object_count()` can still change while the
  cancelled write has not ended. If the exact content matters, discard the
  encoder and its output and start again; otherwise read the finished message
  to see what it holds.
- **Whether a cancelled `finish()` or `finish_backfilled()` ran.** Call it
  again. It returns the message, or raises `RuntimeError` if the cancelled
  call had already finished the encoder, and then the message is lost.

### Context manager and iteration

```python
    async with await tensogram.AsyncTensogramFile.open("data.tgm") as f:
        await f.message_count()   # required before async for or len(f)
        async for meta, objects in f:
            print(objects[0][1].shape)
```

Async iteration works on remote files (sync iteration does not).
`await f.message_count()` must be called once before using `async for`
or `len(f)`, to discover the message count without blocking the event loop.

### Other methods

```python
    count = await f.message_count()
    raw = await f.read_message(0)
    all_raw = await f.messages()
    print(f.is_remote(), f.source())
```

> **Note:** `len(f)` requires a prior `await f.message_count()` call. Without
> it, `len(f)` raises `RuntimeError`.

### When to use async vs sync

| Scenario | Recommendation |
|----------|---------------|
| Script, CLI, or notebook | `TensogramFile` (sync) |
| Inside an asyncio event loop | `AsyncTensogramFile` |
| xarray or zarr | Sync (those frameworks are synchronous) |
| Many concurrent remote reads | `asyncio.gather` on one `AsyncTensogramFile` |
| Same data from many messages | `file_decode_range_batch` or `file_decode_object_batch` |

### Shutdown, forked processes and subinterpreters

A program may end while asynchronous calls are still running: it does not wait
for them. No result is delivered once Python has run its exit functions: a call
made then by a finaliser raises `RuntimeError`, and one made by a daemon thread
never ends.

With CPython up to 3.13.7, join your own threads that use tensogram before the
program ends. A daemon thread that is still inside a call, or in an event loop
that runs tensogram futures, can abort the process there. Later versions of
CPython park such a thread instead.

- **Forked processes.** Use the `spawn` or `forkserver` start method of
  `multiprocessing`, or fork before the first asynchronous call. In a child
  forked after the parent had made such a call, the asynchronous functions raise
  `RuntimeError`, and any call of tensogram can hang: a limit of PyO3 with
  `fork`. With free-threaded CPython, a fork made while such a call runs, or has
  just ended, can also crash or hang the child inside `os.fork`, before any of
  its code runs.
- **Subinterpreters.** The asynchronous functions work in the main interpreter
  only. Elsewhere they raise `RuntimeError`.

## Validation

Two functions check whether messages and files are well-formed without consuming the data. See also the [CLI reference](../cli/validate.md).

```python
report = tensogram.validate(msg)
file_report = tensogram.validate_file("data.tgm")
```

### Levels

| Level | Checks | `hash_verified` |
|-------|--------|-----------------|
| `"quick"` | Structure only: magic bytes, frame layout, lengths | always `False` |
| `"default"` | + metadata (CBOR) + integrity (hash verification, decompression) | `True` only if hash succeeds and no errors |
| `"checksum"` | Hash verification only, structural warnings suppressed | `True` only if hash succeeds and no errors |
| `"full"` | + fidelity (full decode, decoded-size check, NaN/Inf scan) | `True` only if hash succeeds and no errors |

```python
# Full validation with canonical CBOR key-order checking
report = tensogram.validate(msg, level="full", check_canonical=True)
```

### Return values

`validate()` returns:

```python
{
    "issues": [
        {
            "code": "hash_mismatch",   # stable snake_case string
            "level": "integrity",      # which validation level found it
            "severity": "error",       # "error" or "warning"
            "description": "...",      # human-readable message
            "object_index": 0,         # optional — which object
            "byte_offset": 1234,       # optional — position in buffer
        }
    ],
    "object_count": 1,
    "hash_verified": False,
}
```

`validate_file()` returns file-level issues plus per-message reports:

```python
{
    "file_issues": [
        {"byte_offset": 100, "length": 19, "description": "trailing bytes after last message"}
    ],
    "messages": [
        {"issues": [], "object_count": 1, "hash_verified": True}
    ],
}
```

### Interpreting results

```python
report = tensogram.validate(msg)
if not report["issues"]:
    print(f"OK — {report['object_count']} objects, hash verified")
else:
    for issue in report["issues"]:
        print(f"[{issue['severity']}] {issue['code']}: {issue['description']}")
```

## GRIB / NetCDF conversion

Three PyO3-bound helpers wrap [`tensogram-grib`](https://github.com/ecmwf/tensogram/tree/main/rust/tensogram-grib)
and [`tensogram-netcdf`](https://github.com/ecmwf/tensogram/tree/main/rust/tensogram-netcdf).
They are always callable — when the Python wheel was built without
the corresponding Cargo feature, each raises `RuntimeError` with a
pointer to rebuild instructions.

You can probe availability at runtime:

```python
import tensogram

if tensogram.__has_grib__:
    msgs = tensogram.convert_grib("forecast.grib2")

if tensogram.__has_netcdf__:
    msgs = tensogram.convert_netcdf("data.nc")
```

### `convert_grib(path, **options) -> list[bytes]`

Convert a GRIB file (as many messages as it contains) to Tensogram
wire format. Returns one `bytes` per output Tensogram message — join
or write sequentially to produce a `.tgm` file.

```python
msgs = tensogram.convert_grib(
    "forecast.grib2",
    grouping="merge_all",      # "merge_all" | "one_to_one"
    preserve_all_keys=False,   # lift every ecCodes namespace into base[i]["grib"]
    encoding="simple_packing", # "none" | "simple_packing"
    bits=16,                   # None -> defaults to 16; ignored for encoding="none"
    filter="none",             # "none" | "shuffle"
    compression="szip",        # "none" | "zstd" | "lz4" | "blosc2" | "szip"
    compression_level=None,    # applies to zstd / blosc2 (None = codec default)
    threads=0,                 # 0 = sequential; honours TENSOGRAM_THREADS env var
    hash="xxh3",               # "xxh3" | None
    allow_nan=False,           # accept NaN, stored in a mask
    allow_inf=False,           # accept ±Inf, stored in a mask
)
with open("forecast.tgm", "wb") as fh:
    for msg in msgs:
        fh.write(msg)
```

**Pipeline defaults and edge cases:**

- `bits=None` with `encoding="simple_packing"` defaults to **16 bits**.
- With `encoding="simple_packing"`, `bits` above 64 raises `ValueError`.
  With `compression="szip"`, `bits` above 32 raises it too. See
  [With szip](../encodings/simple-packing.md#with-szip).
- Unknown `compression` / `encoding` names raise `ValueError` with the
  list of valid choices in the message.
- Unknown `grouping` / `split_by` / `hash` values raise `ValueError`.
- Missing input paths raise `FileNotFoundError`.
- Building the wheel without the `grib` / `netcdf` feature causes the
  corresponding function to raise `RuntimeError` at call time with
  rebuild instructions.

**NaN and Inf.** `convert_grib`, `convert_grib_buffer` and `convert_netcdf`
take `allow_nan` and `allow_inf` (both `False` by default), like the command
line's `--allow-nan` and `--allow-inf`: the positions are stored in a mask that
`decode` restores.

- `convert_grib` / `convert_grib_buffer`: NaN raises `ValueError` unless
  `allow_nan=True`, ±Inf unless `allow_inf=True`. With
  `encoding="simple_packing"` a field with NaN or ±Inf raises `ValueError`
  whatever the flags say.
- `convert_netcdf`: NaN is always accepted, so `allow_nan` changes nothing.
  ±Inf raises `ValueError` unless `allow_inf=True`.

See [NaN / Inf Handling](nan-inf-handling.md#grib-and-netcdf-conversion).

Requires `libeccodes` at the OS level **and** the wheel built with
`--features grib` (`maturin develop --features grib`). Official PyPI
wheels do not currently include the `grib` feature — see
[Jupyter Notebook Walk-through](jupyter-notebooks.md#os-level-dependencies).

### `convert_grib_buffer(buf, **options) -> list[bytes]`

In-memory variant of `convert_grib`. Accepts any Python bytes-like
object (`bytes`, `bytearray`, `memoryview`, `numpy.uint8[:]`).
Useful when the GRIB bytes come from a byte-range HTTP fetch, a
cache, or any other in-memory source — no filesystem staging needed.

```python
import requests

# Byte-range download of a single GRIB message from data.ecmwf.int.
resp = requests.get(
    "https://data.ecmwf.int/forecasts/.../...grib2",
    headers={"Range": "bytes=74573515-75234113"},
)
msgs = tensogram.convert_grib_buffer(
    resp.content,
    encoding="simple_packing",
    bits=16,
    compression="szip",
)
```

`convert_grib` and `convert_grib_buffer` produce bit-identical
**decoded** payloads for the same input. The encoded bytes may
differ — each call stamps a fresh timestamp and UUID into
`_reserved_`.

### `convert_netcdf(path, **options) -> list[bytes]`

Convert a NetCDF-3 or NetCDF-4 file to Tensogram. Packed variables
(`scale_factor` / `add_offset`) are automatically unpacked to
float64 (with `split_by="record"`, not those that use the unlimited
dimension). `tensogram.to_netcdf(messages, path)` writes the messages back to
a NetCDF file; see
[Converting back to NetCDF](convert-netcdf.md#converting-back-to-netcdf).

```python
msgs = tensogram.convert_netcdf(
    "data.nc",
    split_by="file",           # "file" | "variable" | "record"
    cf=False,                  # lift 16 CF attributes into base[i]["cf"]
    encoding="none",
    bits=None,
    filter="none",
    compression="zstd",
    compression_level=3,
    threads=0,
    hash="xxh3",
    allow_nan=False,           # no effect here: NaN is always accepted
    allow_inf=False,
)
```

**`simple_packing`.** `float32` and `float64` data variables are packed, and a
`float32` variable decodes to `float32`. Coordinate variables are never packed.
A data variable that cannot be packed (an integer variable, or one with missing
values, NaN or an accepted ±Inf) is stored without `simple_packing`, with one
warning on standard error per variable, and the conversion goes on. See
[Which variables are packed](convert-netcdf.md#which-variables-are-packed).

Requires `libnetcdf` + `libhdf5` at the OS level and the wheel built
with `--features netcdf`.

## Error Handling

| Exception | When |
|-----------|------|
| `FileNotFoundError` | `convert_grib(path)` / `convert_netcdf(path)` called with a non-existent path (subclass of `OSError`). |
| `OSError` | Other file I/O failures (permission denied, disk error, etc.). |
| `ValueError` | Invalid parameters; unknown dtype; NaN or Inf in input without `allow_nan` / `allow_inf`, or in a conversion that is asked for simple packing; `simple_packing` of a dtype other than `float32` / `float64`; unknown validation level; invalid `grouping` / `split_by` / `hash`; unknown codec / bit width in the conversion pipeline; empty/non-GRIB input buffer; `split_by="record"` on a NetCDF without an unlimited dimension. |
| `tensogram.HashMismatchError` | With `verify_hash=True`: a stored hash differs from the data. Subclass of `tensogram.IntegrityError`, which derives from `Exception`. |
| `tensogram.MissingHashError` | With `verify_hash=True`: an object has no hash. Subclass of `tensogram.IntegrityError`. |
| `RuntimeError` | Calling `convert_grib` / `convert_grib_buffer` / `convert_netcdf` on a wheel built without the feature; internal ecCodes / libnetcdf C-library failures that cannot be classified as caller-input errors. |
| `KeyError` | Missing metadata key via `meta["key"]`. |

## Supported dtypes

| Category | Types |
|----------|-------|
| Floating point | `float16`, `bfloat16`, `float32`, `float64` |
| Complex | `complex64`, `complex128` |
| Signed integer | `int8`, `int16`, `int32`, `int64` |
| Unsigned integer | `uint8`, `uint16`, `uint32`, `uint64` |
| Special | `bitmask` |

`bfloat16` is returned as `ml_dtypes.bfloat16` when `ml_dtypes` is installed; otherwise it falls back to `np.uint16`.

See [Data Types](../format/dtypes.md) for byte widths and wire-format details.

## Examples

See `examples/python/` for complete working examples:

| Example | Topic |
|---------|-------|
| `01_encode_decode.py` | Basic round-trip |
| `02_mars_metadata.py` | Per-object metadata (ECMWF MARS vocabulary example) |
| `02b_generic_metadata.py` | Per-object metadata using a generic application namespace |
| `03_simple_packing.py` | Simple-packing encoding |
| `04_multi_object.py` | Multi-object messages, selective decode |
| `05_file_api.py` | Multi-message `.tgm` files |
| `06_hash_and_errors.py` | Hash verification and error handling |
| `07_iterators.py` | File iteration, indexing, slicing |
| `08_xarray_integration.py` | Opening `.tgm` as xarray Datasets |
| `08_zarr_backend.py` | Reading/writing through Zarr v3 |
| `09_dask_distributed.py` | Dask distributed computing over 4-D tensors |
| `09_streaming_consumer.py` | Streaming consumer pattern |
| `11_encode_pre_encoded.py` | Pre-encoded data API |
| `12_convert_netcdf.py` | NetCDF → Tensogram import via the Python API |
| `13_validate.py` | Message and file validation |
| `15_async_operations.py` | Async open, decode, and `asyncio.gather` |
| `17_convert_grib.py` | GRIB → Tensogram import (file + in-memory buffer) |

For **narrative** walk-throughs with plots and explanations, see also
`examples/jupyter/*.ipynb` — five journey notebooks covering
quickstart/MARS, encoding pipeline fidelity, GRIB conversion, NetCDF
conversion with xarray, and validation with multi-threaded encoding.
