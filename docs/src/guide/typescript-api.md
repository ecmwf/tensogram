# TypeScript API

Tensogram ships `@ecmwf.int/tensogram`, a TypeScript package that wraps the
WebAssembly build with typed, idiomatic helpers. Use it in any modern
browser or Node ≥ 20.

The package exposes typed encode / decode / scan, dtype-aware payload
views, metadata helpers, progressive streaming decode, the
`TensogramFile` file / URL helper, the `validate` wrapper,
`encodePreEncoded`, and first-class `float16` / `bfloat16` /
`complex*` view classes.

## Installation

The package is not yet published to npm. Build it locally:

```bash
# First, build the WebAssembly blob from the Rust source
cd typescript
npm install
npm run build:wasm   # runs wasm-pack build -t web -d typescript/wasm
npm run build        # runs wasm-pack + tsc
```

Or use the top-level `Makefile`:

```bash
make ts-build        # build WASM + tsc
make ts-test         # vitest
make ts-typecheck    # strict tsc --noEmit on src + tests
```

## Quick start

```ts
import {
  init, encode, decode,
  type DataObjectDescriptor,
  type GlobalMetadata,
} from '@ecmwf.int/tensogram';

// One-time WASM initialisation (idempotent)
await init();

// ── Encode ────────────────────────────────────────────────────────────
const temps = new Float32Array(100 * 200);
for (let i = 0; i < temps.length; i++) temps[i] = 273.15 + i / 100;

const meta: GlobalMetadata = { version: 3 };
const descriptor: DataObjectDescriptor = {
  type: 'ntensor',
  ndim: 2,
  shape: [100, 200],
  strides: [200, 1],
  dtype: 'float32',
  byte_order: 'little',
  encoding: 'none',
  filter: 'none',
  compression: 'none',
};

const msg: Uint8Array = encode(meta, [{ descriptor, data: temps }]);

// ── Decode ────────────────────────────────────────────────────────────
const { metadata, objects } = decode(msg);
const arr = objects[0].data();  // Float32Array (inferred from dtype)
console.log(arr.length);        // 20000
```

## Array layout

The data of an object is one flat buffer, and the descriptor says how to read
it:

- **Row-major** (C order) for `shape`: the last index varies fastest. Element
  `(i, j)` of shape `[2, 3]` is element `i * 3 + j` of the buffer. Column-major
  data is not noticed: its values end up in the wrong places.
- The bytes are in the descriptor's `byte_order`. A typed array is converted to
  it; raw bytes (`Uint8Array`, `DataView`) must already be in it.
- `strides` are in **elements**, not bytes: `[3, 1]` for shape `[2, 3]`. The
  library checks only that there is one for each dimension.

## API surface

### `init(opts?)`

Loads and instantiates the WASM blob. Must be awaited before any
other function is called. Safe to call multiple times — subsequent
calls reuse the same instance.

```ts
await init();                                              // defaults
await init({ wasmInput: new URL('...', import.meta.url) });  // custom location
```

### `encode(metadata, objects, opts?)`

| Parameter | Type | Description |
|-----------|------|-------------|
| `metadata` | `GlobalMetadata` | Free-form metadata; only `base`, `_reserved_`, `_extra_` are library-interpreted. An empty `{}` is valid. The wire-format version lives in the preamble — see [`WIRE_VERSION`](#wire_version). |
| `objects` | `Array<{ descriptor, data }>` | Each `data` is a `TypedArray` or `Uint8Array` |
| `opts.hash` | `'xxh3' \| false` | Hash algorithm. Default `'xxh3'`. Pass `false` to disable. |
| `opts.aggregateHash` | `AggregateHashPolicy` | Where the aggregate hash frame goes: `'auto'` (default; this buffered encoder writes a `HeaderHash` frame), `'none'`, `'header'`, `'footer'`, `'both'`. Ignored when `hash: false`. |
| `opts.compressionBackend` | `CompressionBackend` | `'auto'` (default), `'ffi'`, `'pure'`. **No-op on WASM** — see below. |

Returns: `Uint8Array` containing the complete wire-format message.

**Array types.** A typed array must hold the values of the dtype, else an
`InvalidArgumentError` is thrown. Nothing is converted: an `Int32Array` under
dtype `float32` is an error. Give `bfloat16` values as their bits in a
`Uint16Array`, `float16` values as that or as a `Float16Array`, and complex
values as their parts in a `Float32Array` or `Float64Array`. A `Uint8Array`,
`Int8Array`, `Uint8ClampedArray` or `DataView` is raw bytes and fits any dtype.
See [Array Types and Dtypes](../edge-cases.md#array-types-and-dtypes).

**Dimensions.** `shape` and `strides` take whole numbers from 0 to
`Number.MAX_SAFE_INTEGER`. A `bigint`, a negative number or a fraction is an
`InvalidArgumentError`. `ndim` must be the length of `shape`.

**Byte order.** A typed array of multi-byte elements is in the host's order. It
is stored in the descriptor's `byte_order`, converted if needed. Raw bytes are
stored as they are, so they must already be in that order.
`StreamingEncoder#writeObject` and `TensogramFile#append` do the same.

`aggregateHash` decides where the redundant list of per-object digests is
written; the per-frame inline hash slots stay authoritative either way.
Use [`frames()`](#framesbuf) to observe the resulting placement.

`compressionBackend` is accepted and validated (an unrecognised name
throws `InvalidArgumentError`) but never changes behaviour here: this
bundle is compiled with the pure-Rust codecs only, because there is no C
library to link against in a browser or in Node's WASM sandbox. The knob
exists for source symmetry with the Rust, Python, and C bindings — code
written against one binding reads the same against another. The same
accepted asymmetry applies to the core's `threads` knob, which the
single-threaded WASM build does not expose at all.

Both options are also accepted by `TensogramFile#append`. A
`StreamingEncoder` takes `aggregateHash` only, and only `'auto'` (a
`FooterHash` frame), `'footer'` or `'none'`: its header is written before
any object, so `'header'` and `'both'` throw `EncodingError`.
`encodePreEncoded` takes neither.

**One thread.** The WASM build runs on one thread, so there are no
`threads` or `parallelThresholdBytes` options.

### `decode(buf, opts?)`

| Parameter | Type | Description |
|-----------|------|-------------|
| `buf` | `Uint8Array` | Raw message bytes |
| `opts.verifyHash` | `boolean` | Default `false`. If `true`, throws `HashMismatchError` when a stored hash differs from the data, and `MissingHashError` when an object has no hash. |
| `opts.nativeByteOrder` | `boolean` | Default `true`: payloads are converted to the host's byte order. `false` leaves them in the order the descriptor declares. |
| `opts.restoreNonFinite` | `boolean` | Default `true`: NaN / ±Inf recorded in a mask are written back. See [NaN / Inf handling](nan-inf-handling.md). |

Returns: `{ metadata: GlobalMetadata, objects: DecodedObject[], close() }`.

### `decodeMetadata(buf)`

Returns only the metadata; does not touch any payload bytes.

### `decodeObject(buf, index, opts?)`

O(1) seek to object `index`, decoding only that object.

### `scan(buf)`

Returns `Array<{ offset: number; length: number }>` for each
Tensogram message found in a (potentially multi-message) buffer.
Garbage between messages is silently skipped.

`scanWithOptions(buf, opts?)` takes two options. `bidirectional`
(default `true`) also walks from the end of the buffer; `false` walks
forward only. `maxMessageSize` (default 4 GiB) is the largest length the
backward walker believes; it is a non-negative safe integer, anything
else throws `InvalidArgumentError`.

### `frames(buf)`

Returns `Frame[]` — one entry per frame of **one** message, in wire
order, without decoding any payload or CBOR. The preamble and postamble
are not frames and never appear.

```ts
for (const f of frames(msg)) {
  f.frameType;      // 'HeaderMetadata' | 'HeaderIndex' | … | 'NTensorFrame'
  f.frameTypeCode;  // the numeric wire code (1–3, 5–9)
  f.version;
  f.flags;          // bit 1 is HASH_PRESENT, surfaced as f.hasHash;
                    // FRAME_FLAG_SZIP_OFFSETS_EXACT on a data object frame
  f.offset;         // start of the frame, relative to `buf`
  f.length;         // whole-frame span: frame header through `ENDF`
  f.payload;        // content only: frame header + footer stripped
  f.hasHash;
}
```

The array is materialised eagerly — a message holds only a handful of
frames, and the underlying WASM call already builds the whole walk, so a
lazy generator would promise a laziness this binding cannot deliver. The
consequence is that a cut or malformed message **throws** `FramingError`
rather than returning a short array: a message that ends early, bytes
between frames that are not alignment padding, and a frame without its
`ENDF` marker are all errors. Each `payload` is a copy on the JS heap
(never a view into WASM linear memory), so it stays valid across later
WASM calls and can be mutated freely.

For a multi-message buffer, slice with `scan()` first — frame offsets are
relative to the message you pass in:

```ts
for (const { offset, length } of scan(fileBytes)) {
  const chain = frames(fileBytes.subarray(offset, offset + length));
}
```

### `messageHeader(buf)`

Returns the `MessageHeader` of **one** message: `version`,
`totalLength`, and eight `has*` predicates (`hasHeaderMetadata`,
`hasFooterMetadata`, `hasHeaderIndex`, `hasFooterIndex`,
`hasHeaderHashes`, `hasFooterHashes`, `hasPrecederMetadata`,
`hasHashesPresent`). It parses 24 bytes and walks nothing, so it is the
cheapest way to tell a random-access message (metadata / index / hashes
in the *header*) from a streaming one (in the *footer*).

The predicates are exact for a message produced by `encode()`. For one
produced by `StreamingEncoder` only `frame present ⇒ flag set` holds in
general (`hasPrecederMetadata` is exact), and `totalLength` may stay
`0` — see [Frame Introspection](frame-introspection.md) for the full
contract and `examples/typescript/21_frame_walker.ts` for a runnable
tour.

### Large integers

An integer in metadata or in a descriptor parameter (such as your own keys) is
a `number` while it is within `±Number.MAX_SAFE_INTEGER` (2<sup>53</sup> − 1),
and a `bigint` with the exact value beyond that. The same key can therefore
have either type in different messages. `getMetaInt` returns
`number | bigint | undefined`. It returns `undefined` when the key is
missing (a `_reserved_` path counts as missing) or when the value is not an
integer: a string, boolean, `null`, array, map, or a number with a
fractional part, `NaN` or `±Infinity`.

The descriptor fields `ndim`, `shape` and `strides` are always `number`. An
empty tensor can have a dimension beyond 2<sup>53</sup> − 1; reading its
descriptor (with `decode`, `decodeObject`, `decodeRange`, `decodeStream` or
`TensogramFile`) throws a `MetadataError` that names the field and the value.
`decodeMetadata` still reads the message, with the dimension as a `bigint` in
`base[i]._reserved_.tensor.shape`.

```ts
const id = 2n ** 63n + 1n;
const msg = encode({ run_id: id }, []);
decodeMetadata(msg)._extra_?.run_id === id;   // true
```

- To write such an integer, pass a `bigint`. A `number` that large has
  already been rounded by JavaScript and is written as a float.
- Metadata integers go from -2<sup>63</sup> to 2<sup>64</sup> − 1. A `bigint`
  outside this range throws a `MetadataError` that names the key, such as
  `base[0].mars.id`.
- `JSON.stringify` throws on a `bigint`. Pass it a replacer:

  ```ts
  JSON.stringify(meta, (_, v) => (typeof v === 'bigint' ? v.toString() : v));
  ```

### `DecodedObject` / `DecodedFrame`

```ts
interface DecodedObject {
  readonly descriptor: DataObjectDescriptor;
  /** Copy into the JS heap.  Safe across WASM memory growth. */
  data(): TypedArray;
  /** Zero-copy view.  Invalidated if WASM memory grows. */
  dataView(): TypedArray;
  readonly byteLength: number;
}

interface DecodedFrame extends /* structurally */ DecodedObject {
  /** The matching `base[i]` entry from the containing message. */
  readonly baseEntry: BaseEntry | null;
  close(): void;
}
```

The returned array type is picked from `descriptor.dtype`:

| `dtype` | Returned TypedArray |
|---------|---------------------|
| `float32` | `Float32Array` |
| `float64` | `Float64Array` |
| `int8` | `Int8Array` |
| `int16` | `Int16Array` |
| `int32` | `Int32Array` |
| `int64` | `BigInt64Array` |
| `uint8` | `Uint8Array` |
| `uint16` | `Uint16Array` |
| `uint32` | `Uint32Array` |
| `uint64` | `BigUint64Array` |
| `float16` / `bfloat16` | `Uint16Array` (no native half-precision in JS) |
| `complex64` | `Float32Array` (interleaved real, imag) |
| `complex128` | `Float64Array` (interleaved real, imag) |
| `bitmask` | `Uint8Array` (packed bits) |

### `getMetaKey(meta, path)`

Dot-path lookup matching the Rust / Python / CLI first-match-across-base
semantics: searches `base[0]`, `base[1]`, …, skipping the `_reserved_`
key in each, then falls back to `_extra_`.

```ts
getMetaKey(meta, 'mars.param')      // 'base[0].mars.param' first match
getMetaKey(meta, '_extra_.source')  // explicit _extra_ prefix
```

Returns `undefined` if the key is missing (never throws).

### `computeCommon(meta)`

Mirror of `tensogram::compute_common`. Returns a
`Record<string, CborValue>` of keys that are present with identical
values in every entry of `meta.base`. Useful for display and merge
operations.

## Error classes

All errors thrown from this package are instances of the abstract
`TensogramError` class. Nine concrete subclasses match the Rust
`TensogramError` variants, and two more come from the TS layer:
`InvalidArgumentError` and `StreamingLimitError`. `HashMismatchError`
and `MissingHashError` share the abstract base `IntegrityError`:

```ts
import {
  TensogramError,
  FramingError,
  MetadataError,
  EncodingError,
  CompressionError,
  ObjectError,
  IoError,
  RemoteError,
  IntegrityError,
  HashMismatchError,
  MissingHashError,
  InvalidArgumentError,
  StreamingLimitError,
} from '@ecmwf.int/tensogram';

try {
  decode(corruptBuffer, { verifyHash: true });
} catch (err) {
  if (err instanceof FramingError) {
    console.error('bad wire format:', err.message);
  } else if (err instanceof HashMismatchError) {
    console.error('integrity failure:', err.expected, err.actual);
  } else if (err instanceof MissingHashError) {
    console.error('no hash on object', err.objectIndex);
  } else {
    throw err;
  }
}
```

## Memory model

- **Safe-copy by default.** `object.data()` / `frame.data()` always
  allocate a new `TypedArray` on the JS heap. It remains valid even
  after the underlying `DecodedMessage` / `DecodedFrame` is freed or
  WASM memory grows.
- **Zero-copy opt-in.** `object.dataView()` / `frame.dataView()` return
  a view directly into WASM linear memory. It is **invalidated the
  next time any WASM call grows linear memory** — which can happen on
  the next `encode()` / `decode()`. Read the view immediately or copy
  it.
- **Explicit cleanup.** `DecodedMessage`, `DecodedFrame`, and
  `TensogramFile` all expose `.close()` to release WASM-side memory.
  A `FinalizationRegistry` also calls `.free()` on the underlying
  WASM handle when the wrapper is garbage-collected, but explicit
  `.close()` is strongly recommended for deterministic cleanup.

## Streaming decode

Use `decodeStream(readable, opts?)` to progressively decode a
`ReadableStream<Uint8Array>`. Works against any stream source —
`fetch().body`, a Node `Readable.toWeb()`, a `Blob.stream()`, or a
hand-rolled `ReadableStream`.

```ts
import { decodeStream } from '@ecmwf.int/tensogram';

const res = await fetch('/data.tgm');
for await (const frame of decodeStream(res.body!)) {
  render(frame.descriptor.shape, frame.data());
  frame.close();
}
```

Options:

| Option | Type | Description |
|---|---|---|
| `signal` | `AbortSignal` | Cancels the iteration. The underlying reader is cancelled and the decoder is freed cleanly. |
| `maxBufferBytes` | `number` | Max size of the internal staging buffer. Default: 256 MiB. Exceeding this throws `StreamingLimitError`. |
| `onError` | `(err: StreamDecodeError) => void` | Called whenever a corrupt message is skipped. The iterator does **not** throw on skips — it keeps going. |

Key behaviours:

- **Chunk-boundary tolerant.** A message can be split across any
  number of chunks. The decoder accumulates until a complete message
  is seen, then emits every object as a separate frame.
- **Corruption resilient.** A single bad message is skipped; the
  iterator keeps going with subsequent messages. Pass `onError` to
  observe the skips.
- **Early break is safe.** Breaking out of the `for await` loop runs
  the generator's `finally` block, which releases the stream reader
  and frees the decoder.
- **An aborted stream never looks complete.** Firing the signal cancels the
  underlying reader and the generator throws `signal.reason`, also while it
  waits for the next chunk or for the end of the stream. The reader is released
  and the decoder is freed.

## File API

`TensogramFile` gives you random-access reads over a `.tgm` file,
whether it lives on the local file system, behind an HTTPS URL, or
already in memory.

```ts
import { TensogramFile } from '@ecmwf.int/tensogram';

// Node: from the local file system
const file = await TensogramFile.open('/data/input.tgm');

// Browser or Node: over HTTPS
const file = await TensogramFile.fromUrl('https://example.com/input.tgm');

// Any runtime: from pre-loaded bytes
const file = TensogramFile.fromBytes(uint8ArrayFromSomewhere);
```

The `DecodeOptions` of [`decode`](#decodebuf-opts) work the same on
every kind of file, including the lazy HTTP one, where a single object is
checked and converted from its own frame. `messageObjectRange` takes only
`join`: it returns host byte order and has no option to verify hashes.
Iterating a file (`for await`) decodes with
the default options.

All three factories produce an identical object:

```ts
interface TensogramFile extends AsyncIterable<DecodedMessage> {
  readonly messageCount: number;
  readonly byteLength: number;
  readonly source: 'local' | 'remote' | 'buffer';

  // Whole-message access (unchanged since Scope B).
  message(index: number, opts?: DecodeOptions): Promise<DecodedMessage>;
  messageMetadata(index: number): Promise<GlobalMetadata>;
  rawMessage(index: number): Promise<Uint8Array>;

  // Layout-aware per-object access (new — cheap over HTTP Range).
  messageDescriptors(index: number): Promise<{
    metadata: GlobalMetadata;
    descriptors: DataObjectDescriptor[];
  }>;
  messageObject(msgIndex: number, objectIndex: number,
    opts?: DecodeOptions): Promise<DecodedMessage>;
  messageObjectRange(msgIndex: number, objectIndex: number,
    ranges: readonly RangePair[],
    opts?: DecodeRangeOptions): Promise<DecodeRangeResult>;

  // Bounded-concurrency fan-out.
  messageObjectBatch(msgIndices: readonly number[], objectIndex: number,
    opts?: DecodeOptions & { concurrency?: number }): Promise<DecodedMessage[]>;
  messageObjectRangeBatch(msgIndices: readonly number[], objectIndex: number,
    ranges: readonly RangePair[],
    opts?: DecodeRangeOptions & { concurrency?: number }): Promise<DecodeRangeResult[]>;
  prefetchLayouts(msgIndices: readonly number[],
    opts?: { concurrency?: number }): Promise<void>;

  [Symbol.asyncIterator](): AsyncIterator<DecodedMessage>;
  close(): void;
}
```

> **Numeric limit.**  All TensogramFile file positions are JavaScript
> `number` values, capped at `Number.MAX_SAFE_INTEGER` (2<sup>53</sup> − 1,
> ≈ 9 PB).  Files larger than that must be processed via the Rust or
> Python bindings; the TS wrapper throws
> `InvalidArgumentError` when a WASM-returned `u64` exceeds the safe
> range.

Usage:

```ts
const file = await TensogramFile.open('/data/input.tgm');
try {
  console.log(`${file.messageCount} messages, ${file.byteLength} bytes`);

  // Random access
  const first = await file.message(0);
  console.log(first.objects[0].descriptor.shape);
  first.close();

  // Async iteration
  for await (const msg of file) {
    // ...
    msg.close();
  }
} finally {
  file.close();
}
```

### `TensogramFile.open(path, opts?)` (Node only)

Loads the file via `node:fs/promises`. The `node:fs/promises` import
is dynamic so browser bundlers can tree-shake this code path.

| Option | Type | Description |
|---|---|---|
| `signal` | `AbortSignal` | Cancels the initial read. |
| `bidirectional` | `boolean` | How messages are located, as in [`scanWithOptions`](#scanbuf), on open and after every `append`. Default `true`. |
| `maxMessageSize` | `number` | Likewise. Default 4 GiB. |

`path` is a file system path or a `file:` URL; any other URL throws
`InvalidArgumentError` (use `fromUrl` for HTTP). `TensogramFile.create`
takes the same arguments.

### `TensogramFile.fromUrl(url, opts?)` (any fetch-capable runtime)

Opens a file over HTTP(S) using the ambient `globalThis.fetch`.  It reads
by Range requests where it can, else it downloads the complete file: see
[Range-based lazy access](#range-based-lazy-access).

| Option | Type | Description |
|---|---|---|
| `fetch` | `typeof fetch` | Override the fetch implementation (useful for tests and for browsers with a polyfill, and for AWS-authenticated S3 via [`createAwsSigV4Fetch`](#aws-signed-s3-compatible-access)).  It is called as `fetch(url, init)`, without a `this`: bind a method that needs its object. |
| `headers` | `HeadersInit` | Extra request headers (auth, etc.). |
| `signal` | `AbortSignal` | Cancels the download. |
| `concurrency` | `number` | Per-host concurrency cap for fan-out operations (`messageObjectBatch`, `prefetchLayouts`, descriptor prefix fetches).  Defaults to `6`, matching typical browser per-host connection limits. |
| `bidirectional` | `boolean` | Bidirectional remote-scan walker on open.  See [Bidirectional scan](#bidirectional-scan) below.  Default `true`. |
| `debug` | `boolean` | Emit `console.debug` events on every walker state transition, and when the complete file is downloaded.  Default `false`. |

### `TensogramFile.fromBytes(bytes, opts?)`

Wraps an already-loaded `Uint8Array`. The buffer is defensively
copied, so later mutation of the caller's buffer is invisible to
the `TensogramFile`. `opts` takes `bidirectional` and `maxMessageSize`,
as `scanWithOptions` does.

### Range-based lazy access

`TensogramFile.fromUrl` automatically probes the server for HTTP
Range support.  When the `HEAD` response advertises `Accept-Ranges:
bytes` and a finite `Content-Length`, the file switches to a **lazy
backend**:

- The initial open issues a small `HEAD` + one 24-byte Range read per
  message preamble to build the boundary index.  **No payload data is
  downloaded.**
- `rawMessage(i)` / `message(i)` fetch the full message via a
  `Range: bytes=offset-(offset+length-1)` GET and cache it in a
  32-entry LRU.
- `messageMetadata(i)` fetches at most a 256 KB header chunk (or
  256 KB footer suffix for footer-indexed messages) and caches
  the decoded `GlobalMetadata` in a per-message `MessageLayout`
  entry.  Subsequent metadata reads are free.
- As in a full decode, the metadata has one `base` entry per object;
  a message with more entries than objects throws `MetadataError`.
- The index comes from the server, so it is checked before a frame is
  requested: a frame outside the message body throws `FramingError`.
- `messageDescriptors(i)` uses the cached index frame and the
  descriptor-prefix optimisation (header + footer + CBOR region for
  large frames, full frame for small ones) so a 10-object message
  with 100 MB frames fetches only a few KB per descriptor.
- `messageObject(i, j)` and `messageObjectRange(i, j, ranges)` each
  issue exactly one Range GET for the target object's frame bytes.
- `messageObjectBatch`, `messageObjectRangeBatch`, and
  `prefetchLayouts` fan out with bounded concurrency (default 6,
  configurable via `FromUrlOptions.concurrency` or per-call
  `opts.concurrency`).

#### When the complete file is downloaded

The open falls back to a single eager GET in these cases only.  The API
is the same, but memory use and timing are not.  With `debug: true`, a
`tensogram:scan:eager-download` event gives the reason:

| Reason | Cause |
|---|---|
| `head-request-failed` | The `HEAD` request failed (some servers and proxies refuse HEAD). |
| `head-status-<code>` | `HEAD` answered with a non-`2xx` status. |
| `no-accept-ranges` | No `Accept-Ranges: bytes` header, or CORS does not expose it. |
| `unusable-content-length` | No `Content-Length` between 1 and `Number.MAX_SAFE_INTEGER`, or a `Content-Encoding` other than `identity`, whose length is not the file's. |
| `range-ignored` | A Range request of the open was answered with `200`: the server ignores `Range`. |
| `streaming-fwd` | The file has a streaming-mode message (`total_length=0` — the writer did not know the final length up front). |
| `terminate-<why>`, `preamble-parse-error-fwd`, `length-beyond-file`, `no-messages` | The file cannot be walked from its start, for example a damaged first message. |

Any other failure of a Range request during the open — a network error, a
status such as `403` or `500`, a wrong answer, an abort — rejects the
`fromUrl` promise with `IoError`; an underlying error is its `cause`.  The
file is not downloaded instead.  A signal that is already aborted after
`HEAD` also rejects, before any download.  The body of a `200` that
answers a Range request of the open is cancelled, so that the file is not
transferred twice.

#### What a server must answer

Every Range request, during the open and after it, checks the answer.  A
wrong one is an `IoError` that names the URL (without credentials or
query), the range asked for and what was returned:

- a `206` must hold exactly the bytes asked for;
- its `Content-Range`, when it can be read, must name the requested start
  and end and the file length that `HEAD` gave (so a file that was
  replaced by one of another length is noticed);
- it must not be `multipart/byteranges`, nor carry a `Content-Encoding`
  other than `identity`;
- a `200` to a payload read after a lazy open is sliced on the client
  side, if it has the file's length.

A body that runs past the expected length is not read to its end: the
read stops there and the transfer is cancelled.

The complete download expects the `Content-Length` that the `GET` itself
declares, so a file that has grown since `HEAD` still opens.  Only a `GET`
that declares none, and is not coded, is bounded by the length that `HEAD`
gave: a body that runs past it is an `IoError`.

#### CORS

A browser caller whose file is on another origin needs the server to
expose two headers:

```
Access-Control-Expose-Headers: Accept-Ranges, Content-Range
```

Without `Accept-Ranges` the complete file is downloaded.  Without
`Content-Range` the file is still read by ranges, but only the length of
each answer can be checked, not which bytes it holds.

### Bidirectional scan

`fromUrl` runs a **pipelined bidirectional walker by default**.  Each
iteration of `lazyScanMessages` fetches the next forward preamble,
the next backward postamble, AND the previous iteration's
candidate-preamble validation in one parallel `Promise.allSettled`
round.  That overlap collapses the per-round critical path from 2
RTTs to 1 RTT, so on real-network workloads the open-time scan is
roughly half the wall-clock of forward-only.

```typescript
import { init, TensogramFile } from '@ecmwf.int/tensogram';

await init();

// Default: bidirectional pipelined walker.
const file = await TensogramFile.fromUrl('https://example.com/data.tgm');
try {
  // ... use file ...
} finally {
  file.close();
}

// Force forward-only.
const fwdOnly = await TensogramFile.fromUrl('https://example.com/data.tgm', {
  bidirectional: false,
});
try {
  // ... use fwdOnly ...
} finally {
  fwdOnly.close();
}
```

Forward-only and bidirectional opens produce identical
`messageLayouts` on well-formed files; the parity harness asserts
this on every fixture.  Set `bidirectional: false` when an adversarial
server might serve disagreeing forward and backward reads, or when
you specifically want serial Range fetches.

`concurrency: 1` is illegal alongside the bidirectional default
because the paired round needs two parallel fetches to be useful.
The `fromUrl` promise rejects with `InvalidArgumentError` before any
HTTP probe in that case.  To use `concurrency: 1`, pair it with
`bidirectional: false` explicitly.

> **Wire-format compatibility:** existing `.tgm` files gain the
> speedup automatically — the walker is reader-side only, with no
> migration, no re-encoding, and no wire-format bump.

`debug: true` emits `console.debug` events on every state transition
— `tensogram:scan:mode`, `tensogram:scan:fallback`,
`tensogram:scan:fwd-terminated`, `tensogram:scan:gap-closed`,
`tensogram:scan:hop`, `tensogram:scan:footer-eager` — same vocabulary
as the Rust `tracing` events at `target = "tensogram::remote_scan"`.

#### Eager footer-indexed backward discovery

When the bidirectional walker discovers a footer-indexed message via
its postamble, the dispatcher folds an eager footer-region fetch into
the same paired round as the candidate-preamble validation.  The
parsed footer's `metadata` and `index` frames land in the cached
layout inline, so a subsequent `messageMetadata(idx)` /
`messageDescriptors(idx)` short-circuits without issuing a separate
footer-region GET.

The parse is best-effort: if the chunk fails to parse, the layout still
commits via the validated preamble alone, and the lazy populate path
picks up footer discovery on first metadata access.  A footer Range
request that fails is treated like any other request of the open (see
[When the complete file is downloaded](#when-the-complete-file-is-downloaded));
the Rust backend ignores such a failure instead.  The footer fetch fires
only after the just-validated preamble's flags carry both
`FOOTER_METADATA` and `FOOTER_INDEX`, so header-indexed messages (whose
footer region typically holds only a hash frame) skip the fetch entirely
instead of paying a discarded round trip.

Behaviour is symmetric across the Rust sync / async dispatchers and
the TypeScript walker — the same wire-format outcome enum
(`BackwardOutcome.NeedPreambleValidation`) carries the postamble's
`first_footer_offset` so both sides decide identically.

### AWS-signed (S3-compatible) access

For authenticated reads against S3 or any S3-compatible HTTPS
endpoint, wrap `fetch` with `createAwsSigV4Fetch` and pass it through
`FromUrlOptions.fetch`:

```ts
import { createAwsSigV4Fetch, TensogramFile } from '@ecmwf.int/tensogram';

const signedFetch = createAwsSigV4Fetch({
  accessKeyId: process.env.AWS_ACCESS_KEY_ID!,
  secretAccessKey: process.env.AWS_SECRET_ACCESS_KEY!,
  region: 'eu-west-1',
  // Optional: `sessionToken` for STS credentials; `service` for non-S3
  // S3-compatible endpoints (default 's3').
});

const file = await TensogramFile.fromUrl(
  'https://my-bucket.s3.eu-west-1.amazonaws.com/data.tgm',
  { fetch: signedFetch },
);
```

The pure signer `signAwsV4Request` is also exported for callers that
want to manage the request lifecycle themselves.  Both are covered by
byte-for-byte AWS `sig-v4-test-suite` parity tests, including
query-string canonicalisation, header value trim, session-token
handling, and pre-encoded path round-tripping.

Azure Blob and Google Cloud Storage are not yet supported by a bundled
helper — generate a presigned URL in your control plane and pass it as
a plain HTTPS URL instead.

### Append (Node local file system)

`TensogramFile#append(meta, objects, opts?)` encodes the new message
in-memory, appends it to the on-disk file, refreshes the position
index, and makes the new message reachable via `message(i)` on the
same handle.  Only supported when the file was opened via
`TensogramFile.open(path)` — `fromBytes`- and `fromUrl`-backed files
throw `InvalidArgumentError`, matching the contract in the other
language bindings.

```ts
const file = await TensogramFile.open('/data/forecast.tgm');
try {
  await file.append({ version: 3 }, [{ descriptor, data }]);
  console.log(`now has ${file.messageCount} messages`);
} finally {
  file.close();
}
```

## Scope-C API additions

Scope C brought the TypeScript wrapper to full API parity with Rust /
Python / FFI / C++.  The surface additions are:

| Function / class | What it does |
|---|---|
| `decodeRange(buf, objIndex, ranges, opts?)` | Partial sub-tensor decode.  `ranges` is an array of `[offset, count]` pairs in element units; each returned `parts[i]` is a dtype-typed view.  Option `join: true` concatenates every range into a single view. |
| `computeHash(bytes, algo?)` | Standalone `xxh3` hash — matches the digest stamped by `encode()` on the same bytes. |
| `simplePackingComputeParams(values, bits, decScale?)` | GRIB-style simple-packing parameter computation for a `Float32Array`, `Float64Array` or `number[]`.  Return shape uses snake-case keys so the result spreads directly into a descriptor. |
| `validate(buf, opts?)` | Report-only validation (never throws on bad input).  Modes: `quick`, `default`, `checksum`, `full`. |
| `validateBuffer(buf, opts?)` | Multi-message buffer: reports file-level gaps / trailing garbage plus per-message reports. |
| `validateFile(path, opts?)` | Node-only helper: reads the file via `node:fs/promises` then delegates to `validateBuffer`. |
| `encodePreEncoded(meta, objects, opts?)` | Wrap already-encoded bytes verbatim into a wire-format message.  The library still validates descriptor structure and stamps a fresh hash. |
| `StreamingEncoder` | Frame-at-a-time construction.  Two modes: **buffered** (default, `finish()` returns the complete `Uint8Array`) or **streaming** via `opts.onBytes` callback (bytes flow through the callback as they're produced; `finish()` returns an empty `Uint8Array`). |
| `TensogramFile#append` | Append a new message to a file opened via `TensogramFile.open(path)`.  Node-only. |

## Simple packing

[`simple_packing`](../encodings/simple-packing.md) takes `float32` and
`float64` objects. A `float32` object decodes to a `Float32Array`, from every
reading call: `decode`, `decodeObject`, `decodeRange`, `decodeStream` and
`TensogramFile`.

```ts
const values = new Float32Array([270.5, 271.25, 280]);
const descriptor = {
  type: 'ntensor', ndim: 1, shape: [3], strides: [1],
  dtype: 'float32', byte_order: 'little',
  encoding: 'simple_packing', filter: 'none', compression: 'none',
  sp_bits_per_value: 16, // the encoder computes the other parameters
} as const;

const message = encode({}, [{ descriptor, data: values }]);
const decoded = decode(message);
decoded.objects[0].data(); // Float32Array
decoded.close();
```

`simplePackingComputeParams` gives the same parameters for a `Float32Array` as
for the same values in a `Float64Array`. See
`examples/typescript/22_simple_packing.ts`.

## Streaming `StreamingEncoder` (no full-message buffering)

For browser uploads, WebSocket pushes, or any sink that needs bytes as
soon as they are produced, pass an `onBytes` callback to the
`StreamingEncoder` constructor:

```ts
const enc = new StreamingEncoder({ version: 3 }, {
  onBytes: (chunk) => uploadSocket.send(chunk),   // e.g. WebSocket.send
});
enc.writeObject(descriptor, new Float32Array([1, 2, 3]));
enc.finish();    // flushes footer; returns empty Uint8Array in streaming mode
enc.close();
```

Semantics:

- The callback is invoked during construction (preamble + header
  metadata frame), during each `writeObject` / `writeObjectPreEncoded`
  (one data-object frame's bytes, potentially across multiple
  invocations), and during `finish()` (footer frames + postamble).
- Concatenating every chunk the callback sees (in order) yields a
  message byte-for-byte identical to what buffered mode would
  return.  Tested via round-trip with `decode()`.
- The callback **must be synchronous** — `Promise` return values are
  silently discarded because the Rust/WASM writer contract is
  synchronous.  Buffer internally first if you need async work.
- Each `chunk` is JS-owned and fresh per invocation.  Copy
  (`new Uint8Array(chunk)` or `chunk.slice()`) if you need to keep it
  past the next `writeObject` — the underlying `ArrayBuffer` is
  invalidated when WASM memory grows.
- If the callback throws, the exception surfaces as an `IoError` on
  the next `writeObject` / `finish`.  The encoder state is undefined
  after an error — call `close()` and start over.
- `enc.streaming` (getter) reports whether an `onBytes` sink was
  supplied — useful for code that needs to branch on mode.

### Metadata known only at the end

`setFooterMetadata(extra)` records message-level facts that are known only
once the objects are written — which requested parameters had data, a
value range, a final status. They go into the footer metadata frame:

```ts
const enc = new StreamingEncoder({
  requestedParams: ['2t', '10u', 'tp'],
  status: 'provisional',
});
enc.writeObject(descriptor, new Float32Array([1, 2, 3]));   // 'tp' had no data
enc.setFooterMetadata({ status: 'complete', writtenParams: ['2t', '10u'] });
const bytes = enc.finish();

decode(bytes).metadata._extra_?.status;    // 'complete'
decodeMetadata(bytes)._extra_?.status;     // 'complete'
```

The keys `_reserved_`, `base`, `_extra_` and `extra` throw a
`MetadataError`. In streaming mode the footer frame reaches `onBytes` at
`finish()`. All rules are in
[Metadata known at the end of a stream](../format/wire-format.md#metadata-known-at-the-end-of-a-stream).
See `examples/typescript/23_footer_metadata.ts`.

Parity note: the Rust core `StreamingEncoder<W: Write>` has always
supported arbitrary sinks; the WASM/TS surface now exposes this
capability to JS code.  Python / FFI / C++ bindings remain
buffered-only; extending them would follow the same `JsCallbackWriter`
pattern with a language-specific sink abstraction.

## First-class half-precision and complex dtypes

Scope C also upgraded the dtype dispatch in {@link typedArrayFor}.
`obj.data()` now returns a **first-class view** for dtypes JS does not
have a native TypedArray for:

| Dtype | `data()` return type |
|---|---|
| `float16` | `Float16Array` (native when available) or `Float16Polyfill` (TC39-accurate) |
| `bfloat16` | `Bfloat16Array` — 1-8-7 layout, truncating-with-round-to-nearest-even narrow |
| `complex64` / `complex128` | `ComplexArray` — `.real(i)`, `.imag(i)`, `.get(i) → {re, im}`, iteration |

All three classes expose `.bits` / `.data` for zero-copy access to the
underlying raw storage if you need it.

```ts
const m = decode(buf);
const f16 = m.objects[0].data();           // Float16Array or polyfill
const asFloat32 = f16.toFloat32Array();    // widened copy
const bits = f16.bits;                      // raw binary16

const cplx = m.objects[1].data() as ComplexArray;
for (let i = 0; i < cplx.length; i++) {
  console.log(cplx.real(i), cplx.imag(i));
}
```

The polyfill is used automatically when the host runtime does not
ship `globalThis.Float16Array`.  `hasNativeFloat16Array()` and
`getFloat16ArrayCtor()` expose the detection machinery for callers
that want direct control.

> **Breaking change from Scope B:** Before Scope C, `obj.data()` on
> `float16` / `bfloat16` returned a raw `Uint16Array` of bits, and
> complex dtypes returned an interleaved `Float32Array` /
> `Float64Array`.  Consumers that relied on that shape can reach the
> same bytes via `.bits` (for f16/bf16) or `.data` (for complex).

The low-level bit-conversion helpers (`halfBitsToFloat`,
`floatToHalfBits`, `bfloat16BitsToFloat`, `floatToBfloat16Bits`) and
the `isComplexDtype` type-guard are **internal** and are not re-exported
from `@ecmwf.int/tensogram`.  Callers that need bit-level manipulation
should grab the raw storage from a view's `.bits` / `.data` accessor
and do the conversion themselves, or import directly from
`@ecmwf.int/tensogram/float16`, `…/bfloat16`, `…/complex` with the
understanding that these module paths are not part of the stable API.

## Examples

See `examples/typescript/` in the repository for runnable scripts:

- `01_encode_decode.ts` — basic round-trip
- `02_mars_metadata.ts` — per-object metadata using the MARS vocabulary
- `02b_generic_metadata.ts` — per-object metadata using a generic application namespace
- `03_multi_object.ts` — multiple dtypes in one message
- `04_decode_range.ts` — partial sub-tensor decode
- `05_streaming_fetch.ts` — progressive decode over a `ReadableStream`
- `06_file_api.ts` — `TensogramFile` over Node fs, fetch, and in-memory bytes
- `07_hash_and_errors.ts` — hash verification and typed errors
- `08_validate.ts` — `validate(buf)` + `validateFile(path)`
- `11_encode_pre_encoded.ts` — wrap already-encoded bytes
- `12_streaming_encoder.ts` — frame-at-a-time encoder with preceders
- `13_range_access.ts` — lazy `TensogramFile.fromUrl` over HTTP Range
- `14_streaming_callback.ts` — `StreamingEncoder` with `onBytes` callback sink
- `21_frame_walker.ts` — `frames()` / `messageHeader()` structural introspection
- `22_simple_packing.ts` — `simple_packing` of float64 and float32 data

Run them with:

```bash
cd examples/typescript
npm install
npx tsx 01_encode_decode.ts     # or any other file
```

## Cross-language parity

This TypeScript package decodes the **same golden `.tgm` files** used
by the Rust, Python, and C++ test suites. The committed files at
`rust/tensogram/tests/golden/*.tgm` are decoded by each language's
test runner; any drift in wire-format semantics fails all four suites.

Specifically, `typescript/tests/golden.test.ts` decodes:

- `simple_f32.tgm` — single-object Float32 round-trip
- `multi_object.tgm` — mixed-dtype message (f32 / i64 / u8)
- `mars_metadata.tgm` — MARS keys under `base[0].mars`
- `multi_message.tgm` — two concatenated messages (via `scan()`)
- `hash_xxh3.tgm` — verifyHash success + tamper detection

`typescript/tests/property.test.ts` and the Scope-C dtype suites add
`fast-check` property tests pinning:

- `mapTensogramError` never throws for any finite-string input and
  always returns a `TensogramError` subclass;
- `encode → decode` is bit-exact for random Float32 shapes across
  random application metadata;
- `decode` on random byte input either succeeds with a structurally
  valid message or throws a typed `TensogramError` — never panics;
- `float32 → float16 → float32` round-trip stays within half-precision
  ulp for any random value in a reasonable magnitude band;
- `float32 → bfloat16 → float32` round-trip stays within bfloat16 ulp;
- `complex64` encode → decode preserves `real(i)` / `imag(i)`
  byte-for-byte across random shapes and values.

The CI `typescript` job rebuilds and runs every TS test on every PR.
