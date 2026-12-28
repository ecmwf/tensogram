# Wire Format (v3)

> **Status.** This document is the canonical specification of the
> Tensogram wire format.  It describes version **3**, the only version
> currently supported.  Decoders hard-fail when they read a preamble
> with `version != 3`.  For the user-facing companion-mask usage
> guide, see [`docs/src/guide/nan-inf-handling.md`](../docs/src/guide/nan-inf-handling.md).

---

## 1. Overview

A Tensogram message is a self-contained binary blob composed of a
**HEADER** (fixed preamble + optional frames), a **BODY** (the
data-object frames, in a streamed message each preceded by a
per-object preceder metadata frame, §6.4), and a **FOOTER** (optional
frames + fixed postamble).  Multiple messages may be appended to a file.

Every integer field is **big-endian** unless stated otherwise.  All
frame payloads except the data payload of data-object frames are
serialised as **canonical CBOR** (RFC 8949 §4.2).  Unknown CBOR keys
at any level are silently ignored on decode (forward-compatibility
rule).

**Generic data objects.** The body phase carries one or more
*data-object frames*.  The wire format is designed to accommodate
multiple kinds of data object in the future (e.g. observation
tables, non-tensor products).  In v3 the registry defines exactly
one concrete data-object type — [`NTensorFrame`](#65-ntensorframe-type-9),
the N-dimensional tensor frame (type 9).  New data-object types,
when added, slot in alongside `NTensorFrame` at fresh frame-type
numbers without a wire-format version bump, as long as they
follow the common frame structure defined in §2.

Top-level layout:

```
┌──────────────────────────────────────────────────────────────┐
│  HEADER PREAMBLE            24 B  magic, version, flags, tl  │
├──────────────────────────────────────────────────────────────┤
│  Header frames (optional, in this order)                     │
│    HEADER METADATA FRAME      type 1                         │
│    HEADER INDEX FRAME         type 2                         │
│    HEADER HASH FRAME          type 3                         │
├──────────────────────────────────────────────────────────────┤
│  Body — repeated per data object:                            │
│    PRECEDER METADATA FRAME    type 8   (before each, §6.4)   │
│    NTENSORFRAME               type 9   (currently the only   │
│    …                                    data-object type)    │
├──────────────────────────────────────────────────────────────┤
│  Footer frames (optional, in this order)                     │
│    FOOTER HASH FRAME          type 5                         │
│    FOOTER INDEX FRAME         type 6                         │
│    FOOTER METADATA FRAME      type 7                         │
├──────────────────────────────────────────────────────────────┤
│  FOOTER POSTAMBLE           24 B  first_footer_offset,       │
│                                   total_length, end_magic    │
└──────────────────────────────────────────────────────────────┘
```

**Invariant.** Either a header metadata frame or a footer metadata
frame must be present.  Messages cannot be emitted without metadata.
Index and hash frames are optional individually, but the encoder
strongly encourages at least one of each per message and controls
them through `EncodeOptions.create_header_hashes` /
`create_footer_hashes` and the corresponding index flags.

---

## 2. Common frame structure

Every frame has the same 16-byte **frame header** and a
**frame-type-specific footer** whose size is fixed per type.
The footer always ends with the two-field tail `[hash u64][ENDF]`
(12 bytes), but may contain additional fixed-size fields *before*
that tail.  Between header and footer, the per-frame payload is
either CBOR-encoded (most frame types) or a custom layout
(data-object frames).  Eight-byte alignment padding may follow a
frame's `ENDF` — see §2.3.

### 2.1 Frame header (16 bytes)

```
Offset  Size  Field
──────  ────  ───────────────────────────────────────
0       2     Magic: ASCII "FR"
2       2     Frame type   (uint16 BE)  — see §4
4       2     Version      (uint16 BE)  — frame-type-specific
6       2     Frame flags  (uint16 BE)  — frame-type-specific
8       8     total_length (uint64 BE)  — incl. header, payload,
                                           footer, excl. padding
```

The `total_length` is the number of bytes from the first byte of the
frame header through the last byte of `ENDF`, not counting any
alignment padding that follows.

### 2.2 Frame footer (type-specific, always ends with `[hash][ENDF]`)

**New in v3.** Every frame ends with a fixed-size footer whose
exact size depends on the frame type, but whose **last 12 bytes
are always `[hash u64][ENDF 4]`**.  Any additional footer fields
specific to a frame type (e.g. the `cbor_offset` field of
data-object frames) appear *immediately before* the common tail.

```
Offset (from frame_end)  Size  Field
───────────────────────  ────  ───────────────────────────────────
 ⋮                        ⋮    type-specific footer fields
-12                      8     hash (uint64 BE) — xxh3-64 digest
                                of the frame body when the frame
                                header's HASH_PRESENT flag bit is
                                set; undefined otherwise (encoders
                                write 0x00…00 by convention but
                                decoders MUST NOT inspect the slot
                                when the flag is clear).  See §2.5.
-4                       4     End marker: ASCII "ENDF"
```

The hash slot lives at exactly `frame_end − 12` for every frame
type, so a validator can locate it without knowing anything about
the frame's payload structure.  Whether the slot holds a real
digest is determined by bit 1 (`HASH_PRESENT`) of the frame
header `flags` field — see §2.5.  The total footer size varies
by type — see §2.4 and the per-frame sections (§6).

Footer sizes in v3:

| Frame type(s)                     | Footer size | Layout                      |
|-----------------------------------|:----------:|------------------------------|
| `HeaderMetadata` / `FooterMetadata` (1, 7) | 12 B | `[hash][ENDF]` |
| `HeaderIndex` / `FooterIndex`     (2, 6)   | 12 B | `[hash][ENDF]` |
| `HeaderHash` / `FooterHash`       (3, 5)   | 12 B | `[hash][ENDF]` |
| `PrecederMetadata`                (8)      | 12 B | `[hash][ENDF]` |
| `NTensorFrame`                    (9)      | 20 B | `[cbor_offset][hash][ENDF]` |

### 2.3 Alignment padding

`0–7` zero bytes may follow a frame's `ENDF` to align the next frame
header to an 8-byte boundary.  This padding is *not* part of the
frame — it is not covered by the hash, not included in
`total_length`, and is simply skipped by the frame scanner.

### 2.4 Frame hash scope

**Rule.** The hash covers the **frame body** — i.e. the bytes
between the frame header and the frame's type-specific footer.
Neither the header nor any byte of the footer is ever covered by
the hash.

Formally, given a frame with `frame_start = s` and
`frame_end = s + total_length`:

```
hash_scope = frame_bytes[s + 16 .. frame_end - footer_size(type))
```

where `footer_size(type)` is the per-type size from the table in
§2.2.

Examples:

- **Metadata / Index / Hash / Preceder frames** (footer = 12 B) —
  hash covers `bytes[16 .. total_length - 12)`, i.e. the CBOR
  payload in full.
- **`NTensorFrame`** (footer = 20 B) — hash covers
  `bytes[16 .. total_length - 20)`, i.e. the encoded tensor
  payload + any mask blobs + the CBOR descriptor.  The
  `cbor_offset` field is part of the footer and is **not** hashed.

Excluded from the hash in every case: the 16-byte frame header, the
4-byte `ENDF` marker, the 8-byte hash slot itself, every other
fixed-size footer field (e.g. `cbor_offset`), and any alignment
padding after `ENDF`.

The hash slot is **8 bytes of raw xxh3-64 digest in big-endian
order** — no algorithm identifier byte, no length prefix.  The
algorithm name (always `"xxh3"` in v3) lives in the message-level
hash frames (§6.3) and is therefore extensible.

The slot holds a meaningful digest only when the frame header's
`HASH_PRESENT` flag bit is set (§2.5); otherwise the slot is
undefined.  Every 64-bit value — including `0x0000000000000000`
— is a valid digest under `HASH_PRESENT = 1`.

### 2.5 Frame header `flags` field

The 16-bit `flags` field of every frame header (§2.1) is split
into a *common* region (bit 1 and bits 8–15) and a *type-specific*
region (bits 0 and 2–7).  Common bits have the same meaning
regardless of frame type; type-specific bits are interpreted in the
context of `frame_type`.

```
Bit  Name              Scope               Meaning
───  ──────────────    ──────────────────  ──────────────────────
0    type-specific     per frame type      NTensorFrame: CBOR_AFTER_PAYLOAD (§6.5).
                                            Other frame types: reserved, set 0.
1    HASH_PRESENT      common, all types   Inline hash slot in this frame's
                                            footer holds the xxh3-64 digest of
                                            the body.  When clear, the slot is
                                            undefined and decoders MUST NOT
                                            inspect it.
2    type-specific     per frame type      NTensorFrame: SZIP_OFFSETS_EXACT
                                            (§6.5.7).  Other frame types:
                                            reserved, set 0.
3-7  reserved          per frame type      Set 0; allocate via this section.
8-15 reserved          common              Set 0; allocate via this section.
```

**Encoder contract.**  An encoder writing a frame with body
hashing enabled (`EncodeOptions::hashing == true`) MUST set
`HASH_PRESENT` on every frame it produces and write the xxh3-64
digest of the body — including legitimate zero digests — into
the slot.  An encoder writing without hashing MUST clear
`HASH_PRESENT` on every frame; the slot is undefined and SHOULD
be written as `0x0000000000000000` so file diffs stay clean.

**Decoder contract.**  A decoder consults `HASH_PRESENT` to
decide whether the slot carries a digest.  It MUST NOT use the
slot value to infer presence or absence — every 64-bit value is
a valid digest under `HASH_PRESENT = 1`.

**Relationship to message-level `HASHES_PRESENT`.**  The preamble
flag (§3.1) is a coarse-grained advisory: when set, the encoder
guarantees that every frame in the message has `HASH_PRESENT`
set as well, so a fast pre-flight scan can avoid examining
individual frame headers.  The per-frame flag remains
authoritative for any decision about a single frame's slot.  A
reader that observes the inconsistency
"`HASHES_PRESENT = 1` but `HASH_PRESENT = 0` for some frame"
treats the per-frame flag as truth (and the file as
malformed/tampered).

---

## 3. Preamble (24 bytes)

```
Offset  Size  Field
──────  ────  ─────────────────────────────────────────────
0       8     Magic: ASCII "TENSOGRM"
8       2     Version (uint16 BE)            — must be 3 in v3
10      2     Flags   (uint16 BE)            — see §3.1
12      4     Reserved flags (uint32 BE)     — set to 0
16      8     total_length (uint64 BE)       — see §3.2
```

A v3 decoder **rejects** any preamble where `version != 3` with a
`FramingError`.  The version field is the sole source of truth for
wire compatibility; changes that require new parsing logic always
bump it.

### 3.1 Preamble flags (bit positions)

```
Bit  Flag                    Meaning
───  ──────────────────────  ─────────────────────────────────
0    HEADER_METADATA         A HeaderMetadata frame is present.
1    FOOTER_METADATA         A FooterMetadata frame is present.
2    HEADER_INDEX            A HeaderIndex frame is present.
3    FOOTER_INDEX            A FooterIndex frame is present.
4    HEADER_HASHES           A HeaderHash frame is present.
5    FOOTER_HASHES           A FooterHash frame is present.
6    PRECEDER_METADATA       A PrecederMetadata frame precedes
                             every data-object frame (set), or
                             none of them (clear): §6.4.
7    HASHES_PRESENT          Coarse-grained advisory: every frame
                             in this message has its per-frame
                             HASH_PRESENT bit set (§2.5).  Lets
                             pre-flight scans skip per-frame flag
                             inspection.  The per-frame
                             HASH_PRESENT bit remains authoritative
                             for any individual frame's slot.
8–15                         Reserved; set to 0.
```

### 3.2 `total_length`

Total byte length of this message from the `TENSOGRM` magic (byte 0
of the preamble) through the `39277777` magic (last 8 bytes of the
postamble), inclusive.  Alignment padding between frames is counted;
padding after the postamble is not (the postamble's last byte is
the last byte of the message).

In **streaming encode mode**, when the encoder does not know the
total message size at the time it emits the preamble, this field is
written as `0`.  If the output sink is seekable, the encoder
back-fills the real value at `finish()` time (see §9.2).  A zero
here tells readers to fall back to forward scanning.

---

## 4. Frame type registry

| Type | Name | Phase | Status in v3 |
|-----:|---|---|---|
| 1    | `HeaderMetadata`     | header | active |
| 2    | `HeaderIndex`        | header | active |
| 3    | `HeaderHash`         | header | active |
| 4    | *(reserved, removed)*| body   | **error** — occupied by the obsolete v2 `NTensorFrame`; any v3 decoder that reads it emits `FramingError` |
| 5    | `FooterHash`         | footer | active |
| 6    | `FooterIndex`        | footer | active |
| 7    | `FooterMetadata`     | footer | active |
| 8    | `PrecederMetadata`   | body   | active |
| 9    | `NTensorFrame`       | body   | active — currently the only concrete data-object type |

Types ≥ 10 and types `0`, `4` are invalid.  Decoders reject them
with a `FramingError("unknown frame type {n}")` or
`FramingError("reserved frame type 4 (obsolete v2 NTensorFrame) not supported in v3")`
respectively.

The body phase is designed to hold multiple kinds of data object;
new data-object types slot in at fresh unused frame-type numbers
(alongside `NTensorFrame` at type 9) without a version bump, as
long as they follow the common frame structure of §2.

---

## 5. Phase ordering

Frames must appear in phase order: **header → body → footer**.
Within a phase, writers must follow the order of §1.  Readers accept
the footer frames in any order: streams of version 0.24.0 and earlier
have the metadata first.  Which data-object frames have a
`PrecederMetadata` frame before them is fixed by the preamble flag
(§6.4).  Two consecutive `PrecederMetadata` frames without an
intervening data-object frame are invalid.  A `PrecederMetadata` frame
not followed by a data-object frame (including at end-of-body) is
invalid.  In v3, "data-object frame" means exclusively
`NTensorFrame` (type 9); future data-object types will join that
set without otherwise changing the ordering rules.

---

## 6. Frame types

### 6.1 `HeaderMetadata` / `FooterMetadata` (types 1, 7)

CBOR payload: the `GlobalMetadata` structure.  The CBOR metadata
frame is **fully free-form** — the library interprets only three
top-level keys (`base`, `_reserved_`, `_extra_`).  Any other key
the caller supplies — including a stray legacy `"version"` — is
preserved as a free-form annotation and routed into `_extra_` on
decode.  The wire-format version lives **exclusively in the
preamble** (see §3); it is never duplicated in CBOR.

```cbor
{
  "base": [                              ; per-object metadata, one map per object
    { "mars": { ... }, ... },
    { "mars": { ... }, ... }
  ],
  "_reserved_": {                        ; library-managed, see below
    "encoder": { "name": "tensogram", "version": "0.17.0" },
    "time":    "2026-04-20T10:00:00Z",
    "uuid":    "550e8400-e29b-41d4-a716-446655440000"
  },
  "_extra_": {                           ; client-writable catch-all
    ...
  }
}
```

- **There are no required top-level keys.** An encoder MAY emit
  an empty map (`{}`); a decoder MUST accept arbitrary top-level
  keys.  The wire-format version is fixed by the preamble and MUST
  NOT be written to CBOR by an encoder.  A stray `"version"` key
  from a legacy pre-0.17 producer is tolerated and routed into
  `_extra_` so the data round-trips cleanly.
- `base[i]` holds ALL structured metadata for object `i`
  independently (in a stream, that of the footer frame: see below).
  The encoder auto-populates `_reserved_.tensor` (with `ndim`,
  `shape`, `strides`, `dtype`) in each entry.
- `_reserved_` is library-managed — client code may read but MUST
  NOT write; the encoder validates this and rejects messages where
  client code has set keys inside `_reserved_`.
- `_extra_` is a client-writable catch-all for ad-hoc message-level
  annotations.  Every unrecognised top-level CBOR key is routed
  here on decode, so round-trips preserve unknown input.

A message **must** have a `HeaderMetadata` frame, a `FooterMetadata`
frame, or both.  A stream has both.  Its header frame is written
before any object is known, so the footer frame is the complete one:
it wins, and the header frame stands in only while the footer frame
has not been written.  A message with both frames has its index in the
footer (`FooterIndex`).  Both metadata frames together with a
`HeaderIndex` are invalid and `tensogram validate` reports an error; a
remote reader of such a message reads the header.

The footer frame is the complete message metadata, not a difference
from the header: where the two have a key in common, inside `_extra_`
too, the footer value counts, and a writer of a footer frame carries
into it every header key that it still means.  The streaming encoders
use this for values that are known only at the end (which fields had
data, a final status): the header holds a provisional value and the
footer the final one.  A reader of an unfinished stream sees the header
value, so a provisional value must not mislead.

### 6.2 `HeaderIndex` / `FooterIndex` (types 2, 6)

CBOR payload: a map listing the byte offset and byte length of each
data-object frame, in emission order.

```cbor
{
  "offsets": [u64, u64, ...],            ; offset from message start
                                         ; (= from the TENSOGRM magic byte)
  "lengths": [u64, u64, ...]             ; frame total_length, excl. padding
}
```

- `offsets.len() == lengths.len()` — else `MetadataError`.
- `offsets[i]` is the byte offset of the i-th data-object frame from
  the start of the message (i.e. from `TENSOGRM` magic at byte 0),
  **not** an absolute file offset.
- `lengths[i]` mirrors the frame header's `total_length` for object
  `i`, so readers can know the exact size of each frame without
  reading its header first.
- `PrecederMetadata` frames and alignment padding are NOT included
  in the index; only data-object frames are indexed.  In v3 that
  means only `NTensorFrame` frames; future data-object types will
  also be indexed.
- Object count is derived from `offsets.len()` — no separate
  `object_count` key.

Either a `HeaderIndex` or a `FooterIndex` (or both) is encouraged
but not required.  If both are present, the decoder prefers the
header frame.

**Placement.** In buffered encoding the encoder typically emits a
`HeaderIndex` (default).  In streaming encoding, where frame
offsets are not known in advance, the encoder emits a `FooterIndex`
instead (default), and sets the postamble `first_footer_offset`
field to the byte offset of the footer frame.

Unknown CBOR keys are ignored, so future additions (e.g. a
`frame_types` array, or per-object flags) can be carried
forward-compatibly without a version bump.

### 6.3 `HeaderHash` / `FooterHash` (types 3, 5)

CBOR payload: a map listing the per-object payload hashes.

```cbor
{
  "algorithm": "xxh3",                   ; hash algorithm name
  "hashes":    ["abcdef0123456789",      ; hex string per object,
                "1122334455667788",      ; in emission order
                ...]
}
```

- `hashes[i]` is a lowercase hex string equal to the xxh3-64 digest
  stored in the inline hash slot of the i-th data-object frame —
  the same 8-byte value, just rendered as 16 hex characters for
  CBOR-level readability.
- Object count is derived from `hashes.len()` — no separate
  `object_count` key.
- `algorithm` is free-form CBOR text.  In v3 the only value used by
  the encoder is `"xxh3"`.  Unknown values cause hash verification
  to be skipped with a warning; they are never a hard error.
- Hex strings (rather than `bytes`) are retained to leave room for
  future longer digests (e.g. xxh3-128, BLAKE3-256) without a
  schema change.  Use `Vec<u8>` of fixed width 8 on the Rust side;
  convert to hex on serialise.

**Placement.** By default:

- **Buffered encoding** emits a `HeaderHash` frame (all hashes
  known up-front).
- **Streaming encoding** emits a `FooterHash` frame (hashes only
  known after every object is written).  A stream without data objects
  has one too, with an empty list.

The user controls this via `EncodeOptions.create_header_hashes`
and `create_footer_hashes`.  In streaming mode,
`create_header_hashes = true` is an `EncodingError` at encoder
construction time.  Both flags may be set simultaneously in
buffered mode; the same hash list is written to both frames.

**Forward-compatibility.** The map is intentionally minimal so
future fields (per-hash flags, per-hash algorithm overrides,
signatures) can be added as new keys without breaking readers.

### 6.4 `PrecederMetadata` (type 8)

A `PrecederMetadata` frame precedes a single data-object frame and
carries the metadata of that object, so that a reader of a stream has
it before the payload and the footer.

CBOR payload: the same `GlobalMetadata` structure as §6.1, with:

- `base` = a single-entry array containing one metadata map for
  the next data object.
- No top-level `_reserved_` and no `_extra_`.

The entry may hold `_reserved_.tensor` (`ndim`, `shape`, `strides`,
`dtype`, as in §6.1).  Only the library writes it: callers MUST NOT
write `_reserved_` in a preceder, and the encoder rejects it.  A
decoder strips `_reserved_` from preceder entries and takes it from
the header or footer metadata.

A streaming encoder writes a preceder before every data object, with
`_reserved_.tensor` and the keys the caller gave for that object, if
any.  A buffered encoder writes none.

**Ordering rules.**

- A `PrecederMetadata` frame lives in the body phase.
- It must be followed by exactly one data-object frame.  In v3
  that means an `NTensorFrame`.  Two consecutive preceders
  without an intervening data-object frame are invalid.
- A preceder at end-of-body (with no following data-object frame)
  is invalid.

**Merge semantics on decode.**  When both a preceder and a
header/footer metadata frame carry `base[i]` entries for the same
object index:

- Keys from the preceder override keys from the
  header/footer on conflict (preceder wins).
- Keys present only in the header/footer (e.g. auto-populated
  `_reserved_.tensor`) are preserved.
- The decoder presents a unified `GlobalMetadata.base[i]` to the
  consumer; the preceder / footer distinction is transparent.

**Flag.** Preamble bit 6 (`PRECEDER_METADATA`) is an exact statement
about the body.  A message is in one of two valid states:

- **Set:** every data-object frame has a `PrecederMetadata` frame
  directly before it (only alignment padding may lie between).
- **Clear:** no data-object frame has one.

With no data objects, either state is valid.  Streamed messages set
the flag; buffered messages do not.  A message that breaks the rule is
faulty and `tensogram validate` reports an error.  Decoders do not
reject a message because its flag is wrong, so such a message still
decodes: streams written by version 0.24.0 and earlier set the flag
and have preceders only where the caller asked for them.

### 6.5 `NTensorFrame` (type 9)

The N-dimensional tensor data-object frame — one tensor per frame,
optionally with compressed bitmask companions identifying positions
of non-finite values (NaN / +Inf / −Inf).  The mask design is
specified inline below (see §6.5 *Masks sub-map* and §8 *Bitmask
dtype and compression codecs*).  In v3 this is the only concrete
data-object type defined; future versions may introduce other
data-object frame types at fresh type numbers.

**Layout.** Two variants, selected by the `CBOR_AFTER_PAYLOAD`
frame-flag bit (bit 0 of the frame header's `flags` field).
Default is CBOR after payload.

```
┌─────────────────────────────────────────────────────────────┐
│ Frame header                                          16 B  │
│  magic "FR" | type=9 | version=1 | flags | total_length     │
├─────────────────────────────────────────────────────────────┤
│ Payload region:                                             │
│  ┌ encoded tensor payload                  (variable) ────┐ │
│  ├ mask blob: nan                         (optional) ─────┤ │
│  ├ mask blob: inf+                        (optional) ─────┤ │
│  ├ mask blob: inf-                        (optional) ─────┤ │
│  └─────────────────────────────────────────────────────────┘│
│ CBOR descriptor                              (variable)     │
├─────────────────────────────────────────────────────────────┤
│ Frame footer (type-specific, 20 B)                          │
│  cbor_offset (uint64 BE)                               8 B  │
│  hash        (uint64 BE)                               8 B  │
│  "ENDF"                                                4 B  │
└─────────────────────────────────────────────────────────────┘
```

When `CBOR_AFTER_PAYLOAD = 0` (CBOR-before-payload), the CBOR
descriptor precedes the payload region; the two sections are
swapped but every other offset is unchanged.

**Frame flags.**  Bit 0 (`CBOR_AFTER_PAYLOAD`) is type-specific
to NTensorFrame and selects the layout variant (above).  Bit 1
(`HASH_PRESENT`) is the common cross-type flag defined in §2.5
and signals whether the inline hash slot in the footer holds a
real digest.  Bit 2 (`SZIP_OFFSETS_EXACT`) is type-specific and
says that the `szip_block_offsets` of the descriptor are exact
(§6.5.7).  All other bits in the `flags` field are reserved.

**Fixed offsets** (relative to `frame_end`, the byte after `ENDF`):

- `-4  ..  0`  `"ENDF"` marker
- `-12 ..  -4`  hash (uint64 BE; see §2.2 and §2.5)
- `-20 ..  -12` `cbor_offset` (uint64 BE) — byte offset within
  the frame from the first byte of the frame header to the first
  byte of the CBOR descriptor

A reader that has `total_length` from the frame header can compute
both slots directly from `frame_start + total_length − 12` (hash)
and `frame_start + total_length − 20` (`cbor_offset`) without
parsing any CBOR.

**`cbor_offset`** must fall within `[16, total_length − 20]`.  Out
of range → `FramingError`.

**Hash scope.** Per §2.4, the hash covers
`frame_bytes[16 .. frame_end − 20)` — i.e. the payload region
(including any mask blobs) + the CBOR descriptor only.  The
`cbor_offset` field is part of the footer and is **not** covered
by the hash, nor are the hash slot itself, the `ENDF` marker, or
the frame header.  Writing the hash is therefore strictly after
the rest of the frame body is known.  The slot holds a meaningful
digest only when `HASH_PRESENT` is set in the frame header
(§2.5).

**CBOR descriptor** — the `DataObjectDescriptor`:

```cbor
{
  ; Tensor metadata
  "type":       "ntensor",               ; object type tag
  "ndim":       u64,
  "shape":      [u64, ...],
  "strides":    [u64, ...],
  "dtype":      "float64" | "float32" | … | "bitmask",

  ; Encoding pipeline
  "byte_order": "big" | "little",           ; optional — absent ⇒ native
  "encoding":   "none" | "simple_packing"   ; see §6.5.5
             |  "simple_packing_aligned",   ; only with szip, see §6.5.6
  "filter":     "none" | "shuffle",
  "compression":"none" | "szip" | "zstd" | "lz4" | "blosc2"
             |  "zfp"  | "sz3"
             |  "rle"  | "roaring",       ; rle/roaring: bitmask dtype only

  ; Encoding-specific parameters (flattened into the map)
  "sp_reference_value":       ...,
  "sp_binary_scale_factor":   ...,
  "sp_decimal_scale_factor":  ...,
  "sp_bits_per_value":        ...,
  "szip_block_offsets":    [...],
  ...

  ; Mask metadata (optional — absent when no non-finite masks)
  "masks": {
    "nan":  { "method": "roaring", "offset": 800000, "length": 512 },
    "inf+": { "method": "rle",     "offset": 800512, "length":  64 },
    "inf-": { "method": "rle",     "offset": 800576, "length":  32 }
  }
}
```

The `hash` field on the descriptor (present pre-v3) is **removed**.
The inline hash slot in the frame's common footer is the sole
source of truth for per-object integrity.

**Optional `byte_order`.** The key may be omitted from the CBOR
descriptor; decoders treat a missing key as the native byte order of
the platform doing the deserialisation.  Encoders produced by this
reference implementation always write the field explicitly, so the
absent form only arises when a CBOR descriptor is constructed by an
external tool or when the JSON convenience surface (C FFI / CLI)
accepts a descriptor whose JSON omits the key.  The on-wire absence
rule is strictly lenient: explicit `"big"` / `"little"` values round-
trip unchanged.

**Dtype-restricted codecs.** In v3, `compression = "rle"` and
`compression = "roaring"` require `dtype = "bitmask"`.  The
encoder rejects any other combination at pipeline-build time with
an `EncodingError`.  See §8.

#### 6.5.1 `masks` sub-map — per-mask entry schema

Each of the three optional keys (`nan`, `inf+`, `inf-`) inside the
`masks` sub-map describes one compressed bitmask blob:

```cbor
{
  "method": "roaring",            ; one of "rle" | "roaring" |
                                  ; "blosc2" | "zstd" | "lz4" | "none"
  "offset": 800000,               ; byte offset of the mask blob,
                                  ; measured from the start of the
                                  ; payload region (= first byte
                                  ; after the 16-byte frame header)
  "length": 512,                  ; byte length of the (compressed)
                                  ; mask blob on disk
  "params": { ... }               ; optional method-specific params
}
```

`params` by method:

- `rle` — no params.
- `roaring` — no params (format embeds its own metadata).
- `blosc2` — `{ "codec": "lz4" | "zstd", "level": int }`.  Defaults
  `codec="lz4"`, `level=5`.
- `zstd` — `{ "level": int }` (optional, default 3).
- `lz4` — no params.
- `none` — no params (raw packed bytes).

Canonical CBOR sort order for `masks` keys: `nan` < `inf+` <
`inf-` (the shorter key first, then byte-lex: §12).

#### 6.5.2 Bit packing layout for masks

Raw bit layout (before compression):

- MSB-first, matching the existing `Dtype::Bitmask` convention.
- `ceil(N / 8)` bytes for `N` elements.
- Trailing bits in the last byte are **zero-filled** for
  determinism (required for stable hashing).
- Bit `i` (element index, 0-based) lives at byte `i / 8`, bit
  position `7 - (i % 8)`.
- `1` = the element at that index was the specific non-finite kind
  being masked.  `0` = the element is finite (or a different
  non-finite kind).

**Priority for simultaneous classifications.**  A single element
cannot simultaneously be "NaN" and "Inf".  For complex dtypes
(`complex64` / `complex128`), where real and imag are independent:

1. **NaN** wins over any Inf (either component being NaN → nan mask).
2. **+Inf** wins over −Inf (either component being +Inf while
   neither is NaN → inf+ mask).
3. **−Inf** otherwise (only non-finiteness is −Inf).

After substitution (both components set to `0.0 + 0.0i`), decode
restores with the canonical bit pattern of the mask's kind
(`f64::NAN` / `f64::INFINITY` / `f64::NEG_INFINITY`) in **both**
real and imag components.

#### 6.5.3 Small-mask fallback

When the uncompressed mask byte-count is
`≤ small_mask_threshold_bytes` (default 128, configurable via
`EncodeOptions.small_mask_threshold_bytes` — single threshold
across all three masks), the encoder writes the mask as `"none"`
regardless of the user-requested method.  The descriptor's
`method` field reflects what was actually written.

#### 6.5.4 Lossy NaN-payload reconstruction

The encoder replaces the original float bits (any NaN / Inf value)
with `0.0` and records only the position.  The decoder restores
using the **canonical** bit pattern of the kind:

- NaN → `f64::NAN` bits (`0x7FF8000000000000`; quiet NaN).
- +Inf → `f64::INFINITY` bits (`0x7FF0000000000000`).
- −Inf → `f64::NEG_INFINITY` bits (`0xFFF0000000000000`).

For `f16` / `bf16` / `f32` / `complex64` / `complex128`, the
dtype-specific canonical patterns are used.

**Implication**: specific NaN payloads (signalling NaN, custom
payload bits) are **not preserved** through an `allow_nan=true`
encode.  Callers needing bit-exact NaN preservation must
pre-process the payload and encode with `allow_nan=false`, then
ship the semantics in their own data layer.

#### 6.5.5 `simple_packing` — dtypes and arithmetic

`encoding = "simple_packing"` quantises floating-point values to
unsigned integers of `B` bits (GRIB-style).  It takes two dtypes,
`float32` and `float64`; every other dtype is refused.  The
descriptor's `dtype` stays that of the data, so shape, strides,
masks and partial range decode count elements of 4 or 8 bytes.  The
packed integers and parameters of `float32` data are those of the
same values given as `float64`.

| Key | Symbol | Value |
|---|---|---|
| `sp_reference_value` | `R` | finite float |
| `sp_binary_scale_factor` | `E` | integer; -1023 to 1023 when `B > 0` |
| `sp_decimal_scale_factor` | `D` | integer; -308 to 308 when `B > 0` |
| `sp_bits_per_value` | `B` | 0 to 64 |

All arithmetic is IEEE 754 `float64`.

**Accepted parameters.**  `R` must be finite and `B` at most 64.  When
`B > 0`, `E` and `D` must be within the ranges above, at which `2^E`,
`2^-E`, `10^D` and `10^-D` are all finite, non-zero `float64` numbers,
for data of any magnitude; and `10^D * 2^-E` and `2^E * 10^-D` must
both be finite and non-zero.  When `B = 0` every value is `R`: `E` and
`D` take no part and may be any 32-bit integers.  A `float32` object
must also have an `R` that does not round to `+infinity` as a
`float32`, and with `B = 0` one that rounds to a finite `float32`.

Writers and readers check all of this from the descriptor alone, also
for a payload that the caller has already encoded, and report an error.

**Refused now, read before.**  Releases up to 0.24.0 did not check the
scale factors when reading.  With `B > 0` and factors outside these
ranges, or with an infinite or zero step, they returned values: usually
`R` in every element, infinity or NaN.  They also returned infinity for
a value that overflows `float64`.  Such objects are now an error.
Constant fields (`B = 0`) read as before.

**Default parameters.**  A writer may give `R` and `E`.  Otherwise the
encoder computes them from the data, for the `D` given (`0` by
default):

```text
R = the smallest value
s = (largest - smallest) * 10^D / (2^B - 1)
E = ceil(log2(s)),  or 0 when largest = smallest
```

`2^B - 1` is taken as a `float64`.  When `B = 0` or there are no
values, `R` is the first value (`0.0` without one) and `E = 0`; every
element then reads back as `R`.  The encoder reports an error, and
does not adjust `E` or `D`, when `(largest - smallest) * 10^D` is not
finite, when `s` is zero although the values differ, or when `E` or
the steps above fall outside the accepted range: the values span too
wide or too narrow a range for `B` bits.

**Packing.**  A `float32` value is first widened to `float64`
(exact).  Then, for each value `v`:

```text
q = round((v - R) * (10^D * 2^-E)), limited to 0 ..= 2^B - 1
```

`round` goes to the nearest integer, halves away from zero.  The
payload holds the `q` of all `N` elements in order, `B` bits each,
most significant bit first, with no gap between values; the unused
bits of the last byte are zero.  It takes `ceil(N * B / 8)` bytes.
`byte_order` does not apply to this bit stream: it is the byte order
of the elements given to the encoder.

**Unpacking.**

```text
y = R + (2^E * 10^-D) * q        (y = R when B = 0)
```

- `float64`: the value is `y`.  If `y` is not finite, the decoder
  reports an error.
- `float32`: the value is `y` rounded to the nearest `float32`, ties
  to even.  If that is not a finite `float32`, the decoder reports an
  error; it never returns an infinity for it.

**Values at the end of the range.**  Rounding to the packing grid can
lift a value near the largest number of its dtype above it
(`[0, 3.4028235e38]` as `float32` with `B = 1` gives `2^128`).  An
encoder refuses parameters, computed or given, under which a value it
packs would not be read back as a finite number of that dtype.  It
cannot check a payload that the caller has already encoded.

**NaN and infinity** cannot be packed.  They are refused unless
masked (§6.5.1), and a masked position is packed as the value `0.0`.
`R` and `E` that the encoder computes are those of the values that are
not masked; with no such value both are 0.

#### 6.5.6 `simple_packing` with `szip` — `simple_packing_aligned`

The parameters and offsets of `szip` streams of every kind are
described under "szip parameters and block offsets" in §6.5.7.

`szip` (CCSDS 121.0-B-3) codes samples, and takes each one from a
whole number of bytes.  The bit stream of §6.5.5 has no gaps, so
`szip` can read it only when every value fills its bytes.  What is
stored therefore depends on `B`:

| `B` with `compression = "szip"` | `encoding` |
|---|---|
| 0 | `simple_packing`, without a szip stream |
| 8, 16, 24, 32 | `simple_packing` |
| any other from 1 to 32 | `simple_packing_aligned` |
| 33 to 64 | refused |

A caller asks for `simple_packing`; the encoders (buffered and
streaming) and the converters write the name of this table into the
descriptor, as they write the computed parameters.  A caller may also
give `simple_packing_aligned` itself.  With a payload that the caller
has already encoded, the caller gives the name that fits it.

**Where the name is allowed.**  `simple_packing_aligned` requires
`compression = "szip"`, `filter = "none"`, `1 <= B <= 32` and a `B`
that is not divisible by 8.  Anything else is an error when writing,
reading and validating.

**Layout.**  Dtypes, parameters, limits, arithmetic and masks are
those of §6.5.5; only the bytes differ.  Each element's `q`, unsigned,
takes `w = ceil(B / 8)` bytes (1 to 4), most significant byte first,
with `q` in the low `B` bits and the bits above zero.  `byte_order`
does not apply.  The `N` elements make `N * w` bytes, which `szip`
compresses; element `i` starts at byte `i * w`.

For example, with `B = 12` the integers 5 and 4095 are the bytes
`00 05 0f ff` (without gaps, as `simple_packing`, they would be
`00 5f ff`).

**szip parameters.**  `bits_per_sample` is `B`; `szip_block_size` and
`szip_rsi` are as for other data (see "szip parameters and block
offsets" below).

- Samples are unsigned: `AEC_DATA_SIGNED` (1) is not set.
- The most significant byte comes first (`AEC_DATA_MSB`) and samples of
  17 to 24 bits take 3 bytes (`AEC_DATA_3BYTE`), whatever `szip_flags`
  says.
- `szip_flags` may hold 8 (`AEC_DATA_PREPROCESS`), 64
  (`AEC_NOT_ENFORCE`), and 2, 4 and 128, which change nothing.  1, 16,
  32 and any other bit are refused.

**Partial reads.**  The elements `a` up to `b` are the bytes `a * w` up
to `b * w` of the decompressed stream, and decoding them starts where
reference sample interval `floor(a / (szip_rsi * szip_block_size))`
starts (see "Exact offsets" in §6.5.7).  The
same holds for `simple_packing` at 8, 16, 24 and 32 bits, with
`w = B / 8`.

**Checks of a reader.**  The decompressed stream must have `N * w`
bytes.  A `q` with a bit set above its `B` bits means damaged data and
is an error.

**Constant fields.**  With `B = 0` the encoding is `simple_packing` and
there is nothing to compress (see below).

**Releases up to 0.24.0** refuse the name `simple_packing_aligned` as
an unknown encoding.  They accepted `simple_packing` with `szip` at any
`B`, and stored damaged values when `B` was from 1 to 31 and not
divisible by 8.  Such an object is refused.  Other damage that 0.24.0
could cause (some 32-bit data written by the Rust szip library) cannot
be recognised from a file.

#### 6.5.7 szip parameters and block offsets

These hold for every object with `compression = "szip"`, also one with
nothing to compress.

| Key | Allowed values |
|---|---|
| `szip_rsi` | blocks in a reference sample interval: 1 to 4096 |
| `szip_block_size` | samples in a block: 8, 16, 32 or 64; with `AEC_NOT_ENFORCE` (64) in `szip_flags`, any even number from 2 to 64 |
| `szip_flags` | without 16 (`AEC_RESTRICTED`) and 32 (`AEC_PAD_RSI`); §6.5.6 allows less |
| `szip_block_offsets` | array of unsigned integers, see below |

**Samples.**  Of a `simple_packing` object, filtered or not, szip is
given the packed values (§6.5.6).  Of an unencoded object it is given
the elements, or single bytes after the `shuffle` filter.  Each sample
takes whole bytes.

**Flags of packed values.**  For a `simple_packing` object, as for a
`simple_packing_aligned` one (§6.5.6), the codec runs with the stored
`szip_flags` plus `AEC_DATA_MSB` (4), and plus `AEC_DATA_3BYTE` (2) from
17 to 24 bits.  The stored flags alone are not what a decompressor
needs.

**Block offsets.**  `szip_block_offsets` holds, for each reference
sample interval, the bit position in the compressed stream where it
starts.  An interval has `szip_rsi * szip_block_size` samples; the last
one may be shorter.  Encoders always write the array.  It is **required
for partial reads** and not needed to read a whole object.

Where the array is present, a reader, a validator and a writer of
already encoded bytes check, without decompressing anything, that

- it holds `ceil(S / (szip_rsi * szip_block_size))` offsets for `S`
  samples,
- the first is 0,
- each is larger than the one before, and
- the last is inside the encoded bytes: below 8 times their number
  (masks follow those bytes and do not count).

A reader need not check that an offset is exactly where its interval
starts: that takes reading the stream from its beginning.

**Exact offsets.**  A partial read that starts from a wrong offset
returns wrong values, and nothing in the stream at that place tells.  A
writer says that the offsets are **exact**, that is where the intervals
start, with bit 2 (`SZIP_OFFSETS_EXACT`) of the flags of the object's
frame (§2.5).  A writer sets it only for offsets that it knows to be
exact.  The encoders set it for every `szip` stream that they compress,
`simple_packing_aligned` included, and for nothing else.

A reader that does not find the bit must not take from the offsets the
start of any interval but the first, which is at bit 0: it finds the
others by reading the codes of the stream from its beginning, and the
values are then the same as those of a complete read.  A reader that is
given a payload without its frame does the same.

The mark is in the frame header, not in the descriptor, because releases
up to 0.24.0 keep a descriptor parameter that they do not know when they
write an object again, with offsets of their own; they write the frame
header anew, with the bit clear.  A copy of a whole frame keeps the bit,
the offsets and the payload together.  The flags are outside the hash
scope (§2.4).

A writer of already encoded bytes is told with the descriptor parameter
`szip_block_offsets_exact: true`.  It is not stored: the writer sets the
bit instead.  `false` is the same as leaving it out, and any other value
is an error.  A reader drops a stored parameter of this name before it
hands the descriptor on: a copy of a descriptor read from a file must not
pass for the word of a writer.

**Releases up to 0.24.0** set no such bit.  Those that compress with
libaec give some offsets too early: where, in the interval before, the
last block is not zero after preprocessing and the block before it is.
Their partial reads of such an object return wrong values; the values
themselves are whole.  `validate` reports such offsets at the integrity
level.  These releases ignore the bit, and their partial reads of
objects with exact offsets are right.

**Nothing to compress.**  An object without elements, and a
`simple_packing` object of 0 bits, has no szip stream: its encoded
values are empty, and `szip_block_offsets` is empty or absent (encoders
write an empty array).

---

## 7. Postamble (24 bytes, NEW in v3)

```
Offset  Size  Field
──────  ────  ──────────────────────────────────────────────
0       8     first_footer_offset (uint64 BE)
8       8     total_length       (uint64 BE)  — NEW in v3
16      8     Magic: ASCII "39277777"
```

The postamble grew from 16 bytes (v2) to 24 bytes (v3) with the
addition of the mirrored `total_length` field.

- **`first_footer_offset`** — byte offset from the message start
  (the `TENSOGRM` byte) to the first byte of the first footer
  frame, or to the postamble itself if no footer frames exist.
  Same semantics as v2.
- **`total_length`** — same value as the preamble's `total_length`,
  mirrored here so backward-scanning readers can locate the
  message start without consulting the preamble first.  Zero in
  the streaming-non-seekable-sink case (see §9.2), in which case
  readers fall back to forward scanning.
- **End magic** — ASCII `"39277777"` at the last 8 bytes of the
  message.  Its position is invariant: the last 8 bytes of any
  message are always the end magic.

**Backward locatability.**  A reader that has *any* byte position
inside a message can locate that message's start as follows:

1. Search backward byte-by-byte for the 8-byte pattern
   `"39277777"`, bounded by the reader's configured max-message-size
   (default 4 GiB — configurable via `ReaderOptions`).
2. The byte immediately after the found magic is the start of the
   next message (or EOF).
3. Read the 8 bytes at `end_magic_pos − 8`: that's
   `total_length`.  If non-zero, subtract it from
   `end_magic_pos + 8` to get the start of the current message
   (the `TENSOGRM` byte).
4. Validate by reading `TENSOGRM` at that offset.  If absent,
   fall back to forward scanning from file start.

This enables bidirectional `scan_file()` (§9.1).

---

## 8. Bitmask dtype and compression codecs

`Dtype::Bitmask` represents packed 1-bit values, MSB-first, with
the byte count = `ceil(shape_product / 8)`.  Trailing bits in the
last byte are zero-filled for hash determinism.

Compression codecs split into two tiers:

- **Dtype-agnostic codecs** — work on any dtype including
  `bitmask`:
  `none`, `szip`, `zstd`, `lz4`, `blosc2`, `zfp`, `sz3`.
- **Bitmask-only codecs** — error at encode time if used with any
  other dtype:
  `rle`, `roaring`.

`szip` takes samples from whole bytes: `simple_packing` values (§6.5.6
says how each bit count is stored), unfiltered elements of 1, 2 or 4
bytes, or the single bytes of the `shuffle` filter; anything else is
refused.  So are `szip_flags` containing 16 or 32, and a
`szip_block_size` above 64.

The guard lives at pipeline-build time.  Attempting
`compression = "rle"` or `"roaring"` on a non-bitmask dtype returns
an `EncodingError("codec {codec} only supports dtype=bitmask, got
dtype={dtype}")`.

**RLE on-wire format.**

```
[u8 start_bit] [varint run_1] [varint run_2] ... [varint run_k]
```

- `start_bit`: `0x00` or `0x01` — the value of the first run.
- Each `run_i`: unsigned LEB128 (ULEB128) — count of consecutive bits
  of the alternating value.  Minimum run length 1.  Sum of runs must
  equal exactly `N` (descriptor's total element count); decoder
  errors otherwise.
- Total length of the serialised form is naturally self-delimiting
  via the `length` field in the CBOR descriptor.

**Roaring on-wire format.**  Uses the standard
[Roaring Portable Serialization Format](https://github.com/RoaringBitmap/RoaringFormatSpec).
The `roaring` Rust crate's `serialize_into` produces this format by
default.  Bytes are stored as-is — no Tensogram-specific framing.

`decompress_range` is not supported — both codecs return
`CompressionError::RangeNotSupported` to match `zstd` / `lz4`.

---

## 9. Scanning procedures

### 9.1 Forward scan (primary path)

```
pos = 0
while pos + PREAMBLE_SIZE + POSTAMBLE_SIZE ≤ buf.len():
  if buf[pos..pos+8] != "TENSOGRM":
    pos += 1; continue
  preamble = read_preamble(buf[pos..])
  if preamble.version != 3: fail
  if preamble.total_length > 0:
    # Happy path — deterministic jump.
    end_magic_pos = pos + preamble.total_length - 8
    if buf[end_magic_pos..end_magic_pos+8] == "39277777":
      emit (pos, preamble.total_length)
      pos += preamble.total_length
      continue
  else:
    # Streaming message — scan forward for end magic.
    end = find_next_end_magic(buf, pos + 24)
    emit (pos, end + 8 - pos)
    pos = end + 8
```

### 9.2 Backward scan (new in v3)

Given an `end_pos` (end-of-file for a file, end-of-buffer for an
in-memory scan), walk backward:

```
pos = end_pos
while pos >= PREAMBLE_SIZE + POSTAMBLE_SIZE:
  magic_pos = pos - 8
  if buf[magic_pos..pos] != "39277777":
    pos -= 1; continue
  # We are at a postamble end magic.
  total_length = read_u64_be(buf, magic_pos - 8)
  if total_length == 0:
    # Streaming message with non-seekable producer — bail back
    # to forward scan from the current position.
    switch to forward scan
    break
  msg_start = magic_pos + 8 - total_length
  if buf[msg_start..msg_start+8] != "TENSOGRM":
    # Stray postamble-looking bytes inside payload.  Keep walking.
    pos -= 1; continue
  emit (msg_start, total_length)
  pos = msg_start
```

### 9.3 Bidirectional scan

The wire format is **scan-direction-agnostic**: each message is
delimited by a preamble at its start AND a postamble at its end,
both bearing the same `total_length`.  A reader may walk forward
from offset 0, backward from EOF, or both simultaneously.

#### Format support

- **Forward scan (§9.1)** — always available.
- **Backward scan (§9.2)** — requires `total_length != 0`.  Streaming-
  mode messages from non-seekable producers carry zero in both
  preamble and postamble; backward scan falls back to forward for
  the affected segment.
- **Bidirectional scan** — lockstep forward + backward.  Available
  when every message in the file has `total_length != 0`; falls
  back per-segment otherwise.

#### Reader implementations

- **In-memory** (`framing::scan`, `framing::scan_file`): the walker
  choice is performance-negligible because cost is dominated by
  parsing, not by hop count.  The Rust in-memory `ScanOptions`
  default is bidirectional with eager forward fallback on streaming-
  mode messages; this is a library-internal choice with no externally
  observable effect on the bytes produced or consumed.
- **Remote** (HTTP `Range`, S3 GET range, etc.): the walker choice is
  significant because each hop costs a round trip.  The shipped
  walker is pipelined bidirectional: each iteration fetches the next
  forward preamble, the next backward postamble, and the previous
  iteration's candidate-preamble validation in one parallel round,
  collapsing the per-round critical path from 2 RTTs to 1 RTT.  The
  implementation is exposed per-call via
  `RemoteScanOptions { bidirectional: bool }` (Rust + Python) and
  `FromUrlOptions.bidirectional` (TypeScript), defaulting to `true`
  (set `bidirectional: false` to force forward-only).  See
  `docs/src/guide/remote-access.md` for the operator-facing
  description, including the failure modes (streaming-mode fallback,
  format-error fallback, eager footer-indexed backward discovery)
  and the empirical cost trade-offs measured against the current
  transport stack.

### 9.4 Streaming producers and seekable sinks

A streaming encoder writes `total_length = 0` in the preamble
when it starts, because the total length is not yet known.  At
`finish()`:

- If the sink is **seekable** (file, seekable byte-stream): the
  encoder seeks back and back-fills both the preamble's
  `total_length` and the postamble's `total_length`.
- If the sink is **not seekable** (pipe, socket): both values
  remain `0`.  Readers fall back to forward scan (§9.1).

---

## 10. Random-access reading

### 10.1 With header or footer index frame (fast path)

```
1. Read preamble; check version == 3.
2. Read HeaderMetadata → global metadata.
3. If HEADER_INDEX flag is set:
     Read HeaderIndex → offsets[], lengths[]
   else if FOOTER_INDEX flag is set:
     Seek to postamble; read first_footer_offset.
     Seek to first_footer_offset; read footer frames until
       FooterIndex → offsets[], lengths[]
4. For any object i, seek to offsets[i] and read one frame of
   size lengths[i].
```

Both paths give `O(1)` access to any object.

### 10.2 Without index (slow path)

When neither a header nor a footer index is present, random
access requires a full forward scan of the body.  Reader
implementations may choose to materialise an index lazily on first
random-access call.

### 10.3 Partial range decode

See `docs/src/guide/decoding.md` for the `decode_range` API.  The
partial-decode wire contract is unchanged from v2; frame-body
hashing (see §2.4) lives strictly at the frame boundary and does
not interact with partial-range slicing inside a single data
object.  For `szip`, see "Block offsets" in §6.5.6.

---

## 11. Integrity verification

Two integrity paths exist, with overlapping but distinct
contracts:

* **Decode-time verification** (§11.1) — opt-in via
  `DecodeOptions::verify_hash`; checks each *data-object* frame
  the decoder touches.  Bytes are hashed while hot in cache, so
  the cost is one extra walk over the frame body.
* **Offline pre-flight validation** (`tensogram validate
  --checksum`, §11.2) — checks every frame in the message
  ahead of decode.  Reads every byte once.

Both consult the per-frame `HASH_PRESENT` flag (§2.5) to decide
whether a slot carries a real digest.

### 11.1 Decode-time verification (`DecodeOptions::verify_hash`)

When `verify_hash = true` is set on a decode function that has the whole
message or the whole frame (`decode`, `decode_object`,
`decode_with_masks`, `decode_range`, the object iterator and their
equivalents in every binding), the decoder verifies each *data-object*
frame it reads from against the stored slot:

```
for each data-object frame F that decode touches:
  if F.flags & HASH_PRESENT == 0:
    fail F with MissingHash { object_index: i }
  footer_size = 20  # NTensorFrame
  scope_end   = F.total_length - footer_size
  computed    = xxh3(F.bytes[16 .. scope_end])
  stored      = read_u64_be(F.bytes, F.total_length - 12)
  if computed != stored:
    fail F with HashMismatch { object_index: Some(i),
                                expected: stored, actual: computed }
```

Header / footer / index / hash / preceder frames are **not**
verified by this path — that's `tensogram validate --checksum`'s
responsibility (see §11.2).  The decode-time path is scoped to
the data-object integrity that the user actually loads.

The inline hash covers the whole post-encoding body of the source
frame, so a verified range read hashes all of it.  A reader that fetches
the whole frame for a range read, as the file and indexed remote readers
do, pays only that computation.  A range read from a bare payload
(`decode_range_from_payload`) has no hash to compare with.

### 11.2 Fast integrity scan (`tensogram validate --checksum`)

`--checksum` recomputes each frame's xxh3-64 over the hash scope
defined in §2.4 and compares it bit-for-bit to the stored slot
value; any mismatch is a fatal validation error.

```
for each frame F in the message:
  if F.flags & HASH_PRESENT == 0:
    fail F with MissingHash
  footer_size = footer_size_for(F.frame_type)   # 12 B or 20 B
  scope_end   = F.total_length - footer_size
  computed    = xxh3(F.bytes[16 .. scope_end])
  stored      = read_u64_be(F.bytes, F.total_length - 12)
  if computed != stored:
    fail F with HashMismatch { computed, stored }
```

This is the intended path for `tensogram validate --checksum`.
It needs no codec and no CBOR parser, and hashes exactly the
frame-body bytes on disk — the fastest possible integrity path.

When the message-level `HASHES_PRESENT = 0`, `validate
--checksum` fails immediately with `ValidationError("message has
no inline hashes — cannot run checksum validation; re-encode
with hashing = true")`.

### 11.3 Full validation (`tensogram validate --full`)

Includes the above plus:
- CBOR canonical ordering check
- Decode-pipeline round-trip
- NaN / Inf scan that is **mask-aware**: at each bit set in the NaN /
  Inf± masks, NaN / ±Inf is expected and does not fail validation.
  At any other position, NaN / Inf still fails as `NanDetected` /
  `InfDetected`.

### 11.4 Hash frame consistency

If either a `HeaderHash` or `FooterHash` frame is present, the
validator cross-checks each `hashes[i]` entry against the hex
rendering of the inline hash slot of the i-th data-object frame.
A mismatch is a fatal `ValidationError::HashFrameMismatch`.

---

## 12. Deterministic encoding

All CBOR output is **canonical** per RFC 8949 §4.2:

- Map keys sorted by encoded byte representation (lex, length-first).
- Integers encoded in the shortest form.
- No indefinite-length items.

Any encoder that produces canonical CBOR from the same logical
message will produce byte-identical output regardless of key
insertion order.  Non-canonical CBOR in an incoming message is
accepted on decode but produces a `ValidationCode::NonCanonicalCbor`
warning from `--canonical` mode.

---

## 13. Change log vs. v2

| Aspect | v2 | v3 |
|---|---|---|
| Preamble size | 24 B | 24 B (same) |
| Preamble `version` | 2 | 3 |
| Preamble flags | bits 0–6 | bits 0–7 (`HASHES_PRESENT` added) |
| Postamble size | 16 B | 24 B |
| Postamble fields | `first_footer_offset`, end magic | + `total_length` |
| Frame common tail | `ENDF` only (4 B) | `[hash u64][ENDF]` (12 B), prepended by any type-specific footer fields |
| Frame footer size (most types) | 4 B (`ENDF` only) | 12 B (`[hash][ENDF]`) |
| Data-object frame | types 4 (`NTensorFrame`) and 9 (`NTensorMaskedFrame`) both emitted; type 4 legacy-read on decode | type 4 reserved (obsolete, `FramingError` on read); type 9 renamed `NTensorFrame` and is the only concrete data-object type |
| Data-object footer size | 12 B (`[cbor_offset][ENDF]`) | 20 B (`[cbor_offset][hash][ENDF]`) |
| Per-object hash | `hash` field in CBOR descriptor (optional) | Inline slot in frame footer (populated iff `HASHES_PRESENT=1`); CBOR `hash` field removed |
| Hash scope | just the encoded payload bytes | frame body only: `bytes[16 .. end − footer_size)`; header and footer (including `cbor_offset`) are never covered |
| Hash flagging | per-descriptor, optional | message-wide via preamble bit 7 `HASHES_PRESENT`; no per-frame flag |
| Hash frame CBOR key | `hash_type` | `algorithm` |
| Hash frame CBOR key | `object_count` (separate) | removed (derived from `hashes.len()`) |
| Index frame CBOR key | `object_count` (separate) | removed (derived from `offsets.len()`) |
| Compression codecs | `none`, `szip`, `zstd`, `lz4`, `blosc2`, `zfp`, `sz3` | + `rle`, `roaring` (bitmask-dtype-only) |
| Scan direction | forward only | forward / backward / bidirectional |
| Streaming total_length in postamble | (field did not exist) | mirrored when sink is seekable; 0 otherwise |
| Generic data-object concept | implicit (only NTensorFrame existed) | documented — body phase holds data-object frames; new types slot in at fresh type numbers without a version bump |
| CBOR metadata `version` key | required; cross-check against preamble | **removed** — CBOR metadata frame is free-form; wire-format version lives in the preamble alone.  Decoders route any legacy `"version"` top-level key into `_extra_` for forward-compatibility. |

v2 messages are rejected at preamble read.  No migration path is
provided.
