# Fortran API

Tensogram ships a shallow **Fortran 2008** binding (`fortran/`) over
the [C ABI](c-api.md). It is a thin `iso_c_binding` layer that links the
same `libtensogram` the C and C++ wrappers use — no new C or Rust code —
following the `eccodes_f90` model ECMWF Fortran codes already expect.
The library compiles clean under `-std=f2008 -Wall -Wextra -Werror`; see
[Fortran standard](#fortran-standard) for the one gfortran caveat.

> **Status.** Emerging. The synchronous surface is complete: generic
> encode/decode, the multi-message file API, application metadata, the
> encoding pipeline, the streaming encoder, the frame walker + message
> header, synchronous remote reads, and the typed dtype / byte-order /
> option enums. The async surface is not bound: Fortran has no async model.
> Some smaller functions are not bound yet; they are listed in `plans/TODO.md`.

## The memory-order contract (read this first)

A Fortran array is **column-major**; Tensogram (like NumPy / C) is
**row-major**. The binding bridges this by writing a Fortran `a(ni, nj)`
with the on-wire descriptor **shape and strides reversed** to
`[nj, ni]` / `[ni, 1]`. The consequences are deliberate and important:

- **Fortran → Tensogram → Fortran round-trips are bit-identical.** What
  you encode as `a(ni, nj)` decodes back as `(ni, nj)`.
- **A NumPy / C / xarray / Zarr reader sees the transpose** — shape
  `(nj, ni)`, with `arr[j-1, i-1] == a(i, j)`.

If you exchange `.tgm` data between Fortran and other languages, account
for that transpose (or transpose on one side). This is the single most
common source of cross-language confusion.

The descriptor that the binding writes is that of a **row-major** array of the
reversed shape: its bytes are in `byte_order` (the host's), and its `strides`
are in **elements**, not bytes (`[ni, 1]`). A descriptor JSON that you write
yourself follows the same rules: the buffer is row-major for the `shape` you
give, in `byte_order`, with element strides.

## Install and link

The binding links the system `libtensogram` discovered through
**pkg-config** (`tensogram.pc`), shipped by `cargo cinstall -p
tensogram-ffi` and by the [release tarballs](c-api.md). CMake is the
build system of record; an `fpm` manifest is also provided.

### CMake (recommended)

```bash
cmake -S fortran -B build/fortran
cmake --build build/fortran
ctest --test-dir build/fortran --output-on-failure
```

`fortran/CMakeLists.txt` discovers the FFI with
`pkg_check_modules(... IMPORTED_TARGET tensogram)` and exposes a
`tensogram_f` static library plus the `tensogram` Fortran module. For a
non-default FFI prefix, point pkg-config at it first:

```bash
export PKG_CONFIG_PATH="$HOME/.local/lib/pkgconfig:$PKG_CONFIG_PATH"
```

In your own project:

```cmake
find_package(PkgConfig REQUIRED)
pkg_check_modules(TENSOGRAM REQUIRED IMPORTED_TARGET tensogram)

# The binding is one preprocessed module source (tensogram.F90) plus the
# per-rank include templates beside it (src/tgm_*.inc). The simplest
# integration is to compile it into your own target and link the C ABI
# (the .F90 is preprocessed automatically; the .inc files resolve from src/):
add_executable(my_app /path/to/tensogram/fortran/src/tensogram.F90 my_app.f90)
target_link_libraries(my_app PRIVATE PkgConfig::TENSOGRAM)

# Alternatively, if you have the repository checked out, build the binding's
# own library target and link that (it propagates the .mod path and the C ABI):
#   add_subdirectory(/path/to/tensogram/fortran tensogram_fortran)
#   target_link_libraries(my_app PRIVATE tensogram_f)
```

### fpm

fpm has no native pkg-config integration, so inject the flags:

```bash
cd fortran
fpm build \
    --flag      "$(pkg-config --cflags tensogram)" \
    --link-flag "$(pkg-config --libs   tensogram)"
```

### Plain gfortran

```bash
gfortran -std=f2018 fortran/src/tensogram.F90 my_app.f90 \
    $(pkg-config --cflags --libs tensogram) -o my_app
```

The `.F90` (capital F) is preprocessed automatically; keep the
`src/tgm_*.inc` templates beside it.

### Fortran standard

The binding **library** is Fortran 2008 and builds clean under
`-std=f2008 -Wall -Wextra -Werror` (the rank-generic surface uses explicit
per-rank specifics, not the F2018 assumed-rank + `SELECT RANK`). The
examples above use `-std=f2018` for one reason: the handle types pair a
`final` procedure with default initialization (the RAII / null-safety
design), and **gfortran** emits an `f08/0011` advisory wherever such a type
is used as a *local variable* under `-std=f2008` — which includes your own
application code. That construct is valid Fortran 2008; the advisory is a
gfortran diagnostic that `-Werror` would promote to an error. So if you
compile your application with `-std=f2008`, either drop `-Werror`, or use
`-std=f2018` / `-std=gnu`. (The library itself has no such locals and stays
warning-clean, which is what the CI `fortran-f2008-check` gate verifies.)

## Quick start

```fortran
program demo
   use, intrinsic :: iso_c_binding, only : c_float, c_int8_t, c_int
   use tensogram
   implicit none

   real(c_float)                  :: field(100, 200)
   real(c_float),    allocatable  :: out(:,:)
   integer(c_int8_t), allocatable :: wire(:)
   type(tensogram_buffer)  :: buf
   type(tensogram_message) :: msg
   integer(c_int) :: err

   call random_number(field)

   ! Encode -> Rust-owned bytes (lossless: encoding/compression "none").
   ! `tensogram_encode` is generic over dtype and rank.
   call tensogram_encode(field, buf, err)
   call tensogram_check(err, 'encode')

   ! Copy the wire bytes out, then decode them back.
   call buf%as_array(wire)
   call tensogram_decode(wire, msg, err)
   call tensogram_check(err, 'decode')

   ! Extract object 1 -> a Fortran array shaped like the input.
   call tensogram_to_array(msg, 1, out, err)
   call tensogram_check(err, 'decode object')

   print *, 'bit-identical: ', .not. any(transfer(out, [0]) /= transfer(field, [0]))
end program demo
```

See [`examples/fortran/encode_decode.f90`](https://github.com/ecmwf/tensogram/blob/main/examples/fortran/encode_decode.f90)
for the fully annotated version.

## Ownership and non-copyable handles

`tensogram_buffer` (encoded bytes) and `tensogram_message` (a decoded
handle) own resources allocated by Rust. They are released automatically
by a `final` procedure at scope exit, or eagerly via `call buf%free()` /
`call msg%free()` (idempotent).

These handle types are **non-copyable**. Fortran cannot delete the
intrinsic assignment, so a `b = a` would alias the underlying handle and
free it twice. To make that mistake impossible to do silently, the types
define an `assignment(=)` that **aborts with `error stop`**:

```fortran
type(tensogram_message) :: a, b
b = a        ! ERROR STOP: tensogram_message is non-copyable ...
```

Pass handles **by reference** (the default), and let factory procedures
return them through `intent(out)` arguments (as `tensogram_decode` does).

## Error handling

Every fallible call returns a `tgm_error` code via an `intent(out)`
argument; `TGM_ERROR_OK` (= 0) is success. The named constants
(`TGM_ERROR_FRAMING`, `TGM_ERROR_OBJECT`, …) mirror the C `tgm_error`
enum.

```fortran
integer(c_int) :: err
call tensogram_decode(wire, msg, err)
if (err /= TGM_ERROR_OK) then
   write(*,*) 'decode failed: ', tensogram_last_error()
   ! ... handle / return ...
end if
```

- `tensogram_last_error()` returns the thread-local message from the most
  recent failing call.
- `tensogram_last_error_object_index()` returns the number of the object,
  counted from 1, whose hash is missing or wrong; 0 when the error is not
  about one object. Call it right after the failing call.
- `tensogram_strerror(err)` returns a static description of a code.
- `tensogram_check(err, context)` is a convenience guard: it is a no-op
  on success and prints `context` + the detail then `error stop`s on
  failure. Use it in examples and scripts; in library code prefer
  inspecting `err` yourself.

The codes the binding surfaces (see [Error Handling](error-handling.md)
for the full taxonomy):

| Code | Raised by, for example |
|------|------------------------|
| `TGM_ERROR_FRAMING` | decoding a buffer that is not a valid message |
| `TGM_ERROR_ENCODING` | encoding **non-finite** values (NaN / ±Inf are rejected by default) |
| `TGM_ERROR_OBJECT` | `tensogram_to_array` with a wrong dtype, wrong rank, or out-of-range object index |
| `TGM_ERROR_IO` | opening / reading a file that does not exist or cannot be read |
| `TGM_ERROR_HASH_MISMATCH` / `TGM_ERROR_MISSING_HASH` | `verify_hash = .true.` and the recorded digest disagrees / is absent |
| `TGM_ERROR_INVALID_ARG` | an unknown option value, `lens` that do not fit `data`, or a NUL inside a string |

Some arguments are checked by the Fortran layer before the C library is
called (`lens`, NUL characters, parallel arrays of different lengths, an
out-of-range object index). Such a refusal sets `err` only:
`tensogram_last_error()` still holds the message of an earlier failure,
if there was one.

The binding never aborts on these (only the deliberate non-copyable
handle guard and `tensogram_check` use `error stop`). The metadata
getters do not raise: a missing key returns the supplied default (or an
empty string).

### Strings

A Fortran string is passed to the C library as a NUL-terminated string, so
a NUL inside one would cut it short without a word. The binding refuses it
instead, for every string that goes to C: paths, remote sources and storage
options, metadata JSON, and the names of hashes, codecs, mask methods and
validation levels. You get `TGM_ERROR_INVALID_ARG`; `tensogram_is_remote_url`
answers `.false.`; a metadata lookup, which has no error code, finds
nothing.

One closing `c_null_char` is allowed, so `path // c_null_char` works as
`path` does. Trailing blanks after it are ignored.

## Decoding options

`tensogram_decode` accepts two optional logicals:

- `verify_hash` (default `.false.`) — when `.true.`, verifies the
  per-object xxh3 digest. Off by default to match the core library
  (most transports already provide integrity); enable it for end-to-end
  checks.
- `native_byte_order` (default `.true.`) — convert decoded bytes to the
  host byte order. Leave it true unless you want raw wire-order bytes.

`tensogram_decode_object`, `tensogram_decode_with_masks` and
`tensogram_file_decode_message` take the same two. `tensogram_decode_range`
has no `verify_hash`.

## What is available now

| Procedure | Purpose |
|---|---|
| `tensogram_encode(a, buf, err [, metadata_json, hash, encoding, filter, compression])` | Encode an array into a one-object message — **generic** over dtype and rank |
| `tensogram_decode(wire, msg, err [, verify_hash, native_byte_order])` | Decode wire bytes into a message handle |
| `tensogram_num_objects(msg)` | Number of decoded objects |
| `tensogram_simple_packing_compute_params(a, bits_per_value, reference_value, binary_scale_factor, err [, decimal_scale_factor])` | Parameters of `simple_packing` for a `real32` or `real64` array — **generic** over kind and rank |
| `tensogram_object_ndim(msg, iobj)` | Rank of object `iobj` (1-based) |
| `tensogram_object_shape(msg, iobj)` | Extents in Fortran (column-major) order |
| `tensogram_object_dtype(msg, iobj)` | dtype string (e.g. `"float32"`) |
| `tensogram_to_array(msg, iobj, out, err)` | Copy an object into a Fortran array — **generic** over dtype and rank of `out` |
| `tensogram_file_open/create(path, file, err)` | Open / create a `.tgm` file |
| `tensogram_file_message_count(file, n, err)` | Number of messages in the file |
| `tensogram_file_append(file, a, err [, metadata_json, hash, encoding, filter, compression])` | Encode `a` and append it as a message — **generic** over dtype and rank |
| `tensogram_file_decode_message(file, index, msg, err [, verify_hash, native_byte_order])` | Decode message `index` (1-based) |
| `tensogram_file_read_message(file, index, buf, err)` | Read raw message bytes at `index` |
| `tensogram_meta` + `%add_string` / `%add_int` / `%add_real` / `%base_json` | Build per-object application metadata (JSON-escaped) |
| `tensogram_message_metadata(msg, meta, err)` | Extract a metadata handle from a decoded message |
| `tensogram_metadata_get_string(meta, key)` | Look up a string by dot-notation key (empty if absent) |
| `tensogram_metadata_get_int(meta, key, default)` / `_get_float(meta, key, default)` | Look up an int / float by key (`default` returned if absent) |
| `tensogram_streaming_encoder_create(path, enc, err [, metadata_json, hash])` | Open a streaming encoder (writes a message progressively to a file) |
| `tensogram_streaming_encoder_write(enc, a, err [, encoding, filter, compression])` | Append one object to the stream — **generic** over dtype and rank |
| `tensogram_streaming_encoder_set_footer_metadata(enc, metadata_json, err)` | Merge message-level annotations into the footer metadata frame |
| `tensogram_streaming_encoder_count(enc)` / `_finish(enc, err)` / `enc%free()` | Objects written so far / finalise (footer + close) / release |
| `buf%as_array(out)` / `buf%size()` / `buf%free()` | Buffer access and release |
| `file%close()` | Close a file handle (also automatic at scope exit) |
| `tensogram_check` / `tensogram_last_error` / `tensogram_strerror` | Error helpers |

`tensogram_encode`, `tensogram_to_array`, `tensogram_file_append`, and
`tensogram_streaming_encoder_write` are generic interfaces over **dtype**
(`real32`, `real64`, `int32`, `int64`) and **rank** (`0`–`7`). The dtype is
resolved from the array's type/kind, the rank from the array itself (ranks
above 7 are unsupported and fail to compile). A dtype mismatch on decode
returns `TGM_ERROR_OBJECT`.
(`int8`/`int16`/`complex`/`float16` are follow-ups — Fortran has no
native unsigned or half/complex-as-pair mapping.)

## Working with files

`tensogram_file` is an RAII handle for a multi-message `.tgm` file (the
common "append forecast steps" pattern). Like the buffer/message handles
it is non-copyable and closes automatically at scope exit (or eagerly via
`call f%close()`). Message indices are **1-based**.

```fortran
type(tensogram_file)    :: f
type(tensogram_message) :: msg
real(c_float)              :: field(ni, nj)
real(c_float), allocatable :: out(:,:)
integer(c_int) :: err, n, step

call tensogram_file_create('forecast.tgm', f, err)
do step = 1, nsteps
   ! ... fill field ...
   call tensogram_file_append(f, field, err)      ! one message per step
end do
call f%close()

call tensogram_file_open('forecast.tgm', f, err)
call tensogram_file_message_count(f, n, err)       ! n == nsteps
do step = 1, n
   call tensogram_file_decode_message(f, step, msg, err)   ! random access
   call tensogram_to_array(msg, 1, out, err)
end do
call f%close()
```

See [`examples/fortran/file_api.f90`](https://github.com/ecmwf/tensogram/blob/main/examples/fortran/file_api.f90).

## Simple packing

[`simple_packing`](../encodings/simple-packing.md) takes `float32` and
`float64` objects, and a `float32` object decodes to a `real(c_float)` array
with `tensogram_to_array`. The generic `tensogram_encode` cannot set the number
of bits, so pass a full descriptor to `tensogram_encode_with_options` (or
`tensogram_file_append_with_options`):

```fortran
real(c_float)             :: field(100, 10)
integer(c_int8_t)         :: raw(4 * size(field))
integer(c_size_t)         :: lens(1)

raw = transfer(field, raw)
lens(1) = size(raw)
! The wire shape is row-major: [10, 100].
call tensogram_encode_with_options(                                      &
   '{"descriptors":[{"type":"ntensor","ndim":2,"shape":[10,100],'     // &
   '"strides":[100,1],"dtype":"float32","encoding":"simple_packing",' // &
   '"filter":"none","compression":"none","sp_bits_per_value":16}]}',     &
   raw, lens, buf, err)
```

The encoder computes the other parameters. To compute them yourself:

```fortran
call tensogram_simple_packing_compute_params(field, 16, reference_value, &
                                             binary_scale_factor, err)
```

`reference_value` is `real(c_double)` and `binary_scale_factor` is
`integer(c_int32_t)`. `real32` and `real64` arrays with the same values give the
same parameters. See
[`examples/fortran/simple_packing.f90`](https://github.com/ecmwf/tensogram/blob/main/examples/fortran/simple_packing.f90).

## Application metadata and compression

The encoding pipeline is configurable per call: pass `encoding`, `filter`,
and/or `compression` (default `"none"`). Use a **lossless** codec
(`"zstd"`, `"lz4"`, `"szip"`, `"blosc2"`) to keep round-trips bit-exact.

Per-object application metadata (names, units, namespaced vocabularies)
is built with the zero-dependency `tensogram_meta` builder, which
JSON-escapes keys and values for you, and read back with the dot-notation
getters (which search the `base[i]` entries, then `_extra_`).

```fortran
type(tensogram_meta)     :: m
type(tensogram_buffer)   :: buf
type(tensogram_message)  :: msg
type(tensogram_metadata) :: meta
integer(c_int) :: err

call m%add_string('name', 'temperature')
call m%add_string('units', 'K')
call m%add_int('level', 850_c_int64_t)

call tensogram_encode(field, buf, err, &
                      metadata_json = m%base_json(), compression = 'zstd')

! ... decode into msg ...
call tensogram_message_metadata(msg, meta, err)
print *, tensogram_metadata_get_string(meta, 'name')          ! temperature
print *, tensogram_metadata_get_int(meta, 'level', -1_c_int64_t)  ! 850
```

The `metadata_json` argument of `tensogram_encode` / `tensogram_file_append`
accepts either the builder's fragment (`m%base_json()`) or a complete JSON
object such as `'{"base":[{...}]}'` (the same shape the streaming encoder's
`metadata_json` takes) — both produce the same message.

The library remains vocabulary-agnostic: `tensogram_meta` just builds the
`base` JSON; the meaning of the keys is the application's concern.

## Streaming encoder

For producers that emit objects incrementally, `tensogram_streaming_encoder`
writes a single multi-object message to a file **progressively** — the
preamble and header metadata on create, one data-object frame per
`_write`, and the footer + postamble on `_finish` — without buffering the
whole message. The handle is non-copyable; `enc%free()` (and the
finalizer) only release the handle, so **call `_finish` for a valid
file** before freeing.

```fortran
type(tensogram_streaming_encoder) :: enc
integer(c_int) :: err, obj

call tensogram_streaming_encoder_create('out.tgm', enc, err)
do obj = 1, nobj
   ! ... fill field ...
   call tensogram_streaming_encoder_write(enc, field, err, compression='zstd')
end do
call tensogram_streaming_encoder_finish(enc, err)   ! footer + close
call enc%free()
```

The result is one message with `nobj` objects; reopen it with
`tensogram_file_open` + `tensogram_file_decode_message` and pull each
object out with `tensogram_to_array`. See
[`examples/fortran/streaming.f90`](https://github.com/ecmwf/tensogram/blob/main/examples/fortran/streaming.f90).

Facts known only once the objects are written — how many fields had
data, an observed range, a final status — go into the footer metadata
frame:

```fortran
call tensogram_streaming_encoder_set_footer_metadata(enc, '{"status":"complete"}', err)
call tensogram_streaming_encoder_finish(enc, err)
```

A key given here replaces the one of the `metadata_json` passed to
`_create`, and readers of the finished message get the new value. The
keys `_reserved_`, `base`, `_extra_` and `extra` give
`TGM_ERROR_METADATA`. See
[Metadata known at the end of a stream](../format/wire-format.md#metadata-known-at-the-end-of-a-stream)
and `examples/fortran/footer_metadata.f90`.

Planned next: the async surface (deferred).

## Frame walker and message header

Two procedures describe a message's *structure* without decoding a
payload or a byte of CBOR — `tensogram_message_header_read` for the
24-byte envelope and `tensogram_frames` for a lazy walk over its frames.
Both take the bytes of **one** message (use `tensogram_scan` on a
multi-message buffer and pass each slice):

```fortran
type(tensogram_message_header) :: hdr
type(tensogram_frame_iterator) :: it
type(tensogram_frame)          :: fr
integer(c_int8_t), allocatable :: payload(:)
integer(c_int) :: err
logical :: found

call tensogram_message_header_read(wire, hdr, err)
call tensogram_check(err, 'message_header_read')
print *, hdr%version(), hdr%total_length(), hdr%has_header_index()

call tensogram_frames(wire, it, err)         ! takes its own copy of `wire`
call tensogram_check(err, 'frames')
do
   call it%next(fr, found, err)
   if (.not. found) exit
   payload = fr%payload()                    ! an independent copy
   print *, fr%frame_type(), fr%offset(), fr%length(), size(payload), &
            fr%has_hash()
end do
if (err /= TGM_ERROR_OK) print *, 'malformed: ', tensogram_last_error()
call it%free()
```

- `tensogram_frame` is a plain **value**: freely copyable, owns nothing to
  release, and readable after both the iterator and the message buffer are
  gone (its `%payload()` bytes were copied out).
- `tensogram_frame_iterator` is a **non-copyable handle** like every other
  handle in this binding. It keeps a private copy of the message, so your
  array may be modified or deallocated while the walk continues. Release
  it with `%free()` (the finalizer does the same at scope exit).
- `%offset()` is a **1-based** index, matching `tensogram_scan`: the frame
  occupies `wire(offset : offset + length - 1)`. `%payload()` is the
  frame's *content*, with the 16-byte frame header and the type-specific
  footer (20 bytes for `TGM_FRAME_TYPE_NTENSOR`, 12 otherwise) stripped.
- A `.false.` `found` ends the loop for both of the C ABI's stop
  conditions; the optional `err` is the only place they differ —
  `TGM_ERROR_OK` for a clean end, `TGM_ERROR_FRAMING` for a malformed
  chain, `TGM_ERROR_INVALID_ARG` for a dead cursor (`%next` after
  `%free`).
- The eight `hdr%has_*()` predicates name the optional frames. They are
  exact for a buffered message; for a streaming one only
  "frame present ⇒ flag set" holds, and `%total_length()` may be `0`.

`TGM_FRAME_TYPE_HEADER_METADATA` … `TGM_FRAME_TYPE_NTENSOR` are exported
for `SELECT CASE` on `fr%frame_type()` (there is no parameter for the
reserved type 4). The full cross-language contract is in
[Frame Introspection](frame-introspection.md); see
[`examples/fortran/frame_walker.f90`](https://github.com/ecmwf/tensogram/blob/main/examples/fortran/frame_walker.f90)
for a runnable tour.

## Reading a remote `.tgm`

`tensogram_file_open_remote` opens an S3 / GCS / Azure / HTTP source
**synchronously** and hands back an ordinary `tensogram_file`, so the
whole file API above works unchanged and `file%close()` closes it as
usual:

```fortran
type(tensogram_file) :: f
integer(c_int) :: err

if (tensogram_is_remote_url(source)) then
   ! No storage options: the short form.
   call tensogram_file_open_remote(source, f, err)
   ! With backend options — parallel key / value arrays:
   call tensogram_file_open_remote(source, ['aws_region'], ['eu-west-1'], &
                                   f, err, bidirectional = .true.)
else
   call tensogram_file_open(source, f, err)     ! a path, not a URL
end if
call tensogram_check(err, 'open')
```

`tensogram_is_remote_url` recognises `s3`, `s3a`, `gs`, `az`, `azure`,
`http` and `https` (case-insensitively); plain paths and `file://` URLs
are not remote. `tensogram_file_open` takes **paths only**, not URLs: if
your `source` may be a `file://` URL, remove the prefix first, as in
`source(len('file://') + 1:)`. (A library built with the `remote` feature
also opens `file://` URLs through `tensogram_file_open_remote`.)
`bidirectional` (default `.true.`) selects the meet-in-the-middle remote
scan.

`err` is `TGM_ERROR_INVALID_ARG` when `keys` and `values` have different
lengths (the C ABI takes one option count for both), and
`TGM_ERROR_REMOTE` for an unparseable URL, a missing object, a rejected
storage option, or a transport failure.

> **The C library must be built with the opt-in `remote` Cargo feature**
> — it is **not** in the published C-API tarballs. Without it,
> `tensogram_is_remote_url` answers `.false.` for *every* input and
> `tensogram_file_open_remote` returns `TGM_ERROR_REMOTE` with a
> `tensogram_last_error()` message naming `--features=remote`. Argument
> validation runs before that check, so a genuine mistake is reported as
> a mistake in either build. See
> [C API — synchronous remote access](c-api.md#synchronous-remote-access-opt-in-remote-feature).

## Typed enums and the full encode options

The dtype / byte-order **string** getters are unchanged; each now has a
`SELECT CASE`-able companion returning a `TGM_DTYPE_*` /
`TGM_BYTE_ORDER_*` code:

```fortran
integer(c_int) :: dt, err

dt = tensogram_object_dtype_enum(msg, 1, err)      ! `err` is optional
select case (dt)
case (TGM_DTYPE_FLOAT32) ; print *, '4 bytes per element'
case (TGM_DTYPE_FLOAT64) ; print *, '8 bytes per element'
end select
```

An enum result has no spare code for failure, so an out-of-range `iobj`
yields the **zero variant** (`TGM_DTYPE_FLOAT16` /
`TGM_BYTE_ORDER_LITTLE`) and sets the optional `err` to
`TGM_ERROR_INVALID_ARG` — pass `err` (or check
`tensogram_num_objects`) when the index is not already known good.

Three `*_with_options` procedures expose the full encode-side option set,
including where the aggregate hash frame goes and which codec backend to use.
Every argument after `err` is optional and defaults to the library default:

```fortran
integer(c_int8_t), allocatable :: data(:)
integer(c_size_t) :: lens(1)
type(tensogram_buffer) :: buf
integer(c_int) :: err

data    = transfer(field, [0_c_int8_t], size(field) * 4)
lens(1) = int(size(field) * 4, c_size_t)
call tensogram_encode_with_options(descriptors_json, data, lens, buf, err, &
        hash = 'xxh3',                                                     &
        aggregate_hash = TGM_AGGREGATE_HASH_POLICY_BOTH,                   &
        compression_backend = TGM_COMPRESSION_BACKEND_PURE)
```

| Procedure | Target |
|---|---|
| `tensogram_encode_with_options(metadata_json, data, lens, buf, err, …)` | a buffer |
| `tensogram_file_append_with_options(file, metadata_json, data, lens, err, …)` | an open file |
| `tensogram_streaming_encoder_create_with_options(path, enc, err, …)` | a streaming encoder |

These take raw bytes rather than a typed array: `metadata_json` is the
full `{"descriptors":[…]}` envelope, `data` is every object's element
bytes **concatenated**, and `lens(k)` is object *k*'s byte length (so
`num_objects == size(lens)` and `sum(lens) == size(data)`). A negative
length, one longer than what is left of `data`, or lengths that do not add
up to `size(data)` give `TGM_ERROR_INVALID_ARG`, and nothing is encoded or
appended. The same holds for `tensogram_encode_pre_encoded` and
`tensogram_encode_with_masks`. The generic
`tensogram_encode` / `tensogram_file_append` remain the convenient path
when you do not need these knobs.

`TGM_AGGREGATE_HASH_POLICY_HEADER` and `..._BOTH` are **buffered-mode
only**: the streaming constructor rejects them with `TGM_ERROR_ENCODING`,
because a streaming writer emits its header before any data object exists.
A value that is none of the `TGM_AGGREGATE_HASH_POLICY_*` or
`TGM_COMPRESSION_BACKEND_*` constants gives `TGM_ERROR_INVALID_ARG`.
Verify where the frame actually landed with the frame walker above.

## Edge cases

The binding fails gracefully rather than crashing:

- **Zero-size tensors** (e.g. `real :: a(0)`) encode and round-trip to a
  zero-size array.
- **Out-of-range object indices** (`< 1` or `> num_objects`) return
  `TGM_ERROR_OBJECT` from `tensogram_to_array`; the raw accessors
  (`tensogram_object_dtype` / `_ndim` / `_shape`) return an empty / zero
  result for an out-of-range index rather than aborting.
- **Empty or truncated wire buffers** decode to a non-`OK` error with
  `tensogram_last_error()` populated, never a crash.
- **Zero-object messages** (e.g. a streamed message finished with no
  writes) are valid and decode to `num_objects == 0`.
- **Unicode (raw UTF-8) and long strings** in metadata survive the
  builder / JSON escaper / decode / getter round-trip byte-for-byte.

## Build and test

```bash
make fortran-build      # CMake configure + build
make fortran-test       # ctest
```

The test suite covers bit-identical round-trips across dtypes and ranks,
the file API, application metadata, lossless-compression round-trips, the
streaming encoder, the error path, and the non-copyable guard (a negative
test). Cross-language
parity tests assert the column-major contract in **both directions**
against a C/C++ reader/writer, and **both directions** against Python /
NumPy (when a Python with the `tensogram` package is present).

## See also

- [C API](c-api.md) — the ABI the binding sits on.
- [Frame Introspection](frame-introspection.md) — the language-neutral
  contract behind `tensogram_frames` / `tensogram_message_header_read`.
- [Objects and Dtypes](../concepts/objects.md) — strides and layout.
