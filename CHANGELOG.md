# Changelog

All notable changes to this project will be documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

## [0.26.0] - 2026-12-28

This release corrects errors that returned or stored wrong values without an error
message, 0.25.0 included. **Read
[Check data from older releases](docs/src/guide/files-of-older-releases.md) to find
out whether your data is concerned.** The most important one: a partial read of
`blosc2` data could return the values of another block.

**What changes for you:**

- Python and TypeScript refuse arrays whose type does not fit the `dtype`, and
  Python refuses masked values unless `allow_nan=True`, which stores them as NaN.
- Missing values are NaN everywhere: masked arrays, earthkit fields, anemoi output
  and GRIB fields. `simple_packing` takes them.
- GRIB support is built on ECMWF's official ecCodes package. The published packages
  contain no GRIB support, as before.
- `compression: "szip"` needs no further settings.

**File format.** Wire format version 3, unchanged. 0.25.0 reads the files of this release. Its own errors still apply then, above all the wrong partial reads of `blosc2` data. Files of `tensogram-zarr` hold a new metadata key,
`_tensogram_path`.

### Fixed — wrong values in partial reads of blosc2 data

- A partial read (`decode_range`, or a selection in xarray or dask) of `blosc2` data
  returned another block, without an error, when it started inside a blosc2 block,
  reached into the next, and the stored items that it touched, from the first to the
  last, were as many as that next block holds. With the default settings a block holds
  65,536 stored items; other codecs, levels and packed bit counts give other lengths,
  for example 32,768 values, or about 87,380 values of 12 bits. The last block can be
  shorter.
- This concerns 0.24.0 and 0.25.0, and probably all earlier releases, also when they
  read files of this release. The files are intact, and complete reads are right.
  Read parts of `blosc2` data again.

### Changed — arrays must fit the dtype (Python, TypeScript)

- Python and TypeScript refuse an array whose type does not fit the dtype. Up to
  0.25.0 an array only had to be as wide as the dtype. So `int32` values under
  `float32` were stored bit for bit and read back as other numbers (about 1e-45), with
  no error. Now `encode`, `append` and the streaming encoders raise `ValueError`
  (Python) or `InvalidArgumentError` (TypeScript), naming the array type and the
  dtype. Convert the array or correct the dtype. Raw bytes (`bytes`, `uint8` and
  `int8` arrays, `Uint8Array`, `Int8Array`, `Uint8ClampedArray`, `DataView`) still fit
  every dtype. Give `float16` and `bfloat16` values as `uint16` (TypeScript also takes
  a `Float16Array` for `float16`), and complex values as their float parts. Write such data again; the page on older releases says when the values can still be recovered.
- Python takes only bytes and arrays. Up to 0.25.0 a list of small integers was stored
  as one byte per number under any dtype, so four integers under `float32` became one
  unrelated value. `encode`, `append` and the streaming encoders now take a `list`,
  `tuple` or `range` only under `uint8`; pass an array, for example `np.asarray(data,
  dtype=np.float32)`. The pre-encoded functions take only bytes: a buffer of plain
  bytes or a one-dimensional `uint8` array. A `memoryview` of `bool`, or of any format
  but `B`, `b` or `c`, is refused.

### Changed — masked NumPy arrays

- Python no longer stores what lies below the mask of a NumPy masked array. Up to
  0.25.0 `encode`, `append` and the streaming encoders stored the values under the
  mask as data, for example a netCDF fill value, which with `simple_packing` also
  destroyed the other values. Now, with `allow_nan=True`, masked values of float data
  are stored as NaN. Any other masked value raises `ValueError`, also in pre-encoded
  data and `compute_packing_params`: pass `np.ma.filled(a, value)`. An array without a
  masked value is stored as before. tensogram-earthkit and tensogram-anemoi no longer
  drop masks.

### Fixed — GRIB fields that were lost, refused or changed

- A GRIB message with several fields gives one object per field. Before, only the
  first was converted, without an error.
- A GRIB message with fewer values than grid points is now an error. Before, zeros
  filled the gap.
- Keys that ecCodes cannot compute are left out instead of being stored as zero bytes.
  With all keys, statistics count real values of 9999.
- Reduced Gaussian grids (classic and octahedral, GRIB1 and GRIB2) and reduced
  latitude/longitude grids can be converted, with shape `[number of points]`. No
  earlier release could convert them.
- `to-grib` no longer returns pressure-level fields with level 0, or the total
  precipitation rate as an unknown parameter. Model levels (`pv`), layer bounds,
  fractional levels, bitmaps, the shape of the Earth and IEEE double precision are
  kept.
- Fields stored column by column or in alternating rows are 1-D instead of a wrong
  `[Nj, Ni]`.
- `to-grib` keeps the ensemble member, mean, spread and probability keys, statistics
  intervals, forecast time units, background process, data cut-off times, seconds and
  significance of the reference time, and local tables version. Convert files from
  0.25.0 or earlier again to get these keys.
- `to-grib` rebuilds GRIB1 accumulations, maxima and other statistics instead of
  refusing them.

### Changed — GRIB with the official ecCodes

- GRIB uses ECMWF's official `eccodes` crate. By default ecCodes 2.50.2 is built from
  source, with its definitions and samples inside the library. The build needs Git, a
  network, CMake, Python 3, a C++17 compiler, libclang and the development files of
  OpenJPEG and libpng. Thanks to Vlad Pankratov.
- New feature `system` of `tensogram-grib` (with default features off), and
  `grib-system` of the command line and the Python bindings: use an installed ecCodes,
  2.46.0 or newer, built with MEMFS and threads, and eckit. An unsuitable library is
  refused.
- GRIB support needs Rust 1.90. Everything else still needs 1.88.
- `cargo install tensogram-cli --features grib` puts the libraries of its ecCodes in
  `lib/tensogram-cli/<version>` of the install root; the program works without its
  build folder, and no search path for libraries leads there.
- Rust: `GribError::EcCodes` now holds `eccodes::Error`, so error texts differ, and there is a new `GribError::UnsuitableLibrary`. The text
  names `ECCODES_DEFINITION_PATH` and its relatives when one is set.
- With the newer definitions, `bitmapPresent` is no longer stored for fields without a
  bitmap, and some fields gain `mars.timespan`.
- GRIB missing points are NaN. `convert-grib` stores NaN where a bitmap or complex
  packing marks a point as missing (releases up to 0.25.0 stored 9999), and allows NaN
  for such messages by itself. `to-grib` writes NaN as missing points with a bitmap.
  With `simple_packing` the parameters are computed from the valid values.
- `convert-grib` refuses a GRIB message whose bitmap does not fit its grid, instead of
  reading past it. Converting is 10 to 25 % slower, because each message is checked
  for what the way back needs.
- `to-grib` rebuilds `regular_ll`, `regular_gg`, `reduced_gg` and `reduced_ll` grids
  only, and checks each rebuilt message. Other grids, which it wrote wrongly without
  an error, are now refused, as are product templates and local definitions that it
  cannot rebuild.

### Added — GRIB from standard input

- `tensogram convert-grib -` reads standard input; `/dev/stdin` works too.

### Fixed — `cargo install tensogram-cli --features grib,netcdf`

- The published package builds with these features. 0.25.0 lacked the files of
  `tensogram doctor`, so the installation from crates.io failed. CI now builds from
  the packaged sources.

### Fixed — names and values in tensogram-zarr

- An array written through `TensogramStore` is read back under its path in the store,
  in its groups. Before, an array without a `name` attribute came back as
  `object_<index>`, so `xarray.Dataset.to_zarr` renamed variables and coordinates. The
  path is stored in `base[i]["_tensogram_path"]`; the `name` attribute is kept but no
  longer renames an array written by the store. Files without the key are read as
  before.
- Creating a group or an array inside an array, such as `create_group("g/x/c",
  overwrite=True)` where `g/x` is an array, no longer destroys that array's values.
  Zarr deleted its chunks before it rejected the call, so the file got fill values,
  and `create_hierarchy(overwrite=True)` even reported success. Now the values stay
  and the call raises; `del root["g/x/c"]` there deletes nothing.
- In mode `"a"`, new values for a nested array that the file already holds are
  refused. A duplicate-name suffix no longer hides another object. A stored path is
  limited to 32 names and 1024 bytes of UTF-8.
- tensogram-zarr could not open complex arrays.

### Fixed — fields and names in xarray

- A field with two or more dimensions named like a coordinate (`pressure`, `level`,
  `latitude`, …) opens as a data variable when its dimensions have no names, instead
  of raising `ValueError`. With names for all dimensions (in the file or through
  `dim_names=`) it stays a coordinate. A data variable with the name of a coordinate,
  or such a field with the name of a dimension, gets `_field` appended, with a
  warning.
- Files written by the Zarr store open with their array names. An object with no other
  name takes the last part of `_tensogram_path`, and data variables of one name at
  different paths take their whole path (`a_t`, `b_t`). Coordinates that differ
  between Zarr groups, or are too large to compare (over 256 MiB), are data variables
  named by their path, with a warning. A `DimensionGuessWarning` says when one group's
  coordinate labels another group's field. `_tensogram_path` is not shown as an
  attribute or used to stack objects.

### Added — simple_packing with missing values

- With `allow_nan` / `allow_inf`, `simple_packing` computes its parameters from the
  values that are not missing, in every language. NaN and ±Inf come back in their
  places. The wire format does not change, and release 0.25.0 reads these messages.
- `tensogram-anemoi`: new output option `allow_nan`, on unless the run sets
  `allow_nans: false`. NaN and masked values are stored and read back as NaN. Before,
  a step with NaN failed.
- `tensogram-anemoi` needs `anemoi-inference>=0.8,<0.11`. It declared 0.4, but could not be loaded with 0.6.

### Changed — missing values in tensogram-earthkit

- `tensogram-earthkit` writes fields with missing values. `allow_nan` is on by
  default: NaN, and masked values in float arrays, are stored in a mask and read back
  as NaN. `allow_nan=False` refuses them. Before, such a field could not be written.
- The `tensogram` encoder for earthkit-data raises `TypeError` for an option it does
  not take (such as `check_nans`, `metadata`, `template` or a misspelled name) instead
  of ignoring it.
- A field of an xarray dataset with masked Dask chunks keeps its mask. Before, the
  value below the mask was stored.

### Added — default settings for szip

- `compression: "szip"` no longer needs `szip_rsi`, `szip_block_size` and
  `szip_flags`. The buffered, streaming and asynchronous encoders and the file append,
  in every language, use 128, 16 and 8 for those you leave out, and write them into
  the file. The wire format does not change. `encode_pre_encoded` and decoding still
  need all three.
- The error for `simple_packing` without `sp_bits_per_value` says to add it.
- The Python examples and complete Rust programs of the READMEs run as printed, and
  `make doc-examples` runs them. The Zarr example of the main README used
  `TensogramStore.open_dir`, which does not exist.
- The compression guide says which flags and sample widths libaec needs to read an
  `szip` payload, and that unencoded big-endian values need `AEC_DATA_MSB` to
  compress.

### Added — footer metadata

- `set_footer_metadata` on the streaming encoders (Rust, C, C++, Python including
  `AsyncStreamingEncoder`, TypeScript `setFooterMetadata`, Fortran): message metadata
  known only at the end of a stream goes into the footer metadata frame. A key given
  there replaces the header's value of the same name, and readers of a finished
  message get it. The keys `_reserved_`, `base`, `_extra_` and `extra` are refused.
  The wire format is unchanged, and 0.25.0 reads such messages. Thanks to James
  Hawkes.

### Fixed — Python crashes and hangs around the asynchronous functions

- A program that used `AsyncTensogramFile` or `AsyncStreamingEncoder` could abort or
  segfault while Python shut down, after its own work was done (CPython up to 3.13.7).
  Shutdown now waits for results that are being handed to an event loop and hands over
  none after that; a finaliser that calls these functions later gets `RuntimeError`.
  It does not wait for calls that are still running.
- In a process forked after its parent had used these functions, a call never ended.
  It now raises `RuntimeError`.
- In a subinterpreter, these functions could break the main interpreter. They now
  raise `RuntimeError` there.
- On free-threaded CPython 3.14, a process that is forked during or just after such a
  call can crash or hang inside Python itself (CPython issue 164797).

### Fixed — crashes and unreadable messages

- A partial read of the last values with blosc2 could fail for some bit counts.
- Reading `blosc2` data that holds a chunk of zeros crashed the program in some cases:
  a constant field in `simple_packing` whose packed size is no multiple of the item
  size (1003 values of 12 bits), and data over 256 MiB that starts with zeros. The
  files are intact: this release reads them. 0.25.0 still crashes on such files, also
  on new ones over 256 MiB.
- A stored hash of zero is reported as a hash.
- Encoding values with a descriptor that still had the `masks` of an earlier message
  wrote a message that could not be read. The encoders now drop them and set them from
  the data. `encode_pre_encoded` is unchanged.

### Fixed — aborted streams in TypeScript

- An aborted `decodeStream` no longer looks complete. If the abort came while the
  stream was waiting for data, the iteration could end without an error, and the
  caller could take partial data for all of it. It now throws `signal.reason`.

### Changed — bad dimensions, strides, and input that was cut or rounded

- `encode`, `encodePreEncoded`, `append` and the streaming encoder refuse a bad
  dimension. `shape` and `strides` take whole numbers from 0 to
  `Number.MAX_SAFE_INTEGER`, and `ndim` must be the length of `shape`. A `bigint`, a
  number above that limit, or an `ndim` off by a multiple of 2^32 was written before,
  giving a message that read wrongly or not at all. These are now
  `InvalidArgumentError`, as are negative and fractional values (before:
  `MetadataError`).
- `strides` are in elements everywhere; the guides say that data is row-major for
  `shape`, in `byte_order`.
- C (and so C++ and Fortran) refuses JSON integers outside -2^63 to 2^64-1 instead of
  making floats of them.
- C++ refuses JSON, paths and URLs that contain a NUL byte instead of cutting them.
- Rust: `decompress_range_sized` and `CompressionError::DecodedSizeMismatch.expected` use `u64` for the decoded size.
- The synchronous C API (and so C++ and Fortran) stored integers above 2^63-1 in
  metadata JSON as floats. They are now exact.
- On WebAssembly and other 32-bit builds, an `ndim` that matched the shape only in its
  lower 32 bits was accepted.

### Added — stored hashes in Python, the damaged object in Fortran

- Python `descriptor.hash` gives the stored hash; it was always `None`. Rust
  `TensogramFile` has `…_with_hashes` and `…_with_hash` readers.
- Fortran `tensogram_last_error_object_index()` gives the number of the object whose
  hash is wrong, from 1; 0 for none.

### Changed — Rust 1.100.1

- The project is built and linted with Rust 1.100.1. The oldest supported Rust is
  still 1.88.
- The `homepage` field is gone from the manifests of `tensogram-cli`,
  `tensogram-grib`, `tensogram-netcdf` and `tensogram-wasm`; it repeated
  `documentation`.
- `tensogram-wasm` no longer depends on `getrandom` 0.2, which it did not use.

### Documentation and tests

- The documentation workflow now uses the corrected addresses to create `latest/` on
  pushes to `main` and `stable/` on release tags. It reports an error if the server
  redirects or rejects the request.
- [Check data from 0.24.0 and earlier](docs/src/guide/files-of-older-releases.md)
  named too few cases for reading `szip` data in a browser, with Node.js, in
  Tensoscope or with the pure Rust library: packed 16-bit data and 16-bit or 32-bit
  integers can be affected too. 0.25.0 reads these intact files correctly.
- [Check data from older releases](docs/src/guide/files-of-older-releases.md) has a
  section on the errors up to 0.25.0.
- The pure Rust `szip` decoder is checked against streams that ecCodes wrote from
  ECMWF forecast fields (8, 12 and 16 bits).

## [0.25.0] - 2026-12-27

This release corrects errors that stored wrong values, lost data, or returned wrong
values without an error message. **Read
[Check data from 0.24.0 and earlier](docs/src/guide/files-of-older-releases.md)
to find out whether your data is concerned.** The sections on these errors come
first below.

**File format.** Files have wire format version 3, as those of 0.17.0 and later.
0.24.0 reads the files of this release, except these, which it refuses with an
error:

- `float32` data in `simple_packing`;
- `simple_packing` with `szip` at 0 bits, or at a bit count that is not a
  multiple of 8;
- empty arrays with `sz3`.

Releases up to 0.24.0 can also refuse large integers in metadata or descriptor
parameters in some languages. The reading errors that this release corrects, those
of `blosc2` masks among them, still apply when an older release opens a new file.

### Fixed — partial reads of szip data returned wrong values

- **What was wrong:** `decode_range`, and lazy slicing in xarray and dask, could
  return wrong values of `szip` objects, without an error. The wrong block offsets
  behind it did not affect a complete decode.
- **Which versions:** files written by releases 0.1.0 to 0.24.0 that compress
  with libaec (every binding but TypeScript/WASM, unless
  `TENSOGRAM_COMPRESSION_BACKEND=pure`). libaec records some
  `szip_block_offsets` too early.
- **Which data:** fields with constant areas (zero precipitation, a fixed value
  over sea). Smooth, noisy fields are usually not affected.
- **Existing files** are now read right. Parts of them are read more slowly,
  because the positions are found again in the compressed stream (100 MB field:
  up to about 130 ms for a part, against 6 ms; 840 ms for a complete decode).
- **To find affected files:** `tensogram validate` reports
  `szip_block_offsets_wrong`. **To repair them:**
  `tensogram reshuffle OLD.tgm -o NEW.tgm`.
- **New files** have right positions, written as fast as before, and say so with
  a new bit of the data object frame header, `SZIP_OFFSETS_EXACT` (bit 2,
  WIRE_FORMAT §6.5.7). 0.24.0 reads them, parts included, and clears the bit
  when it writes an object again.
- **`encode_pre_encoded`** and the streaming forms of it: your
  `szip_block_offsets` are trusted only with `"szip_block_offsets_exact": true`
  in the descriptor, which is stored as that bit and not as a parameter. Without
  it, partial reads are right but slower. The same holds for
  `decode_range_from_payload`, which is given no frame.
- Writing with libaec now refuses samples wider than `bits_per_sample` in some
  cases where it used to write a stream that nothing can read.
- The frame flag has a constant in every binding (Rust
  `DataObjectFlags::SZIP_OFFSETS_EXACT`, C and Fortran
  `TGM_FRAME_FLAG_SZIP_OFFSETS_EXACT`, C++ `frame_flag_szip_offsets_exact`,
  Python and TypeScript `FRAME_FLAG_SZIP_OFFSETS_EXACT`).
- Rust: `IssueCode::SzipBlockOffsetsWrong`,
  `tensogram_encodings::pipeline::{szip_stream_offsets,
  szip_intervals_to_reach}`, `tensogram_szip::{aec_interval_offsets,
  aec_next_interval}`.

### Fixed — wrong values with szip

All of these affect 0.24.0 and earlier. "Native" means the libaec library, the
default; "pure-Rust" means `szip-pure` (WebAssembly and TypeScript, builds
without libaec, or `TENSOGRAM_COMPRESSION_BACKEND=pure`).

**Damaged files: encode them again from the source.**

- `simple_packing` with `szip` stored wrong values, without an error, for most
  bit counts. Only 8, 16, 24 and 32 bits round-tripped. The values of other files
  cannot be recovered.
- The pure-Rust writer stored wrong values for 32-bit samples that do not
  compress (packed, `int32`, `uint32` or `float32`). The file does not show it:
  check such files against their source.
- `szip_flags` with `AEC_PAD_RSI` (32) gave wrong values on reading.

**Intact files that the pure-Rust reader read wrongly** now read correctly:
some data compressed with libaec (the default in native Tensogram builds and an
option in ecCodes), including 8-bit and shuffled data, packed 16-bit data and plain
16-bit or 32-bit integers; and signed 32-bit samples
(`AEC_DATA_SIGNED`) with large steps. Signed samples narrower than their
container are now sign-extended, as by libaec.

**Now refused**, when writing, reading and validating:

- `simple_packing` of more than 32 bits, or after the `shuffle` filter at a bit
  count other than 0, 8, 16, 24 or 32; reading a `simple_packing` object of another
  bit count that 0.24.0 wrote (new ones are stored as
  `simple_packing_aligned`, see above); unencoded, unshuffled elements of more
  than 4 bytes, or bitmasks.
- `szip_flags` containing 16 (`AEC_RESTRICTED`) or 32. The pure-Rust writer
  ignored 16. Such a file can hold the other errors listed here: encode it again
  from the source. If you no longer have the source, read the file with 0.24.0
  and the same library, and check the values before you use them.
- `szip_block_size` above 64 (possible with `AEC_NOT_ENFORCE`): libaec wrote
  past its buffer.

**Also fixed**

- `decode_range` of the pure-Rust reader failed in the last, partly filled
  reference sample interval and across two intervals.
- A damaged szip block offset beyond 32 bits made the pure-Rust reader on
  32-bit targets (WebAssembly) return values of another part of the array.
- On 32-bit targets, `simple_packing` data of more than 512 MiB was packed and
  unpacked at wrong positions.
- `decode_range` returned bytes that are not values for a range past the end of
  the array, and, natively, for a truncated szip stream. Both are errors now.
- An incomplete compressed stream from libaec is an error.
- `tensogram-encodings`: `bits_per_sample` must match the width of the samples
  (12 on 16-bit elements dropped four bits).
- `tensogram-szip`: `AEC_RESTRICTED` is 16, as in libaec, and `AEC_ALLOW_K13`
  is gone; 128 has no effect, as in libaec. A stream of 1 to 4 bit samples
  that the former version wrote with 128 uses the restricted options: read it
  with 16, or it can give wrong values without an error. `tensogram` wrote such
  samples only for `simple_packing` with 1 to 4 bits, which it refuses to read
  because those values are damaged anyway.

### Fixed — Python stored some NumPy arrays with their values in the wrong places

**Affected: every release, 0.1.0 to 0.24.0.** An array whose memory is
in Fortran order and not also in C order was written as it lies in memory, under
the shape of the array. That is what `a.T`, `np.asfortranarray(a)`, a swap or
reversal of all the axes, and many results of Fortran libraries and
`order="F"` reshapes give. `encode`, `TensogramFile.append`,
`StreamingEncoder.write_object` and `AsyncStreamingEncoder.write_object` were
affected, and so were the NaN and Inf masks written with them.

**There is no error and the file does not show it:** hashes and `validate`
pass. Check files against their source. The `tensogram-earthkit` encoder and
`tensogram-anemoi` hand over C-ordered arrays.

**Repair.** For data that is *known* to come from such an array, with the
array's own shape in the descriptor, this gives the array back, in 2, 3 or more
dimensions:

```python
fixed = x.ravel().reshape(x.shape, order="F")   # x: the decoded array
```

(With another shape in the descriptor, use the array's shape:
`x.ravel().reshape(shape_of_the_array, order="F")`.) Do not apply it to data
that was stored correctly: it scrambles it. Other permutations of the axes, such
as `np.transpose(a, (1, 0, 2))` of a C-ordered 3-D array, are contiguous in
neither order and raised an error, so they never reached a file. (Axes of length
1 change which permutations are contiguous; the formula holds for all that were
written.)

Now every array is stored in the order of its shape. What else changes:

- Strided, reversed, sliced and misaligned arrays are accepted. They raised
  "The given array is not contiguous or is misaligned", also in
  `compute_packing_params`.
- An array that is not in native byte order is converted (see the first section
  above). Some were read element by element as byte values.
- `encode_pre_encoded` and `write_object_pre_encoded` accept, of the NumPy
  arrays, only one-dimensional `uint8` ones. Other 1-D integer arrays were taken
  as one byte per element.
- `tensogram-zarr`: an array with `transpose` codecs was stored as the codecs
  left it, under the untransposed shape. The store now undoes them. To repair
  such a file, combine the orders of the codecs, first to last, into one:

  ```python
  order = list(range(x.ndim))
  for codec_order in orders:  # one for each transpose codec, as in `filters`
      order = [order[i] for i in codec_order]
  fixed = x.ravel().reshape([x.shape[i] for i in order]).transpose(np.argsort(order))
  ```

### Fixed — arrays declared in the other byte order were stored wrongly

**Affected: Python 0.1.0 to 0.24.0 and TypeScript 0.13.0 to 0.24.0.** With
`byte_order` set to the order the machine does not use (`"big"` on x86 and ARM),
the native bytes of a NumPy array, or of a TypedArray of multi-byte elements,
were stored under that label, without an error. From 0.9.0, which converts to
native order on decoding, such values decode wrong.

A value whose swapped bytes read as NaN or Inf made such a call fail or, with
`allow_nan` or `allow_inf`, was masked and replaced with zero.

**Repair**, for files *known* to come from such a call. It depends on how the
object was encoded:

- `encoding: "none"` (with any lossless filter or compression): the stored bytes
  are those of the array. Decode them as they are, with a reader that can, see
  below. Values masked as above are lost.
- `simple_packing`: the numbers packed were wrong. Encode the data again from
  its source.
- `zfp` or `sz3`: those releases read the arrays in native order, so the values
  decode right. Values masked as above stay lost. Real NaN and Inf were not
  noticed either: with `zfp` they, and some finite values near them, are wrong.

For the first case, the reader must still read the file's wire format:

- Files of 0.17.0 to 0.24.0 (wire format version 3): with Python 0.17.0 or
  later, this release included,
  `tensogram.decode(msg, native_byte_order=False, restore_non_finite=False)`.
  In TypeScript only a release after 0.24.0 can:
  `decode(msg, { nativeByteOrder: false, restoreNonFinite: false })`; 0.24.0 and
  earlier ignore `nativeByteOrder`.
- Files of 0.16.1 or earlier (wire format version 2): today's decoders refuse
  them. Use a Python reader of their time. With 0.9.0 to 0.16.1,
  `tensogram.decode(msg, native_byte_order=False)`. Releases up to 0.8.0 did not
  convert on decoding, so they give the values right.

Now the values are converted to the descriptor's `byte_order` (native without
one). This also accepts arrays of the other order, such as `>f4`, in `encode`,
`append`, the streaming encoders and `compute_packing_params`. Bytes,
`uint8`/`int8` arrays, `Uint8Array` and `DataView` are stored as they are.

### Fixed — arrays of another width than the dtype were stored as raw memory

**Affected: Python 0.1.0 to 0.24.0 and TypeScript 0.13.0 to 0.24.0.** Three
`int32` values with dtype `uint8` and shape `[12]` were stored as twelve `uint8`
values, without an error. The elements of an array must now be as wide as those
of the dtype. `uint8` and `int8` arrays, bytes, `Uint8Array` and `DataView` are
raw bytes and fit any dtype. Give `float16` and `bfloat16` as 16-bit integers,
and complex values as their float parts.

### Fixed — Python read a buffer of wide elements as one byte each

A `memoryview` or `array.array` of multi-byte integers, with a `uint8`
descriptor, stored one byte per element (0.1.0 to 0.24.0): values up to 255 fit,
so there was no error. Such buffers are now refused; pass `np.asarray(data)` or
`bytes(data)`.

### Fixed — ZFP and SZ3 data corruption

- **ZFP and SZ3 now accept `float64` only, with `encoding: "none"` and
  `filter: "none"`.** Other dtypes, `simple_packing` and `shuffle` could be
  stored as wrong values without any error. Encoding them, including with
  `encode_pre_encoded` and the streaming encoders, is now an error. So is
  decoding a message that declares them, and `validate` reports
  `unsupported_codec_input`. For `float32` use zstd, lz4, blosc2, or szip after
  shuffle. Some data written this way may still be readable with an earlier
  release: read it there, check the values, and encode it again.
- ZFP and SZ3 now read their input in the descriptor's `byte_order`. Before,
  they read it in the machine's own order, so big-endian input on a
  little-endian machine was silently stored as wrong values. Encode such data
  again from its source. A caller that declared a non-native `byte_order` but
  passed native-order bytes must now declare the true order.
- `doctor` tested ZFP and SZ3 on `float32` and checked only the output length,
  so it reported them healthy. It now uses `float64` and compares values.
- The `tensogram-encodings` pipeline refuses this too: ZFP and SZ3 take 8-byte
  elements with no encoding and no filter. The pipeline does not know the dtype
  and reads them as `float64`, so do not pass it `int64` or `uint64` data. For
  these two codecs it also refuses input whose length does not match
  `num_values`.

### Fixed — `tensogram-zarr` left arrays out of the file, or stored them wrongly

**Affected: 0.4.0 to 0.24.0.**

- An array that holds only its fill value, or that was never written, was left
  out with only a log warning: Zarr stores no chunk for it. If all arrays were
  like that, no file was written. Such an array is now written, filled with its
  `fill_value`.
- A 0-d array was always left out, and a 0-d object could not be opened through
  the store.
- Arrays with another chunk key encoding (separator `.`, or `v2`) were left out.
- An array of several chunks, only one of them stored, could be written with its
  values in the wrong places. It is now refused.
- NaN and infinities are now written. They made `close()` fail.

Data that was left out is not in the file: write it again.

### Fixed — `tensogram-zarr` stored compressed chunks as values

**Affected: 0.4.0 to 0.24.0.** The store took the bytes of a chunk as its
values, and Zarr compresses by default (zstd). Usually the size did not fit and
`close()` failed. When a chunk compressed to exactly its raw size, the
compressed bytes were stored as values, without an error. The store now undoes
the array's codecs with Zarr's own (compressors, filters, transposes, byte
order, sharding), so Zarr's defaults work.

**Repair**, only for an array with zstd (Zarr's default) as its one codec beside
`bytes`, without other compressors, filters or transposes, on a little-endian
machine (x86, ARM): an object that holds a compressed chunk starts with the
bytes `28 b5 2f fd`, and
`np.frombuffer(numcodecs.Zstd().decode(x.tobytes()), dtype=x.dtype).reshape(x.shape)`
gives the values, where `x` is the decoded array.

### Fixed — `tensogram-zarr` lost writes without an error

**Affected: 0.4.0 to 0.24.0.** Each of these ended with a warning or nothing,
and without the data in the file. Now it is written, or it is an error when it
is made:

- Mode `"a"`: writing into, resizing, deleting or replacing an array that the
  file holds now raises `ValueError`. Mode `"a"` adds a message with the arrays
  created in the session.
- Group attributes without arrays are now written, as a message without objects.
- An array at the root of the store (`zarr.save`, `zarr.create_array` without a
  name, `zarr.open(..., shape=...)`) now raises `ValueError`.
- Attributes of a nested group, and attribute names that the store uses itself
  (`base`, `extra`, `_extra_`, `_reserved_`, other `_tensogram_` names), now
  raise `ValueError`. So does a value given for one of the names that reading
  adds (`_tensogram_variables`, `_tensogram_wire_version`, `_tensogram_params`,
  `_tensogram_hash`): leave them out when you copy attributes to a new file.
- Writing through the handle of a deleted array now raises `ValueError`.
- A chunk left outside its array by `resize(delete_outside_chunks=False)` could
  be written in place of the fill value. It is now an error.
- A grid of uneven (rectilinear) chunks could be written with values in the
  wrong places. Such grids are now refused.
- `dimension_names`, which `xarray.to_zarr` uses, are written as `dim_names` and
  read back.
- Writing after `close()` raises `ValueError`.
- Pickling a writable store, as process-based schedulers do, raises `TypeError`.
  Writes to such copies never reached the file.
- A writable store that is dropped without being closed logs an error. It still
  writes nothing.

Data that was not written is not in the file: write it again. Also, an empty
array can now be read with Zarr releases before 3.5.

### Fixed — `tensogram-zarr` wrote no file for Zarr format 2

With `zarr_format=2`, the store logged "no arrays registered", wrote nothing and
discarded the data (0.4.0 to 0.24.0). It now raises `ValueError` as soon as a
group or array is created. Only format 3 can be written.

### Fixed — `tensogram-zarr`: a failed `close()` could damage the file

**Affected: 0.4.0 to 0.24.0.** In mode `"w"` it left an existing file empty (for
example for a `float16` array), and in mode `"a"` a failed write could leave
part of a message at the end. The file is now left as it was. In mode `"w"` the
new file is written beside the old one and then takes its place.

### Fixed — missing and unsigned values in NetCDF import

- `_FillValue` and `missing_value` of every numeric type are recognised,
  including several values and both attributes together. Before, `byte` and
  unsigned fill values were scaled like data.
- Missing points are found on the stored values, so 64-bit integers next to the
  fill value are no longer turned into NaN.
- `scale_factor` and `add_offset` of every numeric type are applied.
- `_Unsigned = "true"` is applied when a variable is unpacked. Before, large
  values came out negative.
- A variable with a text or otherwise unusable packing attribute is stored as it
  is in the file, with a warning, and with all the attributes the importer can
  read. It is never packed.
- With `--cf`, `valid_min`, `valid_max` and `valid_range` are no longer copied
  for unpacked variables: they are in packed units.

### Fixed — tensogram-xarray

- Objects whose varying keys change together (an index and its label)
  were all dropped but one, often without a warning; such keys now form
  one dimension.  Objects that form no hypercube keep the first object,
  always with a warning that names the objects left out.
- Selecting one value on a stacked dimension kept the axis.
- Of several objects of one name in a message only the last was shown,
  silently; the first is now used and a warning names the others.
- Stacked objects must name their dimensions alike (own `dim_names`, else
  the message's); other names raise `ValueError` instead of one silently
  winning.
- A dimension made by stacking never takes the name of a variable, of any
  variable's own dimension or of a coordinate's dimension; it gets the
  variable's name as a suffix (`step_t`).
- `open_datasets()` and `merge_objects=True` failed on `tensogram-anemoi`
  files of several steps ("hypercube has a missing entry").
- A scalar object with a coordinate name (`time`) failed to open; it is a
  scalar coordinate now.  A coordinate of several dimensions without
  `dim_names` still raises, with an error that says why.
- A coordinate repeated in several messages with other values was
  replaced by the first one; this now raises `ValueError`.
- `merge_objects=True` ignored `drop_variables` and returned only the
  first of several Datasets; it now applies `drop_variables` and returns
  them as one, or raises when they do not fit in one (one variable name
  with two shapes or dtypes, a named dimension with two sizes).
- Opening a local file read every message, and every lazy read opened the
  file again (scanning all messages).  Opening now reads only metadata and
  descriptors, and one file handle is shared.

### Fixed — tensogram-earthkit

- `to_xarray()` read only the first message; it now opens all messages as
  one Dataset (`merge_objects=True`).  `message_index=` still reads one.

### Fixed — Tensoscope could show an outdated or wrong field

- A render that finished late could replace the field on screen: an earlier
  step or colour range came back, or the high-resolution layer reappeared after
  it had been removed.
- The point inspector no longer shows the previous point's values for a moment
  after a new click, and no longer reloads the time series when only the
  displayed field changes within one message.
- Two different fields, or two grids, could show each other's cached picture.
  At close zoom, so could two nearby windows.
- A time series that is no longer wanted now stops decoding its remaining
  steps.
- Selecting another level of a packed field could keep showing the previous
  level.
- A field, slice or file that took long to decode or open could replace what was
  selected or opened after it, or show its error there.
- The previous file stays usable while the next one opens, and also when that
  open fails. Until now it looked open but every selection failed.
- Playback does not move on while a step is still being decoded. It does not
  wait for the map to draw it.
- A step clicked under a level now selects that level too, so the highlight,
  the point inspector and playback follow the map.
- The animation controls show the step of the field that is selected, also when
  it was selected in the sidebar.
- A packed field without level names showed level 0 for every numbered level.
- A file that is not a Tensogram file, or whose first field cannot be read, now
  shows an error and leaves the open file as it was. Until now it emptied the
  view.
- The point inspector on the flat map could stop the viewer in an endless
  update loop.
- The cache of decoded fields holds 32 at most. Fields picked by hand were
  added to it without a limit.

### Fixed — metadata-only reads of streamed messages

`decode_metadata()` returned the header metadata of a streamed message, which
lists no objects. It now returns the same metadata as a full decode: the footer
metadata frame, with the entries from preceder frames. This also fixes the
Python, C, C++, WASM and `TensogramFile` readers, and the CLI `ls`, `get`,
`dump`, `copy` and `set` commands.

Metadata-only reads, local and remote, now give `base` one entry per object, and
reject surplus entries, as a full decode does. Malformed input that could panic
or never return now gives an error: a remote frame shorter than its header and
footer, a remote footer offset outside its message (in async batch reads), and
a zero-length frame when `verify_hash` is set. A frame that runs past the end of
its message is no longer accepted by metadata-only reads or
`data_object_inline_hashes`. Full reads (`decode`, `decode_object`,
`decode_range`, `decode_descriptors` and `objects`) reject such a frame too.

### Fixed — streamed messages

- A stream finished with more `base` entries in its message metadata than data
  objects dropped the surplus without a word. It is now refused, as in buffered
  encoding, before anything is written; after a refused `finish_and_reset` the
  encoder still takes the missing objects.
- The footer frames are written in the specified order: hash, index, metadata.
- A stream without data objects, with footer hashes on, now writes the empty
  hash frame its flag announces.
- The specification gives the canonical order of the mask keys: `nan`, `inf+`,
  `inf-`.

### Fixed — large integers in metadata

- **Python** no longer rounds large integers in metadata or descriptor
  parameters to floats. Integers from -2⁶³ to 2⁶⁴ − 1, NumPy integers included,
  are written exactly, and Python now reads integers above 2⁶³ − 1 instead of
  raising. Integers outside that range raise `ValueError`, which names the key
  and the value.
- **TypeScript**: an integer beyond ±(2⁵³ − 1) in metadata or a descriptor
  parameter no longer makes the whole decode fail; it is returned as a `bigint`
  with the exact value. Integers within that range are still `number`. Writing a
  `bigint` outside -2⁶³ to 2⁶⁴ − 1 now throws a `MetadataError` that names the
  key. The Tensoscope metadata panel and field search show and match such
  values.
- **TypeScript**: `ndim`, `shape` and `strides` are always `number`. A
  descriptor with one beyond 2⁵³ − 1 (possible only in an empty tensor) throws a
  `MetadataError` that names it; `decodeMetadata` still reads the message.

### Added — `float32` in `simple_packing`

`simple_packing` accepts `float32` data and decodes it as `float32`, in every
binding. The packed integers and `sp_*` parameters are those of the same values
as `float64`. No infinity is produced: values that would read back as one, near
the largest `float32`, are refused. Releases up to 0.24.0 refuse such objects
with "simple_packing only supports float64 dtype".

- **Core (Rust)**: `EncodingType::SimplePackingFloat32`, `PackingValues`,
  `compute_params_f32`, `compute_params_f32_with_threads` and
  `simple_packing::validate_params`.
- **Python**: `encode` and every decoding call take `float32`;
  `compute_packing_params` takes a `float32` or `float64` array.
- **TypeScript**: objects decode to `Float32Array`, and
  `simplePackingComputeParams` takes a `Float32Array`.
- **C**: `tgm_simple_packing_compute_params_f32`.
- **C++**: `compute_simple_packing_params` for `float` samples.
- **Fortran**: `tensogram_simple_packing_compute_params`, new, for `real32` and
  `real64` arrays of rank 0 to 7. New example
  `examples/fortran/simple_packing.f90`.
- **tensogram-anemoi**: packed `float32` fields are stored as `float32`, or as
  `float64` when the installed `tensogram` cannot pack `float32` (0.24.0).
  Fields that are views with strides are written too.

### Added — `simple_packing` with szip at every bit count from 0 to 32

- `compression: "szip"` with `simple_packing` works at any `sp_bits_per_value`
  from 0 to 32, also in `convert-grib` and `convert-netcdf`
  (`--bits 12 --compression szip`). 8, 16, 24 and 32 bits are stored as before,
  byte for byte.
- The other bit counts from 1 to 31 are stored under a new encoding name,
  `simple_packing_aligned`, with each packed integer in 1 to 4 whole bytes. The
  encoders write the name themselves (WIRE_FORMAT §6.5.6). At 0 bits there is
  nothing to compress, and the name stays `simple_packing`.
- **Releases up to 0.24.0 cannot read these objects**: they refuse the unknown
  encoding, so they cannot read them as wrong values. Files that 0.24.0 damaged
  are still refused.
- `szip_block_offsets`, where present, are now checked by every read, by
  `validate` and by `encode_pre_encoded`: one for each reference sample
  interval, the first 0, strictly increasing, all inside the payload. Before, a
  range read trusted them and could return the values of another part of the
  array. An object with nothing to compress (no elements, or 0 bits) must have an
  empty payload and empty or no offsets.
- `szip_rsi`, `szip_block_size` and `szip_flags` outside the limits of
  WIRE_FORMAT §6.5.7 are refused by every writer, every reader and `validate`,
  also at 0 bits. Before, `encode_pre_encoded` stored them.
- `encode_pre_encoded` accepts the empty `szip_block_offsets` that `encode`
  writes for an empty array.
- Fixed: on 32-bit targets (WebAssembly), `encode_pre_encoded` refused the
  offsets of szip payloads of 512 MiB and more.
- Fixed: `decode_range` could panic (in debug builds) on several ranges whose
  sizes add up to more than the address space.
- tensogram-anemoi: `compression="szip"` failed for want of the szip parameters;
  it now passes them. With tensogram 0.24.0, which would store wrong values, it
  refuses packing with szip at bit counts that are not divisible by 8.
- Rust (`tensogram-encodings`): `EncodingType::SimplePackingAligned` and
  `SimplePackingAlignedFloat32`, `EncodingType::packing_params`,
  `pipeline::{SIMPLE_PACKING_ALIGNED, refused_aligned_packing,
  refused_aligned_szip_flags, refused_szip_rsi, SZIP_MAX_RSI, szip_intervals}`,
  `PipelineError::PackingLayout`, `PackingError::BitsAboveWidth`.
  `pipeline::refused_szip_block_size` now takes the flags too. TypeScript:
  `Encoding` names the new encoding.

### Changed — every streamed object has a preceder, and the flag is exact

- The streaming encoders write a `PrecederMetadata` frame before every data
  object. It holds `_reserved_.tensor` and the keys given with
  `write_preceder`, and adds about 100 bytes per object. `write_preceder` no
  longer writes by itself: the frame goes out with its object, so
  `bytes_written` grows and output errors appear there.
- The preamble flag `PRECEDER_METADATA` is now exact: either every data object
  has a preceder, or none has. `tensogram validate` reports an error
  (`flag_mismatch`) otherwise. This includes streams written by 0.24.0 and
  earlier that lack preceders. They still decode as before, and
  `tensogram reshuffle` rewrites them as messages that pass (see the
  [`reshuffle` page](docs/src/cli/reshuffle.md) for what a rewrite changes).
- If writing an object fails part-way, or an async write to an output is cut
  off, the encoder refuses all later calls. Python's async encoder writes to
  memory, so a cancelled call does not affect it.
- `tensogram validate` reports an error (`conflicting_metadata_frames`) for a
  message with both metadata frames and a header index. The library writes no
  such message.

### Fixed — building with Rust 1.100 and later

- The crates build with Rust 1.100 and later again. From crates.io, 0.19.0 to
  0.24.0 do not: with the feature `szip` (on by default), the build script of
  `tensogram-encodings` stops with "could not find `libaec.h`". With those
  versions, either use Rust 1.99 or earlier, or, if you depend on `tensogram`
  or `tensogram-encodings` directly, turn `szip` off: set
  `default-features = false` and choose `szip-pure` and the other features you
  need. `tensogram-cli` (also with `cargo install`) and `tensogram-ffi` always
  turn `szip` on.
- The oldest supported Rust is 1.88. The crates declared 1.87, which could not
  compile `tensogram`.

### Added — `tensogram-earthkit` on PyPI

`tensogram-earthkit`, the earthkit-data source and encoder plugin, is now
published on PyPI with the other Python packages:
`pip install tensogram-earthkit`.

### Changed — `tensogram-zarr` needs Zarr 3.1.3 or later

It allowed `zarr>=3.0`, but with releases before 3.1.3 the store could not be
created.

### Removed — free-threaded Python 3.13

Free-threaded CPython 3.13 (3.13t) is no longer supported, because the security
fix in PyO3 needs a version that drops it. Use 3.14t, or stay on tensogram
0.24.0. Python 3.11 to 3.14 with the GIL is unchanged.

### Added — structural introspection of a message in every binding

A message's *structure* can now be read without decoding a payload or a byte
of CBOR, in **Rust, C, C++, Python, TypeScript, and Fortran**. Two entry
points, both taking the bytes of one message: a **message header** that
decodes the 24-byte preamble into typed values (wire version, `total_length`,
and eight `has_*` predicates naming the optional frames — so a random-access
layout is distinguishable from a streaming one after 24 bytes), and a **frame
walk** that reports each frame's type, frame-header version and flags, its
`offset` / `length` within the message, its content bytes, and whether its
inline hash slot holds a real digest. The preamble and postamble are *not*
frames and are never yielded; inter-frame alignment padding belongs to no
frame. `payload` is the frame **content**, with the 16-byte frame header and
the type-specific footer (20 bytes for the data-object type, 12 otherwise)
stripped.

- **Core (Rust)** — `tensogram::frames(message)`, a lazy `FrameIter` yielding
  `FrameInfo { frame_type, version, flags, offset, length, payload }` plus
  `has_hash()` (one `Err` item on a malformed chain, then it stops), and
  `tensogram::message_header(message) -> MessageHeader`, both in the new
  `frame_walk` module. Every binding mirrors this one.
- **C** — the `tgm_frame_type` enum, the `TgmFrame` / `TgmMessageHeader` PODs,
  `tgm_frame_iter_create` / `_next` / `_free`, `tgm_frame_has_hash`, and
  `tgm_message_header`. `TgmFrame::payload` borrows the caller's message
  buffer: nothing to free, valid for as long as that buffer lives, and
  unaffected by later `_next` calls or by freeing the cursor.
- **C++** — `enum class frame_type`, a `frame` value type, a lazy move-only
  `frame_range` usable in a range-for, `frames()`, and
  `read_message_header()`. Payload views borrow the buffer like the C ones; a
  malformed chain throws `framing_error` from the increment that finds it,
  after the intact frames have been yielded.
- **Python** — `frames(buf) -> FrameIter` yielding `Frame` (`.frame_type`
  name, `.frame_type_code`, `.version`, `.flags`, `.offset`, `.length`,
  `.payload`, `.has_hash`, `.is_data_object`) and `message_header(buf) ->
  MessageHeader`.
- **TypeScript** — `frames(buf) -> Frame[]` and `messageHeader(buf) ->
  MessageHeader`. The array is eager, so a malformed chain throws rather than
  silently returning fewer frames.
- **Fortran** — `tensogram_frames()` returning a non-copyable
  `tensogram_frame_iterator` (`%next`), the `tensogram_frame` value type
  (`%frame_type()`, `%offset()`, `%length()`, `%payload()`, `%has_hash()`),
  and `tensogram_message_header_read()`.

Python, TypeScript, and Fortran **copy** the payload bytes (Fortran also
copies the whole message into the iterator), so frames there outlive both the
walk and the caller's buffer. Both entry points describe exactly one message —
use `scan()` to locate boundaries in a multi-message buffer and slice — and
frame offsets are relative to that message (**1-based in Fortran**, 0-based
elsewhere). One documented asymmetry: in *streaming* mode the encoder writes
the preamble before the first object exists, so in general its flags only
guarantee "frame present ⇒ flag set" (`PRECEDER_METADATA` is exact, see
above) and `total_length` may stay `0`; for a buffered message the flags are
exact. The
contract is documented in the new *Frame Introspection* guide
(`docs/src/guide/frame-introspection.md`), with runnable examples for C++,
Python, TypeScript, and Fortran.

### Added — synchronous remote access in C, C++, and Fortran

Opening a remote `.tgm` (S3, GCS, Azure, HTTP) previously required the async C
API. It is now available through the ordinary **blocking** file API:
`tgm_file_open_remote(source, keys[], values[], n, opts, out)` returns a plain
`tgm_file_t`, so the whole existing file surface — message count, raw read,
decode, iterators — works unchanged against a remote source, and
`tgm_file_close` closes it. Backend storage options (credentials, region,
endpoint, …) are passed as parallel key / value arrays, and
`TgmRemoteScanOptions { bidirectional }` configures the scan walker.
`tgm_is_remote_url` tells the remote and local backends apart before opening.
C++ adds `tensogram::is_remote_url` and
`file::open_remote(source, storage_options, opts)`; Fortran adds
`tensogram_is_remote_url` and `tensogram_file_open_remote` (with and without
option arrays).

This is an **opt-in `remote` Cargo feature** on `tensogram-ffi`, independent of
`async`, and it is **not** part of the default published C-API tarballs — same
model as the existing `async` feature. Build it with
`cargo cinstall -p tensogram-ffi --features=remote`, or
`cmake -S cpp -B build -DTENSOGRAM_REMOTE=ON` (default OFF) for the C++
wrapper. Both symbols are exported either way, so consumers never hit an
undefined symbol: a build without the feature answers `false` from
`tgm_is_remote_url` for every input and `TGM_ERROR_REMOTE` from
`tgm_file_open_remote`, with a message naming `--features=remote`. Argument
validation runs *before* the feature check, so a genuine mistake is reported as
`TGM_ERROR_INVALID_ARG` in either build.

### Added — typed enums and the full encode-option set

The C ABI gained four enums whose **zero value is the library default**, so a
zero-initialised option struct requests exactly the previous behaviour:
`tgm_dtype` (15 variants), `tgm_byte_order`, `tgm_aggregate_hash_policy`
(auto / none / header / footer / both), and `tgm_compression_backend`
(auto / ffi / pure). Two typed accessors —
`tgm_object_dtype_enum` / `tgm_object_byte_order_enum` — join the existing
string getters, which are unchanged and still supported; because an enum
return has no spare code for failure, a bad index yields the zero variant plus
a `tgm_last_error()` reason (the paired string getter returns NULL for exactly
the same inputs). The new `TgmEncodeOptions` POD supersedes
`TgmEncodeMaskOptions` (retained) by carrying the same six mask fields **plus**
the hash algorithm, the aggregate-hash placement, and the codec backend, with
one `*_with_encode_options` entry point per encode target (`NULL` ⇒ defaults).

- **C++** — `enum class dtype` / `byte_order` / `aggregate_hash_policy` /
  `compression_backend`, `decoded_object::dtype_enum()` /
  `byte_order_enum()` (which raise on a bad index instead of returning a
  plausible zero variant), and `encode_options::aggregate_hash` /
  `::codec_backend`. Deliberately **no** `*_with_encode_options` overloads —
  they would be signature-identical — so the existing entry points escalate to
  the full C function automatically when either field is non-default; a caller
  who sets neither keeps the exact previous call path and bytes.
  `encode_pre_encoded()` has no full-option entry point in the C ABI and
  therefore rejects both fields rather than ignoring them.
- **Fortran** — `tensogram_object_dtype_enum` / `_byte_order_enum` (with an
  optional `err`), the `TGM_DTYPE_*` / `TGM_BYTE_ORDER_*` /
  `TGM_AGGREGATE_HASH_POLICY_*` / `TGM_COMPRESSION_BACKEND_*` /
  `TGM_FRAME_TYPE_*` parameters, and `tensogram_encode_with_options` /
  `tensogram_file_append_with_options` /
  `tensogram_streaming_encoder_create_with_options`.
- **Python** — `compression_backend=` on `encode`, `TensogramFile.append`,
  `StreamingEncoder`, and `AsyncStreamingEncoder.create` (`aggregate_hash=`
  already existed).
- **TypeScript** — `aggregateHash` on `encode()` and `TensogramFile#append`.
  `compressionBackend` is accepted and validated there but is a documented
  **no-op on WASM**, which ships the pure-Rust codecs only; it exists for
  source symmetry with the other bindings.

Header-side aggregate-hash placements (`HEADER`, `BOTH`) are buffered-mode
only: every streaming constructor rejects them, because a streaming writer
emits its header before any data object exists.

### Added — reading and checking functions in more bindings

- **Scan**: the C ABI, C++, Python and Fortran have `scan_with_options`,
  `scan_file` and `scan_file_with_options`, and TypeScript has
  `scanWithOptions`. All of them can also read the inline hash of each object
  (`data_object_inline_hashes`; `object_inline_hashes` in Python,
  `dataObjectInlineHashes` in TypeScript). Fortran also gets `scan`.
- **Validation**: C, C++, Python and Fortran have `validate_buffer`, for a
  buffer with several messages. Fortran also gets `validate` and
  `validate_file`.
- **Iterators**: Python has `objects` and `objects_metadata`, and TypeScript
  has `objects` and `objectsMetadata`.
- **Decoding with masks**: `decode_with_masks` is now in the C ABI (with
  `tgm_object_has_masks` and `tgm_object_mask`), C++, TypeScript
  (`decodeWithMasks`) and Fortran.
- **Async streaming in Python**: `AsyncStreamingEncoder` writes a message with
  `await`.
- **Python** also gets `compute_common`, `decode_range_from_payload`,
  `TensogramFile.message_layouts` and `open_mmap`, and
  `StreamingEncoder.write_preceder`, `object_count` and `bytes_written`.
- **C and C++** also get `compute_common` and `verify_canonical_cbor`. C++
  gets `doctor`, `compute_simple_packing_params`, and on the async side
  `decode_object`, `decode_range`, the path of a file or encoder, and the
  cancel and ready checks of a task.
- **Fortran** also gets pre-encoded encoding, the decoding of one object, of a
  range and of the metadata, more object accessors, `compute_hash`, `doctor`,
  `compute_common` and `verify_canonical_cbor`.
- **TypeScript** also gets `TensogramFile.create` and the `nativeByteOrder`
  decode option.

### Added — more options in Python and TypeScript

- **Python**: every function that takes `threads` also takes
  `parallel_threshold_bytes`. The guide describes what a cancelled await on
  `AsyncStreamingEncoder` or `AsyncTensogramFile` leaves behind.
- **TypeScript**: `StreamingEncoder` takes `aggregateHash` (`'auto'`,
  `'footer'` or `'none'`). `TensogramFile.open`, `create` and `fromBytes` take
  the scan options `bidirectional` and `maxMessageSize`. The WASM build has
  one thread, so it has no threading options.

### Added — `allow_nan` and `allow_inf` in the Python converters

`convert_grib`, `convert_grib_buffer` and `convert_netcdf` take `allow_nan` and
`allow_inf`, as `--allow-nan` and `--allow-inf` on the command line. The NetCDF
converter accepts NaN anyway; `simple_packing` of GRIB data still refuses NaN
and Inf.

### Added — a warning when xarray guesses a dimension from a length

- `tensogram-xarray` gives an axis that nothing names the dimension of a
  coordinate of the same length. It still does, but now says so: one
  `tensogram_xarray.DimensionGuessWarning` (a `UserWarning`) per opened file or
  Dataset, naming the variables, the axis and the coordinate.
- **To silence it**, state the names (`dim_names` in the metadata, or the
  `dim_names=` argument), or filter the category.
- **No warning** when the NetCDF names (`netcdf._dims`) confirm the match, or
  when the lengths leave one way only: two or more axes of different lengths,
  one coordinate for each, and no coordinate left over by all fields, such as
  `(lat, lon)` beside `(level, lat, lon)`.
- **Always a warning** when the NetCDF names of the two differ; it quotes both.
  The names of every object count, repeated coordinates included.
- Turned into an error, the warning leaves no file open.
- Files without `dim_names` can warn.

### Added — tensogram-xarray

- `base[i]["chunk_offset"]`: blocks of one array, in one message or
  several, are joined and read lazily.  Blocks that overlap or leave a gap
  raise `ValueError`.

### Changed — `verify_hash` is honoured by every read of a whole frame

`decode_with_masks`, the object iterator (`objects`) and the range reads
(`decode_range`, `decode_range_from_frame`, `TensogramFile::decode_range` and
the batches, local and remote) ignored `verify_hash`, so damaged data was
returned without an error. They now check the hashes, with the errors of
`decode`. A verified range read hashes the whole object; file and remote range
reads fetch the whole frame already, so nothing more is read. Only
`decode_range_from_payload`, which has no frame, cannot check.

- Python takes `verify_hash` in `decode_with_masks`, `decode_range`,
  `objects`, `file_decode_range` and `file_decode_range_batch`, and
  TypeScript's `decodeWithMasks` passes `verifyHash` on.
- The xarray backend with `verify_hash=True` verifies partial reads too.

### Changed — `simple_packing`

- `apply_pipeline` takes `Option<PackingValues>` instead of `Option<&[f64]>`. It
  says whether the dtype cannot be packed or no values were given, and leaves the
  descriptor unchanged when it fails.
- With packed bits, `sp_binary_scale_factor` may be from -1023 to 1023 (was ±256
  when writing) and `sp_decimal_scale_factor` from -308 to 308. Their combined
  step must be finite and not zero. Constant fields (0 bits) accept any factors.
- `encode_pre_encoded` and `write_object_pre_encoded` refuse parameters that no
  reader accepts.
- `compute_params` reports an error when no accepted scale factor fits the data.
- Data whose length does not match the shape is refused.
- **Refused now, read by releases up to 0.24.0:** objects with packed bits whose
  scale factors are outside these ranges or give an infinite or zero step, and
  values that overflow `float64`. They used to read as the reference value,
  infinity or NaN.

### Changed — NetCDF import with `simple_packing`

- `float32` and `float64` data variables are packed. Coordinate variables are
  never packed.
- A data variable that cannot be packed is stored without `simple_packing`, with
  one warning, and the conversion goes on. This covers integer variables;
  variables with NaN (for example at missing points), or with infinity when
  `--allow-inf` is given; float variables that contain their `_FillValue` or
  `missing_value`; variables without `_FillValue` that contain the NetCDF default
  fill value of their stored type; variables with an unusable packing attribute,
  such as a text `missing_value`, whether they are scaled or not; and values that
  no packing parameters can hold.
- The number of bits must be 1 to 64. That, and any other setting the encoder
  refuses, is an error even if no variable would be packed.

### Changed — NetCDF import with `szip`

`--compression szip` without a filter works with 8-byte variables (`float64`,
`int64`, `uint64`) that are not packed: the importer shuffles them first.

### Changed — tensogram-xarray (results differ from 0.24.0)

- With `open_datasets()` and `merge_objects=True`, nested metadata maps
  become dotted names (`mars.step`), in dimensions and attributes.
- Coordinates follow the `dim_names` hint, also in `xr.open_dataset`:
  point coordinates lie along `point`, not along a `latitude` dimension.
- A `dim_names` hint (per object, else `_extra_`) now names its axis even
  when a coordinate has the same size; coordinates of that size no longer
  override it.  A coordinate shares a hinted dimension when it carries the
  same hint.
- Objects with different names are separate variables, not stacked into
  one along `name` or `param`.
- Outer dimensions are ordered as they vary in the file, slowest first,
  not alphabetically.  Known axis keys (`number`, `step`, `levelist`,
  `date`, `time`) name a dimension before other keys that change with them.
- Storage parameters (`sp_reference_value`, `szip_block_offsets`, …) are no
  longer dimensions of `open_datasets()`.  Objects that only they told
  apart are duplicates: the first is kept, with a warning.

### Changed — tensogram-anemoi

- `grid_latitude` and `grid_longitude` are labelled with the grid dimension
  of the fields (`values`), no longer `latitude` and `longitude`, so that
  they and the fields open along one dimension in xarray.

### Changed — tensogram

- `TensogramFile::decode_descriptors` on a local file reads only the
  metadata, the index and the descriptors, like the remote backend.
  It reads the preceder frames too and merges their keys, as a full decode
  does. Messages without an index are still read whole.
  Damage in what is not read (payloads, masks, hash frames) is no longer
  reported by this call, as for a remote file.

### Fixed — Python packages carry the licence

The wheels and source distributions of `tensogram`, `tensogram-xarray`,
`-zarr`, `-anemoi` and `-earthkit` now contain `LICENSE` and `NOTICE`. The
deprecated `License ::` classifier is gone: the licence expression
`Apache-2.0` says it.

### Fixed — binary packages carry the third-party licences

The `tensogram` wheel, the C library tarballs, `@ecmwf.int/tensogram` and the
Tensoscope image now contain `THIRD_PARTY_LICENSES`. The file now holds the
licence texts of the C, C++ and assembly code compiled into the binaries, and
lists the Rust crates that were missing from it.

### Fixed — a damaged `sz3` payload could end the process

- Exceptions thrown by SZ3 are now errors (`SZ3Error::Exception`; the per-type
  functions of `tensogram-sz3-sys` report failure and take a buffer for the
  message). Damage that makes SZ3 itself read or write memory it does not have
  can still crash it.

### Fixed — size of decoded data

- The result of decoding an object never holds more than its descriptor says,
  and a payload found to hold another number of bytes is an error. Before,
  zstd, lz4, blosc2 and shuffled payloads could be returned at another size, and
  a damaged LZ4 size prefix ended the WebAssembly module.
- An szip payload that goes on after the values of its descriptor is refused.
  Before, its first values were returned.
- Not covered: szip and ZFP streams record no number of values, so some
  differences cannot be seen; and the SZ3, c-blosc2 and pure-Rust zstd libraries
  still reserve memory from numbers in the payload. See the edge cases in the
  documentation.

### Fixed — `simple_packing`

- Extreme scale factors such as the smallest 32-bit integer no longer cause a
  panic or a wrapped value.
- Damaged parameters never give infinity or NaN, and no values are written that
  would read back as infinity.

### Fixed — `to-netcdf` along the unlimited dimension

`to-netcdf` no longer fails with "buffer size mismatch" when the first variable
it writes along the unlimited dimension has two or more dimensions.

### Fixed — TypeScript: remote files were downloaded whole in browsers

- In 0.24.0 and earlier, `TensogramFile.fromUrl()` in a browser downloaded the
  complete file instead of reading it by Range requests, when it used the
  default `fetch` or was given `window.fetch`. The browser refused the call
  (`Illegal invocation`), and the library fell back without saying so. Node was
  not affected, nor was `createAwsSigV4Fetch`. Workaround for those versions:
  `TensogramFile.fromUrl(url, { fetch: (...args) => fetch(...args) })`.
- A Range request that fails while a file is opened (network error, HTTP
  `403`, `500` and so on, abort) now rejects with `IoError`, as in Rust. It no
  longer starts a download of the complete file. That download remains for a
  server without Range support and for a file that cannot be walked by ranges;
  `debug: true` now logs the reason as `tensogram:scan:eager-download`.
- A wrong answer to a Range request is now an `IoError` instead of being used:
  a `206` of the wrong length, with a `Content-Range` that names other bytes or
  another file length, multipart or content-coded, or a `200` to a payload read
  that does not have the file's length. A server on another origin should
  expose `Content-Range` (`Access-Control-Expose-Headers`), so that browsers
  can check it too.
- A response that is longer than expected is no longer read to its end. This
  holds for a range and for a complete download that declares no
  `Content-Length`, which the length from `HEAD` then bounds. A file that has
  grown since `HEAD` still opens when the download declares its length.
- A server that advertises ranges and ignores them no longer has the file
  transferred twice: the unused answer is cancelled. An open that was aborted
  during `HEAD` no longer goes on to the complete download.

### Fixed — options that were ignored without an error

- Range reads of a remote file returned `0.0` where a local file returns NaN
  or Inf: they did not apply `restore_non_finite`.
- C++ `decode_object`, `decode_range`, `decode_range_joined`,
  `file::decode_message` and `object_iterator` now honour
  `restore_non_finite = false`, and the iterator honours `threads`, as the
  Rust object iterator now does. The C ABI gains
  `tgm_decode_object_with_options`, `tgm_decode_range_with_options`,
  `tgm_file_decode_message_with_options` and
  `tgm_object_iter_create_with_options`.
- C++ `encode_pre_encoded` throws `invalid_arg_error` when a mask field of
  `encode_options` is set, instead of ignoring it.
- Python `file_decode_object`, `file_decode_range` and the two batch methods
  take `restore_non_finite`, on both file classes, and so does
  `AsyncTensogramFile.decode_message`.
- TypeScript `messageDescriptors` decoded every payload of an in-memory, local
  or downloaded file. It now reads the descriptors only.

### Fixed — masks compressed with `blosc2`

A NaN or Inf mask written with `blosc2` could not be read in a process that had
not used `blosc2` before ("blosc2 from_buffer: Generic failure"). The files are
right.

### Fixed — constant fields

- A constant field (`simple_packing` at 0 bits) failed to write with `blosc2`.
- At 0 bits, NaN and Inf were not rejected with two or more threads and 8192 or
  more values.

### Fixed — empty arrays

Writing an array with no elements panicked with `sz3` and failed with `blosc2`.
Both now write and read it. Decoding an SZ3 stream that does not hold as many
values as its descriptor says is now an error.

### Fixed — validation of damaged frames

- `validate` reports an error for a non-data frame shorter than 28 bytes, as
  `decode` does. It accepted frames of 20 to 27 bytes.
- `validate` no longer reads a frame's hash slot as part of its CBOR. Truncated
  CBOR could pass, because the slot's bytes completed it.

### Fixed — damaged messages in the WASM and TypeScript readers

- A header or footer frame shorter than 28 bytes is a framing error instead of a
  crash.
- Lazy remote reads reject index entries outside the message before any frame is
  requested. `base` has one entry per object, and too many entries are an error.
  Reading a descriptor that comes before a large payload no longer downloads the
  entire payload when the descriptor is invalid; a longer range is requested only
  when the descriptor was cut off.

### Fixed — earthkit-data 1.4

`tensogram-earthkit` works with `earthkit-data` 1.4. `from_source("tensogram", …)`
no longer raises `TypeError`, and `encoder="tensogram"` is found again. With 1.4,
a script that has not read a tensogram source must first
`import tensogram_earthkit`.

### Fixed — documentation

The guides now name the Python exceptions for failed hash checks
(`HashMismatchError` and `MissingHashError`, not `RuntimeError`), and say that a
message without hashes is an error with `verify_hash=True`. The hash examples
(Python, C++, Rust) show both errors, and the Python one runs to its end again.

The format pages and the encoding and decoding guides now match the code (postamble size, `EncodeOptions`, `DecodeOptions`, error behaviour and other details).

### Fixed — TypeScript and WASM bindings

- `messageObject` and `messageObjectBatch` on a file opened with `fromUrl`
  over HTTP Range ignored `verifyHash`, so corrupted data was returned without
  an error. They now apply `verifyHash` and `nativeByteOrder` like every other
  kind of file.
- `TensogramFile.open` and `create` refuse a URL that is not `file:` with
  `InvalidArgumentError` (`open` gave an `IoError`).
- `scanWithOptions` takes only a non-negative safe integer as
  `maxMessageSize`, and `encode` and `StreamingEncoder` take only one as
  `smallMaskThresholdBytes`. A threshold above `0xffffffff` acts as
  `0xffffffff`, which means the same: no mask in WASM can be that large, so
  every mask stays uncompressed.
- `TensogramFile.append` passed only `hash` to the encoder, so it refused NaN
  and Inf values even with `allowNan` or `allowInf`. It now passes every
  option.
- The `objects` iterator frees each WASM handle before it yields, so a loop
  that stops early keeps none.

### Fixed — C, C++ and Fortran bindings

- **C**: enum values, lengths and pointers passed in are checked, and a bad one
  is `TGM_ERROR_INVALID_ARG` instead of undefined behaviour. Enum arguments and
  option fields are `int32_t`. `tgm_async_task_set_completion` refuses a null
  callback. `tgm_last_error_object_index()`, which the header documented but
  did not define, exists.
- **C, C++, Fortran**: the streaming encoders use the requested compression
  backend. A message decoded without masks gives an empty mask.
- **C++**: an empty list of ranges is accepted by `decode_range`. Negative
  `bits_per_value` and negative timeouts are refused. A completion callback
  that throws no longer ends the process: the exception is written to `stderr`
  and discarded. C buffers and scan results are released when a result cannot
  be converted, in the synchronous and the asynchronous calls.
- **Fortran**: the lengths of the objects are checked against the data before
  any address is taken, and a string with a NUL inside is refused instead of
  being cut there.

### Security — dependency updates

PyO3 0.29 (RUSTSEC-2026-0176, RUSTSEC-2026-0177); rustls and h2
(RUSTSEC-2026-0285, RUSTSEC-2026-0258); zstd 1.6.0; ruzstd 0.9
(RUSTSEC-2026-0344); serde_json, url, libz-sys and quinn. The npm packages of
the TypeScript package and of Tensoscope are updated too, among them
maplibre-gl 5.24.2 (GHSA-jrc7-96c5-q579). Existing files decode as before.

### Changed — builds, packages and error messages

The NetCDF converter builds with HDF5 2.x (netcdf crate 0.12.1). Tensoscope no
longer installs the unused deck.gl packages. Python argument type errors are
still `TypeError`, but are worded differently: the message no longer names the
argument (it used to start with `argument 'buf':`); a note on the exception now
says `while processing 'buf'`.

### Changed — CI and release pipeline

crates.io, PyPI and npm releases use trusted publishing instead of stored
tokens. Actions are pinned to commit SHAs and updated by Dependabot. Pull
requests from forks run on GitHub-hosted runners and no longer publish a
documentation preview. The prebuilt macOS C library needs macOS 14 or later.
Mutation testing is now run by hand (`make mutants-*`). See
`docs/src/dev/releasing.md`.

### Changed — version bump

`make bump-version` now updates the project's own entries in the committed
Cargo and npm lock files, and with `RANGES=1` rewrites the dependency ranges on
tensogram packages to `>=X.Y.0,<X.(Y+1)`. `make version-check` also checks the
lock entries and fails on a range that does not admit the version, naming file
and line; `release-preflight` runs the same check. The Jupyter
`environment.yml`, still at `<0.16`, is corrected.

### Security — container image scan

The three container images are now scanned for known security problems. A HIGH
or CRITICAL finding with a fix stops a release and the image push, and only a
maintainer can approve an exception. A green `release-preflight` is now required
before a release tag. Tensoscope is now served by nginx 1.30, and its base
images are pinned by version and digest.

## [0.24.0] - 2026-07-23

### Added — symmetric metadata access across every binding

Reading the CBOR metadata frame is now **capability-symmetric** across Rust, C,
C++, Python, TypeScript, and Fortran, with Python's `Mapping` as the benchmark.
The centrepiece is a **get-optional + value-cursor** model: a single lookup
returns *either* nothing (the key is absent) *or* a borrowed value handle — so a
stored `0` / `""` is never confused with a missing key, and *wrong type* is
distinct from *absent*. The precise accessors do **no** cross-type coercion, and
nested maps and arrays are reachable **without** a JSON dump.

- **Core (Rust)** — a single source of truth in `tensogram::meta_access`:
  `MetaType`, a borrowing `MetaValue` cursor (typed `as_*`, array indexing, map
  enumeration/navigation), and `GlobalMetadata::{get, get_at, contains,
  contains_at, object, extra_view, reserved_view, get_value, get_value_at,
  num_objects}`. The dot-path / first-match / `_extra_`-fallback /
  `_reserved_`-hiding logic (previously duplicated in the FFI and CLI) lives
  here now.
- **C** — an opaque borrowed cursor `tgm_value_t` (+ `tgm_value_type`):
  `tgm_metadata_get/get_at/has/has_at`, `object/extra/reserved`,
  `tgm_value_get_type` + `as_bool/i64/u64/f64/string/bytes`, and array/map
  navigation. Strings/bytes are returned as `ptr + len` (fixing the
  interior-NUL limitation).
- **C++** — a non-owning `tensogram::meta_value` (typed `std::optional`
  accessors, array range-for, map navigation) plus `metadata::{contains,
  contains_at, get, get_at, try_get_int/uint/double/string/bool, object, extra,
  reserved}`.
- **Python** — `Metadata` is now a full `collections.abc.Mapping` (`get`,
  `keys`, `values`, `items`, iteration, `len`) with dot-path helpers
  `has_path` / `get_path` (+ `_at`) and `num_objects`; `base` / `extra` /
  `reserved` stay native `dict`s.
- **TypeScript** — `hasMetaKey` / `hasMetaKeyAt`, per-object `getMetaKeyAt`,
  and precise typed getters `getMetaString/Int/Float/Bool` (+ `*At`).
- **Fortran** — a `tensogram_value` cursor and module procedures
  `tensogram_metadata_has`, `try_get_int/float/string/bool`, `get`,
  `object/extra/reserved`, and `num_objects` (all with an optional `obj_index`
  for per-object scoping).

The existing default-returning getters (C `tgm_metadata_get_string/int/float`,
C++ `metadata::get_*`, Fortran `tensogram_metadata_get_*`) are retained
unchanged but **documented as convenience shortcuts** — they cannot distinguish
a missing key from a real value equal to the default — and are scheduled for
removal in a future major release. The metadata contract is documented in the
new *Reading Metadata* guide (`docs/src/guide/metadata.md`).

## [0.23.0] - 2026-07-20

### Added — GRIB & NetCDF semantic round-trip (`to-grib` / `to-netcdf`)

Tensogram can now reconstruct GRIB and NetCDF from a `.tgm` produced by
`convert-grib` / `convert-netcdf`, closing the loop back to the source
format. `tensogram_grib::to_grib` clones an ecCodes sample and replays a
captured reconstruction key-set (`base[i].grib_repro`), including the WMO
identification section and the ECMWF local-use section (section 2:
`grib2LocalSectionNumber`, `marsClass`/`marsType`/`marsStream`/
`experimentVersionNumber`) — `grib_compare` is clean on **all** keys for the
real ECMWF CCSDS field `2t.grib2`, and `grid_simple` / `grid_ieee` /
`grid_ccsds` values round-trip losslessly. `tensogram_netcdf::to_netcdf`
rebuilds via the safe `netcdf` crate, preserving exact attribute types
(scalar + array, via `_attr_types` / `_global_types` sidecars), masking NaNs
on encode so NaN-bearing / missing values survive, and writing atomically
(temp file + rename). New feature-gated CLI subcommands `to-grib` /
`to-netcdf` (multi-message reassembly), with end-to-end tests that compare in
the source format using `grib_compare` / `ncdump` (skipped, not failed, when
the native tools are absent).

### Added — per-object metadata accessors in the C FFI

The C API previously exposed metadata only through first-match getters
(`tgm_metadata_get_string/int/float`, which search every `base[i]` and
return the first hit), so per-object metadata in a multi-object message was
unreachable — forcing C clients (e.g. the `ushow` viewer) to reimplement CBOR
parsing to walk the metadata frame. New accessors scope the lookup to a
single object, the C equivalent of Rust's `meta.base[i].get(key)`:

- `tgm_metadata_get_string_at(meta, obj_index, key)`
- `tgm_metadata_get_int_at(meta, obj_index, key, default)`
- `tgm_metadata_get_float_at(meta, obj_index, key, default)`

Plus a JSON export for callers that want to enumerate/display an object's full
metadata without knowing the key set (mirrors Python's `meta.base[i]` dict):

- `tgm_metadata_object_to_json(meta, obj_index)`
- `tgm_metadata_to_json(meta)`

The C++ wrapper gains matching `metadata::get_string_at/get_int_at/
get_float_at/object_to_json/to_json`. Existing functions are unchanged.

### Added — Python `to_grib` / `to_netcdf` bindings

The reverse conversions are now bound in Python, mirroring the `convert_*`
import side: `tensogram.to_grib(messages) -> bytes` concatenates the
reconstructed GRIB, and `tensogram.to_netcdf(messages, path)` reassembles
every message into one file (feature-gated, with the same stub / error-mapping
convention as `convert_grib` / `convert_netcdf`).

### Changed — `tensogram-earthkit` ported to earthkit-data 1.x

earthkit-data 1.0 replaced the flat dict metadata model (`UserMetadata` +
`ArrayField`) with a typed field-component model and namespaced keys. The
plugin is ported to it: MARS metadata maps onto earthkit's own field
components (parameter / time / vertical / ensemble) with the full request
preserved under `labels.mars`, the reader/encoder implement the new 1.x
abstract hooks, and a source-lifetime fix keeps bytes-backed temp files alive.
The dependency is now `earthkit-data>=1.0.2,<2` (it binds earthkit internals,
which change across majors).

### Changed — deterministic toolchain + repo-wide rustfmt

Added `rust-toolchain.toml` (pinning the toolchain + `rustfmt`/`clippy`) and
`rustfmt.toml` (`style_edition = "2024"`) so `cargo fmt` / `clippy` are
deterministic across dev and CI, and normalised the crates previously excluded
from the workspace fmt check. `make rust-fmt` is now the single source of the
fmt check and covers those excluded crates (grib / netcdf / wasm / bindings /
fuzz), so they can no longer drift.

### Fixed — portability and packaging

- `to-grib` resolved the ecCodes sample path portably (honouring
  `ECCODES_SAMPLES_PATH` / `ECCODES_DIR`, then well-known locations) so it works
  on macOS/Homebrew, not just Debian's `/usr/share/eccodes`.
- macOS PyPI wheels pin `MACOSX_DEPLOYMENT_TARGET=13.0` (canonical spelling),
  aligning the floor with the ECMWF binary stack.
- NetCDF unpacking drops the now-stale CF packing attributes
  (`scale_factor`/`add_offset`/`_FillValue`/`missing_value`/`valid_*`) so an
  unpacked f64 variable is not double-unpacked and does not hit a `_FillValue`
  type mismatch on write-back.
- FFI string getters return NULL (not a truncated empty string) for metadata
  values not representable as a C string, and document the numeric/bool
  coercion and the `"version"` pseudo-key.
- Resolved `cargo audit` advisories (`crossbeam-epoch`, `quinn-proto`) and
  bumped `esbuild` (dev tooling) for GHSA-g7r4-m6w7-qqqr.
- `make python-dist` is self-contained (installs `maturin` into the venv).

### Stats

Verified this cycle (skipped-not-failed where native tools/libs are absent):
Rust FFI 189 + 32 doctests; C++ 186 (ctest); `tensogram-netcdf` 30 + 44 + 10;
`tensogram-grib` 46 + 20 + 7; `tensogram-earthkit` 140 (against earthkit-data
1.0.2); plus the Python and workspace suites. The full multi-language matrix
(grib/netcdf + macOS) runs green in the `release-preflight` CI workflow.

## [0.22.0] - 2026-06-20

### Fixed — npm package now ships the WASM blob

The published `@ecmwf.int/tensogram` npm package was missing its entire
`wasm/` directory — including `tensogram_wasm_bg.wasm` — making the
package unusable for consumers. `wasm-pack` writes a `.gitignore`
containing `*` into its output directory, and `npm` honours that nested
ignore file when building the tarball, silently dropping every file in
`wasm/` even though `wasm` is listed in the package `files` allowlist.
A `prepack` script now removes that generated `.gitignore` before the
tarball is built, so the WASM glue and binary are included. The
`publish-npm` workflow gained a guard step that fails the publish if the
`.wasm` blob is absent from the packed tarball, so the regression cannot
recur silently.

### Added — `tensogram.__version__` in the Python package

The Python `tensogram` module now exposes `__version__` (e.g.
`"0.21.0"`). It is stamped into the compiled extension from the bindings
crate's `CARGO_PKG_VERSION`, so it always matches the installed binary
and tracks the project `VERSION` file through the existing
`make bump-version` single-source-of-truth tooling.

### Fixed — CONTRIBUTING project-structure tree

The project-structure tree in `CONTRIBUTING.md` was missing several
directories that have since been added: the `python/tensogram-anemoi`
and `python/tensogram-earthkit` packages, the top-level `fortran/`,
`typescript/`, and `tensoscope/` trees, and the `fortran/`, `typescript/`,
and `jupyter/` example directories. The tree now reflects the current
layout.

### Changed — `make` build targets and full-stack `make all`

`make all` now compiles **every** language surface before the test and
lint gates, via a new `build` aggregate: `rust-build`, `python-build`,
`ts-build`, `cpp-build`, `wasm-build`, `cargo-c-build`, and the Fortran
binding (linked against a repo-local cargo-c install prefix at
`build/ffi-prefix`, so there are no writes outside the tree and
`make clean` removes it). New standalone targets `rust-build`
(`cargo build --workspace`) and `wasm-build` (`wasm-pack` →
git-ignored `build/wasm`), plus a `docs` alias for `docs-build`. The
`cargo-c-smoke` target is renamed `cargo-c-test` and now runs the
`tensogram-ffi` unit/integration tests in addition to the cargo-c
install smoke test.

### Added — `make release-check` release-readiness gate

A new `make release-check` runs the release-only gates that `make all`
does not: `version-check`, the optional-feature test surface
(`remote` / `remote,async`), crate-tarball packaging plus a leaf-crate
`cargo publish --dry-run`, the cargo-c header-drift diff, Python wheel +
`twine` metadata validation, and an npm-tarball wasm-blob guard. Run it
after a green `make all` when preparing a release; it is the
locally-runnable subset of the `release-preflight` CI workflow. The full
release procedure is documented in `docs/src/dev/releasing.md` and
`AGENTS.md`.

### Added — documented end-to-end development workflow + `CODEOWNERS`

`AGENTS.md` and `CONTRIBUTING.md` now carry a single "Development workflow"
section that maps each lifecycle phase (onboard → plan → branch → develop →
PR → review → release) to the bundled `.prompts/` slash-command skills (and,
where available, specialised subagents), and documents a branch-naming
convention (`<type>/<kebab-summary>`, matching the commit types). The
`prepare-make-pr` and `make-release` skills and CONTRIBUTING's gate step now
defer to `make all` (and `make release-check` / `make bump-version` for
releases) instead of re-listing raw per-tool commands, removing duplicate
sources of truth. A new `.github/CODEOWNERS` auto-requests review from the
maintainers, and a "Review & merge" policy documents PR-only landing on
`main`, code-owner approvals (two for the wire format / C ABI / security code),
green CI, and a choice of merge strategy (squash, rebase, or merge commit;
release PRs default to rebase). Mutation testing stays a deliberate,
human-initiated step and is explicitly excluded from the default gate.

### Fixed — `resolve_compression` unused-parameter warnings under `--no-default-features`

`resolve_compression`'s `encoding`/`filter` parameters are consumed only
by the feature-gated `szip`/`blosc2` arms, so a `--no-default-features`
build (exercised by `make check`) warned they were unused. Scoped an
`allow(unused_variables)` precisely to that build configuration rather
than suppressing it globally.

### Added — version-bump tooling (`make bump-version` / `make version-check`)

A new `scripts/bump_version.py` (zero-dependency, run with plain `python3`)
rewrites the project version across every manifest that carries it — the root
`Cargo.toml` `[workspace.package]` version, the non-member crate Cargo.tomls,
all internal `version = "=X.Y.Z"` dependency pins, every Python
`pyproject.toml`, the version-controlled `package.json` files, and the Fortran
`fpm.toml` / `CMakeLists.txt`, plus the `tensoscope/` viewer app and the two
self-referential version blocks of its committed `package-lock.json` — then
greps the tree for stragglers, separating dependency *constraint ranges* (which
encode a deliberate `<` ceiling and need human review) from unexpected
leftovers. Exposed as `make bump-version VERSION=X.Y.Z`. The companion
`make version-check` is a no-edit CI guard that fails when any manifest drifts
from the `VERSION` file. The generated, git-ignored
`typescript/wasm/package.json` is deliberately left untouched (it is
regenerated from the crate version at build time). The version
single-source-of-truth section of `AGENTS.md` now points at this tooling
instead of a hand-maintained checklist.

The `tensoscope/` viewer was at `0.20.0`, out of step with the project; it now
follows the shared project version like every other subpackage and is kept in
sync by the tooling above.

### Changed — graceful async runtime shutdown (`tgm_runtime_shutdown_blocking`)

`tgm_runtime_shutdown_blocking(timeout_ms)` (and the C++ wrapper
`tac::runtime_shutdown_blocking`) is now a real graceful shutdown rather
than a no-op stub. It blocks for up to `timeout_ms` while in-flight tasks
drain on the shared async runtime, then returns the count of tasks that
had not finished by the deadline (`0` on a clean drain) so callers can
log or abort. The runtime is single-shot: once shut down it is never
rebuilt, every subsequent `tgm_async_*` call fails fast with
`TGM_ERROR_IO` ("runtime has been shut down"), and a second shutdown is
an idempotent no-op. The C ABI is unchanged. Internally the runtime
singleton moved from a `OnceLock` to a takeable state machine (so
`shutdown_timeout` can consume the owned runtime), and a live-task
counter tracks not-yet-drained work. See the
[C++ Async API](docs/src/guide/cpp-async.md) "Runtime configuration"
section.

### Changed — structural descriptor/payload size check on decode

The decode pipeline now rejects a data object whose descriptor claims a
decoded size that is structurally inconsistent with the frame's on-disk
payload, **before** any decompression or allocation runs. The check is
exact (equality in both directions) for the two pipelines whose decoded
size is fully determined by the descriptor: uncompressed `encoding=none`
(`num_values × dtype_width`, or `ceil(num_values / 8)` for the bitmask
dtype) and uncompressed `encoding=simple_packing`
(`ceil(num_values × bits_per_value / 8)`). A mismatch surfaces as a new
`PipelineError::DescriptorSizeMismatch` naming the claimed vs. payload
byte counts — a precise, operator-legible error instead of a downstream
"failed to reserve" or a silently-tolerated trailing-byte payload. This
also closes the gap where the `simple_packing` decoder previously
ignored *too-much* payload data.

Compressed codecs are deliberately not gated by a size heuristic: their
decoded size cannot be derived from the payload without decompressing,
and any fixed expansion-ratio ceiling would risk false-rejecting
legitimately highly-compressible scientific data. A hostile compressed
descriptor continues to fail gracefully at the fallible decompression
allocation (a structured error, never a process abort).

### Added — Fortran interface (synchronous core)

A Fortran 2008 binding (`fortran/`) over the existing `libtensogram`
C ABI — no new C or Rust code. `tensogram_encode` / `tensogram_to_array`
encode and decode native Fortran arrays through a single generic
interface over **dtype** (`real32`, `real64`, `int32`, `int64`) and
**rank** (`0`–`7`), implemented as explicit per-rank specifics expanded by
the C preprocessor from per-rank templates (`fortran/src/tgm_*.inc` in the
`.F90` module) — so the library compiles clean under
`-std=f2008 -Wall -Wextra -Werror`, with no F2018-only assumed-rank or
`SELECT RANK`. Decoded objects are inspected with `tensogram_num_objects`
/ `_object_ndim` / `_object_shape` / `_object_dtype`. The surface uses
idiomatic `tensogram_*` procedures, RAII handle types (`tensogram_buffer`
/ `tensogram_message`), and a non-copyable handle guard that `error stop`s
on an accidental `b = a` rather than aliasing and double-freeing. The CI
`fortran-f2008-check` gate keeps the library F2008-conformant; note that
gfortran emits a benign `f08/0011` advisory for the RAII handle types when
used as *locals* under `-std=f2008` (valid F2008), so application and
example code uses `-std=f2018`.

A multi-message **file API** completes the synchronous surface:
`tensogram_file_open` / `_create` / `_message_count` / `_append`
(generic, encodes one array per message) / `_decode_message` /
`_read_message`, with a non-copyable `tensogram_file` RAII handle and
1-based message indices. New `examples/fortran/file_api.f90` shows the
append-then-random-access pattern.

**Metadata ergonomics and the encoding pipeline.** Encode and append now
accept optional `encoding` / `filter` / `compression` (e.g. lossless
`compression="zstd"`). Per-object application metadata is built with the
zero-dependency `tensogram_meta` builder (`add_string` / `add_int` /
`add_real` / `base_json`, with JSON escaping) and read back with
`tensogram_message_metadata` + the dot-notation getters
`tensogram_metadata_get_string` / `_int` / `_float`.

**Streaming encoder.** `tensogram_streaming_encoder` writes a single
multi-object message to a file progressively — preamble + header metadata
on `_create`, one data-object frame per `_write` (generic over dtype and
rank, with optional compression), footer + postamble on `_finish` —
without buffering the whole message. Non-copyable RAII handle;
`tensogram_streaming_encoder_count` reports progress. New
`examples/fortran/streaming.f90`.

**Cross-language parity.** New tests assert the column-major contract in
both directions against a C/C++ reader/writer — a Fortran-encoded
`a(ni,nj)` decodes in C/C++ as the transpose `[nj,ni]`, and a C/C++-encoded
`[nj,ni]` tensor decodes in Fortran as `out(ni,nj)` — bit-identically and
through a lossless (zstd) pipeline. The same is checked **both ways**
against Python/NumPy (Fortran→Python and Python→Fortran).

Native array ergonomics come from the Fortran 2008 `contiguous`
attribute, so the array descriptor never crosses the FFI boundary. A
Fortran `a(ni,nj)` is written with the on-wire shape/strides reversed to
C order: Fortran↔Fortran round-trips are bit-identical, while a NumPy / C
reader sees the transpose `(nj, ni)`. A Fortran→Python parity test
verifies this contract.

CMake is the build system of record (pkg-config discovery of
`tensogram.pc`); an `fpm` manifest is retained as a Fortran-native
devloop. New `examples/fortran/encode_decode.f90`, the user guide
`docs/src/guide/fortran-api.md`, and `make fortran-build` /
`fortran-test` targets.

### Added — Asynchronous C++ API

A header-only asynchronous read/write surface for the C++ wrapper,
sharing Tensogram's internal tokio runtime with no tokio types in the
public API. Three opt-in frontends layer on one callback-based FFI
core: `tensogram/async/callback.hpp` (C++17, always available),
`tensogram/async/std_future.hpp` (C++17, `std::future<T>`), and
`tensogram/async/coro.hpp` (C++20 `task<T>` + `co_await`, with an
`async_for_each` message walker). The surface covers async file open,
message count/read, decode (message / metadata / object), and a
local-file streaming encoder for the producer side — all with
cancellation tokens and per-call timeouts (`TGM_ERROR_CANCELLED` /
`TGM_ERROR_TIMEOUT`). A contained multi-thread tokio runtime (default
workers `min(num_cpus, 8)`) drives the work; a separate dispatcher pool
runs user callbacks so a slow callback cannot starve I/O.

`async_file::open_remote` reads `.tgm` files over an object store or a
`file://` URL (`s3://`, `gs://`, `az://`, `https://`, `file://`) on all
three frontends; enable it with the CMake `TENSOGRAM_ASYNC_REMOTE`
option (FFI `async-remote` feature, which also turns on object_store's
`fs` backend for `file://`). The async streaming encoder produces
byte-identical output to the synchronous encoder, so async-written
files round-trip through every binding.

New caller examples `examples/cpp/19`–`24` and user guides
`docs/src/guide/cpp-async.md` and
`docs/src/guide/cpp-streaming-async.md`.

## [0.21.0] - 2026-04-29

### Added — Decode-time hash verification with per-frame `HASH_PRESENT` flag

Every frame header now carries a `FrameFlags::HASH_PRESENT` bit (#111).
Decoders can opt in to verifying recorded `xxh3_64` digests for the
data frames they actually consume — partial-decode workloads still
skip frames they do not touch. The presence bit cleanly separates
"no hash recorded" from a 1-in-2^64 legitimate digest of zero, which
the old zero-slot-as-absence convention conflated. Wire-format-version
3 is unchanged: the flag uses a previously-unused common-flag bit, so
existing 0.20.x readers see the new bytes as a no-op and existing
0.20.x writers produce frames that 0.21.0 readers accept (with the
flag clear, hashes still discoverable but not auto-verified).

The opt-in surface is symmetric across bindings: `verify_hash: true`
on the Rust `DecodeOptions`, `verify_hash=True` on the Python `decode`
and `decode_range` calls, `{ verifyHash: true }` on the TypeScript
`decode` API. xarray and zarr backends pass the flag through to
underlying decode calls.

### Added — Pre-built FFI release binaries and `cargo-c` support

C and C++ users can now consume `tensogram-ffi` without the Rust
toolchain (#110). Tag pushes trigger a new `publish-ffi.yml` workflow
that builds release tarballs for Linux x86_64, Linux aarch64, macOS
x86_64 and macOS aarch64 inside `manylinux_2_28` (Linux) and
GitHub-hosted (macOS) runners, then attaches them to the GitHub
Release. Each tarball is rooted for `/usr/local`, packed with
`uid=0/gid=0`, and contains:

- `lib/libtensogram.{so,dylib,a}` with proper SONAME / `install_name`
  versioning
- `lib/pkgconfig/tensogram.pc`
- `include/tensogram/tensogram.h`
- `share/doc/tensogram/{LICENSE,README.md,INSTALL.md}` (FHS layout)

`cargo cinstall -p tensogram-ffi --prefix=$HOME/.local --libdir=lib`
produces the equivalent layout from source. New
`docs/src/guide/c-api.md` documents the three install paths
(pre-built tarball, `cargo cinstall`, in-tree `cargo build`),
the pkg-config / CMake / manual linking recipes, memory-ownership
rules, and the pre-1.0 SONAME policy.

### Changed — Stricter encode/decode input validation

Several silent input-coercion paths now return typed errors instead
of accepting malformed input (#109). Defaults stay reserved for
genuinely-absent input; never for malformed input.

- `hash::verify_hash` rejects unknown algorithm names with
  `TensogramError::Metadata`. Forward-compat for new algorithm names
  lives in the validator (`IssueCode::UnknownHashAlgorithm`), not in
  the integrity-check helper.
- `metadata::cbor_to_global_metadata` rejects non-text top-level keys
  (the schema uses text keys per RFC 8949 §4.2 + WIRE_FORMAT.md §6),
  and rejects collisions between explicit `_extra_` and free-form
  top-level keys (earlier silently preferred `_extra_`).
- `metadata::cbor_to_index` and `cbor_to_hash_frame` reject non-text
  keys for closed schemas with no forward-compat slot.
- `streaming::StreamingEncoder::new` rejects
  `AggregateHashPolicy::Header` and `::Both` with a clear error,
  replacing a silent header→footer coercion that made the docs
  disagree with the code.
- The two `create_header_hashes` / `create_footer_hashes` boolean
  flags collapse into a single `aggregate_hash: AggregateHashPolicy`
  enum (`Auto | None | Header | Footer | Both`). `Auto` resolves at
  the encoder boundary: buffered → `Header`, streaming → `Footer`.
- Codec parameter accessors distinguish "key absent" (use default)
  from "key present but wrong type" (return error). Touches
  `zstd_level`, `blosc2_clevel`, `blosc2_codec`,
  `sp_decimal_scale_factor`. `get_f64_param` rejects integers outside
  the f64 exact-representable range `[-2^53, 2^53]`.
- `validate_mask_params` enforces a per-method allow-list of params
  keys (e.g. `level` is invalid on `rle`, valid on `zstd`).

### Added — Re-enabled macOS CI jobs and a new `cargo-c` smoke job

The `main-macos` and `cpp-macos` self-hosted jobs that had been
disabled while the runner pool was unhealthy run on every push and
PR again. A new `cargo-c (C API)` job runs `cargo cbuild` plus
`cargo cinstall` plus the C-API smoke test on every PR, plus a
header-byte-identity diff between the cargo-c-installed header and
the in-tree `rust/tensogram-ffi/tensogram.h` so any divergence is
caught at PR time rather than at consumer-link time.
`release-preflight.yml` runs the same checks before tagging.

### Fixed — Two silent-drift bugs in the C++ build path

The committed `cpp/include/tensogram.h` was a hand-vendored copy of
the cbindgen output that had drifted from
`rust/tensogram-ffi/tensogram.h` — declarations added to the FFI
after the last manual sync existed in the auto-generated header but
were missing from the committed copy, so any C/C++ caller using the
latter would fail to compile. Deleted the duplicate; CMake now
consumes the canonical generated header directly.

`cpp/CMakeLists.txt` wrapped `cargo build` with
`add_custom_command(OUTPUT …)`, which made CMake skip the cargo
invocation whenever the `.a` file existed on disk regardless of
whether the Rust source had moved on. Replaced with
`add_custom_target` so cargo runs unconditionally and its own
incremental cache decides freshness in milliseconds.

### Refactored — `num_elements` helper, pipeline config resolver, error enums

Smaller refactor (#107) ahead of #109's strict-input changes:
extracted a shared `num_elements` helper used across
`DataObjectDescriptor` consumers, split the pipeline config resolver
into orthogonal stages, and marked the error enums
`#[non_exhaustive]` so future variants do not break consumer code.

### Changed — `AGENTS.md` and `make-further-pass` guardrails

Two durable principles documented in `AGENTS.md` after the
silent-drift bugs: derived artefacts have one source of truth (or a
CI regenerate-and-diff guard), and build-system wrappers must not
replace the inner tool's freshness logic. `make-further-pass.md`
gains executable greps for these classes plus a clean-room rebuild
gate at Pass 5+.

### Stats

- **Rust**: 545 lib tests + remote_http integration + benchmarks lib
- **Python**: core, xarray, zarr suites green
- **TypeScript**: vitest tests green (incl. new
  `decodeVerifyHash.test.ts`)
- **C++**: 146 ctest binaries + 14 examples
- **C API**: new `cpp/tests/test_cargo_c_smoke.sh` end-to-end smoke
  test (encode → decode round-trip via pkg-config flags)

## [0.20.0] - 2026-04-26

### Changed — Remote bidirectional walker is now the default

The remote backend now uses a pipelined bidirectional walker out of
the box across Rust, Python, and TypeScript.  Each iteration fetches
the next forward preamble, the next backward postamble, AND the
previous iteration's candidate-preamble validation in parallel,
collapsing the per-round critical path from 2 RTTs to 1 RTT.  On
real-network workloads the open-time scan and tail / middle access
are roughly half the wall-clock of forward-only.

Existing `.tgm` files gain the speedup automatically — the walker is
reader-side only, with no migration, no re-encoding, and no wire-format
bump.  Force forward-only with `RemoteScanOptions { bidirectional: false }`
(Rust), `bidirectional=False` (Python), or
`{ bidirectional: false }` (TypeScript) when an adversarial server
might serve disagreeing forward/backward reads or when the consumer
specifically wants serial Range fetches.

The Rust + Python remote backend uses two independent `get_range`
futures joined via `tokio::join!` instead of `object_store::get_ranges`
to avoid the coalescer's 1 MiB merge gap collapsing paired probes
into one large slab fetch.  TypeScript gates the eager footer-region
fetch on the just-validated preamble's flags so header-indexed
messages don't pay a discarded-fetch round trip.

A new full-discovery scanner `scan_pipelined_async` runs entirely
off the state mutex, accumulates layouts in local `Vec`s, and
commits via `record_forward_hop` / `record_backward_hop` only after
the loop terminates (cursors meet, target index reached, or a
walker anomaly bails).  Returning `Ok(false)` on snapshot drift
ensures concurrent callers' partial state is never exposed as a
final result; the new
`bidir_message_count_race_with_partial_target` regression test
pins this invariant.

### Added — Remote-scan walker microbench across Rust, Python, and TypeScript

Three benchmark harnesses (Rust Criterion + metrics bin, Python
custom argparse, TypeScript Vitest + Node runner) share a fixture
roster and a `cold_open_plus_operation_plus_close` sample contract.
NDJSON sidecars at `target/remote-scan-bench/{rust,python,typescript}.ndjson`
share an identical schema for cross-language analysis.

New fixtures (`thousand-msg.tgm`, `hundred-msg-footer.tgm`,
`thousand-msg-footer.tgm`, `streaming-tail.tgm`) generated by
`tests/remote-parity/tools/gen_fixtures.py`.

### Added — Remote-scan tracing examples

`examples/rust/src/bin/18_remote_scan_trace.rs` and
`examples/typescript/18_remote_scan_trace.ts` subscribe to the
dispatcher's `tensogram::remote_scan` events (`mode`, `hop`,
`gap-closed`, `footer-eager`, ...).

### Fixed — Bidirectional opt-out chain across three languages

Three latent bugs would have silently overridden `bidirectional=False`
opt-out under any default change:

- `python/bindings/src/lib.rs:scan_opts_for` collapsed `false` to
  `None`, which the Rust layer reroutes through
  `RemoteScanOptions::default()`.  Fixed to always emit explicit
  `Some(RemoteScanOptions { bidirectional })`.
- `tests/remote-parity/drivers/rust_driver` had the same
  `.then_some(...)` chain.  Fixed to always pass explicit options.
- `typescript/src/file.ts` validated `concurrency: 1` against the
  literal `bidirectional === true`, letting `{concurrency: 1}` bypass
  the guard once the default flipped.  Lifted to use a pre-computed
  `effectiveBidirectional`.

### Fixed — Fixture validator now checks postamble agreement

`tests/remote-parity/tools/gen_fixtures.py` previously checked only
the preamble's `total_length` field; the postamble carries a
mirrored copy that the bidirectional walker reads to locate a
message backward.  Validator now requires
`preamble.total_length == postamble.total_length` on every message
(both zero on the streaming-tail's final message, both non-zero
elsewhere).

### Fixed — Pipelined walker rejects backward candidates that overlap forward

`scan_pipelined_async` (Rust) and `runPipelinedBidirectional` (TS)
checked the same-message-meet equality but not the partial-overlap
case where a backward candidate's `msg_start` lands strictly inside
the just-committed forward window.  On the target-driven path
(`scan_pipelined_async(Some(n))`) the loop could break out via the
target check before the next-iteration gap-bail fired, the post-loop
drain would then validate `pending` against attacker-planted preamble
bytes (valid MAGIC + matching length), and the commit phase would
write two overlapping layouts.  Fixed in both languages by adding an
inline `msg_start < fwd_cursor` (post-hop) guard between the
same-message-meet check and the `pending` queue: Rust returns
`Ok(false)` so the per-round walker fallback's `apply_round_outcomes`
catches the overlap via its `msg_end > layout.offset` rejection;
TS sets `bailReason = 'backward-overlaps-forward'` and breaks.  New
`pipelined_overlapping_backward_candidate_bails_to_fallback`
regression test forges a corrupted file that exercises the attack
path.

### Fixed — Pipelined walker handles same-message meet without bailing

`scan_pipelined_async` was passing the post-forward-hop `fwd_cursor`
to `parse_backward_postamble` as `snap.next`.  When backward
identified the message forward had just committed (1-msg files,
odd-count crossover), the parser tripped its overlap guard, the
walker returned `Ok(false)`, and all locally-accumulated forward and
backward layouts were discarded — `message_count_async` /
`message_layouts_async` then fell back to the per-round walker.  Fixed
by snapshotting `pre_iter_fwd_cursor` before the forward parse
advances `fwd_cursor` and detecting the same-message case explicitly,
mirroring the TypeScript pipelined walker's existing handling.  Two
new regression tests (`pipelined_one_message_completes_without_fallback`,
`pipelined_three_messages_odd_count_meet_completes_without_fallback`)
call `scan_pipelined_async` directly and assert `Ok(true)` so the
outer fallback can't mask a future regression.

### Fixed — Pipelined walker validates backward preamble before footer GET

`validatePending` in the TypeScript pipelined walker issued the
speculative footer-region Range GET before
`validate_backward_preamble_outcome` confirmed the candidate
preamble was well-formed.  On a `Format`-rejected or unparseable
candidate the footer GET was wasted.  An attacker who plants byte
sequences with valid MAGIC + FOOTER_INDEX flag bits but a
`total_length` that doesn't match the postamble's claim could
force a wasted Range request per backward candidate.  Reordered so
the WASM validator runs first; only on a fully validated preamble
does the footer fetch run.

### Fixed — Per-iteration sibling cancellation in TypeScript pipelined walker

The TS pipelined walker's `Promise.allSettled` over forward preamble +
backward postamble + candidate-validation fetches waited for ALL three
to settle, so one fast rejection plus one hung Range GET would stall
the round indefinitely.  Reintroduced per-iteration child
`AbortController` whose `signal` is passed to every `fetchRange` via
`overrideSignal`; on first sibling failure a `p.then(undefined, () =>
childAc.abort())` watcher aborts the rest, and the caller's top-level
`ctx.signal` is forwarded into the child via a `{ once: true }`
listener that's removed in `finally`.  The footer-region fetch inside
`validatePending` also now passes through the same child signal, and
the `try/finally` covers the full iteration body so parent
cancellation propagates throughout.

### Fixed — Bench mock-server log accumulation under Vitest

The Vitest wall-clock bench previously generated a fresh `bench-${counter}`
run_id per iteration; the parity mock server retained per-run_id logs in
memory until `/_reset`, so across Vitest's many statistical samples the
`run_id → log[]` map grew unbounded.  Added a `--no-log-requests` CLI
flag to `tests/remote-parity/mock_server.py` that flips
`_ServerState.append` into a no-op, and `remote_scan.bench.ts` passes it
on spawn.  `run_parity.py` and the deterministic NDJSON metrics runner
leave logging enabled because they read the log to extract counters.

### Fixed — Mock HTTP server commits counter record before writing response

`rust/benchmarks/src/mock_http.rs` `handle_one` was pushing the
`RequestRecord` into the counter mutex AFTER `stream.write_all`
returned.  The test's client returns as soon as it reads the response
bytes, but the worker thread's record push is a separate operation that
races with the next request's `snapshot()` — surfacing as a flaky
`counters_segregate_methods_and_ranges` with `total_requests = 1`
instead of `2`.  Refactored so each branch returns
`(status, response_bytes, response_buf)`, the counter record is pushed,
then `stream.write_all` runs once over the buffer.

### Fixed — Mock server orphaned on startup timeout

`startMockServer` in both `run_remote_bench.ts` and
`remote_scan.bench.ts` rejected the start promise on the 10s
URL-announce timeout but didn't terminate the spawned python child,
leaving an orphaned `mock_server.py` running after the bench runner /
Vitest exited.  Added `proc.kill('SIGTERM')` in both timeout handlers
right before reject; Python's http.server handles SIGTERM cleanly.

### Documentation

- `plans/WIRE_FORMAT.md §9.3` rewritten with the format-vs-transport
  taxonomy: in-memory `ScanOptions` vs remote `RemoteScanOptions`.
- `docs/src/guide/remote-access.md` and
  `docs/src/guide/typescript-api.md` updated with the bidirectional
  default and the reader-side migration story.

## [0.19.0] - 2026-04-25

### Added — `tensogram doctor` environment diagnostics subcommand

New top-level CLI subcommand that reports compiled-in features, backend
library versions, and runs a self-test of the encode/decode pipeline plus
the GRIB and NetCDF converters.

```bash
tensogram doctor          # human-readable output
tensogram doctor --json   # machine-parseable JSON
```

- **Build section**: crate version, wire-format version, target triple, profile.
- **Compiled-in features**: one row per known feature (`szip`, `zstd`, `lz4`,
  `blosc2`, `zfp`, `sz3`, `threads`, `remote`, `mmap`, `async`, `grib`,
  `netcdf`).  Each `on` row shows the backend library name, linkage model
  (FFI or pure-Rust), and version string queried at runtime where possible.
- **Self-test**: encode/decode round-trips for every compiled-in codec, plus
  converter smoke tests using embedded binary fixtures.  Disabled codecs emit
  `Skipped` rather than failing.
- **Exit codes**: `0` healthy, `1` when any self-test row fails.
- **Library API**: `tensogram::doctor::run_diagnostics()` returns a
  serialisable `DoctorReport` for programmatic use.

### Added — earthkit-data integration (`tensogram-earthkit`)

New pip package at `python/tensogram-earthkit/` that registers
Tensogram as a first-class **source** and **encoder** with
[`ecmwf/earthkit-data`](https://github.com/ecmwf/earthkit-data), so
`.tgm` content flows through the same surface that already handles
GRIB, NetCDF, BUFR, and Zarr.

```python
import earthkit.data
src = earthkit.data.from_source("tensogram", "file.tgm")
ds  = src.to_xarray()           # non-MARS path
fl  = src.to_fieldlist()        # MARS-tagged path
src.to_target("tensogram", "out.tgm")  # round-trip via the encoder
```

- **Source plugin** — `earthkit.data.sources.tensogram` accepts local
  paths, remote URLs (`http(s)`, `s3`, `gs`, `az`),
  bytes / bytearray / memoryview, and byte streams.  Bytes are
  materialised to a temp file unlinked via `weakref.finalize`.
- **Encoder plugin** — `earthkit.data.encoders.tensogram` writes
  lossless `.tgm` from FieldLists or xarray Datasets, preserving MARS
  keys on round-trip.  Tuned encoding pipelines (lossy / compressed)
  remain a deliberate follow-up (see `plans/TODO.md`).
- **Dual decode paths** — MARS-tagged tensograms surface as a MARS
  FieldList whose `to_xarray()` delegates to `tensogram-xarray`; non-
  MARS tensograms go straight to xarray.  The per-object MARS
  discriminator (`base[i]["mars"]` non-empty) is the single branch
  point.
- **Array-namespace interop** — numpy, torch, cupy, jax via
  `earthkit-utils.array`, inherited from
  `earthkit.data.sources.array_list.ArrayField` (no duplication).
- **Shipped artefacts** — 86 pytest cases (140 collected after
  parameterisation), docs page at
  `docs/src/guide/earthkit-integration.md`, end-to-end example at
  `examples/python/18_earthkit_integration.py`, dedicated
  `Test (earthkit-data integration)` CI job (Linux), and
  `Makefile` targets `earthkit-install` / `earthkit-test` /
  `earthkit-lint`.

### Added — remote bidirectional scan walker

Remote `.tgm` scans can now walk **from both ends of the file
simultaneously** via paired HTTP `Range` fetches.  For multi-message
remote files this halves the wall-clock latency of cold scans
(forward and backward fetches run as concurrent `Promise.allSettled`-
style futures), and it lets a scan recover when one direction hits
locally-corrupt data: backward state is treated as the suspect
whenever the two directions disagree, so forward stays canonical.

- **Bidirectional walker** — new `RemoteScanOptions` carries the
  walker mode; default scans dispatch paired forward / backward
  `Range` fetches and reconcile via `commit_or_yield_backward`,
  emitting a single deterministic message stream.  `scan_fwd_step`
  is now a bounded helper reusable from both modes.
- **Backward-corruption recovery** — when forward and backward
  disagree (gap below `min_message_size`, forward `msg_end >
  prev_scan_offset`, etc.) the walker calls `disable_backward` with
  a named reason (`gap-below-min-message-size`,
  `forward-exceeds-backward-bound`, …), drops any layout the
  backward state had collected, and continues forward against
  `file_size` — matching what forward-only would have done at the
  same offset.
- **Scan-state hardening** — saturating arithmetic on the
  scan-state guards (`pos + min`, `bound`, `prev_scan_offset`),
  closing an async stale-dispatch race where a delayed backward
  result could arrive after the lock had been released and the
  state advanced, and fixing the gap-too-small fallback to no
  longer drop `suffix_rev` on its way out.  The scan emits trace
  spans recording mode, per-hop offset, and length so a single
  `tracing` subscriber can replay any divergence.
- **Tests** — 23 new tests covering the bidirectional taxonomy
  (paired-fetch happy path, backward-only fallback, same-message
  overlap, every disable-backward reason), all on top of the
  existing forward-only baseline which remains byte-identical.
- **TS walker** — the TypeScript surface gains a stub entry in
  `plans/TODO.md` to leverage WASM exports of the parser primitives
  (`parse_backward_postamble_outcome`,
  `validate_backward_preamble_outcome`,
  `parse_forward_preamble_outcome`, `same_message_check`) so the
  JS walker is a thin dispatch layer over Rust, not a parallel
  implementation.

### Changed — `simple_packing` ergonomics: auto-compute + `sp_*` key rename

The encoder now auto-computes `sp_reference_value` and
`sp_binary_scale_factor` from the input data when they are absent
from the descriptor, so the simplest usable descriptor is:

```python
desc = {"type": "ntensor", "shape": [...], "dtype": "float64",
        "encoding": "simple_packing", "sp_bits_per_value": 16,
        "compression": "zstd"}
tensogram.encode(meta, [(desc, data)])
```

No more explicit `compute_packing_params` + dict-spread call for the
common case.

- **Wire format**: the four `simple_packing` descriptor keys have
  been renamed to match the `<codec>_<key>` convention used by every
  other codec (`szip_*`, `zstd_*`, `blosc2_*`, `zfp_*`, `shuffle_*`):

  | Old                  | New                     |
  |----------------------|-------------------------|
  | `reference_value`    | `sp_reference_value`    |
  | `binary_scale_factor`| `sp_binary_scale_factor`|
  | `decimal_scale_factor`| `sp_decimal_scale_factor`|
  | `bits_per_value`     | `sp_bits_per_value`     |

  Preamble wire version stays at 3; pre-rename v3 messages with
  unprefixed simple_packing keys are no longer readable (pre-public
  software, no deprecation path).

- **Auto-compute contract**: `sp_bits_per_value` is required at encode
  time.  `sp_decimal_scale_factor` defaults to 0 when absent.  When
  both `sp_reference_value` and `sp_binary_scale_factor` are supplied
  by the caller, the encoder trusts them verbatim (advanced / pinned
  use cases).  Pre-encoded payloads (`encode_pre_encoded`) are opaque
  and still require the full four-key explicit set.

- **`compute_packing_params`** remains public on every binding.  Its
  returned dict now uses the `sp_*`-prefixed keys so
  `desc = {..., **params}` continues to work naturally.

- **Cross-language**: identical API surface in Rust, Python, C++,
  TypeScript, and WASM.  `convert-grib` and `convert-netcdf` emit the
  new keys automatically via the centralised `pipeline::apply_pipeline`
  helper.

### Security — cross-codec preallocation hardening

Every descriptor-derived allocation on the decode path is now fallible,
and every size-arithmetic step that could wrap `usize` on hostile input
is guarded by `checked_mul` / `u128` promotion. A malformed `.tgm`
whose tensor-shape product drives `num_values × dtype_byte_width` into
the terabyte range previously aborted the decode process via infallible
`Vec::with_capacity` / `vec![_; N]` calls scattered across the codec,
encoding, filter, and bitmask layers; it now surfaces as a typed error
through the normal `Result<_, TensogramError>` channel.

- **szip** (both C-FFI via libaec and the pure-Rust `tensogram-szip`
  crate): fallible output / RSI-buffer / sample-serialisation
  reservations, `checked_mul` on `rsi × block_size × byte_width`,
  `checked_sub` on the `set_len` length math, `checked_add` on range
  arithmetic, `try_reserve_exact` + per-element `usize::try_from` on
  the FFI block-offsets conversion. The FFI backend now runs the same
  `AecParams` validator as the pure-Rust crate, including the new
  `block_size == 0` rejection shared by both.
- **simple_packing** decode: `try_reserve_exact` in every sequential
  and rayon-parallel path; `num_values × bits_per_value` promoted to
  `u128` with a new `PackingError::BitCountOverflow`; byte-count
  conversion raises `OutputSizeOverflow`.
- **Bitmask decoders** (`packing::unpack`, `rle::decode`,
  `roaring::decode`, `packing::pack` when called from RLE/Roaring
  decompress): shared `try_reserve_mask` helper; RLE run-length
  overflow check reworked to the overflow-safe form
  `run > n_elements - out.len()`; `packing::pack` is now fallible.
- **zfp / sz3**: `try_reserve_exact` on decompress and on the f64 → byte
  serialisation; `checked_mul` / `checked_add` on range arithmetic.
- **blosc2**: `checked_add` on byte-range math; range output cloned
  fallibly.
- **Shuffle** (`shuffle` + `unshuffle`): new
  `ShuffleError::AllocationFailed`; even the `element_size == 1`
  short-circuit uses a fallible `try_clone`.
- **Pipeline** (`bytes_to_f64`, `f64_to_bytes`, range bit math): all
  fallible, with `u128` promotion for the range-decode bit positions
  and `usize::try_from` at the `u64 → usize` boundary.
- **No static cap**: rejected because legitimate scientific workloads
  produce multi-GiB single objects; fallible allocation alone is
  sufficient.

### Fixed — `regular_ll` longitude convention

GRIB-derived `.tgm` files from ECMWF open-data (where the grid scans
from the dateline eastwards, `longitudeOfFirstGridPointInDegrees =
180`) rendered 180° off in Tensoscope — Sahara appeared where the
Pacific should be and vice versa.  Root cause: the converter lifted
only the ecCodes `mars` namespace, which does not include the grid's
corner coordinates, so the viewer had to guess the longitude
convention and guessed the wrong one.

- **`tensogram-grib`** now lifts the four `regular_ll` corner-point
  keys from the `geography` namespace and emits a canonical
  `mars.area = [N, W, S, E]` alongside `mars.grid`.  A new pure
  helper `compute_regular_ll_area` handles the one unambiguous
  normalisation (full-global dateline-first → `west = -180`) and
  refuses everything else it cannot express as a monotone
  `[N, W, S, E]` tuple (non-standard scan modes,
  dateline-crossing regional subdomains).  Non-`regular_ll` grids
  (`reduced_gg`, octahedral `O*`, Gaussian `N*`) are unchanged.
- **Tensoscope** reads `mars.area` when present.  For legacy files
  without it, the inference fallback is now formalised as a named
  `DEFAULT_REGULAR_LL_AREA` constant (the `[-180, 180]` dateline-
  first default already landed in #86) and emits a one-shot
  `console.warn` the first time the fallback fires, explaining
  how to re-convert for accurate geometry.

### Stats

- Rust workspace: 1546 passed, 5 ignored, 0 failed
- `tensogram` with `remote,async` features: 863 passed, 2 ignored
  (23 new tests covering the bidirectional walker)
- `tensogram-grib`: 59 passed
- `tensogram-netcdf`: 69 passed
- Python `tensogram`: 541 passed, 46 skipped
- Python `tensogram-xarray`: 242 passed
- Python `tensogram-zarr`: 235 passed
- Python `tensogram-earthkit`: 140 passed, 1 skipped (new)
- `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `mdbook build docs/`: clean

## [0.18.1] - 2026-04-23

### Added — Tensoscope: render GRIB-derived `.tgm` files without preprocessing

ECMWF-operational GRIB-derived `.tgm` files (converted via
`tensogram convert-grib`) now open directly in Tensoscope without any
Python-side coordinate preprocessing.  All changes are confined to the
browser layer — no wire-format, CLI, or core-library changes.

- **Auto-expand 1-D lat/lon axes** — files that ship 1-D latitude /
  longitude axes plus 2-D `[nLat, nLon]` data (the common GRIB /
  NetCDF layout) now auto-meshgrid in the viewer instead of requiring
  a Python pre-pass.  Already-meshgridded files pass through
  unchanged.
- **Infer lat/lon axes from `mars.grid`** — files with no explicit
  coordinate objects but `mars.grid = "regular_ll"` now have their
  axes synthesised from the data shape plus `mars.area` (default
  `[90, 0, -90, 360]`), with endpoint-exclusive longitude on full
  360° wrap.  Reduced, octahedral, and Gaussian grids (`reduced_gg`,
  `O*`, `N*`) return `null` and will need per-point coords emitted
  by `tensogram-grib` in a future release.
- **Per-message coordinate cache** — `fetchCoordinates(msgIdx)` is
  now keyed per message, so heterogeneous multi-message files with
  different grids per message each render against the right mesh
  instead of silently reusing message 0's coords.

### Fixed

- **Integer `mars.param` codes** — sidebar and field-selection on
  GRIB-derived files that use ECMWF integer param codes
  (`167`, `130`, …) no longer crash.  `decodeFieldSlice` and
  `groupByParam` coerce `bigint` param values via a safe `toNumber`
  helper.
- **Slicing on truly 2-D gridded data** — `selectField` no longer
  level-slices `[721, 1440]` meshed fields and renders them as a
  "donut in the north"; `decideSliceDim` returns `-1` when
  `total === coordLength`.
- **Slicing on packed-level 3-D fields** — `[N_lev, nLat, nLon]`
  fields with meshed coords slice on dim 0 as expected.
  `decideSliceDim` handles "one or more leading level-like dims
  above the grid" via integer-multiple detection instead of
  per-dim matching.
- **Stale msg-0 coordinates** — `useAppStore.selectField` fetches
  per-message coords and commits them atomically with `fieldData`
  in the same store update; `initViewer` no longer eager-fetches
  msg 0.  Multi-message files with different grids per message now
  render consistently.
- **`mars.area` infinity guard** — `toNumber()` rejects `bigint`
  values that overflow to `Infinity` via `Number(v)`; pathological
  areas fall back to safe defaults instead of propagating
  `Infinity` into generated lat/lon arrays.
- **Map flash / reset on file open** — eliminated the visible
  reset of camera and styling when loading a new file (#84).

### CI / Infrastructure

- **Tensoscope CI** — `.github/workflows/ci.yml` now runs
  `make ts-install` + `make ts-build` before `tensoscope/npm ci`, so
  vitest can resolve `@ecmwf.int/tensogram` through
  `file:../typescript`.  Pure-helper tests (`expandAxes`,
  `inferAxesFromMars`, `decideSliceDim`) no longer fail to load.
- **PyPI Linux aarch64 wheels** — `publish-pypi.yml` now builds
  Linux `aarch64` wheels alongside `x86_64` (#83).

### Stats

- Rust workspace: 1505 passed, 5 ignored, 0 failed
- `tensogram` with `remote,async` features: 824 passed, 2 ignored
- `tensogram-grib`: 36 passed
- `tensogram-netcdf`: 69 passed
- Python `tensogram`: 535 passed, 40 skipped
- Python `tensogram-xarray`: 242 passed
- Python `tensogram-zarr`: 235 passed
- Tensoscope (vitest): 54 passed across 7 files
- `cargo fmt --check`, `cargo clippy --workspace --all-targets --all-features -- -D warnings`, `mdbook build docs/`: clean

## [0.18.0] - 2026-04-23

### Added — TypeScript / WASM / Tensoscope: browser-usable remote + async parity

`@ecmwf.int/tensogram` is now feature-comparable with the Rust core's
`object_store` integration over HTTP(S) and AWS-signed HTTPS.  The
TypeScript wrapper, the WASM crate, and the Tensoscope viewer all
move from "download the whole message" to "fetch only the bytes you
ask for", with bounded-concurrency fan-out tuned to typical browser
per-host limits.

- **Layout-aware per-object access on `TensogramFile.fromUrl`** over
  HTTP Range:
  - `messageMetadata(i)` — 256 KB header chunk (or footer suffix),
    instead of full-message download.
  - `messageDescriptors(i)` — header + footer + CBOR-prefix
    optimisation; full frame for frames ≤ 64 KB, mirrors Rust
    `read_descriptor_only`.
  - `messageObject(i, j)` — exactly one `Range: bytes=…` GET for the
    target object's frame.
  - `messageObjectRange(i, j, ranges)` — partial sub-tensor decode
    against a single fetched frame.
  - `messageObjectBatch` / `messageObjectRangeBatch` — parallel
    fan-out with bounded concurrency.
  - `prefetchLayouts(msgIndices)` — pre-warm the per-message layout
    cache so subsequent metadata / descriptor / per-object reads
    make zero extra round trips.
- **Bounded-concurrency pool** (default 6, configurable via
  `FromUrlOptions.concurrency` and per-call `opts.concurrency`).  The
  outer batch limiter and the shared per-host pool are independent
  so the nested-pool deadlock path stays closed (regression-tested).
- **AWS SigV4 helper**:
  - `signAwsV4Request(input, creds)` — pure signer.  Byte-for-byte
    against AWS `sig-v4-test-suite` vectors (get-vanilla,
    duplicate-query-key ordering, header-value trim, session token,
    pre-encoded path round-trip).  Web Crypto only — no transitive
    deps.
  - `createAwsSigV4Fetch(creds, opts?)` — `fetch`-compatible wrapper
    pluggable directly into `FromUrlOptions.fetch`.  Read-only
    (`UNSIGNED-PAYLOAD` semantics over an empty body); for write
    paths use a presigned URL.
- **WASM additions**: nine new `#[wasm_bindgen]` exports in a new
  `layout.rs` module (`read_preamble_info`, `read_postamble_info`,
  `parse_header_chunk`, `parse_footer_chunk`,
  `read_data_object_frame_header`, `read_data_object_frame_footer`,
  `parse_descriptor_cbor`, `decode_object_from_frame`,
  `decode_range_from_frame`).  These let the TS wrapper compose
  per-object Range reads without re-implementing wire-format
  parsing.  Header / footer chunk parsers route metadata through
  `metadata_to_js` so the lazy backend's `metadata.version` is the
  same wire-format integer the eager backend has always returned.
- **Rust core addition**: one new public function,
  `decode::decode_object_from_frame` (plus
  `decode_range_from_frame`) — both take one frame's bytes in
  isolation, mirroring `decode_object` / `decode_range`.  Used by
  the WASM single-frame helpers and by the `remote` backend when it
  has fetched one indexed frame via Range.
- **Tensoscope** uses `prefetchLayouts` + `messageMetadata` for
  `buildIndex` (chunked at 64 indices to keep the per-host
  concurrency limit honoured) and `messageObject` for `decodeField`
  (one Range GET per displayed field instead of a whole-message
  download).  Misleading `s3://` placeholders in the file-open
  dialogs are replaced with accurate "https:// URL (use a presigned
  URL for private S3/GCS/Azure)" guidance.

### Fixed

- **TypeScript `POSTAMBLE_BYTES`**: `typescript/src/file.ts` had the
  v2 value (16); fixed to v3's 24.  Fixes a silent off-by-8 in the
  lazy-scan `total_length` minimum-size check.
- **TypeScript `messageDescriptors` eager path**: removed a
  `parse_footer_chunk(slice)` call against the *full* message bytes
  whose result was discarded.  The call could throw on valid
  messages where stray `FR` byte sequences appeared inside payloads
  (notably compressed streams), failing `messageDescriptors`
  entirely.  Eager fallback now goes straight to the standard
  `decode(slice)` route.
- **TypeScript `wrapWbgDecodedMessage` lifecycle**: the lazy
  backend's `messageObject` returned `{ ...wrapped, metadata }` —
  spreading into a fresh object that bypassed the
  `FinalizationRegistry` registration on the wrapped object,
  silently leaking the WASM handle whenever the caller forgot to
  call `close()`.  `wrapWbgDecodedMessage` now accepts an optional
  `metadataOverride` argument that's applied in place; the returned
  identity stays stable so GC finalisation still runs.
- **TypeScript AWS SigV4 fetch**: when `input` is a `Request`,
  `createAwsSigV4Fetch` now merges `init.headers` over
  `input.headers` before signing — matching standard `fetch`
  semantics.  Previously a caller passing
  `(request, { headers: { Range: '…' } })` silently lost the Range
  header (and the resulting signature was for a Range-less request).
- **TypeScript descriptor-fetch concurrency cap**: the inner
  `fetchRange` calls inside `#fetchOneDescriptor` (header + footer
  parallel reads, CBOR-region fetch, and the prefix-doubling loop)
  now route through the backend's bounded-concurrency limiter.
  Previously each descriptor task held an outer slot via
  `b.limit(t)` and then fired multiple ungoverned leaf fetches —
  burst exceeded the documented per-host cap.  The outer wrap is
  removed (it would deadlock at low caps when leaves also acquire
  slots) so the limiter applies once at the leaf level.

### Changed — BREAKING (free-form CBOR metadata)

The CBOR metadata frame is now **fully free-form**.  The library-
interpreted top-level keys are just `base`, `_reserved_`, and
`_extra_`; anything else the caller supplies flows into `_extra_`
on decode.  The wire-format version lives exclusively in the
preamble (see `plans/WIRE_FORMAT.md` §3) and is never written to
CBOR.

- **`GlobalMetadata.version` field removed** from the public Rust
  struct.  Constructors that used `GlobalMetadata { version: 3, … }`
  must drop the `version: 3` line; `GlobalMetadata::default()`
  keeps working.  Decoded-side accessors stay:
  - Rust: new `tensogram::WIRE_VERSION` crate-root constant.
  - Python: `tensogram.WIRE_VERSION` module constant; `Metadata.version`
    property still works and now sources from the preamble.
  - TypeScript: new `WIRE_VERSION` export from
    `@ecmwf.int/tensogram`; `metadata.version` on decoded messages
    is synthesised from the preamble.
  - C FFI: `tgm_message_version` / `tgm_metadata_version` retain
    their signatures and now return the preamble-sourced
    `WIRE_VERSION`.
  - C++: `message::version()` / `metadata::version()` unchanged at
    the ABI level; now preamble-sourced.
- **Free-form top-level CBOR keys** — `tensogram.encode({}, …)` and
  `tensogram.encode({"foo": "bar"}, …)` are now valid (previously
  rejected with `ValueError("missing 'version'")`).  A caller who
  still supplies `{"version": N, …}` sees `N` land in
  `_extra_["version"]`; the wire-format version remains 3.
- **Python/TS/FFI input validation relaxed.**  Dropped the
  "metadata must contain a non-negative integer `version`" guard in
  all three bindings.  `_reserved_` protection and `base[i]` shape
  checks are unchanged.
- **CLI pseudo-key preserved.** `tensogram ls -p version`,
  `tensogram get -p version`, and the default `ls` column continue
  to return `"3"` — they now source from `WIRE_VERSION` rather than
  from any CBOR key.
- **Zarr / xarray attribute renamed.**  The Zarr group attribute
  `_tensogram_version` becomes `_tensogram_wire_version`; the
  xarray dataset attribute `tensogram_version` becomes
  `tensogram_wire_version`.  Both still source from the preamble
  (always `3` in the current library).
- **Golden fixtures regenerated.**  `rust/tensogram/tests/golden/*.tgm`
  were rewritten under the new schema.  `simple_f32.tgm`,
  `multi_object.tgm`, `multi_message.tgm`, and `hash_xxh3.tgm` now
  carry a generic `{"product": "efi", "parameter": "pressure"}`
  vocabulary; `mars_metadata.tgm` keeps its MARS namespace as the
  canonical MARS-regression fixture.
- **Anemoi plugin** stops seeding `{"version": 3}` in its output
  metadata — the key was redundant.
- **NetCDF / GRIB converters** stop emitting a `"version"` top-level
  CBOR key; output bytes shrink by ~7 bytes per message.
- **Documentation and examples** refreshed across `docs/src/**/*.md`,
  `plans/WIRE_FORMAT.md` §6.1, `plans/DESIGN.md`, `plans/ARCHITECTURE.md`,
  and every `examples/{rust,python,cpp,typescript,jupyter}` file.

### Stats

- Rust workspace: 1505 tests passing (824 with `tensogram --features
  remote,async`).  Excluded-crate suites: 36 across `tensogram-grib`
  + `tensogram-netcdf`.
- Python: 530 + 242 + 235 tests across `python/tests/`,
  `python/tensogram-xarray/tests/`, and `python/tensogram-zarr/tests/`
  (45 skipped on CPython 3.14).
- WASM: 172 tests (161 lib + 11 new `layout_tests` suite).
- TypeScript (vitest): 376 tests across 27 files.
- Tensoscope (vitest): 12 tests.

## [0.17.0] - 2026-04-22

### Fixed

- `tensogram-zarr`: `TensogramStore` now falls back to descriptor-level
  keys (`name`, `param`, `shortName`, ...) for variable naming when
  `meta.base[i]` does not supply one, matching the long-standing xarray
  backend behaviour.  This rescues files where application metadata
  was accidentally placed in the descriptor dict (a common Python-API
  mistake, since unknown keys are silently routed to
  `DataObjectDescriptor.params`).  Per-key precedence across sources
  follows the existing name chain; `meta.base[i]` still wins for the
  same key.  ([#67](https://github.com/ecmwf/tensogram/issues/67))

- `tensogram-xarray`: `xr.open_dataset(engine="tensogram")` no longer
  raises `ValueError: conflicting sizes for dimension 'dim_0'` on
  messages that mix objects of different ranks without CF-recognised
  coordinate names.  Generic `dim_N` fallback names that would collide
  across variables of different shapes are renamed to
  `obj_{i}_dim_{axis}` so the Dataset opens cleanly.  Coordinate dim
  names are never auto-renamed; hinted names that claim conflicting
  sizes across objects emit a warning and are renamed to the same
  per-object form as generic fallbacks so the Dataset still opens.
  ([#66](https://github.com/ecmwf/tensogram/issues/66))

- `tensogram-xarray`: `open_datasets()` and `merge_objects=True` now
  honour `_extra_["dim_names"]` (list and size-to-name dict) with the
  same priority chain as single-message `open_dataset`.  Previously
  only the single-message path read the hint.

### Changed

- `tensogram` (Python): `encode()`, `encode_pre_encoded()`,
  `TensogramFile.append()`, `StreamingEncoder.write_object()`, and
  `StreamingEncoder.write_object_pre_encoded()` now emit a
  `UserWarning` when a descriptor dict contains keys that look like
  application metadata (`name`, `param`, `shortName`, `long_name`,
  `description`, `units`, `dim_names`, `mars`, `cf`, `product`,
  `instrument`), pointing callers at `meta["base"][i]` as the
  canonical location.  The keys are still captured into
  `DataObjectDescriptor.params` for wire compatibility, so existing
  files keep round-tripping; the warning is suppressible via standard
  `warnings.filterwarnings`.  One aggregated warning per descriptor
  rather than one per key.
  ([#67](https://github.com/ecmwf/tensogram/issues/67))

### Added

- `tensogram-xarray`: new opt-in reader convention — producers may
  embed `base[i]["dim_names"]` (axis-ordered list) per object.  The
  backend validates the hint (length equal to ndim, all non-empty
  distinct strings) and uses it in the dim resolution chain:
  user kwarg > coord match > per-object hint > `_extra_` hint >
  generic fallback.  Malformed hints are logged at DEBUG and ignored
  so files remain openable.  Inconsistent hints across a
  merge/hypercube group trigger a warning and fall back to lower
  priority sources.  ([#66](https://github.com/ecmwf/tensogram/issues/66))

- `tensogram-anemoi`: the output plugin now writes the per-object
  `dim_names` list on each data field entry (`["values"]` for flat
  fields, `["values", "level"]` for stacked pressure-level fields)
  alongside the existing message-level `_extra_["dim_names"]` hint,
  opting into the new reader convention while staying
  backward-compatible with older readers.

### Wire format v3 — BREAKING

This release is a clean break from v2.  There is no backward
compatibility; v2 messages are rejected at preamble read with a
clear error pointing at re-encoding.  The v3 spec lives at
[`plans/WIRE_FORMAT.md`](plans/WIRE_FORMAT.md).

#### Preamble / postamble

- Preamble `version` bumped `2 → 3`.  `Preamble::read_from`
  requires `version == 3` exactly.  `pub const WIRE_VERSION = 3`
  in `rust/tensogram/src/wire.rs` is the single source of truth.
- Postamble grew `16 → 24 B`.  New layout
  `[first_footer_offset u64][total_length u64][END_MAGIC 8]`.
  The mirrored `total_length` makes the postamble self-locating
  from any byte position inside a message, enabling backward and
  bidirectional scan.
- New preamble flag `HASHES_PRESENT` (bit 7) signals whether the
  inline per-frame hash slots are populated.

#### Frame registry

- Type 4 (obsolete v2 `NTensorFrame`) — removed from the enum.
  Any decoder that reads a type-4 frame hard-fails with a
  reserved-type error.
- Type 9 renamed from `NTensorMaskedFrame` → `NTensorFrame` and
  is the only concrete data-object type in v3.  The body phase is
  explicitly designed to accommodate future non-tensor
  data-object types at fresh unused type numbers without a
  wire-format version bump.

#### Hashing

- Every frame now ends with a common 12-byte tail
  `[hash u64][ENDF 4]`.  Data-object frames have a 20 B footer
  `[cbor_offset u64][hash u64][ENDF 4]`.
- Hash scope is the frame *body* only — `bytes[16 ..
  frame_end − footer_size(type))`.  Neither the header nor any
  byte of the footer (including `cbor_offset`) is covered.
- Hashing is message-wide: `HASHES_PRESENT = 1` populates every
  frame's slot, `= 0` leaves them zero.  No per-frame flag.
- `DataObjectDescriptor.hash: Option<HashDescriptor>` — REMOVED.
  The inline slot is the single integrity source.
- `HashFrame` CBOR schema: `hash_type → algorithm`, `object_count`
  removed (derived from `hashes.len()`).
- `IndexFrame` CBOR schema: `object_count` removed (derived from
  `offsets.len()`).
- New `EncodeOptions.create_header_hashes: bool` (default `true`
  buffered) and `.create_footer_hashes: bool` (default `false`
  buffered; streaming folds both into the footer).
- `validate --checksum` rewired to recompute per-frame body
  hashes and compare to the inline slot — no CBOR parse on the
  fast path.

#### Compression codecs

- `rle` and `roaring` promoted from mask-companion-only to
  first-class `DataObjectDescriptor.compression` values.
  Bitmask-only: attempting either codec on a non-`Bitmask` dtype
  is an encode-time `EncodingError`.  `decompress_range` returns
  `CompressionError::RangeNotSupported`.

#### Scan

- `scan` / `scan_file` default to bidirectional (meet-in-the-middle)
  walking.  New `ScanOptions { bidirectional, max_message_size }`
  lets callers opt out.  Falls back to pure forward scan when the
  backward walker hits a `total_length = 0` (streaming from a
  non-seekable sink) or any I/O / postamble anomaly.

### Added

- **NaN / Inf bitmask companion frame** (wire type 9
  `NTensorMaskedFrame`) — encoders that pass the new `allow_nan` /
  `allow_inf` opt-in now substitute non-finite values with `0.0` on
  the wire and record their positions in up to three compressed
  bitmasks stored alongside the payload.  Decoders restore canonical
  NaN / ±Inf at the marked positions.  See
  `plans/WIRE_FORMAT.md` §6.5 and
  `docs/src/guide/nan-inf-handling.md` for the design and usage.
- Per-kind mask compression methods:
  `nan_mask_method` / `pos_inf_mask_method` / `neg_inf_mask_method`,
  accepting `"none"` | `"rle"` | `"roaring"` (default) | `"blosc2"` |
  `"zstd"` | `"lz4"`.  Small-mask auto-fallback to `"none"` below
  `small_mask_threshold_bytes` (default 128).
- Decode-side `restore_non_finite` flag (default `true`) and the
  advanced `decode_with_masks` API (Rust + Python) that return raw
  decompressed bitmasks alongside the substituted payload.
- `tensogram validate --full` is now mask-aware: NaN / ±Inf at a
  masked position is expected; at any other position it still
  fails as `NanDetected` / `InfDetected`.
- CLI: `--allow-nan` / `--allow-inf` global flags with matching
  `TENSOGRAM_ALLOW_NAN` / `TENSOGRAM_ALLOW_INF` env vars.
  Per-kind `--nan-mask-method` / `--pos-inf-mask-method` /
  `--neg-inf-mask-method` and `--small-mask-threshold` flags with
  matching `TENSOGRAM_*` env vars.

### Changed — BREAKING (default-behaviour flip, 0.17 pre-release)

- **Non-finite float values now error by default at encode.** Pre-0.17
  the library passed NaN / ±Inf bit patterns through
  `encoding="none"` pipelines verbatim; opt-in `reject_nan` /
  `reject_inf` flags upgraded rejection to pipeline-independent.
  0.17+ inverts that policy: rejection is the default across every
  encode path (`tensogram::encode`, `file.append`, streaming,
  converters, CLI), and the former opt-in flags are **removed**.
  Callers who intentionally shipped NaN-bearing data through
  `encoding="none"` must now either pre-process the data or opt in
  to the new `allow_nan` / `allow_inf` bitmask companion.
- **Frame-type rename**: pre-0.17 `DataObject` = wire type 4
  becomes `NTensorFrame`.  New encoders emit `NTensorMaskedFrame`
  (wire type 9) for every data object; decoders accept both.  See
  `docs/src/format/wire-format.md` for the registry.
- **`DataObjectDescriptor` gains an optional `masks` field** of
  type `Option<MasksMetadata>`.  Absent by default, serialises as
  no CBOR key — byte-compatible with pre-0.17 descriptors when no
  masks are present.
- **Removed API surface** (hard break — no deprecation shim):
  - Rust: `EncodeOptions::reject_nan`, `EncodeOptions::reject_inf`,
    and the `tensogram::strict_finite` module; non-finite handling
    now uses the default-reject policy plus the
    `tensogram::substitute_and_mask` / `allow_nan` / `allow_inf`
    opt-in path where callers want mask-based preservation.
  - Python: `reject_nan` / `reject_inf` kwargs on `tensogram.encode`,
    `TensogramFile.append`, `StreamingEncoder`, `convert_grib`,
    `convert_grib_buffer`, `convert_netcdf`.
  - TypeScript: `EncodeOptions.rejectNan`, `EncodeOptions.rejectInf`,
    `StreamingEncoderOptions.rejectNan`, `StreamingEncoderOptions.rejectInf`.
  - C FFI: removed `bool reject_nan, bool reject_inf` parameters from
    `tgm_encode`, `tgm_file_append`, `tgm_streaming_encoder_create`.
    Headers regenerated; pre-0.17 C callers get compile errors.
  - C++: removed `reject_nan` / `reject_inf` fields from
    `encode_options`.
  - CLI: removed `--reject-nan` / `--reject-inf` global flags and
    `TENSOGRAM_REJECT_NAN` / `TENSOGRAM_REJECT_INF` env vars (clap
    reports "unknown argument" if passed).
  - Docs: replaced `docs/src/guide/strict-finite.md` with
    `docs/src/guide/nan-inf-handling.md`, which covers both the
    default-reject policy and the `allow_nan` / `allow_inf` bitmask
    opt-in.  Cross-references from `edge-cases.md`, `error-handling.md`,
    `python-api.md`, `simple-packing.md`, `convert-netcdf.md`
    updated.
- **`encode_pre_encoded` no longer runs the finite check.** The
  pre-encoded API was previously a source of conflicting semantics
  (the flags errored if set on this path); it now unconditionally
  treats bytes as opaque.

### Fixed

- **`simple_packing::encode` safety net handles `i32::MIN` correctly.**
  Before: `params.binary_scale_factor.abs()` panics on debug builds
  (integer-overflow) and silently returns `i32::MIN` (still negative)
  on release, so the comparison `> 256` falsely accepts the
  worst-case value, and the subsequent encode silently corrupts.
  After: uses `saturating_abs()` which clamps `i32::MIN` to
  `i32::MAX`, correctly rejecting it via
  `PackingError::InvalidParams`.  Regression test added.

### Added

- **Strict-finite kwargs on Python converter functions.**
  `tensogram.convert_grib`, `tensogram.convert_grib_buffer`, and
  `tensogram.convert_netcdf` now accept `reject_nan: bool = False`
  and `reject_inf: bool = False` kwargs that forward to the shared
  `EncodeOptions`.  CLI parity (`tensogram convert-grib --reject-nan`)
  already existed; this closes the corresponding Python gap.

### Changed — BREAKING (converter behaviour)

- **`tensogram convert-grib` / `convert-netcdf` now hard-fail when
  `--encoding simple_packing` is requested on data containing NaN or
  Inf.** The previous behaviour (stderr warning + silent downgrade to
  `encoding="none"`) hid real data-quality problems; the new behaviour
  fails cleanly with an error that names the offending variable and
  the sample index. Recovery options: (a) pick a non-simple_packing
  encoding up front, (b) pre-process NaN/Inf out of the data, or (c)
  use `tensogram.encode(..., reject_nan=True)` which surfaces the same
  failure at encode time.  The non-f64-payload branch (structural
  mismatch, not a data-quality problem) keeps its stderr-warning +
  fallback behaviour unchanged.

### Added — simple_packing standalone-API safety net

- **`simple_packing::encode_with_threads` now validates its
  `SimplePackingParams` input** with an always-on safety net.  Catches
  hand-crafted or mutated params that would otherwise produce
  silently-wrong output:
  - Non-finite `reference_value` (NaN / ±Inf) → new
    `PackingError::InvalidParams { field: "reference_value", .. }`.
  - `|binary_scale_factor| > 256` → new
    `PackingError::InvalidParams { field: "binary_scale_factor", .. }`.
    The threshold catches the `i32::MAX` fingerprint that results from
    feeding Inf through `compute_params`.  Real-world weather data
    (`|bsf| ≤ 60`) comfortably fits.  Exposed as the public constant
    `MAX_REASONABLE_BINARY_SCALE = 256`.
  - `bits_per_value = 0` remains valid (legitimate constant-field
    encoding); `> 64` continues to be caught by the pre-existing
    `BitsPerValueTooLarge`.
  The validation fires on every encode path — direct Rust calls via
  `simple_packing::encode()`, via the high-level `tensogram::encode()`,
  via PyO3, WASM, C FFI, and C++ wrapper.  Cross-language parity tests
  pin the behaviour.

### Removed — BREAKING

- **`tensogram-core` redirect crate removed.** The
  `rust/tensogram-core-redirect/` directory has been deleted and is no
  longer part of the workspace; no new versions of `tensogram-core` will
  be published to crates.io. The redirect was introduced in 0.15 (when
  the crate was renamed `tensogram-core` → `tensogram`) as a thin
  `pub use tensogram::*;` shim to give downstream users a grace period
  to migrate; three minor versions later we are retiring it.
  Users still depending on `tensogram-core` should switch to
  `cargo add tensogram` directly. The previously published
  `tensogram-core@0.14.0` through `tensogram-core@0.16.1` remain
  available on crates.io as (now-frozen) re-exports.

### Stats

- Rust workspace: 1487 tests passing (1593 with `remote` + `async`
  feature coverage).  Excluded-crate suites run separately: 387 tests
  across `tensogram-grib`, `tensogram-netcdf`, and `tensogram-cli` built
  with `grib` + `netcdf`.
- Python: 526 + 242 + 235 tests across `python/tests/`,
  `python/tensogram-xarray/tests/`, and `python/tensogram-zarr/tests/`
  (29 skipped on CPython 3.13 and 3.13t free-threaded).  Jupyter
  notebooks: 32 structural-guard + 46 nbval-lax tests.
- C++: 143 tests (Linux + macOS).  WASM: 161 tests.
  TypeScript (vitest): 319 tests.

## [0.16.1] - 2026-04-19

### Fixed
- **Jupyter notebook CI failures** — `examples/jupyter/pyproject.toml` pinned
  `tensogram>=0.15.0,<0.16` but the repo had moved to 0.16.0, causing
  `uv pip install` to silently replace the locally-built bindings with an
  older PyPI wheel lacking grib/netcdf features. Bumped all three version
  references (package version, `tensogram` dep, `tensogram[xarray]` dep) to
  `>=0.16.0,<0.17`.
- **`make-release` command** — added `examples/jupyter/pyproject.toml` to the
  version bump checklist, dependency pins list, and stale-version grep check
  so future releases won't miss it.

### Stats
- Rust tests: 513 passed
- Python tests: 513 passed, 40 skipped
- xarray tests: 201 passed
- zarr tests: 224 passed

## [0.16.0] - 2026-04-18

### Added
- **Strict-finite encode checks** — two new `EncodeOptions` flags,
  `reject_nan` and `reject_inf`, that scan float payloads before the
  encoding pipeline runs and bail out on the first NaN / Inf with a
  clean `EncodingError` carrying the element index and dtype. Both
  default to `false` (backwards-compatible). Integer and bitmask
  dtypes skip the scan (zero cost). The guarantee is
  pipeline-independent — applies to `encoding="none"`,
  `"simple_packing"`, and every compressor. Primary motivation: close
  the silent-corruption gotcha where `simple_packing::compute_params`
  accepted `Inf` input and produced numerically-useless parameters
  that decoded to NaN everywhere; also now independently guarded at
  the simple_packing layer. Exposed across every language surface
  (Rust, Python, TS, C FFI, C++) with cross-language parity tests.
  CLI global flags `--reject-nan` / `--reject-inf` plus
  `TENSOGRAM_REJECT_NAN` / `TENSOGRAM_REJECT_INF` env vars for ops
  rollouts. Env-var values are bool-ish: `1`/`true`/`yes`/`on`
  enable, `0`/`false`/`no`/`off` disable. New
  `docs/src/guide/strict-finite.md` covered the full semantics
  (superseded in 0.17 by `docs/src/guide/nan-inf-handling.md`).
- `docs/src/guide/vocabularies.md` — a developer-guide page listing example
  application vocabularies (MARS, CF, BIDS, DICOM, custom) and conventions
  for wiring them into Tensogram metadata.
- `examples/{rust,python,cpp,typescript}/02b_generic_metadata.*` — sibling
  examples to the MARS-based `02_mars_metadata.*` set, showing that the
  per-object metadata mechanism works with any application namespace.

### Added — TypeScript wrapper: streaming `StreamingEncoder`

- **`StreamingEncoderOptions.onBytes`** — an optional synchronous
  `(chunk: Uint8Array) => void` callback.  When supplied, every chunk
  of wire-format bytes the encoder produces is forwarded to the
  callback as it is produced; no internal buffering is performed and
  `finish()` returns an empty `Uint8Array`.  Closes the "true no-
  buffering stream" gap flagged in the Pass-4 focus list — useful for
  browser uploads, WebSocket pushes, or any sink that needs bytes
  incrementally.
- **`StreamingEncoder#streaming` getter** reports whether an `onBytes`
  callback was supplied (so call sites that need to branch on mode
  don't have to remember their own options).
- **WASM**: new `JsCallbackWriter` (`std::io::Write` into a
  `js_sys::Function`) plus an `Inner::Buffered` / `Inner::Streaming`
  enum dispatcher inside the exported `StreamingEncoder` class.  The
  constructor gained a third optional argument `on_bytes:
  Option<js_sys::Function>`; buffered-mode callers pass `None` /
  omit it and see no behavioural change.
- 9 new TS tests and 5 new wasm-bindgen tests covering construction-
  time delivery, multi-object chunking, bytes-written parity,
  callback-throw propagation, non-function rejection, buffered-vs-
  streaming mode detection, and `hash: false` compatibility.
- New example `examples/typescript/14_streaming_callback.ts`.

### Added — Python bindings

- `tensogram.compute_hash(data, algo="xxh3")` — hex digest over
  arbitrary bytes.  Closes the cross-language parity gap vs Rust,
  WASM, C FFI, and C++ (all of which already exposed an equivalent).
  Accepts `bytes` and `bytearray` zero-copy via `PyBackedBytes`;
  other buffer-protocol objects (`memoryview`, `numpy.ndarray`, …)
  must be converted via `bytes(obj)` / `obj.tobytes()` first.
  Default algorithm `"xxh3"`; unknown names raise `ValueError`.

### Added — TypeScript wrapper Scope C.1 (API-surface parity)

- `decodeRange(buf, objIndex, ranges, opts?)` — partial sub-tensor
  decode mirroring Rust `decode_range`, Python `file_decode_range`,
  and `tgm_decode_range`.  `ranges` is an array of `[offset, count]`
  pairs (numbers or bigints); the result carries one dtype-typed view
  per range, or a single concatenated view when `join: true`.
- `computeHash(bytes, algo?)` — standalone hex-digest computation,
  matching the digest stamped by `encode()` on the same bytes.
- `simplePackingComputeParams(values, bits, decScale?)` — GRIB-style
  simple-packing parameter computation.  Returns snake-case keys so
  the result spreads directly into a descriptor.
- `encodePreEncoded(meta, objects, opts?)` — wrap already-encoded
  payloads into a wire-format message without re-running the
  encoding pipeline.  The library recomputes the payload hash.
- `validate(buf, opts?)` / `validateBuffer(buf, opts?)` / `validateFile(path, opts?)` —
  structural / metadata / integrity / fidelity validation with modes
  `quick`, `default`, `checksum`, `full`.  Returns a typed
  `ValidationReport` / `FileValidationReport`; never throws on bad
  input.
- `StreamingEncoder` class — frame-at-a-time message construction
  (`writeObject`, `writePreceder`, `writeObjectPreEncoded`, `finish`).
  Backed by an in-memory `Vec<u8>` sink on the WASM side, matching
  Python's `StreamingEncoder`.
- `TensogramFile#append(meta, objects, opts?)` — Node-only local-
  file-path append.  Rejects `fromBytes` / `fromUrl`-backed files
  with `InvalidArgumentError` to match the Rust / Python / FFI / C++
  contract.
- **Lazy `TensogramFile.fromUrl`** — a `HEAD` probe detects
  `Accept-Ranges: bytes` + `Content-Length`; when present, the file
  lazily scans preambles and fetches message payloads on demand via
  HTTP `Range` requests (small LRU cache).  Falls back transparently
  to a single eager GET when Range isn't supported.

### Added — TypeScript wrapper Scope C.2 (first-class dtypes)

- `Float16Polyfill` — TC39-Stage-3-accurate `Float16Array`-shaped
  polyfill.  Round-ties-to-even narrow, NaN / ±Inf / ±0 / subnormal
  preservation.  Used when the host runtime lacks
  `globalThis.Float16Array`.
- `Bfloat16Array` — view class for the 1-8-7 brain-float layout.
- `ComplexArray` — view class over interleaved Float32 / Float64
  storage with `.real(i)`, `.imag(i)`, `.get(i) → {re, im}`, and
  iteration.
- `hasNativeFloat16Array()`, `getFloat16ArrayCtor()`,
  `float16FromBytes()`, `bfloat16FromBytes()`, `complexFromBytes()`
  factories for zero-copy construction.
- `typedArrayFor('float16')` now returns a native `Float16Array` or
  the polyfill.  `typedArrayFor('bfloat16')` returns
  `Bfloat16Array`.  `typedArrayFor('complex64' | 'complex128')`
  returns `ComplexArray`.

### Changed

- **Documentation reframed for the broader scientific-computing community.**
  The motivation, introduction, README, and concept pages now present
  Tensogram as a general-purpose N-tensor message format for scientific data
  at scale, with ECMWF weather-forecasting workloads as one well-validated
  use case rather than the founding motivation. GRIB and NetCDF remain
  first-class importers; MARS vocabulary remains a fully supported example.
  No API, wire-format, or behavioural changes.
- `tensogram-grib` and `tensogram-netcdf` are now framed as *importers* (one-way
  GRIB → Tensogram / NetCDF → Tensogram), not "converters". CLI subcommands
  `convert-grib` and `convert-netcdf` keep the same names and flags.
- `tensogram-benchmarks`: `datagen::generate_weather_field` renamed to
  `generate_smooth_field` to reflect that the generator is domain-neutral
  (its output matches the statistical profile of any smooth bounded-range
  scientific field — temperature, pressure, intensity, density). Callers
  inside the benchmarks crate updated accordingly; benchmark outputs and
  numerical results are unchanged.
- **FFI signature extension** — `tgm_encode`, `tgm_file_append`, and
  `tgm_streaming_encoder_create` now take two additional
  `reject_nan` / `reject_inf` bool parameters. `tgm_encode_pre_encoded`
  intentionally does not — pre-encoded bytes are opaque to the library.
  Pre-0.15 C callers will see a compile error from the regenerated
  header; pass `false, false` to preserve old behaviour.
- **Pre-encoded APIs reject the strict-finite flags loudly.**
  Setting `reject_nan` or `reject_inf` on `encode_pre_encoded` or
  `StreamingEncoder::write_object_pre_encoded` now returns an
  `EncodingError` rather than silently discarding the flag. Pre-encoded
  bytes are opaque to the library and cannot be meaningfully scanned;
  failing loudly brings Rust and C++ behaviour in line with Python
  (which raised `TypeError` from day one). Cross-language uniformity
  achieved.

### Changed — Rust core (affects all language bindings)

- **`tensogram_encodings::simple_packing` now rejects ±Infinity values
  alongside NaN.**  Simple-packing's `binary_scale_factor` is computed
  from `(max − min) / max_packed` — an infinite range produced a
  nonsensical `i32::MAX`-saturated scale factor and garbage output.
  The guard was previously only in the TS wrapper (Pass 3); it is now
  in the Rust core so Python, C FFI, C++, and WASM all benefit
  simultaneously.  New `PackingError::InfiniteValue(usize)` variant
  reports the index of the first offending sample (first-offender
  guarantee in sequential mode; non-deterministic choice in parallel
  mode, matching the existing NaN contract).  The previous TS-side
  `Number.isFinite` check in `simplePackingComputeParams` is kept as
  defence-in-depth so callers still see a clean
  `InvalidArgumentError` without a WASM round-trip.  This is now
  defence-in-depth alongside the new pipeline-independent
  `reject_inf` `EncodeOptions` flag — both guards fire for the same
  input but through different code paths.

### Changed — TypeScript wrapper

- **BREAKING: `TensogramFile#rawMessage(index)`** is now `async`
  (returns `Promise<Uint8Array>`).  Needed so the lazy HTTP backend
  can issue a `Range` GET on first access.  Existing call sites add
  `await`.
- **BREAKING: `typedArrayFor` for half-precision and complex dtypes**
  returns view classes, not raw `Uint16Array` / interleaved
  `Float32Array`.  Consumers that need the raw bits reach them via
  `.bits` (half-precision) or `.data` (complex).

### Added — WASM

- `tensogram-wasm` exports `decode_range`, `encode_pre_encoded`,
  `compute_hash`, `simple_packing_compute_params`, `validate_buffer`,
  and the `StreamingEncoder` class.

### Stats

- Rust workspace: 1324 tests passing. `tensogram-grib` 17 tests,
  `tensogram-netcdf` 44 tests (feature-gated suites run separately).
- Python: 538 + 201 + 224 tests across `python/tests/`,
  `python/tensogram-xarray/tests/`, and `python/tensogram-zarr/tests/`.
- C++: 154 tests. WASM: 161 tests. TypeScript (vitest): 326 tests.
- All examples build cleanly (`cargo build --workspace`); mdbook docs
  build cleanly.
- `cargo fmt --check`, `cargo clippy --workspace --all-targets
  --all-features -- -D warnings`, and `ruff format --check` all green.

## [0.15.0] - 2026-04-18

### Changed
- **Crate renamed** — `tensogram-core` → `tensogram`. Users now
  `cargo add tensogram` instead of `cargo add tensogram-core`.
  Rust imports change from `use tensogram_core::` to `use tensogram::`.
- **Backwards-compatible redirect** — `tensogram-core@0.15.0` is published
  as a thin re-export crate with all features forwarded; existing users
  can upgrade at their own pace.

### Added
- **Hash-while-encoding** — xxh3-64 digest computed inline during the
  encode pipeline with zero extra passes over the data. New
  `compute_hash` field on `PipelineConfig`.
- **Installation docs** — README and documentation now include install
  instructions for Rust (`cargo add tensogram`), Python
  (`pip install tensogram[all]`), and CLI (`cargo install tensogram-cli`).
- **Registry badges** — crates.io and PyPI badges in the README header.
- **CLI subcommands** — additional CLI commands added.

### Fixed
- Publish workflow: sparse index polling (replaces slow HTTP API polling),
  `--allow-dirty` for excluded crates, `--find-interpreter` for manylinux,
  `pypa/gh-action-pypi-publish` replacing twine (PEP 639 compatibility).
- Python version pins corrected (`>=0.15.0,<0.16`).
- TypeScript golden test paths updated for renamed directory.
- Python bindings crate name ambiguity resolved via dependency rename.
- Benchmarks `PipelineConfig` updated for `compute_hash` field.

## [0.14.0] - 2026-04-17

First public release on [crates.io](https://crates.io/crates/tensogram-core)
and [PyPI](https://pypi.org/project/tensogram/).

### Added
- **crates.io publishing** — 10 Rust crates published with full package
  metadata (license, description, repository, homepage, documentation,
  readme, keywords, categories, authors, rust-version).
- **PyPI publishing** — 14 Python wheels (Linux x86_64, macOS arm64,
  Python 3.9–3.14 including free-threaded 3.13t and 3.14t).
- **Publish workflows** — `publish-crates.yml` (sequential with index
  polling), `publish-pypi-tensogram.yml` (maturin + pypa/gh-action-pypi-publish),
  `publish-pypi-extras.yml` (xarray + zarr via reusable workflow),
  `release-preflight.yml` (validation).
- **Per-crate READMEs** — all 10 Rust crates and the Python bindings
  package have crate-level README files for crates.io/PyPI.
- **Composite LICENSES.md** — `tensogram-sz3-sys` ships a composite
  license file covering Apache-2.0 (wrapper), Argonne BSD (SZ3), and
  Boost-1.0 (ska_hash).
- **Python extras** — `pip install tensogram[xarray]`,
  `pip install tensogram[zarr]`, `pip install tensogram[all]`.
- **Make-release command** extended with registry publishing steps,
  inter-crate dependency version pin bumping, and excluded-crate tests.

### Changed
- **Edition 2024** — workspace migrated from Rust 2021 to 2024 edition
  (resolver 3).
- **MSRV 1.87** — `rust-version` set across all publishable crates
  (edition 2024 floor + `is_multiple_of` stabilisation).
- **thiserror v2** — `tensogram-sz3` migrated from thiserror v1 to v2
  via workspace inheritance, eliminating duplicate versions in the
  dependency tree.
- **Inter-crate version pins** — all path dependencies now carry
  exact version pins (`version = "=X.Y.Z"`) required by `cargo publish`.

### Fixed
- FFI: narrowed unsafe blocks to only raw-pointer operations.
- FFI: fail hard when cbindgen cannot generate the C header.
- sz3-sys: link OpenMP runtime correctly on all supported platforms.
- Core: gate async-only `lock_state` behind `cfg(feature = "async")`.
- Added Apache 2.0 / ECMWF license headers to remaining source files.

## [0.13.0] - 2026-04-17

### Added
- **Multi-threaded coding pipeline** — caller-controlled `threads: u32`
  option on `EncodeOptions` / `DecodeOptions` (default `0` = sequential,
  identical to 0.12.0).  New module
  `tensogram::parallel` wraps a scoped rayon pool, resolves the
  effective budget from the option or the `TENSOGRAM_THREADS`
  environment variable, and dispatches along one of two axes:
  - **Axis B (preferred)** — intra-codec parallelism for `blosc2`
    (`CParams/DParams::nthreads`), `zstd` (`NbWorkers`),
    `simple_packing` (byte-aligned chunked encode/decode, including
    non-byte-aligned bit widths via `lcm(8,bpv)` chunks), and
    `shuffle`/`unshuffle`.
  - **Axis A (fallback)** — `par_iter` across objects via rayon,
    only when every object uses a non-axis-B-friendly codec, so
    the total thread count never exceeds the caller's budget.
  Transparent codecs (`none`, `lz4`, `szip`, `zfp`, `sz3`,
  `simple_packing`, `shuffle`) produce byte-identical encoded
  payloads across all `threads` values; opaque codecs (`blosc2`,
  `zstd` with workers) round-trip losslessly but may reorder
  compressed blocks by completion order.
- **Python/FFI/C++ bindings** gain `threads` parameters on every
  encode/decode entry point plus `TensogramFile.decode_message`,
  async variants, batch variants, and `StreamingEncoder`.  Python
  bindings keep the GIL release behaviour.
- **CLI** — global `--threads N` flag (env `TENSOGRAM_THREADS`
  fallback) on every subcommand; decode-heavy commands
  (`merge`, `split`, `reshuffle`, `convert-grib`,
  `convert-netcdf`) honour it; metadata-only commands
  (`info`, `ls`, `get`, `dump`, `copy`, `set`) ignore it.
- **`threads-scaling` benchmark** binary
  (`rust/benchmarks/src/bin/threads_scaling.rs`) sweeping seven
  representative codec combinations across a user-configurable
  thread budget, reporting speedup vs `threads=0`.
- **New docs page** `docs/src/guide/multi-threaded-pipeline.md`
  covering option semantics, axis-A/B policy, determinism contract,
  env-var precedence, free-threaded Python interaction, and tuning
  recommendations.  Benchmark results page extended with a
  Threading Scaling section.
- **Examples 16** in `examples/rust/src/bin/` and
  `examples/python/` demonstrating both the byte-identity
  invariant for transparent pipelines and the lossless
  round-trip for opaque pipelines across thread counts.
- **Determinism tests** at every layer: Rust integration suite
  (`rust/tensogram/tests/threads_determinism.rs`, 7 tests),
  Python (`python/tests/test_threads.py`, 12 tests), per-codec
  unit tests (`blosc2_nthreads_round_trip_lossless`,
  `zstd_nb_workers_round_trip_lossless`,
  simple_packing aligned + generic byte-identity, shuffle/unshuffle
  byte-identity), and C++ GoogleTest coverage.

### Changed
- **Version bumped to 0.13.0** across all Rust crates, Python
  packages, C++ headers, and the top-level `VERSION` file.
- New cargo feature `threads` (default-on native, off on
  `wasm32`) in both `tensogram` and `tensogram-encodings`
  controlling the rayon dependency.
- `zstd` crate gains the `zstdmt` feature on the workspace
  dependency so libzstd is built with thread support.
- `clap` workspace dependency gains the `env` feature so the CLI
  `--threads` flag can read `TENSOGRAM_THREADS` automatically.
- `PipelineConfig` gains an `intra_codec_threads: u32` field.
- FFI signatures gain a `threads` parameter — this is an ABI
  break from 0.12.0, but downstream code that used option-struct
  defaults will pick it up naturally.
- **TypeScript wrapper** (`@ecmwf.int/tensogram` under `typescript/`)
  — ergonomic TypeScript bindings over the existing WebAssembly
  crate, shipped as a separate npm package. Includes a full Vitest
  suite (smoke, init, encode, decode, metadata, streaming, errors,
  dtype, file, property-based, and cross-language golden parity
  tests) and the same 0.13.0 version as the rest of the workspace.
- **Remote error class** — `TensogramError::Remote` gets a dedicated
  string in the C FFI error formatter and a corresponding
  `remote_error` exception class in the C++ wrapper. Previously a
  remote I/O failure surfaced as the generic `unknown error`.
- **Documentation reorganisation** —
  - `ARCHITECTURE.md` moved under `plans/`; README and `CONTRIBUTING.md`
    links updated; `plans/ARCHITECTURE.md` rewritten against the current
    11-crate workspace, opt-in crates, separate Python packages, and
    full feature-gate tables.
  - `plans/DONE.md` rewritten as a version-agnostic implementation-path
    log with an explicit instruction that agents must not add version
    numbers or fixed test counts to that file.
  - `plans/TEST.md` replaced with a shape-over-counts coverage
    description.
  - `plans/IDEAS.md` cleaned of items that have already shipped.
  - `plans/BRAINSTORMING.md` added — a long-form brainstorm of
    potential future directions for Tensogram as a general-purpose
    scientific tensor format (protocol extensions, lineage/signing,
    learned compression, conformance test suite, ecosystem bindings,
    and more).
  - `docs/src/introduction.md`, `CLAUDE.md`, `CONTRIBUTING.md`
    refreshed to reflect the current crate and package names.
  - README gains a documentation badge and an online docs link.
  - mdBook pages (wire-format tables, mermaid diagram colours) fixed
    for readability.
  - A docs fact-check pass corrected multiple API signatures
    (`EncodeOptions`, `DecodeOptions`, `decode_range`,
    `simple_packing`, `shuffle`, CLI usage) against the actual source.
- **Apache 2.0 licence metadata** tightened across the repository.

## [0.12.0] - 2026-04-16

### Added
- **Producer metadata dimension hints** — xarray backend resolves dimension
  names from `_extra_["dim_names"]` embedded by the writer. Supports two
  formats: list (axis-ordered, handles same-size axes) and dict (size→name,
  legacy). Resolution priority: user `dim_names` > coord matching > producer
  hints > `dim_N` fallback. (PR #34, @HCookie)
- **Open source preparation** — Apache 2.0 licence headers on all 203 source
  files, `THIRD_PARTY_LICENSES` audit (166/166 clean), `CODE_OF_CONDUCT.md`,
  `SECURITY.md`, PR template with CLA, ECMWF Support Portal link in README,
  branch protection on `main`. (PR #35)
- **Clean-room `tensogram-sz3-sys`** (Apache-2.0 OR MIT) — replaces the
  GPL-licensed `sz3-sys` crate with a thin C++ FFI shim wrapping the
  BSD-licensed SZ3 library. Zero GPL code in the dependency tree.
- **`tensogram-sz3`** (Apache-2.0 OR MIT) — high-level SZ3 API matching the
  published `sz3` crate interface.
- **Docker CI image** — multi-stage Dockerfile with all build deps pre-baked.
  CI split into parallel lint/test/python/C++ jobs. (PR #36)
- **Top-level `Makefile`** — `make rust-test`, `make python-test`,
  `make cpp-test`, `make lint`, `make fmt`, `make docs-build`, `make clean`.
- **30 edge case tests** — NaN/Inf/-0.0 bit-exact float round-trip, bitmask
  validation, 100-object stress, mixed streaming+buffered files, unicode
  metadata (emoji/CJK/Arabic), Python bool→CBOR, xarray single-element and
  all-NaN, decode_range zero-count and overlapping.
- **92 code coverage tests** — tensogram-sz3 (34), validate (10), decode (21),
  file (18), compression (9). Rust coverage 92.6% → 93.4%.

### Changed
- **Repository restructured** — language-grouped layout: `rust/` (all crates
  + benchmarks), `python/` (bindings + xarray + zarr + tests), `cpp/`
  (headers + CMake + tests). Workspace `Cargo.toml` and `Cargo.lock` stay at
  root. (PR #37)
- All copyright headers updated from `2024-` to `2026-`.
- 2 library panics in `tensogram-sz3` replaced with `Result` propagation
  (`UnsupportedAlgorithm`, `UnsupportedErrorBound`).
- Published `sz3`/`sz3-sys` crates removed from dependency tree.

### Fixed
- Bitmask data length now validated at encode time (`ceil(shape_product/8)`).
- `compute_strides` overflow guard in Python bindings (checked_mul).
- FFI `tgm_scan_entry` OOB returns sentinel + error instead of silent zero.
- FFI `collect_data_slices` avoids `from_raw_parts(null, 0)` UB.
- SZ3 FFI shim: `using namespace SZ3` for GCC compatibility.
- Unused `GetOptions`/`GetRange` imports removed from `remote.rs`.
- Dead `get_suffix()` method removed from `remote.rs`.
- Stale hardcoded test counts removed from `CONTRIBUTING.md`.

### Removed
- `ZARR_RESEARCH.md`, `plans/FREE_THREADED_PYTHON.md`,
  `plans/python-async-bindings*.md` (implemented and shipped).
- GPL-licensed `sz3-sys` dependency.

### Stats
- 1,848+ total tests (920 Rust + 423 Python + 201 xarray + 224 zarr +
  80+ C++) — all green
- 0 clippy warnings, 0 ruff issues
- 166/166 third-party dependencies Apache-2.0 compatible

## [0.11.0] - 2026-04-15

### Added
- **Async Python bindings** — new `AsyncTensogramFile` class for use with
  Python `asyncio`. All decode methods return coroutines composable with
  `asyncio.gather()` for true I/O concurrency. Built on
  `pyo3-async-runtimes::tokio` bridging Rust futures to Python coroutines.
- **Batched remote I/O** — `decode_object_batch` and `decode_range_batch`
  (sync and async) combine multiple message decodes into a single HTTP
  request. Achieves O(1) HTTP round-trips for data and O(2) for layout
  discovery regardless of batch size.
- **Layout prefetching** — `prefetch_layouts` / `prefetch_layouts_async`
  pre-warms layout metadata for N messages in ≤2 HTTP calls.
- **Async context manager and iteration** — `async with` and `async for`
  support on `AsyncTensogramFile`.
- **78 async Python tests** — covering all async API methods, sync/async
  parity, error paths, cancellation, iteration, batching, and local-file
  error assertions for batch methods.
- **Async documentation** — new "Async API" section in Python API guide
  with `asyncio.gather` patterns, batch decode examples, sync-vs-async
  decision table.
- **Async example** — `examples/python/15_async_operations.py`.
- **`.claude/commands/` slash commands** — 7 project workflow commands
  extracted from CLAUDE.md: `make-further-pass`, `improve-error-handling`,
  `improve-edge-cases`, `improve-code-coverage`, `prepare-make-pr`,
  `address-pr-comments`, `make-release`.
- **AGENTS.md** symlink to CLAUDE.md for cross-tool compatibility.

### Changed
- All async file methods changed from `&mut self` to `&self`, enabling
  `Arc<TensogramFile>` sharing across concurrent futures.
- `AsyncTensogramFile` uses `Arc<TensogramFile>` internally — no
  Python-level mutex, truly concurrent async operations.
- `__len__` on `AsyncTensogramFile` requires prior `await message_count()`
  call; raises `RuntimeError` if count not yet known (no hidden blocking).
- Removed unnecessary `desc.clone()` in decode paths — move instead of copy.

### Stats
- 1,695+ total tests (870 Rust + 412 Python + 189 xarray + 224 Zarr) — all green
- 0 clippy warnings, 0 ruff warnings

## [0.10.0] - 2026-04-14

### Added
- **Remote object store backend** — read `.tgm` files directly from S3, GCS,
  Azure, and HTTP(S) URLs without downloading the whole file. Range-request
  based message scanning (1 GET per message), layout caching, footer-indexed
  file support, and checked arithmetic for all remote-supplied lengths.
  New `remote` feature gate with `object_store`, `tokio`, `bytes`, `url` deps.
- **Free-threaded Python support (3.13t / 3.14t)** — all hot paths release
  the GIL (`py.allow_threads`). Module declared `gil_used = false`. PyO3
  upgraded 0.25 → 0.28. Buffer handling changed from `&[u8]` to
  `PyBackedBytes` for safe GIL-free access. Passes 23 concurrent thread-safety
  tests.
- **Remote Python API** — `TensogramFile.open_remote(url, storage_options=None)`,
  `file_decode_metadata()`, `file_decode_descriptors()`, `file_decode_object()`,
  `file_decode_range()`, `is_remote_url()`, `is_remote()`, `source()`.
- **Remote xarray backend** — `open_datatree()` / `open_dataset()` accept
  remote URLs via `storage_options`. Lazy chunk reads for remote zarr stores.
  Context-manager file handles with `set_close` callbacks for deterministic
  cleanup.
- **Remote zarr backend** — `TensogramStore` accepts remote URLs with
  `storage_options` and write rejection. Lazy message scanning for remote
  files.
- **Remote documentation** — `docs/src/guide/remote-access.md` (request
  budgets, error handling, limitations) and
  `docs/src/guide/free-threaded-python.md` (benchmark results, usage guide).
- **Remote examples** — `examples/python/14_remote_access.py` and
  `examples/rust/src/bin/14_remote_access.rs`.
- **164 new coverage tests** — 71 FFI round-trip tests, 30 validate
  adversarial tests, 22 remote async parity tests, 17 file API tests,
  11 decode edge-case tests, 13 Python coverage-gap tests.
- **Threading benchmarks** — `bench_threading.py` (multi-threaded scaling)
  and `bench_vs_eccodes.py` (comparison against ecCodes).

### Changed
- **`TensogramFile` is now `&self`** — all read methods changed from
  `&mut self` to `&self` using `OnceLock` for cached offsets (thread safety).
  `Backend` enum (`Local` | `Remote`) replaces raw `PathBuf` + `Option<Mmap>`.
  `path()` returns `Option<&Path>` (remote files have no local path).
- **xarray `BackendArray` refactored** — replaced `xarray._data` private
  traversal with explicit array tracking. `set_close` callbacks for
  deterministic cleanup.
- **CI switched to self-hosted runners** — all jobs use
  `platform-builder-docker-xl` with explicit LLVM install, `noexec /tmp`
  handling, and disk cleanup steps.
- Removed unreachable dead code guards in `xarray/mapping.py` and
  `zarr/mapping.py`.

### Stats
- 1,545+ total tests (870 Rust + 523 Python + 224 Zarr) — all green
- Rust coverage: 90.7% (up from 83.0%)
- Python coverage: 97–99%
- 0 clippy warnings, 0 fmt diffs

## [0.9.1] - 2026-04-11

### Added
- **Python validation bindings** — `tensogram.validate(buf, level, check_canonical)`
  and `tensogram.validate_file(path, level, check_canonical)` return plain dicts
  with issues, object count, and hash verification status. Four validation levels:
  quick (structure), default (integrity), checksum (hash-only), full (fidelity + NaN/Inf).
- **C FFI validation bindings** — `tgm_validate()` and `tgm_validate_file()` return
  JSON via `tgm_bytes_t` out-parameter, matching the existing ABI pattern. NULL level
  defaults to "default"; NULL buf with buf_len=0 is valid for empty-buffer validation.
- **C++ validation wrapper** — `tensogram::validate()` and `tensogram::validate_file()`
  return JSON strings with typed exception mapping (`invalid_arg_error`, `io_error`,
  `encoding_error`).
- **Python API guide** — new `docs/src/guide/python-api.md` mdBook page covering
  the full encoding pipeline (all compressors, filters, simple packing), decoding
  (full, selective, range, scan, iter), file API, streaming encoder, validation,
  error handling, and dtype reference.
- **Validation examples** — `examples/python/13_validate.py` and
  `examples/rust/src/bin/13_validate.rs`.
- **34 Python validation tests** — all levels, canonical combos, hash/no-hash,
  NaN/Inf detection, file edge cases (garbage, truncation, gaps).
- **12 FFI validation tests** — option parsing + end-to-end (null guards, empty
  buffer, invalid level, missing file).
- **11 C++ GoogleTest validation tests** — wrapper→FFI→Rust chain, exception
  mapping, all levels, file validation.

### Changed
- C header doc comments now use C enum names (`TGM_ERROR_OK` not `TgmError::Ok`).
- `tgm_bytes_t` output documented as not NUL-terminated (use `out->len`).
- `PYTHON_API.md` removed from repo root; replaced by mdBook guide page.
- `bfloat16` doc updated: returned as `ml_dtypes.bfloat16` when available,
  `np.uint16` fallback.

## [0.9.0] - 2026-04-10

### Added
- **Native byte-order decode** — decoded payloads are now returned in the
  caller's native byte order by default.  `DecodeOptions.native_byte_order`
  (default `true`) controls this across all interfaces: Rust, Python, C FFI,
  C++.  Users never need to inspect `byte_order` or manually byteswap; a
  simple `from_ne_bytes()` or `data_as<T>()` is always correct.
  Set `native_byte_order=false` to get the raw wire-order bytes.
- `Dtype::swap_unit_size()` — returns the swap granularity for each dtype
  (handles complex64/complex128 correctly by swapping each scalar component).
- `ByteOrder::native()` — compile-time detection of the platform's byte order.
- `byteswap()` utility — public in-place byte reversal by element width.
- **`tensogram validate`** — CLI command and library API for checking `.tgm`
  file correctness (3 validation levels: structure, metadata, integrity).
  Includes `--quick`, `--checksum`, `--canonical`, `--json` modes and
  ~40 stable `IssueCode` variants with serde serialization.
- **`tensogram-wasm`** — browser decoder via wasm-bindgen with zero-copy
  TypedArray views, streaming decoder, and full encode/decode API.
  Supports lz4, szip (pure-Rust), and zstd (pure-Rust) codecs.
- **`tensogram-szip`** — pure-Rust CCSDS 121.0-B-3 AEC/SZIP codec
  (encode, decode, range-decode). Drop-in replacement for libaec in
  environments without C FFI (e.g., WebAssembly).
- **Runtime compression backend dispatch** — szip and zstd can have both
  FFI and pure-Rust backends compiled simultaneously. Selection via
  `TENSOGRAM_COMPRESSION_BACKEND=pure` env var; WASM defaults to pure.
- **WASM CI job** — `wasm-pack test --node` runs 134 wasm-bindgen tests
  on every PR.
- Comprehensive szip test suite: 154 tests including stress tests (all
  bit widths 1-32), property-based tests (proptest), error path tests,
  libaec parity tests, and FFI cross-checks.

### Changed
- ZFP and SZ3 lossy compressors are now byte-order-aware: decompressed output
  is written in the wire byte order declared in the descriptor, making the
  pipeline's native-endian conversion step uniform across all codecs.
- Python `byte_order` default changed from `"little"` to native (compile-time).
- C FFI decode functions (`tgm_decode`, `tgm_decode_object`, `tgm_decode_range`,
  `tgm_file_decode_message`, `tgm_object_iter_create`) gain a
  `native_byte_order` parameter.
- CLI `reshuffle`, `merge`, `split`, `set` commands use wire byte order
  on decode to preserve byte layout when re-encoding.

### Removed
- Zarr store read-path manual byteswap workaround — no longer needed.

## [0.8.0] - 2026-04-08

### Added
- **`tensogram-netcdf` crate** — NetCDF → Tensogram converter supporting
  NetCDF-3 classic and NetCDF-4 files via `libnetcdf`. Preserves all
  variable and file attributes, unpacks `scale_factor` / `add_offset`,
  handles fill values, and skips unsupported types with warnings.
  Excluded from the default workspace build because it requires
  `libnetcdf` at the OS level.
- **`tensogram convert-netcdf` CLI subcommand** — gated behind a new
  `netcdf` feature of `tensogram-cli`. Flags: `--output`,
  `--split-by {file,variable,record}`, `--cf`, plus the shared
  encoding pipeline flags. `--split-by=record` walks the unlimited
  dimension and replicates static variables into every record message.
- **Shared `tensogram::pipeline` module** — single source of truth
  for `DataPipeline` and `apply_pipeline()`. Both `tensogram-grib` and
  `tensogram-netcdf` re-export `DataPipeline` and delegate to the same
  helper, so the `--encoding/--bits/--filter/--compression/--compression-level`
  flags produce byte-identical descriptor fields on both converters.
  Supported values: `simple_packing` + `shuffle` +
  `zstd`/`lz4`/`blosc2`/`szip`.
- **CF metadata mapping behind `--cf`** — curated 16-attribute
  allow-list (`standard_name`, `long_name`, `units`, `calendar`,
  `cell_methods`, `coordinates`, `axis`, `positive`, `valid_min`,
  `valid_max`, `valid_range`, `bounds`, `grid_mapping`,
  `ancillary_variables`, `flag_values`, `flag_meanings`) stored under
  `base[i]["cf"]`. Full verbose attribute dump still available under
  `base[i]["netcdf"]` regardless.
- **`convert-grib` now accepts the shared pipeline flags** —
  previously they were parsed by clap but discarded. The new path
  wires them through `build_data_object()` via the shared
  `apply_pipeline` helper.
- **mdBook docs** — new `docs/src/guide/convert-netcdf.md` user guide
  and `docs/src/reference/netcdf-cf-mapping.md` CF attribute reference;
  full converter error taxonomy added to
  `docs/src/guide/error-handling.md`.
- **Examples** — `examples/python/12_convert_netcdf.py` (CLI via
  `subprocess`, the v1 pattern since the Python bindings do not
  expose `convert_netcdf_file` directly) and
  `examples/rust/src/bin/12_convert_netcdf.rs` (direct library API,
  gated behind a new `netcdf` feature on the examples crate).
- **Python end-to-end tests** — `tests/python/test_convert_netcdf.py`
  with 8 round-trip tests covering simple f64, packed int16, CF
  lifting, split modes, zstd compression, and the record-split error
  path.
- **CI `netcdf` job** — Ubuntu + macOS matrix running clippy + netcdf
  crate tests + CLI tests + example build. `grib` job extended to the
  same matrix for symmetry.
- **Clap `PossibleValuesParser`** on `--encoding`, `--filter`, and
  `--compression` — invalid values fail fast at arg-parse time with a
  "did you mean?" suggestion instead of propagating into the
  converter as an `InvalidData` error at run time.
- **17 new `tensogram::pipeline` unit tests** covering every
  encoding/filter/compression stage, default pass-through, NaN skip,
  non-f64 skip, unknown-codec errors, and shuffle element-size
  derivation for both raw and simple-packed payloads.
- **Metadata module unit tests** — 24 unit tests in
  `tensogram-netcdf/src/metadata.rs` exhaustively covering every
  `AttributeValue` → `CborValue` mapping, including a regression
  test for `u64` values above `i64::MAX` (ciborium's native
  `From<u64>` path, avoiding wrap-around).

### Changed
- **`convert-grib` pipeline flags are now honoured** — before this
  release the `--encoding`/`--bits`/`--filter`/`--compression` flags
  were parsed and silently dropped. Default remains `none/none/none`
  so existing `convert-grib` invocations produce byte-identical output.
- **`DataPipeline` now lives in `tensogram::pipeline`** — re-exported from `tensogram_grib` and `tensogram_netcdf` so existing `use tensogram_{grib,netcdf}::DataPipeline` callers keep
  compiling. The ~150 lines of previously-duplicated `apply_pipeline`
  logic in the two converters are now a single helper.
- **`tensogram-netcdf` panic-free audit** — zero `unwrap`/`expect`/
  `panic!` in library code. `metadata::attr_value_to_cbor` gained
  an exhaustive match over all 22 `netcdf::AttributeValue` variants
  (no `Option` wrapper; match exhaustiveness catches upstream drift
  at compile time).
- **Warning-on-drop metadata reads** — `extract_var_attrs` /
  `extract_cf_attrs` / `extract_global_attrs` now emit stderr
  warnings when an attribute can't be read, instead of silently
  dropping it.
- **CI `python` job** — now installs libnetcdf/hdf5 + netCDF4 and
  runs the new Python e2e tests against a feature-gated `tensogram`
  binary.

### Fixed
- `tensogram-grib/tests/integration.rs` — replaced
  `.expect(&format!(...))` with `.unwrap_or_else(|| panic!(...))` to
  clear a pre-existing `clippy::expect_fun_call` lint that surfaced
  under stricter review.

### Stats
- 69 `tensogram-netcdf` tests (44 integration + 24 unit + 1 doctest)
- 124 `tensogram-cli` tests with `--features netcdf`
- 17 new `tensogram::pipeline` unit tests
- 8 Python end-to-end round-trip tests
- 630 workspace tests, 271 Python tests, 124 C++ tests — all green
- 95.54% region / 94.80% line coverage on `tensogram-netcdf`
- 0 clippy warnings, 0 fmt diffs

## [0.7.0] - 2026-04-08

### Fixed
- **szip 24-bit data corruption** — `AEC_DATA_3BYTE` is now auto-set in `effective_flags()` for 17-24 bit samples, so libaec reads 3-byte-packed data correctly. Decoded values previously had ±60 max error; now match quantization step (~1.9×10⁻⁶ at 24 bits).
- **szip byte-order mismatch** — `AEC_DATA_MSB` is now set when the upstream encoding is `SimplePacking` (which produces MSB-first bytes). libaec's predictor now sees the correct byte significance order; compression ratio on 24-bit GRIB data now matches ecCodes (~27%).
- **Benchmark `AEC_DATA_PREPROCESS` constant** — was 1 (`AEC_DATA_SIGNED`), now correctly 8. Benchmarks were running without the preprocessor step.

### Added
- `simple_packing::encode_pipeline_f64()` — typed-input variant that avoids the bytes→f64 round-trip allocation
- Benchmark fidelity validation: lossless paths checked for exact round-trip; lossy paths report Linf, L1, and L2 (RMSE) norms
- Benchmark structured error handling: `BenchmarkError` enum, `BenchmarkRun` struct, non-zero exit on failures
- `--warmup` flag (default 3) and raised default iteration count from 5 to 10
- Throughput (MB/s) reporting and compressed-size variability detection in benchmarks
- Rewritten benchmark documentation with split tables (lossless / SimplePacking / lossy), human-readable method names, sizes in MiB, and fidelity norms explained

### Changed
- `simple_packing` encode is ~2.5× faster for typical SimplePacking cases:
  - Fused NaN + min + max into a single pass in `compute_params` (was 3 passes)
  - Precomputed `scale = 10^D × 2^(-E)` — eliminates per-value f64 division
  - Specialized `encode_aligned<N>` / `decode_aligned<N>` loops for 8/16/24/32-bit widths
  - Removed redundant NaN check from `encode()`
- Benchmark methodology page cleaned of internal jargon — no Rust API names, no C function signatures
- GRIB comparison timing is now symmetric end-to-end (both ecCodes and Tensogram include parameter setup)

## [0.6.0] - 2026-04-06

### Changed (BREAKING)
- **Metadata major refactor** — `GlobalMetadata` fields `common` and `payload` removed; replaced by `base` (per-object metadata array where each entry is independent and self-contained)
- **CBOR key renames** — `reserved` → `_reserved_`, `extra` → `_extra_` on the wire
- **Python API** — `meta.common` and `meta.payload` replaced by `meta.base` and `meta.reserved`; `meta.extra` now maps to `_extra_` in CBOR
- Auto-populated tensor metadata (ndim/shape/strides/dtype) now lives under `base[i]["_reserved_"]["tensor"]`

### Added
- `encode_pre_encoded()` API for advanced callers (e.g., GPU pipelines) across Rust, Python, C FFI, and C++ — bypasses the encoding pipeline for already-encoded payloads
- `StreamingEncoder::write_object_pre_encoded()` for streaming pre-encoded objects
- `compute_common()` utility for extracting shared keys from `base` entries in software
- Encoder validates that client code does not write to `_reserved_` at any level
- Preceder Metadata Frames (type 8) for streaming per-object metadata

### Stats
- 1008 total tests (283 Rust + 226 Python + 181 xarray + 204 Zarr + 105 C++ + 7 GRIB new + 2 streamer)

## [0.5.0] - 2026-04-06

### Added
- **Project logo** — centered at top of README with badge
- **82 new Python coverage tests** — metadata properties, error paths, descriptor coverage,
  decode_range across all 10 dtypes, file slice edge cases, concurrent iterators,
  iter_messages edges, Message unpacking across all 5 decode paths, scan edges,
  big-endian round-trips

### Fixed
- Replaced `unwrap()` in FFI decode macro with `Result` propagation (panic=abort safety)
- Fixed TOCTOU race condition in Python file iterator initialization
- Added buffer copy warning to `iter_messages()` docstring
- Python examples 01-03, 05-06 rewritten to use real API
- Removed binary `.so` build artifact, added `*.so` to `.gitignore`

### Stats
- 888 total tests (283 Rust + 200 Python + 124 xarray + 172 Zarr + 109 C++)

## [0.4.0] - 2026-04-05

### Added
- **tensogram-xarray** — xarray backend engine for `.tgm` files (`engine="tensogram"`)
  - Lazy loading via `BackendArray` with N-D slice-to-flat-range mapping
  - Coordinate auto-detection by name matching (13 known names)
  - User-specified dimension mapping (`dim_names`) and variable naming (`variable_key`)
  - Multi-message auto-merge via `open_datasets()` with hypercube stacking
  - `StackedBackendArray` for lazy hypercube composition
  - Ratio-based `range_threshold` heuristic (default 0.5) for partial vs full decode
  - 113 tests, 97% line coverage
- **tensogram-zarr** — Zarr v3 Store backend for `.tgm` files
  - Read/write/append modes via `TensogramStore`
  - `zarr.open_group(store=TensogramStore.open_tgm("file.tgm"), mode="r")` for standard Zarr API access
  - 14 numeric dtypes mapped bidirectionally (TGM <-> Zarr v3 <-> NumPy)
  - Variable naming from MARS metadata with dedup and sanitization
  - Byte-range support (RangeByteRequest, OffsetByteRequest, SuffixByteRequest)
  - 172 tests
- **Python iterator protocol** — `TensogramFile` now supports standard Python iteration
  - `for msg in file:` iterates all messages (owns independent file handle, free-threaded safe)
  - `file[i]`, `file[-1]` — index by position (negative indexing)
  - `file[1:10:2]` — slice returns list of Message namedtuples
  - `iter_messages(buf)` — iterate decoded messages from a byte buffer
  - `Message` namedtuple — `.metadata` and `.objects` fields, tuple unpacking
- **`decode_descriptors(buf)`** — parse metadata + per-object descriptors without decoding payloads (Rust, Python, C, C++)
- **`meta.base`**, **`meta.reserved`**, and **`meta.extra`** getters in Python bindings
- **float16/bfloat16/complex** Python support — proper typed numpy arrays (`ml_dtypes.bfloat16` if installed)

### Changed
- **`decode_range` API (BREAKING)** — now returns split results by default (one buffer per range). `join` parameter opts into concatenated output. Affects Rust, Python, C, and C++ APIs.
- **`decode()` and `decode_message()`** now return `Message` namedtuple (supports both attribute access and tuple unpacking — backward compatible)

### Fixed
- Removed binary `.so` build artifact from Python package
- Replaced `unwrap()` in FFI decode macro with proper error propagation
- Fixed TOCTOU race condition in Python file iterator initialization
- Python examples 01-03, 05-06 rewritten to use real API (were placeholder code)

### Stats
- 888 total tests (283 Rust + 200 Python + 124 xarray + 172 Zarr + 109 C++)

## [0.3.0] - 2026-04-04

### Added
- **Python bindings quality overhaul** — all 10 numeric numpy dtypes natively accepted/decoded
- **`TensogramFile` Python** — context manager (`with ... as f:`), `len(f)`, `"key" in meta`
- **95 Python tests** — parametrized dtype round-trips, multi-object, multi-range, big-endian, wire determinism
- **ruff** configured as Python linter/formatter (0 warnings)

### Fixed
- `decode_range` validates byte count vs expected elements (was silently truncating)
- Bitmask dtype fallback no longer produces empty array
- `byte_order` rejects unknown values (was silently defaulting)
- Safe i128-to-i64 bounds check for CBOR integers
- Flaky golden file test race condition fixed (tests now read-only)
- `cargo doc` and `cargo fmt` CI failures resolved

### Performance
- `from_slice` zero-copy for u8/i8 numpy decode (eliminates allocation)

### Stats
- 262 total tests (167 Rust + 95 Python), 0 clippy warnings

## [0.2.0] - 2026-04-04

### Added
- **Streaming API** — `StreamingEncoder<W: Write>` for progressive encode without buffering
- **Metadata structure** — `GlobalMetadata` now has `common`, `payload`, `reserved` CBOR sections (backwards-compatible)
- **CLI merge** — `tensogram merge` combines messages from multiple files
- **CLI split** — `tensogram split` separates multi-object messages into individual files
- **CLI reshuffle** — `tensogram reshuffle` converts streaming-mode to random-access-mode
- **GRIB converter** — `tensogram-grib` crate with ecCodes FFI for GRIB-to-Tensogram conversion
- **CLI convert-grib** — `tensogram convert-grib` subcommand (feature-gated behind `grib`)
- **Feature-gated compression** — all 6 codecs (szip, zstd, lz4, blosc2, zfp, sz3) are optional features (default on)
- **Streaming example** — `examples/rust/src/bin/11_streaming.rs`
- **GRIB docs** and **CLI docs** — mdbook pages for conversion and new commands

### Changed
- `README.md` shortened from 302 to 100 lines; detailed content moved to mdbook docs

### Removed
- **md5 and sha1 hash support** — only xxh3 is supported; unknown hash types return a clear error

### Stats
- 170 Rust tests, 0 clippy warnings

## [0.1.0] - 2026-04-04

Initial release of Tensogram, a binary N-Tensor message format library for scientific data.

### Core
- Encode and decode N-dimensional tensors with self-describing CBOR metadata
- Pack multiple tensors per message, each with own shape, dtype, and encoding pipeline
- 6 compression codecs per data object: szip (CCSDS), zstd, lz4, blosc2, zfp (lossy float), sz3 (error-bounded lossy)
- GRIB-style simple packing for lossy quantization (0-64 bits per value)
- xxh3 per-object payload hashing for integrity verification
- 15 data types: float16/32/64, bfloat16, complex64/128, int/uint 8-64, bitmask

### File I/O
- `TensogramFile` with lazy scanning, O(1) random-access, and message append
- Memory-mapped I/O via `mmap` feature (zero-copy reads)
- Async file operations via `async` feature (tokio)

### Language Bindings
- Rust native API
- C FFI layer with auto-generated `tensogram.h` header (62 functions)
- Python bindings via PyO3 with NumPy integration

### CLI
- `tensogram info`, `ls`, `dump`, `get`, `set`, `copy` subcommands
- Where-clause filtering (`-w`), key selection (`-p`), JSON output (`-j`)

### Wire Format (v2)
- Frame-based message structure: Preamble + typed frames + Postamble
- Streaming support with `total_length=0` and footer-based index
- Deterministic CBOR encoding (RFC 8949 section 4.2 canonical key ordering)
- Corruption recovery via magic boundary detection

### Quality
- 157 tests across 5 workspace crates, 0 clippy warnings
- Golden binary test files for cross-language verification
