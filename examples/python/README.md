# Python Examples

## Installation

```bash
uv venv .venv && source .venv/bin/activate   # if not already in a virtualenv
uv pip install tensogram          # once published to PyPI
# or, build from source:
uv pip install maturin numpy      # install build dependencies
(cd python/bindings && maturin develop)
```

For the xarray and dask examples (08, 09), also install:

```bash
uv pip install "tensogram-xarray[dask]"   # includes xarray + dask[array]
# or from source:
uv pip install -e "python/tensogram-xarray/[dask]"
```

For the Zarr example, install:

```bash
uv pip install tensogram-zarr
# or from source:
uv pip install -e python/tensogram-zarr/
```

## Examples

| File | Topic |
|------|-------|
| `01_encode_decode.py` | Basic encode/decode round-trip |
| `02_mars_metadata.py` | Per-object metadata using the ECMWF MARS vocabulary (example) |
| `02b_generic_metadata.py` | Per-object metadata using a generic application namespace |
| `03_simple_packing.py` | Simple-packing encoding for integer quantization |
| `04_multi_object.py` | Multi-object messages, `decode_object`, `decode_range` |
| `05_file_api.py` | `TensogramFile` for multi-message `.tgm` files |
| `06_hash_and_errors.py` | Hash verification and error handling |
| `07_iterators.py` | File iteration, indexing, slicing, `iter_messages` |
| `08_xarray_integration.py` | Opening `.tgm` files as xarray Datasets |
| `08_zarr_backend.py` | Reading and writing `.tgm` files through Zarr v3 |
| `09_dask_distributed.py` | Dask distributed computing over 4-D tensors |
| `09_streaming_consumer.py` | Consumer-side streaming decode over an HTTP chunked body |
| `11_encode_pre_encoded.py` | Pre-encoded data API for already-framed payloads |
| `12_convert_netcdf.py` | Convert NetCDF → Tensogram via the Python API (`tensogram.convert_netcdf`) |
| `13_validate.py` | Message and file validation at different levels |
| `14_remote_access.py` | Remote file access over HTTP with `open_remote` and file-level decode APIs |
| `15_async_operations.py` | Async open, decode, and `asyncio.gather` with `AsyncTensogramFile` |
| `16_multi_threaded_pipeline.py` | Caller-controlled `threads=N` encode/decode with determinism invariants |
| `17_convert_grib.py` | Convert GRIB → Tensogram via `tensogram.convert_grib` (file) and `tensogram.convert_grib_buffer` (in-memory) |
| `19_async_streaming_and_common.py` | Async streaming encode with `AsyncStreamingEncoder`, cross-object `compute_common`, and per-object `object_inline_hashes` |
| `20_scan_validate_layouts.py` | Reader-side symmetry: `scan_file`/`scan_with_options`/`ScanOptions`, `validate_buffer`, `message_layouts`, lazy `objects`/`objects_metadata`, and `open_mmap` |
| `21_frames_and_message_header.py` | Structural introspection: the `frames()` frame walker and the typed `message_header()`, plus the `aggregate_hash=` / `compression_backend=` encode knobs |
| `22_xarray_point_cloud.py` | Unstructured points and `chunk_offset` blocks merged by `open_datasets()` |
| `23_footer_metadata.py` | `set_footer_metadata` — message-level facts learnt while streaming, merged into the footer metadata frame |

For **narrative walk-throughs** with live plots and prose explanations,
see the companion notebooks under `../jupyter/`.

## Module Structure

```
tensogram
├── encode(metadata, descriptors_and_data, hash="xxh3",
│          aggregate_hash="auto",        # or "none"|"header"|"footer"|"both"
│          compression_backend="auto")   # or "ffi"|"pure"  (szip / zstd)
│          -> bytes
├── decode(buf, verify_hash=False) -> Message
├── decode_metadata(buf) -> Metadata
├── decode_object(buf, index, verify_hash=False) -> (Metadata, DataObjectDescriptor, ndarray)
├── decode_range(buf, object_index, ranges, join=False) -> list[ndarray] | ndarray
├── decode_range_from_payload(descriptor, payload, ranges, join=False) -> list[ndarray] | ndarray
├── scan(buf) -> list[tuple[int, int]]
├── scan_with_options(buf, ScanOptions(...)) -> list[tuple[int, int]]
├── scan_file(path) -> list[tuple[int, int]]                # streaming I/O
├── scan_file_with_options(path, ScanOptions(...)) -> list[tuple[int, int]]
├── objects(buf, ...) -> ObjectIter                         # lazy (descriptor, ndarray)
├── objects_metadata(buf) -> ObjectMetadataIter             # lazy descriptors only
├── frames(msg) -> FrameIter                    # lazy Frame walk of ONE message
├── message_header(msg) -> MessageHeader        # the preamble, typed
├── object_inline_hashes(buf) -> list[str | None]   # per-object xxh3-64 hex, or None
├── iter_messages(buf, verify_hash=False) -> MessageIter
├── compute_packing_params(values, bits_per_value, decimal_scale_factor) -> dict
├── compute_common(base) -> tuple[dict, list[dict]]  # (common, remaining); base is meta.base or Metadata
├── validate(buf, level="default", check_canonical=False) -> dict           # single message
├── validate_buffer(buf, level="default", check_canonical=False) -> dict    # multi-message buffer
├── validate_file(path, level="default", check_canonical=False) -> dict
├── StreamingEncoder(metadata, hash="xxh3", aggregate_hash="auto", compression_backend="auto")
│                                                     # + write_preceder / object_count() / bytes_written()
│                                                     # aggregate_hash "header"/"both" are rejected here
├── AsyncStreamingEncoder.create(metadata, hash="xxh3", ...) -> awaitable
│                                                     # same knobs as StreamingEncoder
│                                                     # async write_object / finish
└── TensogramFile
    ├── open(path) -> TensogramFile
    ├── open_mmap(path) -> TensogramFile   # zero-copy memory-mapped reads (mmap feature)
    ├── create(path) -> TensogramFile
    ├── append(metadata, descriptors_and_data, hash="xxh3",
    │          aggregate_hash="auto", compression_backend="auto")
    ├── message_count() -> int
    ├── message_layouts() -> list[MessageLayout]   # per-message (offset, length)
    ├── read_message(index) -> bytes
    ├── decode_message(index, verify_hash=False) -> Message
    ├── for msg in file: ...         # iteration
    ├── file[i], file[-1]            # indexing
    ├── file[1:10:2]                 # slicing -> list[Message]
    ├── len(file)                    # message count
    └── context manager (__enter__ / __exit__)

tensogram.Message (namedtuple)
    .metadata -> Metadata
    .objects  -> list[(DataObjectDescriptor, ndarray)]
    # tuple unpacking: meta, objects = msg

tensogram.Metadata
    .version  -> int
    .base     -> list[dict]       # per-object metadata (one dict per object, independent entries)
    .reserved -> dict             # library internals (_reserved_ in CBOR, read-only)
    .extra    -> dict             # client-writable annotations (_extra_ in CBOR)
    ["key"]   -> value            # dict-style access (checks base entries, then extra)

tensogram.DataObjectDescriptor
    .obj_type, .ndim, .shape, .strides, .dtype
    .byte_order, .encoding, .filter, .compression
    .params -> dict               # encoding parameters (e.g. reference_value, bits_per_value)
    .hash   -> None               # deprecated; use verify_hash=True, validate()
                                  # or tensogram.object_inline_hashes(buf)

tensogram.Frame                   # yielded by tensogram.frames(msg)
    .frame_type      -> str       # "HeaderMetadata" | "HeaderIndex" | "HeaderHash"
                                  # | "FooterHash" | "FooterIndex" | "FooterMetadata"
                                  # | "PrecederMetadata" | "NTensorFrame"
    .frame_type_code -> int       # the numeric wire code (1,2,3,5,6,7,8,9)
    .version, .flags -> int       # frame header fields (flags bit 1 = HASH_PRESENT)
    .offset, .length -> int       # whole-frame span, relative to the message start
    .payload         -> bytes     # frame content (header + type-specific footer excluded)
    .has_hash        -> bool      # this frame's hash slot holds a real digest
    .is_data_object  -> bool      # True for NTensorFrame

tensogram.MessageHeader           # returned by tensogram.message_header(msg)
    .version      -> int          # wire-format version
    .total_length -> int          # 0 for a streaming message that was not back-filled
    .flags        -> int          # raw preamble bits; prefer the predicates below
    .has_header_metadata, .has_footer_metadata -> bool
    .has_header_index,    .has_footer_index    -> bool
    .has_header_hashes,   .has_footer_hashes   -> bool
    .has_preceder_metadata, .has_hashes_present -> bool
```

## NumPy Integration

The Python API returns `numpy.ndarray` objects directly. The dtype mapping is:

| Tensogram dtype | NumPy dtype |
|---|---|
| `float16` | `np.float16` |
| `bfloat16` | `np.uint16` (reinterpret via `view`) |
| `float32` | `np.float32` |
| `float64` | `np.float64` |
| `int8`/`int16`/`int32`/`int64` | `np.int8` etc. |
| `uint8`/`uint16`/`uint32`/`uint64` | `np.uint8` etc. |
| `complex64` | `np.complex64` |
| `complex128` | `np.complex128` |
