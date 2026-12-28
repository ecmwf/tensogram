# Fortran examples

Runnable examples for the Tensogram Fortran binding (`fortran/`). They link
the system `libtensogram` discovered via pkg-config (`tensogram.pc`, shipped
by `cargo cinstall -p tensogram-ffi` or the release tarballs).

| Example | Shows |
|---------|-------|
| `encode_decode.f90` | Encode a `real(:,:)` field, decode it back, and assert the round-trip is bit-identical |
| `simple_packing.f90` | Compute the packing parameters of a `float32` field, pack it with `simple_packing`, and decode it back as `float32` |
| `file_api.f90` | Append several fields to a multi-message `.tgm`, then reopen, count, and decode each by index |
| `streaming.f90` | Stream a multi-object message progressively (one object at a time), then reopen and decode every object |
| `footer_metadata.f90` | Message metadata known only at the end of a stream (`set_footer_metadata`) |
| `validate.f90` | Scan a multi-message buffer for boundaries, read each message's wire version, and validate the buffer + a `.tgm` file (JSON reports) |
| `masks.f90` | Reader and writer helpers: mask-aware decode (`decode_with_masks` + `object_mask`), `validate_buffer` + inline hashes, `scan_file` / `scan_with_options`, `compute_common`, and `verify_canonical_cbor` |
| `frame_walker.f90` | Look inside a message without decoding it: the typed message header (`message_header_read`), a lazy walk over every frame (`tensogram_frames` + `%next`, with copied payload bytes), and `encode_with_options(aggregate_hash = BOTH)` verified with the walker itself |

## Build & run

The simplest path is through the binding's CMake project, which builds the
examples alongside the library and tests:

```bash
cmake -S fortran -B build/fortran
cmake --build build/fortran
./build/fortran/fortran_encode_decode
```

Or compile a single example directly against an installed `tensogram.pc`:

```bash
gfortran -std=f2018 \
    fortran/src/tensogram.F90 examples/fortran/encode_decode.f90 \
    $(pkg-config --cflags --libs tensogram) -o encode_decode
./encode_decode
```

The binding module is `tensogram.F90` (capital F — preprocessed
automatically); keep the `fortran/src/tgm_*.inc` templates beside it.
`-std=f2018` is used here because example/application code that declares
handle locals trips a gfortran `f08/0011` advisory under `-std=f2008`
(valid F2008; see the Fortran API guide). The binding *library* itself is
F2008-clean.

## Note on array order

A Fortran `a(ni, nj)` round-trips Fortran↔Fortran bit-identically, but a
NumPy / C reader sees the **transpose** `(nj, ni)`. See the
[Fortran API guide](../../docs/src/guide/fortran-api.md) for the full
column-major contract.
