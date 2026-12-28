# NaN / Inf handling

By default the Tensogram encoder **rejects** any NaN or ±Inf in
float / complex payloads.  The encode call fails with
`TensogramError::Encoding` (C FFI: `TgmError::Encoding`; Python:
`ValueError`, with `EncodingError:` in the message; TypeScript:
`EncodingError`; C++: `tensogram::encoding_error`)
and names the element index, dtype, and a hint that points at the
opt-in flags described below.

This chapter walks through the three policies available on
encode:

1. **Reject** (default) — any non-finite input fails the call.
   Use this when your pipeline guarantees finite values and any
   NaN / Inf is a bug you want to surface loudly.
2. **Allow NaN** — NaN values are substituted with `0.0` on the wire
   and their positions are recorded in a compressed bitmask stored
   alongside the payload.  Decode restores canonical NaN at those
   positions by default.
3. **Allow ±Inf** — same as `allow_nan` but for `+∞` and `−∞`
   together (the flag covers both signs; two per-sign bitmasks are
   written when both kinds appear in the payload).

The mask companion is part of the *`NTensorFrame`* — wire-format
type 9.  For the byte-level specification, see
[the wire-format reference](../format/wire-format.md#ntensorframe-type-9--v3-canonical-layout)
and the normative spec in
[plans/WIRE_FORMAT.md §6.5](https://github.com/ecmwf/tensogram/blob/main/plans/WIRE_FORMAT.md).

## When to use which policy

| Situation | Flag to set |
|---|---|
| Finite data only, want hard failure on contamination | default (both off) |
| Zarr missing data, sensor gaps | `allow_nan=true` |
| NetCDF conversion without `simple_packing` (NaN in the data, or from [fill values](convert-netcdf.md#packed-data)) | none: the importer turns `allow_nan` on itself |
| GRIB conversion of fields with [missing points](../grib/overview.md#missing-points) | none: the importer turns `allow_nan` on itself |
| Propagating numerical overflow as `±Inf` | `allow_inf=true` |
| Mixed missing-value / overflow data | both `true` |

**Don't** pre-process to a sentinel value when `allow_nan` /
`allow_inf` does the job — the bitmask is designed to compress
aggressively (hybrid Roaring containers by default) and keeps the
missing-data semantics visible to the decoder.  Sentinel values
throw that information away.

## NumPy masked arrays

In Python, a `numpy.ma` array can be passed as it is. What lies below its mask
is never stored. `encode`, `append` and the streaming encoders do this:

| The array | What happens |
|---|---|
| Floats (`float32`, `float64`, and complex values given as float parts), with `allow_nan=True` | Masked values are stored as NaN, as for `np.ma.filled(a, np.nan)`. They come back as NaN. Your array is not changed. |
| Anything else with a masked value: floats without `allow_nan`, integers, the `uint16` bits of half precision, raw bytes, pre-encoded data | `ValueError`. The error says how many values are masked. |
| No masked value | Stored as any other array. |

`np.ma.filled` returns an ordinary array as it is, so the same line works for
masked arrays and for ordinary ones.

```python
import numpy as np
import tensogram

# The value below the mask (here a fill value) is not stored.
data = np.ma.array([280.0, 9.969e36, 282.0], mask=[False, True, False])
floats = {"type": "ntensor", "shape": [3], "dtype": "float64"}

msg = tensogram.encode({}, [(floats, data)], allow_nan=True)
decoded = tensogram.decode(msg).objects[0][1]
assert np.isnan(decoded[1])
assert decoded[0] == 280.0

# Integers have no NaN: choose a value for the masked places.
counts = np.ma.array([3, 0, 5], mask=[False, True, False], dtype=np.int32)
integers = {"type": "ntensor", "shape": [3], "dtype": "int32"}

msg = tensogram.encode({}, [(integers, np.ma.filled(counts, -1))])
assert tensogram.decode(msg).objects[0][1].tolist() == [3, -1, 5]

# simple_packing computes its parameters from the values that are not missing.
packed = {**floats, "encoding": "simple_packing", "sp_bits_per_value": 16}
msg = tensogram.encode({}, [(packed, data)], allow_nan=True)
assert np.isnan(tensogram.decode(msg).objects[0][1][1])
```

A view of the data that you make yourself, such as `a.data` or
`memoryview(a.data)`, is stored as it is. `compute_packing_params` also refuses
masked values: pass `np.ma.compressed(a)`.

## Missing values and `simple_packing`

With `allow_nan` / `allow_inf` the encoder computes `sp_reference_value` and
`sp_binary_scale_factor` from the other values, in every language and for every
compression. The parameters are those of the array without the missing values,
so these cost no precision.

- Each option lets only its own values through. Without it, the error names
  the first such element.
- With no value left (all missing, or no elements) the reference value and the
  binary scale factor are 0, and every element reads back as it was.
- A missing position is packed as `0.0` is, limited to the packed range. The
  mask puts NaN or ±Inf back, so you see that number only with
  `restore_non_finite=False` or `decode_with_masks`. It is the value of the
  packing grid nearest to `0.0`, and not always `0.0`: for values that are all
  above zero it is the reference value.
- Parameters that you give are used as they are.
- `compute_packing_params` and its equals in the other languages refuse NaN and
  ±Inf: give them the other values only.
- Release 0.25.0 reads these messages. To write them, it needs parameters that
  you give.

## Cross-language opt-in

### Rust

```rust
use tensogram::{encode, EncodeOptions, GlobalMetadata, DataObjectDescriptor};

let options = EncodeOptions {
    allow_nan: true,
    allow_inf: true,
    ..Default::default()
};
let msg = encode(&meta, &[(&desc, payload_bytes)], &options)?;
```

### Python

```python
import numpy as np
import tensogram

data = np.array([1.0, np.nan, 3.0], dtype=np.float64)
desc = {"type": "ntensor", "shape": [3], "dtype": "float64"}
msg = tensogram.encode(
    {},
    [(desc, data)],
    allow_nan=True,
)
decoded = tensogram.decode(msg)
# each object is a (descriptor, array) pair
# decoded.objects[0][1] → [1.0, nan, 3.0]
```

### TypeScript

```ts
import { encode, decode } from '@ecmwf.int/tensogram';

const msg = encode(
    { version: 3 },
    [{ descriptor, data: new Float64Array([1, NaN, 3]) }],
    { allowNan: true },
);
const decoded = decode(msg);
```

### C++

```cpp
tensogram::encode_options opts;
opts.allow_nan = true;
auto msg = tensogram::encode(metadata_json, objects, opts);
```

### CLI

```bash
$ tensogram --allow-nan reshuffle -o out.tgm input.tgm
$ TENSOGRAM_ALLOW_NAN=1 tensogram convert-grib data.grib2 -o data.tgm
```

## GRIB and NetCDF conversion

The two importers treat NaN differently:

- **NetCDF**: the importer always turns `allow_nan` on (CLI, Python and
  Rust). A variable with NaN is not packed by `simple_packing`. ±Inf is
  rejected unless `allow_inf` is set.
- **GRIB**: missing points are NaN, and the importer turns `allow_nan` on for
  a message that holds any (CLI, Python and Rust). Without missing points,
  NaN coded as a value, as IEEE packing can, is rejected unless `allow_nan` is
  set. ±Inf is rejected unless `allow_inf` is set.

The Python functions `convert_grib`, `convert_grib_buffer` and
`convert_netcdf` take `allow_nan` and `allow_inf`, which act like the command
line's `--allow-nan` and `--allow-inf`:

| Input | From Python |
|---|---|
| NetCDF with NaN | `tensogram.convert_netcdf(path)`. NaN is restored on decode; `allow_nan` changes nothing. |
| NetCDF with ±Inf | `tensogram.convert_netcdf(path, allow_inf=True)` |
| GRIB with missing points | `tensogram.convert_grib(path)`. NaN is restored on decode. |
| GRIB with NaN coded as a value | `tensogram.convert_grib(path, allow_nan=True)` |
| GRIB with ±Inf values | `tensogram.convert_grib(path, allow_inf=True)` |

`convert_grib_buffer` takes the same arguments as `convert_grib`. In Rust, set
`allow_nan` / `allow_inf` in `ConvertOptions::encode_options`.

With `simple_packing`, the two importers differ too:

- the GRIB importer computes the packing parameters from the finite values, as
  the encoder does, and packs the field;
- the NetCDF importer computes them from all the values. It stores a variable
  with NaN without `simple_packing`, with a warning, and goes on (see
  [Variables that cannot be packed](convert-netcdf.md#variables-that-cannot-be-packed)).

## Decode-side reconstruction

By default every decode path restores the canonical quiet-NaN / ±Inf
bit pattern at every masked position.  Opt out (e.g. to inspect
the on-disk zero-substituted representation) by passing
`restore_non_finite=false`:

```python
# Get the 0.0-substituted payload without the NaN bits.
raw = tensogram.decode(msg, restore_non_finite=False)
# raw.objects[0][1] → [1.0, 0.0, 3.0]
```

The advanced `decode_with_masks` API (every binding) returns both
the zero-substituted payload AND the raw decompressed
per-kind `Vec<bool>` masks, so callers can build custom
missing-value representations without materialising canonical NaN
bytes.

## Lossy reconstruction — read this carefully

The masked encode path **does not preserve** the original NaN
payload bits.  On decode every masked NaN is restored with the
canonical quiet-NaN pattern:

- `f32::NAN` bits = `0x7FC00000`
- `f64::NAN` bits = `0x7FF8000000000000`
- Float16 / bfloat16 use their dtype-native quiet-NaN patterns
- Complex64 / complex128 restore the canonical pattern to **both**
  real and imag components

Signalling NaNs, custom payload bits, and mixed real / imag
kinds for complex dtypes are therefore flattened to the canonical
form through a mask round-trip.  If you need bit-exact NaN
preservation, pre-encode your payload and use
`encode_pre_encoded` to bypass the substitute-and-mask stage
entirely.  See [plans/WIRE_FORMAT.md §6.5.4](https://github.com/ecmwf/tensogram/blob/main/plans/WIRE_FORMAT.md)
for the normative spec.

## Encoding values again

A descriptor that was read from a message carries the `masks` of that
message. When values are encoded, the encoder drops them and writes the
masks of the data it is given, so you can decode, replace the NaN and
encode with the same descriptor. `encode_pre_encoded` is different: its
bytes and masks stay as you give them.

## Mask compression methods

Six methods are available per-kind:

| Method | Best for | Feature |
|---|---|---|
| `roaring` (default) | any mask shape | pure Rust, works on WASM |
| `rle` | highly clustered masks (land / sea, swath gaps) | pure Rust |
| `blosc2` | dense dtype-aligned masks | `blosc2` feature |
| `zstd` | generic good-ratio | `zstd` feature |
| `lz4` | decode-speed priority | `lz4` feature |
| `none` | tiny masks (auto-fallback) | always available |

Small masks (uncompressed bit-packed byte count ≤ 128 by default)
automatically fall back to `none` regardless of the requested
method — compressing a few bytes costs more than it saves.  Set
`small_mask_threshold_bytes = 0` to disable the auto-fallback.

Set per-kind methods via the matching options:

```python
msg = tensogram.encode(
    {}, [(desc, data)],   # desc and data as in the Python example above
    allow_nan=True, allow_inf=True,
    nan_mask_method='rle',
    pos_inf_mask_method='roaring',
    neg_inf_mask_method='roaring',
    small_mask_threshold_bytes=0,
)
```

## Validation

`tensogram validate --full` cross-checks every NaN / ±Inf in the
decoded payload against the frame's mask companion: masked
positions are *expected* and pass; any NaN / Inf at a non-masked
position is reported as `NanDetected` / `InfDetected`
(see [`tensogram validate`](../cli/validate.md)).

Files without a mask companion keep the pre-0.17 semantics — any
non-finite value in the decoded output is an error.

## Migration from pre-0.17

Prior to 0.17 the `reject_nan` / `reject_inf` opt-in flags upgraded
the NaN check to be pipeline-independent.  **These flags are
removed** in 0.17 (breaking change).  Rejection is now always on by
default; opt in to masked substitution with the replacement flags:

| Pre-0.17 | 0.17+ |
|---|---|
| `reject_nan=False` (default, pass-through) | `allow_nan=True` (substitute + mask) |
| `reject_nan=True` (opt-in reject) | default (always reject) |
| `reject_inf=False` / `True` | same split, `allow_inf` |

See [CHANGELOG.md](https://github.com/ecmwf/tensogram/blob/main/CHANGELOG.md) for the full breaking-change
list and upgrade notes.
