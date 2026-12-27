# Simple Packing

Simple packing is a **lossy quantisation** technique derived from GRIB's
simple-packing method. It quantises a range of floating-point values into
N-bit integers, dramatically reducing payload size at the cost of precision.

A 16-bit simple_packing payload is 4× smaller than the equivalent float64 and
2× smaller than float32, with precision loss typically below instrument noise
for most bounded-range scientific measurements (temperatures, voltages,
pressures, intensity counts).

It takes `float32` and `float64` objects, and each decodes to its own type. See
[float32 data](#float32-data).

## Quick start — auto-compute

The encoder computes `sp_reference_value` and `sp_binary_scale_factor`
for you — you only need to choose `sp_bits_per_value` (the knob), and
optionally `sp_decimal_scale_factor` (defaults to `0`).

```python
import tensogram
import numpy as np

temps = np.random.randn(200, 200, 50, 10).astype(np.float64) + 273.15
desc = {
    "type": "ntensor",
    "shape": [200, 200, 50, 10],
    "dtype": "float64",
    "encoding": "simple_packing",
    "sp_bits_per_value": 16,
    "compression": "zstd",
}
buf = tensogram.encode({"parameter": "temperature", "unit": "K"},
                       [(desc, temps)])
```

That's it — no explicit `compute_packing_params` call, no four-key
spread into the descriptor.  The four canonical keys are stamped into
the wire format automatically so the file remains fully
self-describing.

The same ergonomic form works from every language binding:

```rust
// Rust — only the auto-compute knob in `params`; the encoder fills in
// the rest at encode time.
use std::collections::BTreeMap;
use ciborium::Value;

let mut params = BTreeMap::new();
params.insert("sp_bits_per_value".into(), Value::Integer(16i64.into()));

let desc = DataObjectDescriptor {
    obj_type: "ntensor".into(),
    ndim: shape.len() as u64,
    shape: shape.clone(),
    strides: c_strides(&shape),
    dtype: Dtype::Float64,
    byte_order: ByteOrder::native(),
    encoding: "simple_packing".into(),
    filter: "none".into(),
    compression: "none".into(),
    params,
    masks: None,
};
```

```typescript
// TypeScript
const desc = {
    type: "ntensor", shape: [N], dtype: "float64",
    encoding: "simple_packing", sp_bits_per_value: 16,
};
await encode(meta, [{ descriptor: desc, data }]);
```

### When to use the explicit form

The explicit 4-key form (with `sp_reference_value` and
`sp_binary_scale_factor` supplied by the caller) remains supported
and wins over auto-compute on a per-object basis.  Use it when you
need:

* the same `sp_reference_value` pinned across a time-series so
  downstream delta-encoding works on the packed integers;
* control over `sp_binary_scale_factor` when the data distribution is
  known a priori (avoids a min/max scan over huge buffers);
* repeatable encodes against a shared set of params computed once
  via [`compute_packing_params`](#compute_params).

When both explicit and auto-compute keys are present on the
descriptor, **the explicit values win** — the encoder does not
recompute them.

## float32 data

Set `dtype` to `float32` and pass `float32` values. Nothing else changes:

```python
import numpy as np
import tensogram

temps = (273.15 + np.random.randn(1000)).astype(np.float32)
desc = {"type": "ntensor", "shape": [1000], "dtype": "float32",
        "encoding": "simple_packing", "sp_bits_per_value": 16}
[(_, decoded)] = tensogram.decode(tensogram.encode({}, [(desc, temps)])).objects
assert decoded.dtype == np.float32
```

- Each value is widened to float64, which is exact, and packed as usual. The
  packed integers and the four `sp_*` parameters are those of the same values
  given as `float64`.
- Decoding computes each value in float64 and rounds it to the nearest
  float32. The error is at most half a packing step plus that rounding.
- `dtype` stays `float32` in the descriptor, so shapes, strides, ranges and
  sizes count 4 bytes per element.
- A float32 value has 24 significant bits, so more than 24 bits per value
  rarely help.
- No infinity is ever produced. Near the largest float32 value, rounding to the
  packing grid can lift a value out of the float32 range (`[0, f32::MAX]` with
  1 bit would give 2^128). The encoder then fails; use more bits or `float64`.
  An `sp_reference_value` above the float32 range is refused too.
- Releases up to 0.24.0 cannot read packed `float32` objects: they refuse them
  with "simple_packing only supports float64 dtype".

Every binding computes the parameters from float32 values without a copy in
float64 first: `compute_params_f32` (Rust), `compute_packing_params` (Python),
`simplePackingComputeParams` (TypeScript),
`tgm_simple_packing_compute_params_f32` (C), `compute_simple_packing_params`
(C++) and `tensogram_simple_packing_compute_params` (Fortran).

Other dtypes (`float16`, `bfloat16`, integers, complex) are refused.

## How It Works

Given a set of values `V[i]`, in float64:

1. Find the minimum value `R` (the **reference value**).
2. Scale all values relative to R: `Y[i] = (V[i] - R) × 10^D × 2^-E`
3. Round Y[i] to the nearest integer and pack it into `B` bits (MSB first).

The parameters `D` (decimal scale factor), `E` (binary scale factor), and `B` (bits per value) are chosen automatically by `compute_params()`.

```mermaid
flowchart TD
    A["Input: V = [250.0, 251.3, 252.7]"]
    B["Find reference value
    R = min(V) = 250.0"]
    C["Scale relative to R
    [0, 1.3, 2.7] × 10^D × 2^−E"]
    D["Round to integers
    [0, 17369, 36044]"]
    E["Pack as 16-bit MSB
    00 00 43 99 8C 8C"]

    A --> B --> C --> D --> E

    style A fill:#388e3c,stroke:#2e7d32,color:#fff
    style E fill:#1565c0,stroke:#0d47a1,color:#fff
```

## Limitations and Edge Cases

### NaN and ±Infinity are Rejected

`compute_params()` and `encode()` return an error if the data
contains any NaN or ±Infinity values. Simple packing has no
representation for non-finite numbers (unlike IEEE 754 floats), and
feeding `Inf` through the range / scale-factor derivation would
produce an `i32::MAX`-saturated `sp_binary_scale_factor` that silently
decodes to `NaN` everywhere. Both are errors at the codec entry:

- NaN → `PackingError::NanValue(index)`
- +Inf / -Inf → `PackingError::InfiniteValue(index)`

Remove or replace non-finite values before encoding.  If you want
to preserve them, opt in to the NaN / Inf bitmask companion via
`allow_nan=true` / `allow_inf=true` — see
[NaN / Inf Handling](../guide/nan-inf-handling.md) for the full
semantics.  With `encoding="none"` nothing else is needed.  With
simple packing, give the parameters yourself, computed with `0.0` in
the place of the non-finite values: parameters that the encoder
computes refuse them, even with these options.

```rust
// Both rejected:
let with_nan = vec![1.0_f64, 2.0, f64::NAN, 4.0];
let with_inf = vec![1.0_f64, 2.0, f64::INFINITY, 4.0];
assert!(compute_params(&with_nan, 16, 0).is_err());
assert!(compute_params(&with_inf, 16, 0).is_err());
```

### Limits of the parameters

Encoding and decoding refuse parameters that no value could be packed or read
with:

- `sp_bits_per_value` above 64;
- an `sp_reference_value` that is `NaN` or infinite.

With packed bits (`sp_bits_per_value` above 0), also:

- `sp_binary_scale_factor` outside -1023 to 1023;
- `sp_decimal_scale_factor` outside -308 to 308;
- a step `2^E × 10^-D`, or its inverse, that is not a finite number above zero.

A constant field (0 bits) uses no scale factor, so any are accepted.
`compute_params` returns an error when no accepted scale factor fits the data,
and the decoder returns an error, never infinity or `NaN`, for damaged
parameters. The limits are exported from `tensogram_encodings::simple_packing`
as `MAX_REASONABLE_BINARY_SCALE` and `MAX_REASONABLE_DECIMAL_SCALE`, and
`validate_params` checks them without the data. Failures of the codec are
`PackingError::InvalidParams { field, reason }`, naming the field.

### Constant Fields

If all values are identical (range = 0), `compute_params()` succeeds and stores everything in the reference value. All packed integers are 0. Decoding reconstructs the constant correctly.

### bits_per_value Range

Valid range: **0 to 64**. More than 64 bits is rejected. Zero bits is accepted — `compute_params` stores the first value as the reference value (not the minimum) and `encode` produces an empty byte buffer. Decode reconstructs the reference value for every element, so this is only lossless for constant fields. Typical range for scientific floating-point data is 8–24 bits.

| bits_per_value | Packed values | Precision |
|---|---|---|
| 8 | 256 levels | Coarse (rough categories) |
| 16 | 65,536 levels | Good for temperature, wind |
| 24 | 16,777,216 levels | As fine as float32 can hold |
| 32 | ~4 billion levels | Finer than float32; useful for float64 data only |

### With szip

`szip` compresses packed smooth fields well, and takes every bit count up to 32,
so choose the bit count that your precision needs. The bit count is all you have
to give: the szip settings have
[defaults](compression.md#default-settings). For 100,000 values of a
smooth field (`szip_rsi` 128, `szip_block_size` 16), in bytes:

| bits_per_value | Packed | Packed, then szip |
|---|---|---|
| 8 | 100,000 | 16,009 |
| 12 | 150,000 | 52,593 |
| 16 | 200,000 | 102,374 |

Noisy fields gain much less: measure on your own data.

szip reads every value from a whole number of bytes. At 8, 16, 24 and 32 bits
the packed values fill their bytes. At any other bit count from 1 to 32 each
value is stored in 1 to 4 bytes of its own, under the encoding name
**`simple_packing_aligned`**. The values are those of the same packing without
compression.

- You ask for `simple_packing`. The encoders and the GRIB and NetCDF importers
  write the name.
- You meet the name as the `encoding` of a decoded object's descriptor (also in
  `tensogram dump`), and in the `_tensogram_encoding` attribute of a zarr array.
- With `encode_pre_encoded`, give the name that fits the bytes you bring.
- It needs `compression: szip` and `filter: none`.

**Releases up to 0.24.0 cannot read these objects**: they refuse the name as an
unknown encoding.

szip takes at most 32 bits. For more, use `zstd`, `lz4` or `blosc2`.

## API

### compute_params

```rust
pub fn compute_params(
    values: &[f64],
    bits_per_value: u32,
    decimal_scale_factor: i32,
) -> Result<SimplePackingParams, PackingError>
```

Computes the optimal packing parameters for the given data. Call this once before encoding. `compute_params_f32` takes `&[f32]` and gives the parameters of the same values as float64; `compute_params_with_threads` and `compute_params_f32_with_threads` scan on several threads.

```rust
let values: Vec<f64> = (0..1000).map(|i| 250.0 + i as f64 * 0.01).collect();
let params = compute_params(&values, 16, 0)?;

println!("reference_value: {}", params.reference_value);
println!("binary_scale_factor: {}", params.binary_scale_factor);
println!("bits_per_value: {}", params.bits_per_value);
```

### encode

```rust
pub fn encode(
    values: &[f64],
    params: &SimplePackingParams,
) -> Result<Vec<u8>, PackingError>
```

Encodes f64 values to a packed byte buffer using the given parameters.

`encode` and `decode` here are the codec itself, which works on f64 values. To
pack a float32 object, use `tensogram::encode` with a `float32` descriptor.

### decode

```rust
pub fn decode(
    packed: &[u8],
    num_values: usize,
    params: &SimplePackingParams,
) -> Result<Vec<f64>, PackingError>
```

Decodes a packed buffer back to f64 values. The `num_values` parameter is required because the byte length alone is not enough to determine the element count (bits per value may not divide evenly into bytes).

## Precision Example

Consider a bounded-range scalar field spanning 90 units (e.g. a temperature
field 220–310 K, a pressure field 950–1040 hPa, or any analogous bounded
scientific quantity):

| bits_per_value | Step size | Max error |
|---|---|---|
| 8 | 0.353 units | ±0.18 units |
| 12 | 0.022 units | ±0.011 units |
| 16 | 0.00137 units | ±0.00069 units |

At 16 bits, the error is smaller than most practical sensor precisions. The
same analysis applies to any physical quantity with a bounded dynamic range.

## Full Integration Example

```rust
use tensogram::{encode, decode, GlobalMetadata, DataObjectDescriptor,
                     ByteOrder, Dtype, EncodeOptions, DecodeOptions};
use tensogram_encodings::simple_packing;
use ciborium::Value;
use std::collections::BTreeMap;

// Source data: 1000 temperature values
let values: Vec<f64> = (0..1000).map(|i| 273.0 + i as f64 * 0.05).collect();
let raw: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();

// Compute packing parameters
let params = simple_packing::compute_params(&values, 16, 0).unwrap();

// Build descriptor with packing params
let mut p = BTreeMap::new();
p.insert("sp_reference_value".into(), Value::Float(params.reference_value));
p.insert("sp_binary_scale_factor".into(),
    Value::Integer((params.binary_scale_factor as i64).into()));
p.insert("sp_decimal_scale_factor".into(),
    Value::Integer((params.decimal_scale_factor as i64).into()));
p.insert("sp_bits_per_value".into(),
    Value::Integer((params.bits_per_value as i64).into()));

let desc = DataObjectDescriptor {
    obj_type: "ntensor".into(),
    ndim: 1,
    shape: vec![1000],
    strides: vec![1],
    dtype: Dtype::Float64,
    byte_order: ByteOrder::Big,
    encoding: "simple_packing".into(),
    filter: "none".into(),
    compression: "none".into(),
    masks: None,
    params: p,
};

let global = GlobalMetadata::default();

let msg = encode(&global, &[(&desc, &raw)], &EncodeOptions::default()).unwrap();
println!("Packed size: {} bytes (was {} bytes)", msg.len(), raw.len());

let (_, objects) = decode(&msg, &DecodeOptions::default()).unwrap();
let decoded: Vec<f64> = objects[0].1.chunks_exact(8)
    .map(|c| f64::from_ne_bytes(c.try_into().unwrap()))
    .collect();

// Check precision
for (orig, dec) in values.iter().zip(decoded.iter()) {
    assert!((orig - dec).abs() < 0.001);
}
```
