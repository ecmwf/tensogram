# GRIB Import

Tensogram provides `tensogram-grib`, a dedicated crate for importing GRIB
(GRIdded Binary) messages into Tensogram format. GRIB is widely used in
operational weather forecasting; this importer lets you bring existing GRIB
data into Tensogram pipelines while preserving the full MARS namespace
metadata. The reverse direction, `tensogram to-grib`, works only for some of
these files (see [Scope](#scope)).

## System Requirement

The ecCodes C library must be installed:

```bash
brew install eccodes       # macOS
apt install libeccodes-dev # Debian/Ubuntu
```

## Building

The `tensogram-grib` crate is excluded from the default workspace build to
avoid requiring ecCodes on machines that do not need GRIB import.

```bash
# Build the library
cd rust/tensogram-grib && cargo build

# Build CLI with GRIB support
cargo build -p tensogram-cli --features grib
```

## Conversion Modes

### Merge All (default)

All GRIB messages are combined into a single Tensogram message with N data objects. ALL MARS keys for each GRIB message are placed into the corresponding `base[i]` entry independently — there is no common/varying partitioning in the output.

```bash
tensogram convert-grib forecast.grib -o forecast.tgm
```

### One-to-One (split)

Each GRIB message becomes a separate Tensogram message with one data object. All MARS keys go into `base[0]`.

```bash
tensogram convert-grib forecast.grib -o forecast.tgm --split
```

## Grids and Shapes

Each field becomes one data object of `float64` values, in the order in which
the GRIB message stores them.

| Grid | Shape |
|---|---|
| Rows of one length (`Ni` and `Nj`): `regular_ll`, `regular_gg`, `rotated_ll`, `rotated_gg`, `polar_stereographic`, `lambert` | `[Nj, Ni]` |
| Reduced grids, whose rows differ in length: `reduced_gg` (classic and octahedral), `reduced_ll` | `[number of points]` |
| Grids without rows: `healpix`, `unstructured_grid` | `[number of points]` |
| Spherical harmonics: `sh` | `[number of values]`, the spectral coefficients |
| Values stored column by column (`jPointsAreConsecutive`) or along rows that alternate in direction (`alternativeRowScanning`) | `[number of points]` |

A grid has two dimensions only when ecCodes has both `Ni` and `Nj`. A reduced
grid codes one of them as missing.

The coordinates of the points are not stored. For a reduced Gaussian grid, the
number of points of each row is in `base[i]["grib_repro"]["pl"]`, and in
`base[i]["grib"]["geography"]["pl"]` with `--all-keys`. It takes about 7.5 KB
for each field of an O1280 grid.

Missing points of a field with a bitmap have the value `9999`, the missing
value of ecCodes. They are not NaN.

A message is refused with `GribError::InvalidData` when it holds another number
of values than its grid has points.

## Messages of Several Fields

A GRIB edition 2 message may hold several fields. Each field becomes a data
object of its own, in the order of the message. In split mode each becomes a
Tensogram message of its own.

The path may name a pipe, such as `/dev/stdin`. ecCodes splits fields only when
it reads a file, so the content of a pipe, and of a buffer given to
`convert_grib_buffer`, is first copied into a temporary file.

## Packing and Compression

The importer takes the same `--encoding`/`--bits`/`--filter`/`--compression`
flags as [`convert-netcdf`](../guide/convert-netcdf.md#encoding-pipeline-flags).
To keep fields small, pack them and compress with szip, at the bit count that
your precision needs (any up to 32):

```bash
tensogram convert-grib forecast.grib -o forecast.tgm \
  --encoding simple_packing --bits 12 --compression szip
```

At other bit counts than 8, 16, 24 and 32 the objects are stored with the
encoding `simple_packing_aligned`, which **releases up to 0.24.0 cannot read**.
See [With szip](../encodings/simple-packing.md#with-szip) for sizes.

## Rust API

```rust
use std::path::Path;
use tensogram_grib::{convert_grib_file, ConvertOptions, Grouping};

let options = ConvertOptions {
    grouping: Grouping::MergeAll,
    ..Default::default()
};

let messages = convert_grib_file(Path::new("forecast.grib"), &options)?;
// messages is Vec<Vec<u8>> — each element is a complete Tensogram wire-format message
```

## Data Mapping

| Source (GRIB) | Target (Tensogram) |
|---------------|-------------------|
| Grid values (`values` key) | Data object payload (float64, little-endian) |
| Grid dimensions (Ni, Nj) | `DataObjectDescriptor.shape`, see [Grids and Shapes](#grids-and-shapes) |
| MARS keys (all, per message) | `GlobalMetadata.base[i]["mars"]` (each entry independent) |

## Scope

`tensogram to-grib` (Rust: `tensogram_grib::to_grib`) rebuilds GRIB from a
Tensogram file:

```bash
tensogram to-grib forecast.tgm -o forecast.grib
```

It is much narrower than the import:

- The file must come from `convert-grib`. The export needs the `grib_repro`
  keys that the import stores in each `base[i]` entry.
- Every object must be `float64`.
- Only these grids are rebuilt: `regular_ll`, `regular_gg`, `reduced_gg`
  (classic and octahedral) and `reduced_ll`. Rotated, projected, spectral,
  HEALPix and unstructured grids are refused.
- Values that are not finite are refused. Give a missing point the value
  `9999`, as the import does: a bitmap is written for a field that had one.

Each rebuilt message is read back before it is returned. It is refused with
`GribError::InvalidData` when its parameter, date, time, step, grid, level or
values are not those of the field it was made from. The values are compared up
to what the packing of the message loses.

**Not every GRIB key is kept.** Keys that the import does not store come from
the ecCodes sample, without an error. Among them:

- the ensemble member: an ensemble field comes back as a single forecast,
  without `perturbationNumber` and `numberOfForecastsInEnsemble`;
- `backgroundProcess` and `significanceOfReferenceTime`;
- `hoursAfterDataCutoff` and `minutesAfterDataCutoff`.

Do not use `to-grib` where these keys matter.

## See also

- [NetCDF Import](../guide/convert-netcdf.md) — sister importer for
  NetCDF files; shares the `--encoding`/`--bits`/`--filter`/`--compression`
  pipeline flags with `convert-grib`.
- [Vocabularies](../guide/vocabularies.md) — other application vocabularies
  that can coexist with MARS in the same message.
