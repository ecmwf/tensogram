# GRIB Import

Tensogram provides `tensogram-grib`, a dedicated crate for importing GRIB
(GRIdded Binary) messages into Tensogram format. GRIB is widely used in
operational weather forecasting; this importer lets you bring existing GRIB
data into Tensogram pipelines while preserving the full MARS namespace
metadata. The reverse direction, `tensogram to-grib`, works only for some of
these files (see [Scope](#scope)).

## System Requirement

By default the crate builds ecCodes from source (the Cargo feature `vendored`).
With the feature `system`, and the default features off, it links an installed
ecCodes instead. That library must be 2.46.0 or newer, with MEMFS and with
threads (`-DENABLE_ECCODES_THREADS=ON`, which ecCodes leaves off). The first
conversion asks the library, and refuses one that lacks any of these. The
crate's README says what each way of building needs.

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

A message is refused with `GribError::InvalidData` when it holds another number
of values than its grid has points. It is also refused when its bitmap is shorter
than the grid, marks another number of points than the data section holds values
for, or is a bitmap that the originating centre keeps outside the message.
ecCodes itself reads such a message without an error.

## Missing Points

A missing point is **NaN** in the data object. This holds for a field with a
bitmap, and for complex packing that codes missing values itself
(`missingValueManagementUsed`). A value that the field really holds, `9999`
included, stays a value.

A Tensogram message with such a field is encoded with `allow_nan`: a mask keeps
the positions, and decoding gives NaN back. You do not set the option. A message
without missing points is encoded as without it. See
[NaN / Inf handling](../guide/nan-inf-handling.md).

`simple_packing` cannot pack a field with missing points: the conversion fails
with an error that names NaN. Leave the encoding at `none` for such input.
Compression still applies.

Releases up to 0.25.0 stored `9999` at missing points, and the files they wrote
still hold it.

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
- Only the products below are rebuilt.
- NaN is written as a missing point, in a bitmap. This is also so for a field
  whose packing coded its missing values itself. Infinite values are refused.

| Product | GRIB 2 product definition template |
|---|---|
| Forecast or analysis at one time | 4.0 |
| Ensemble member | 4.1 |
| Ensemble mean, spread and other derived values | 4.2 |
| Probability | 4.5 |
| Accumulation, maximum and other statistics over a time interval | 4.8 |
| The same of probabilities, members and derived values | 4.9, 4.11, 4.12 |

A time interval must have one time range. Other templates, such as percentiles
(4.10) or re-forecasts, are refused.

For GRIB 1, the ECMWF local definition 1 is rebuilt, with the ensemble member.
A message with another local definition is refused.

Some keys that ecCodes derives say less than a message does: a level of 3.5 m
reads as 4, a time has no seconds, and a parameter that ecCodes has no name for
has the `paramId` 0. The import therefore also stores the coded keys, such as
the scale factor and value of a surface, where they are needed (see
[Metadata Mapping](metadata-mapping.md#keys-for-to-grib)).

Each rebuilt message is read back before it is returned. It is refused with
`GribError::InvalidData` when its parameter, product, date, time, step, grid,
level or values are not those of the field it was made from. The values are
compared up to what the packing of the message promises: one step of packed
integers, and the precision of IEEE floats, which stays single or double as in
the source.

**Not every GRIB key is kept.** Keys that the import does not store come from
the ecCodes sample, without an error. The values, and what the checks above
name, do not depend on them.

A file converted by release 0.25.0 or earlier does not hold the keys of the
ensemble and probability products, nor the coded keys: ensemble and probability
fields come back as single forecasts, and a level of 3.5 m as 4 m, without an
error. Convert the GRIB file again.

## See also

- [NetCDF Import](../guide/convert-netcdf.md) — sister importer for
  NetCDF files; shares the `--encoding`/`--bits`/`--filter`/`--compression`
  pipeline flags with `convert-grib`.
- [Vocabularies](../guide/vocabularies.md) — other application vocabularies
  that can coexist with MARS in the same message.
