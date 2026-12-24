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
| Grid dimensions (Ni, Nj) | `DataObjectDescriptor.shape` as `[Nj, Ni]` |
| Reduced Gaussian grids (Ni=0) | Shape `[numberOfPoints]` (1D) |
| MARS keys (all, per message) | `GlobalMetadata.base[i]["mars"]` (each entry independent) |

## Scope

`tensogram to-grib` (Rust: `tensogram_grib::to_grib`) rebuilds GRIB from a
Tensogram file:

```bash
tensogram to-grib forecast.tgm -o forecast.grib
```

It is much narrower than the import, because Tensogram's N-tensor data model is
a superset of GRIB's 2-D-field model:

- The file must come from `convert-grib`. The export needs the `grib_repro`
  keys that the import stores in each `base[i]` entry.
- Every object must be `float64`.
- Only `regular_ll` grids with `grid_simple`, `grid_ieee` or `grid_ccsds`
  packing are covered.

## See also

- [NetCDF Import](../guide/convert-netcdf.md) — sister importer for
  NetCDF files; shares the `--encoding`/`--bits`/`--filter`/`--compression`
  pipeline flags with `convert-grib`.
- [Vocabularies](../guide/vocabularies.md) — other application vocabularies
  that can coexist with MARS in the same message.
