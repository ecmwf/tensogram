# GRIB Import

Tensogram provides `tensogram-grib`, a dedicated crate for importing GRIB
(GRIdded Binary) messages into Tensogram format. GRIB is widely used in
operational weather forecasting; this importer lets you bring existing GRIB
data into Tensogram pipelines while preserving the full MARS namespace
metadata. The reverse direction, `tensogram to-grib`, works only for some of
these files (see [Scope](#scope)).

## What a Build Needs

GRIB support uses ECMWF's [ecCodes](https://github.com/ecmwf/eccodes). You do
not install ecCodes: the build compiles its own copy (2.50.2 with the locked
dependencies), with the definitions and samples inside the library. It needs:

- Rust 1.90 or newer (the rest of Tensogram needs 1.88);
- Git and a network, to fetch the sources of ecCodes, ecbuild, eckit and libaec;
- CMake, Python 3, a C++17 compiler and libclang;
- the development files of OpenJPEG and libpng.

```bash
# Debian / Ubuntu
apt install git cmake python3 g++ libclang-dev libopenjp2-7-dev libpng-dev
# macOS
brew install cmake openjpeg libpng
```

The first build takes some minutes. The program and the module that you get
use the OpenJPEG, libpng, zlib and C++ libraries of the system when they run.

The published Python wheels, C libraries and container images have no GRIB
support.

## Command Line

```bash
cargo install tensogram-cli --features grib
# or, from a copy of the repository:
cargo install --path rust/tensogram-cli --features grib
```

The program goes to `~/.cargo/bin`, and the libraries of its ecCodes to
`~/.cargo/lib/tensogram-cli/<version>`. The build folder is not needed afterwards: the
program and these libraries look for libraries beside themselves, in the folder
where they were installed and in the folders of the system, never in the build
folder. An OpenJPEG or libpng outside the system folders is still found where it
was at the build. `tensogram doctor` shows the version of ecCodes in use.

- Each version has a folder of its own, so the build of a new version leaves an
  installed older one working. Folders of versions that you no longer use can be
  deleted.
- To install into another folder, set `CARGO_INSTALL_ROOT` to an absolute
  path. To move an installation, move `bin/tensogram` and `lib/tensogram-cli` together:

  ```bash
  CARGO_INSTALL_ROOT=/opt/tensogram cargo install tensogram-cli --features grib
  ```

- `cargo install --root` is not seen by the build. The libraries then go to
  `~/.cargo/lib/tensogram-cli/<version>`, and the program works as long as that folder
  stays.
- Do not use `cargo install --debug`: such a program needs its build folder.
- A folder in `LD_LIBRARY_PATH` (macOS: `DYLD_LIBRARY_PATH`) that holds another
  `libeccodes` comes before the program's own. An older one stops the program at
  its start with `undefined symbol`, and one without MEMFS is refused at the
  first conversion.

## Python

Build a wheel that holds the libraries, and install it:

```bash
cd python/bindings
pip install "maturin[patchelf]>=1.13"   # patchelf is for Linux
maturin build --release --features grib --auditwheel repair --out dist
pip install dist/tensogram-*.whl
```

The module works without the build folder, and beside the `eccodes` package
from PyPI in the same process, whichever is imported first: each uses its own
library.

`maturin develop --features grib` and `pip install ./python/bindings` leave the
libraries outside the module, under the names that the `eccodes` package uses
too. If `eccodes` is imported first, Tensogram then uses that package's
library. Use them to work on Tensogram, not to install it.

## An Installed ecCodes

For machines without a network, and for sites with their own build, use the
feature `grib-system` **instead of** `grib` (with both, the build stops):

```bash
CMAKE_PREFIX_PATH=/opt/ecmwf cargo install tensogram-cli --features grib-system
```

The installed ecCodes must be 2.46.0 or newer, built with MEMFS and with
threads (`-DENABLE_MEMFS=ON -DENABLE_ECCODES_THREADS=ON`; ecCodes leaves both
off), and CMake must find it and eckit 2.0.7 or newer. The
ecCodes of Debian cannot be used. The
[crate's README](https://github.com/ecmwf/tensogram/blob/main/rust/tensogram-grib/README.md)
has the details.

## Your Own Definitions

Point `ECCODES_DEFINITION_PATH` to a folder that holds **only your additions**,
such as local parameter names. The built-in definitions are still found:

```bash
ECCODES_DEFINITION_PATH=$HOME/my-definitions tensogram convert-grib in.grib2 -o out.tgm
```

Do not point it to the definitions of another ecCodes, as an installation or a
software module may do for you: the conversion fails, and the error names the
variable. Unset it then.

## The Rust Crate

`tensogram-grib` is not a member of the default workspace, so that the other
crates build without the tools above.

```bash
cd rust/tensogram-grib && cargo build
```

## Conversion Modes

### Merge All (default)

All GRIB messages are combined into a single Tensogram message with N data objects. ALL MARS keys for each GRIB message are placed into the corresponding `base[i]` entry independently — there is no common/varying partitioning in the output.

```bash
tensogram convert-grib forecast.grib -o forecast.tgm
```

### One-to-One (split)

Each field becomes a separate Tensogram message with one data object: a GRIB message that holds several fields gives several. All MARS keys go into `base[0]`.

```bash
tensogram convert-grib forecast.grib -o forecast.tgm --split
```

### Standard Input

`-` and `/dev/stdin` read the GRIB messages from a pipe:

```bash
cat forecast.grib | tensogram convert-grib - -o forecast.tgm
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

`simple_packing` computes its parameters from the values that are not missing,
so missing points cost no precision. See
[Missing values and `simple_packing`](../guide/nan-inf-handling.md#missing-values-and-simple_packing).

Releases up to 0.25.0 stored `9999` at missing points, and the files they wrote
still hold it.

## Messages of Several Fields

A GRIB edition 2 message may hold several fields. Each field becomes a data
object of its own, in the order of the message. In split mode each becomes a
Tensogram message of its own.

The input may be a pipe. ecCodes splits fields only when it reads a file, so
the content of a pipe, and of a buffer given to `convert_grib_buffer`, is
first copied into a temporary file.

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
