# NetCDF Import

Tensogram ships `tensogram-netcdf`, a dedicated crate for importing NetCDF
(both Classic and NetCDF-4) files into Tensogram messages. NetCDF is widely
used in climate, ocean, atmospheric, and Earth-observation science, but the
importer treats any NetCDF file the same way — the mapping is structural, not
domain-specific.

The crate is exposed through the CLI as `tensogram convert-netcdf` and through
a thin Rust library API. It can also write NetCDF back from the converted
messages: see [Converting back to NetCDF](#converting-back-to-netcdf).

## System requirement

The NetCDF C library must be installed on your system:

```bash
brew install netcdf            # macOS
apt install libnetcdf-dev      # Debian/Ubuntu
```

The crate transitively pulls in HDF5 (used internally by NetCDF-4 files), so
on Debian-family distros you also want `libhdf5-dev`.

## Building

The `tensogram-netcdf` crate is excluded from the default workspace build to
avoid forcing libnetcdf on every contributor. Build it explicitly:

```bash
# Library
cargo build --manifest-path rust/tensogram-netcdf/Cargo.toml

# CLI with NetCDF support
cargo build -p tensogram-cli --features netcdf
```

The binary then exposes the new subcommand:

```bash
tensogram convert-netcdf --help
```

## Quick example

```bash
# Convert one file
tensogram convert-netcdf input.nc -o output.tgm

# Convert multiple files into a single output
tensogram convert-netcdf jan.nc feb.nc mar.nc -o q1.tgm

# Stream to stdout (useful for piping)
tensogram convert-netcdf input.nc | tensogram info /dev/stdin
```

## Command-line options

| Flag | Default | Description |
|---|---|---|
| `-o`, `--output PATH` | stdout | Where to write the Tensogram file. |
| `--split-by MODE` | `file` | Grouping mode: `file`, `variable`, or `record`. See [Splitting modes](#splitting-modes). |
| `--cf` | off | Extract the CF attribute allow-list into `base[i]["cf"]`. See [CF metadata mapping](../reference/netcdf-cf-mapping.md). |
| `--encoding ENC` | `none` | `none` or `simple_packing`. |
| `--bits N` | auto (16) | Bits per value for `simple_packing` (1–64); any other value is an error. With `--compression szip`: at most 32. |
| `--filter FILTER` | `none` | `none` or `shuffle`. |
| `--compression CODEC` | `none` | `none`, `zstd`, `lz4`, `blosc2`, or `szip`. |
| `--compression-level N` | codec default | Level for `zstd` (1–22) and `blosc2` (0–9). |

The `--encoding`/`--bits`/`--filter`/`--compression`/`--compression-level`
flags are the same set used by `tensogram convert-grib`. Both importers share
a `PipelineArgs` struct so the two commands stay symmetric.

## How variables become objects

Each numeric NetCDF variable in the root group is mapped 1:1 to a Tensogram
data object. The variable's name is stored under `base[i]["name"]`, the dtype
and shape come from the NetCDF type and dimension list, and the raw bytes
become the object payload (always little-endian).

### Dtype matrix

| NetCDF type | Tensogram `Dtype` |
|---|---|
| `byte` | `Int8` |
| `ubyte` | `Uint8` |
| `short` | `Int16` |
| `ushort` | `Uint16` |
| `int` | `Int32` |
| `uint` | `Uint32` |
| `int64` | `Int64` |
| `uint64` | `Uint64` |
| `float` | `Float32` |
| `double` | `Float64` |

`char` and `string` variables, as well as the NetCDF-4 enhanced types
(`compound`, `vlen`, `enum`, `opaque`), are skipped with a warning. They have
no clean tensor representation.

### Scalar variables

A NetCDF scalar (zero dimensions) becomes an object with `ndim = 0`,
`shape = []`, and a single value in the payload.

## Packed data

Variables with `scale_factor` or `add_offset` attributes are *unpacked* during
conversion: the stored values are read, multiplied by the scale, the offset is
added, and the result is stored as `Float64`, whatever the on-disk dtype. The
two attributes may have any numeric type. This matches the convention used by
xarray and most netCDF tooling.

**Exception:** with `--split-by record`, variables that use the unlimited
dimension are **not** unpacked. They keep their on-disk dtype, packed values
and all their attributes.

### Missing points

In an unpacked variable, a missing point becomes `NaN`. A point is missing if
its stored value equals `_FillValue` or one of the values of `missing_value`.

- The two attributes may have any numeric type. `missing_value` may hold
  several values. If a variable has both attributes, both count.
- The comparison is made with the stored values, **before** the scale and the
  offset, in the variable's own type. An attribute value that this type cannot
  hold (such as `100.5` or `356` for a `byte` variable) matches no point.
- Nothing else marks a point as missing. The importer does not use
  `valid_min`, `valid_max` or `valid_range` for this, nor the NetCDF default
  fill value of a variable without `_FillValue`: points never written are
  scaled like data. With `simple_packing`, such a variable is
  [not packed](#variables-that-cannot-be-packed).

### `_Unsigned`

The classic NetCDF formats have no unsigned types. A `byte`, `short`, `int` or
`int64` variable with `_Unsigned = "true"` holds unsigned values.

- When such a variable is unpacked, its values are read as unsigned before the
  scale and the offset. So are `_FillValue` and `missing_value`: for a `byte`
  variable, both `-1` and `255` stand for the largest value.
- When it is not unpacked, it is stored as it is in the file: with the
  **signed** dtype and the `_Unsigned` attribute. `to-netcdf` then gives back
  the variable as it was. If you read the tensor yourself, apply the attribute:
  the byte `-56` stands for `200`.

### Attributes that cannot be used

A variable with `scale_factor` or `add_offset` is **not** unpacked if one of
these holds:

- `scale_factor`, `add_offset`, `_FillValue` or `missing_value` is text, or
  cannot be read;
- `scale_factor` or `add_offset` is not a single finite number.

The importer then stores the values as they are in the file, with the on-disk
dtype and **all** attributes it can read, and prints a warning that names the
variable and the attribute. An attribute that the NetCDF library cannot read,
such as one of an `enum` type, is left out, with a warning of its own. Such a
variable is never packed, whatever its type, and also not in the records of a
record split.

The same attributes `_FillValue` and `missing_value` are checked on variables
**without** scale and offset: if one is text or cannot be read, the missing
points cannot be found, so the variable is
[not packed](#variables-that-cannot-be-packed).

```
warning: in.nc: variable 't' is not unpacked: its attribute 'scale_factor' is text. Its values are stored as they are in the file, with all its attributes
```

### Attributes of an unpacked variable

The attributes that describe the packed form are **removed** from
`base[i]["netcdf"]`, because they do not apply to the unpacked values:
`scale_factor`, `add_offset`, `_FillValue`, `missing_value`, `_Unsigned`,
`valid_min`, `valid_max` and `valid_range`. With `--cf`, the last three are also
left out of the `cf` map, with a warning: they are limits of the packed values.

### Variables that are not unpacked

A variable without `scale_factor` and `add_offset` is stored as it is. Its
fill values are **not** turned into `NaN`: they stay ordinary numbers, and the
`_FillValue` / `missing_value` attributes are kept so that you can find them.

## NaN and Inf

**NaN** is accepted, with or without `--encoding simple_packing`, so
`--allow-nan` is not needed: NaN positions are stored in a bitmask and restored
on decode.

**±Inf stops the conversion with an error**, with or without
`simple_packing`, unless you pass `--allow-inf` (`allow_inf=True` in Python).
With it, the positions are stored in a bitmask too.

A variable that holds NaN or ±Inf is
[not packed](#variables-that-cannot-be-packed). See
[NaN / Inf Handling](nan-inf-handling.md).

## Time coordinates

Time coordinate variables are stored as numeric values (typically `Float64`)
exactly as they appear in the file — Tensogram does not convert them to
calendar dates. The CF `units` string (`"days since 1970-01-01"`) and
`calendar` (`"gregorian"`, `"noleap"`, etc.) are preserved under
`base[i]["netcdf"]` so a consumer can decode them on demand.

## NetCDF-4 groups

Tensogram extracts only the **root group** of a NetCDF-4 file. If sub-groups
are detected the importer prints a warning to stderr and continues with the
root variables. Sub-group support is intentionally out of scope for this
release — most operational datasets keep their data variables at the root
anyway.

## Splitting modes

The `--split-by` flag controls how variables are grouped into Tensogram
messages.

### `--split-by=file` (default)

All variables from one input file are bundled into a single Tensogram
message containing N data objects. This is the most compact representation
and is the right choice when you want to keep a NetCDF file as a single
logical unit.

```bash
tensogram convert-netcdf forecast.nc -o forecast.tgm
# 1 message with N objects
```

### `--split-by=variable`

Each variable becomes its own one-object Tensogram message. Useful when
downstream consumers want to fetch individual variables without decoding the
whole file.

```bash
tensogram convert-netcdf forecast.nc -o forecast.tgm --split-by variable
# N messages with 1 object each
```

### `--split-by=record`

Splits along the unlimited (record) dimension. Each step along the unlimited
dimension produces a separate message. The unlimited dimension is detected
automatically; passing this mode against a file without one is a hard error
(`NoUnlimitedDimension`).

Variables that don't depend on the unlimited dimension (e.g. a static `mask`
variable) are still included in *every* output message — that way each
record is fully self-describing.

```bash
tensogram convert-netcdf timeseries.nc -o timeseries.tgm --split-by record
# 1 message per record
```

## Encoding pipeline flags

The pipeline flags are applied per data object before encoding into the
wire format. They use the same names and semantics as `convert-grib`:

| Stage | Flag | Notes |
|---|---|---|
| Encoding | `--encoding simple_packing --bits N` | Lossy quantization of float32 and float64 **data** variables. See [Which variables are packed](#which-variables-are-packed). |
| Filter | `--filter shuffle` | Byte-shuffle filter, sets `shuffle_element_size` to the post-encoding byte width. |
| Compression | `--compression zstd --compression-level 3` | `zstd_level` defaults to 3. |
| Compression | `--compression lz4` | No params. |
| Compression | `--compression blosc2 --compression-level 9` | Uses `blosc2_codec=lz4` by default. |
| Compression | `--compression szip` | Sets `szip_rsi=128`, `szip_block_size=16`, `szip_flags=8`. With `--encoding simple_packing`, up to 32 bits: see [`szip` and bit counts](#szip-and-bit-counts) and [`szip` and 8-byte variables](#szip-and-8-byte-variables). |

The filter and the compression apply to every variable.

With `simple_packing`, the settings are checked before the variables. A number
of bits outside 1 to 64, or settings that the encoder refuses (such as `szip`
with 40 bits), are an error even if no variable would be packed.

### `szip` and bit counts

`--compression szip` works with `--encoding simple_packing` at every bit count
up to 32:

```bash
tensogram convert-netcdf --encoding simple_packing --bits 12 \
  --compression szip forecast.nc -o forecast.tgm
```

At 8, 16, 24 and 32 bits the packed variables keep the encoding
`simple_packing`. At other bit counts they are stored as
`simple_packing_aligned`, which **releases up to 0.24.0 cannot read**. See
[With szip](../encodings/simple-packing.md#with-szip) for sizes and details.
With `--filter shuffle`, only 8, 16, 24 or 32 bits are accepted: any other bit
count is refused and nothing is written.

### Which variables are packed

| Variable | With `--encoding simple_packing` |
|---|---|
| Data variable of type `float` or `double`, or one that is unpacked from `scale_factor` / `add_offset` | Packed. A `float` variable decodes as `Float32`. |
| The same, if it [cannot be packed](#variables-that-cannot-be-packed) | Stored unpacked, with one warning per variable per file. |
| Any other data variable (integers) | Stored unpacked, with one warning per variable per file. |
| Coordinate variable | Not packed, without a warning. |

A variable that is not packed comes out exactly as in a conversion without
`simple_packing`: the same values, fill values and attributes.

A variable is a **coordinate** if one of these holds:

- it has one dimension, with the same name as the variable (`lat(lat)`);
- another variable names it in its `coordinates` or `bounds` attribute, such
  as a two-dimensional `lat(y, x)`;
- it has one dimension or none, and one of these:
  - an `axis` attribute;
  - `units` of CF latitude or longitude (`degrees_north`, `degrees_east` and
    their variants) or of time (`... since ...`);
  - a `formula_terms` attribute names it, such as the coefficients `a`, `b`,
    `ap` and `p0` of a hybrid level.

Everything else is data, even if it looks like a coordinate:

- a variable that shares its name with a dimension but has more dimensions;
- a variable with only a `standard_name`, such as `air_pressure`;
- a variable in plain `degrees`, such as a wind direction;
- a variable named in `formula_terms` that has two or more dimensions, such as
  the surface pressure `ps(time, y, x)`.

With `--split-by record`, a variable of the records that is packed in the file
with integers is not unpacked, so it is not packed either.

### Variables that cannot be packed

A `float` or `double` data variable, unpacked ones included, is **stored
unpacked** if one of these holds:

- it contains NaN, for example at the missing points of an unpacked variable;
- it contains ±Inf and you passed `--allow-inf` (without it, the conversion
  stops);
- it is not unpacked, and it contains a value equal to its `_FillValue` or to
  one of its `missing_value`s, compared in its own type;
- it has no `_FillValue`, and it contains the NetCDF default fill value of its
  on-disk type, which marks points that were never written (see below);
- one of its [attributes cannot be used](#attributes-that-cannot-be-used),
  such as a `missing_value` that is text;
- `simple_packing` cannot hold its values with the bits asked for: the range is
  too wide or too narrow for any scale factor, or rounding would lift the
  largest value out of the `float` or `double` range.

`simple_packing` has no value for NaN or Inf. It would also change a fill value
that is kept as a number, and a large one such as `1e20` would destroy the
precision of all other values. Only values that are there count: a variable
with a `_FillValue` attribute but no missing points is packed.

The default fill value is looked for in the values **as they are in the file**,
before any scale and offset:

| On-disk type | Default fill value |
|---|---|
| `byte` / `ubyte` | `-127` / `255` |
| `short` / `ushort` | `-32767` / `65535` |
| `int` / `uint` | `-2147483647` / `4294967295` |
| `int64` / `uint64` | `-9223372036854775806` / `18446744073709551614` |
| `float`, `double` | `9.96921e36` |

A `byte` or `ubyte` has few values, so `-127` or `255` can well be real data,
and the same can happen with the other types. Nothing is lost then: the
variable is stored without `simple_packing`, and the file is only larger. Give
the variable a `_FillValue` that it does not use if you want it packed.

For an unpacked variable, such points keep their scaled values: they are not
turned into NaN. A variable written in no-fill mode is treated the same way:
its unwritten points hold arbitrary values, so only a default fill value that
is really there counts.

The conversion goes on, and the warning gives the reason:

```
warning: in.nc: variable 'sst' is stored unpacked: it holds 1e20, its _FillValue
```

With `--split-by record`, the importer decides record by record: only the
records concerned are stored unpacked.

### `szip` and 8-byte variables

`szip` takes samples of at most 32 bits, in whole bytes. If you ask for `--compression szip`
without a filter, the importer uses the `shuffle` filter for every `double`,
`int64` or `uint64` variable that is not packed, such as a time coordinate.
`shuffle` is lossless. There is no warning; the object's `filter` says
`shuffle`.

```bash
# Pack temperature to 24-bit + zstd
tensogram convert-netcdf --encoding simple_packing --bits 24 \
  --compression zstd --compression-level 3 \
  era5_t2m.nc -o era5_t2m.tgm

# Shuffle + szip on a multi-variable file
tensogram convert-netcdf --filter shuffle --compression szip \
  forecast.nc -o forecast.tgm
```

## CF metadata mapping

NetCDF attributes are always extracted into a `netcdf` sub-map under each
base entry:

```text
base[0]:
  name: "temperature"
  netcdf:
    units: "K"
    long_name: "Air Temperature"
    standard_name: "air_temperature"
    _global:
      Conventions: "CF-1.10"
      title: "..."
      institution: "..."
```

A packed variable loses its packing attributes when it is unpacked (see
[Attributes of an unpacked variable](#attributes-of-an-unpacked-variable)).

When `--cf` is set, an additional `cf` sub-map is added containing only the
[16 CF allow-list attributes](../reference/netcdf-cf-mapping.md). This duplicate
copy makes CF-aware tooling cheaper because it can ignore the verbose
`netcdf` map and rely on a stable, standardised key set.

## Converting back to NetCDF

```bash
tensogram to-netcdf forecast.tgm -o forecast.nc
```

The input must be a `.tgm` file made by `convert-netcdf`. The only option of
its own is `-o` / `--output PATH`, and it is required. The same is available
from Python as `tensogram.to_netcdf(messages, path)`, where `messages` is a
list of `bytes`, and from Rust as `tensogram_netcdf::to_netcdf` and
`to_netcdf_messages`.

- All messages go into **one** NetCDF-4 file. Both `--split-by file` and
  `--split-by variable` output works. `--split-by record` output is not
  supported: the writer does not join records.
- Dimensions, variables, data, and variable and global attributes are
  restored. NaN values come back from the bitmask.
- Unpacked variables are written as `f64`, without packing attributes.
- Not restored: the NetCDF classic format, chunking and compression, CF
  packing, and anything the import skipped (sub-groups, `char`, `string` and
  user-defined types).
- The file is written to a temporary file and renamed, so a failure does not
  leave a partial file.

## Limitations

- **No exact round trip.** See [Converting back to NetCDF](#converting-back-to-netcdf).
- **No string or char variables.** They are skipped with a warning.
- **No NetCDF-4 enhanced types** (`compound`, `vlen`, `enum`, `opaque`).
- **Root group only.** Sub-groups are skipped with a warning.
- **`simple_packing` packs float data only.** See
  [Which variables are packed](#which-variables-are-packed).

The importer is also available from Python via
[`tensogram.convert_netcdf()`](python-api.md#convert_netcdfpath-options---listbytes)
when the wheel is built with the `netcdf` feature.

## Library API

If you'd rather call the importer directly from Rust:

```rust
use std::path::Path;
use tensogram_netcdf::{convert_netcdf_file, ConvertOptions, DataPipeline, SplitBy};

let options = ConvertOptions {
    split_by: SplitBy::Variable,
    cf: true,
    pipeline: DataPipeline {
        encoding: "simple_packing".to_string(),
        bits: Some(24),
        compression: "zstd".to_string(),
        compression_level: Some(3),
        ..Default::default()
    },
    ..Default::default()
};

let messages = convert_netcdf_file(Path::new("forecast.nc"), &options)?;
// messages: Vec<Vec<u8>> — each element is a complete wire-format message
```

**Note:** `DataPipeline` is defined in `tensogram::pipeline` and
re-exported from both `tensogram_netcdf` and `tensogram_grib`. The
underlying `apply_pipeline` helper is the same for both importers,
guaranteeing that `convert-grib` and `convert-netcdf` produce
byte-identical descriptor fields for equivalent flag combinations.

## See also

- [GRIB Import](../grib/overview.md) — sister importer with the same
  pipeline-flag semantics.
- [Simple Packing](../encodings/simple-packing.md), [Shuffle](../encodings/shuffle.md), [Compression](../encodings/compression.md) — the encoding stages applied to each object.
- [CF Metadata Mapping](../reference/netcdf-cf-mapping.md) — full table of the
  16 attributes lifted by `--cf`.
