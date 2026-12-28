# tensogram-cli

Command-line tool for Tensogram `.tgm` files.

Inspect, validate, manipulate, and convert Tensogram files from the
command line. Subcommands include `info`, `ls`, `dump`, `get`, `set`,
`copy`, `merge`, `split`, `reshuffle`, `validate`, and (feature-gated)
`convert-grib` / `convert-netcdf`.

## Installation

```bash
cargo install tensogram-cli
```

The binary is installed as `tensogram`.

To enable GRIB and NetCDF conversion:

```bash
cargo install tensogram-cli --features grib,netcdf
```

- `netcdf` needs libnetcdf at the OS level.
- `grib` builds its own ecCodes and installs its libraries in
  `lib/tensogram-cli/<version>` beside `bin/`. It needs Rust 1.90, Git, a network, CMake,
  Python 3, a C++17 compiler, libclang and the development files of OpenJPEG
  and libpng.
- `grib-system`, instead of `grib`, uses an installed ecCodes.

The [GRIB guide](https://sites.ecmwf.int/docs/tensogram/main/grib/overview.html)
has the details.

## Usage

```bash
# Inspect a file
tensogram info data.tgm
tensogram ls data.tgm -w "mars.param=2t"
tensogram dump data.tgm -j

# Convert GRIB / NetCDF
tensogram convert-grib forecast.grib -o forecast.tgm
cat forecast.grib | tensogram convert-grib - -o forecast.tgm
tensogram convert-netcdf --cf data.nc -o data.tgm

# Validate
tensogram validate data.tgm --full
```

Global flags such as `--threads`, `--allow-nan`, and `--allow-inf`
apply to every subcommand that encodes data.

## Documentation

- Full documentation: <https://sites.ecmwf.int/docs/tensogram/main/>
- Repository: <https://github.com/ecmwf/tensogram>

## License

Copyright 2026- ECMWF. Licensed under Apache-2.0. See LICENSE.
