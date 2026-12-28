# tensogram-grib

GRIB support for Tensogram, built on ecCodes.

Imports GRIB files into Tensogram messages while preserving MARS-namespace
metadata. The way back, `to_grib`, rebuilds the GRIB messages of common grids and
products, and refuses the others. GRIB is widely used in operational weather
forecasting; this crate lets you bring existing GRIB data into Tensogram
pipelines.

## Requirements

Rust 1.90 or newer, and ECMWF's ecCodes C library. A Cargo feature says where
the library comes from.

### `vendored` (default): ecCodes is built for you

The build takes the sources of ecCodes, ecbuild, eckit and libaec from GitHub
and gitlab.dkrz.de, so it needs a network. It takes some minutes. The result is
a set of shared libraries with the definitions and samples inside them
(`memfs`).

The build needs:

- Git, CMake, Python 3, a C++17 compiler and libclang;
- the development files of OpenJPEG (`libopenjp2-7-dev`, `openjpeg2-devel`,
  Homebrew `openjpeg`) for JPEG 2000 packing;
- the development files of libpng (`libpng-dev`, `libpng-devel`, Homebrew
  `libpng`) for PNG packing.

The build stops when JPEG 2000 or PNG is missing. After you install the
package, run `cargo clean -p eccodes-sys` and build again.

`cargo run` and `cargo test` find the shared libraries by themselves. A program
that you start without Cargo needs them on the loader's path. A program that
you install needs a `build.rs` that keeps them: see
`bindman_utils::install_runtime_libs`, with `eccodes-sys` as a direct
dependency. In a release build that function also writes the paths of the build
folder into the program. The command line program does not: see its
[`build.rs`](https://github.com/ecmwf/tensogram/blob/main/rust/tensogram-cli/build.rs).

### `system`: use an installed ecCodes

For machines without a network, and for sites with their own build:

```toml
tensogram-grib = { version = "0.26", default-features = false, features = ["system"] }
```

The installed library must be:

- ecCodes 2.46.0 or newer;
- built with MEMFS (`-DENABLE_MEMFS=ON`);
- built with threads (`-DENABLE_ECCODES_THREADS=ON`, which ecCodes leaves off,
  or `-DENABLE_ECCODES_OMP_THREADS=ON`);
- found by CMake, and eckit 2.0.7 or newer must be found by CMake too.

The build of `eccodes-sys` fails with "Allowlisted symbols missing" on an older
ecCodes, and a program that was built against a newer one does not start with
it: the loader reports an undefined symbol. The ecCodes package of Debian cannot
be used. It has no MEMFS, and `eccodes-sys` does not find its headers.

Set `CMAKE_PREFIX_PATH` when ecCodes or eckit are not in a standard place. JPEG
2000, PNG and CCSDS packing work when the installed ecCodes was built with them.

`vendored` and `system` cannot both be on. The build then stops with
"Features `system` and `vendored` are mutually exclusive". Cargo joins the
features that all users of a crate ask for, so each of them must switch the
default features off.

### The check at the first use

The first conversion asks the library in use for its version, for MEMFS and for
threads. When it is too old or lacks one of them, every call returns
`GribError::UnsuitableLibrary`, with a text that says what to do.

## Usage

```rust,ignore
use std::path::Path;
use tensogram_grib::{convert_grib_file, ConvertOptions};

let messages = convert_grib_file(
    Path::new("forecast.grib"),
    &ConvertOptions::default(),
)?;
// messages: Vec<Vec<u8>> — each element is a complete Tensogram wire-format message.
```

A GRIB message of several fields gives one object per field. A path may name a
pipe, such as `/dev/stdin`. The content of a pipe or of a buffer is copied into
a temporary file first, because ecCodes splits fields only in a file.

## Installation

```bash
cargo add tensogram-grib
```

## CLI

```bash
cargo install tensogram-cli --features grib          # its own ecCodes
cargo install tensogram-cli --features grib-system   # an installed one
tensogram convert-grib forecast.grib -o forecast.tgm
```

## Your own definitions

`ECCODES_DEFINITION_PATH` may point to a folder of your own additions: the
built-in definitions are still found. The definitions of another ecCodes make
the calls fail, with an error that names the variable.

## Documentation

- Full documentation: <https://sites.ecmwf.int/docs/tensogram/main/>
- Repository: <https://github.com/ecmwf/tensogram>

## License

Copyright 2026- ECMWF. Licensed under Apache-2.0. See LICENSE.
