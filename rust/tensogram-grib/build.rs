// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! Stops a vendored build whose ecCodes cannot read JPEG 2000 or PNG packing.
//!
//! The vendored build takes OpenJPEG (or JasPer) and libpng from the machine
//! that builds. When their development files are missing, ecCodes is built
//! without them and without an error.

use std::path::PathBuf;

/// The macro of `eccodes_config.h`, the packing it stands for, and what to
/// install for it.
const REQUIRED: &[(&str, &str, &str)] = &[
    (
        "HAVE_JPEG",
        "JPEG 2000",
        "OpenJPEG (Debian: libopenjp2-7-dev, Fedora: openjpeg2-devel, Homebrew: openjpeg)",
    ),
    (
        "HAVE_LIBPNG",
        "PNG",
        "libpng (Debian: libpng-dev, Fedora: libpng-devel, Homebrew: libpng)",
    ),
];

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    // An installed ecCodes is taken as it is. docs.rs builds no C library.
    if std::env::var_os("CARGO_FEATURE_VENDORED").is_none() || std::env::var_os("DOCS_RS").is_some()
    {
        return;
    }

    let Some(include) = std::env::var_os("DEP_ECCODES_SYS_INCLUDE") else {
        println!("cargo::error=eccodes-sys did not say where its headers are");
        return;
    };
    let header = PathBuf::from(include).join("eccodes_config.h");
    println!("cargo::rerun-if-changed={}", header.display());
    let config = match std::fs::read_to_string(&header) {
        Ok(config) => config,
        Err(error) => {
            println!("cargo::error=cannot read {}: {error}", header.display());
            return;
        }
    };

    for (name, packing, package) in REQUIRED {
        let enabled = config
            .lines()
            .any(|line| line.split_whitespace().eq(["#define", name, "1"]));
        if !enabled {
            println!(
                "cargo::error=ecCodes was built without {packing}. Install the development \
                 files of {package}, run `cargo clean -p eccodes-sys`, and build again."
            );
        }
    }
}
