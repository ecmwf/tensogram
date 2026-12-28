// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! Keeps the shared libraries of the ecCodes that the feature `grib` builds.
//!
//! They lie in the build folder. `bindman_utils::install_runtime_libs` copies
//! those of a release build to `lib/tensogram-cli` beside the `bin/` folder
//! that `cargo install` writes to (`CARGO_INSTALL_ROOT`, else `CARGO_HOME`),
//! and gives the program the paths to find them. With the feature `grib-system`
//! it only adds the path of the installed ecCodes.

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    #[cfg(feature = "_grib")]
    bindman_utils::install_runtime_libs();
}
