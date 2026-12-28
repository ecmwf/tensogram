// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! The shared libraries of the ecCodes that the feature `grib` builds.
//!
//! A release build copies them to `lib/tensogram-cli/<version>` beside the
//! `bin/` folder that `cargo install` writes to (`CARGO_INSTALL_ROOT`, else `CARGO_HOME`).
//! The program looks for them there and beside itself, and not in the build
//! folder: see `runtime_libs.rs`. A debug build uses them where they are built,
//! and with the feature `grib-system` the program gets the path of the installed
//! ecCodes: `bindman_utils::install_runtime_libs` does both.

#[cfg(feature = "grib")]
mod runtime_libs;

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=runtime_libs.rs");
    #[cfg(feature = "grib")]
    if std::env::var("PROFILE").as_deref() == Ok("release") {
        if let Err(error) = install_vendored() {
            println!("cargo::error={error}");
        }
        return;
    }
    #[cfg(feature = "_grib")]
    bindman_utils::install_runtime_libs();
}

/// Install the libraries, and give the program the paths to them: beside
/// itself, for an installation that was moved, and where they are.
#[cfg(feature = "grib")]
fn install_vendored() -> Result<(), String> {
    use std::path::{Path, PathBuf};

    println!("cargo::rerun-if-env-changed=CARGO_INSTALL_ROOT");
    println!("cargo::rerun-if-env-changed=CARGO_HOME");
    let variable = |name: &str| std::env::var_os(name).map(PathBuf::from);
    // A folder for each version, so that the build of one version leaves the
    // libraries of another one as they are.
    let folder = concat!("lib/tensogram-cli/", env!("CARGO_PKG_VERSION"));
    let destination = runtime_libs::install_root(variable)?.join(folder);

    // Where `eccodes-sys` says that it installed ecCodes, eckit and libaec.
    let folders: Vec<PathBuf> = std::env::vars_os()
        .filter(|(name, _)| {
            let name = name.to_string_lossy();
            name.starts_with("DEP_") && name.ends_with("_ROOT")
        })
        .map(|(_, root)| bindman_utils::resolve_lib_dir(Path::new(&root)))
        .filter(|folder| folder.exists())
        .collect();
    let libraries = runtime_libs::Libraries {
        folders: &folders,
        copy: &|from, to| bindman_utils::copy_shared_libs(from, to, "runtime"),
        macho: std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos"),
        temporary: &[
            bindman_utils::target_profile_dir(),
            std::env::temp_dir(),
            PathBuf::from("/tmp"),
            PathBuf::from("/var/tmp"),
        ],
    };
    let staging = variable("OUT_DIR").ok_or("OUT_DIR is not set")?;
    runtime_libs::install(&libraries, &staging.join("runtime-libs"), &destination)?;
    let beside = if libraries.macho {
        "@executable_path"
    } else {
        "$ORIGIN"
    };
    println!("cargo::rustc-link-arg=-Wl,-rpath,{beside}/../{folder}");
    println!("cargo::rustc-link-arg=-Wl,-rpath,{}", destination.display());
    Ok(())
}
