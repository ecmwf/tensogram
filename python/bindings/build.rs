// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! The shared libraries of the ecCodes that the feature `grib` builds.
//!
//! A release build copies them to `lib/tensogram-python/<version>` below
//! `CARGO_INSTALL_ROOT`, else `CARGO_HOME`. The module looks for them there, and
//! not in the build folder: see `runtime_libs.rs`. A repaired wheel holds the
//! libraries itself, and `maturin` leaves no path to that folder in it. A debug
//! build uses the libraries where they are built, and with the feature
//! `grib-system` the module gets the path of the installed ecCodes:
//! `bindman_utils::install_runtime_libs` does both.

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

/// Install the libraries, and give the module the path to them. It gets no
/// path relative to itself: a wheel would keep it, and it leads out of the wheel.
#[cfg(feature = "grib")]
fn install_vendored() -> Result<(), String> {
    use std::path::{Path, PathBuf};

    println!("cargo::rerun-if-env-changed=CARGO_INSTALL_ROOT");
    println!("cargo::rerun-if-env-changed=CARGO_HOME");
    let variable = |name: &str| std::env::var_os(name).map(PathBuf::from);
    // A folder for each version, so that the build of one version leaves the
    // libraries of another one as they are.
    let folder = concat!("lib/tensogram-python/", env!("CARGO_PKG_VERSION"));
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
    println!("cargo::rustc-link-arg=-Wl,-rpath,{}", destination.display());
    Ok(())
}
