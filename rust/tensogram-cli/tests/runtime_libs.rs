// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! How the build scripts install the libraries of a vendored ecCodes: see
//! `runtime_libs.rs`. `scripts/test_grib_install.sh` tests a real installation.

#![cfg(unix)]

#[path = "../runtime_libs.rs"]
mod runtime_libs;

use std::io::Read;
use std::path::{Path, PathBuf};

use runtime_libs::{Libraries, install, install_root, macho_rpaths, may_keep, restrict_elf};

const DT_RPATH: u64 = 15;
const DT_RUNPATH: u64 = 29;

/// The address at which the file of [`elf`] is loaded, so that an address and
/// an offset differ.
const LOADED_AT: u64 = 0x1000;

/// A minimal ELF file whose search path is `path`, under `tag`, followed in
/// the string table by another string.
fn elf(tag: u64, path: &str) -> Vec<u8> {
    let (headers, dynamic, strings) = (64, 64 + 2 * 56, 64 + 2 * 56 + 3 * 16);
    let table = format!("\0{path}\0libother.so\0");
    let length = (strings + table.len()) as u64;

    let mut file = b"\x7fELF\x02\x01\x01".to_vec();
    file.resize(headers, 0);
    file[0x20..0x28].copy_from_slice(&(headers as u64).to_le_bytes());
    file[0x36..0x38].copy_from_slice(&56u16.to_le_bytes());
    file[0x38..0x3a].copy_from_slice(&2u16.to_le_bytes());
    for (kind, offset, size) in [(1u64, 0, length), (2, dynamic as u64, 3 * 16)] {
        for field in [kind, offset, LOADED_AT + offset, 0, size, size, 0] {
            file.extend_from_slice(&field.to_le_bytes());
        }
    }
    for field in [5, LOADED_AT + strings as u64, tag, 1, 0, 0] {
        file.extend_from_slice(&field.to_le_bytes());
    }
    file.extend_from_slice(table.as_bytes());
    file
}

/// The strings of the string table of [`elf`], from the search path on.
fn strings(file: &[u8]) -> Vec<&str> {
    std::str::from_utf8(&file[64 + 2 * 56 + 3 * 16 + 1..])
        .unwrap()
        .split('\0')
        .collect()
}

fn temporary() -> Vec<PathBuf> {
    vec![PathBuf::from("/build/release"), PathBuf::from("/tmp")]
}

#[test]
fn a_library_keeps_only_what_is_beside_it_and_outside_temporary_folders() {
    let path = "$ORIGIN:$ORIGIN/../lib:/build/release/libaec/lib::lib:/opt/openjpeg/lib:/tmp/x";
    for tag in [DT_RPATH, DT_RUNPATH] {
        let mut file = elf(tag, path);
        restrict_elf(&mut file, |entry| may_keep(entry, &temporary())).unwrap();
        assert_eq!(strings(&file)[0], "$ORIGIN:/opt/openjpeg/lib");
        // What follows in the file has not moved.
        assert_eq!(file.len(), elf(tag, path).len());
        assert!(strings(&file).contains(&"libother.so"));
    }
}

#[test]
fn a_clean_library_is_left_as_it_is() {
    let mut file = elf(DT_RUNPATH, "$ORIGIN");
    restrict_elf(&mut file, |entry| may_keep(entry, &temporary())).unwrap();
    assert_eq!(file, elf(DT_RUNPATH, "$ORIGIN"));
}

#[test]
fn what_is_no_whole_elf_file_is_an_error() {
    let whole = elf(DT_RPATH, "/build/release/lib");
    for broken in [
        &b"!<arch>\n"[..],
        &whole[..32],
        &whole[..130],
        &whole[..230],
    ] {
        let mut file = broken.to_vec();
        restrict_elf(&mut file, |_| false).expect_err("must be refused");
    }
}

#[test]
fn mach_o_search_paths_are_read_from_the_load_commands() {
    let load_commands = "\
Load command 12
          cmd LC_LOAD_DYLIB
      cmdsize 56
         name @rpath/libeckit.dylib (offset 24)
Load command 13
          cmd LC_RPATH
      cmdsize 32
         path @loader_path (offset 12)
Load command 14
          cmd LC_RPATH
      cmdsize 80
         path /build folder/lib (offset 12)
";
    assert_eq!(
        macho_rpaths(load_commands),
        ["@loader_path", "/build folder/lib"]
    );
    assert!(may_keep("@loader_path/../lib", &temporary()));
}

#[test]
fn the_install_root_is_the_one_of_cargo_and_must_be_absolute() {
    let root = |variables: &[(&str, &str)]| {
        install_root(|name| {
            variables
                .iter()
                .find(|(variable, _)| *variable == name)
                .map(|(_, value)| PathBuf::from(value))
        })
    };
    let all = [
        ("CARGO_INSTALL_ROOT", "/opt/t"),
        ("CARGO_HOME", "/cargo"),
        ("HOME", "/home/me"),
    ];
    assert_eq!(root(&all).unwrap(), Path::new("/opt/t"));
    assert_eq!(root(&all[1..]).unwrap(), Path::new("/cargo"));
    assert_eq!(root(&all[2..]).unwrap(), Path::new("/home/me/.cargo"));
    root(&[]).expect_err("no root");
    let error = root(&[("CARGO_INSTALL_ROOT", "out")]).unwrap_err();
    assert!(error.contains("`out` is relative"), "{error}");
}

/// Copy files and links, as `bindman_utils::copy_shared_libs` does.
fn copy(from: &Path, to: &Path) {
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        match std::fs::read_link(entry.path()) {
            Ok(link) => std::os::unix::fs::symlink(link, target).unwrap(),
            Err(_) => drop(std::fs::copy(entry.path(), target).unwrap()),
        }
    }
}

/// The names in `folder`, in order.
fn names(folder: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(folder)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

#[test]
fn installed_libraries_hold_no_path_into_the_build_folder() {
    let folder = tempfile::tempdir().unwrap();
    let build = folder.path().join("build");
    let built = build.join("lib");
    std::fs::create_dir_all(&built).unwrap();
    let path = format!("$ORIGIN:{}", built.display());
    std::fs::write(built.join("libx.so.1"), elf(DT_RPATH, &path)).unwrap();
    std::os::unix::fs::symlink("libx.so.1", built.join("libx.so")).unwrap();
    let libraries = Libraries {
        folders: std::slice::from_ref(&built),
        copy: &copy,
        macho: false,
        temporary: std::slice::from_ref(&build),
    };
    let destination = folder.path().join("root/lib/app");

    install(&libraries, &build.join("staging"), &destination).unwrap();
    let mut open = std::fs::File::open(destination.join("libx.so.1")).unwrap();

    // A second installation replaces the files and does not write over them:
    // a program that has one open still reads the first.
    let path = format!("{path}:/opt/openjpeg/lib");
    std::fs::write(built.join("libx.so.1"), elf(DT_RPATH, &path)).unwrap();
    install(&libraries, &build.join("staging"), &destination).unwrap();
    let mut first = Vec::new();
    open.read_to_end(&mut first).unwrap();
    assert_eq!(strings(&first)[0], "$ORIGIN");
    let second = std::fs::read(destination.join("libx.so.1")).unwrap();
    assert_eq!(strings(&second)[0], "$ORIGIN:/opt/openjpeg/lib");
    assert_eq!(
        std::fs::read_link(destination.join("libx.so")).unwrap(),
        Path::new("libx.so.1")
    );
    assert_eq!(names(&destination), ["libx.so", "libx.so.1"]);

    // A file that cannot be put in place is an error, and leaves nothing
    // behind.
    std::fs::remove_file(destination.join("libx.so.1")).unwrap();
    std::fs::create_dir(destination.join("libx.so.1")).unwrap();
    let error = install(&libraries, &build.join("staging"), &destination).unwrap_err();
    assert!(error.contains("cannot install"), "{error}");
    assert_eq!(names(&destination), ["libx.so", "libx.so.1"]);

    // A folder that cannot be created is an error.
    let file = folder.path().join("file");
    std::fs::write(&file, "").unwrap();
    let error = install(&libraries, &build.join("staging"), &file.join("lib")).unwrap_err();
    assert!(error.contains("cannot create"), "{error}");
}
