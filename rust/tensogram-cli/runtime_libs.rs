// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! The shared libraries of the vendored ecCodes in a release build: copied out
//! of the build folder, without any search path that leads back into it.
//!
//! The dynamic loader looks into every search path of a program or a library
//! for what it needs, also for libraries of the system. A build folder is
//! temporary with `cargo install`: whoever can create that folder again could
//! put a library there.
//!
//! The build scripts of the command line program and of the Python bindings use
//! this file, and its tests are in `tests/runtime_libs.rs`.

use std::ffi::OsString;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The root that `cargo install` installs into: `CARGO_INSTALL_ROOT`, else
/// `CARGO_HOME`, else `~/.cargo`. `value_of` gives an environment variable.
///
/// A relative root is refused: a search path made from it would be searched
/// from whatever folder the program is started in.
pub fn install_root(value_of: impl Fn(&str) -> Option<PathBuf>) -> Result<PathBuf, String> {
    let root = value_of("CARGO_INSTALL_ROOT")
        .or_else(|| value_of("CARGO_HOME"))
        .or_else(|| value_of("HOME").map(|home| home.join(".cargo")))
        .ok_or("none of CARGO_INSTALL_ROOT, CARGO_HOME and HOME is set")?;
    if root.is_absolute() {
        Ok(root)
    } else {
        Err(format!(
            "the install root `{}` is relative: give CARGO_INSTALL_ROOT (or CARGO_HOME) \
             as an absolute path",
            root.display()
        ))
    }
}

/// Whether a copied library may keep this entry of its search paths.
///
/// It may look beside itself, and in folders of the system or of the packages
/// that it was built against, such as an OpenJPEG outside the system folders.
/// It may not look into a folder of `temporary`, where the build folder is one,
/// nor from the current folder (a relative or empty entry).
pub fn may_keep(entry: &str, temporary: &[PathBuf]) -> bool {
    if entry == "$ORIGIN" || entry.starts_with("@loader_path") {
        return true;
    }
    // Compared as written and with links resolved: `/tmp` of macOS is a link.
    let forms = |path: &Path| {
        [
            path.to_path_buf(),
            fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf()),
        ]
    };
    let paths = forms(Path::new(entry));
    Path::new(entry).is_absolute()
        && !temporary
            .iter()
            .flat_map(|folder| forms(folder))
            .any(|folder| paths.iter().any(|path| path.starts_with(&folder)))
}

/// Drop from the `DT_RPATH` and `DT_RUNPATH` of an ELF file the entries that
/// `keep` refuses, in place. The string only gets shorter, so nothing else of
/// the file moves.
pub fn restrict_elf(image: &mut [u8], keep: impl Fn(&str) -> bool) -> Result<(), String> {
    const PT_LOAD: u64 = 1;
    const PT_DYNAMIC: u64 = 2;
    const DT_NULL: u64 = 0;
    const DT_STRTAB: u64 = 5;
    const DT_RPATH: u64 = 15;
    const DT_RUNPATH: u64 = 29;

    if image.get(..6) != Some(b"\x7fELF\x02\x01".as_slice()) {
        return Err("not a 64-bit little-endian ELF file".into());
    }

    // The program headers: what is loaded where, and the dynamic section.
    let table = read(image, 0x20, 8)?;
    let entry_size = read(image, 0x36, 2)?;
    let mut loaded = Vec::new();
    let mut dynamic = None;
    for index in 0..read(image, 0x38, 2)? {
        let header = add(table, index * entry_size)?;
        let offset = read(image, add(header, 8)?, 8)?;
        let address = read(image, add(header, 16)?, 8)?;
        let size = read(image, add(header, 32)?, 8)?;
        match read(image, header, 4)? {
            PT_LOAD => loaded.push((address, offset, size)),
            PT_DYNAMIC => dynamic = Some((offset, size)),
            _ => {}
        }
    }
    let Some((offset, size)) = dynamic else {
        return Ok(());
    };

    let mut strings = None;
    let mut paths = Vec::new();
    for entry in 0..size / 16 {
        let at = add(offset, entry * 16)?;
        let value = read(image, add(at, 8)?, 8)?;
        match read(image, at, 8)? {
            DT_NULL => break,
            DT_STRTAB => strings = Some(value),
            DT_RPATH | DT_RUNPATH => paths.push(value),
            _ => {}
        }
    }
    if paths.is_empty() {
        return Ok(());
    }

    // The string table is given by its address in memory.
    let address = strings.ok_or("no dynamic string table")?;
    let strings = loaded
        .iter()
        .find(|&&(start, _, size)| address >= start && address - start < size)
        .map(|&(start, offset, _)| add(offset, address - start))
        .ok_or("the dynamic string table is not loaded")??;

    for path in paths {
        let start = usize::try_from(add(strings, path)?).map_err(|e| e.to_string())?;
        let rest = image
            .get_mut(start..)
            .ok_or("search path outside the file")?;
        let length = rest
            .iter()
            .position(|&byte| byte == 0)
            .ok_or("unterminated search path")?;
        let old = std::str::from_utf8(&rest[..length]).map_err(|e| e.to_string())?;
        let new = old
            .split(':')
            .filter(|entry| keep(entry))
            .collect::<Vec<_>>()
            .join(":");
        if new != old {
            rest[..new.len()].copy_from_slice(new.as_bytes());
            rest[new.len()] = 0;
        }
    }
    Ok(())
}

/// The unsigned little-endian number of `width` bytes at `at`.
fn read(image: &[u8], at: u64, width: usize) -> Result<u64, String> {
    let bytes = usize::try_from(at)
        .ok()
        .and_then(|at| image.get(at..)?.get(..width))
        .ok_or("the ELF file ends too early")?;
    Ok(bytes
        .iter()
        .rev()
        .fold(0, |value, &byte| value << 8 | u64::from(byte)))
}

fn add(a: u64, b: u64) -> Result<u64, String> {
    a.checked_add(b).ok_or_else(|| "ELF offset overflow".into())
}

/// The `LC_RPATH` entries in the output of `otool -l`.
pub fn macho_rpaths(load_commands: &str) -> Vec<String> {
    let mut lines = load_commands.lines().map(str::trim);
    let mut paths = Vec::new();
    while let Some(line) = lines.next() {
        if line == "cmd LC_RPATH"
            && let Some(path) = lines.by_ref().find_map(|line| line.strip_prefix("path "))
        {
            let end = path.rfind(" (offset ").unwrap_or(path.len());
            paths.push(path[..end].to_string());
        }
    }
    paths
}

/// [`restrict_elf`] for a Mach-O library, with the tools that come with the
/// compiler of macOS. A changed file has to be signed again.
fn restrict_macho(library: &Path, keep: impl Fn(&str) -> bool) -> Result<(), String> {
    let load_commands = run(Command::new("otool").arg("-l").arg(library))?;
    let dropped: Vec<String> = macho_rpaths(&load_commands)
        .into_iter()
        .filter(|entry| !keep(entry))
        .collect();
    for entry in &dropped {
        run(Command::new("install_name_tool")
            .arg("-delete_rpath")
            .arg(entry)
            .arg(library))?;
    }
    if !dropped.is_empty() {
        run(Command::new("codesign")
            .args(["--force", "--sign", "-"])
            .arg(library))?;
    }
    Ok(())
}

fn run(command: &mut Command) -> Result<String, String> {
    let output = command.output().map_err(|e| format!("{command:?}: {e}"))?;
    if output.status.success() {
        Ok(String::from_utf8_lossy(&output.stdout).into_owned())
    } else {
        Err(format!(
            "{command:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        ))
    }
}

/// The libraries to install, and how.
pub struct Libraries<'a> {
    /// The folders that hold them in the build folder.
    pub folders: &'a [PathBuf],
    /// Copy the shared libraries of one folder into another, links as links.
    pub copy: &'a dyn Fn(&Path, &Path),
    /// Whether they are Mach-O libraries (macOS), not ELF files.
    pub macho: bool,
    /// The folders that no search path may lead into.
    pub temporary: &'a [PathBuf],
}

/// Copy the libraries into `destination`, without the search paths that lead
/// into a temporary folder. They are prepared in `staging`, a folder of the
/// build, which is emptied first. Each file of `destination` is replaced with a
/// rename, so that a failed or a parallel build leaves none missing or half
/// written.
pub fn install(libraries: &Libraries, staging: &Path, destination: &Path) -> Result<(), String> {
    remove_if_present(fs::remove_dir_all(staging), staging)?;
    fs::create_dir_all(staging).map_err(|e| failed("create", staging, &e))?;
    for folder in libraries.folders {
        (libraries.copy)(folder, staging);
    }

    let mut staged: Vec<(PathBuf, fs::FileType)> = fs::read_dir(staging)
        .and_then(|entries| {
            entries
                .map(|entry| entry.and_then(|entry| Ok((entry.path(), entry.file_type()?))))
                .collect()
        })
        .map_err(|e| failed("read", staging, &e))?;
    if staged.is_empty() {
        return Err(format!(
            "no shared library of ecCodes in {:?}",
            libraries.folders
        ));
    }

    let keep = |entry: &str| may_keep(entry, libraries.temporary);
    for (file, kind) in &staged {
        if !kind.is_file() {
            continue;
        }
        if libraries.macho {
            restrict_macho(file, keep)?;
        } else {
            let mut image = fs::read(file).map_err(|e| failed("read", file, &e))?;
            restrict_elf(&mut image, keep).map_err(|e| format!("{}: {e}", file.display()))?;
            fs::write(file, image).map_err(|e| failed("write", file, &e))?;
        }
    }

    fs::create_dir_all(destination).map_err(|e| failed("create", destination, &e))?;
    // The files before the links that name them.
    staged.sort_by_key(|(_, kind)| kind.is_symlink());
    for (file, kind) in &staged {
        place(file, kind.is_symlink(), destination)?;
    }
    Ok(())
}

/// Put a copy of `file`, or of the link that it is, into `folder`: under a name
/// of its own first, then renamed. What had its name is replaced at once and not
/// written over, as a running program may have it open.
fn place(file: &Path, link: bool, folder: &Path) -> Result<(), String> {
    let name = file.file_name().ok_or("a library without a name")?;
    let mut temporary = OsString::from(".");
    temporary.push(name);
    temporary.push(format!(".{}", std::process::id()));
    let temporary = folder.join(temporary);
    let target = folder.join(name);
    // Left by a build that was killed and had the same process number.
    remove_if_present(fs::remove_file(&temporary), &temporary)?;
    let copied = if link {
        fs::read_link(file).and_then(|to| std::os::unix::fs::symlink(to, &temporary))
    } else {
        fs::copy(file, &temporary).map(drop)
    };
    copied
        .and_then(|()| fs::rename(&temporary, &target))
        .map_err(|error| {
            // Of no use any more; `error` is what went wrong.
            let _ = fs::remove_file(&temporary);
            failed("install", &target, &error)
        })
}

fn remove_if_present(removed: io::Result<()>, path: &Path) -> Result<(), String> {
    match removed {
        Err(e) if e.kind() != io::ErrorKind::NotFound => Err(failed("remove", path, &e)),
        _ => Ok(()),
    }
}

fn failed(action: &str, path: &Path, error: &io::Error) -> String {
    format!("cannot {action} {}: {error}", path.display())
}
