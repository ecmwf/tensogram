// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! The ecCodes C library in use: whether tensogram can work with it.
//!
//! tensogram needs an ecCodes with MEMFS, which holds the definitions and
//! samples inside the library. Without them ecCodes ends the process at the
//! first message when it finds none on disk. The vendored build has MEMFS. An
//! installed library, or another one that the dynamic loader picks, may not.

use std::ffi::{c_char, c_int, c_void};
use std::sync::OnceLock;

use eccodes::{Library, Version};

use crate::GribError;

/// The oldest ecCodes that tensogram accepts: the oldest one that `eccodes-sys`
/// can be built against, as its bindings need `codes_handle_new_from_stream`.
/// The CMake check of that crate asks for less.
const MINIMUM_VERSION: Version = Version::new(2, 46, 0);

/// Refuse an ecCodes that tensogram cannot work with.
///
/// The library is asked once per process.
pub(crate) fn require_usable() -> Result<(), GribError> {
    static VERDICT: OnceLock<Result<(), String>> = OnceLock::new();
    VERDICT
        .get_or_init(|| verdict(Library::version(), memfs_enabled()))
        .clone()
        .map_err(GribError::UnsuitableLibrary)
}

/// Judge a library by its version and by what it says about MEMFS. `memfs` is
/// `None` when the library has no function to ask.
fn verdict(version: Version, memfs: Option<bool>) -> Result<(), String> {
    let problem = if version < MINIMUM_VERSION {
        "it is too old"
    } else {
        match memfs {
            Some(true) => return Ok(()),
            Some(false) => {
                "it was built without MEMFS, so its definitions and samples are not inside it"
            }
            None => "it cannot be asked whether it has MEMFS",
        }
    };
    Err(format!(
        "tensogram cannot use ecCodes {version}: {problem}. It needs ecCodes {MINIMUM_VERSION} \
         or newer with MEMFS. Build tensogram with its own ecCodes (the Cargo feature \
         `vendored`, on by default), or make it load an ecCodes that was built with \
         -DENABLE_MEMFS=ON."
    ))
}

/// Ask the library whether it has MEMFS.
///
/// Releases before 2.38.0 have no function for that. It is looked up when the
/// program runs, so that linking and starting do not depend on it.
fn memfs_enabled() -> Option<bool> {
    type IsFeatureEnabled = unsafe extern "C" fn(*const c_char) -> c_int;

    // SAFETY: the name is NUL-terminated, and `dlsym` only looks it up.
    let symbol = unsafe { libc::dlsym(libc::RTLD_DEFAULT, c"codes_is_feature_enabled".as_ptr()) };
    if symbol.is_null() {
        return None;
    }
    // SAFETY: the symbol of this name is the ecCodes function
    // `int codes_is_feature_enabled(const char* feature)`.
    let is_enabled = unsafe { std::mem::transmute::<*mut c_void, IsFeatureEnabled>(symbol) };
    // SAFETY: the argument is a NUL-terminated string that the call only reads.
    Some(unsafe { is_enabled(c"MEMFS".as_ptr()) } != 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn refusal(version: Version, memfs: Option<bool>) -> String {
        verdict(version, memfs).expect_err("the library must be refused")
    }

    #[test]
    fn minimum_version_with_memfs_is_accepted() {
        assert_eq!(verdict(MINIMUM_VERSION, Some(true)), Ok(()));
        assert_eq!(verdict(Version::new(2, 50, 2), Some(true)), Ok(()));
    }

    #[test]
    fn older_library_is_refused_whatever_it_says_about_memfs() {
        for memfs in [None, Some(false), Some(true)] {
            let text = refusal(Version::new(2, 45, 0), memfs);
            assert!(text.contains("ecCodes 2.45.0: it is too old"), "{text}");
        }
    }

    #[test]
    fn library_without_memfs_is_refused() {
        let text = refusal(Version::new(2, 46, 0), Some(false));
        assert!(
            text.contains("ecCodes 2.46.0: it was built without MEMFS"),
            "{text}"
        );
    }

    #[test]
    fn library_that_cannot_be_asked_is_refused() {
        let text = refusal(MINIMUM_VERSION, None);
        assert!(text.contains("cannot be asked"), "{text}");
    }

    #[test]
    fn refusal_says_what_to_do() {
        let text = refusal(Version::new(2, 34, 0), None);
        for advice in ["2.46.0 or newer", "`vendored`", "-DENABLE_MEMFS=ON"] {
            assert!(text.contains(advice), "{advice}: {text}");
        }
    }

    #[test]
    fn library_in_use_is_found_to_have_memfs() {
        assert_eq!(memfs_enabled(), Some(true));
        require_usable().expect("the library in use is suitable");
    }
}
