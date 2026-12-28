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
//! first message when it finds none on disk. It also needs one built with
//! threads: without them two threads that convert at the same time share
//! unguarded state. The vendored build has both. An installed library, or
//! another one that the dynamic loader picks, may not.

use std::ffi::{CStr, c_char, c_int, c_void};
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
        .get_or_init(|| {
            // With POSIX threads or with those of OpenMP.
            let threads = feature_enabled(c"ECCODES_THREADS")
                .zip(feature_enabled(c"ECCODES_OMP_THREADS"))
                .map(|(posix, openmp)| posix || openmp);
            verdict(Library::version(), feature_enabled(c"MEMFS"), threads)
        })
        .clone()
        .map_err(GribError::UnsuitableLibrary)
}

/// Judge a library by its version and by what it says about MEMFS and about
/// threads. An answer is `None` when the library has no function to ask.
fn verdict(version: Version, memfs: Option<bool>, threads: Option<bool>) -> Result<(), String> {
    let problem = if version < MINIMUM_VERSION {
        "it is too old"
    } else {
        match (memfs, threads) {
            (Some(true), Some(true)) => return Ok(()),
            (Some(false), _) => {
                "it was built without MEMFS, so its definitions and samples are not inside it"
            }
            (Some(true), Some(false)) => "it was built without threads",
            (None, _) | (_, None) => "it cannot be asked what it was built with",
        }
    };
    Err(format!(
        "tensogram cannot use ecCodes {version}: {problem}. It needs ecCodes {MINIMUM_VERSION} \
         or newer with MEMFS and threads. Build tensogram with its own ecCodes (the Cargo \
         feature `vendored`, on by default), or make it load an ecCodes that was built with \
         -DENABLE_MEMFS=ON -DENABLE_ECCODES_THREADS=ON."
    ))
}

/// Ask the library whether it was built with a feature.
///
/// Releases before 2.38.0 have no function for that. It is looked up when the
/// program runs, so that linking and starting do not depend on it.
fn feature_enabled(feature: &CStr) -> Option<bool> {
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
    Some(unsafe { is_enabled(feature.as_ptr()) } != 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn refusal(version: Version, memfs: Option<bool>, threads: Option<bool>) -> String {
        verdict(version, memfs, threads).expect_err("the library must be refused")
    }

    #[test]
    fn minimum_version_with_memfs_and_threads_is_accepted() {
        let both = Some(true);
        assert_eq!(verdict(MINIMUM_VERSION, both, both), Ok(()));
        assert_eq!(verdict(Version::new(2, 50, 2), both, both), Ok(()));
    }

    #[test]
    fn older_library_is_refused_whatever_it_says_about_itself() {
        for answer in [None, Some(false), Some(true)] {
            let text = refusal(Version::new(2, 45, 0), answer, answer);
            assert!(text.contains("ecCodes 2.45.0: it is too old"), "{text}");
        }
    }

    #[test]
    fn library_without_memfs_is_refused() {
        let text = refusal(Version::new(2, 46, 0), Some(false), Some(true));
        assert!(
            text.contains("ecCodes 2.46.0: it was built without MEMFS"),
            "{text}"
        );
    }

    #[test]
    fn library_without_threads_is_refused() {
        let text = refusal(MINIMUM_VERSION, Some(true), Some(false));
        assert!(text.contains("built without threads"), "{text}");
    }

    #[test]
    fn library_that_cannot_be_asked_is_refused() {
        let text = refusal(MINIMUM_VERSION, None, None);
        assert!(text.contains("cannot be asked"), "{text}");
    }

    #[test]
    fn refusal_says_what_to_do() {
        let text = refusal(Version::new(2, 34, 0), None, None);
        for advice in [
            "2.46.0 or newer",
            "`vendored`",
            "-DENABLE_MEMFS=ON",
            "-DENABLE_ECCODES_THREADS=ON",
        ] {
            assert!(text.contains(advice), "{advice}: {text}");
        }
    }

    #[test]
    fn library_in_use_is_found_suitable() {
        assert_eq!(feature_enabled(c"MEMFS"), Some(true));
        require_usable().expect("the library in use is suitable");
    }
}
