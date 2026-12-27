// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! Where the GRIB messages of an input come from.
//!
//! A GRIB message may hold several fields. ecCodes splits such a message only
//! when it reads from a regular file; through a reader it gives the first field
//! and drops the others without an error. So whatever is not a regular file is
//! copied into a temporary file first.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use eccodes::kind::Grib;
use eccodes::{GribFile, Messages};

use crate::GribError;

/// The messages at `path`, one per field. The path may name a pipe, such as
/// `/dev/stdin`.
pub(crate) fn path_messages(path: &Path) -> Result<Messages<'static, Grib>, GribError> {
    match std::fs::metadata(path) {
        Ok(metadata) if !metadata.is_file() && !metadata.is_dir() => {
            reader_messages(File::open(path)?)
        }
        // A regular file, or a path that ecCodes reports what is wrong with.
        _ => file_messages(path),
    }
}

/// The messages that `source` yields, one per field.
pub(crate) fn reader_messages(mut source: impl Read) -> Result<Messages<'static, Grib>, GribError> {
    let mut copy = tempfile::NamedTempFile::new()?;
    std::io::copy(&mut source, copy.as_file_mut())?;
    // The messages keep the file open, so it may be removed as `copy` drops.
    file_messages(copy.path())
}

fn file_messages(path: &Path) -> Result<Messages<'static, Grib>, GribError> {
    Ok(GribFile::open(path)?.multi_field(true).messages()?)
}
