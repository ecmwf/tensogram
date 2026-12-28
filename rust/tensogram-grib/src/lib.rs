// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! GRIB to Tensogram format importer.
//!
//! Uses ECMWF's ecCodes library (via the `eccodes` Rust crate) to read GRIB
//! messages and convert them to Tensogram wire format ([`convert_grib_file`])
//! and to reconstruct GRIB from a Tensogram message ([`to_grib`]).
//!
//! # The ecCodes C library
//!
//! The default feature `vendored` builds ecCodes from source into shared
//! libraries, with its definitions and samples inside them. The feature
//! `system`, with the default features off, links an installed ecCodes. The
//! README says what each needs.
//!
//! At the first use the crate asks the library in use for its version, for
//! MEMFS and for threads, and returns [`GribError::UnsuitableLibrary`] when it
//! cannot work with it.

mod area;
pub mod converter;
pub mod error;
pub mod export;
mod input;
mod integrity;
mod library;
pub mod metadata;

pub use converter::{ConvertOptions, Grouping, convert_grib_buffer, convert_grib_file};
pub use error::GribError;
pub use export::to_grib;
// `DataPipeline` lives in `tensogram::pipeline` — both GRIB and
// NetCDF importers share the same type so they cannot drift. Re-export
// it here so existing `use tensogram_grib::DataPipeline` callers keep
// compiling.
pub use tensogram::DataPipeline;
