// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

use std::ffi::OsString;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum GribError {
    /// An ecCodes call failed. The text names the variables that point ecCodes
    /// to other definitions, when one is set.
    #[error("ecCodes error: {0}{hint}", hint = definitions_hint(|name| std::env::var_os(name)))]
    EcCodes(#[from] eccodes::Error),

    /// The ecCodes library in use is too old or was built without MEMFS or
    /// threads. The text says which, and what to do.
    #[error("unsuitable ecCodes library: {0}")]
    UnsuitableLibrary(String),

    #[error("no GRIB messages found in input")]
    NoMessages,

    #[error("encode error: {0}")]
    Encode(String),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("invalid GRIB data: {0}")]
    InvalidData(String),
}

/// The variables that point ecCodes to definitions outside the library.
/// `GRIB_DEFINITION_PATH` is the older name of the first one.
const DEFINITION_VARIABLES: [&str; 3] = [
    "ECCODES_DEFINITION_PATH",
    "GRIB_DEFINITION_PATH",
    "ECCODES_EXTRA_DEFINITION_PATH",
];

/// What to add to the text of an ecCodes error: empty, unless a variable
/// points ecCodes to other definitions. Those of another ecCodes version make
/// it fail with errors that do not say where they come from.
fn definitions_hint(value_of: impl Fn(&str) -> Option<OsString>) -> String {
    let set: Vec<String> = DEFINITION_VARIABLES
        .iter()
        .filter_map(|&name| {
            let value = value_of(name)?;
            Some(format!("{name}={}", value.display()))
        })
        .collect();
    if set.is_empty() {
        return String::new();
    }
    format!(
        " (note: {} is set. ecCodes cannot use the definitions of another version: unset it, or \
         point it only to a folder of your own additions)",
        set.join(", ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_hint_without_the_variables() {
        assert_eq!(definitions_hint(|_| None), "");
    }

    #[test]
    fn hint_names_the_variable_and_its_value() {
        for wanted in DEFINITION_VARIABLES {
            let hint = definitions_hint(|name| (name == wanted).then(|| "/old/defs".into()));
            assert!(
                hint.contains(&format!("{wanted}=/old/defs is set")),
                "{hint}"
            );
        }
    }
}
