// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! Which variables of a file are coordinates: they say where the data lies,
//! and are therefore never packed, whatever their type.

use std::collections::BTreeSet;

use netcdf::AttributeValue;

/// The CF units of latitude and of longitude.
const LATITUDE_LONGITUDE_UNITS: &[&str] = &[
    "degrees_north",
    "degree_north",
    "degree_N",
    "degrees_N",
    "degreeN",
    "degreesN",
    "degrees_east",
    "degree_east",
    "degree_E",
    "degrees_E",
    "degreeE",
    "degreesE",
];

/// The names of the coordinate variables of `file`.  A variable is one if
///
/// - it has one dimension, of its own name;
/// - another variable names it in its `coordinates` or `bounds` attribute;
/// - or it has one dimension or none, and either an `axis` attribute, or units
///   of latitude, longitude or time (`... since ...`), or a `formula_terms`
///   attribute that names it.
///
/// `formula_terms` names the coefficients of a vertical coordinate, which have
/// one dimension or none, but also data such as surface pressure, which has
/// more.  `standard_name` is no evidence.
pub(crate) fn coordinate_names(file: &netcdf::File) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    // `formula_terms` is written as `term: variable term: variable`.
    let terms: BTreeSet<String> = file
        .variables()
        .flat_map(|var| texts(&var, "formula_terms"))
        .flat_map(|text| {
            text.split_whitespace()
                .filter(|word| !word.ends_with(':'))
                .map(str::to_string)
                .collect::<Vec<_>>()
        })
        .collect();

    for var in file.variables() {
        let name = var.name();
        for attribute in ["coordinates", "bounds"] {
            names.extend(
                texts(&var, attribute)
                    .iter()
                    .flat_map(|text| text.split_whitespace())
                    .filter(|&named| named != name)
                    .map(str::to_string),
            );
        }

        let dims = var.dimensions();
        let of_its_own_dimension = dims.len() == 1 && dims[0].name() == name;
        let along_one_line = dims.len() <= 1;
        if of_its_own_dimension
            || (along_one_line
                && (var.attribute("axis").is_some()
                    || terms.contains(&name)
                    || texts(&var, "units").iter().any(|u| is_coordinate_unit(u))))
        {
            names.insert(name);
        }
    }
    names
}

/// The strings of a text attribute; none when it is absent or not text.
pub(crate) fn texts(var: &netcdf::Variable<'_>, attribute: &str) -> Vec<String> {
    match var.attribute_value(attribute) {
        Some(Ok(AttributeValue::Str(text))) => vec![text],
        Some(Ok(AttributeValue::Strs(texts))) => texts,
        _ => Vec::new(),
    }
}

/// Whether `units` are of latitude, longitude, or time since a reference.
fn is_coordinate_unit(units: &str) -> bool {
    let words: Vec<&str> = units.split_whitespace().collect();
    match words.as_slice() {
        [unit] => LATITUDE_LONGITUDE_UNITS.contains(unit),
        [_, "since", _, ..] => true,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn units_of_latitude_longitude_and_time_mark_coordinates() {
        for units in LATITUDE_LONGITUDE_UNITS {
            assert!(is_coordinate_unit(units), "{units}");
        }
        for units in [
            "days since 1970-01-01",
            "seconds since 1970-01-01 00:00:00 +00:00",
        ] {
            assert!(is_coordinate_unit(units), "{units}");
        }
        for units in ["degrees", "K", "m s-1", "since", "days since", ""] {
            assert!(!is_coordinate_unit(units), "{units}");
        }
    }
}
