// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! Unpacking `scale_factor` / `add_offset`: missing points become NaN, never
//! numbers, whatever the types of the variable and of its attributes.

use crate::inputs::{
    NcFile, Object, SPLITS, convert, messages, named, nc_file, warnings_of, with_files,
};
use netcdf::AttributeValue;
use tensogram::Dtype;
use tensogram_netcdf::{ConvertOptions, SplitBy, to_netcdf};

fn assert_values(object: &Object, expected: &[f64]) {
    assert_eq!(object.desc.dtype, Dtype::Float64, "{}", object.name);
    let values = object.floats();
    assert!(
        values.len() == expected.len()
            && values
                .iter()
                .zip(expected)
                .all(|(v, e)| v == e || (v.is_nan() && e.is_nan())),
        "{}: {values:?}, expected {expected:?}",
        object.name
    );
}

/// A variable `v` of type `$t` holding `$values`, unpacked with a scale of 0.5,
/// with the attributes given.
macro_rules! packed_file {
    ($t:ty, $values:expr, [$(($name:expr, $value:expr)),*]) => {
        nc_file(|f| {
            f.add_dimension("n", $values.len()).unwrap();
            let mut v = f.add_variable::<$t>("v", &["n"]).unwrap();
            v.put_attribute("scale_factor", 0.5_f64).unwrap();
            $(v.put_attribute($name, $value).unwrap();)*
            v.put_values(&$values, ..).unwrap();
        })
    };
}

fn unpacked(file: &NcFile) -> Vec<Object> {
    convert(&file.path, &ConvertOptions::default())
}

macro_rules! missing_points_of_an_integer_type {
    ($test:ident, $t:ty) => {
        /// `_FillValue` and `missing_value` of the variable's own type, on the
        /// largest values of the type, where a comparison in float64 cannot
        /// tell neighbours apart.
        #[test]
        fn $test() {
            let (fill, missing) = (<$t>::MAX, <$t>::MAX - 1);
            let values: [$t; 3] = [8, fill, missing];
            for name in ["_FillValue", "missing_value"] {
                let file = packed_file!($t, values, [(name, fill)]);
                let object = &unpacked(&file)[0];
                assert_values(object, &[4.0, f64::NAN, (missing as f64) * 0.5]);
                assert!(!object.attributes("netcdf").contains(&name.to_string()));
            }
            let file = packed_file!(
                $t,
                values,
                [("_FillValue", fill), ("missing_value", missing)]
            );
            assert_values(&unpacked(&file)[0], &[4.0, f64::NAN, f64::NAN]);
        }
    };
}

missing_points_of_an_integer_type!(missing_points_of_a_byte_variable, i8);
missing_points_of_an_integer_type!(missing_points_of_a_ubyte_variable, u8);
missing_points_of_an_integer_type!(missing_points_of_a_short_variable, i16);
missing_points_of_an_integer_type!(missing_points_of_a_ushort_variable, u16);
missing_points_of_an_integer_type!(missing_points_of_an_int_variable, i32);
missing_points_of_an_integer_type!(missing_points_of_a_uint_variable, u32);
missing_points_of_an_integer_type!(missing_points_of_an_int64_variable, i64);
missing_points_of_an_integer_type!(missing_points_of_a_uint64_variable, u64);

macro_rules! missing_value_of_an_attribute_type {
    ($test:ident, $t:ty) => {
        /// A `missing_value` of another type than the variable's, alone and in
        /// an array of several values.
        #[test]
        fn $test() {
            let values: [i16; 4] = [8, 100, 101, 10];
            let file = packed_file!(i16, values, [("missing_value", 100 as $t)]);
            assert_values(&unpacked(&file)[0], &[4.0, f64::NAN, 50.5, 5.0]);

            let file = packed_file!(i16, values, [("missing_value", vec![100 as $t, 101 as $t])]);
            assert_values(&unpacked(&file)[0], &[4.0, f64::NAN, f64::NAN, 5.0]);
        }
    };
}

missing_value_of_an_attribute_type!(missing_value_of_type_byte, i8);
missing_value_of_an_attribute_type!(missing_value_of_type_ubyte, u8);
missing_value_of_an_attribute_type!(missing_value_of_type_short, i16);
missing_value_of_an_attribute_type!(missing_value_of_type_ushort, u16);
missing_value_of_an_attribute_type!(missing_value_of_type_int, i32);
missing_value_of_an_attribute_type!(missing_value_of_type_uint, u32);
missing_value_of_an_attribute_type!(missing_value_of_type_int64, i64);
missing_value_of_an_attribute_type!(missing_value_of_type_uint64, u64);
missing_value_of_an_attribute_type!(missing_value_of_type_float, f32);
missing_value_of_an_attribute_type!(missing_value_of_type_double, f64);

#[test]
fn a_missing_value_the_packed_type_cannot_hold_matches_no_point() {
    // 356 and 100.5 are no byte; cutting them to fit would give 100.
    let values: [i8; 3] = [8, 100, 101];
    let file = packed_file!(i8, values, [("missing_value", vec![356.0_f64, 100.5])]);
    assert_values(&unpacked(&file)[0], &[4.0, 50.0, 50.5]);
    let file = packed_file!(i8, values, [("missing_value", 356_i32)]);
    assert_values(&unpacked(&file)[0], &[4.0, 50.0, 50.5]);
}

#[test]
fn missing_points_of_float_packed_variables_compare_in_the_packed_type() {
    // 1e20 in float32 is not 1e20 in float64.
    let file = packed_file!(f32, [8.0_f32, 1e20], [("missing_value", 1e20_f64)]);
    assert_values(&unpacked(&file)[0], &[4.0, f64::NAN]);
    let file = packed_file!(f32, [8.0_f32, -999.0], [("_FillValue", -999.0_f32)]);
    assert_values(&unpacked(&file)[0], &[4.0, f64::NAN]);
    let file = packed_file!(f64, [8.0_f64, 1e20], [("_FillValue", 1e20_f64)]);
    assert_values(&unpacked(&file)[0], &[4.0, f64::NAN]);
}

macro_rules! scale_and_offset_of_an_attribute_type {
    ($test:ident, $t:ty) => {
        #[test]
        fn $test() {
            let file = nc_file(|f| {
                f.add_dimension("n", 2).unwrap();
                let mut v = f.add_variable::<i16>("v", &["n"]).unwrap();
                v.put_attribute("scale_factor", 3 as $t).unwrap();
                v.put_attribute("add_offset", 100 as $t).unwrap();
                v.put_values(&[1_i16, -2], ..).unwrap();
            });
            assert_values(&unpacked(&file)[0], &[103.0, 94.0]);
        }
    };
}

scale_and_offset_of_an_attribute_type!(scale_and_offset_of_type_byte, i8);
scale_and_offset_of_an_attribute_type!(scale_and_offset_of_type_ubyte, u8);
scale_and_offset_of_an_attribute_type!(scale_and_offset_of_type_short, i16);
scale_and_offset_of_an_attribute_type!(scale_and_offset_of_type_ushort, u16);
scale_and_offset_of_an_attribute_type!(scale_and_offset_of_type_int, i32);
scale_and_offset_of_an_attribute_type!(scale_and_offset_of_type_uint, u32);
scale_and_offset_of_an_attribute_type!(scale_and_offset_of_type_int64, i64);
scale_and_offset_of_an_attribute_type!(scale_and_offset_of_type_uint64, u64);
scale_and_offset_of_an_attribute_type!(scale_and_offset_of_type_float, f32);
scale_and_offset_of_an_attribute_type!(scale_and_offset_of_type_double, f64);

/// Variables whose packing attributes cannot be used, over an unlimited
/// dimension `time` and a fixed one `n` (the fixed ones are unpacked in every
/// split mode).
fn unusable_attributes_file() -> (NcFile, Vec<(&'static str, &'static str)>) {
    let cases: Vec<(&str, &str, AttributeValue)> = vec![
        ("text_scale", "scale_factor", "0.5".into()),
        ("text_offset", "add_offset", "none".into()),
        ("two_scales", "scale_factor", vec![0.5_f64, 2.0].into()),
        ("nan_scale", "scale_factor", f64::NAN.into()),
        ("infinite_offset", "add_offset", f32::INFINITY.into()),
        ("text_missing", "missing_value", "-1".into()),
    ];
    let named = cases.iter().map(|(v, a, _)| (*v, *a)).collect();
    let file = nc_file(|f| {
        f.add_unlimited_dimension("time").unwrap();
        f.add_dimension("n", 2).unwrap();
        let mut v = f.add_variable::<f64>("series", &["time"]).unwrap();
        v.put_values(&[1.0, 2.0, 3.0], 0..3).unwrap();
        for (name, attribute, value) in cases {
            let mut v = f.add_variable::<i16>(name, &["n"]).unwrap();
            if attribute != "scale_factor" {
                v.put_attribute("scale_factor", 0.5_f64).unwrap();
            }
            v.put_attribute(attribute, value).unwrap();
            v.put_attribute("_FillValue", -1_i16).unwrap();
            v.put_attribute("units", "m").unwrap();
            v.put_values(&[7_i16, -1], ..).unwrap();
        }
    });
    (file, named)
}

#[test]
fn a_variable_with_an_unusable_attribute_keeps_its_values_and_attributes() {
    let (file, cases) = unusable_attributes_file();
    for split_by in SPLITS {
        let objects = convert(
            &file.path,
            &ConvertOptions {
                split_by: split_by.clone(),
                ..Default::default()
            },
        );
        for &(variable, attribute) in &cases {
            let object = named(&objects, variable);
            assert_eq!(object.desc.dtype, Dtype::Int16, "{variable}");
            assert_eq!(object.data, [7, 0, 255, 255], "{variable}");
            let kept = object.attributes("netcdf");
            for name in [attribute, "scale_factor", "_FillValue", "units"] {
                assert!(kept.contains(&name.to_string()), "{variable}: {kept:?}");
            }
        }

        let warnings = warnings_of(&file.path, &split_by, "none");
        assert_eq!(warnings.len(), cases.len(), "{split_by:?}: {warnings:#?}");
        for &(variable, attribute) in &cases {
            assert!(
                warnings
                    .iter()
                    .any(|w| w.contains(&format!("'{variable}'")) && w.contains(attribute)),
                "{split_by:?}: nothing about {attribute} of {variable}: {warnings:#?}"
            );
        }
    }
}

#[test]
fn a_variable_with_an_unusable_attribute_goes_back_to_netcdf_as_it_was() {
    let (file, cases) = unusable_attributes_file();
    let messages = messages(&file.path, &ConvertOptions::default()).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("out.nc");
    with_files(|| to_netcdf(&messages[0], &out)).unwrap();

    let attributes = |path: &std::path::Path, variable: &str| {
        let file = netcdf::open(path).unwrap();
        let variable = file.variable(variable).unwrap();
        let mut all: Vec<String> = variable
            .attributes()
            .map(|a| format!("{} = {:?}", a.name(), a.value().unwrap()))
            .collect();
        all.sort();
        all
    };
    for (variable, _) in cases {
        let (returned, original) =
            with_files(|| (attributes(&out, variable), attributes(&file.path, variable)));
        assert_eq!(returned, original, "{variable}");
    }
}

/// A packed variable with valid-range attributes in packed units, one along the
/// unlimited dimension and one not.
fn valid_range_file() -> NcFile {
    nc_file(|f| {
        f.add_unlimited_dimension("time").unwrap();
        f.add_dimension("n", 2).unwrap();
        for (name, dims) in [("fixed", "n"), ("series", "time")] {
            let mut v = f.add_variable::<i16>(name, &[dims]).unwrap();
            v.put_attribute("scale_factor", 0.5_f64).unwrap();
            v.put_attribute("valid_min", 0_i16).unwrap();
            v.put_attribute("valid_max", 100_i16).unwrap();
            v.put_attribute("valid_range", vec![0_i16, 100]).unwrap();
            v.put_attribute("units", "m").unwrap();
            v.put_values(&[2_i16, 4], 0..2).unwrap();
        }
    })
}

const VALID: [&str; 3] = ["valid_min", "valid_max", "valid_range"];

#[test]
fn cf_leaves_out_the_valid_range_of_unpacked_values() {
    let file = valid_range_file();
    for split_by in SPLITS {
        let objects = convert(
            &file.path,
            &ConvertOptions {
                split_by: split_by.clone(),
                cf: true,
                ..Default::default()
            },
        );
        for object in &objects {
            let cf = object.attributes("cf");
            // A record split does not unpack the variables of the records.
            let unpacked = split_by != SplitBy::Record || object.name == "fixed";
            for name in VALID {
                assert_eq!(
                    cf.contains(&name.to_string()),
                    !unpacked,
                    "{split_by:?}, {}: {cf:?}",
                    object.name
                );
            }
            assert!(cf.contains(&"units".to_string()));
        }

        let warnings = warnings_of(&file.path, &split_by, "none");
        let expected = if split_by == SplitBy::Record { 1 } else { 2 };
        assert_eq!(warnings.len(), expected, "{split_by:?}: {warnings:#?}");
        for warning in &warnings {
            for name in VALID {
                assert!(warning.contains(name), "{warning}");
            }
        }
    }
}

#[test]
fn missing_points_go_back_to_netcdf_as_nan() {
    let file = packed_file!(u8, [1_u8, 255, 3], [("_FillValue", 255_u8)]);
    let messages = messages(&file.path, &ConvertOptions::default()).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("out.nc");
    with_files(|| to_netcdf(&messages[0], &out)).unwrap();
    let back = convert(&out, &ConvertOptions::default());
    assert_values(&back[0], &[0.5, f64::NAN, 1.5]);
}
