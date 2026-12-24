// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! `_Unsigned = "true"`: the values of a signed integer variable are unsigned,
//! and so are its fill and missing values.

use crate::inputs::{NcFile, SPLITS, convert, messages, named, nc_file, with_files};
use netcdf::AttributeValue;
use tensogram::Dtype;
use tensogram_netcdf::{ConvertOptions, SplitBy, to_netcdf};

/// A variable `v` of type `$t` holding `$values`, scaled by 0.5, with the
/// attributes given.
macro_rules! scaled_file {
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

fn assert_unpacked(file: &NcFile, expected: &[f64]) {
    let object = &convert(&file.path, &ConvertOptions::default())[0];
    assert_eq!(object.desc.dtype, Dtype::Float64);
    let values = object.floats();
    assert!(
        values.len() == expected.len()
            && values
                .iter()
                .zip(expected)
                .all(|(v, e)| v == e || (v.is_nan() && e.is_nan())),
        "{values:?}, expected {expected:?}"
    );
    let attributes = object.attributes("netcdf");
    for name in ["_Unsigned", "_FillValue", "missing_value", "scale_factor"] {
        assert!(!attributes.contains(&name.to_string()), "{attributes:?}");
    }
}

macro_rules! unsigned_values_of {
    ($test:ident, $signed:ty, $unsigned:ty) => {
        #[test]
        fn $test() {
            let values: [$signed; 4] = [-1, -2, -3, 8];
            let largest = <$unsigned>::MAX;
            let file = scaled_file!(
                $signed,
                values,
                [("_Unsigned", "true"), ("_FillValue", -2 as $signed)]
            );
            let kept = [largest, largest - 2].map(|v| v as f64 * 0.5);
            assert_unpacked(&file, &[kept[0], f64::NAN, kept[1], 4.0]);

            let file = scaled_file!(
                $signed,
                values,
                [
                    ("_Unsigned", "true"),
                    ("missing_value", vec![-1 as $signed, 8])
                ]
            );
            let kept = [largest - 1, largest - 2].map(|v| v as f64 * 0.5);
            assert_unpacked(&file, &[f64::NAN, kept[0], kept[1], f64::NAN]);
        }
    };
}

unsigned_values_of!(an_unsigned_byte_variable, i8, u8);
unsigned_values_of!(an_unsigned_short_variable, i16, u16);
unsigned_values_of!(an_unsigned_int_variable, i32, u32);
unsigned_values_of!(an_unsigned_int64_variable, i64, u64);

#[test]
fn a_missing_value_of_an_unsigned_variable_may_be_given_either_way() {
    // The byte -56 is the unsigned 200, and a wider attribute can say both.
    let values: [i8; 2] = [-56, 10];
    for missing in [200_i16, -56] {
        let file = scaled_file!(
            i8,
            values,
            [("_Unsigned", "True"), ("missing_value", missing)]
        );
        assert_unpacked(&file, &[f64::NAN, 5.0]);
    }
}

#[test]
fn a_variable_that_is_not_marked_unsigned_stays_signed() {
    let file = scaled_file!(i8, [-2_i8, 8], [("_Unsigned", "false")]);
    assert_unpacked(&file, &[-1.0, 4.0]);
}

#[test]
fn an_unsigned_variable_that_is_not_unpacked_keeps_its_type_and_attribute() {
    let file = nc_file(|f| {
        f.add_unlimited_dimension("time").unwrap();
        f.add_dimension("n", 2).unwrap();
        // `to-netcdf` needs the unlimited dimension to be lengthened by a
        // variable of that dimension alone.
        let mut v = f.add_variable::<f64>("time", &["time"]).unwrap();
        v.put_values(&[1.0], 0..1).unwrap();
        let mut v = f.add_variable::<i8>("plain", &["n"]).unwrap();
        v.put_attribute("_Unsigned", "true").unwrap();
        v.put_attribute("_FillValue", -1_i8).unwrap();
        v.put_values(&[-56, -1], ..).unwrap();
        // Scaled, but of the records, which a record split does not unpack.
        let mut v = f.add_variable::<i8>("series", &["time", "n"]).unwrap();
        v.put_attribute("_Unsigned", "true").unwrap();
        v.put_attribute("scale_factor", 0.5_f64).unwrap();
        v.put_values(&[-56, -1], (0..1, 0..2)).unwrap();
    });

    for split_by in SPLITS {
        let objects = convert(
            &file.path,
            &ConvertOptions {
                split_by: split_by.clone(),
                ..Default::default()
            },
        );
        let mut kept = vec!["plain"];
        if split_by == SplitBy::Record {
            kept.push("series");
        }
        for name in kept {
            let object = named(&objects, name);
            assert_eq!(object.desc.dtype, Dtype::Int8, "{name}");
            assert_eq!(object.data, [200, 255], "{name}");
            assert!(
                object
                    .attributes("netcdf")
                    .contains(&"_Unsigned".to_string())
            );
        }
    }

    let encoded = messages(&file.path, &ConvertOptions::default()).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("out.nc");
    with_files(|| {
        to_netcdf(&encoded[0], &out).unwrap();
        let back = netcdf::open(&out).unwrap();
        let v = back.variable("plain").unwrap();
        assert_eq!(v.get_values::<i8, _>(..).unwrap(), [-56, -1]);
        assert!(matches!(
            v.attribute_value("_Unsigned"),
            Some(Ok(AttributeValue::Str(s))) if s == "true"
        ));
        assert!(matches!(
            v.attribute_value("_FillValue"),
            Some(Ok(AttributeValue::Schar(-1)))
        ));
    });
}
