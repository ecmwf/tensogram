// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! Data that cannot be packed (packing would damage its fill values, NaN or
//! infinity, or cannot hold its values at all) is stored unpacked, exactly as
//! without `simple_packing`.

use crate::inputs::{NcFile, SPLITS, convert, messages, named, nc_file, packing, warnings_of};
use crate::packing::{assert_identical, assert_packed};
use netcdf::AttributeValue;
use tensogram_netcdf::{ConvertOptions, DataPipeline, SplitBy};

/// The NetCDF default fill value of `float` and of `double`.
const DEFAULT_FILL: f32 = 9.969_21e36;

/// Data that must not be packed, with a word of the reason.
const DAMAGED: &[(&str, &str)] = &[
    ("fill_1e20", "_FillValue"),
    ("own_missing_value", "missing_value"),
    ("one_of_missing_values", "missing_value"),
    ("double_missing_on_float", "missing_value"),
    ("default_float", "default fill value"),
    ("never_written", "default fill value"),
    ("default_beside_missing_value", "default fill value"),
    ("nan", "NaN"),
    ("nan_fill", "NaN"),
    ("unpacked_with_gap", "NaN"),
];

/// Data that only has the attributes, without such points.
const SAFE: &[&str] = &[
    "unused_fill",
    "unused_missing_values",
    "unpacked_without_gap",
    "series",
];

fn floats_file() -> NcFile {
    nc_file(|f| {
        f.add_unlimited_dimension("time").unwrap();
        f.add_dimension("n", 3).unwrap();

        macro_rules! variable {
            ($t:ty, $name:expr, [$(($attribute:expr, $value:expr)),*], $values:expr) => {{
                let mut v = f.add_variable::<$t>($name, &["n"]).unwrap();
                $(v.put_attribute($attribute, $value).unwrap();)*
                v.put_values(&$values, 0..$values.len()).unwrap();
            }};
        }

        variable!(
            f32,
            "fill_1e20",
            [("_FillValue", 1e20_f32)],
            [250.0, 260.0, 1e20]
        );
        variable!(
            f64,
            "own_missing_value",
            [("missing_value", -999.0_f64)],
            [250.0, -999.0, 270.0]
        );
        variable!(
            f32,
            "one_of_missing_values",
            [("missing_value", vec![-999.0_f32, -998.0])],
            [250.0, -998.0, 270.0]
        );
        // 1e20 in float32 is not 1e20 in float64.
        variable!(
            f32,
            "double_missing_on_float",
            [("missing_value", 1e20_f64)],
            [1e20, 2.0, 3.0]
        );
        variable!(f32, "default_float", [], [250.0, DEFAULT_FILL, 270.0]);
        // The last point is left to the library, which fills it.
        variable!(f64, "never_written", [], [250.0, 260.0]);
        variable!(
            f64,
            "default_beside_missing_value",
            [("missing_value", -1.0_f64)],
            [250.0, 260.0, f64::from(DEFAULT_FILL)]
        );
        variable!(f32, "nan", [], [250.0, f32::NAN, 270.0]);
        variable!(
            f64,
            "nan_fill",
            [("_FillValue", f64::NAN)],
            [250.0, f64::NAN, 270.0]
        );
        variable!(
            i16,
            "unpacked_with_gap",
            [("scale_factor", 0.5_f64), ("_FillValue", -1_i16)],
            [1, -1, 3]
        );

        variable!(
            f32,
            "unused_fill",
            [("_FillValue", 1e20_f32)],
            [250.0, 260.0, 270.0]
        );
        variable!(
            f64,
            "unused_missing_values",
            [("missing_value", vec![-999.0_f64, f64::NAN])],
            [250.0, 260.0, 270.0]
        );
        variable!(
            i16,
            "unpacked_without_gap",
            [("scale_factor", 0.5_f64), ("_FillValue", -1_i16)],
            [1, 2, 3]
        );

        let mut v = f.add_variable::<f64>("series", &["time"]).unwrap();
        v.put_values(&[1.5, 2.5], 0..2).unwrap();
    })
}

fn options(split_by: &SplitBy, pipeline: DataPipeline) -> ConvertOptions {
    ConvertOptions {
        split_by: split_by.clone(),
        cf: true,
        pipeline,
        ..Default::default()
    }
}

#[test]
fn data_that_packing_would_damage_is_stored_as_without_packing() {
    let file = floats_file();
    for split_by in SPLITS {
        let plain = convert(&file.path, &options(&split_by, DataPipeline::default()));
        let packed = convert(&file.path, &options(&split_by, packing(24)));
        assert_eq!(packed.len(), plain.len());
        for (p, u) in packed.iter().zip(&plain) {
            assert_eq!((&p.name, p.message), (&u.name, u.message));
            let name = p.name.as_str();
            let what = format!("{split_by:?} split, {name}");
            if SAFE.contains(&name) {
                assert_packed(p, u, 24, &what);
            } else {
                assert!(DAMAGED.iter().any(|(n, _)| *n == name), "{what}");
                assert_identical(p, u, &what);
            }
        }

        let warnings = warnings_of(&file.path, &split_by, "simple_packing");
        assert_eq!(warnings.len(), DAMAGED.len(), "{split_by:?}: {warnings:#?}");
        for (name, reason) in DAMAGED {
            let about: Vec<_> = warnings
                .iter()
                .filter(|w| w.contains(&format!("'{name}'")))
                .collect();
            assert_eq!(about.len(), 1, "{split_by:?}, {name}: {warnings:#?}");
            assert!(about[0].contains("unpacked"), "{}", about[0]);
            assert!(about[0].contains(reason), "{reason}: {}", about[0]);
        }
    }
}

#[test]
fn a_record_split_packs_the_records_without_missing_points() {
    let file = nc_file(|f| {
        f.add_unlimited_dimension("time").unwrap();
        f.add_dimension("n", 2).unwrap();
        let mut v = f.add_variable::<f32>("t", &["time", "n"]).unwrap();
        v.put_attribute("_FillValue", 1e20_f32).unwrap();
        v.put_values(&[1.0, 2.0, 3.0, 1e20, 1e20, 6.0], (0..3, 0..2))
            .unwrap();
    });
    let objects = convert(&file.path, &options(&SplitBy::Record, packing(16)));
    let encodings: Vec<&str> = objects.iter().map(|o| o.desc.encoding.as_str()).collect();
    assert_eq!(encodings, ["simple_packing", "none", "none"]);
    assert_eq!(objects[1].floats(), [3.0, f64::from(1e20_f32)]);

    let warnings = warnings_of(&file.path, &SplitBy::Record, "simple_packing");
    assert_eq!(warnings.len(), 1, "{warnings:#?}");
    assert!(warnings[0].contains("'t'"), "{}", warnings[0]);
}

#[test]
fn infinity_is_treated_as_without_packing() {
    let file = nc_file(|f| {
        f.add_dimension("n", 3).unwrap();
        let mut v = f.add_variable::<f64>("t", &["n"]).unwrap();
        v.put_values(&[1.0, f64::INFINITY, 3.0], ..).unwrap();
    });
    let refused = |pipeline| {
        messages(&file.path, &options(&SplitBy::File, pipeline))
            .unwrap_err()
            .to_string()
    };
    assert_eq!(refused(packing(16)), refused(DataPipeline::default()));

    let allowing_inf = |pipeline| {
        let mut options = options(&SplitBy::File, pipeline);
        options.encode_options.allow_inf = true;
        options
    };
    let plain = convert(&file.path, &allowing_inf(DataPipeline::default()));
    let packed = convert(&file.path, &allowing_inf(packing(16)));
    assert_identical(named(&packed, "t"), named(&plain, "t"), "t");

    let warnings = warnings_of(&file.path, &SplitBy::File, "simple_packing");
    assert_eq!(warnings.len(), 1, "{warnings:#?}");
    assert!(warnings[0].contains("infinity"), "{}", warnings[0]);
}

/// Every variable of `file` but those of `packed` is stored as without
/// `simple_packing`, with one warning that says `reason`, in every split mode.
/// So is a coordinate `n`, without a warning.
fn assert_stored_as_without_packing(file: &NcFile, packed: &[&str], reasons: &[(&str, &str)]) {
    for split_by in SPLITS {
        let plain = convert(&file.path, &options(&split_by, DataPipeline::default()));
        let objects = convert(&file.path, &options(&split_by, packing(16)));
        assert_eq!(objects.len(), plain.len());
        for (p, u) in objects.iter().zip(&plain) {
            assert_eq!((&p.name, p.message), (&u.name, u.message));
            let name = p.name.as_str();
            let what = format!("{split_by:?} split, {name}");
            if packed.contains(&name) {
                assert_packed(p, u, 16, &what);
            } else {
                let warned = reasons.iter().any(|(n, _)| *n == name);
                assert!(warned || name == "n", "{what}");
                assert_identical(p, u, &what);
            }
        }

        let warnings = warnings_of(&file.path, &split_by, "simple_packing");
        assert_eq!(warnings.len(), reasons.len(), "{split_by:?}: {warnings:#?}");
        for (name, reason) in reasons {
            let about: Vec<_> = warnings
                .iter()
                .filter(|w| w.contains(&format!("'{name}'")))
                .collect();
            assert_eq!(about.len(), 1, "{split_by:?}, {name}: {warnings:#?}");
            assert!(about[0].contains(reason), "{reason}: {}", about[0]);
        }
    }
}

/// An unlimited dimension `time` with a variable `series`, which is packed.
fn add_records(f: &mut netcdf::FileMut) {
    f.add_unlimited_dimension("time").unwrap();
    let mut v = f.add_variable::<f64>("series", &["time"]).unwrap();
    v.put_values(&[1.5, 2.5], 0..2).unwrap();
}

macro_rules! scaled {
    ($f:ident, $t:ty, $name:expr, [$(($attribute:expr, $value:expr)),*], $values:expr) => {{
        let mut v = $f.add_variable::<$t>($name, &["n"]).unwrap();
        v.put_attribute("scale_factor", 0.5_f64).unwrap();
        $(v.put_attribute($attribute, $value).unwrap();)*
        let values: &[$t] = &$values;
        v.put_values(values, 0..values.len()).unwrap();
    }};
}

#[test]
fn a_default_fill_value_is_looked_for_before_scaling() {
    // Without `_FillValue`, the points never written hold the default fill
    // value of the stored type, which scales like data.
    let file = nc_file(|f| {
        add_records(f);
        f.add_dimension("n", 3).unwrap();
        scaled!(f, i16, "short", [], [1, -32767, 3]);
        scaled!(f, u16, "ushort", [], [1, 65535, 3]);
        scaled!(f, i32, "int", [], [1, -2_147_483_647, 3]);
        scaled!(f, u32, "uint", [], [1, 4_294_967_295, 3]);
        scaled!(f, i64, "int64", [], [1, -9_223_372_036_854_775_806, 3]);
        scaled!(f, u64, "uint64", [], [1, 18_446_744_073_709_551_614, 3]);
        scaled!(f, f32, "float", [], [1.0, DEFAULT_FILL, 3.0]);
        scaled!(f, f64, "double", [], [1.0, f64::from(DEFAULT_FILL), 3.0]);
        // The library fills a signed variable as signed, whatever it means.
        scaled!(
            f,
            i16,
            "unsigned_short",
            [("_Unsigned", "true")],
            [1, -32767, 3]
        );
        scaled!(
            f,
            i16,
            "with_missing_value",
            [("missing_value", -1_i16)],
            [1, -32767, 3]
        );
        // The last point is left to the library, which fills it.
        scaled!(f, i16, "never_written", [], [1, 2]);

        scaled!(f, i8, "byte", [], [1, -127, 3]);
        scaled!(f, u8, "ubyte", [], [1, 255, 3]);
        scaled!(
            f,
            i8,
            "unsigned_byte",
            [("_Unsigned", "true")],
            [1, -127, 3]
        );
        // The neighbours of the default fill values are data like any other.
        scaled!(f, i8, "other_bytes", [], [-128, -126, 127]);
        scaled!(f, u8, "other_ubytes", [], [0, 1, 254]);
        scaled!(
            f,
            i8,
            "own_byte_fill",
            [("_FillValue", -1_i8)],
            [1, -127, 3]
        );
        // With a `_FillValue`, the library fills with that one.
        scaled!(f, i16, "own_fill", [("_FillValue", -1_i16)], [1, -32767, 3]);
        scaled!(f, i16, "written", [], [1, 2, 3]);
    });
    let reasons = [
        "short",
        "ushort",
        "int",
        "uint",
        "int64",
        "uint64",
        "float",
        "double",
        "unsigned_short",
        "with_missing_value",
        "never_written",
        "byte",
        "ubyte",
        "unsigned_byte",
    ]
    .map(|name| (name, "default fill value"));
    let packed = [
        "series",
        "other_bytes",
        "other_ubytes",
        "own_byte_fill",
        "own_fill",
        "written",
    ];
    assert_stored_as_without_packing(&file, &packed, &reasons);

    // The values stay the scaled numbers: no point becomes NaN.
    let objects = convert(&file.path, &options(&SplitBy::File, packing(16)));
    assert_eq!(named(&objects, "short").floats(), [0.5, -16383.5, 1.5]);
}

#[test]
fn a_variable_with_an_unusable_attribute_is_never_packed() {
    let file = nc_file(|f| {
        f.add_unlimited_dimension("time").unwrap();
        f.add_dimension("n", 2).unwrap();
        for (name, dim) in [("fixed", "n"), ("series", "time")] {
            let mut v = f
                .add_variable::<f32>(&format!("{name}_float"), &[dim])
                .unwrap();
            v.put_attribute("scale_factor", "0.5").unwrap();
            v.put_values(&[1.1_f32, 2.2], 0..2).unwrap();

            let mut v = f
                .add_variable::<f64>(&format!("{name}_double"), &[dim])
                .unwrap();
            v.put_attribute("add_offset", AttributeValue::Doubles(vec![1.0, 2.0]))
                .unwrap();
            v.put_values(&[1.1, 2.2], 0..2).unwrap();

            let mut v = f
                .add_variable::<i16>(&format!("{name}_short"), &[dim])
                .unwrap();
            v.put_attribute("scale_factor", f64::NAN).unwrap();
            v.put_values(&[1_i16, 2], 0..2).unwrap();
        }
        let mut v = f.add_variable::<f64>("sound", &["n"]).unwrap();
        v.put_values(&[1.5, 2.5], ..).unwrap();
    });
    let reasons = [
        ("fixed_float", "scale_factor"),
        ("fixed_double", "add_offset"),
        ("fixed_short", "scale_factor"),
        ("series_float", "scale_factor"),
        ("series_double", "add_offset"),
        ("series_short", "scale_factor"),
    ];
    assert_stored_as_without_packing(&file, &["sound"], &reasons);
}

#[test]
fn values_that_simple_packing_cannot_hold_do_not_stop_the_conversion() {
    // Just inside a type, but rounding to 16 bits lifts the largest out of it.
    let near_float32 = [2.0_f32.powi(112), f32::MAX, 1e38];
    let near_float64 = [2.0_f64.powi(1008), f64::MAX, 1e308];
    let file = nc_file(|f| {
        add_records(f);
        f.add_dimension("n", 3).unwrap();
        let mut v = f.add_variable::<f32>("float_limit", &["n"]).unwrap();
        v.put_values(&near_float32, ..).unwrap();
        for (name, values) in [
            ("double_limit", near_float64),
            // No scale factor fits these ranges.
            ("too_wide", [-f64::MAX, 0.0, f64::MAX]),
            ("too_narrow", [0.0, 5e-324, 0.0]),
        ] {
            let mut v = f.add_variable::<f64>(name, &["n"]).unwrap();
            v.put_values(&values, ..).unwrap();
        }
        let mut v = f.add_variable::<f32>("sound", &["n"]).unwrap();
        v.put_values(&[0.0_f32, 1.0, f32::MAX / 2.0], ..).unwrap();
    });
    let reasons = ["float_limit", "double_limit", "too_wide", "too_narrow"]
        .map(|name| (name, "cannot be packed with 16 bits"));
    assert_stored_as_without_packing(&file, &["series", "sound"], &reasons);
}

#[test]
fn a_fill_attribute_that_cannot_be_used_stops_packing_without_scaling_too() {
    let file = nc_file(|f| {
        add_records(f);
        f.add_dimension("n", 3).unwrap();
        let text = |v: &mut netcdf::VariableMut<'_>| {
            v.put_attribute("missing_value", "-999").unwrap();
        };
        // A coordinate, which needs no warning.
        let mut v = f.add_variable::<f64>("n", &["n"]).unwrap();
        text(&mut v);
        v.put_values(&[1.0, 2.0, 3.0], ..).unwrap();

        let mut v = f.add_variable::<f32>("with_points", &["n"]).unwrap();
        text(&mut v);
        v.put_values(&[250.5_f32, -999.0, 270.5], ..).unwrap();
        let mut v = f.add_variable::<f64>("without_points", &["n"]).unwrap();
        text(&mut v);
        v.put_values(&[250.5, 260.5, 270.5], ..).unwrap();
        // A netCDF-4 string, not an array of characters.
        let mut v = f.add_variable::<f64>("string", &["n"]).unwrap();
        v.put_attribute("missing_value", AttributeValue::Strs(vec!["-999".into()]))
            .unwrap();
        v.put_values(&[250.5, -999.0, 270.5], ..).unwrap();
        let mut v = f.add_variable::<i16>("integer", &["n"]).unwrap();
        text(&mut v);
        v.put_values(&[1_i16, 2, 3], ..).unwrap();
        let mut v = f.add_variable::<f32>("of_the_records", &["time"]).unwrap();
        text(&mut v);
        v.put_values(&[250.5_f32, -999.0], 0..2).unwrap();
    });
    let reasons = [
        "with_points",
        "without_points",
        "string",
        "integer",
        "of_the_records",
    ]
    .map(|name| (name, "its attribute 'missing_value' is text"));
    assert_stored_as_without_packing(&file, &["series"], &reasons);
}

/// A file in which no variable would be packed, with no record yet.
fn file_with_nothing_to_pack() -> NcFile {
    nc_file(|f| {
        f.add_unlimited_dimension("time").unwrap();
        f.add_dimension("n", 2).unwrap();
        let mut v = f.add_variable::<f64>("n", &["n"]).unwrap();
        v.put_values(&[1.0, 2.0], ..).unwrap();
        let mut v = f.add_variable::<i32>("counts", &["n"]).unwrap();
        v.put_values(&[1, 2], ..).unwrap();
    })
}

#[test]
fn settings_that_cannot_pack_are_an_error_whatever_the_variables() {
    let file = file_with_nothing_to_pack();
    let szip = |bits| DataPipeline {
        compression: "szip".to_string(),
        ..packing(bits)
    };
    for split_by in SPLITS {
        for (pipeline, part) in [
            (packing(0), "1 to 64 bits per value, not 0"),
            (packing(65), "1 to 64 bits per value, not 65"),
            // More than szip takes.
            (szip(40), "szip"),
        ] {
            let message = messages(&file.path, &options(&split_by, pipeline))
                .unwrap_err()
                .to_string();
            assert!(message.contains(part), "{split_by:?}, {part}: {message}");
        }
        // Without `simple_packing` the bits mean nothing.
        let unused = DataPipeline {
            bits: Some(65),
            ..Default::default()
        };
        messages(&file.path, &options(&split_by, unused)).expect("bits without packing");
    }
}

#[test]
fn every_bit_count_from_1_to_64_is_accepted() {
    let file = file_with_nothing_to_pack();
    for bits in 1..=64 {
        let shuffled = DataPipeline {
            filter: "shuffle".to_string(),
            compression: "zstd".to_string(),
            ..packing(bits)
        };
        for pipeline in [packing(bits), shuffled] {
            messages(&file.path, &options(&SplitBy::File, pipeline))
                .unwrap_or_else(|e| panic!("{bits} bits: {e}"));
        }
    }
}
