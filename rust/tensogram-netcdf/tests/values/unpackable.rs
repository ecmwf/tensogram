// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! Float data that `simple_packing` would damage (it holds fill values, NaN or
//! infinity) is stored unpacked, exactly as without `simple_packing`.

use crate::inputs::{NcFile, SPLITS, convert, messages, named, nc_file, packing, warnings_of};
use crate::packing::{assert_identical, assert_packed};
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
