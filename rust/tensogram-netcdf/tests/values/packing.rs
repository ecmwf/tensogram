// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! Which variables `simple_packing` packs: float32 and float64 data variables,
//! never coordinates, never integers.

use crate::inputs::{
    NcFile, Object, SPLITS, convert, messages, named, nc_file, packing, warnings_of, with_files,
};
use tensogram::Dtype;
use tensogram_netcdf::{ConvertOptions, DataPipeline, SplitBy, to_netcdf, to_netcdf_messages};

/// Coordinates of every kind the converter knows, by name.
const COORDINATES: &[&str] = &[
    // One dimension, of the same name.
    "time",
    "y",
    "x",
    "lev",
    // Named in `coordinates` or `bounds`.
    "lat",
    "lon",
    "time_bnds",
    // With an `axis` attribute, and one dimension or none.
    "forecast_period",
    "height",
    // Named in `formula_terms`, with one dimension or none.
    "a_coef",
    "b_coef",
    "ap",
    "p0",
    // With latitude, longitude or time units, and one dimension or none.
    "station_lat",
    "station_lon",
    "reference_time",
    "valid_time",
];

/// Float data variables, several of which look like coordinates.
const PACKED: &[&str] = &[
    "temperature",
    "station",
    "air_pressure",
    "wind_from_direction",
    "bearing",
    "ps",
];

const INTEGERS: &[&str] = &["mask", "counts"];

fn ramp32(start: f32, step: f32, n: usize) -> Vec<f32> {
    (0..n).map(|i| start + step * (i as f32) * 1.37).collect()
}

fn ramp64(start: f64, step: f64, n: usize) -> Vec<f64> {
    (0..n).map(|i| start + step * (i as f64) * 1.37).collect()
}

fn mixed_file() -> NcFile {
    nc_file(|f| {
        f.add_unlimited_dimension("time").unwrap();
        for (name, len) in [("y", 3), ("x", 4), ("lev", 2), ("nv", 2), ("station", 2)] {
            f.add_dimension(name, len).unwrap();
        }

        let mut v = f.add_variable::<f64>("time", &["time"]).unwrap();
        v.put_attribute("units", "days since 2000-01-01").unwrap();
        v.put_attribute("bounds", "time_bnds").unwrap();
        v.put_values(&ramp64(0.1, 1.0, 2), 0..2).unwrap();

        let mut v = f.add_variable::<f64>("time_bnds", &["time", "nv"]).unwrap();
        v.put_values(&ramp64(0.3, 0.7, 4), (0..2, 0..2)).unwrap();

        // An integer coordinate, and a scaled one.
        let mut v = f.add_variable::<i32>("y", &["y"]).unwrap();
        v.put_values(&[1, 2, 3], ..).unwrap();
        let mut v = f.add_variable::<i16>("x", &["x"]).unwrap();
        v.put_attribute("scale_factor", 0.1_f64).unwrap();
        v.put_attribute("add_offset", 7.3_f64).unwrap();
        v.put_values(&[11_i16, 29, 31, 47], ..).unwrap();

        let mut v = f.add_variable::<f64>("lev", &["lev"]).unwrap();
        v.put_attribute("formula_terms", "a: a_coef b: b_coef ap: ap p0: p0 ps: ps")
            .unwrap();
        v.put_values(&ramp64(0.11, 0.33, 2), ..).unwrap();

        // The coefficients of the hybrid level.
        for name in ["a_coef", "ap"] {
            let mut v = f.add_variable::<f64>(name, &["lev"]).unwrap();
            v.put_values(&ramp64(0.07, 0.19, 2), ..).unwrap();
        }
        let mut v = f.add_variable::<f32>("b_coef", &["lev"]).unwrap();
        v.put_values(&ramp32(0.13, 0.29, 2), ..).unwrap();
        let mut v = f.add_variable::<f64>("p0", &[]).unwrap();
        v.put_values(&[100_000.3], ..).unwrap();

        for (name, units, start) in [("lat", "degrees_north", 40.1), ("lon", "degrees_east", 3.3)] {
            let mut v = f.add_variable::<f32>(name, &["y", "x"]).unwrap();
            v.put_attribute("units", units).unwrap();
            v.put_values(&ramp32(start, 0.7, 12), ..).unwrap();
        }

        let mut v = f.add_variable::<f64>("forecast_period", &["time"]).unwrap();
        v.put_attribute("axis", "T").unwrap();
        v.put_values(&ramp64(6.1, 6.0, 2), 0..2).unwrap();
        let mut v = f.add_variable::<f32>("height", &[]).unwrap();
        v.put_attribute("axis", "Z").unwrap();
        v.put_values(&[2.3_f32], ..).unwrap();

        let mut v = f.add_variable::<f64>("station_lat", &["station"]).unwrap();
        v.put_attribute("units", "degree_N").unwrap();
        v.put_values(&ramp64(51.1, 0.9, 2), ..).unwrap();
        let mut v = f.add_variable::<f32>("station_lon", &["station"]).unwrap();
        v.put_attribute("units", "degreesE").unwrap();
        v.put_values(&ramp32(-0.9, 0.9, 2), ..).unwrap();
        let mut v = f.add_variable::<f64>("reference_time", &[]).unwrap();
        v.put_attribute("units", "hours since 2000-01-01 00:00:00")
            .unwrap();
        v.put_values(&[12.7_f64], ..).unwrap();
        let mut v = f.add_variable::<f64>("valid_time", &["time"]).unwrap();
        v.put_attribute("units", "seconds since 1970-01-01")
            .unwrap();
        v.put_values(&ramp64(100.7, 3600.0, 2), 0..2).unwrap();

        let data = |f: &mut netcdf::FileMut, name: &str, dims: &[&str], n: usize| {
            let mut v = f.add_variable::<f32>(name, dims).unwrap();
            v.put_attribute("coordinates", "lon lat").unwrap();
            let extents: Vec<netcdf::Extent> = dims
                .iter()
                .map(|d| netcdf::Extent::SliceCount {
                    start: 0,
                    stride: 1,
                    count: match *d {
                        "time" => 2,
                        "y" => 3,
                        "x" => 4,
                        other => panic!("unknown dimension {other}"),
                    },
                })
                .collect();
            v.put_values(&ramp32(271.3, 0.45, n), extents).unwrap();
        };
        data(f, "temperature", &["time", "y", "x"], 24);

        // Named like a dimension, but with two dimensions: data.
        let mut v = f.add_variable::<f64>("station", &["station", "x"]).unwrap();
        v.put_values(&ramp64(5.5, 1.1, 8), ..).unwrap();

        // A `standard_name` alone does not make a coordinate.
        let mut v = f.add_variable::<f64>("air_pressure", &["x"]).unwrap();
        v.put_attribute("standard_name", "air_pressure").unwrap();
        v.put_attribute("units", "Pa").unwrap();
        v.put_values(&ramp64(101_300.5, 11.0, 4), ..).unwrap();

        // Plain degrees are neither latitude nor longitude.
        let mut v = f
            .add_variable::<f32>("wind_from_direction", &["time", "y", "x"])
            .unwrap();
        v.put_attribute("units", "degrees").unwrap();
        v.put_values(&ramp32(1.5, 7.0, 24), (0..2, 0..3, 0..4))
            .unwrap();
        let mut v = f.add_variable::<f32>("bearing", &["x"]).unwrap();
        v.put_attribute("units", "degrees").unwrap();
        v.put_values(&ramp32(11.5, 17.0, 4), ..).unwrap();

        // Named in `formula_terms`, but with more than one dimension: data.
        data(f, "ps", &["time", "y", "x"], 24);

        let mut v = f.add_variable::<i8>("mask", &["y", "x"]).unwrap();
        v.put_values(&[1_i8; 12], ..).unwrap();
        let mut v = f.add_variable::<i32>("counts", &["time"]).unwrap();
        v.put_values(&[5, 6], 0..2).unwrap();
    })
}

fn pipelines() -> (DataPipeline, DataPipeline) {
    let without = DataPipeline {
        filter: "shuffle".to_string(),
        compression: "zstd".to_string(),
        ..Default::default()
    };
    let with = DataPipeline {
        encoding: "simple_packing".to_string(),
        bits: Some(24),
        ..without.clone()
    };
    (without, with)
}

pub(crate) fn assert_identical(packed: &Object, unpacked: &Object, what: &str) {
    assert_eq!(
        format!("{:?}", packed.desc),
        format!("{:?}", unpacked.desc),
        "{what}: descriptor"
    );
    // Compared as text: a `_FillValue` of NaN is not equal to itself.
    assert_eq!(
        format!("{:?}", packed.base),
        format!("{:?}", unpacked.base),
        "{what}: attributes"
    );
    assert_eq!(packed.data, unpacked.data, "{what}: values");
}

pub(crate) fn assert_packed(packed: &Object, unpacked: &Object, bits: u32, what: &str) {
    // szip takes each value from whole bytes, which other bit counts than
    // these do not fill.
    let encoding = if packed.desc.compression == "szip" && !bits.is_multiple_of(8) {
        "simple_packing_aligned"
    } else {
        "simple_packing"
    };
    assert_eq!(packed.desc.encoding, encoding, "{what}: encoding");
    assert_eq!(packed.desc.dtype, unpacked.desc.dtype, "{what}: dtype");
    assert_eq!(packed.desc.shape, unpacked.desc.shape, "{what}: shape");
    assert_eq!(
        format!("{:?}", packed.base),
        format!("{:?}", unpacked.base),
        "{what}: attributes"
    );
    let (values, expected) = (packed.floats(), unpacked.floats());
    assert_eq!(values.len(), expected.len(), "{what}: length");
    let min = expected.iter().copied().fold(f64::INFINITY, f64::min);
    let max = expected.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for (value, expected) in values.iter().zip(&expected) {
        let step = (max - min) / f64::from(1_u32 << (bits - 1));
        let bound = step + expected.abs() * f64::from(f32::EPSILON);
        assert!(
            (value - expected).abs() <= bound,
            "{what}: {value} is further than {bound} from {expected}"
        );
    }
}

#[test]
fn simple_packing_packs_float_data_and_nothing_else_in_every_split_mode() {
    let file = mixed_file();
    let (without, with) = pipelines();
    for split_by in SPLITS {
        let options = |pipeline: &DataPipeline| ConvertOptions {
            split_by: split_by.clone(),
            cf: true,
            pipeline: pipeline.clone(),
            ..Default::default()
        };
        let plain = convert(&file.path, &options(&without));
        let packed = convert(&file.path, &options(&with));
        assert_eq!(packed.len(), plain.len());

        let mut seen = std::collections::BTreeSet::new();
        for (p, u) in packed.iter().zip(&plain) {
            assert_eq!((&p.name, p.message), (&u.name, u.message));
            let name = p.name.as_str();
            let what = format!("{split_by:?} split, {name}");
            seen.insert(name.to_string());
            if PACKED.contains(&name) {
                assert_packed(p, u, 24, &what);
            } else {
                assert!(
                    COORDINATES.contains(&name) || INTEGERS.contains(&name),
                    "{what}: unexpected variable"
                );
                assert_identical(p, u, &what);
            }
        }
        assert_eq!(
            seen.len(),
            COORDINATES.len() + PACKED.len() + INTEGERS.len(),
            "{split_by:?} split: {seen:?}"
        );
    }
}

#[test]
fn a_file_with_float32_coordinates_and_data_packs_only_the_data() {
    let file = nc_file(|f| {
        f.add_dimension("lat", 3).unwrap();
        f.add_dimension("lon", 4).unwrap();
        let mut v = f.add_variable::<f32>("lat", &["lat"]).unwrap();
        v.put_values(&ramp32(-33.3, 17.0, 3), ..).unwrap();
        let mut v = f.add_variable::<f32>("lon", &["lon"]).unwrap();
        v.put_values(&ramp32(0.1, 33.0, 4), ..).unwrap();
        let mut v = f.add_variable::<f32>("t2m", &["lat", "lon"]).unwrap();
        v.put_values(&ramp32(250.0, 3.0, 12), ..).unwrap();
    });
    let plain = convert(&file.path, &ConvertOptions::default());
    let packed = convert(
        &file.path,
        &ConvertOptions {
            pipeline: packing(24),
            ..Default::default()
        },
    );
    assert_identical(named(&packed, "lat"), named(&plain, "lat"), "lat");
    assert_identical(named(&packed, "lon"), named(&plain, "lon"), "lon");
    assert_eq!(named(&packed, "t2m").desc.dtype, Dtype::Float32);
    assert_packed(named(&packed, "t2m"), named(&plain, "t2m"), 24, "t2m");
}

#[test]
fn each_integer_data_variable_is_warned_about_once_per_file() {
    let file = mixed_file();
    for split_by in SPLITS {
        let warnings = warnings_of(&file.path, &split_by, "simple_packing");
        assert_eq!(
            warnings.len(),
            INTEGERS.len(),
            "{split_by:?}: {warnings:#?}"
        );
        for name in INTEGERS {
            let about: Vec<_> = warnings
                .iter()
                .filter(|w| w.contains(&format!("'{name}'")))
                .collect();
            assert_eq!(about.len(), 1, "{split_by:?}, {name}: {warnings:#?}");
            assert!(about[0].contains("simple_packing"), "{}", about[0]);
            assert!(about[0].contains("unpacked"), "{}", about[0]);
        }
        let without = warnings_of(&file.path, &split_by, "none");
        assert!(without.is_empty(), "{split_by:?}: {without:#?}");
    }
}

#[test]
fn a_record_split_warns_once_about_a_variable_it_skips() {
    let file = nc_file(|f| {
        f.add_unlimited_dimension("time").unwrap();
        let mut v = f.add_variable::<f64>("v", &["time"]).unwrap();
        v.put_values(&[1.0, 2.0, 3.0], 0..3).unwrap();
        f.add_string_variable("labels", &["time"]).unwrap();
    });
    let warnings = warnings_of(&file.path, &SplitBy::Record, "none");
    assert_eq!(warnings.len(), 1, "{warnings:#?}");
    assert!(warnings[0].contains("'labels'"), "{}", warnings[0]);
}

#[test]
fn packed_float32_data_and_exact_coordinates_go_back_to_netcdf() {
    let file = mixed_file();
    let (_, with) = pipelines();
    for split_by in [SplitBy::File, SplitBy::Variable] {
        let options = ConvertOptions {
            split_by: split_by.clone(),
            pipeline: with.clone(),
            ..Default::default()
        };
        let messages = messages(&file.path, &options).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("out.nc");
        with_files(|| match messages.as_slice() {
            [message] => to_netcdf(message, &out),
            _ => {
                let refs: Vec<&[u8]> = messages.iter().map(Vec::as_slice).collect();
                to_netcdf_messages(&refs, &out)
            }
        })
        .unwrap();

        let source = convert(&file.path, &ConvertOptions::default());
        let back = convert(&out, &ConvertOptions::default());
        assert_eq!(source.len(), back.len());
        for original in &source {
            let name = original.name.as_str();
            let returned = named(&back, name);
            assert_eq!(returned.desc.dtype, original.desc.dtype, "{name}");
            assert_eq!(returned.desc.shape, original.desc.shape, "{name}");
            if PACKED.contains(&name) {
                for (a, b) in returned.floats().iter().zip(original.floats()) {
                    assert!((a - b).abs() < 0.01, "{name}: {a} != {b}");
                }
            } else {
                assert_eq!(returned.data, original.data, "{name}");
            }
        }
    }
}
