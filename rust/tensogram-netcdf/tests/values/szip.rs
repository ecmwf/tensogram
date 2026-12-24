// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! `szip` takes samples of 32 bits at most: 8-byte variables that are not
//! packed are shuffled before it.

use crate::inputs::{NcFile, SPLITS, convert, messages, named, nc_file, objects_of, packing};
use crate::packing::{assert_identical, assert_packed};
use tensogram::{Dtype, ValidateOptions, validate_message};
use tensogram_netcdf::{ConvertOptions, DataPipeline, NetcdfError};

const PACKED: &[&str] = &["t2m", "msl"];
const EIGHT_BYTES: &[&str] = &["time", "lat", "lon", "msl", "count", "big", "reference"];

fn mixed_types_file() -> NcFile {
    nc_file(|f| {
        f.add_unlimited_dimension("time").unwrap();
        f.add_dimension("lat", 4).unwrap();
        f.add_dimension("lon", 5).unwrap();
        let data = ["time", "lat", "lon"];
        let extents = (0..3, 0..4, 0..5);
        let n = 60_u32;

        let mut v = f.add_variable::<f64>("time", &["time"]).unwrap();
        v.put_attribute("units", "days since 2000-01-01").unwrap();
        v.put_values(&[0.1, 1.2, 2.3], 0..3).unwrap();
        let mut v = f.add_variable::<f64>("lat", &["lat"]).unwrap();
        v.put_values(&[-45.1, -15.2, 15.3, 45.4], ..).unwrap();
        let mut v = f.add_variable::<f64>("lon", &["lon"]).unwrap();
        v.put_values(&[0.1, 72.2, 144.3, 216.4, 288.5], ..).unwrap();

        let mut v = f.add_variable::<f32>("t2m", &data).unwrap();
        let values: Vec<f32> = (0..n).map(|i| 250.0 + i as f32 * 0.37).collect();
        v.put_values(&values, extents.clone()).unwrap();
        let mut v = f.add_variable::<f64>("msl", &data).unwrap();
        let values: Vec<f64> = (0..n).map(|i| 101_000.0 + f64::from(i) * 7.3).collect();
        v.put_values(&values, extents.clone()).unwrap();

        let mut v = f.add_variable::<i64>("count", &data).unwrap();
        let values: Vec<i64> = (0..n).map(|i| i64::MAX - i64::from(i)).collect();
        v.put_values(&values, extents).unwrap();
        let mut v = f.add_variable::<u64>("big", &["lat"]).unwrap();
        v.put_values(&[0, 1, u64::MAX - 1, 7], ..).unwrap();

        // One value of each size.
        let mut v = f.add_variable::<f64>("reference", &[]).unwrap();
        v.put_attribute("units", "hours since 2000-01-01").unwrap();
        v.put_values(&[12.7], ..).unwrap();
        let mut v = f.add_variable::<i32>("member", &[]).unwrap();
        v.put_values(&[7], ..).unwrap();
        let mut v = f.add_variable::<i16>("level", &["lat"]).unwrap();
        v.put_values(&[1, 2, 3, 4], ..).unwrap();
        let mut v = f.add_variable::<i8>("flag", &["lon"]).unwrap();
        v.put_values(&[1, 0, 1, 0, 1], ..).unwrap();
    })
}

#[test]
fn szip_compresses_every_variable_of_a_file_of_mixed_types() {
    let file = mixed_types_file();
    for split_by in SPLITS {
        let options = |pipeline: DataPipeline| ConvertOptions {
            split_by: split_by.clone(),
            pipeline,
            ..Default::default()
        };
        let plain = convert(&file.path, &options(DataPipeline::default()));
        let szip = DataPipeline {
            compression: "szip".to_string(),
            ..Default::default()
        };
        let mut unpacked_szip = Vec::new();
        for encoding in ["none", "simple_packing"] {
            let pipeline = DataPipeline {
                encoding: encoding.to_string(),
                bits: Some(16),
                ..szip.clone()
            };
            let encoded = messages(&file.path, &options(pipeline)).expect("convert");
            for message in &encoded {
                let report = validate_message(message, &ValidateOptions::default());
                assert!(report.issues.is_empty(), "{:?}", report.issues);
            }
            let objects = objects_of(&encoded);
            assert_eq!(objects.len(), plain.len());

            for (object, original) in objects.iter().zip(&plain) {
                let name = object.name.as_str();
                let what = format!("{split_by:?} split, {encoding}, {name}");
                assert_eq!(object.desc.compression, "szip", "{what}");
                let packed = encoding == "simple_packing" && PACKED.contains(&name);
                let shuffled = !packed && EIGHT_BYTES.contains(&name);
                let filter = if shuffled { "shuffle" } else { "none" };
                assert_eq!(object.desc.filter, filter, "{what}");
                if packed {
                    assert_packed(object, original, 16, &what);
                } else {
                    assert_eq!(object.data, original.data, "{what}");
                    assert_eq!(object.base, original.base, "{what}");
                }
            }

            if encoding == "none" {
                unpacked_szip = objects;
            } else {
                for name in ["time", "lat", "lon"] {
                    assert_identical(named(&objects, name), named(&unpacked_szip, name), name);
                }
            }
        }
    }
}

#[test]
fn szip_keeps_the_filter_the_user_chose() {
    let file = mixed_types_file();
    let objects = convert(
        &file.path,
        &ConvertOptions {
            pipeline: DataPipeline {
                filter: "shuffle".to_string(),
                compression: "szip".to_string(),
                ..Default::default()
            },
            ..Default::default()
        },
    );
    for object in &objects {
        assert_eq!(object.desc.filter, "shuffle", "{}", object.name);
    }
}

/// Float32 data along the record dimension, and nothing else.
fn float32_file() -> NcFile {
    nc_file(|f| {
        f.add_unlimited_dimension("time").unwrap();
        f.add_dimension("x", 8).unwrap();
        let mut v = f.add_variable::<f32>("t2m", &["time", "x"]).unwrap();
        let values: Vec<f32> = (0..16_u16).map(|i| 250.0 + f32::from(i) * 0.37).collect();
        v.put_values(&values, (0..2, 0..8)).unwrap();
    })
}

#[test]
fn szip_refuses_other_bit_counts_before_anything_is_converted() {
    for file in [mixed_types_file(), float32_file()] {
        for split_by in SPLITS {
            for (bits, filter) in [(12, "none"), (12, "shuffle"), (20, "none"), (40, "none")] {
                let options = ConvertOptions {
                    split_by: split_by.clone(),
                    pipeline: DataPipeline {
                        filter: filter.to_string(),
                        compression: "szip".to_string(),
                        ..packing(bits)
                    },
                    ..Default::default()
                };
                let what = format!("{split_by:?} split, {bits} bits, filter {filter}");
                let Err(NetcdfError::InvalidData(message)) = messages(&file.path, &options) else {
                    panic!("{what}: not refused as invalid settings");
                };
                for expected in [
                    &format!("values of {bits} bits"),
                    "8, 16, 24 or 32 bits",
                    "zstd, lz4 or blosc2",
                ] {
                    assert!(message.contains(expected), "{what}: {message}");
                }
            }
        }
    }
}

#[test]
fn szip_takes_float32_data_at_every_whole_byte_bit_count() {
    for file in [mixed_types_file(), float32_file()] {
        let plain = convert(&file.path, &ConvertOptions::default());
        for bits in [8, 16, 24, 32] {
            let options = ConvertOptions {
                pipeline: DataPipeline {
                    compression: "szip".to_string(),
                    ..packing(bits)
                },
                ..Default::default()
            };
            let objects = convert(&file.path, &options);
            let what = format!("{bits} bits");
            let t2m = named(&objects, "t2m");
            assert_eq!(t2m.desc.dtype, Dtype::Float32, "{what}");
            assert_eq!(t2m.desc.compression, "szip", "{what}");
            assert_packed(t2m, named(&plain, "t2m"), bits, &what);
        }
    }
}
