// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! Missing points: NaN in Tensogram, a bitmap in the rebuilt GRIB message.
//!
//! `testdata/make_small.py` says what the small fixtures hold.

use std::path::{Path, PathBuf};

use ciborium::Value as CborValue;
use tensogram::{DataObjectDescriptor, DecodeOptions, EncodeOptions, GlobalMetadata};
use tensogram_grib::{
    ConvertOptions, DataPipeline, GribError, Grouping, convert_grib_buffer, convert_grib_file,
    to_grib,
};

/// Fixtures with the values 0, 1, 2 and so on, and every seventh point from the
/// fourth missing: name, number of points.
const EVERY_SEVENTH: &[(&str, usize)] = &[
    ("small_bitmap.grib2", 496),
    ("reduced_o8_bitmap.grib1", 544),
    ("reduced_o8_bitmap.grib2", 544),
    ("missing_ieee.grib2", 496),
    ("missing_complex.grib2", 496),
    ("missing_spatial.grib2", 496),
];

fn testdata(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("testdata")
        .join(name)
}

type Objects = Vec<(DataObjectDescriptor, Vec<u8>)>;

fn decode(message: &[u8]) -> (GlobalMetadata, Objects) {
    tensogram::decode(message, &DecodeOptions::default()).expect("decode")
}

fn convert(name: &str) -> Vec<u8> {
    let mut messages = convert_grib_file(&testdata(name), &ConvertOptions::default()).expect(name);
    assert_eq!(messages.len(), 1);
    messages.remove(0)
}

fn floats(payload: &[u8]) -> Vec<f64> {
    payload
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect()
}

fn values(message: &[u8]) -> Vec<f64> {
    floats(&decode(message).1[0].1)
}

/// Compare values of which some are NaN.
#[track_caller]
fn assert_same(found: &[f64], wanted: impl IntoIterator<Item = f64>, what: &str) {
    let wanted: Vec<f64> = wanted.into_iter().collect();
    assert_eq!(found.len(), wanted.len(), "{what}: number of values");
    for (i, (&found, &wanted)) in found.iter().zip(&wanted).enumerate() {
        assert!(
            found == wanted || (found.is_nan() && wanted.is_nan()),
            "{what}: point {i} is {found}, not {wanted}"
        );
    }
}

fn every_seventh(points: usize) -> impl Iterator<Item = f64> {
    (0..points).map(|i| if i % 7 == 3 { f64::NAN } else { i as f64 })
}

/// The number of points that a GRIB message marks in its bitmap, `None`
/// without a bitmap.
fn marked_in_bitmap(grib: &[u8]) -> Option<i64> {
    let message = eccodes::GribMessage::from_bytes(grib).expect("GRIB message");
    let present = message.get::<i64>("bitmapPresent").expect("bitmapPresent") == 1;
    present.then(|| {
        message
            .get::<i64>("numberOfMissing")
            .expect("numberOfMissing")
    })
}

/// `message` with the values of its first object changed by `change`.
fn with_values(message: &[u8], change: impl FnOnce(&mut Vec<f64>)) -> Vec<u8> {
    let (mut meta, mut objects) = decode(message);
    let (descriptor, payload) = &mut objects[0];
    let mut changed = floats(payload);
    change(&mut changed);
    let payload: Vec<u8> = changed.iter().flat_map(|v| v.to_le_bytes()).collect();
    // The encoder describes the masks of the values it is given.
    descriptor.masks = None;
    meta.base[0].remove("_reserved_");
    meta.reserved.clear();
    let options = EncodeOptions {
        allow_nan: true,
        ..EncodeOptions::default()
    };
    tensogram::encode(&meta, &[(descriptor, &payload)], &options).expect("encode")
}

#[test]
fn missing_points_are_nan() {
    for &(name, points) in EVERY_SEVENTH {
        for grouping in [Grouping::MergeAll, Grouping::OneToOne] {
            let options = ConvertOptions {
                grouping,
                ..ConvertOptions::default()
            };
            let messages = convert_grib_file(&testdata(name), &options).expect(name);
            assert_same(&values(&messages[0]), every_seventh(points), name);
        }
    }
    let all = convert("missing_all.grib2");
    assert_same(&values(&all), [f64::NAN; 496], "missing_all");
}

/// The value that ecCodes puts at missing points unless told otherwise is a
/// value like any other.
#[test]
fn value_9999_is_not_a_missing_point() {
    let found = values(&convert("missing_and_9999.grib2"));
    let wanted = every_seventh(496).enumerate();
    let wanted = wanted.map(|(i, v)| if i == 0 { 9999.0 } else { v });
    assert_same(&found, wanted, "missing_and_9999");

    let found = values(&convert("bitmap_full_9999.grib2"));
    let wanted = (0..496).map(|i| if i == 0 { 9999.0 } else { f64::from(i) });
    assert_same(&found, wanted, "bitmap_full_9999");
}

/// ecCodes does not compare the bitmap with the grid: it reads past a short one
/// into the data, and takes what it finds there for points.
#[test]
fn message_with_a_bitmap_that_does_not_fit_is_refused() {
    let short = "its bitmap holds 248 bits for 496 points";
    let count = "its bitmap marks 424 points and its data section codes 425 values";
    for (name, why) in [
        ("short_bitmap.grib2", short),
        ("short_bitmap.grib1", short),
        ("wrong_count.grib2", count),
        ("predetermined_bitmap.grib2", "bitmap 5 of its centre"),
    ] {
        match convert_grib_file(&testdata(name), &ConvertOptions::default()) {
            Err(GribError::InvalidData(text)) => {
                assert!(
                    text.contains("message 1") && text.contains(why),
                    "{name}: {text}"
                );
            }
            other => panic!("{name}: expected InvalidData, got {other:?}"),
        }
    }
}

/// A field may take over the bitmap of the field before it.
#[test]
fn field_with_the_bitmap_of_the_field_before_it_has_the_same_missing_points() {
    let path = testdata("multi_field_bitmap.grib2");
    let messages = convert_grib_file(&path, &ConvertOptions::default()).expect("convert");
    let (_, objects) = decode(&messages[0]);
    assert_eq!(objects.len(), 2);
    for (_, payload) in &objects {
        assert_same(&floats(payload), every_seventh(496), "multi_field_bitmap");
    }
}

/// A value that packing rounds to 9999 is a value under a bitmap too.
#[test]
fn to_grib_keeps_a_value_that_packs_to_9999() {
    let message = with_values(&convert("two_bits.grib2"), |values| values[1] = 9999.25);
    let grib = to_grib(&message).expect("to_grib");
    assert_eq!(marked_in_bitmap(&grib), Some(71));
    let back = convert_grib_buffer(grib, &ConvertOptions::default()).expect("convert");
    let found = values(&back[0]);
    // Two bits give steps of one.
    assert_eq!(found[1], 9999.0);
    assert!(found[3].is_nan() && !found[0].is_nan());
}

#[test]
fn only_fields_with_missing_points_carry_a_mask() {
    let input = [
        "small.grib2",
        "small_bitmap.grib2",
        "bitmap_full_9999.grib2",
    ]
    .map(|name| std::fs::read(testdata(name)).expect(name))
    .concat();
    let messages = convert_grib_buffer(input, &ConvertOptions::default()).expect("convert");
    let (_, objects) = decode(&messages[0]);
    let masked: Vec<_> = objects.iter().map(|(d, _)| d.masks.is_some()).collect();
    assert_eq!(masked, [false, true, false]);
}

/// The statistics that ecCodes computes leave out the missing points, and only
/// them: a value of 9999 counts.
#[test]
fn statistics_leave_out_the_missing_points() {
    let options = ConvertOptions {
        preserve_all_keys: true,
        ..ConvertOptions::default()
    };
    for (name, min, max) in [
        ("small_bitmap.grib2", 0.0, 495.0),
        ("missing_and_9999.grib2", 1.0, 9999.0),
        ("bitmap_full_9999.grib2", 1.0, 9999.0),
    ] {
        let messages = convert_grib_file(&testdata(name), &options).expect(name);
        let (meta, _) = decode(&messages[0]);
        let section = |map: &CborValue, key: &str| {
            map.as_map()
                .expect("map")
                .iter()
                .find(|(k, _)| k.as_text() == Some(key))
                .map(|(_, v)| v.clone())
                .unwrap_or_else(|| panic!("{name}: no {key}"))
        };
        let statistics = section(&meta.base[0]["grib"], "statistics");
        assert_eq!(section(&statistics, "max").as_float(), Some(max), "{name}");
        assert_eq!(section(&statistics, "min").as_float(), Some(min), "{name}");
    }
}

#[test]
fn to_grib_writes_nan_as_missing_points_of_a_bitmap() {
    let names = EVERY_SEVENTH.iter().map(|&(name, _)| name).chain([
        "missing_all.grib2",
        "missing_and_9999.grib2",
        "bitmap_full_9999.grib2",
    ]);
    for name in names {
        let source = convert(name);
        let grib = to_grib(&source).unwrap_or_else(|e| panic!("{name}: {e}"));
        let missing = values(&source).iter().filter(|v| v.is_nan()).count();
        assert_eq!(marked_in_bitmap(&grib), Some(missing as i64), "{name}");
        let back = convert_grib_buffer(grib, &ConvertOptions::default()).expect(name);
        assert_same(&values(&back[0]), values(&source), name);
    }
}

#[test]
fn to_grib_adds_a_bitmap_for_a_value_that_became_nan() {
    let message = with_values(&convert("small.grib2"), |values| values[5] = f64::NAN);
    let grib = to_grib(&message).expect("to_grib");
    assert_eq!(marked_in_bitmap(&grib), Some(1));
    let back = convert_grib_buffer(grib, &ConvertOptions::default()).expect("convert");
    assert_same(&values(&back[0]), values(&message), "small with NaN");
}

/// Files written by tensogram 0.25.0 hold 9999 at the missing points.
#[test]
fn to_grib_gives_back_the_bitmap_of_a_message_that_holds_9999() {
    let message = with_values(&convert("small_bitmap.grib2"), |values| {
        for value in values.iter_mut().filter(|v| v.is_nan()) {
            *value = 9999.0;
        }
    });
    // That release stored no number of missing points.
    let (mut meta, objects) = decode(&message);
    let Some(CborValue::Map(keys)) = meta.base[0].get_mut("grib_repro") else {
        panic!("grib_repro map");
    };
    keys.retain(|(k, _)| k.as_text() != Some("numberOfMissing"));
    meta.base[0].remove("_reserved_");
    meta.reserved.clear();
    let (descriptor, payload) = &objects[0];
    let message = tensogram::encode(&meta, &[(descriptor, payload)], &EncodeOptions::default())
        .expect("encode");

    let grib = to_grib(&message).expect("to_grib");
    assert_eq!(marked_in_bitmap(&grib), Some(71));
    let back = convert_grib_buffer(grib, &ConvertOptions::default()).expect("convert");
    assert_same(&values(&back[0]), every_seventh(496), "9999 message");
}

/// `simple_packing` computes its parameters from the valid values, so the
/// missing points cost no precision.
#[test]
fn simple_packing_packs_the_valid_values_of_a_field_with_missing_points() {
    let options = ConvertOptions {
        pipeline: DataPipeline {
            encoding: "simple_packing".to_string(),
            bits: Some(16),
            ..DataPipeline::default()
        },
        ..ConvertOptions::default()
    };
    // `small_bitmap.grib2` has the valid values 0 to 495: the reference value
    // is their smallest, and 16 bits hold each of them within 0.01.
    let packed = convert_grib_file(&testdata("small_bitmap.grib2"), &options).expect("convert");
    let (_, objects) = decode(&packed[0]);
    assert!(objects[0].0.encoding.starts_with("simple_packing"));
    assert_eq!(
        objects[0].0.params.get("sp_reference_value"),
        Some(&CborValue::Float(0.0))
    );
    let found = floats(&objects[0].1);
    assert_eq!(found.len(), 496);
    for (i, (found, wanted)) in found.iter().zip(every_seventh(496)).enumerate() {
        assert!(
            (found - wanted).abs() < 0.01 || (found.is_nan() && wanted.is_nan()),
            "point {i} is {found}, not {wanted}"
        );
    }

    // A field with no valid value at all.
    let empty = convert_grib_file(&testdata("missing_all.grib2"), &options).expect("convert");
    assert!(values(&empty[0]).iter().all(|v| v.is_nan()));
}
