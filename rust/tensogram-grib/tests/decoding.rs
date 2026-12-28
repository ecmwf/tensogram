// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! The packings ecCodes must be built for, and what is read from a message.
//!
//! `testdata/make_small.py` says what the small fixtures hold.

use std::path::{Path, PathBuf};

use tensogram_grib::{ConvertOptions, GribError, convert_grib_file};

fn testdata(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("testdata")
        .join(name)
}

fn values(name: &str) -> Vec<f64> {
    let messages =
        convert_grib_file(&testdata(name), &ConvertOptions::default()).expect("convert fixture");
    let (_, objects) =
        tensogram::decode(&messages[0], &tensogram::DecodeOptions::default()).expect("decode");
    objects[0]
        .1
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect()
}

fn ramp() -> Vec<f64> {
    (0..496).map(f64::from).collect()
}

#[test]
fn simple_packing_is_decoded() {
    assert_eq!(values("small.grib2"), ramp());
}

#[test]
fn jpeg2000_packing_is_decoded() {
    assert_eq!(values("small_jpeg.grib2"), ramp());
}

#[test]
fn png_packing_is_decoded() {
    assert_eq!(values("small_png.grib2"), ramp());
}

/// Some string keys come with a length that does not count the closing NUL.
/// Their last character belongs to the value.
#[test]
fn string_key_keeps_its_last_character() {
    let messages = convert_grib_file(&testdata("2t.grib2"), &ConvertOptions::default())
        .expect("convert 2t.grib2");
    let meta = tensogram::decode_metadata(&messages[0]).expect("decode metadata");
    let text = |map: &str, key: &str| {
        meta.base[0][map]
            .as_map()
            .expect("map")
            .iter()
            .find(|(k, _)| k.as_text() == Some(key))
            .and_then(|(_, v)| v.as_text())
            .map(str::to_owned)
    };
    assert_eq!(text("mars", "expver").as_deref(), Some("0001"));
    assert_eq!(
        text("grib_repro", "experimentVersionNumber").as_deref(),
        Some("0001")
    );
}

/// The bitmap of `lsm_bitmap.grib2` holds 1,528 bits for 1,038,240 points.
/// ecCodes reads on into the data and finds points there, so the message is
/// refused before anything of it is decoded.
#[test]
fn field_with_a_damaged_bitmap_is_refused() {
    for preserve_all_keys in [false, true] {
        let options = ConvertOptions {
            preserve_all_keys,
            ..ConvertOptions::default()
        };
        match convert_grib_file(&testdata("lsm_bitmap.grib2"), &options) {
            Err(GribError::InvalidData(text)) => {
                assert!(text.contains("1528 bits for 1038240 points"), "{text}")
            }
            other => panic!("expected InvalidData, got {other:?}"),
        }
    }
}
