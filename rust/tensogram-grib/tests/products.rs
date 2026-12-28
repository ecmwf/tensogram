// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! The kinds of product: what `to_grib` gives back of the product definition,
//! and which products it refuses.
//!
//! `testdata/make_small.py` says what the small fixtures hold.

use std::path::{Path, PathBuf};

use ciborium::Value as CborValue;
use tensogram::{DecodeOptions, EncodeOptions};
use tensogram_grib::{ConvertOptions, GribError, convert_grib_buffer, convert_grib_file, to_grib};

/// Fixtures that `to_grib` must rebuild.
const PRODUCTS: &[&str] = &[
    "small.grib2",
    "accumulation.grib2",
    "ensemble.grib2",
    "ensemble_accumulation.grib2",
    "ensemble_mean.grib2",
    "ensemble_mean_accumulation.grib2",
    "probability.grib2",
    "probability_accumulation.grib2",
    "process.grib2",
    "no_cut_off.grib2",
    "member.grib1",
    "control.grib1",
    "member_accumulation.grib1",
    "accumulation.grib1",
    // Each says more than its derived keys do.
    "level_3m5.grib2",
    "lake_bottom.grib2",
    "seconds.grib2",
    "minutes.grib2",
    "local_parameter.grib2",
    "local_parameter.grib1",
    "average.grib1",
    "double.grib2",
];

/// The keys that are stored only where the derived keys say less than the
/// message does.
const CODED: &[&str] = &[
    "parameterCategory",
    "parameterNumber",
    "typeOfFirstFixedSurface",
    "scaleFactorOfFirstFixedSurface",
    "scaledValueOfFirstFixedSurface",
    "typeOfSecondFixedSurface",
    "scaleFactorOfSecondFixedSurface",
    "scaledValueOfSecondFixedSurface",
    "hour",
    "minute",
    "second",
    "indicatorOfUnitOfTimeRange",
    "forecastTime",
    "precision",
];

fn testdata(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("testdata")
        .join(name)
}

fn convert(name: &str) -> Vec<u8> {
    let mut messages = convert_grib_file(&testdata(name), &ConvertOptions::default()).expect(name);
    assert_eq!(messages.len(), 1);
    messages.remove(0)
}

fn payload(message: &[u8]) -> Vec<u8> {
    let (_, mut objects) = tensogram::decode(message, &DecodeOptions::default()).expect("decode");
    objects.remove(0).1
}

/// The sections that say what a GRIB message holds: in edition 2 the
/// identification (1), the local use (2) and the product definition (4), in
/// edition 1 the product definition section, which includes the local
/// definition.
fn product_sections(message: &[u8]) -> Vec<Vec<u8>> {
    if message[7] == 1 {
        let length = u32::from_be_bytes([0, message[8], message[9], message[10]]) as usize;
        return vec![message[8..8 + length].to_vec()];
    }
    let mut found = Vec::new();
    let mut position = 16;
    while &message[position..position + 4] != b"7777" {
        let length = u32::from_be_bytes(message[position..position + 4].try_into().unwrap());
        let length = length as usize;
        if [1, 2, 4].contains(&message[position + 4]) {
            found.push(message[position..position + length].to_vec());
        }
        position += length;
    }
    found
}

/// `message` with the keys of `base[0]["grib_repro"]` changed by `change`.
fn with_keys(message: &[u8], change: impl FnOnce(&mut Vec<(CborValue, CborValue)>)) -> Vec<u8> {
    let (mut meta, objects) =
        tensogram::decode(message, &DecodeOptions::default()).expect("decode");
    let Some(CborValue::Map(keys)) = meta.base[0].get_mut("grib_repro") else {
        panic!("grib_repro map");
    };
    change(keys);
    meta.base[0].remove("_reserved_");
    meta.reserved.clear();
    let (descriptor, payload) = &objects[0];
    tensogram::encode(&meta, &[(descriptor, payload)], &EncodeOptions::default()).expect("encode")
}

fn set(keys: &mut Vec<(CborValue, CborValue)>, key: &str, value: CborValue) {
    keys.retain(|(k, _)| k.as_text() != Some(key));
    keys.push((CborValue::Text(key.to_string()), value));
}

fn refusal(message: &[u8]) -> String {
    match to_grib(message) {
        Err(GribError::InvalidData(text)) => text,
        other => panic!("expected InvalidData, got {other:?}"),
    }
}

#[test]
fn to_grib_gives_back_the_same_product() {
    let mut failures = Vec::new();
    for &name in PRODUCTS {
        let source = convert(name);
        let grib = match to_grib(&source) {
            Ok(grib) => grib,
            Err(error) => {
                failures.push(format!("{name}: {error}"));
                continue;
            }
        };
        let fixture = std::fs::read(testdata(name)).expect("read fixture");
        let (wanted, found) = (product_sections(&fixture), product_sections(&grib));
        if wanted != found {
            failures.push(format!(
                "{name}:\n source {wanted:02x?}\nrebuilt {found:02x?}"
            ));
        }
        let back = convert_grib_buffer(grib, &ConvertOptions::default()).expect(name);
        if payload(&source) != payload(&back[0]) {
            failures.push(format!("{name}: values differ"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A single forecast says no more than it did: the keys of other products, and
/// the coded keys, are stored only where a message needs them.
#[test]
fn single_forecast_stores_no_keys_of_other_products() {
    // The surface of a mean sea level has no value, so how one is coded is no
    // part of what the message says.
    for name in ["small.grib2", "2t.grib2", "mean_sea_level.grib2"] {
        let message = convert(name);
        let (meta, _) = tensogram::decode(&message, &DecodeOptions::default()).expect("decode");
        let keys = meta.base[0]["grib_repro"].as_map().expect("grib_repro map");
        let of_other_products = [
            "productDefinitionTemplateNumber",
            "significanceOfReferenceTime",
            "backgroundProcess",
            "hoursAfterDataCutoff",
            "minutesAfterDataCutoff",
            "perturbationNumber",
        ];
        for absent in of_other_products.iter().chain(CODED) {
            assert!(
                keys.iter().all(|(k, _)| k.as_text() != Some(absent)),
                "{name}: {absent}"
            );
        }
        to_grib(&message).unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}

/// A coded key that was stored is read back from the rebuilt message.
#[test]
fn to_grib_refuses_a_coded_key_that_would_come_back_different() {
    let message = with_keys(&convert("seconds.grib2"), |keys| {
        // ecCodes cannot code this, so another value stays.
        set(keys, "second", CborValue::Text("many".to_string()));
    });
    let text = refusal(&message);
    assert!(text.contains("'second'"), "{text}");
}

#[test]
fn to_grib_refuses_a_product_it_cannot_rebuild() {
    let text = refusal(&convert("percentile.grib2"));
    assert!(text.contains("template 4.10"), "{text}");

    let text = refusal(&convert("seasonal.grib1"));
    assert!(text.contains("local definition 16"), "{text}");

    let several = with_keys(&convert("accumulation.grib2"), |keys| {
        set(keys, "productDefinitionTemplateNumber", 8.into());
        set(keys, "numberOfTimeRange", 2.into());
    });
    let text = refusal(&several);
    assert!(text.contains("2 time ranges"), "{text}");
}

/// What the source had of its product is read back from the rebuilt message.
#[test]
fn to_grib_refuses_a_product_that_would_come_back_different() {
    let message = with_keys(&convert("ensemble.grib2"), |keys| {
        // ecCodes cannot code this, so another number stays.
        set(
            keys,
            "perturbationNumber",
            CborValue::Text("many".to_string()),
        );
    });
    let text = refusal(&message);
    assert!(text.contains("perturbationNumber"), "{text}");
}
