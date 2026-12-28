// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! Grids of every kind: the shape a field gets, and what `to_grib` gives back.
//!
//! `testdata/make_small.py` says what the small fixtures hold.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use ciborium::Value as CborValue;
use tensogram::{DataObjectDescriptor, DecodeOptions, EncodeOptions, GlobalMetadata};
use tensogram_grib::{
    ConvertOptions, GribError, Grouping, convert_grib_buffer, convert_grib_file, to_grib,
};

/// Fixtures on reduced grids: name, number of points, whether it has a bitmap.
const REDUCED: &[(&str, usize, bool)] = &[
    ("reduced_o8.grib1", 544, false),
    ("reduced_o8.grib2", 544, false),
    ("reduced_o8_bitmap.grib1", 544, true),
    ("reduced_o8_bitmap.grib2", 544, true),
    ("reduced_o8_ccsds.grib2", 544, false),
    ("reduced_o8_levels.grib2", 544, false),
    ("reduced_n8.grib2", 588, false),
    ("reduced_ll.grib2", 164, false),
];

/// Fixtures of the other grids: name, `gridType`, shape.
const OTHERS: &[(&str, &str, &[u64])] = &[
    ("rotated_ll.grib2", "rotated_ll", &[31, 16]),
    ("sh.grib2", "sh", &[132]),
    ("polar_stereographic.grib2", "polar_stereographic", &[8, 10]),
    ("lambert.grib2", "lambert", &[8, 10]),
    ("healpix.grib2", "healpix", &[48]),
    ("unstructured.grib2", "unstructured_grid", &[100]),
];

fn testdata(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("testdata")
        .join(name)
}

fn read(name: &str) -> Vec<u8> {
    std::fs::read(testdata(name)).expect("read fixture")
}

type Objects = Vec<(DataObjectDescriptor, Vec<u8>)>;

fn decode(message: &[u8]) -> (GlobalMetadata, Objects) {
    tensogram::decode(message, &DecodeOptions::default()).expect("decode")
}

/// Convert with all keys, so that two messages can be compared whole.
fn all_keys() -> ConvertOptions {
    ConvertOptions {
        preserve_all_keys: true,
        ..ConvertOptions::default()
    }
}

fn convert(name: &str) -> Vec<u8> {
    let mut messages = convert_grib_file(&testdata(name), &all_keys()).expect(name);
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

/// The values of a fixture: 0, 1, 2 and so on, with every seventh point from
/// the fourth missing under a bitmap.
fn expected(points: usize, bitmap: bool) -> Vec<u64> {
    (0..points)
        .map(|i| {
            if bitmap && i % 7 == 3 {
                f64::NAN
            } else {
                i as f64
            }
        })
        .map(f64::to_bits)
        .collect()
}

/// The bits of the values, so that the NaN of a missing point compares.
fn bits(payload: &[u8]) -> Vec<u64> {
    floats(payload).into_iter().map(f64::to_bits).collect()
}

#[test]
fn field_on_a_reduced_grid_has_one_dimension() {
    for &(name, points, bitmap) in REDUCED {
        for preserve_all_keys in [false, true] {
            for grouping in [Grouping::MergeAll, Grouping::OneToOne] {
                let options = ConvertOptions {
                    grouping,
                    preserve_all_keys,
                    ..ConvertOptions::default()
                };
                let messages = convert_grib_file(&testdata(name), &options).expect(name);
                let (_, objects) = decode(&messages[0]);
                assert_eq!(objects.len(), 1, "{name}");
                assert_eq!(objects[0].0.shape, [points as u64], "{name}");
                assert_eq!(objects[0].0.strides, [1], "{name}");
                assert_eq!(bits(&objects[0].1), expected(points, bitmap), "{name}");
            }
        }
    }
}

#[test]
fn reduced_fields_merge_with_regular_ones() {
    let input = [
        read("small.grib2"),
        read("reduced_o8.grib2"),
        read("reduced_o8_bitmap.grib1"),
        read("small.grib2"),
    ]
    .concat();
    let shapes: [&[u64]; 4] = [&[31, 16], &[544], &[544], &[31, 16]];

    let merged = convert_grib_buffer(input.clone(), &all_keys()).expect("merge");
    let (_, objects) = decode(&merged[0]);
    let found: Vec<_> = objects.iter().map(|(d, _)| d.shape.clone()).collect();
    assert_eq!(found, shapes);

    let options = ConvertOptions {
        grouping: Grouping::OneToOne,
        ..all_keys()
    };
    let split = convert_grib_buffer(input, &options).expect("split");
    let found: Vec<_> = split
        .iter()
        .map(|m| decode(m).1[0].0.shape.clone())
        .collect();
    assert_eq!(found, shapes);
}

#[test]
fn reduced_field_with_fewer_values_than_points_is_refused() {
    let error = convert_grib_file(
        &testdata("reduced_o8_short.grib2"),
        &ConvertOptions::default(),
    )
    .unwrap_err();
    let GribError::InvalidData(text) = &error else {
        panic!("expected InvalidData, got {error:?}");
    };
    assert!(
        text.contains("message 1") && text.contains("544 points"),
        "{text}"
    );
}

/// What a message codes about its points: each key with its value, `None` when
/// the message has no such key.
fn coded(message: &[u8]) -> Vec<(&'static str, Option<i64>)> {
    let message = eccodes::GribMessage::from_bytes(message).expect("GRIB message");
    [
        "edition",
        "paramId",
        "bitmapPresent",
        "numberOfCodedValues",
        "numberOfDataPoints",
        "shapeOfTheEarth",
        "NV",
        "scanningMode",
        "typeOfFirstFixedSurface",
        "scaledValueOfFirstFixedSurface",
        "typeOfSecondFixedSurface",
        "scaledValueOfSecondFixedSurface",
        "grib2LocalSectionPresent",
    ]
    .into_iter()
    .map(|key| (key, message.get::<i64>(key).ok()))
    .collect()
}

/// The rebuilt message must say what the source says: where the points are,
/// the level, the parameter, the time, and the values.
#[test]
fn to_grib_gives_back_the_same_field() {
    let names = REDUCED.iter().map(|&(name, ..)| name).chain([
        "regular_gg.grib2",
        "level_500.grib2",
        "small_bitmap.grib2",
        "earth_shape.grib2",
        "rain_rate.grib2",
        "soil.grib2",
        "accumulation.grib2",
        "scan_columns.grib2",
        "scan_alternate_rows.grib2",
        "small.grib2",
        "small_jpeg.grib2",
        "small_png.grib2",
        "2t.grib2",
        "2t_simple.grib2",
        "2t_ieee.grib2",
        "lsm.grib2",
        "t_600.grib2",
        "q_150.grib2",
    ]);
    for name in names {
        let source = convert(name);
        let grib = to_grib(&source).unwrap_or_else(|e| panic!("{name}: {e}"));
        // Asked of ecCodes itself, so that a key tensogram does not keep
        // cannot pass unnoticed.
        assert_eq!(coded(&read(name)), coded(&grib), "{name}");
        let back = convert_grib_buffer(grib, &all_keys()).expect(name);
        let (meta, objects) = decode(&source);
        let (meta_back, objects_back) = decode(&back[0]);

        assert_eq!(objects[0].0.shape, objects_back[0].0.shape, "{name}");
        assert!(objects[0].1 == objects_back[0].1, "{name}: values differ");
        let namespace = |meta: &GlobalMetadata, namespace: &str| {
            meta.base[0]["grib"]
                .as_map()
                .expect("grib map")
                .iter()
                .find(|(k, _)| k.as_text() == Some(namespace))
                .map(|(_, v)| v.clone())
        };
        for key in ["geography", "vertical", "parameter", "time"] {
            assert_eq!(
                namespace(&meta, key),
                namespace(&meta_back, key),
                "{name}: {key}"
            );
        }
        assert_eq!(
            repro(&meta, "edition"),
            repro(&meta_back, "edition"),
            "{name}"
        );
    }
}

/// A key of `base[0]["grib_repro"]`.
fn repro(meta: &GlobalMetadata, key: &str) -> Option<CborValue> {
    meta.base[0]["grib_repro"]
        .as_map()
        .expect("grib_repro map")
        .iter()
        .find(|(k, _)| k.as_text() == Some(key))
        .map(|(_, v)| v.clone())
}

/// The keys that say where scanning goes through the rows are kept, and only
/// where they differ from the usual.
#[test]
fn rows_that_alternate_are_recorded() {
    let (meta, _) = decode(&convert("scan_alternate_rows.grib2"));
    assert_eq!(
        repro(&meta, "alternativeRowScanning"),
        Some(CborValue::Integer(1.into()))
    );
    let (meta, _) = decode(&convert("small.grib2"));
    assert_eq!(repro(&meta, "alternativeRowScanning"), None);
}

#[test]
fn field_whose_values_do_not_run_along_rows_has_one_dimension() {
    for name in ["scan_columns.grib2", "scan_alternate_rows.grib2"] {
        let (_, objects) = decode(&convert(name));
        assert_eq!(objects[0].0.shape, [496], "{name}");
        assert_eq!(bits(&objects[0].1), expected(496, false), "{name}");
    }
}

#[test]
fn other_grids_are_converted() {
    for &(name, _, shape) in OTHERS {
        let (_, objects) = decode(&convert(name));
        assert_eq!(objects[0].0.shape, shape, "{name}");
        let points = shape.iter().product::<u64>() as usize;
        assert_eq!(objects[0].1.len(), points * 8, "{name}");
        // Spectral coefficients are packed with a scaling of their own.
        if name != "sh.grib2" {
            assert_eq!(bits(&objects[0].1), expected(points, false), "{name}");
        }
    }
}

#[test]
fn to_grib_refuses_a_grid_it_cannot_rebuild() {
    for &(name, grid, _) in OTHERS {
        let result = to_grib(&convert(name));
        let Err(GribError::InvalidData(text)) = &result else {
            panic!("{name}: expected InvalidData, got {result:?}");
        };
        assert!(text.contains(&format!("'{grid}' grid")), "{name}: {text}");
    }
}

/// `message` with its first object's metadata or values changed by `change`.
fn changed(
    message: &[u8],
    change: impl FnOnce(&mut BTreeMap<String, CborValue>, &mut Vec<u8>),
) -> Vec<u8> {
    let (mut meta, mut objects) = decode(message);
    let (descriptor, payload) = &mut objects[0];
    change(&mut meta.base[0], payload);
    meta.base[0].remove("_reserved_");
    meta.reserved.clear();
    let options = EncodeOptions {
        allow_nan: true,
        ..EncodeOptions::default()
    };
    tensogram::encode(&meta, &[(descriptor, payload)], &options).expect("encode")
}

fn refusal(message: &[u8]) -> String {
    match to_grib(message) {
        Err(GribError::InvalidData(text)) => text,
        other => panic!("expected InvalidData, got {other:?}"),
    }
}

#[test]
fn to_grib_refuses_a_reduced_field_without_its_rows() {
    let message = changed(&convert("reduced_o8.grib2"), |base, _| {
        let repro = base.get_mut("grib_repro").expect("grib_repro");
        let CborValue::Map(keys) = repro else {
            panic!("grib_repro map");
        };
        keys.retain(|(k, _)| k.as_text() != Some("pl"));
    });
    let text = refusal(&message);
    assert!(text.contains("cannot rebuild"), "{text}");
}

#[test]
fn to_grib_refuses_a_grid_that_would_come_back_different() {
    let message = changed(&convert("small.grib2"), |base, _| {
        let repro = base.get_mut("grib_repro").expect("grib_repro");
        let CborValue::Map(keys) = repro else {
            panic!("grib_repro map");
        };
        for (key, value) in keys {
            if key.as_text() == Some("Ni") {
                // ecCodes cannot code this, so the sample's own value stays.
                *value = CborValue::Text("many".to_string());
            }
        }
    });
    let text = refusal(&message);
    assert!(text.contains("Ni"), "{text}");
}

#[test]
fn to_grib_refuses_a_shape_of_the_earth_it_cannot_rebuild() {
    // Shape 1 comes with a radius of its own, which is not stored.
    let message = changed(&convert("small.grib2"), |base, _| {
        let repro = base.get_mut("grib_repro").expect("grib_repro");
        let CborValue::Map(keys) = repro else {
            panic!("grib_repro map");
        };
        keys.push((
            CborValue::Text("shapeOfTheEarth".to_string()),
            CborValue::Integer(1.into()),
        ));
    });
    let text = refusal(&message);
    assert!(text.contains("shape of the Earth"), "{text}");
}

/// NaN is a missing point, but GRIB has nothing for an infinite value.
#[test]
fn to_grib_refuses_values_it_cannot_store() {
    let (mut meta, mut objects) = decode(&convert("small.grib2"));
    meta.base[0].remove("_reserved_");
    meta.reserved.clear();
    let (descriptor, payload) = &mut objects[0];
    payload[..8].copy_from_slice(&f64::INFINITY.to_le_bytes());
    let options = EncodeOptions {
        allow_inf: true,
        ..EncodeOptions::default()
    };
    let message = tensogram::encode(&meta, &[(descriptor, payload)], &options).expect("encode");
    let text = refusal(&message);
    assert!(text.contains("infinite value"), "{text}");
}
