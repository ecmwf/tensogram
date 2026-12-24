// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

#![cfg(feature = "zfp")]

use tensogram::{
    ByteOrder, DataObjectDescriptor, DecodeOptions, Dtype, EncodeOptions, GlobalMetadata, decode,
    decode_range, encode,
};

#[test]
fn zfp_encode_respects_declared_input_byte_order() {
    let original = [1.0f64, 2.0, 4.0, 8.0];
    let round_trip = |byte_order, raw: Vec<u8>| -> Vec<f64> {
        let desc = DataObjectDescriptor {
            obj_type: "ntensor".into(),
            ndim: 1,
            shape: vec![original.len() as u64],
            strides: vec![1],
            dtype: Dtype::Float64,
            byte_order,
            encoding: "none".into(),
            filter: "none".into(),
            compression: "zfp".into(),
            masks: None,
            params: [
                (
                    "zfp_mode".into(),
                    ciborium::Value::Text("fixed_accuracy".into()),
                ),
                ("zfp_tolerance".into(), ciborium::Value::Float(1e-9)),
            ]
            .into(),
        };
        let message = encode(
            &GlobalMetadata::default(),
            &[(&desc, &raw)],
            &EncodeOptions::default(),
        )
        .unwrap();
        let (_, objects) = decode(&message, &DecodeOptions::default()).unwrap();
        objects[0]
            .1
            .chunks_exact(8)
            .map(|bytes| f64::from_ne_bytes(bytes.try_into().unwrap()))
            .collect()
    };
    let be = round_trip(
        ByteOrder::Big,
        original.into_iter().flat_map(f64::to_be_bytes).collect(),
    );
    let le = round_trip(
        ByteOrder::Little,
        original.into_iter().flat_map(f64::to_le_bytes).collect(),
    );

    assert_eq!(be.len(), original.len());
    assert_eq!(le.len(), original.len());
    assert!(
        [&be, &le].iter().all(|output| output
            .iter()
            .zip(original)
            .all(|(actual, original)| (actual - original).abs() <= 1e-9)),
        "original {original:?}, big-endian input decoded to {be:?}, little-endian input decoded to {le:?}"
    );
}

const NUM_VALUES: usize = 1024;
const NAN_AT: usize = 3;
const POS_INF_AT: usize = 130;
const NEG_INF_AT: usize = 1022;

/// A field with one NaN and both infinities among finite values.
fn field_with_non_finite() -> Vec<f64> {
    let mut values: Vec<f64> = (0..NUM_VALUES)
        .map(|i| 273.15 + 40.0 * (i as f64 * 0.013).sin())
        .collect();
    values[NAN_AT] = f64::NAN;
    values[POS_INF_AT] = f64::INFINITY;
    values[NEG_INF_AT] = f64::NEG_INFINITY;
    values
}

fn element_bytes(value: f64, dtype: Dtype, byte_order: ByteOrder) -> Vec<u8> {
    match (dtype, byte_order) {
        (Dtype::Float32, ByteOrder::Big) => (value as f32).to_be_bytes().to_vec(),
        (Dtype::Float32, ByteOrder::Little) => (value as f32).to_le_bytes().to_vec(),
        (_, ByteOrder::Big) => value.to_be_bytes().to_vec(),
        (_, ByteOrder::Little) => value.to_le_bytes().to_vec(),
    }
}

fn element_values(bytes: &[u8], dtype: Dtype, byte_order: ByteOrder) -> Vec<f64> {
    if dtype == Dtype::Float32 {
        bytes
            .chunks_exact(4)
            .map(|c| {
                let a: [u8; 4] = c.try_into().unwrap();
                f64::from(match byte_order {
                    ByteOrder::Big => f32::from_be_bytes(a),
                    ByteOrder::Little => f32::from_le_bytes(a),
                })
            })
            .collect()
    } else {
        bytes
            .chunks_exact(8)
            .map(|c| {
                let a: [u8; 8] = c.try_into().unwrap();
                match byte_order {
                    ByteOrder::Big => f64::from_be_bytes(a),
                    ByteOrder::Little => f64::from_le_bytes(a),
                }
            })
            .collect()
    }
}

fn assert_field(actual: &[f64], expected: &[f64], tolerance: f64, context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: length");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        let same = if e.is_nan() {
            a.is_nan()
        } else {
            a == e || (a - e).abs() <= tolerance
        };
        assert!(same, "{context}: element {i}: got {a}, want {e}");
    }
}

/// NaN and infinities must be found, masked and restored, and the finite
/// values must survive the codec, whatever order the input bytes are in.
fn check_masked_round_trip(
    dtype: Dtype,
    compression: &str,
    params: &[(&str, ciborium::Value)],
    tolerance: f64,
    ranged: bool,
) {
    let values = field_with_non_finite();
    let expected: Vec<f64> = match dtype {
        Dtype::Float32 => values.iter().map(|&v| f64::from(v as f32)).collect(),
        _ => values.clone(),
    };

    for byte_order in [ByteOrder::Big, ByteOrder::Little] {
        let context = format!("{dtype:?}, {compression}, {byte_order:?} input");
        let desc = DataObjectDescriptor {
            obj_type: "ntensor".into(),
            ndim: 1,
            shape: vec![NUM_VALUES as u64],
            strides: vec![1],
            dtype,
            byte_order,
            encoding: "none".into(),
            filter: "none".into(),
            compression: compression.into(),
            masks: None,
            params: params
                .iter()
                .map(|(key, value)| ((*key).to_string(), value.clone()))
                .collect(),
        };
        let raw: Vec<u8> = values
            .iter()
            .flat_map(|&v| element_bytes(v, dtype, byte_order))
            .collect();
        let options = EncodeOptions {
            allow_nan: true,
            allow_inf: true,
            ..Default::default()
        };
        let message = encode(&GlobalMetadata::default(), &[(&desc, &raw)], &options).unwrap();

        for native_byte_order in [true, false] {
            let options = DecodeOptions {
                native_byte_order,
                ..Default::default()
            };
            let out_order = if native_byte_order {
                ByteOrder::native()
            } else {
                byte_order
            };
            let context = format!("{context}, native={native_byte_order}");

            let (_, objects) = decode(&message, &options).unwrap();
            assert_field(
                &element_values(&objects[0].1, dtype, out_order),
                &expected,
                tolerance,
                &context,
            );

            if ranged {
                let ranges = [(0, 8), (125, 260), (1020, 4)];
                let (_, parts) = decode_range(&message, 0, &ranges, &options).unwrap();
                for ((offset, count), part) in ranges.into_iter().zip(parts) {
                    assert_field(
                        &element_values(&part, dtype, out_order),
                        &expected[offset as usize..(offset + count) as usize],
                        tolerance,
                        &format!("{context}, range ({offset}, {count})"),
                    );
                }
            }
        }
    }
}

fn text(value: &str) -> ciborium::Value {
    ciborium::Value::Text(value.into())
}

#[test]
fn zfp_keeps_non_finite_values_in_both_byte_orders() {
    for (rate_params, tolerance) in [
        (
            [
                ("zfp_mode", text("fixed_accuracy")),
                ("zfp_tolerance", ciborium::Value::Float(1e-6)),
            ],
            1e-6,
        ),
        (
            [
                ("zfp_mode", text("fixed_rate")),
                ("zfp_rate", ciborium::Value::Float(32.0)),
            ],
            // Substituting 0.0 for the masked elements costs precision in
            // their blocks of four.
            1e-3,
        ),
    ] {
        check_masked_round_trip(Dtype::Float64, "zfp", &rate_params, tolerance, true);
    }
}

#[cfg(feature = "sz3")]
#[test]
fn sz3_keeps_non_finite_values_in_both_byte_orders() {
    let params = [
        ("sz3_error_bound_mode", text("abs")),
        ("sz3_error_bound", ciborium::Value::Float(1e-6)),
    ];
    check_masked_round_trip(Dtype::Float64, "sz3", &params, 1e-6, false);
}

#[test]
fn uncompressed_floats_keep_non_finite_values_in_both_byte_orders() {
    for dtype in [Dtype::Float32, Dtype::Float64] {
        check_masked_round_trip(dtype, "none", &[], 0.0, true);
    }
}

#[cfg(feature = "lz4")]
#[test]
fn lz4_keeps_non_finite_values_in_both_byte_orders() {
    for dtype in [Dtype::Float32, Dtype::Float64] {
        check_masked_round_trip(dtype, "lz4", &[], 0.0, false);
    }
}
