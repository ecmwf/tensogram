// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! `simple_packing` of float32 elements.
//!
//! A float32 object holds the packed integers and `sp_*` parameters that the
//! same values give as float64.  Decoding computes each value as float64 and
//! rounds it to the nearest float32.

use std::collections::BTreeMap;

use ciborium::Value as CborValue;
use tensogram::framing::{EncodedObject, HashFramePolicy, encode_message};
use tensogram::{
    ByteOrder, DataObjectDescriptor, DecodeOptions, Dtype, EncodeOptions, GlobalMetadata,
    IssueCode, StreamingEncoder, TensogramFile, ValidateOptions, ValidationLevel, decode,
    decode_object, decode_range, encode, encode_pre_encoded, validate_message,
};

const ORDERS: [ByteOrder; 2] = [ByteOrder::Big, ByteOrder::Little];

// ── Helpers ──────────────────────────────────────────────────────────────────

fn field(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 273.15 + (i as f32 * 0.0137).sin() * 41.7 + (i % 97) as f32 * 1e-3)
        .collect()
}

fn widen(values: &[f32]) -> Vec<f64> {
    values.iter().map(|&v| f64::from(v)).collect()
}

fn f32_bytes(values: &[f32], order: ByteOrder) -> Vec<u8> {
    values
        .iter()
        .flat_map(|v| match order {
            ByteOrder::Big => v.to_be_bytes(),
            ByteOrder::Little => v.to_le_bytes(),
        })
        .collect()
}

fn f64_bytes(values: &[f64], order: ByteOrder) -> Vec<u8> {
    values
        .iter()
        .flat_map(|v| match order {
            ByteOrder::Big => v.to_be_bytes(),
            ByteOrder::Little => v.to_le_bytes(),
        })
        .collect()
}

/// Decoded bytes as returned with the default `native_byte_order`.
fn native_f32(bytes: &[u8]) -> Vec<f32> {
    assert!(bytes.len().is_multiple_of(4), "length {}", bytes.len());
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_ne_bytes(*c))
        .collect()
}

fn native_f64(bytes: &[u8]) -> Vec<f64> {
    assert!(bytes.len().is_multiple_of(8), "length {}", bytes.len());
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_ne_bytes(*c))
        .collect()
}

fn bits_of(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn descriptor(dtype: Dtype, n: usize, order: ByteOrder, bits: u32) -> DataObjectDescriptor {
    let mut params = BTreeMap::new();
    params.insert(
        "sp_bits_per_value".to_string(),
        CborValue::Integer(u64::from(bits).into()),
    );
    DataObjectDescriptor {
        obj_type: "ntensor".to_string(),
        ndim: 1,
        shape: vec![n as u64],
        strides: vec![1],
        dtype,
        byte_order: order,
        encoding: "simple_packing".to_string(),
        filter: "none".to_string(),
        compression: "none".to_string(),
        params,
        masks: None,
    }
}

/// Add `compression`, after `shuffle` when `filter` says so.
fn with_stages(
    mut desc: DataObjectDescriptor,
    filter: &str,
    compression: &str,
    bits: u32,
) -> DataObjectDescriptor {
    let mut int = |key: &str, value: u32| {
        desc.params
            .insert(key.to_string(), CborValue::Integer(u64::from(value).into()));
    };
    if filter == "shuffle" {
        int("shuffle_element_size", bits / 8);
    }
    if compression == "szip" {
        int("szip_rsi", 128);
        int("szip_block_size", 16);
        int("szip_flags", 8);
    }
    desc.filter = filter.to_string();
    desc.compression = compression.to_string();
    desc
}

/// Give the two derived parameters, so that nothing is computed from the data.
fn with_params(
    mut desc: DataObjectDescriptor,
    reference: f64,
    binary_scale: i64,
    decimal_scale: i64,
) -> DataObjectDescriptor {
    desc.params.insert(
        "sp_reference_value".to_string(),
        CborValue::Float(reference),
    );
    desc.params.insert(
        "sp_binary_scale_factor".to_string(),
        CborValue::Integer(binary_scale.into()),
    );
    desc.params.insert(
        "sp_decimal_scale_factor".to_string(),
        CborValue::Integer(decimal_scale.into()),
    );
    desc
}

fn try_encode(
    desc: &DataObjectDescriptor,
    data: &[u8],
    options: &EncodeOptions,
) -> Result<Vec<u8>, String> {
    encode(&GlobalMetadata::default(), &[(desc, data)], options).map_err(|e| e.to_string())
}

fn encode_ok(desc: &DataObjectDescriptor, data: &[u8]) -> Vec<u8> {
    try_encode(desc, data, &EncodeOptions::default()).unwrap()
}

fn decode_one(message: &[u8]) -> (DataObjectDescriptor, Vec<u8>) {
    let (_, desc, bytes) = decode_object(message, 0, &DecodeOptions::default()).unwrap();
    (desc, bytes)
}

/// A message written below the encoder, which checks nothing: what a reader
/// meets when the writer did not check its parameters.
fn unchecked_message(desc: &DataObjectDescriptor, payload: &[u8]) -> Vec<u8> {
    let object = EncodedObject {
        descriptor: desc.clone(),
        encoded_payload: payload.to_vec(),
    };
    encode_message(
        &GlobalMetadata::default(),
        &[object],
        false,
        HashFramePolicy::default(),
    )
    .unwrap()
}

/// Wire descriptor and packed payload of the only object.
fn wire_object(message: &[u8]) -> (DataObjectDescriptor, Vec<u8>) {
    let parsed = tensogram::framing::decode_message(message).unwrap();
    let (desc, payload, _, _) = &parsed.objects[0];
    (desc.clone(), payload.to_vec())
}

fn streamed(desc: &DataObjectDescriptor, data: &[u8]) -> Result<Vec<u8>, String> {
    let mut encoder = StreamingEncoder::new(
        Vec::new(),
        &GlobalMetadata::default(),
        &EncodeOptions::default(),
    )
    .unwrap();
    encoder
        .write_object(desc, data)
        .map_err(|e| e.to_string())?;
    Ok(encoder.finish().unwrap())
}

/// Encode `values` as float32 and, widened, as float64 with the same
/// pipeline.  Assert that the two messages hold the same packed bytes and
/// parameters and that the float32 one reads back as the float64 values
/// rounded to float32.  Returns the float32 message and its values.
fn assert_matches_float64(
    values: &[f32],
    order: ByteOrder,
    bits: u32,
    filter: &str,
    compression: &str,
) -> (Vec<u8>, Vec<f32>) {
    let case = format!("{order:?} bits={bits} {filter}+{compression}");
    let n = values.len();
    let desc32 = with_stages(
        descriptor(Dtype::Float32, n, order, bits),
        filter,
        compression,
        bits,
    );
    let desc64 = with_stages(
        descriptor(Dtype::Float64, n, order, bits),
        filter,
        compression,
        bits,
    );
    let msg32 = encode_ok(&desc32, &f32_bytes(values, order));
    let msg64 = encode_ok(&desc64, &f64_bytes(&widen(values), order));

    let (wire32, payload32) = wire_object(&msg32);
    let (wire64, payload64) = wire_object(&msg64);
    assert_eq!(wire32.params, wire64.params, "{case}: parameters");
    assert_eq!(payload32, payload64, "{case}: packed payload");

    let (decoded_desc, bytes32) = decode_one(&msg32);
    assert_eq!(decoded_desc.dtype, Dtype::Float32, "{case}");
    let decoded32 = native_f32(&bytes32);
    let decoded64 = native_f64(&decode_one(&msg64).1);
    assert_eq!(decoded32.len(), n, "{case}");
    let rounded: Vec<f32> = decoded64.iter().map(|&v| v as f32).collect();
    assert_eq!(bits_of(&decoded32), bits_of(&rounded), "{case}: values");

    // The error is at most that of float64 packing plus the rounding.
    for ((&input, &out32), &out64) in values.iter().zip(&decoded32).zip(&decoded64) {
        let input = f64::from(input);
        let rounding = (f64::from(out32) - out64).abs();
        assert!(
            (f64::from(out32) - input).abs() <= (out64 - input).abs() + rounding,
            "{case}"
        );
        assert!(rounding <= f64::from(f32::EPSILON) * out64.abs(), "{case}");
    }
    (msg32, decoded32)
}

// ── Round trips ──────────────────────────────────────────────────────────────

#[test]
fn float32_round_trips_in_both_byte_orders() {
    let values = field(1001);
    for order in ORDERS {
        for bits in [1u32, 8, 16, 24, 32] {
            let (msg, decoded) = assert_matches_float64(&values, order, bits, "none", "none");

            // The quantisation step bounds the error.
            let (wire, _) = wire_object(&msg);
            let step = match wire.params.get("sp_binary_scale_factor") {
                Some(CborValue::Integer(e)) => 2f64.powi(i128::from(*e) as i32),
                other => panic!("no binary scale factor: {other:?}"),
            };
            for (&input, &output) in values.iter().zip(&decoded) {
                let error = (f64::from(output) - f64::from(input)).abs();
                let limit = step + f64::from(f32::EPSILON) * f64::from(input).abs();
                assert!(error <= limit, "bits={bits}: {input} -> {output}");
            }
        }
    }
}

#[test]
fn decoded_bytes_can_be_asked_for_in_the_wire_byte_order() {
    let values = field(64);
    let options = DecodeOptions {
        native_byte_order: false,
        ..Default::default()
    };
    for order in ORDERS {
        let desc = descriptor(Dtype::Float32, values.len(), order, 16);
        let msg = encode_ok(&desc, &f32_bytes(&values, order));
        let native = native_f32(&decode_one(&msg).1);
        let (_, objects) = decode(&msg, &options).unwrap();
        assert_eq!(objects[0].1, f32_bytes(&native, order), "{order:?}");
        let (_, parts) = decode_range(&msg, 0, &[(3, 5)], &options).unwrap();
        assert_eq!(parts[0], f32_bytes(&native[3..8], order), "{order:?}");
    }
}

#[test]
fn every_decode_entry_point_returns_the_same_float32_values() {
    let values = field(500);
    let desc = descriptor(Dtype::Float32, values.len(), ByteOrder::Little, 16);
    let msg = encode_ok(&desc, &f32_bytes(&values, ByteOrder::Little));
    let expected = decode_one(&msg).1;

    let (_, objects) = decode(&msg, &DecodeOptions::default()).unwrap();
    assert_eq!(objects[0].1, expected);
    let iterated = tensogram::objects(&msg, DecodeOptions::default())
        .unwrap()
        .next()
        .unwrap()
        .unwrap();
    assert_eq!(iterated.1, expected);
    let (_, parts) = decode_range(&msg, 0, &[(0, 500)], &DecodeOptions::default()).unwrap();
    assert_eq!(parts[0], expected);
}

#[test]
fn constant_field_takes_no_payload_with_zero_bits() {
    let values = vec![287.65f32; 300];
    for order in ORDERS {
        let (msg, decoded) = assert_matches_float64(&values, order, 0, "none", "none");
        assert_eq!(bits_of(&decoded), bits_of(&values));
        assert!(wire_object(&msg).1.is_empty());
        let (_, parts) = decode_range(&msg, 0, &[(10, 3)], &DecodeOptions::default()).unwrap();
        assert_eq!(native_f32(&parts[0]), vec![287.65f32; 3]);
    }
}

#[test]
fn empty_and_scalar_objects_round_trip() {
    let desc = descriptor(Dtype::Float32, 0, ByteOrder::Little, 16);
    let msg = encode_ok(&desc, &[]);
    assert!(decode_one(&msg).1.is_empty());

    let mut scalar = descriptor(Dtype::Float32, 1, ByteOrder::Big, 16);
    scalar.ndim = 0;
    scalar.shape = vec![];
    scalar.strides = vec![];
    let msg = encode_ok(&scalar, &f32_bytes(&[3.5], ByteOrder::Big));
    assert_eq!(native_f32(&decode_one(&msg).1), vec![3.5]);
}

// ── Following stages ─────────────────────────────────────────────────────────

#[test]
fn packing_followed_by_compression_and_shuffle() {
    let values = field(4096);
    for order in ORDERS {
        for bits in [8u32, 16, 24, 32] {
            let (_, plain) = assert_matches_float64(&values, order, bits, "none", "none");
            for (filter, compression) in [
                ("none", "szip"),
                ("none", "zstd"),
                ("none", "lz4"),
                ("none", "blosc2"),
                ("shuffle", "none"),
                ("shuffle", "zstd"),
                ("shuffle", "lz4"),
                ("shuffle", "blosc2"),
            ] {
                let (_, decoded) =
                    assert_matches_float64(&values, order, bits, filter, compression);
                assert_eq!(bits_of(&decoded), bits_of(&plain), "{filter}+{compression}");
            }
        }
    }
}

#[test]
fn decode_range_matches_the_full_decode() {
    let values = field(10_000);
    let ranges = [(0u64, 1u64), (5, 100), (1234, 3000), (9_993, 7), (17, 0)];
    for order in ORDERS {
        for (bits, compression) in [
            (1u32, "none"),
            (8, "none"),
            (12, "none"),
            (16, "none"),
            (24, "none"),
            (32, "none"),
            (16, "szip"),
            (24, "szip"),
            (32, "szip"),
            (12, "blosc2"),
            (16, "blosc2"),
            (24, "blosc2"),
        ] {
            let desc = with_stages(
                descriptor(Dtype::Float32, values.len(), order, bits),
                "none",
                compression,
                bits,
            );
            let msg = encode_ok(&desc, &f32_bytes(&values, order));
            let full = decode_one(&msg).1;
            let (_, parts) = decode_range(&msg, 0, &ranges, &DecodeOptions::default()).unwrap();
            for (&(offset, count), part) in ranges.iter().zip(&parts) {
                let start = offset as usize * 4;
                assert_eq!(
                    part,
                    &full[start..start + count as usize * 4],
                    "{order:?} bits={bits} {compression} range ({offset}, {count})"
                );
            }
        }
    }
}

#[test]
fn several_threads_give_the_same_bytes_as_one() {
    let values = field(100_003);
    let data = f32_bytes(&values, ByteOrder::Little);
    for (bits, compression) in [
        (1u32, "none"),
        (8, "none"),
        (12, "none"),
        (16, "none"),
        (24, "none"),
        (32, "none"),
        (24, "szip"),
    ] {
        let desc = with_stages(
            descriptor(Dtype::Float32, values.len(), ByteOrder::Little, bits),
            "none",
            compression,
            bits,
        );
        let encode_with = |threads: u32| {
            let options = EncodeOptions {
                threads,
                parallel_threshold_bytes: Some(0),
                ..Default::default()
            };
            try_encode(&desc, &data, &options).unwrap()
        };
        let decode_with = |message: &[u8], threads: u32| {
            let options = DecodeOptions {
                threads,
                parallel_threshold_bytes: Some(0),
                ..Default::default()
            };
            decode_object(message, 0, &options).unwrap().2
        };
        let one = encode_with(1);
        for threads in [0u32, 2, 4, 8] {
            let many = encode_with(threads);
            assert_eq!(
                wire_object(&many).1,
                wire_object(&one).1,
                "bits={bits} {compression} threads={threads}"
            );
            assert_eq!(
                decode_with(&many, threads),
                decode_with(&one, 1),
                "bits={bits} {compression} threads={threads}"
            );
        }
    }
}

// ── Streaming and pre-encoded ────────────────────────────────────────────────

#[test]
fn streaming_encoder_packs_float32() {
    let values = field(700);
    for order in ORDERS {
        let desc = descriptor(Dtype::Float32, values.len(), order, 16);
        let data = f32_bytes(&values, order);
        let buffered = encode_ok(&desc, &data);
        let message = streamed(&desc, &data).unwrap();
        let ((desc, payload), (expected_desc, expected_payload)) =
            (wire_object(&message), wire_object(&buffered));
        assert_eq!(desc.params, expected_desc.params);
        assert_eq!(payload, expected_payload);
        assert_eq!(decode_one(&message).1, decode_one(&buffered).1);
    }
}

#[cfg(feature = "async")]
#[tokio::test]
async fn async_streaming_encoder_packs_float32() {
    let values = field(700);
    let desc = descriptor(Dtype::Float32, values.len(), ByteOrder::Big, 24);
    let data = f32_bytes(&values, ByteOrder::Big);
    let buffered = encode_ok(&desc, &data);

    let mut encoder = tensogram::AsyncStreamingEncoder::new(
        Vec::new(),
        &GlobalMetadata::default(),
        &EncodeOptions::default(),
    )
    .await
    .unwrap();
    encoder.write_object(&desc, &data).await.unwrap();
    let (wire, payload) = wire_object(&buffered);
    encoder
        .write_object_pre_encoded(&wire, &payload)
        .await
        .unwrap();

    // A value that cannot be read back is refused here as well.
    let huge = descriptor(Dtype::Float32, 2, ByteOrder::Big, 16);
    let error = encoder
        .write_object(&huge, &f32_bytes(&[0.0, f32::MAX], ByteOrder::Big))
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains("float32"), "{error}");

    let message = encoder.finish().await.unwrap();
    let (_, objects) = decode(&message, &DecodeOptions::default()).unwrap();
    assert_eq!(objects.len(), 2);
    for (desc, bytes) in &objects {
        assert_eq!(desc.dtype, Dtype::Float32);
        assert_eq!(bytes, &decode_one(&buffered).1);
    }
}

#[test]
fn pre_encoded_payload_round_trips_as_float32() {
    let values = field(512);
    let desc = with_stages(
        descriptor(Dtype::Float32, values.len(), ByteOrder::Little, 16),
        "none",
        "zstd",
        16,
    );
    let message = encode_ok(&desc, &f32_bytes(&values, ByteOrder::Little));
    let (wire, payload) = wire_object(&message);

    let again = encode_pre_encoded(
        &GlobalMetadata::default(),
        &[(&wire, &payload)],
        &EncodeOptions::default(),
    )
    .unwrap();
    assert_eq!(decode_one(&again).1, decode_one(&message).1);

    let mut encoder = StreamingEncoder::new(
        Vec::new(),
        &GlobalMetadata::default(),
        &EncodeOptions::default(),
    )
    .unwrap();
    encoder.write_object_pre_encoded(&wire, &payload).unwrap();
    let streamed = encoder.finish().unwrap();
    assert_eq!(decode_one(&streamed).1, decode_one(&message).1);
}

#[test]
fn validate_accepts_a_float32_packed_message() {
    let values = field(256);
    let desc = descriptor(Dtype::Float32, values.len(), ByteOrder::Big, 16);
    let message = encode_ok(&desc, &f32_bytes(&values, ByteOrder::Big));
    let options = ValidateOptions {
        max_level: ValidationLevel::Fidelity,
        ..Default::default()
    };
    let report = validate_message(&message, &options);
    assert!(report.issues.is_empty(), "{:?}", report.issues);
}

// ── NaN and infinity ─────────────────────────────────────────────────────────

fn field_with_non_finite() -> Vec<f32> {
    let mut values = field(600);
    values[0] = f32::NAN;
    values[37] = f32::INFINITY;
    values[38] = f32::NEG_INFINITY;
    values[599] = f32::NAN;
    values
}

#[test]
fn non_finite_values_are_masked_and_restored() {
    let values = field_with_non_finite();
    let options = EncodeOptions {
        allow_nan: true,
        allow_inf: true,
        ..Default::default()
    };
    for order in ORDERS {
        // 200 + q * 2^-8 covers the finite values; a masked position is
        // packed as zero, which saturates to the reference value.
        let desc = with_params(
            descriptor(Dtype::Float32, values.len(), order, 16),
            200.0,
            -8,
            0,
        );
        let message = try_encode(&desc, &f32_bytes(&values, order), &options).unwrap();
        let (wire, bytes) = decode_one(&message);
        assert!(wire_object(&message).0.masks.is_some());
        assert_eq!(wire.dtype, Dtype::Float32);
        let decoded = native_f32(&bytes);
        for (&input, &output) in values.iter().zip(&decoded) {
            if input.is_nan() {
                assert!(output.is_nan());
            } else if input.is_infinite() {
                assert_eq!(input, output);
            } else {
                assert!((input - output).abs() < 0.005, "{input} -> {output}");
            }
        }
        let (_, parts) = decode_range(&message, 0, &[(30, 20)], &DecodeOptions::default()).unwrap();
        assert_eq!(parts[0], bytes[30 * 4..50 * 4]);
    }
}

#[test]
fn non_finite_values_without_masks_are_refused_as_for_float64() {
    let values = field_with_non_finite();
    let n = values.len();
    let order = ByteOrder::Little;
    for (value, explicit) in [
        (f32::NAN, false),
        (f32::NAN, true),
        (f32::INFINITY, false),
        (f32::NEG_INFINITY, true),
    ] {
        let mut data = field(n);
        data[11] = value;
        for options in [
            EncodeOptions::default(),
            // Computing the parameters needs finite values, masks or not.
            EncodeOptions {
                allow_nan: true,
                allow_inf: true,
                ..Default::default()
            },
        ] {
            if explicit && options.allow_nan {
                continue;
            }
            let prepare = |dtype| {
                let desc = descriptor(dtype, n, order, 16);
                if explicit {
                    with_params(desc, 200.0, -8, 0)
                } else {
                    desc
                }
            };
            let error32 = try_encode(&prepare(Dtype::Float32), &f32_bytes(&data, order), &options)
                .unwrap_err();
            let error64 = try_encode(
                &prepare(Dtype::Float64),
                &f64_bytes(&widen(&data), order),
                &options,
            )
            .unwrap_err();
            // Same refusal; only the dtype a message may name differs.
            assert_eq!(error32.replace("float32", "float64"), error64);
        }
    }
}

// ── The float32 range ────────────────────────────────────────────────────────

/// The encoder either refuses `values`, or writes a message that reads back
/// with finite values no further than one packing step from the input.
fn round_trips_or_is_refused(
    desc: &DataObjectDescriptor,
    values: &[f32],
) -> Result<Vec<f32>, String> {
    let data = f32_bytes(values, desc.byte_order);
    let buffered = try_encode(desc, &data, &EncodeOptions::default());
    let streaming = streamed(desc, &data);
    assert_eq!(buffered.is_ok(), streaming.is_ok());
    let message = match buffered {
        Ok(message) => message,
        Err(error) => {
            assert!(error.contains("float32"), "{error}");
            assert!(error.contains("float64"), "{error}");
            return Err(error);
        }
    };
    let decoded = native_f32(&decode_one(&message).1);
    let (_, parts) = decode_range(
        &message,
        0,
        &[(0, values.len() as u64)],
        &DecodeOptions::default(),
    )
    .unwrap();
    assert_eq!(native_f32(&parts[0]), decoded);
    assert!(decoded.iter().all(|v| v.is_finite()), "{decoded:?}");
    Ok(decoded)
}

#[test]
fn computed_parameters_near_the_float32_limit_never_write_an_unreadable_file() {
    for values in [[0.0, f32::MAX], [-f32::MAX, f32::MAX]] {
        for order in ORDERS {
            let outcome = |bits| {
                let desc = descriptor(Dtype::Float32, 2, order, bits);
                round_trips_or_is_refused(&desc, &values)
            };
            // The grid of 1 and 16 bits lifts the largest value to 2^128.
            assert!(outcome(1).is_err(), "{values:?}");
            assert!(outcome(16).is_err(), "{values:?}");
            assert_eq!(outcome(32).unwrap(), values);
        }
    }
    // 24 bits hit both ends exactly.
    let desc = descriptor(Dtype::Float32, 2, ByteOrder::Big, 24);
    assert_eq!(
        round_trips_or_is_refused(&desc, &[0.0, f32::MAX]).unwrap(),
        [0.0, f32::MAX]
    );
}

#[test]
fn given_parameters_near_the_float32_limit_never_write_an_unreadable_file() {
    let max = f64::from(f32::MAX);
    for values in [[0.0, f32::MAX], [-f32::MAX, f32::MAX]] {
        for bits in [1u32, 16, 32] {
            for reference in [0.0, -max, -1e39, 1e39, max] {
                for binary_scale in [-8i64, 0, 96, 97, 104, 112, 113, 127, 128, 129, 200] {
                    let desc = with_params(
                        descriptor(Dtype::Float32, 2, ByteOrder::Little, bits),
                        reference,
                        binary_scale,
                        0,
                    );
                    // Outcomes differ; the contract holds for all of them.
                    let _ = round_trips_or_is_refused(&desc, &values);
                }
            }
        }
    }
    let given = |bits, reference, binary_scale, values: &[f32]| {
        let desc = with_params(
            descriptor(Dtype::Float32, values.len(), ByteOrder::Big, bits),
            reference,
            binary_scale,
            0,
        );
        round_trips_or_is_refused(&desc, values)
    };
    assert!(given(1, 0.0, 128, &[0.0, f32::MAX]).is_err());
    assert!(given(16, 0.0, 127, &[0.0, f32::MAX]).is_err());
    assert_eq!(
        given(32, 0.0, 104, &[0.0, f32::MAX]).unwrap(),
        [0.0, f32::MAX]
    );
    assert_eq!(
        given(32, -max, 97, &[-f32::MAX, f32::MAX]).unwrap(),
        [-f32::MAX, f32::MAX]
    );
    // A reference value beyond float32 cannot be read back, also without
    // packed integers.
    assert!(given(16, 1e39, 0, &[1.0, 2.0]).is_err());
    assert!(given(16, -1e39, 0, &[1.0, 2.0]).is_err());
    assert!(given(0, 1e39, 0, &[1.0, 1.0]).is_err());
    // Only the packed integers that are written count: a large scale is fine
    // while every one of them is zero.
    assert_eq!(given(16, 0.0, 200, &[0.0, 0.0]).unwrap(), [0.0, 0.0]);
}

#[test]
fn a_range_error_names_the_value_and_suggests_a_remedy() {
    let desc = descriptor(Dtype::Float32, 2, ByteOrder::Little, 16);
    let error = try_encode(
        &desc,
        &f32_bytes(&[0.0, f32::MAX], ByteOrder::Little),
        &EncodeOptions::default(),
    )
    .unwrap_err();
    assert!(error.contains("3.4028234663852886e38"), "{error}");
    assert!(error.contains("bits"), "{error}");
    assert!(error.contains("float64"), "{error}");
}

#[test]
fn float64_still_packs_values_beyond_float32() {
    let values = [0.0, 1e60];
    let desc = descriptor(Dtype::Float64, 2, ByteOrder::Little, 16);
    let message = encode_ok(&desc, &f64_bytes(&values, ByteOrder::Little));
    let decoded = native_f64(&decode_one(&message).1);
    assert!((decoded[1] - 1e60).abs() < 1e56);
}

#[test]
fn damaged_parameters_are_an_error_and_not_infinity() {
    // Parameters or packed integers that no value can be read from.
    let damaged = [
        (16u32, 0.0, 200i64, 0i64, vec![0u8, 1, 0, 2]),
        (16, 0.0, 0, -100, vec![0, 1, 0, 2]),
        (16, 1e39, 0, 0, vec![0, 1, 0, 2]),
        (16, 0.0, 200, -50, vec![0, 0, 0, 1]),
        (0, 1e39, 0, 0, vec![]),
        (0, -1e39, 0, 0, vec![]),
    ];
    for (bits, reference, binary_scale, decimal_scale, payload) in damaged {
        let desc = with_params(
            descriptor(Dtype::Float32, 2, ByteOrder::Little, bits),
            reference,
            binary_scale,
            decimal_scale,
        );
        let message = unchecked_message(&desc, &payload);
        let case = format!("bits={bits} R={reference} E={binary_scale} D={decimal_scale}");

        let options = DecodeOptions::default();
        let errors = [
            decode(&message, &options).unwrap_err().to_string(),
            decode_object(&message, 0, &options)
                .unwrap_err()
                .to_string(),
            decode_range(&message, 0, &[(0, 2)], &options)
                .unwrap_err()
                .to_string(),
            tensogram::objects(&message, options.clone())
                .unwrap()
                .next()
                .unwrap()
                .unwrap_err()
                .to_string(),
        ];
        for error in errors {
            assert!(error.contains("float32"), "{case}: {error}");
        }
        let report = validate_message(&message, &ValidateOptions::default());
        assert!(!report.is_ok(), "{case}");
    }
}

// ── Scale factors ────────────────────────────────────────────────────────────

const EXTREME_FACTORS: [(i64, i64); 9] = [
    (0, i32::MIN as i64),
    (0, i32::MAX as i64),
    (i32::MIN as i64, 0),
    (i32::MAX as i64, 0),
    (i32::MIN as i64, i32::MIN as i64),
    (i32::MAX as i64, i32::MAX as i64),
    // Each factor in range, their step infinite or zero.
    (1000, -308),
    (-1000, 308),
    (0, -309),
];

#[test]
fn extreme_scale_factors_are_an_error_on_encoding() {
    let values = [1.0f32, 2.0];
    let order = ByteOrder::Little;
    for (dtype, data) in [
        (Dtype::Float32, f32_bytes(&values, order)),
        (Dtype::Float64, f64_bytes(&widen(&values), order)),
    ] {
        for bits in [1u32, 16] {
            for (binary, decimal) in EXTREME_FACTORS {
                let desc = with_params(descriptor(dtype, 2, order, bits), 0.0, binary, decimal);
                let case = format!("{dtype} bits={bits} E={binary} D={decimal}");
                for error in [
                    try_encode(&desc, &data, &EncodeOptions::default()).expect_err(&case),
                    streamed(&desc, &data).expect_err(&case),
                ] {
                    assert!(error.contains("scale_factor"), "{case}: {error}");
                }
            }
            // Computed parameters take only the decimal scale factor.
            for decimal in [i32::MIN, -309, 309, i32::MAX] {
                let mut desc = descriptor(dtype, 2, order, bits);
                desc.params.insert(
                    "sp_decimal_scale_factor".to_string(),
                    CborValue::Integer(i64::from(decimal).into()),
                );
                let error = try_encode(&desc, &data, &EncodeOptions::default()).unwrap_err();
                assert!(error.contains("decimal_scale_factor"), "{dtype}: {error}");
            }
        }
    }
}

#[test]
fn extreme_scale_factors_are_an_error_on_decoding() {
    let options = DecodeOptions::default();
    for dtype in [Dtype::Float32, Dtype::Float64] {
        for bits in [8u32, 16] {
            let payload = vec![1u8; bits as usize / 8 * 2];
            for (binary, decimal) in EXTREME_FACTORS {
                let desc = with_params(
                    descriptor(dtype, 2, ByteOrder::Little, bits),
                    0.0,
                    binary,
                    decimal,
                );
                let message = unchecked_message(&desc, &payload);
                let case = format!("{dtype} bits={bits} E={binary} D={decimal}");
                for error in [
                    decode(&message, &options).unwrap_err().to_string(),
                    decode_range(&message, 0, &[(0, 2)], &options)
                        .unwrap_err()
                        .to_string(),
                ] {
                    assert!(error.contains("scale_factor"), "{case}: {error}");
                }
                let report = validate_message(&message, &ValidateOptions::default());
                assert!(!report.is_ok(), "{case}");
            }
        }
    }
}

#[test]
fn a_decimal_scale_factor_of_zero_or_within_range_round_trips() {
    let values = [270.0f32, 273.5, 300.0];
    for decimal in [-2i64, 0, 2] {
        let mut desc = descriptor(Dtype::Float32, 3, ByteOrder::Big, 24);
        desc.params.insert(
            "sp_decimal_scale_factor".to_string(),
            CborValue::Integer(decimal.into()),
        );
        let message = encode_ok(&desc, &f32_bytes(&values, ByteOrder::Big));
        for (&value, &out) in values.iter().zip(&native_f32(&decode_one(&message).1)) {
            assert!((value - out).abs() < 0.001, "D={decimal}: {value} -> {out}");
        }
    }
}

/// Descriptors no value can be read from, whatever the payload, with a word
/// of the refusal.
fn unreadable_descriptors() -> Vec<(DataObjectDescriptor, &'static str)> {
    let mut cases = Vec::new();
    for dtype in [Dtype::Float32, Dtype::Float64] {
        let with = |bits, reference, binary, decimal| {
            with_params(
                descriptor(dtype, 2, ByteOrder::Little, bits),
                reference,
                binary,
                decimal,
            )
        };
        for (binary, decimal) in EXTREME_FACTORS {
            cases.push((with(16, 0.0, binary, decimal), "scale_factor"));
        }
        for reference in [f64::NAN, f64::INFINITY] {
            cases.push((with(16, reference, 0, 0), "reference_value"));
            cases.push((with(0, reference, 0, 0), "reference_value"));
        }
        cases.push((with(65, 0.0, 0, 0), "bits_per_value"));
    }
    // Every float32 value would be at least the reference value, or with no
    // bits exactly it.
    for (bits, reference) in [(16, 1e39), (0, 1e39), (0, -1e39)] {
        let desc = descriptor(Dtype::Float32, 2, ByteOrder::Little, bits);
        cases.push((with_params(desc, reference, 0, 0), "float32"));
    }
    cases
}

/// A payload of the length `desc` asks for.
fn payload_for(desc: &DataObjectDescriptor) -> Vec<u8> {
    match desc.params.get("sp_bits_per_value") {
        Some(CborValue::Integer(bits)) => {
            vec![0u8; (i128::from(*bits) as usize * 2).div_ceil(8)]
        }
        other => panic!("no bit count: {other:?}"),
    }
}

#[test]
fn pre_encoded_objects_that_could_not_be_read_are_refused() {
    let meta = GlobalMetadata::default();
    let options = EncodeOptions::default();
    for (desc, word) in unreadable_descriptors() {
        let payload = payload_for(&desc);
        let case = format!("{} {:?}", desc.dtype, desc.params);

        let buffered = encode_pre_encoded(&meta, &[(&desc, &payload)], &options)
            .expect_err(&case)
            .to_string();
        let mut encoder = StreamingEncoder::new(Vec::new(), &meta, &options).unwrap();
        let streaming = encoder
            .write_object_pre_encoded(&desc, &payload)
            .expect_err(&case)
            .to_string();
        for error in [buffered, streaming] {
            assert!(error.contains(word), "{case}: {error}");
        }
        // Nothing of the refused object was written.
        let message = encoder.finish().unwrap();
        assert!(
            decode(&message, &DecodeOptions::default())
                .unwrap()
                .1
                .is_empty()
        );
    }
}

#[cfg(feature = "async")]
#[tokio::test]
async fn async_streaming_refuses_the_same_pre_encoded_objects() {
    let meta = GlobalMetadata::default();
    let options = EncodeOptions::default();
    let mut encoder = tensogram::AsyncStreamingEncoder::new(Vec::new(), &meta, &options)
        .await
        .unwrap();
    for (desc, word) in unreadable_descriptors() {
        let error = encoder
            .write_object_pre_encoded(&desc, &payload_for(&desc))
            .await
            .expect_err(word)
            .to_string();
        assert!(error.contains(word), "{:?}: {error}", desc.params);
    }
    let message = encoder.finish().await.unwrap();
    assert!(
        decode(&message, &DecodeOptions::default())
            .unwrap()
            .1
            .is_empty()
    );
}

#[test]
fn appending_to_a_file_refuses_the_same_descriptors() {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("refused.tgm");
    let mut file = TensogramFile::create(&path).unwrap();
    for (desc, _) in unreadable_descriptors() {
        let data = vec![0u8; 2 * desc.dtype.byte_width()];
        let result = file.append(
            &GlobalMetadata::default(),
            &[(&desc, &data)],
            &EncodeOptions::default(),
        );
        assert!(result.is_err(), "{:?}", desc.params);
    }
    assert_eq!(std::fs::metadata(&path).unwrap().len(), 0);
}

#[test]
fn validate_reports_an_unreadable_descriptor() {
    // The fixtures are sound apart from their parameters.
    let sound = with_params(
        descriptor(Dtype::Float32, 2, ByteOrder::Little, 16),
        1.0,
        0,
        0,
    );
    let report = validate_message(
        &unchecked_message(&sound, &[0; 4]),
        &ValidateOptions::default(),
    );
    assert!(report.is_ok(), "{:?}", report.issues);

    for (desc, word) in unreadable_descriptors() {
        let message = unchecked_message(&desc, &payload_for(&desc));
        for max_level in [ValidationLevel::Integrity, ValidationLevel::Fidelity] {
            let options = ValidateOptions {
                max_level,
                ..Default::default()
            };
            let report = validate_message(&message, &options);
            assert!(
                report
                    .issues
                    .iter()
                    .any(|issue| issue.code == IssueCode::PipelineConfigFailed
                        && issue.description.contains(word)),
                "{:?}: {:?}",
                desc.params,
                report.issues
            );
        }
    }
}

#[test]
fn a_constant_field_reads_back_whatever_its_scale_factors() {
    // With no packed bits every value is the reference value: the scale
    // factors take no part.
    let order = ByteOrder::Big;
    let values = [287.5f32; 3];
    let odd = [(0, 400), (2000, 0), (-2000, -400)];
    for (binary, decimal) in EXTREME_FACTORS.into_iter().chain(odd) {
        for (dtype, data) in [
            (Dtype::Float32, f32_bytes(&values, order)),
            (Dtype::Float64, f64_bytes(&widen(&values), order)),
        ] {
            let case = format!("{dtype} E={binary} D={decimal}");
            let desc = with_params(descriptor(dtype, 3, order, 0), 287.5, binary, decimal);
            let messages = [
                encode_ok(&desc, &data),
                streamed(&desc, &data).unwrap(),
                encode_pre_encoded(
                    &GlobalMetadata::default(),
                    &[(&desc, &[])],
                    &EncodeOptions::default(),
                )
                .unwrap(),
                unchecked_message(&desc, &[]),
            ];
            for message in messages {
                let decoded = decode_one(&message).1;
                let (_, parts) =
                    decode_range(&message, 0, &[(1, 2)], &DecodeOptions::default()).unwrap();
                if dtype == Dtype::Float32 {
                    assert_eq!(native_f32(&decoded), values, "{case}");
                    assert_eq!(native_f32(&parts[0]), values[1..], "{case}");
                } else {
                    assert_eq!(native_f64(&decoded), widen(&values), "{case}");
                    assert_eq!(native_f64(&parts[0]), widen(&values[1..]), "{case}");
                }
                let options = ValidateOptions {
                    max_level: ValidationLevel::Fidelity,
                    ..Default::default()
                };
                let report = validate_message(&message, &options);
                assert!(report.is_ok(), "{case}: {:?}", report.issues);
            }
        }
    }
}

// ── Other dtypes and wrong input ─────────────────────────────────────────────

#[test]
fn every_other_dtype_is_refused_with_the_two_supported_ones() {
    let others = [
        Dtype::Float16,
        Dtype::Bfloat16,
        Dtype::Complex64,
        Dtype::Complex128,
        Dtype::Int8,
        Dtype::Int16,
        Dtype::Int32,
        Dtype::Int64,
        Dtype::Uint8,
        Dtype::Uint16,
        Dtype::Uint32,
        Dtype::Uint64,
        Dtype::Bitmask,
    ];
    let n = 8;
    for dtype in others {
        let len = match dtype.byte_width() {
            0 => n / 8,
            width => n * width,
        };
        let data = vec![0u8; len];
        let computed = descriptor(dtype, n, ByteOrder::Little, 16);
        let explicit = with_params(computed.clone(), 0.0, 0, 0);
        let pre_encoded = encode_pre_encoded(
            &GlobalMetadata::default(),
            &[(&explicit, &[0u8; 16])],
            &EncodeOptions::default(),
        )
        .unwrap_err()
        .to_string();
        for error in [
            try_encode(&computed, &data, &EncodeOptions::default()).unwrap_err(),
            try_encode(&explicit, &data, &EncodeOptions::default()).unwrap_err(),
            streamed(&computed, &data).unwrap_err(),
            pre_encoded,
        ] {
            assert!(
                error.contains("simple_packing")
                    && error.contains("float32")
                    && error.contains("float64")
                    && error.contains(&dtype.to_string()),
                "{dtype}: {error}"
            );
        }
    }
}

#[test]
fn data_of_the_other_float_width_is_refused() {
    let values = field(10);
    let order = ByteOrder::Little;
    let float64_data = f64_bytes(&widen(&values), order);
    let float32_data = f32_bytes(&values, order);
    for (dtype, data) in [
        (Dtype::Float32, &float64_data),
        (Dtype::Float64, &float32_data),
    ] {
        let computed = descriptor(dtype, values.len(), order, 16);
        for desc in [computed.clone(), with_params(computed, 200.0, -8, 0)] {
            let error = try_encode(&desc, data, &EncodeOptions::default()).unwrap_err();
            assert!(error.contains("does not match"), "{dtype}: {error}");
            assert!(streamed(&desc, data).is_err());
        }
    }
}
