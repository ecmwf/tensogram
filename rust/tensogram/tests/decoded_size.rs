// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! A message whose payload holds another number of values than its descriptor
//! says is refused by every way of reading it, and reported by the validator.
//!
//! Such a message is made by rewriting the shape in the descriptor of a
//! message our encoder wrote.

#![cfg(all(
    feature = "szip",
    feature = "zstd",
    feature = "lz4",
    feature = "blosc2",
    feature = "zfp",
    feature = "sz3"
))]

use std::collections::BTreeMap;

use ciborium::Value;
use tensogram::{
    ByteOrder, DataObjectDescriptor, DecodeOptions, Dtype, EncodeOptions, GlobalMetadata,
    IssueCode, TensogramError, ValidateOptions, ValidationLevel, decode, decode_object,
    decode_range, encode, objects, validate_message,
};

const N: u64 = 4096;

#[derive(Clone, Copy)]
struct Codec {
    compression: &'static str,
    encoding: &'static str,
    filter: &'static str,
    dtype: Dtype,
    /// Whether `decode_range` can tell the size of the payload.
    ranged: bool,
    /// `szip_rsi`, of blocks of 16 samples.
    szip_rsi: u64,
}

const fn codec(compression: &'static str, dtype: Dtype, ranged: bool) -> Codec {
    Codec {
        compression,
        encoding: "none",
        filter: "none",
        dtype,
        ranged,
        szip_rsi: 128,
    }
}

/// Whether a payload of [`N`] values described as holding `n` has another
/// number of szip reference sample intervals than its block offsets: it is
/// then refused for that, before anything is decoded.
fn offsets_do_not_fit(codec: Codec, n: u64) -> bool {
    let interval = codec.szip_rsi * 16;
    codec.compression == "szip" && n.div_ceil(interval) != N.div_ceil(interval)
}

const CODECS: [Codec; 12] = [
    codec("none", Dtype::Float32, true),
    Codec {
        compression: "none",
        encoding: "simple_packing",
        filter: "none",
        dtype: Dtype::Float64,
        ranged: true,
        szip_rsi: 128,
    },
    Codec {
        compression: "none",
        encoding: "none",
        filter: "shuffle",
        dtype: Dtype::Float32,
        ranged: false,
        szip_rsi: 128,
    },
    codec("zstd", Dtype::Float32, false),
    codec("lz4", Dtype::Float32, false),
    codec("blosc2", Dtype::Float32, true),
    codec("szip", Dtype::Float32, false),
    // One interval holds every shape tried here, so the number of offsets
    // stays right and the szip decoder has to find the wrong size itself.
    Codec {
        szip_rsi: 4096,
        ..codec("szip", Dtype::Float32, false)
    },
    codec("zfp", Dtype::Float64, true),
    codec("sz3", Dtype::Float64, false),
    codec("rle", Dtype::Bitmask, false),
    codec("roaring", Dtype::Bitmask, false),
];

fn descriptor(codec: Codec, n: u64) -> DataObjectDescriptor {
    let mut params: BTreeMap<String, Value> = BTreeMap::new();
    let mut set = |key: &str, value: Value| {
        params.insert(key.to_string(), value);
    };
    if codec.filter == "shuffle" {
        set("shuffle_element_size", Value::Integer(4.into()));
    }
    if codec.encoding == "simple_packing" {
        set("sp_bits_per_value", Value::Integer(16.into()));
    }
    match codec.compression {
        "szip" => {
            set("szip_rsi", Value::Integer(codec.szip_rsi.into()));
            set("szip_block_size", Value::Integer(16.into()));
            set("szip_flags", Value::Integer(8.into()));
        }
        "zfp" => {
            set("zfp_mode", Value::Text("fixed_rate".into()));
            set("zfp_rate", Value::Float(16.0));
        }
        "sz3" => {
            set("sz3_error_bound_mode", Value::Text("abs".into()));
            set("sz3_error_bound", Value::Float(1e-4));
        }
        _ => {}
    }
    DataObjectDescriptor {
        obj_type: "ntensor".into(),
        ndim: 1,
        shape: vec![n],
        strides: vec![1],
        dtype: codec.dtype,
        byte_order: ByteOrder::native(),
        encoding: codec.encoding.into(),
        filter: codec.filter.into(),
        compression: codec.compression.into(),
        masks: None,
        params,
    }
}

fn data(dtype: Dtype) -> Vec<u8> {
    let n = N as usize;
    match dtype {
        Dtype::Bitmask => (0..n / 8).map(|i| (i / 5) as u8).collect(),
        Dtype::Float64 => (0..n)
            .flat_map(|i| (250.0 + (i as f64 * 0.013).sin() * 30.0).to_ne_bytes())
            .collect(),
        _ => (0..n)
            .flat_map(|i| ((i % 977) as f32 * 0.25).to_ne_bytes())
            .collect(),
    }
}

/// Our encoder's message of [`N`] values, and the same message whose data
/// object descriptor says `n`.
fn messages(codec: Codec, n: u64) -> (Vec<u8>, Vec<u8>) {
    let options = EncodeOptions {
        // So that the rewritten descriptor is not caught by its hash.
        hashing: false,
        ..EncodeOptions::default()
    };
    let written = encode(
        &GlobalMetadata::default(),
        &[(&descriptor(codec, N), &data(codec.dtype))],
        &options,
    )
    .unwrap_or_else(|e| panic!("{}: {e}", codec.compression));
    let relabelled = with_shape(&written, n);
    (written, relabelled)
}

/// The CBOR of a `shape` entry of one dimension that takes two bytes.
fn shape_entry(n: u64) -> Vec<u8> {
    let n = u16::try_from(n).unwrap();
    assert!(n > 255, "another CBOR width");
    let mut entry = b"\x65shape\x81\x19".to_vec();
    entry.extend(n.to_be_bytes());
    entry
}

/// `message` with the shape of its data object, the last one written, set to
/// `n`.
fn with_shape(message: &[u8], n: u64) -> Vec<u8> {
    let old = shape_entry(N);
    let at = message
        .windows(old.len())
        .rposition(|window| window == old)
        .expect("a shape entry");
    let mut patched = message.to_vec();
    patched[at..at + old.len()].copy_from_slice(&shape_entry(n));
    patched
}

fn size_refusal<T>(result: Result<T, TensogramError>, offsets_misfit: bool, context: &str) {
    match result {
        Ok(_) => panic!("{context}: decoded"),
        Err(TensogramError::Metadata(reason)) if offsets_misfit => {
            assert!(
                reason.contains("reference sample intervals"),
                "{context}: {reason}"
            );
        }
        Err(TensogramError::Encoding(reason)) if !offsets_misfit => {
            // Uncompressed payloads are refused by their length, before
            // decoding; an szip stream that stops early is an szip error.
            assert!(
                reason.contains("decoded size mismatch")
                    || reason.contains("decoded byte(s) but frame payload")
                    || reason.contains("szip error"),
                "{context}: {reason}"
            );
        }
        Err(other) => panic!("{context}: {other}"),
    }
}

#[test]
fn every_way_of_decoding_refuses_a_payload_of_another_size() {
    let options = DecodeOptions::default();
    for codec in CODECS {
        let name = codec.compression;
        let (written, _) = messages(codec, N);
        let (_, whole) = decode(&written, &options)
            .unwrap_or_else(|e| panic!("{name}, filter {}: {e}", codec.filter));
        let expected = match codec.dtype {
            Dtype::Bitmask => N as usize / 8,
            dtype => N as usize * dtype.byte_width(),
        };
        assert_eq!(whole[0].1.len(), expected, "{name}");

        for n in [N - 1000, N - 64, N + 64, N + 1000] {
            let (_, wrong) = messages(codec, n);
            assert_eq!(
                tensogram::decode_descriptors(&wrong).unwrap().1[0].shape,
                [n],
                "{name}"
            );
            let context = format!("{name}, filter {}, {n} of {N} values", codec.filter);
            let misfit = offsets_do_not_fit(codec, n);
            size_refusal(decode(&wrong, &options), misfit, &context);
            size_refusal(decode_object(&wrong, 0, &options), misfit, &context);
            let first = objects(&wrong, options.clone()).unwrap().next().unwrap();
            size_refusal(first, misfit, &context);
            if codec.ranged {
                let part = decode_range(&wrong, 0, &[(8, 16)], &options);
                size_refusal(part, misfit, &context);
            }
        }
    }
}

#[test]
fn the_validator_reports_a_payload_of_another_size() {
    for codec in CODECS {
        for n in [N - 1000, N + 1000] {
            for max_level in [ValidationLevel::Integrity, ValidationLevel::Fidelity] {
                let options = ValidateOptions {
                    max_level,
                    ..ValidateOptions::default()
                };
                let (written, wrong) = messages(codec, n);
                let context = format!(
                    "{}, {}, {}, {n} of {N} values, {max_level:?}",
                    codec.compression, codec.encoding, codec.filter
                );
                assert!(validate_message(&written, &options).is_ok(), "{context}");
                let report = validate_message(&wrong, &options);
                let found: Vec<IssueCode> = report
                    .issues
                    .iter()
                    .map(|i| i.code)
                    .filter(|code| {
                        matches!(
                            code,
                            IssueCode::DecodedSizeMismatch
                                | IssueCode::DecodePipelineFailed
                                | IssueCode::DecodeObjectFailed
                                | IssueCode::PipelineConfigFailed
                        )
                    })
                    .collect();
                assert_eq!(
                    found.first().copied(),
                    reported(codec, n, max_level),
                    "{context}: {:?}",
                    report.issues
                );
            }
        }
    }
}

/// The code the validator gives a payload of [`N`] values described as holding
/// `n`: `DecodedSizeMismatch`, but for the cases below.
fn reported(codec: Codec, n: u64, level: ValidationLevel) -> Option<IssueCode> {
    let plain = codec.compression == "none" && codec.filter == "none";
    if plain && codec.encoding == "none" {
        // Only the fidelity level looks at objects stored as they are.
        return (level == ValidationLevel::Fidelity).then_some(IssueCode::DecodedSizeMismatch);
    }
    // Refused by its block offsets, before there is a pipeline to run.
    if offsets_do_not_fit(codec, n) {
        return Some(IssueCode::PipelineConfigFailed);
    }
    // Refused by its length before decoding, or an szip stream that stops
    // before the last value: a failed decode.
    if plain || (codec.compression == "szip" && n > N) {
        return Some(IssueCode::DecodePipelineFailed);
    }
    Some(IssueCode::DecodedSizeMismatch)
}
