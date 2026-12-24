// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! An object with no elements is written, read and validated with every
//! compression.

use std::collections::BTreeMap;

use ciborium::Value;
use tensogram::streaming::StreamingEncoder;
use tensogram::validate::{IssueSeverity, ValidationLevel};
use tensogram::{
    ByteOrder, DataObjectDescriptor, DecodeOptions, Dtype, EncodeOptions, GlobalMetadata,
    ValidateOptions, decode, decode_range, encode, validate_message,
};

/// A compression's name, the dtype it is used with here, and its parameters.
type Compression = (&'static str, Dtype, Vec<(&'static str, Value)>);

/// Every compression built in.
fn compressions() -> Vec<Compression> {
    [
        ("none", Dtype::Float64, vec![]),
        ("rle", Dtype::Bitmask, vec![]),
        ("roaring", Dtype::Bitmask, vec![]),
        #[cfg(any(feature = "szip", feature = "szip-pure"))]
        (
            "szip",
            Dtype::Float32,
            vec![
                ("szip_rsi", Value::Integer(128.into())),
                ("szip_block_size", Value::Integer(16.into())),
                ("szip_flags", Value::Integer(8.into())),
            ],
        ),
        #[cfg(any(feature = "zstd", feature = "zstd-pure"))]
        ("zstd", Dtype::Float32, vec![]),
        #[cfg(feature = "lz4")]
        ("lz4", Dtype::Float32, vec![]),
        #[cfg(feature = "blosc2")]
        ("blosc2", Dtype::Float32, vec![]),
        #[cfg(feature = "zfp")]
        (
            "zfp",
            Dtype::Float64,
            vec![
                ("zfp_mode", Value::Text("fixed_rate".into())),
                ("zfp_rate", Value::Float(16.0)),
            ],
        ),
        #[cfg(feature = "sz3")]
        (
            "sz3",
            Dtype::Float64,
            vec![
                ("sz3_error_bound_mode", Value::Text("abs".into())),
                ("sz3_error_bound", Value::Float(1e-6)),
            ],
        ),
    ]
    .into()
}

fn descriptor(compression: &str, dtype: Dtype, params: Vec<(&str, Value)>) -> DataObjectDescriptor {
    DataObjectDescriptor {
        obj_type: "ntensor".into(),
        ndim: 1,
        shape: vec![0],
        strides: vec![1],
        dtype,
        byte_order: ByteOrder::native(),
        encoding: "none".into(),
        filter: "none".into(),
        compression: compression.into(),
        masks: None,
        params: params
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect::<BTreeMap<_, _>>(),
    }
}

fn check_message(message: &[u8], compression: &str, dtype: Dtype) {
    let (_, objects) = decode(message, &DecodeOptions::default())
        .unwrap_or_else(|e| panic!("{compression}: decode: {e}"));
    assert_eq!(objects.len(), 1, "{compression}");
    assert!(objects[0].1.is_empty(), "{compression}");

    // Partial decoding, where the compression and dtype offer it.
    if dtype != Dtype::Bitmask && matches!(compression, "none" | "szip" | "blosc2" | "zfp") {
        let (_, parts) = decode_range(message, 0, &[(0, 0)], &DecodeOptions::default())
            .unwrap_or_else(|e| panic!("{compression}: decode_range: {e}"));
        assert!(parts[0].is_empty(), "{compression}");
    }

    let report = validate_message(
        message,
        &ValidateOptions {
            max_level: ValidationLevel::Fidelity,
            ..Default::default()
        },
    );
    // Warnings are left aside: they concern how a stream declares its frames,
    // not what an object holds.
    let errors: Vec<_> = report
        .issues
        .iter()
        .filter(|i| i.severity == IssueSeverity::Error)
        .collect();
    assert!(errors.is_empty(), "{compression}: {errors:?}");
}

#[test]
fn empty_object_round_trips_with_every_compression() {
    for (compression, dtype, params) in compressions() {
        let desc = descriptor(compression, dtype, params);
        let message = encode(
            &GlobalMetadata::default(),
            &[(&desc, &[])],
            &EncodeOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{compression}: encode: {e}"));
        check_message(&message, compression, dtype);
    }
}

#[test]
fn streaming_encoder_writes_an_empty_object_with_every_compression() {
    for (compression, dtype, params) in compressions() {
        let desc = descriptor(compression, dtype, params);
        let mut encoder = StreamingEncoder::new(
            Vec::new(),
            &GlobalMetadata::default(),
            &EncodeOptions::default(),
        )
        .unwrap();
        encoder
            .write_object(&desc, &[])
            .unwrap_or_else(|e| panic!("{compression}: write_object: {e}"));
        check_message(&encoder.finish().unwrap(), compression, dtype);
    }
}

/// The stages that run before the codec take an empty array too.
#[test]
fn empty_object_round_trips_through_encoding_and_filter() {
    let int = |value: i64| Value::Integer(value.into());
    for (compression, dtype, codec_params) in compressions() {
        if dtype == Dtype::Bitmask || matches!(compression, "zfp" | "sz3") {
            continue;
        }
        for (encoding, filter) in [("simple_packing", "none"), ("none", "shuffle")] {
            let mut params = codec_params.clone();
            if encoding == "simple_packing" {
                params.push(("sp_bits_per_value", int(16)));
            } else {
                params.push(("shuffle_element_size", int(8)));
            }
            let mut desc = descriptor(compression, Dtype::Float64, params);
            desc.encoding = encoding.into();
            desc.filter = filter.into();
            let context = format!("{encoding}/{filter}/{compression}");
            let message = encode(
                &GlobalMetadata::default(),
                &[(&desc, &[])],
                &EncodeOptions::default(),
            )
            .unwrap_or_else(|e| panic!("{context}: encode: {e}"));
            let (_, objects) = decode(&message, &DecodeOptions::default())
                .unwrap_or_else(|e| panic!("{context}: decode: {e}"));
            assert!(objects[0].1.is_empty(), "{context}");
        }
    }
}
