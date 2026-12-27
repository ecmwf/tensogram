// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! ZFP and SZ3 read their input as float64 numbers.  Any other dtype, and
//! any encoding or filter that runs before them, would be stored as wrong
//! values, so every way of writing or reading such an object must refuse it.

#![cfg(all(feature = "zfp", feature = "sz3", feature = "lz4"))]

use std::collections::BTreeMap;

use ciborium::Value;
use tensogram::streaming::StreamingEncoder;
use tensogram::validate::{IssueCode, IssueSeverity, ValidationLevel};
use tensogram::{
    ByteOrder, DataObjectDescriptor, DecodeOptions, Dtype, EncodeOptions, GlobalMetadata,
    TensogramError, TensogramFile, ValidateOptions, decode, decode_descriptors, decode_object,
    decode_range, encode, encode_pre_encoded, objects, validate_message,
};

const CODECS: [&str; 2] = ["zfp", "sz3"];

const NOT_FLOAT64: [Dtype; 14] = [
    Dtype::Float16,
    Dtype::Bfloat16,
    Dtype::Float32,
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

const NUM_VALUES: usize = 64;

fn text(value: &str) -> Value {
    Value::Text(value.into())
}

fn codec_params(codec: &str) -> Vec<(&'static str, Value)> {
    if codec == "zfp" {
        vec![
            ("zfp_mode", text("fixed_accuracy")),
            ("zfp_tolerance", Value::Float(1e-6)),
        ]
    } else {
        vec![
            ("sz3_error_bound_mode", text("abs")),
            ("sz3_error_bound", Value::Float(1e-6)),
        ]
    }
}

fn descriptor(
    dtype: Dtype,
    encoding: &str,
    filter: &str,
    compression: &str,
    params: Vec<(&str, Value)>,
) -> DataObjectDescriptor {
    DataObjectDescriptor {
        obj_type: "ntensor".into(),
        ndim: 1,
        shape: vec![NUM_VALUES as u64],
        strides: vec![1],
        dtype,
        byte_order: ByteOrder::native(),
        encoding: encoding.into(),
        filter: filter.into(),
        compression: compression.into(),
        masks: None,
        params: params
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect::<BTreeMap<_, _>>(),
    }
}

/// Finite input of the right length for `dtype`.
fn raw_bytes(dtype: Dtype) -> Vec<u8> {
    match dtype {
        Dtype::Bitmask => vec![0x5A; NUM_VALUES.div_ceil(8)],
        Dtype::Float64 => (0..NUM_VALUES)
            .flat_map(|i| (250.0 + i as f64 * 0.5).to_ne_bytes())
            .collect(),
        _ => vec![0x11; NUM_VALUES * dtype.byte_width()],
    }
}

/// The message must name the codec, say what it was given, say what it
/// accepts and name what to use for other types.
fn assert_explains(message: &str, codec: &str, given: &str) {
    for part in [
        codec, given, "float64", "zstd", "lz4", "blosc2", "szip", "shuffle",
    ] {
        assert!(
            message.contains(part),
            "error for {codec} given {given} does not mention {part:?}: {message}"
        );
    }
}

fn assert_encoding_error(result: Result<(), TensogramError>, codec: &str, given: &str) {
    match result {
        Err(TensogramError::Encoding(message)) => assert_explains(&message, codec, given),
        other => panic!("{codec} given {given}: expected an encoding error, got {other:?}"),
    }
}

/// Every refused combination for `codec`: the descriptor, its input bytes,
/// and the words the error must use for what was wrong.
fn refused(codec: &str) -> Vec<(DataObjectDescriptor, Vec<u8>, String)> {
    let mut cases: Vec<_> = NOT_FLOAT64
        .into_iter()
        .map(|dtype| {
            (
                descriptor(dtype, "none", "none", codec, codec_params(codec)),
                raw_bytes(dtype),
                dtype.to_string(),
            )
        })
        .collect();

    let mut params = codec_params(codec);
    params.push(("sp_bits_per_value", Value::Integer(16.into())));
    cases.push((
        descriptor(Dtype::Float64, "simple_packing", "none", codec, params),
        raw_bytes(Dtype::Float64),
        "simple_packing".into(),
    ));

    let mut params = codec_params(codec);
    params.push(("shuffle_element_size", Value::Integer(8.into())));
    cases.push((
        descriptor(Dtype::Float64, "none", "shuffle", codec, params),
        raw_bytes(Dtype::Float64),
        "shuffle".into(),
    ));
    cases
}

#[test]
fn buffered_encode_refuses_what_the_codec_would_corrupt() {
    for codec in CODECS {
        for (desc, data, given) in refused(codec) {
            let result = encode(
                &GlobalMetadata::default(),
                &[(&desc, &data)],
                &EncodeOptions::default(),
            );
            assert_encoding_error(result.map(drop), codec, &given);
        }
    }
}

/// A caller that names the codec and none of its parameters still learns that
/// the dtype is the problem.
#[test]
fn the_dtype_is_reported_before_any_missing_parameter() {
    for codec in CODECS {
        let desc = descriptor(Dtype::Float32, "none", "none", codec, vec![]);
        let result = encode(
            &GlobalMetadata::default(),
            &[(&desc, &raw_bytes(Dtype::Float32))],
            &EncodeOptions::default(),
        );
        assert_encoding_error(result.map(drop), codec, "float32");
    }
}

#[test]
fn pre_encoded_encode_refuses_the_same_descriptors() {
    for codec in CODECS {
        for (desc, data, given) in refused(codec) {
            let result = encode_pre_encoded(
                &GlobalMetadata::default(),
                &[(&desc, &data)],
                &EncodeOptions::default(),
            );
            assert_encoding_error(result.map(drop), codec, &given);
        }
    }
}

#[test]
fn streaming_encoder_writes_nothing_for_a_refused_object() {
    let meta = GlobalMetadata::default();
    let mut encoder = StreamingEncoder::new(Vec::new(), &meta, &EncodeOptions::default()).unwrap();
    let before = encoder.bytes_written();

    for codec in CODECS {
        for (desc, data, given) in refused(codec) {
            assert_encoding_error(encoder.write_object(&desc, &data), codec, &given);
            assert_encoding_error(
                encoder.write_object_pre_encoded(&desc, &data),
                codec,
                &given,
            );
        }
    }

    assert_eq!(encoder.bytes_written(), before);
    let message = encoder.finish().unwrap();
    let (_, decoded) = decode(&message, &DecodeOptions::default()).unwrap();
    assert!(decoded.is_empty());
}

#[cfg(feature = "async-write")]
#[tokio::test]
async fn async_streaming_encoder_writes_nothing_for_a_refused_object() {
    use tensogram::streaming_async::AsyncStreamingEncoder;

    let meta = GlobalMetadata::default();
    let mut encoder = AsyncStreamingEncoder::new(Vec::new(), &meta, &EncodeOptions::default())
        .await
        .unwrap();
    let before = encoder.bytes_written();

    for codec in CODECS {
        for (desc, data, given) in refused(codec) {
            assert_encoding_error(encoder.write_object(&desc, &data).await, codec, &given);
            assert_encoding_error(
                encoder.write_object_pre_encoded(&desc, &data).await,
                codec,
                &given,
            );
        }
    }

    assert_eq!(encoder.bytes_written(), before);
}

#[test]
fn file_append_leaves_the_file_as_it_was() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("refused.tgm");
    let mut file = TensogramFile::create(&path).unwrap();
    let desc = descriptor(Dtype::Float32, "none", "none", "zfp", codec_params("zfp"));
    let result = file.append(
        &GlobalMetadata::default(),
        &[(&desc, &raw_bytes(Dtype::Float32))],
        &EncodeOptions::default(),
    );
    assert_encoding_error(result, "zfp", "float32");
    assert_eq!(std::fs::metadata(&path).unwrap().len(), 0);
}

#[test]
fn float64_is_still_accepted() {
    for codec in CODECS {
        let desc = descriptor(Dtype::Float64, "none", "none", codec, codec_params(codec));
        let data = raw_bytes(Dtype::Float64);
        let message = encode(
            &GlobalMetadata::default(),
            &[(&desc, &data)],
            &EncodeOptions::default(),
        )
        .unwrap();
        let (_, decoded) = decode(&message, &DecodeOptions::default()).unwrap();
        assert_eq!(decoded[0].1.len(), data.len());
        for (a, b) in decoded[0]
            .1
            .as_chunks::<8>()
            .0
            .iter()
            .zip(data.as_chunks::<8>().0.iter())
        {
            let a = f64::from_ne_bytes(*a);
            let b = f64::from_ne_bytes(*b);
            assert!((a - b).abs() <= 1e-6, "{codec}: got {a}, want {b}");
        }
    }
}

/// A message whose descriptor claims `codec` for a refused combination, as
/// found in data written before the combination was refused.  It is written
/// with lz4, whose name is as long as the codec's, and the descriptor is then
/// renamed in place.
fn message_with_refused_descriptor(
    codec: &str,
    desc: &DataObjectDescriptor,
    data: &[u8],
) -> Vec<u8> {
    let mut desc = desc.clone();
    desc.compression = "lz4".into();
    let mut message = encode(
        &GlobalMetadata::default(),
        &[(&desc, data)],
        &EncodeOptions {
            hashing: false,
            ..Default::default()
        },
    )
    .unwrap();

    // A three-character CBOR text string.
    let from = b"\x63lz4";
    let found: Vec<usize> = (0..message.len() - from.len())
        .filter(|&i| message[i..].starts_with(from))
        .collect();
    assert_eq!(found.len(), 1, "the codec name must occur once");
    message[found[0] + 1..found[0] + 4].copy_from_slice(codec.as_bytes());
    message
}

#[test]
fn reading_a_refused_descriptor_is_an_error_not_wrong_numbers() {
    for codec in CODECS {
        for (desc, data, given) in refused(codec) {
            let message = message_with_refused_descriptor(codec, &desc, &data);
            let options = DecodeOptions::default();

            let mut results = vec![
                ("decode", decode(&message, &options).map(drop)),
                (
                    "decode_object",
                    decode_object(&message, 0, &options).map(drop),
                ),
                (
                    "decode_range",
                    decode_range(&message, 0, &[(0, 8)], &options).map(drop),
                ),
            ];
            let mut iter = objects(&message, options.clone()).unwrap();
            results.push(("objects", iter.next().unwrap().map(drop)));

            // Range decoding has its own, earlier refusals of a filtered or
            // bitmask object.
            let ranged_elsewhere = desc.filter != "none" || desc.dtype == Dtype::Bitmask;
            for (entry, result) in results {
                let error = result.expect_err(&format!("{entry}: {codec} given {given}"));
                if !(entry == "decode_range" && ranged_elsewhere) {
                    assert_explains(&error.to_string(), codec, &given);
                }
            }

            // The descriptor itself stays readable, for inspection.
            let (_, descriptors) = decode_descriptors(&message).unwrap();
            assert_eq!(descriptors[0].compression, codec);
        }
    }
}

#[test]
fn validate_reports_a_refused_descriptor_at_the_metadata_level() {
    for codec in CODECS {
        for (desc, data, given) in refused(codec) {
            let message = message_with_refused_descriptor(codec, &desc, &data);
            let report = validate_message(&message, &ValidateOptions::default());
            let issue = report
                .issues
                .iter()
                .find(|i| i.code == IssueCode::UnsupportedCodecInput)
                .unwrap_or_else(|| panic!("{codec} given {given}: {:?}", report.issues));
            assert_eq!(issue.severity, IssueSeverity::Error);
            assert_eq!(issue.level, ValidationLevel::Metadata);
            assert_eq!(issue.object_index, Some(0));
            assert_explains(&issue.description, codec, &given);
        }
    }
}

#[test]
fn validate_accepts_float64() {
    for codec in CODECS {
        let desc = descriptor(Dtype::Float64, "none", "none", codec, codec_params(codec));
        let message = encode(
            &GlobalMetadata::default(),
            &[(&desc, &raw_bytes(Dtype::Float64))],
            &EncodeOptions::default(),
        )
        .unwrap();
        let report = validate_message(&message, &ValidateOptions::default());
        assert!(report.issues.is_empty(), "{codec}: {:?}", report.issues);
    }
}
