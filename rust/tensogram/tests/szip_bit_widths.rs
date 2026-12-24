// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! szip reads every sample from a whole number of bytes.  What it can take
//! comes back exactly; everything else is refused, on writing and on reading.

#![cfg(any(feature = "szip", feature = "szip-pure"))]

use std::collections::BTreeMap;

use ciborium::Value;
use tensogram::streaming::StreamingEncoder;
use tensogram::validate::{IssueCode, ValidationLevel};
use tensogram::{
    ByteOrder, CompressionBackend, DataObjectDescriptor, DataPipeline, DecodeOptions, Dtype,
    EncodeOptions, GlobalMetadata, PackingValues, TensogramError, ValidateOptions, apply_pipeline,
    decode, decode_object, decode_range, encode, encode_pre_encoded, objects, validate_message,
};
use tensogram_encodings::simple_packing::compute_params;

/// The writer and reader backends.  A build with one szip library uses it for
/// both names.
const BACKENDS: [CompressionBackend; 2] = [CompressionBackend::Ffi, CompressionBackend::Pure];

const WHOLE_BYTE_BITS: [u32; 4] = [8, 16, 24, 32];

const LENGTHS: [usize; 5] = [1, 7, 128, 4099, 20000];

fn int(value: u64) -> Value {
    Value::Integer(value.into())
}

fn descriptor(num_values: usize, dtype: Dtype, compression: &str) -> DataObjectDescriptor {
    let mut params = BTreeMap::new();
    if compression == "szip" {
        params.insert("szip_rsi".to_string(), int(128));
        params.insert("szip_block_size".to_string(), int(16));
        params.insert("szip_flags".to_string(), int(8));
    }
    DataObjectDescriptor {
        obj_type: "ntensor".to_string(),
        ndim: 1,
        shape: vec![num_values as u64],
        strides: vec![1],
        dtype,
        byte_order: ByteOrder::native(),
        encoding: "none".to_string(),
        filter: "none".to_string(),
        compression: compression.to_string(),
        masks: None,
        params,
    }
}

/// `simple_packing` of `values` at `bits`, with every parameter present.
fn packed(values: &[f64], bits: u32, compression: &str) -> DataObjectDescriptor {
    let mut desc = descriptor(values.len(), Dtype::Float64, compression);
    let p = compute_params(values, bits, 0).unwrap();
    desc.encoding = "simple_packing".to_string();
    for (key, value) in [
        ("sp_reference_value", Value::Float(p.reference_value)),
        (
            "sp_binary_scale_factor",
            Value::Integer(i64::from(p.binary_scale_factor).into()),
        ),
        ("sp_decimal_scale_factor", int(0)),
        ("sp_bits_per_value", int(bits.into())),
    ] {
        desc.params.insert(key.to_string(), value);
    }
    desc
}

fn shuffled(mut desc: DataObjectDescriptor, element_size: usize) -> DataObjectDescriptor {
    desc.filter = "shuffle".to_string();
    desc.params
        .insert("shuffle_element_size".to_string(), int(element_size as u64));
    desc
}

/// Values that exercise the whole packed range and do not compress.
fn noise(n: usize) -> Vec<f64> {
    let mut state = 0x1234_5678_9abc_def1_u64;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            227.0 + (state % 1_000_000) as f64 * 47e-6
        })
        .collect()
}

fn smooth(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| 250.0 + 23.0 * (i as f64 * 0.01).sin())
        .collect()
}

fn bytes(values: &[f64]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_ne_bytes()).collect()
}

fn write_with(desc: &DataObjectDescriptor, data: &[u8], backend: CompressionBackend) -> Vec<u8> {
    let options = EncodeOptions {
        compression_backend: backend,
        ..Default::default()
    };
    encode(&GlobalMetadata::default(), &[(desc, data)], &options)
        .unwrap_or_else(|e| panic!("encode: {e}"))
}

fn read_with(message: &[u8], backend: CompressionBackend) -> Vec<u8> {
    let options = DecodeOptions {
        compression_backend: backend,
        ..Default::default()
    };
    let (_, mut objects) = decode(message, &options).unwrap_or_else(|e| panic!("decode: {e}"));
    objects.remove(0).1
}

/// The object comes back as it does without compression.
fn assert_same_as_uncompressed(desc: &DataObjectDescriptor, data: &[u8], context: &str) {
    let mut plain = desc.clone();
    plain.compression = "none".to_string();
    let expected = read_with(
        &write_with(&plain, data, CompressionBackend::Ffi),
        CompressionBackend::Ffi,
    );
    for writer in BACKENDS {
        let message = write_with(desc, data, writer);
        for reader in BACKENDS {
            assert!(
                read_with(&message, reader) == expected,
                "{context}: written by {writer:?}, read by {reader:?}"
            );
        }
    }
}

#[test]
fn whole_byte_bit_counts_round_trip() {
    for bits in WHOLE_BYTE_BITS {
        for n in LENGTHS {
            for values in [smooth(n), noise(n), vec![273.15; n]] {
                let desc = packed(&values, bits, "szip");
                let data = bytes(&values);
                assert_same_as_uncompressed(&desc, &data, &format!("{bits} bits, {n} values"));
                assert_same_as_uncompressed(
                    &shuffled(desc, bits as usize / 8),
                    &data,
                    &format!("{bits} bits, {n} values, shuffled"),
                );
            }
        }
    }
}

#[test]
fn whole_byte_bit_counts_decode_ranges() {
    for (bits, backend) in WHOLE_BYTE_BITS
        .into_iter()
        .flat_map(|bits| BACKENDS.map(|backend| (bits, backend)))
    {
        let options = DecodeOptions {
            compression_backend: backend,
            ..Default::default()
        };
        for n in LENGTHS {
            let values = noise(n);
            let message = write_with(&packed(&values, bits, "szip"), &bytes(&values), backend);
            let full = read_with(&message, backend);
            let n = n as u64;
            for (offset, count) in [(0, n), (0, 1), (n - 1, 1), (n / 2, n - n / 2), (n / 3, 1)] {
                let (_, parts) = decode_range(&message, 0, &[(offset, count)], &options).unwrap();
                let start = offset as usize * 8;
                assert!(
                    parts.concat() == full[start..start + count as usize * 8],
                    "{backend:?}, {bits} bits, {n} values: range ({offset}, {count})"
                );
            }
        }
    }
}

#[test]
fn integer_and_float_samples_round_trip() {
    let n = 4099;
    for dtype in [
        Dtype::Int8,
        Dtype::Uint8,
        Dtype::Int16,
        Dtype::Uint16,
        Dtype::Float16,
        Dtype::Bfloat16,
        Dtype::Int32,
        Dtype::Uint32,
        Dtype::Float32,
    ] {
        // Bit patterns that are finite numbers for the floating-point types.
        let mask = if format!("{dtype}").contains("int") {
            0xff
        } else {
            0x3f
        };
        let data: Vec<u8> = noise(n * dtype.byte_width())
            .iter()
            .map(|v| (v.to_bits() >> 8) as u8 & mask)
            .collect();
        assert_same_as_uncompressed(&descriptor(n, dtype, "szip"), &data, &dtype.to_string());
    }
}

/// The shuffle filter hands szip single bytes, whatever the dtype.
#[test]
fn shuffled_wide_and_bit_samples_round_trip() {
    let n = 128;
    for dtype in [
        Dtype::Float64,
        Dtype::Int64,
        Dtype::Uint64,
        Dtype::Complex64,
        Dtype::Complex128,
        Dtype::Bitmask,
    ] {
        let width = dtype.byte_width();
        let len = if width == 0 { n / 8 } else { n * width };
        let data: Vec<u8> = (0..len).map(|i| (i % 61) as u8).collect();
        let desc = shuffled(descriptor(n, dtype, "szip"), width.max(1));
        assert_same_as_uncompressed(&desc, &data, &dtype.to_string());
    }
}

/// The message of each result, which must be an encoding error.
fn encoding_errors(results: Vec<Result<(), TensogramError>>) -> Vec<String> {
    results
        .into_iter()
        .map(|result| match result {
            Err(TensogramError::Encoding(message)) => message,
            other => panic!("expected an encoding error, got {other:?}"),
        })
        .collect()
}

/// Every way of writing the object with its bytes already encoded fails, with
/// the same explanation.
fn pre_encoded_refusals(desc: &DataObjectDescriptor, data: &[u8]) -> Vec<String> {
    let meta = GlobalMetadata::default();
    let options = EncodeOptions::default();
    let mut streaming = StreamingEncoder::new(Vec::new(), &meta, &options).unwrap();
    encoding_errors(vec![
        encode_pre_encoded(&meta, &[(desc, data)], &options).map(|_| ()),
        streaming.write_object_pre_encoded(desc, data),
    ])
}

/// Every way of writing the object fails, with the same explanation.
fn refusals(desc: &DataObjectDescriptor, data: &[u8]) -> Vec<String> {
    let meta = GlobalMetadata::default();
    let options = EncodeOptions::default();
    let mut streaming = StreamingEncoder::new(Vec::new(), &meta, &options).unwrap();
    let mut messages = encoding_errors(vec![
        encode(&meta, &[(desc, data)], &options).map(|_| ()),
        streaming.write_object(desc, data),
    ]);
    messages.extend(pre_encoded_refusals(desc, data));
    messages
}

/// The refusals of a `simple_packing` object that szip cannot take at `bits`,
/// both after the shuffle filter and without it.  Without it, bit counts below
/// 32 are stored as `simple_packing_aligned` by the encoders, so only bytes
/// that the caller has encoded are refused.
fn check_packing_refused(desc: DataObjectDescriptor, data: &[u8], bits: u32) {
    let why = if bits < 32 {
        "8, 16, 24 or 32 bits"
    } else {
        "at most 32 bits"
    };
    let plain = if bits < 32 {
        pre_encoded_refusals(&desc, data)
    } else {
        refusals(&desc, data)
    };
    for message in refusals(&shuffled(desc, 1), data).into_iter().chain(plain) {
        for expected in [
            &format!("values of {bits} bits"),
            why,
            "zstd, lz4 or blosc2",
        ] {
            assert!(message.contains(expected), "{bits} bits: {message}");
        }
        assert!(!message.contains("damaged"), "{bits} bits: {message}");
    }
}

/// The bit counts that `simple_packing` with szip does not store under that
/// name.
fn other_bit_counts() -> impl Iterator<Item = u32> {
    (1..=64).filter(|bits| !WHOLE_BYTE_BITS.contains(bits))
}

#[test]
fn other_bit_counts_are_refused_on_writing() {
    let values = noise(128);
    let data = bytes(&values);
    for bits in other_bit_counts() {
        check_packing_refused(packed(&values, bits, "szip"), &data, bits);
    }
}

/// Bit counts that are derived from the data, not given by the caller.
#[test]
fn bit_count_is_refused_when_the_other_parameters_are_computed() {
    let mut desc = descriptor(64, Dtype::Float64, "szip");
    desc.encoding = "simple_packing".to_string();
    desc.params.insert("sp_bits_per_value".to_string(), int(40));
    let error = encode(
        &GlobalMetadata::default(),
        &[(&desc, &bytes(&smooth(64)))],
        &EncodeOptions::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("values of 40 bits"), "{error}");
}

#[test]
fn samples_szip_cannot_hold_are_refused() {
    for (dtype, bits, len) in [
        (Dtype::Float64, 64, 512),
        (Dtype::Int64, 64, 512),
        (Dtype::Uint64, 64, 512),
        (Dtype::Complex64, 64, 512),
        (Dtype::Complex128, 128, 1024),
        (Dtype::Bitmask, 1, 8),
    ] {
        for message in refusals(&descriptor(64, dtype, "szip"), &vec![0; len]) {
            for expected in [
                &format!("values of {bits} bits"),
                "8, 16, 24 or 32 bits",
                "shuffle",
                "zstd, lz4 or blosc2",
            ] {
                assert!(message.contains(expected), "{dtype}: {message}");
            }
        }
    }
}

/// `szip_flags` that do not round-trip, and what the refusal calls them.
const REFUSED_FLAGS: [(u64, &str); 2] = [(16, "AEC_RESTRICTED (16)"), (32, "AEC_PAD_RSI (32)")];

#[test]
fn unsupported_flags_are_refused_on_writing() {
    let values = noise(128);
    let data = bytes(&values);
    for (flag, name) in REFUSED_FLAGS {
        let mut desc = packed(&values, 16, "szip");
        desc.params.insert("szip_flags".to_string(), int(8 | flag));
        for message in refusals(&desc, &data) {
            assert!(message.contains(name), "{message}");
        }
    }
}

#[test]
fn unsupported_flags_are_refused_on_reading() {
    let values = noise(128);
    // 72 is written as two bytes of CBOR, as every value set below is: it can
    // be changed in place.
    let mut desc = packed(&values, 16, "szip");
    desc.params.insert("szip_flags".to_string(), int(64 | 8));
    let written = write_with(&desc, &bytes(&values), CompressionBackend::Ffi);
    let key = b"szip_flags";
    let at = written
        .windows(key.len() + 2)
        .position(|w| w[..key.len()] == *key && w[key.len()..] == [0x18, 72])
        .expect("the flags follow their key")
        + key.len()
        + 1;
    for (flag, name) in REFUSED_FLAGS {
        let mut message = written.clone();
        message[at] = 8 | flag as u8;
        let options = DecodeOptions::default();
        for error in [
            decode(&message, &options).err(),
            decode_range(&message, 0, &[(0, 1)], &options).err(),
        ] {
            let error = error.expect("refused").to_string();
            assert!(error.contains(name), "{error}");
        }
        let report = validate_message(&message, &ValidateOptions::default());
        assert!(
            report
                .issues
                .iter()
                .any(|i| i.code == IssueCode::UnsupportedCodecInput
                    && i.description.contains(name)),
            "{flag}: {:?}",
            report.issues
        );
    }
}

/// Signed samples at the limits of their range, with `AEC_DATA_SIGNED` set.
#[test]
fn signed_limits_round_trip() {
    let limits = [i32::MIN, i32::MIN + 1, -1, 0, 1, i32::MAX - 1, i32::MAX];
    let data: Vec<u8> = limits
        .iter()
        .flat_map(|&a| limits.iter().flat_map(move |&b| [a, b, a]))
        .flat_map(i32::to_ne_bytes)
        .collect();
    let mut desc = descriptor(data.len() / 4, Dtype::Int32, "szip");
    desc.params.insert("szip_flags".to_string(), int(1 | 8));
    assert_same_as_uncompressed(&desc, &data, "signed int32");
}

/// Refused before anything is written, also when the bytes arrive encoded.
#[test]
fn block_size_above_64_is_refused_on_writing() {
    let values = noise(128);
    let mut desc = packed(&values, 16, "szip");
    desc.params.insert("szip_flags".to_string(), int(8 | 64));
    desc.params.insert("szip_block_size".to_string(), int(128));
    for message in refusals(&desc, &bytes(&values)) {
        assert!(message.contains("block_size 128"), "{message}");
        assert!(!message.contains("damaged"), "{message}");
    }
}

/// A filtered object has no partial decoding, but a damaged one says so
/// first.
#[test]
fn range_of_a_damaged_shuffled_object_reports_the_damage() {
    let values = noise(128);
    let desc = shuffled(packed(&values, 16, "szip"), 2);
    let message = with_12_bits(write_with(&desc, &bytes(&values), CompressionBackend::Ffi));
    let error = decode_range(&message, 0, &[(0, 1)], &DecodeOptions::default())
        .unwrap_err()
        .to_string();
    assert!(error.contains("damaged when it was written"), "{error}");
}

/// The encoded payload of the one object of `message`.
fn payload(message: &[u8]) -> Vec<u8> {
    let decoded = tensogram::framing::decode_message(message).unwrap();
    decoded.objects[0].1.to_vec()
}

/// libaec defines no flag 128 and ignores it, so it changes neither what is
/// written nor what is read, and files written with it stay readable.
#[test]
fn flag_128_has_no_effect() {
    let values: Vec<f64> = smooth(3000).into_iter().chain(noise(1099)).collect();
    let n = values.len();
    let data = bytes(&values);
    let mut cases: Vec<(String, DataObjectDescriptor, Vec<u8>)> = Vec::new();
    for bits in WHOLE_BYTE_BITS {
        let desc = packed(&values, bits, "szip");
        cases.push((format!("packed {bits}"), desc.clone(), data.clone()));
        cases.push((
            format!("packed {bits}, shuffled"),
            shuffled(desc, bits as usize / 8),
            data.clone(),
        ));
    }
    for dtype in [Dtype::Uint8, Dtype::Uint16, Dtype::Uint32] {
        let len = n * dtype.byte_width();
        let raw = data.iter().copied().cycle().take(len).collect::<Vec<_>>();
        let desc = descriptor(n, dtype, "szip");
        cases.push((dtype.to_string(), desc.clone(), raw.clone()));
        cases.push((
            format!("{dtype}, shuffled"),
            shuffled(desc, dtype.byte_width()),
            raw,
        ));
    }
    for (context, without, data) in cases {
        let mut with = without.clone();
        with.params.insert("szip_flags".to_string(), int(8 | 128));
        for writer in BACKENDS {
            assert!(
                payload(&write_with(&with, &data, writer))
                    == payload(&write_with(&without, &data, writer)),
                "{context}: written by {writer:?}"
            );
        }
        // Every writer and reader, against the uncompressed object.
        assert_same_as_uncompressed(&with, &data, &context);

        let message = write_with(&with, &data, CompressionBackend::Ffi);
        let report = validate_message(&message, &ValidateOptions::default());
        assert!(report.issues.is_empty(), "{context}: {:?}", report.issues);
        if with.filter == "none" {
            let (_, parts) =
                decode_range(&message, 0, &[(17, 100)], &DecodeOptions::default()).unwrap();
            let width = with.dtype.byte_width();
            let full = read_with(&message, CompressionBackend::Ffi);
            assert!(parts[0] == full[17 * width..117 * width], "{context}");
        }
    }
}

/// A message whose object says 12 bits, as versions up to 0.24.0 wrote it:
/// one byte of the descriptor of a 16-bit object is changed.
fn damaged_message() -> Vec<u8> {
    let values = noise(128);
    with_12_bits(write_with(
        &packed(&values, 16, "szip"),
        &bytes(&values),
        CompressionBackend::Ffi,
    ))
}

fn with_12_bits(mut message: Vec<u8>) -> Vec<u8> {
    let key = b"sp_bits_per_value";
    let at = message
        .windows(key.len() + 1)
        .position(|w| &w[..key.len()] == key && w[key.len()] == 16)
        .expect("the bit count follows its key");
    message[at + key.len()] = 12;
    message
}

#[test]
fn reading_a_damaged_object_is_refused() {
    let message = damaged_message();
    let options = DecodeOptions::default();
    let errors = [
        ("decode", decode(&message, &options).err()),
        ("decode_object", decode_object(&message, 0, &options).err()),
        (
            "decode_range",
            decode_range(&message, 0, &[(0, 1)], &options).err(),
        ),
        (
            "objects",
            objects(&message, options.clone())
                .unwrap()
                .next()
                .unwrap()
                .err(),
        ),
    ];
    for (reader, error) in errors {
        let error = error
            .unwrap_or_else(|| panic!("{reader} returned values"))
            .to_string();
        for expected in [
            "values of 12 bits",
            "damaged when it was written",
            "versions up to 0.24.0",
            "encoded again from the source",
        ] {
            assert!(error.contains(expected), "{reader}: {error}");
        }
    }
}

#[test]
fn validation_reports_a_damaged_object() {
    let message = damaged_message();
    for max_level in [
        ValidationLevel::Metadata,
        ValidationLevel::Integrity,
        ValidationLevel::Fidelity,
    ] {
        let report = validate_message(
            &message,
            &ValidateOptions {
                max_level,
                ..Default::default()
            },
        );
        assert!(
            report
                .issues
                .iter()
                .any(|i| i.code == IssueCode::UnsupportedCodecInput
                    && i.description.contains("values of 12 bits")
                    && i.description.contains("damaged")),
            "{max_level:?}: {:?}",
            report.issues
        );
    }
}

#[test]
fn converter_pipeline_refuses_what_encoding_would() {
    let values = smooth(16);
    let apply = |encoding: &str, bits, filter: &str| {
        let pipeline = DataPipeline {
            encoding: encoding.to_string(),
            bits,
            filter: filter.to_string(),
            compression: "szip".to_string(),
            compression_level: None,
        };
        apply_pipeline(
            &mut descriptor(values.len(), Dtype::Float64, "none"),
            Some(PackingValues::Float64(&values)),
            &pipeline,
            "temperature",
        )
    };
    for (bits, filter) in [(12, "shuffle"), (40, "none")] {
        let error = apply("simple_packing", Some(bits), filter).unwrap_err();
        assert!(error.starts_with("temperature: "), "{error}");
        assert!(error.contains(&format!("values of {bits} bits")), "{error}");
    }
    let error = apply("none", None, "none").unwrap_err();
    assert!(error.contains("values of 64 bits"), "{error}");

    // The default bit count, a whole-byte one, and single bytes.
    apply("simple_packing", None, "none").unwrap();
    apply("simple_packing", Some(24), "shuffle").unwrap();
    apply("none", None, "shuffle").unwrap();
}

/// A constant field packed to 0 bits has an empty payload, which every
/// compression takes.
#[test]
fn constant_field_at_zero_bits_round_trips() {
    let values = vec![273.15; 9000];
    for compression in ["none", "szip", "zstd", "lz4", "blosc2"] {
        let available = match compression {
            "zstd" => cfg!(any(feature = "zstd", feature = "zstd-pure")),
            "lz4" => cfg!(feature = "lz4"),
            "blosc2" => cfg!(feature = "blosc2"),
            _ => true,
        };
        if !available {
            continue;
        }
        let desc = packed(&values, 0, compression);
        let message = write_with(&desc, &bytes(&values), CompressionBackend::Ffi);
        let decoded = read_with(&message, CompressionBackend::Ffi);
        assert!(decoded == bytes(&values), "{compression}");
    }
}

#[cfg(feature = "async")]
#[tokio::test]
async fn async_streaming_refuses_on_both_write_paths() {
    let values = noise(128);
    let data = bytes(&values);
    let desc = shuffled(packed(&values, 12, "szip"), 2);
    let mut encoder = tensogram::AsyncStreamingEncoder::new(
        Vec::new(),
        &GlobalMetadata::default(),
        &EncodeOptions::default(),
    )
    .await
    .unwrap();
    for result in [
        encoder.write_object(&desc, &data).await,
        encoder.write_object_pre_encoded(&desc, &data).await,
    ] {
        let error = result.unwrap_err().to_string();
        assert!(error.contains("values of 12 bits"), "{error}");
    }
}

// ── float32 ──────────────────────────────────────────────────────────────────

fn narrowed(values: &[f64]) -> Vec<f32> {
    values.iter().map(|&v| v as f32).collect()
}

fn bytes32(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_ne_bytes()).collect()
}

/// `simple_packing` of float32 `values` at `bits`, with every parameter
/// present.
fn packed32(values: &[f32], bits: u32, compression: &str) -> DataObjectDescriptor {
    let wide: Vec<f64> = values.iter().map(|&v| f64::from(v)).collect();
    let mut desc = packed(&wide, bits, compression);
    desc.dtype = Dtype::Float32;
    desc
}

#[test]
fn float32_whole_byte_bit_counts_round_trip() {
    for bits in WHOLE_BYTE_BITS {
        for n in LENGTHS {
            for values in [smooth(n), noise(n), vec![273.15; n]] {
                let values = narrowed(&values);
                let desc = packed32(&values, bits, "szip");
                let data = bytes32(&values);
                let context = format!("float32, {bits} bits, {n} values");
                assert_same_as_uncompressed(&desc, &data, &context);
                assert_same_as_uncompressed(
                    &shuffled(desc, bits as usize / 8),
                    &data,
                    &format!("{context}, shuffled"),
                );
            }
        }
    }
}

#[test]
fn float32_whole_byte_bit_counts_decode_ranges() {
    for (bits, backend) in WHOLE_BYTE_BITS
        .into_iter()
        .flat_map(|bits| BACKENDS.map(|backend| (bits, backend)))
    {
        let options = DecodeOptions {
            compression_backend: backend,
            ..Default::default()
        };
        for n in LENGTHS {
            let values = narrowed(&noise(n));
            let message = write_with(&packed32(&values, bits, "szip"), &bytes32(&values), backend);
            let full = read_with(&message, backend);
            assert_eq!(full.len(), n * 4);
            let n = n as u64;
            for (offset, count) in [(0, n), (0, 1), (n - 1, 1), (n / 2, n - n / 2), (n / 3, 1)] {
                let (_, parts) = decode_range(&message, 0, &[(offset, count)], &options).unwrap();
                let start = offset as usize * 4;
                assert!(
                    parts.concat() == full[start..start + count as usize * 4],
                    "{backend:?}, {bits} bits, {n} values: range ({offset}, {count})"
                );
            }
            let past = decode_range(&message, 0, &[(n, 1)], &options).unwrap_err();
            assert!(past.to_string().contains("exceeds"), "{past}");
        }
    }
}

#[test]
fn float32_other_bit_counts_are_refused_on_writing() {
    let values = narrowed(&noise(128));
    let data = bytes32(&values);
    for bits in other_bit_counts() {
        check_packing_refused(packed32(&values, bits, "szip"), &data, bits);
    }
    // Also when the encoder computes the other parameters.
    let mut desc = descriptor(values.len(), Dtype::Float32, "szip");
    desc.encoding = "simple_packing".to_string();
    desc.params.insert("sp_bits_per_value".to_string(), int(40));
    for message in refusals(&desc, &data) {
        assert!(message.contains("values of 40 bits"), "{message}");
    }
}

/// A float32 object whose descriptor says 12 bits, which no release wrote:
/// one byte of the descriptor of a 16-bit object is changed.
fn float32_message_of_12_bits(filter: &str) -> Vec<u8> {
    let values = narrowed(&noise(128));
    let mut desc = packed32(&values, 16, "szip");
    if filter == "shuffle" {
        desc = shuffled(desc, 2);
    }
    with_12_bits(write_with(
        &desc,
        &bytes32(&values),
        CompressionBackend::Ffi,
    ))
}

#[test]
fn reading_and_validating_float32_at_12_bits_is_refused() {
    let options = DecodeOptions::default();
    for filter in ["none", "shuffle"] {
        let message = float32_message_of_12_bits(filter);
        let errors = [
            decode(&message, &options).err(),
            decode_object(&message, 0, &options).err(),
            decode_range(&message, 0, &[(0, 1)], &options).err(),
            objects(&message, options.clone())
                .unwrap()
                .next()
                .unwrap()
                .err(),
        ];
        for error in errors {
            let error = error.expect("refused").to_string();
            assert!(error.contains("values of 12 bits"), "{filter}: {error}");
            // Releases up to 0.24.0 could not write float32 packed data.
            assert!(!error.contains("0.24.0"), "{filter}: {error}");
        }
        for max_level in [
            ValidationLevel::Metadata,
            ValidationLevel::Integrity,
            ValidationLevel::Fidelity,
        ] {
            let report = validate_message(
                &message,
                &ValidateOptions {
                    max_level,
                    ..Default::default()
                },
            );
            assert!(
                report
                    .issues
                    .iter()
                    .any(|i| i.code == IssueCode::UnsupportedCodecInput
                        && i.description.contains("values of 12 bits")
                        && !i.description.contains("0.24.0")),
                "{filter} {max_level:?}: {:?}",
                report.issues
            );
        }
    }
}

#[test]
fn converter_pipeline_refuses_float32_as_encoding_would() {
    let values = narrowed(&smooth(16));
    let apply = |bits, filter: &str| {
        let pipeline = DataPipeline {
            encoding: "simple_packing".to_string(),
            bits,
            filter: filter.to_string(),
            compression: "szip".to_string(),
            compression_level: None,
        };
        let mut desc = descriptor(values.len(), Dtype::Float32, "none");
        let result = apply_pipeline(
            &mut desc,
            Some(PackingValues::Float32(&values)),
            &pipeline,
            "temperature",
        );
        (result, desc)
    };
    for (bits, filter) in [(12, "shuffle"), (40, "none"), (40, "shuffle")] {
        let (result, desc) = apply(Some(bits), filter);
        let error = result.unwrap_err();
        assert!(error.starts_with("temperature: "), "{error}");
        assert!(error.contains(&format!("values of {bits} bits")), "{error}");
        assert_eq!(desc.encoding, "none");
        assert_eq!(desc.compression, "none");
    }
    for bits in [None, Some(0), Some(8), Some(12), Some(24), Some(32)] {
        apply(bits, "none").0.unwrap();
    }
}

#[test]
fn float32_constant_field_at_zero_bits_round_trips() {
    let values = vec![273.15f32; 9000];
    let data = bytes32(&values);
    for compression in ["none", "szip", "zstd", "lz4", "blosc2"] {
        let available = match compression {
            "zstd" => cfg!(any(feature = "zstd", feature = "zstd-pure")),
            "lz4" => cfg!(feature = "lz4"),
            "blosc2" => cfg!(feature = "blosc2"),
            _ => true,
        };
        if !available {
            continue;
        }
        let desc = packed32(&values, 0, compression);
        let message = write_with(&desc, &data, CompressionBackend::Ffi);
        assert!(
            read_with(&message, CompressionBackend::Ffi) == data,
            "{compression}"
        );
    }
}

#[cfg(feature = "async")]
#[tokio::test]
async fn async_streaming_refuses_float32_on_both_write_paths() {
    let values = narrowed(&noise(128));
    let data = bytes32(&values);
    let desc = shuffled(packed32(&values, 12, "szip"), 2);
    let mut encoder = tensogram::AsyncStreamingEncoder::new(
        Vec::new(),
        &GlobalMetadata::default(),
        &EncodeOptions::default(),
    )
    .await
    .unwrap();
    for result in [
        encoder.write_object(&desc, &data).await,
        encoder.write_object_pre_encoded(&desc, &data).await,
    ] {
        let error = result.unwrap_err().to_string();
        assert!(error.contains("values of 12 bits"), "{error}");
    }
}
