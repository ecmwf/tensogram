// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! `simple_packing` with szip at every bit count from 0 to 32.
//!
//! A bit count that does not fill whole bytes is stored as
//! `simple_packing_aligned`: each packed integer in `ceil(bits / 8)` bytes.

#![cfg(any(feature = "szip", feature = "szip-pure"))]

use std::collections::BTreeMap;

use ciborium::Value;
use tensogram::decode::{decode_object_from_frame, decode_range_from_frame};
use tensogram::framing::{self, EncodedObject, HashFramePolicy};
use tensogram::streaming::StreamingEncoder;
use tensogram::{
    ByteOrder, CompressionBackend, DataObjectDescriptor, DataPipeline, DecodeOptions, Dtype,
    EncodeOptions, GlobalMetadata, IssueCode, IssueSeverity, PackingValues, TensogramFile,
    ValidateOptions, ValidationLevel, apply_pipeline, decode, decode_object, decode_range,
    decode_with_masks, encode, encode_pre_encoded, objects, validate_message,
};
use tensogram_encodings::pipeline::{
    CompressionType, EncodingType, FilterType, PipelineConfig, encode_pipeline,
};
use tensogram_encodings::simple_packing::compute_params;

const ALIGNED: &str = "simple_packing_aligned";

/// Reference sample intervals `(szip_rsi, szip_block_size)`, each with lengths
/// around the block and interval limits.
const SHAPES: [((u64, u64), [usize; 9]); 2] = [
    ((4, 16), [1, 2, 15, 16, 17, 63, 64, 65, 129]),
    ((128, 16), [1, 2, 15, 16, 17, 2047, 2048, 2049, 4097]),
];

const FLOATS: [Dtype; 2] = [Dtype::Float64, Dtype::Float32];

/// The two szip libraries, when both are built in.  With only one there is
/// nothing to compare it with.
fn backends() -> &'static [CompressionBackend] {
    if cfg!(all(feature = "szip", feature = "szip-pure")) {
        &[CompressionBackend::Ffi, CompressionBackend::Pure]
    } else {
        &[CompressionBackend::Auto]
    }
}

fn int(value: u64) -> Value {
    Value::Integer(value.into())
}

fn stored_name(bits: u32) -> &'static str {
    if (1..=32).contains(&bits) && !bits.is_multiple_of(8) {
        ALIGNED
    } else {
        "simple_packing"
    }
}

/// What a caller writes: `simple_packing` with szip and a bit count, the other
/// parameters left to the encoder.
fn request(n: usize, dtype: Dtype, bits: u32, (rsi, block): (u64, u64)) -> DataObjectDescriptor {
    let params = [
        ("szip_rsi", rsi),
        ("szip_block_size", block),
        ("szip_flags", 8),
        ("sp_bits_per_value", bits.into()),
    ]
    .map(|(key, value)| (key.to_string(), int(value)));
    DataObjectDescriptor {
        obj_type: "ntensor".to_string(),
        ndim: 1,
        shape: vec![n as u64],
        strides: vec![1],
        dtype,
        byte_order: ByteOrder::native(),
        encoding: "simple_packing".to_string(),
        filter: "none".to_string(),
        compression: "szip".to_string(),
        masks: None,
        params: BTreeMap::from(params),
    }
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

/// A smooth field.
fn wave(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let x = i as f64;
            270.0 + 25.0 * (x / 500.0).sin() + 3.0 * (x / 37.0).cos()
        })
        .collect()
}

fn element_bytes(dtype: Dtype, values: &[f64]) -> Vec<u8> {
    match dtype {
        Dtype::Float32 => values
            .iter()
            .flat_map(|&v| (v as f32).to_ne_bytes())
            .collect(),
        _ => values.iter().flat_map(|v| v.to_ne_bytes()).collect(),
    }
}

fn write_options(backend: CompressionBackend) -> EncodeOptions {
    EncodeOptions {
        compression_backend: backend,
        ..Default::default()
    }
}

fn read_options(backend: CompressionBackend) -> DecodeOptions {
    DecodeOptions {
        compression_backend: backend,
        ..Default::default()
    }
}

fn write(desc: &DataObjectDescriptor, data: &[u8], backend: CompressionBackend) -> Vec<u8> {
    encode(
        &GlobalMetadata::default(),
        &[(desc, data)],
        &write_options(backend),
    )
    .unwrap_or_else(|e| panic!("encode: {e}"))
}

fn read(message: &[u8], backend: CompressionBackend) -> Vec<u8> {
    let (_, mut objects) =
        decode(message, &read_options(backend)).unwrap_or_else(|e| panic!("decode: {e}"));
    objects.remove(0).1
}

/// The descriptor and the encoded payload of the first object.
fn stored(message: &[u8]) -> (DataObjectDescriptor, Vec<u8>) {
    let decoded = framing::decode_message(message).unwrap();
    (decoded.objects[0].0.clone(), decoded.objects[0].1.to_vec())
}

/// What the same packing gives without compression.
fn uncompressed(desc: &DataObjectDescriptor, data: &[u8]) -> Vec<u8> {
    let mut plain = desc.clone();
    plain.compression = "none".to_string();
    let message = write(&plain, data, CompressionBackend::Auto);
    assert_eq!(stored(&message).0.encoding, "simple_packing");
    read(&message, CompressionBackend::Auto)
}

fn offsets_of(desc: &DataObjectDescriptor) -> Option<usize> {
    match desc.params.get("szip_block_offsets") {
        Some(Value::Array(offsets)) => Some(offsets.len()),
        None => None,
        other => panic!("szip_block_offsets: {other:?}"),
    }
}

/// A truncated stream is refused by each library in its own words, so the
/// backend option really chooses between two of them.
#[cfg(all(feature = "szip", feature = "szip-pure"))]
fn assert_two_codecs() {
    let values = noise(4096);
    let data = element_bytes(Dtype::Float64, &values);
    let message = write(
        &request(values.len(), Dtype::Float64, 12, (128, 16)),
        &data,
        CompressionBackend::Ffi,
    );
    let (mut desc, payload) = stored(&message);
    desc.params.remove("szip_block_offsets");
    let truncated = message_of(&desc, &payload[..payload.len() / 2]);
    let error = |backend| {
        decode(&truncated, &read_options(backend))
            .expect_err("truncated")
            .to_string()
    };
    let ffi = error(CompressionBackend::Ffi);
    let pure = error(CompressionBackend::Pure);
    assert!(ffi.contains("aec_decode"), "{ffi}");
    assert!(
        pure.contains("data error") && !pure.contains("aec_decode"),
        "{pure}"
    );
}

#[cfg(not(all(feature = "szip", feature = "szip-pure")))]
fn assert_two_codecs() {}

#[test]
fn every_bit_count_comes_back_as_without_compression() {
    assert_two_codecs();
    for (shape, lengths) in SHAPES {
        for dtype in FLOATS {
            for bits in 0..=32 {
                for n in lengths {
                    for values in [noise(n), wave(n), vec![273.15; n]] {
                        check_round_trip(shape, dtype, bits, &values);
                    }
                }
            }
        }
    }
}

fn check_round_trip((rsi, block): (u64, u64), dtype: Dtype, bits: u32, values: &[f64]) {
    let n = values.len();
    let context = format!("{dtype}, {bits} bits, {n} values, rsi {rsi}");
    let desc = request(n, dtype, bits, (rsi, block));
    let data = element_bytes(dtype, values);
    let expected = uncompressed(&desc, &data);
    for &writer in backends() {
        let message = write(&desc, &data, writer);
        let (written, payload) = stored(&message);
        assert_eq!(written.encoding, stored_name(bits), "{context}");
        assert_eq!(written.compression, "szip", "{context}");
        assert_eq!(written.params["sp_bits_per_value"], int(bits.into()));
        if bits == 0 {
            assert!(payload.is_empty(), "{context}");
            assert_eq!(offsets_of(&written), Some(0), "{context}");
        } else {
            let intervals = n.div_ceil((rsi * block) as usize);
            assert_eq!(offsets_of(&written), Some(intervals), "{context}");
        }
        for &reader in backends() {
            assert!(
                read(&message, reader) == expected,
                "{context}: written by {writer:?}, read by {reader:?}"
            );
        }
    }
}

#[test]
fn an_empty_array_comes_back_empty() {
    for dtype in FLOATS {
        for bits in 0..=32 {
            for &backend in backends() {
                let desc = request(0, dtype, bits, (128, 16));
                let message = write(&desc, &[], backend);
                let (written, payload) = stored(&message);
                assert_eq!(written.encoding, stored_name(bits), "{bits} bits");
                assert!(payload.is_empty());
                assert_eq!(offsets_of(&written), Some(0));
                assert!(read(&message, backend).is_empty());
                let again = encode_pre_encoded(
                    &GlobalMetadata::default(),
                    &[(&written, &payload)],
                    &write_options(backend),
                )
                .unwrap_or_else(|e| panic!("{bits} bits: {e}"));
                assert!(read(&again, backend).is_empty());
            }
        }
    }
}

#[test]
fn any_thread_count_gives_the_same_bytes_and_values() {
    let values = noise(20_000);
    for dtype in FLOATS {
        let data = element_bytes(dtype, &values);
        for bits in [1, 7, 8, 12, 16, 17, 23, 24, 25, 31, 32] {
            let desc = request(values.len(), dtype, bits, (128, 16));
            let expected = uncompressed(&desc, &data);
            for &backend in backends() {
                let sequential = stored(&write(&desc, &data, backend)).1;
                for threads in [1, 2, 8] {
                    let context = format!("{dtype}, {bits} bits, {threads} threads");
                    let options = EncodeOptions {
                        threads,
                        parallel_threshold_bytes: Some(0),
                        ..write_options(backend)
                    };
                    let reading = DecodeOptions {
                        threads,
                        parallel_threshold_bytes: Some(0),
                        ..read_options(backend)
                    };
                    // One object splits the codec's work, several split the
                    // objects.
                    for objects in [1, 4] {
                        let message = encode(
                            &GlobalMetadata::default(),
                            &vec![(&desc, data.as_slice()); objects],
                            &options,
                        )
                        .unwrap();
                        assert!(stored(&message).1 == sequential, "{context}: bytes");
                        for (written, decoded) in decode(&message, &reading).unwrap().1 {
                            assert_eq!(written.encoding, stored_name(bits), "{context}");
                            assert!(decoded == expected, "{context}: values");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn masked_values_come_back() {
    let mut values = noise(200);
    values[3] = f64::NAN;
    values[64..70].fill(f64::INFINITY);
    values[199] = f64::NEG_INFINITY;
    let finite: Vec<f64> = values
        .iter()
        .map(|&v| if v.is_finite() { v } else { 0.0 })
        .collect();
    for dtype in FLOATS {
        let data = element_bytes(dtype, &values);
        let width = dtype.byte_width();
        for bits in 0..=32 {
            let context = format!("{dtype}, {bits} bits");
            // The parameters cannot be computed from values that are not
            // finite: they are those of the values with zeros in their place.
            let mut desc = request(values.len(), dtype, bits, (4, 16));
            let p = compute_params(&finite, bits, 0).unwrap();
            desc.params.extend(
                [
                    ("sp_reference_value", Value::Float(p.reference_value)),
                    (
                        "sp_binary_scale_factor",
                        Value::Integer(i64::from(p.binary_scale_factor).into()),
                    ),
                ]
                .map(|(key, value)| (key.to_string(), value)),
            );
            let options = EncodeOptions {
                allow_nan: true,
                allow_inf: true,
                ..Default::default()
            };
            let meta = GlobalMetadata::default();
            let mut plain = desc.clone();
            plain.compression = "none".to_string();
            let plain = encode(&meta, &[(&plain, &data)], &options).unwrap();
            let expected = read(&plain, CompressionBackend::Auto);
            let message = encode(&meta, &[(&desc, &data)], &options).unwrap();
            assert_eq!(stored(&message).0.encoding, stored_name(bits), "{context}");
            for &reader in backends() {
                let reading = read_options(reader);
                assert!(read(&message, reader) == expected, "{context}");
                let (_, parts) = decode_range(&message, 0, &[(60, 140)], &reading).unwrap();
                assert!(parts[0] == expected[60 * width..], "{context}: range");
                let (_, with_masks) = decode_with_masks(&message, &reading).unwrap();
                let (_, plain_masks) = decode_with_masks(&plain, &reading).unwrap();
                assert!(
                    with_masks[0].payload == plain_masks[0].payload,
                    "{context}: substituted values"
                );
            }
        }
    }
}

#[test]
fn ranges_are_those_of_the_whole_object() {
    // Three intervals of 64 values and a short one of 8.
    let n = 200;
    let ranges: [(u64, u64); 9] = [
        (0, 200),
        (0, 1),
        (5, 10),
        (60, 10),
        (10, 150),
        (128, 64),
        (192, 8),
        (197, 3),
        (200, 0),
    ];
    let values = noise(n);
    for dtype in FLOATS {
        let data = element_bytes(dtype, &values);
        let width = dtype.byte_width();
        for bits in 0..=32 {
            for &writer in backends() {
                let message = write(&request(n, dtype, bits, (4, 16)), &data, writer);
                let (desc, payload) = stored(&message);
                let frame =
                    framing::encode_data_object_frame(&desc, &payload, false, true).unwrap();
                let full = read(&message, writer);
                let part = |offset: u64, count: u64| {
                    full[offset as usize * width..(offset + count) as usize * width].to_vec()
                };
                for &reader in backends() {
                    let context = format!("{dtype}, {bits} bits, {writer:?} to {reader:?}");
                    let options = read_options(reader);
                    for (offset, count) in ranges {
                        let (_, parts) =
                            decode_range(&message, 0, &[(offset, count)], &options).unwrap();
                        assert!(
                            parts[0] == part(offset, count),
                            "{context}: ({offset}, {count})"
                        );
                        let (_, parts) =
                            decode_range_from_frame(&frame, &[(offset, count)], &options).unwrap();
                        assert!(
                            parts[0] == part(offset, count),
                            "{context}: frame ({offset}, {count})"
                        );
                    }
                    let threaded = DecodeOptions {
                        threads: 4,
                        parallel_threshold_bytes: Some(0),
                        ..options.clone()
                    };
                    let (_, parts) = decode_range(&message, 0, &ranges, &threaded).unwrap();
                    for (got, (offset, count)) in parts.iter().zip(ranges) {
                        assert!(*got == part(offset, count), "{context}: threaded");
                    }
                    for (offset, count) in [(200, 1), (199, 2), (0, 201), (u64::MAX, 2)] {
                        let error = decode_range(&message, 0, &[(offset, count)], &options)
                            .expect_err("past the end")
                            .to_string();
                        assert!(error.contains("exceeds"), "{context}: {error}");
                    }
                }
            }
        }
    }
}

#[test]
fn streamed_and_pre_encoded_objects_come_back() {
    let n = 200;
    let values = noise(n);
    let meta = GlobalMetadata::default();
    for dtype in FLOATS {
        let data = element_bytes(dtype, &values);
        for bits in 0..=32 {
            let desc = request(n, dtype, bits, (4, 16));
            let expected = uncompressed(&desc, &data);
            for &writer in backends() {
                let context = format!("{dtype}, {bits} bits, {writer:?}");
                let options = write_options(writer);
                let (written, payload) = stored(&write(&desc, &data, writer));

                let mut stream = StreamingEncoder::new(Vec::new(), &meta, &options).unwrap();
                stream.write_object(&desc, &data).unwrap();
                stream.write_object_pre_encoded(&written, &payload).unwrap();
                let streamed = stream.finish().unwrap();
                let buffered =
                    encode_pre_encoded(&meta, &[(&written, &payload)], &options).unwrap();

                for message in [streamed, buffered] {
                    for &reader in backends() {
                        for (got, decoded) in decode(&message, &read_options(reader)).unwrap().1 {
                            assert_eq!(got.encoding, stored_name(bits), "{context}");
                            assert!(decoded == expected, "{context}: read by {reader:?}");
                        }
                    }
                }
            }
        }
    }
}

#[cfg(feature = "async")]
#[tokio::test]
async fn async_streamed_objects_come_back() {
    let n = 200;
    let values = noise(n);
    let meta = GlobalMetadata::default();
    for dtype in FLOATS {
        let data = element_bytes(dtype, &values);
        for bits in 0..=32 {
            let desc = request(n, dtype, bits, (4, 16));
            let expected = uncompressed(&desc, &data);
            for &writer in backends() {
                let options = write_options(writer);
                let (written, payload) = stored(&write(&desc, &data, writer));
                let mut stream = tensogram::AsyncStreamingEncoder::new(Vec::new(), &meta, &options)
                    .await
                    .unwrap();
                stream.write_object(&desc, &data).await.unwrap();
                stream
                    .write_object_pre_encoded(&written, &payload)
                    .await
                    .unwrap();
                let message = stream.finish().await.unwrap();
                for &reader in backends() {
                    let (_, objects) = decode(&message, &read_options(reader)).unwrap();
                    assert_eq!(objects.len(), 2);
                    for (got, decoded) in objects {
                        assert_eq!(got.encoding, stored_name(bits), "{bits} bits");
                        assert!(decoded == expected, "{dtype}, {bits} bits");
                    }
                }
            }
        }
    }
}

/// The offsets of a constant field, which has no szip stream, may also be left
/// out.
#[test]
fn a_constant_field_may_leave_the_offsets_out() {
    let values = vec![273.15; 200];
    for dtype in FLOATS {
        let data = element_bytes(dtype, &values);
        let message = write(
            &request(200, dtype, 0, (4, 16)),
            &data,
            CompressionBackend::Auto,
        );
        let (mut desc, payload) = stored(&message);
        desc.params.remove("szip_block_offsets");
        let message = encode_pre_encoded(
            &GlobalMetadata::default(),
            &[(&desc, &payload)],
            &EncodeOptions::default(),
        )
        .unwrap();
        for &reader in backends() {
            assert!(read(&message, reader) == data);
            let (_, parts) =
                decode_range(&message, 0, &[(150, 50)], &read_options(reader)).unwrap();
            assert!(parts[0] == data[150 * dtype.byte_width()..]);
        }
        let report = validate_message(&message, &ValidateOptions::default());
        assert!(report.issues.is_empty(), "{:?}", report.issues);
        // Encoding again writes the offsets, whatever the descriptor held.
        desc.params
            .insert("szip_block_offsets".to_string(), Value::Array(vec![int(0)]));
        let again = write(&desc, &data, CompressionBackend::Auto);
        assert_eq!(offsets_of(&stored(&again).0), Some(0));
    }
}

/// The frames of objects with whole-byte bit counts, hashed, as the releases
/// that stored them as `simple_packing` wrote them.
#[test]
fn whole_byte_bit_counts_are_stored_as_before() {
    let values = noise(4099);
    let mut hashes = Vec::new();
    for dtype in FLOATS {
        let data: Vec<u8> = match dtype {
            Dtype::Float32 => values
                .iter()
                .flat_map(|&v| (v as f32).to_le_bytes())
                .collect(),
            _ => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        };
        for bits in [8, 16, 24, 32] {
            let mut desc = request(values.len(), dtype, bits, (128, 16));
            desc.byte_order = ByteOrder::Little;
            let mut frames = backends().iter().map(|&backend| {
                let (mut written, payload) = stored(&write(&desc, &data, backend));
                assert_eq!(written.encoding, "simple_packing");
                // The mark of the block offsets is all that has been added.
                assert!(written.params.remove("szip_block_offsets_exact").is_some());
                framing::encode_data_object_frame(&written, &payload, false, true).unwrap()
            });
            let first = frames.next().unwrap();
            assert!(frames.all(|frame| frame == first), "{dtype}, {bits} bits");
            hashes.push(xxhash_rust::xxh3::xxh3_64(&first));
        }
    }
    assert_eq!(hashes, WHOLE_BYTE_FRAMES, "{hashes:#018x?}");
}

const WHOLE_BYTE_FRAMES: [u64; 8] = [
    0xbfec_ac38_fcdc_5e6d,
    0xb3db_4716_0031_7f72,
    0x36a4_ddd3_1a03_0b0f,
    0xfb9b_6025_b4e5_2272,
    0x3946_d109_6fb2_23c7,
    0x0c35_df10_1b5c_03c8,
    0xd52b_5d8f_23cd_53d5,
    0x90dc_1fe5_8e04_f5d9,
];

#[test]
fn twelve_bits_compress_to_less_than_sixteen() {
    let values = wave(100_000);
    let data = element_bytes(Dtype::Float64, &values);
    for &backend in backends() {
        let size = |bits| {
            let desc = request(values.len(), Dtype::Float64, bits, (128, 16));
            let payload = stored(&write(&desc, &data, backend)).1;
            eprintln!("{backend:?}: {bits:2} bits, {} bytes", payload.len());
            payload.len()
        };
        let sizes: BTreeMap<u32, usize> = [1, 4, 8, 10, 11, 12, 14, 15, 16, 20, 24, 28, 32]
            .into_iter()
            .map(|bits| (bits, size(bits)))
            .collect();
        assert!(sizes[&12] < sizes[&16], "{sizes:?}");
    }
}

#[test]
fn the_converter_pipeline_names_the_encoding() {
    let values = wave(300);
    let apply = |bits, filter: &str| {
        let pipeline = DataPipeline {
            encoding: "simple_packing".to_string(),
            bits: Some(bits),
            filter: filter.to_string(),
            compression: "szip".to_string(),
            compression_level: None,
        };
        let mut desc = request(values.len(), Dtype::Float64, 0, (128, 16));
        desc.encoding = "none".to_string();
        desc.compression = "none".to_string();
        desc.params.clear();
        let result = apply_pipeline(
            &mut desc,
            Some(PackingValues::Float64(&values)),
            &pipeline,
            "temperature",
        );
        (result, desc)
    };
    let data = element_bytes(Dtype::Float64, &values);
    for bits in 0..=32 {
        let (result, desc) = apply(bits, "none");
        result.unwrap_or_else(|e| panic!("{bits} bits: {e}"));
        assert_eq!(desc.encoding, stored_name(bits), "{bits} bits");
        let expected = uncompressed(&request(300, Dtype::Float64, bits, (128, 16)), &data);
        let message = write(&desc, &data, CompressionBackend::Auto);
        assert!(
            read(&message, CompressionBackend::Auto) == expected,
            "{bits} bits"
        );
    }
    for (bits, filter) in [(12, "shuffle"), (40, "none")] {
        let (result, desc) = apply(bits, filter);
        let error = result.unwrap_err();
        assert!(error.starts_with("temperature: "), "{error}");
        assert!(error.contains(&format!("values of {bits} bits")), "{error}");
        assert_eq!(desc.encoding, "none", "refused: left as it was");
    }
}

// ── Descriptors and payloads that break a rule ───────────────────────────────

/// A message holding `payload` under `desc`, written without any check.
fn message_of(desc: &DataObjectDescriptor, payload: &[u8]) -> Vec<u8> {
    framing::encode_message(
        &GlobalMetadata::default(),
        &[EncodedObject {
            descriptor: desc.clone(),
            encoded_payload: payload.to_vec(),
        }],
        true,
        HashFramePolicy::default(),
    )
    .unwrap()
}

struct Broken {
    name: String,
    desc: DataObjectDescriptor,
    payload: Vec<u8>,
    /// What every refusal says.
    expected: &'static str,
    /// Whether `encode`, which computes parameters, names the encoding and
    /// writes the payload itself, refuses the descriptor too.
    encode_refuses: bool,
}

const N: usize = 200;

fn object_at(bits: u32) -> (DataObjectDescriptor, Vec<u8>) {
    let data = element_bytes(Dtype::Float64, &noise(N));
    stored(&write(
        &request(N, Dtype::Float64, bits, (4, 16)),
        &data,
        CompressionBackend::Auto,
    ))
}

fn broken_objects() -> Vec<Broken> {
    let (base, payload) = object_at(12);
    assert_eq!(base.encoding, ALIGNED);
    let broken =
        |name: String, expected: &'static str, change: &dyn Fn(&mut DataObjectDescriptor)| {
            let mut desc = base.clone();
            change(&mut desc);
            Broken {
                name,
                desc,
                payload: payload.clone(),
                expected,
                encode_refuses: true,
            }
        };
    let set = |desc: &mut DataObjectDescriptor, key: &str, value: Value| {
        desc.params.insert(key.to_string(), value);
    };
    let mut cases = Vec::new();
    for bits in [0, 8, 16, 24, 32, 33, 40, 64] {
        cases.push(broken(format!("aligned at {bits} bits"), ALIGNED, &|d| {
            set(d, "sp_bits_per_value", int(bits))
        }));
    }
    for compression in ["none", "zstd", "lz4"] {
        cases.push(broken(
            format!("aligned with {compression}"),
            "only for compression \"szip\"",
            &|d| {
                d.compression = compression.to_string();
                d.params.remove("szip_block_offsets");
            },
        ));
    }
    cases.push(broken(
        "aligned after shuffle".to_string(),
        "filter \"none\"",
        &|d| {
            d.filter = "shuffle".to_string();
            set(d, "shuffle_element_size", int(2));
        },
    ));
    for (flags, expected) in [
        (8 | 1, "AEC_DATA_SIGNED (1)"),
        (8 | 16, "AEC_RESTRICTED (16)"),
        (8 | 32, "AEC_PAD_RSI (32)"),
        (8 | 256, "szip_flags 264"),
    ] {
        cases.push(broken(
            format!("aligned with flags {flags}"),
            expected,
            &|d| set(d, "szip_flags", int(flags)),
        ));
    }
    // As `simple_packing`, 12 bits is what 0.24.0 stored damaged.
    let mut dense = broken("dense at 12 bits".to_string(), "values of 12 bits", &|d| {
        d.encoding = "simple_packing".to_string()
    });
    dense.encode_refuses = false;
    cases.push(dense);
    cases.push(broken(
        "dense at 12 bits after shuffle".to_string(),
        "values of 12 bits",
        &|d| {
            d.encoding = "simple_packing".to_string();
            d.filter = "shuffle".to_string();
            set(d, "shuffle_element_size", int(2));
        },
    ));

    cases
}

fn frame_of(desc: &DataObjectDescriptor, payload: &[u8]) -> Vec<u8> {
    framing::encode_data_object_frame(desc, payload, false, true).unwrap()
}

/// Every way of reading `message`, with the error it gave.
fn read_errors(message: &[u8], frame: &[u8]) -> Vec<(&'static str, Option<String>)> {
    let options = DecodeOptions::default();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("broken.tgm");
    std::fs::write(&path, message).unwrap();
    let file = TensogramFile::open(&path).unwrap();
    let text = |e: tensogram::TensogramError| e.to_string();
    vec![
        ("decode", decode(message, &options).err().map(text)),
        (
            "decode_object",
            decode_object(message, 0, &options).err().map(text),
        ),
        (
            "decode_range",
            decode_range(message, 0, &[(0, 1)], &options)
                .err()
                .map(text),
        ),
        (
            "decode_with_masks",
            decode_with_masks(message, &options).err().map(text),
        ),
        (
            "decode_object_from_frame",
            decode_object_from_frame(frame, &options).err().map(text),
        ),
        (
            "decode_range_from_frame",
            decode_range_from_frame(frame, &[(0, 1)], &options)
                .err()
                .map(text),
        ),
        (
            "objects",
            objects(message, options.clone())
                .unwrap()
                .next()
                .unwrap()
                .err()
                .map(text),
        ),
        (
            "file decode_message",
            file.decode_message(0, &options).err().map(text),
        ),
        (
            "file decode_object",
            file.decode_object(0, 0, &options).err().map(text),
        ),
        (
            "file decode_range",
            file.decode_range(0, 0, &[(0, 1)], &options).err().map(text),
        ),
        (
            "file iter",
            decode(&file.iter().unwrap().next().unwrap().unwrap(), &options)
                .err()
                .map(text),
        ),
    ]
}

fn assert_unreadable(name: &str, message: &[u8], frame: &[u8], expected: &[&str]) {
    for (reader, error) in read_errors(message, frame) {
        let error = error.unwrap_or_else(|| panic!("{name}: {reader} returned values"));
        for part in expected {
            assert!(error.contains(part), "{name}, {reader}: {error}");
        }
    }
}

fn assert_invalid(name: &str, message: &[u8], levels: &[ValidationLevel], expected: &[&str]) {
    for &max_level in levels {
        let report = validate_message(
            message,
            &ValidateOptions {
                max_level,
                ..Default::default()
            },
        );
        assert!(
            report
                .issues
                .iter()
                .any(|issue| issue.severity == IssueSeverity::Error
                    && expected.iter().all(|part| issue.description.contains(part))),
            "{name}, {max_level:?}: {:?}",
            report.issues
        );
    }
}

const ALL_LEVELS: [ValidationLevel; 3] = [
    ValidationLevel::Metadata,
    ValidationLevel::Integrity,
    ValidationLevel::Fidelity,
];

/// The levels that decompress.
const PAYLOAD_LEVELS: [ValidationLevel; 2] =
    [ValidationLevel::Integrity, ValidationLevel::Fidelity];

#[test]
fn objects_that_break_a_rule_are_refused_on_reading() {
    for case in broken_objects() {
        let message = message_of(&case.desc, &case.payload);
        let frame = frame_of(&case.desc, &case.payload);
        assert_unreadable(&case.name, &message, &frame, &[case.expected]);
        assert_invalid(&case.name, &message, &ALL_LEVELS, &[case.expected]);
    }
}

#[test]
fn objects_that_break_a_rule_are_refused_on_writing() {
    let meta = GlobalMetadata::default();
    let options = EncodeOptions::default();
    let data = element_bytes(Dtype::Float64, &noise(N));
    for case in broken_objects() {
        let (desc, payload) = (&case.desc, case.payload.as_slice());
        let mut stream = StreamingEncoder::new(Vec::new(), &meta, &options).unwrap();
        let mut results = vec![
            encode_pre_encoded(&meta, &[(desc, payload)], &options).map(|_| ()),
            stream.write_object_pre_encoded(desc, payload),
        ];
        if case.encode_refuses {
            results.push(encode(&meta, &[(desc, &data)], &options).map(|_| ()));
            results.push(stream.write_object(desc, &data));
        }
        for result in results {
            let error = result.expect_err(&case.name).to_string();
            assert!(error.contains(case.expected), "{}: {error}", case.name);
            assert!(!error.contains("damaged"), "{}: {error}", case.name);
        }
    }
}

#[cfg(feature = "async")]
#[tokio::test]
async fn async_streaming_refuses_objects_that_break_a_rule() {
    let meta = GlobalMetadata::default();
    let options = EncodeOptions::default();
    let data = element_bytes(Dtype::Float64, &noise(N));
    for case in broken_objects() {
        let mut stream = tensogram::AsyncStreamingEncoder::new(Vec::new(), &meta, &options)
            .await
            .unwrap();
        let mut results = vec![
            stream
                .write_object_pre_encoded(&case.desc, &case.payload)
                .await,
        ];
        if case.encode_refuses {
            results.push(stream.write_object(&case.desc, &data).await);
        }
        for result in results {
            let error = result.expect_err(&case.name).to_string();
            assert!(error.contains(case.expected), "{}: {error}", case.name);
        }
    }
}

#[test]
fn a_constant_field_has_no_szip_stream() {
    let (desc, empty) = object_at(0);
    assert!(empty.is_empty());
    assert_no_stream("0 bits", &desc, &empty);
}

/// A stream whose first sample is 4096, which 12 bits cannot hold.  Without
/// preprocessing, a block split at 11 bits is the identifier `1100`, the high
/// part of each sample as zeros ended by a one (2 for the first, 0 for the
/// others), then the 11 low bits of each.
#[test]
fn bits_above_the_bit_count_are_damage() {
    let mut bits = vec![true, true, false, false, false, false, true];
    bits.extend([true; 15]);
    bits.extend([false; 16 * 11]);
    let payload: Vec<u8> = bits
        .chunks(8)
        .map(|byte| {
            byte.iter()
                .enumerate()
                .fold(0, |acc, (i, &bit)| acc | (u8::from(bit) << (7 - i)))
        })
        .collect();

    let (mut desc, _) = object_at(12);
    desc.shape = vec![16];
    desc.params.insert("szip_rsi".to_string(), int(1));
    desc.params.insert("szip_flags".to_string(), int(0));
    desc.params
        .insert("szip_block_offsets".to_string(), Value::Array(vec![int(0)]));
    let message = message_of(&desc, &payload);
    for &backend in backends() {
        let options = read_options(backend);
        for error in [
            decode(&message, &options).err(),
            decode_range(&message, 0, &[(0, 1)], &options).err(),
        ] {
            let error = error.expect("refused").to_string();
            assert!(error.contains("above its 12 bits"), "{backend:?}: {error}");
        }
    }
    assert_invalid(
        "bits above 12",
        &message,
        &PAYLOAD_LEVELS,
        &["above its 12 bits"],
    );
}

// ── Files damaged by 0.24.0 ──────────────────────────────────────────────────

const DAMAGED: [(&str, &[u8]); 3] = [
    (
        "buffered",
        include_bytes!("damaged_0_24_0/buffered_12bit.tgm"),
    ),
    (
        "streamed",
        include_bytes!("damaged_0_24_0/streamed_12bit.tgm"),
    ),
    ("masked", include_bytes!("damaged_0_24_0/masked_12bit.tgm")),
];

#[test]
fn files_damaged_by_0_24_0_are_refused() {
    let parts = ["values of 12 bits", "damaged when it was written", "0.24.0"];
    for (name, message) in DAMAGED {
        let (desc, _) = stored(message);
        assert_eq!(desc.encoding, "simple_packing", "{name}");
        let decoded = framing::decode_message(message).unwrap();
        let at = decoded.objects[0].3;
        let header = tensogram::wire::FrameHeader::read_from(&message[at..]).unwrap();
        let frame = &message[at..at + header.total_length as usize];
        assert_unreadable(name, message, frame, &parts);
        assert_invalid(name, message, &ALL_LEVELS, &parts);

        // Nor can their bytes be written again.
        let (desc, payload) = stored(message);
        if desc.masks.is_none() {
            let error = encode_pre_encoded(
                &GlobalMetadata::default(),
                &[(&desc, &payload)],
                &EncodeOptions::default(),
            )
            .unwrap_err()
            .to_string();
            assert!(error.contains("values of 12 bits"), "{name}: {error}");
        }
    }
}

// ── What is checked of a stream without decompressing it ─────────────────────

/// Objects of every kind that szip takes, holding `values` or as many bytes,
/// in reference sample intervals of 16 samples.
fn szip_objects(values: &[f64]) -> Vec<(String, DataObjectDescriptor, Vec<u8>)> {
    let n = values.len();
    let mut objects = Vec::new();
    for dtype in FLOATS {
        for bits in [8, 12, 16, 24, 32] {
            objects.push((
                format!("{dtype} packed at {bits} bits"),
                request(n, dtype, bits, (2, 8)),
                element_bytes(dtype, values),
            ));
        }
    }
    let unpacked = |dtype: Dtype, filter: &str| {
        let mut desc = request(n, dtype, 16, (2, 8));
        desc.encoding = "none".to_string();
        desc.params.remove("sp_bits_per_value");
        if filter == "shuffle" {
            desc.filter = filter.to_string();
            desc.params.insert(
                "shuffle_element_size".to_string(),
                int(dtype.byte_width().max(1) as u64),
            );
        }
        let len = match dtype.byte_width() {
            0 => n.div_ceil(8),
            width => n * width,
        };
        let data = noise(len)
            .iter()
            .map(|v| (v.to_bits() >> 8) as u8 & 0x3f)
            .collect();
        (format!("{dtype}, filter {filter}"), desc, data)
    };
    for dtype in [Dtype::Uint8, Dtype::Int16, Dtype::Uint32, Dtype::Float32] {
        objects.push(unpacked(dtype, "none"));
    }
    for dtype in [Dtype::Float64, Dtype::Int16, Dtype::Bitmask] {
        objects.push(unpacked(dtype, "shuffle"));
    }
    objects
}

/// Whether parts of the object can be read.
fn has_ranges(desc: &DataObjectDescriptor) -> bool {
    desc.filter == "none" && desc.dtype != Dtype::Bitmask
}

fn offsets(desc: &DataObjectDescriptor) -> Vec<u64> {
    match &desc.params["szip_block_offsets"] {
        Value::Array(offsets) => offsets
            .iter()
            .map(|offset| u64::try_from(offset.as_integer().unwrap()).unwrap())
            .collect(),
        other => panic!("szip_block_offsets: {other:?}"),
    }
}

fn with_offsets(desc: &DataObjectDescriptor, offsets: &[u64]) -> DataObjectDescriptor {
    let mut desc = desc.clone();
    desc.params.insert(
        "szip_block_offsets".to_string(),
        Value::Array(offsets.iter().map(|&offset| int(offset)).collect()),
    );
    desc
}

/// Whether `encode_pre_encoded` takes `len` encoded bytes for `desc` at all: of
/// an object without an encoding it takes only as many as the array holds.
fn pre_encodable(desc: &DataObjectDescriptor, len: usize) -> bool {
    let n = desc.shape[0] as usize;
    let array = match desc.dtype.byte_width() {
        0 => n.div_ceil(8),
        width => n * width,
    };
    desc.encoding != "none" || len == array
}

/// Reading `desc` over `payload`, validating it and writing it again with the
/// bytes already encoded all fail, saying `expected`.
fn assert_refused(what: &str, desc: &DataObjectDescriptor, payload: &[u8], expected: &str) {
    let message = message_of(desc, payload);
    if has_ranges(desc) {
        assert_unreadable(what, &message, &frame_of(desc, payload), &[expected]);
    } else {
        let error = decode(&message, &DecodeOptions::default())
            .expect_err(what)
            .to_string();
        assert!(error.contains(expected), "{what}: {error}");
    }
    assert_invalid(what, &message, &PAYLOAD_LEVELS, &[expected]);
    if !pre_encodable(desc, payload.len()) {
        return;
    }

    let meta = GlobalMetadata::default();
    let options = EncodeOptions::default();
    let mut stream = StreamingEncoder::new(Vec::new(), &meta, &options).unwrap();
    for result in [
        encode_pre_encoded(&meta, &[(desc, payload)], &options).map(|_| ()),
        stream.write_object_pre_encoded(desc, payload),
    ] {
        let error = result.expect_err(what).to_string();
        assert!(error.contains(expected), "{what}: {error}");
    }
}

/// Every object that the encoders write passes the checks, and can be written
/// again with its bytes already encoded.
#[test]
fn intact_szip_objects_pass_the_checks() {
    for n in [0, 1, 7, 16, 17, 40] {
        for values in [noise(n), vec![273.15; n]] {
            for (name, desc, data) in szip_objects(&values) {
                for &backend in backends() {
                    let context = format!("{name}, {n} values, {backend:?}");
                    let message = write(&desc, &data, backend);
                    let report = validate_message(&message, &ValidateOptions::default());
                    assert!(report.issues.is_empty(), "{context}: {:?}", report.issues);
                    let full = read(&message, backend);
                    let (written, payload) = stored(&message);
                    if pre_encodable(&written, payload.len()) {
                        let again = encode_pre_encoded(
                            &GlobalMetadata::default(),
                            &[(&written, &payload)],
                            &write_options(backend),
                        )
                        .unwrap_or_else(|e| panic!("{context}: {e}"));
                        assert!(read(&again, backend) == full, "{context}");
                    }
                    if has_ranges(&written) {
                        let all = [(0, n as u64)];
                        let (_, parts) =
                            decode_range(&message, 0, &all, &read_options(backend)).unwrap();
                        assert!(parts[0] == full, "{context}: range");
                    }
                }
            }
        }
    }
}

#[test]
fn offsets_that_cannot_be_right_are_refused() {
    // Three intervals of 16 values, the last one short.
    for (name, desc, data) in szip_objects(&noise(40)) {
        for &backend in backends() {
            let (desc, payload) = stored(&write(&desc, &data, backend));
            let right = offsets(&desc);
            let last = *right.last().unwrap();
            let mut broken: Vec<(&str, Vec<u64>)> = vec![
                ("one too few", right[..right.len() - 1].to_vec()),
                ("one too many", [&right[..], &[last + 1]].concat()),
            ];
            if right.len() >= 2 {
                let changed = |index: usize, offset: u64| {
                    let mut offsets = right.clone();
                    offsets[index] = offset;
                    offsets
                };
                broken.extend([
                    ("the first is not 0", changed(0, 1)),
                    ("the second is 0", changed(1, 0)),
                    (
                        "the last is past the payload",
                        changed(right.len() - 1, payload.len() as u64 * 8),
                    ),
                ]);
            }
            for (how, offsets) in broken {
                assert_refused(
                    &format!("{name}, {how}"),
                    &with_offsets(&desc, &offsets),
                    &payload,
                    "szip_block_offsets",
                );
            }
        }
    }
}

/// Complete reads do not use the offsets; reading a part needs them.
#[test]
fn only_partial_reads_need_the_offsets() {
    let values = noise(40);
    for (name, desc, data) in szip_objects(&values) {
        let message = write(&desc, &data, CompressionBackend::Auto);
        let full = read(&message, CompressionBackend::Auto);
        let (mut desc, payload) = stored(&message);
        desc.params.remove("szip_block_offsets");
        let without = message_of(&desc, &payload);
        assert!(read(&without, CompressionBackend::Auto) == full, "{name}");
        let report = validate_message(&without, &ValidateOptions::default());
        assert!(report.issues.is_empty(), "{name}: {:?}", report.issues);
        if has_ranges(&desc) {
            let error = decode_range(&without, 0, &[(0, 1)], &DecodeOptions::default())
                .expect_err("no offsets")
                .to_string();
            assert!(error.contains("szip_block_offsets"), "{name}: {error}");
        }
    }
}

/// `desc` has nothing to compress: its payload is empty, and its offsets are
/// empty or absent.
fn assert_no_stream(what: &str, desc: &DataObjectDescriptor, empty: &[u8]) {
    let mut absent = desc.clone();
    absent.params.remove("szip_block_offsets");
    for desc in [desc, &absent] {
        let message = encode_pre_encoded(
            &GlobalMetadata::default(),
            &[(desc, empty)],
            &EncodeOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{what}: {e}"));
        for &backend in backends() {
            let full = read(&message, backend);
            if has_ranges(desc) {
                let options = read_options(backend);
                let (_, parts) =
                    decode_range(&message, 0, &[(0, desc.shape[0])], &options).unwrap();
                assert!(parts[0] == full, "{what}");
            }
        }
        let report = validate_message(&message, &ValidateOptions::default());
        assert!(report.issues.is_empty(), "{what}: {:?}", report.issues);

        assert_refused(what, desc, &[0; 4], "no szip stream");
    }
    assert_refused(what, &with_offsets(desc, &[0]), empty, "szip_block_offsets");
}

#[test]
fn an_empty_array_has_no_szip_stream() {
    for (name, desc, data) in szip_objects(&[]) {
        assert!(data.is_empty());
        let (desc, payload) = stored(&write(&desc, &data, CompressionBackend::Auto));
        assert!(payload.is_empty(), "{name}");
        assert_no_stream(&name, &desc, &payload);
    }
}

/// Masks follow the encoded values in the same region of the frame: the two
/// given back as one are checked as the values alone.
#[test]
fn a_masked_object_can_be_written_again() {
    let mut values = vec![273.15; 40];
    values[3] = f64::NAN;
    for bits in [0, 16] {
        let mut desc = request(40, Dtype::Float64, bits, (2, 8));
        desc.params.extend(
            [
                ("sp_reference_value", Value::Float(273.15)),
                ("sp_binary_scale_factor", int(0)),
            ]
            .map(|(key, value)| (key.to_string(), value)),
        );
        let options = EncodeOptions {
            allow_nan: true,
            ..Default::default()
        };
        let meta = GlobalMetadata::default();
        let data = element_bytes(Dtype::Float64, &values);
        let message = encode(&meta, &[(&desc, &data)], &options).unwrap();
        let decoded = framing::decode_message(&message).unwrap();
        let (written, payload, masks, _) = &decoded.objects[0];
        assert!(!masks.is_empty());
        let region = [*payload, *masks].concat();
        let again = encode_pre_encoded(&meta, &[(written, &region)], &options)
            .unwrap_or_else(|e| panic!("{bits} bits: {e}"));
        assert!(
            read(&again, CompressionBackend::Auto) == read(&message, CompressionBackend::Auto),
            "{bits} bits"
        );
    }
}

/// The sizes of several ranges are added up before any of them is looked at.
#[test]
fn oversized_ranges_are_refused() {
    let values = noise(40);
    let data = element_bytes(Dtype::Float64, &values);
    let mut plain = request(40, Dtype::Float64, 16, (2, 8));
    plain.encoding = "none".to_string();
    plain.compression = "none".to_string();
    plain.params.clear();
    let ranges = [
        (0, u64::MAX),
        (0, u64::MAX),
        (u64::MAX, u64::MAX),
        (1, u64::MAX / 8),
    ];
    for desc in [
        request(40, Dtype::Float64, 12, (2, 8)),
        request(40, Dtype::Float64, 16, (2, 8)),
        plain,
    ] {
        let message = write(&desc, &data, CompressionBackend::Auto);
        let (written, payload) = stored(&message);
        let frame = frame_of(&written, &payload);
        for threads in [0, 4] {
            let options = DecodeOptions {
                threads,
                parallel_threshold_bytes: Some(0),
                ..Default::default()
            };
            for result in [
                decode_range(&message, 0, &ranges, &options),
                decode_range_from_frame(&frame, &ranges, &options),
            ] {
                let error = result.expect_err("oversized").to_string();
                assert!(error.contains("exceeds"), "{error}");
            }
        }
    }
}

// ── szip parameters ──────────────────────────────────────────────────────────

/// `szip_rsi`, `szip_block_size` and `szip_flags` that the specification does
/// not allow (WIRE_FORMAT §6.5.7), with what a refusal says.
const BAD_PARAMETERS: [(u64, u64, u64, &str); 8] = [
    (0, 16, 8, "szip_rsi 0"),
    (4097, 16, 8, "szip_rsi 4097"),
    (4, 0, 8, "szip_block_size 0"),
    (4, 12, 8, "szip_block_size 12"),
    (4, 128, 8, "szip_block_size 128"),
    (4, 0, 8 | 64, "szip_block_size 0"),
    (4, 13, 8 | 64, "szip_block_size 13"),
    (4, 66, 8 | 64, "szip_block_size 66"),
];

fn with_parameters(
    desc: &DataObjectDescriptor,
    (rsi, block_size, flags): (u64, u64, u64),
) -> DataObjectDescriptor {
    let mut desc = desc.clone();
    for (key, value) in [
        ("szip_rsi", rsi),
        ("szip_block_size", block_size),
        ("szip_flags", flags),
    ] {
        desc.params.insert(key.to_string(), int(value));
    }
    desc
}

/// Also where there is nothing to compress, so that no codec looks at the
/// parameters.
#[test]
fn szip_parameters_outside_the_specification_are_refused() {
    let mut unencoded = request(N, Dtype::Uint8, 16, (4, 16));
    unencoded.encoding = "none".to_string();
    unencoded.params.remove("sp_bits_per_value");
    let floats = element_bytes(Dtype::Float64, &noise(N));
    let kinds = [
        (
            "0 bits",
            request(N, Dtype::Float64, 0, (4, 16)),
            floats.clone(),
        ),
        (
            "12 bits",
            request(N, Dtype::Float64, 12, (4, 16)),
            floats.clone(),
        ),
        ("16 bits", request(N, Dtype::Float64, 16, (4, 16)), floats),
        (
            "no elements",
            request(0, Dtype::Float64, 12, (4, 16)),
            Vec::new(),
        ),
        ("uint8", unencoded, vec![7; N]),
    ];
    let meta = GlobalMetadata::default();
    let options = EncodeOptions::default();
    for (kind, desc, data) in kinds {
        let (written, payload) = stored(&write(&desc, &data, CompressionBackend::Auto));
        for (rsi, block_size, flags, expected) in BAD_PARAMETERS {
            let parameters = (rsi, block_size, flags);
            let what = format!("{kind}, {parameters:?}");

            let broken = with_parameters(&written, parameters);
            assert_refused(&what, &broken, &payload, expected);
            let message = message_of(&broken, &payload);
            assert_invalid(&what, &message, &ALL_LEVELS, &[expected]);

            let broken = with_parameters(&desc, parameters);
            let mut stream = StreamingEncoder::new(Vec::new(), &meta, &options).unwrap();
            for result in [
                encode(&meta, &[(&broken, &data)], &options).map(|_| ()),
                stream.write_object(&broken, &data),
            ] {
                let error = result.expect_err(&what).to_string();
                assert!(error.contains(expected), "{what}: {error}");
            }
        }
    }
}

#[test]
fn szip_parameters_at_the_limits_are_accepted() {
    let data = element_bytes(Dtype::Float64, &noise(N));
    for parameters in [
        (1, 8, 8),
        (4096, 32, 8),
        (4096, 64, 8),
        (3, 2, 8 | 64),
        (5, 62, 8 | 64),
        (2, 64, 8 | 64),
    ] {
        for bits in [0, 12, 16] {
            let desc = with_parameters(&request(N, Dtype::Float64, bits, (4, 16)), parameters);
            let expected = uncompressed(&desc, &data);
            for &backend in backends() {
                let what = format!("{parameters:?}, {bits} bits, {backend:?}");
                let message = write(&desc, &data, backend);
                assert!(read(&message, backend) == expected, "{what}");
                let report = validate_message(&message, &ValidateOptions::default());
                assert!(report.issues.is_empty(), "{what}: {:?}", report.issues);
                let all = [(0, N as u64)];
                let (_, parts) = decode_range(&message, 0, &all, &read_options(backend)).unwrap();
                assert!(parts[0] == expected, "{what}: range");
            }
        }
    }
}

/// A caller of the pipeline itself is held to the same parameters when there
/// are no values for the codec to look at.
#[test]
fn the_pipeline_checks_szip_parameters_at_0_bits() {
    let data = element_bytes(Dtype::Float64, &[1.0; 4]);
    for (rsi, block_size, flags, expected) in BAD_PARAMETERS {
        let config = PipelineConfig {
            encoding: EncodingType::SimplePacking(compute_params(&[1.0], 0, 0).unwrap()),
            filter: FilterType::None,
            compression: CompressionType::Szip {
                rsi: rsi as u32,
                block_size: block_size as u32,
                flags: flags as u32,
                bits_per_sample: 0,
            },
            num_values: 4,
            byte_order: ByteOrder::native(),
            dtype_byte_width: 8,
            swap_unit_size: 8,
            compression_backend: CompressionBackend::Auto,
            intra_codec_threads: 0,
            compute_hash: false,
        };
        let error = encode_pipeline(&data, &config)
            .err()
            .expect(expected)
            .to_string();
        assert!(error.contains(expected), "{error}");
    }
}

// ── Intact files of 0.24.0 ───────────────────────────────────────────────────

/// Whole and short last intervals, constant, tiny and empty fields, from the
/// buffered and the streaming encoder of 0.24.0.  Each message holds the hash
/// of the values that 0.24.0 read back.
#[test]
fn intact_files_of_0_24_0_are_read() {
    let file: &[u8] = include_bytes!("intact_0_24_0/szip.tgm");
    let messages: Vec<&[u8]> = tensogram::messages(file).collect();
    assert_eq!(messages.len(), 2);
    // 0.24.0 set PRECEDER_METADATA on every stream and wrote no preceder, which
    // the validator reports, though such a stream decodes.
    let preceder_errors: [&[IssueCode]; 2] = [&[], &[IssueCode::FlagMismatch]];
    for (message, expected) in messages.into_iter().zip(preceder_errors) {
        let report = validate_message(message, &ValidateOptions::default());
        let errors: Vec<_> = report
            .issues
            .iter()
            .filter(|issue| issue.severity == IssueSeverity::Error)
            .collect();
        let codes: Vec<IssueCode> = errors.iter().map(|issue| issue.code).collect();
        assert_eq!(codes, expected, "{:?}", report.issues);
        for issue in errors {
            assert!(
                issue.description.starts_with("PRECEDER_METADATA"),
                "{issue:?}"
            );
        }
        let (meta, objects) = decode(message, &DecodeOptions::default()).unwrap();
        let Value::Text(expected) = &meta.extra["decoded_xxh3"] else {
            panic!("no hashes");
        };
        let hashes: Vec<String> = objects
            .iter()
            .map(|(_, values)| tensogram::compute_hash(values))
            .collect();
        assert_eq!(hashes.join(","), *expected);
        for (index, (desc, values)) in objects.iter().enumerate() {
            let n = desc.shape[0];
            if has_ranges(desc) && n > 0 {
                let width = desc.dtype.byte_width();
                let last = [(n - 1, 1)];
                let (_, parts) =
                    decode_range(message, index, &last, &DecodeOptions::default()).unwrap();
                assert!(parts[0] == values[values.len() - width..], "object {index}");
            }
        }
    }
}
