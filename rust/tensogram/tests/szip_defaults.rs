// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! `szip_rsi`, `szip_block_size` and `szip_flags` have defaults for encoding.
//! The values used are written into the object, so readers, and writers of
//! bytes that are already encoded, still need all three.

#![cfg(any(feature = "szip", feature = "szip-pure"))]

use std::collections::BTreeMap;

use ciborium::Value;
use tensogram::{
    ByteOrder, CompressionBackend, DataObjectDescriptor, DecodeOptions, Dtype, EncodeOptions,
    GlobalMetadata, StreamingEncoder, decode, decode_object, decode_range, encode,
    encode_pre_encoded,
};

const KEYS: [&str; 3] = ["szip_rsi", "szip_block_size", "szip_flags"];
const DEFAULTS: [u64; 3] = [128, 16, 8];

/// Settings a caller can give: one of the three, or all of them.
const GIVEN: [&[(&str, u64)]; 5] = [
    &[("szip_rsi", 64)],
    &[("szip_block_size", 32)],
    &[("szip_flags", 0)],
    &[("szip_flags", 8 | 64)],
    &[
        ("szip_rsi", 2),
        ("szip_block_size", 8),
        ("szip_flags", 8 | 64),
    ],
];

fn int(value: u64) -> Value {
    Value::Integer(value.into())
}

fn descriptor(num_values: usize, dtype: Dtype) -> DataObjectDescriptor {
    DataObjectDescriptor {
        obj_type: "ntensor".to_string(),
        ndim: 1,
        shape: vec![num_values as u64],
        strides: vec![1],
        dtype,
        byte_order: ByteOrder::native(),
        encoding: "none".to_string(),
        filter: "none".to_string(),
        compression: "szip".to_string(),
        masks: None,
        params: BTreeMap::new(),
    }
}

fn with(mut desc: DataObjectDescriptor, params: &[(&str, Value)]) -> DataObjectDescriptor {
    for (key, value) in params {
        desc.params.insert((*key).to_string(), value.clone());
    }
    desc
}

fn given(desc: DataObjectDescriptor, settings: &[(&str, u64)]) -> DataObjectDescriptor {
    let params: Vec<_> = settings.iter().map(|&(k, v)| (k, int(v))).collect();
    with(desc, &params)
}

/// The three settings an object holds after `settings` were given.
fn expected_settings(settings: &[(&str, u64)]) -> [u64; 3] {
    std::array::from_fn(|i| {
        settings
            .iter()
            .find(|(key, _)| *key == KEYS[i])
            .map_or(DEFAULTS[i], |&(_, value)| value)
    })
}

fn stored_settings(desc: &DataObjectDescriptor) -> [u64; 3] {
    KEYS.map(|key| match desc.params.get(key) {
        Some(Value::Integer(n)) => u64::try_from(i128::from(*n)).unwrap(),
        other => panic!("{key} in the object: {other:?}"),
    })
}

const COUNT: usize = 5000;

fn field() -> Vec<u8> {
    (0..COUNT)
        .flat_map(|i| (250.0 + 23.0 * (i as f32 * 0.01).sin()).to_ne_bytes())
        .collect()
}

/// A float32 field, unencoded and packed to 16 and to 12 bits.
fn descriptors() -> [DataObjectDescriptor; 3] {
    let plain = descriptor(COUNT, Dtype::Float32);
    let packed = |bits: u64| {
        let mut desc = with(plain.clone(), &[("sp_bits_per_value", int(bits))]);
        desc.encoding = "simple_packing".to_string();
        desc
    };
    [plain.clone(), packed(16), packed(12)]
}

/// The values of `desc` as they come back without compression.
fn uncompressed(desc: &DataObjectDescriptor, data: &[u8]) -> Vec<u8> {
    let mut plain = desc.clone();
    plain.compression = "none".to_string();
    read(&buffered(&plain, data)).1
}

fn buffered(desc: &DataObjectDescriptor, data: &[u8]) -> Vec<u8> {
    encode(
        &GlobalMetadata::default(),
        &[(desc, data)],
        &EncodeOptions::default(),
    )
    .unwrap_or_else(|e| panic!("encode: {e}"))
}

fn streaming(desc: &DataObjectDescriptor, data: &[u8]) -> Vec<u8> {
    let meta = GlobalMetadata::default();
    let mut encoder = StreamingEncoder::new(Vec::new(), &meta, &EncodeOptions::default()).unwrap();
    encoder
        .write_object(desc, data)
        .unwrap_or_else(|e| panic!("write_object: {e}"));
    encoder.finish().unwrap()
}

/// The first object of `message`.
fn read(message: &[u8]) -> (DataObjectDescriptor, Vec<u8>) {
    let (_, mut objects) =
        decode(message, &DecodeOptions::default()).unwrap_or_else(|e| panic!("decode: {e}"));
    objects.remove(0)
}

/// `message` holds the three settings and the values of `data`.
fn check(message: &[u8], desc: &DataObjectDescriptor, data: &[u8], settings: &[(&str, u64)]) {
    let (stored, values) = read(message);
    assert_eq!(
        stored_settings(&stored),
        expected_settings(settings),
        "{} given {settings:?}",
        desc.encoding
    );
    assert!(
        values == uncompressed(desc, data),
        "{} given {settings:?}: other values than without compression",
        desc.encoding
    );
    let (_, parts) = decode_range(message, 0, &[(17, 100)], &DecodeOptions::default()).unwrap();
    let width = stored.dtype.byte_width();
    assert!(parts[0] == values[17 * width..117 * width]);
}

#[test]
fn the_buffered_encoder_fills_in_the_settings() {
    let data = field();
    for desc in descriptors() {
        check(&buffered(&desc, &data), &desc, &data, &[]);
    }
}

#[test]
fn the_streaming_encoder_fills_in_the_settings() {
    let data = field();
    for desc in descriptors() {
        check(&streaming(&desc, &data), &desc, &data, &[]);
    }
}

#[test]
fn given_settings_are_kept() {
    let data = field();
    for settings in GIVEN {
        for desc in descriptors() {
            let desc = given(desc, settings);
            check(&buffered(&desc, &data), &desc, &data, settings);
            check(&streaming(&desc, &data), &desc, &data, settings);
        }
    }
}

/// A setting that is given and cannot be used is refused, with the others left
/// to their defaults.
#[test]
fn an_invalid_setting_is_refused() {
    let data = field();
    let cases = [
        ("szip_rsi", int(0), "cannot take szip_rsi 0"),
        ("szip_rsi", int(4097), "cannot take szip_rsi 4097"),
        ("szip_rsi", Value::Text("128".to_string()), "szip_rsi"),
        (
            "szip_block_size",
            int(12),
            "cannot take szip_block_size 12 with szip_flags 8",
        ),
        ("szip_flags", int(16), "AEC_RESTRICTED (16)"),
        ("szip_flags", Value::Integer((-1).into()), "szip_flags"),
        ("szip_flags", Value::Null, "szip_flags"),
    ];
    let meta = GlobalMetadata::default();
    for (key, value, expected) in cases {
        let desc = with(descriptor(COUNT, Dtype::Float32), &[(key, value.clone())]);
        let mut encoder =
            StreamingEncoder::new(Vec::new(), &meta, &EncodeOptions::default()).unwrap();
        for error in [
            encode(&meta, &[(&desc, &data)], &EncodeOptions::default()).err(),
            encoder.write_object(&desc, &data).err(),
        ] {
            let error = error.expect("refused").to_string();
            assert!(error.contains(expected), "{key} {value:?}: {error}");
        }
    }
}

#[test]
fn pre_encoded_bytes_need_the_three_settings() {
    let meta = GlobalMetadata::default();
    let options = EncodeOptions::default();
    for missing in KEYS {
        let mut desc = descriptor(4, Dtype::Uint8);
        for (key, value) in KEYS.into_iter().zip(DEFAULTS) {
            if key != missing {
                desc.params.insert(key.to_string(), int(value));
            }
        }
        let bytes = [0u8; 4];
        let mut encoder = StreamingEncoder::new(Vec::new(), &meta, &options).unwrap();
        for error in [
            encode_pre_encoded(&meta, &[(&desc, &bytes)], &options).err(),
            encoder.write_object_pre_encoded(&desc, &bytes).err(),
        ] {
            let error = error.expect("refused").to_string();
            assert!(error.contains(missing), "{error}");
        }
    }
}

#[test]
fn reading_needs_the_three_settings() {
    let data = field();
    let written = buffered(&descriptor(COUNT, Dtype::Float32), &data);
    for missing in KEYS {
        // The object holds the key under another name of the same length.
        let mut message = written.clone();
        let at = message
            .windows(missing.len())
            .position(|window| window == missing.as_bytes())
            .expect("the key is in the object");
        message[at + missing.len() - 1] = b'_';
        let options = DecodeOptions::default();
        for error in [
            decode(&message, &options).err(),
            decode_object(&message, 0, &options).err(),
            decode_range(&message, 0, &[(0, 1)], &options).err(),
        ] {
            let error = error.expect("refused").to_string();
            assert!(error.contains(missing), "{error}");
        }
    }
}

fn packed_without_bits() -> DataObjectDescriptor {
    let mut desc = descriptor(COUNT, Dtype::Float32);
    desc.encoding = "simple_packing".to_string();
    desc
}

fn says_to_add_the_bits(error: &str) {
    assert!(
        error.contains("add sp_bits_per_value to the descriptor"),
        "{error}"
    );
}

#[test]
fn a_missing_number_of_bits_says_what_to_add() {
    let data = field();
    let meta = GlobalMetadata::default();
    let desc = packed_without_bits();
    let mut encoder = StreamingEncoder::new(Vec::new(), &meta, &EncodeOptions::default()).unwrap();
    for error in [
        encode(&meta, &[(&desc, &data)], &EncodeOptions::default()).err(),
        encoder.write_object(&desc, &data).err(),
    ] {
        says_to_add_the_bits(&error.expect("refused").to_string());
    }
}

// ── Flags 8 with everything szip takes ───────────────────────────────────

/// Both names use the one szip library of a build that has only one.
const BACKENDS: [CompressionBackend; 2] = [CompressionBackend::Ffi, CompressionBackend::Pure];

const LENGTHS: [usize; 4] = [1, 7, 2053, 5000];

/// Lossless with the default settings, whoever writes and whoever reads.
fn assert_lossless(desc: &DataObjectDescriptor, data: &[u8], context: &str) {
    let mut plain = desc.clone();
    plain.compression = "none".to_string();
    let as_stored = |message: &[u8], backend| {
        let options = DecodeOptions {
            compression_backend: backend,
            native_byte_order: false,
            ..Default::default()
        };
        let (_, mut objects) =
            decode(message, &options).unwrap_or_else(|e| panic!("{context}: decode: {e}"));
        objects.remove(0)
    };
    let expected = as_stored(&buffered(&plain, data), CompressionBackend::Ffi).1;
    if desc.encoding == "none" {
        assert!(expected == data, "{context}: the input itself");
    }
    for writer in BACKENDS {
        let options = EncodeOptions {
            compression_backend: writer,
            ..Default::default()
        };
        let message = encode(&GlobalMetadata::default(), &[(desc, data)], &options)
            .unwrap_or_else(|e| panic!("{context}: encode: {e}"));
        for reader in BACKENDS {
            let (stored, values) = as_stored(&message, reader);
            assert_eq!(stored_settings(&stored), DEFAULTS, "{context}");
            assert!(
                values == expected,
                "{context}: written by {writer:?}, read by {reader:?}"
            );
        }
    }
}

/// `len` bytes, noisy or slowly rising.  A float made of bytes below 0x7c is
/// finite in either byte order.
fn samples(len: usize, float: bool, noisy: bool) -> Vec<u8> {
    let mut state = 0x1234_5678_9abc_def1_u64;
    (0..len)
        .map(|i| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let byte = if noisy {
                (state >> 24) as u8
            } else {
                (i / 5) as u8
            };
            if float { byte % 0x7c } else { byte }
        })
        .collect()
}

#[test]
fn flags_8_is_lossless_for_every_dtype_and_byte_order() {
    let dtypes = [
        Dtype::Float16,
        Dtype::Bfloat16,
        Dtype::Float32,
        Dtype::Float64,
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
    for dtype in dtypes {
        let float = matches!(
            dtype,
            Dtype::Float16
                | Dtype::Bfloat16
                | Dtype::Float32
                | Dtype::Float64
                | Dtype::Complex64
                | Dtype::Complex128
        );
        let width = dtype.byte_width();
        for byte_order in [ByteOrder::Big, ByteOrder::Little] {
            for n in LENGTHS {
                let len = if dtype == Dtype::Bitmask {
                    n.div_ceil(8)
                } else {
                    n * width
                };
                for noisy in [false, true] {
                    let data = samples(len, float, noisy);
                    let mut desc = descriptor(n, dtype);
                    desc.byte_order = byte_order;
                    let context = format!("{dtype} {byte_order:?} {n}");
                    // Samples of 1, 2 or 4 bytes go to szip as they are.
                    if matches!(width, 1 | 2 | 4) {
                        assert_lossless(&desc, &data, &context);
                    }
                    let mut shuffled =
                        with(desc, &[("shuffle_element_size", int(width.max(1) as u64))]);
                    shuffled.filter = "shuffle".to_string();
                    assert_lossless(&shuffled, &data, &format!("shuffled {context}"));
                }
            }
        }
    }
}

#[test]
fn flags_8_is_lossless_for_every_packed_width() {
    for bits in [0u32, 1, 4, 7, 8, 11, 12, 16, 17, 20, 24, 25, 28, 31, 32] {
        for dtype in [Dtype::Float32, Dtype::Float64] {
            for byte_order in [ByteOrder::Big, ByteOrder::Little] {
                for n in LENGTHS {
                    let data: Vec<u8> = (0..n)
                        .flat_map(|i| {
                            // A constant field is what 0 bits can hold.
                            let value = if bits == 0 {
                                273.0
                            } else {
                                227.0 + ((i * 7919) % 100_003) as f64 * 47e-6
                            };
                            match (dtype, byte_order) {
                                (Dtype::Float32, ByteOrder::Big) => {
                                    (value as f32).to_be_bytes().to_vec()
                                }
                                (Dtype::Float32, ByteOrder::Little) => {
                                    (value as f32).to_le_bytes().to_vec()
                                }
                                (_, ByteOrder::Big) => value.to_be_bytes().to_vec(),
                                (_, ByteOrder::Little) => value.to_le_bytes().to_vec(),
                            }
                        })
                        .collect();
                    let mut desc = with(
                        descriptor(n, dtype),
                        &[("sp_bits_per_value", int(bits.into()))],
                    );
                    desc.byte_order = byte_order;
                    desc.encoding = "simple_packing".to_string();
                    let context = format!("{dtype} {byte_order:?} {n} at {bits} bits");
                    assert_lossless(&desc, &data, &context);
                    if matches!(bits, 8 | 16 | 24 | 32) {
                        let element = u64::from(bits / 8);
                        let mut shuffled = with(desc, &[("shuffle_element_size", int(element))]);
                        shuffled.filter = "shuffle".to_string();
                        assert_lossless(&shuffled, &data, &format!("shuffled {context}"));
                    }
                }
            }
        }
    }
}

// ── The asynchronous encoder ─────────────────────────────────────────────

#[cfg(feature = "async")]
mod asynchronous {
    use tensogram::AsyncStreamingEncoder;

    use super::*;

    async fn encoder() -> AsyncStreamingEncoder<Vec<u8>> {
        let meta = GlobalMetadata::default();
        AsyncStreamingEncoder::new(Vec::new(), &meta, &EncodeOptions::default())
            .await
            .unwrap()
    }

    async fn written(desc: &DataObjectDescriptor, data: &[u8]) -> Vec<u8> {
        let mut encoder = encoder().await;
        encoder
            .write_object(desc, data)
            .await
            .unwrap_or_else(|e| panic!("write_object: {e}"));
        encoder.finish().await.unwrap()
    }

    #[tokio::test]
    async fn fills_in_the_settings_and_keeps_the_given_ones() {
        let data = field();
        for desc in descriptors() {
            check(&written(&desc, &data).await, &desc, &data, &[]);
            for settings in GIVEN {
                let desc = given(desc.clone(), settings);
                check(&written(&desc, &data).await, &desc, &data, settings);
            }
        }
    }

    #[tokio::test]
    async fn pre_encoded_bytes_need_the_three_settings() {
        for missing in KEYS {
            let mut desc = descriptor(4, Dtype::Uint8);
            for (key, value) in KEYS.into_iter().zip(DEFAULTS) {
                if key != missing {
                    desc.params.insert(key.to_string(), int(value));
                }
            }
            let error = encoder()
                .await
                .write_object_pre_encoded(&desc, &[0u8; 4])
                .await
                .expect_err("refused")
                .to_string();
            assert!(error.contains(missing), "{error}");
        }
    }

    #[tokio::test]
    async fn a_missing_number_of_bits_says_what_to_add() {
        let error = encoder()
            .await
            .write_object(&packed_without_bits(), &field())
            .await
            .expect_err("refused")
            .to_string();
        says_to_add_the_bits(&error);
    }
}
