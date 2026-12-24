// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! Comprehensive WASM integration tests for browser stability.
//!
//! These tests run inside a WASM runtime (Node.js via wasm-pack test --node).
//! They verify the full browser-facing API contract and are designed to
//! catch regressions as the tensogram library evolves:
//!
//! 1.  Golden file decode: canonical .tgm patterns produce expected output
//! 2.  Round-trip: encode → decode identical data for every dtype
//! 3.  Compression codecs: lz4, szip-pure, zstd-pure round-trips
//! 4.  Streaming decoder: chunked feed, multi-message, recovery, edge cases
//! 5.  Zero-copy views: all TypedArray types, alignment errors, safe copies
//! 6.  Error handling: corrupt data, unsupported codecs, OOB, truncation
//! 7.  API stability: JS-facing type shapes, field names, nullability
//! 8.  Encode pipeline: full WASM encode with various configs
//! 9.  Metadata fidelity: MARS keys, _extra_, _reserved_, version
//! 10. Edge cases: empty, scalar, large, unicode metadata, multi-dim
//! 11. Streaming data correctness: frame data matches direct decode
//! 12. Multi-object decode: mixed dtypes, selective decode by index
//! 13. Scan correctness: multi-message buffers, garbage tolerance
//! 14. Hash verification: enabled/disabled, tampered payloads
//! 15. Pipeline combos: encoding+filter+compression round-trips
//!
//! Run with: wasm-pack test --node crates/tensogram-wasm
//!
//! These tests are the **stability contract** for browser consumers.
//! If any test here fails, something visible to web apps has broken.

use std::collections::BTreeMap;
use tensogram::dtype::Dtype;
use tensogram::types::{ByteOrder, DataObjectDescriptor, GlobalMetadata};
use wasm_bindgen::closure::Closure;
use wasm_bindgen_test::*;

// Szip flag constants (matching libaec.h / tensogram_szip::params exactly).
// Inlined here so tests don't need a direct dep on tensogram-szip.
const AEC_DATA_PREPROCESS: u32 = 8;

// ── Test helpers ─────────────────────────────────────────────────────────────

/// Default descriptor uses **little-endian** — the native byte order of wasm32.
/// With `native_byte_order: true` (the decode default), decoded bytes are
/// swapped to native order, so LE round-trips are byte-identical.
fn make_descriptor(shape: Vec<u64>, dtype: Dtype) -> DataObjectDescriptor {
    let strides = if shape.is_empty() {
        vec![]
    } else {
        let mut s = vec![1u64; shape.len()];
        for i in (0..shape.len() - 1).rev() {
            s[i] = s[i + 1] * shape[i + 1];
        }
        s
    };
    DataObjectDescriptor {
        obj_type: "ntensor".to_string(),
        ndim: shape.len() as u64,
        shape,
        strides,
        dtype,
        byte_order: ByteOrder::Little,
        encoding: "none".to_string(),
        filter: "none".to_string(),
        compression: "none".to_string(),
        params: BTreeMap::new(),
        masks: None,
    }
}

fn make_descriptor_be(shape: Vec<u64>, dtype: Dtype) -> DataObjectDescriptor {
    DataObjectDescriptor {
        byte_order: ByteOrder::Big,
        ..make_descriptor(shape, dtype)
    }
}

fn default_metadata() -> GlobalMetadata {
    GlobalMetadata {
        ..Default::default()
    }
}

/// Encode a message using the Rust core API (inside WASM).
fn encode_native(meta: &GlobalMetadata, descriptors: &[(&DataObjectDescriptor, &[u8])]) -> Vec<u8> {
    tensogram::encode(meta, descriptors, &tensogram::EncodeOptions::default()).unwrap()
}

/// Encode a message with hash disabled.
fn encode_native_no_hash(
    meta: &GlobalMetadata,
    descriptors: &[(&DataObjectDescriptor, &[u8])],
) -> Vec<u8> {
    tensogram::encode(
        meta,
        descriptors,
        &tensogram::EncodeOptions {
            hashing: false,
            ..Default::default()
        },
    )
    .unwrap()
}

/// Build a payload of little-endian f32 values (wasm32 native order).
fn f32_payload(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Build a payload of little-endian f64 values.
fn f64_payload(values: &[f64]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Build a payload of little-endian i32 values.
fn i32_payload(values: &[i32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Build a payload of little-endian i64 values.
fn i64_payload(values: &[i64]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

// ═══════════════════════════════════════════════════════════════════════════════
// 1. GOLDEN FILE DECODE — canonical .tgm patterns produce expected output
// ═══════════════════════════════════════════════════════════════════════════════

#[wasm_bindgen_test]
fn golden_simple_f32_decode() {
    let desc = make_descriptor(vec![4], Dtype::Float32);
    let payload = f32_payload(&[1.0, 2.0, 3.0, 4.0]);
    let msg = encode_native(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();

    assert_eq!(decoded.object_count(), 1);
    assert_eq!(decoded.object_byte_length(0).unwrap(), 16);

    let raw_vec: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(raw_vec, payload, "golden simple_f32 payload mismatch");

    let desc_js = decoded.object_descriptor(0).unwrap();
    assert!(desc_js.is_object(), "descriptor should be an object");
}

#[wasm_bindgen_test]
fn golden_multi_object_decode() {
    let desc_f32 = make_descriptor(vec![2], Dtype::Float32);
    let desc_i64 = make_descriptor(vec![3], Dtype::Int64);
    let desc_u8 = make_descriptor(vec![5], Dtype::Uint8);

    let payload_f32 = f32_payload(&[1.5, 2.5]);
    let payload_i64 = i64_payload(&[100, -200, 300]);
    let payload_u8 = vec![10u8, 20, 30, 40, 50];

    let msg = encode_native(
        &default_metadata(),
        &[
            (&desc_f32, &payload_f32),
            (&desc_i64, &payload_i64),
            (&desc_u8, &payload_u8),
        ],
    );

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();

    assert_eq!(decoded.object_count(), 3);
    assert_eq!(decoded.object_byte_length(0).unwrap(), 8);
    assert_eq!(decoded.object_byte_length(1).unwrap(), 24);
    assert_eq!(decoded.object_byte_length(2).unwrap(), 5);
}

#[wasm_bindgen_test]
fn golden_mars_metadata_decode() {
    let mut mars = BTreeMap::new();
    mars.insert("class".to_string(), ciborium::Value::Text("od".to_string()));
    mars.insert("type".to_string(), ciborium::Value::Text("fc".to_string()));
    mars.insert("step".to_string(), ciborium::Value::Integer(12.into()));
    let mut base_entry = BTreeMap::new();
    base_entry.insert(
        "mars".to_string(),
        ciborium::Value::Map(
            mars.into_iter()
                .map(|(k, v)| (ciborium::Value::Text(k), v))
                .collect(),
        ),
    );
    let meta = GlobalMetadata {
        base: vec![base_entry],
        ..Default::default()
    };
    let desc = make_descriptor(vec![2, 3], Dtype::Float64);
    let payload = f64_payload(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let msg = encode_native(&meta, &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    assert_eq!(decoded.object_count(), 1);

    let meta_js = decoded.metadata().unwrap();
    assert!(meta_js.is_object(), "metadata should be an object");

    let raw_vec: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(raw_vec, payload, "mars metadata payload mismatch");
}

#[wasm_bindgen_test]
fn golden_2d_tensor_f32_decode() {
    // 3x4 matrix stored row-major big-endian
    let desc = make_descriptor(vec![3, 4], Dtype::Float32);
    let values: Vec<f32> = (0..12).map(|i| i as f32 * 0.5).collect();
    let payload = f32_payload(&values);
    let msg = encode_native(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    assert_eq!(decoded.object_count(), 1);
    assert_eq!(decoded.object_byte_length(0).unwrap(), 48); // 12 * 4
    let raw: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(raw, payload);
}

#[wasm_bindgen_test]
fn golden_3d_tensor_f64_decode() {
    // 2x3x4 = 24 elements
    let desc = make_descriptor(vec![2, 3, 4], Dtype::Float64);
    let values: Vec<f64> = (0..24).map(|i| i as f64 * 1.1).collect();
    let payload = f64_payload(&values);
    let msg = encode_native(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    assert_eq!(decoded.object_count(), 1);
    assert_eq!(decoded.object_byte_length(0).unwrap(), 192); // 24 * 8
}

// ═══════════════════════════════════════════════════════════════════════════════
// 2. ROUND-TRIP — encode in WASM → decode in WASM for every dtype
// ═══════════════════════════════════════════════════════════════════════════════

#[wasm_bindgen_test]
fn round_trip_f32_no_compression() {
    let desc = make_descriptor(vec![8], Dtype::Float32);
    let values: Vec<f32> = (0..8).map(|i| i as f32 * 1.5).collect();
    let payload = f32_payload(&values);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    assert_eq!(decoded.object_count(), 1);
    let raw_vec: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(raw_vec, payload, "round-trip f32 payload mismatch");
}

#[wasm_bindgen_test]
fn round_trip_f64_no_compression() {
    let desc = make_descriptor(vec![4], Dtype::Float64);
    // Arbitrary test values — chosen to avoid matching any named
    // mathematical constant (clippy::approx_constant).
    let values = [3.5f64, 2.2, 1.1, 0.0];
    let payload = f64_payload(&values);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let raw_vec: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(raw_vec, payload);
}

#[wasm_bindgen_test]
fn round_trip_u8_no_compression() {
    let desc = make_descriptor(vec![256], Dtype::Uint8);
    let payload: Vec<u8> = (0..=255).collect();
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let raw_vec: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(raw_vec, payload);
}

#[wasm_bindgen_test]
fn round_trip_i8() {
    let desc = make_descriptor(vec![256], Dtype::Int8);
    let payload: Vec<u8> = (-128..=127i8).map(|v| v as u8).collect();
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let raw_vec: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(raw_vec, payload);
}

#[wasm_bindgen_test]
fn round_trip_i32() {
    let desc = make_descriptor(vec![8], Dtype::Int32);
    let values: Vec<i32> = vec![i32::MIN, -1000, -1, 0, 1, 1000, i32::MAX - 1, i32::MAX];
    let payload = i32_payload(&values);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let raw_vec: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(raw_vec, payload);
}

#[wasm_bindgen_test]
fn round_trip_i64() {
    let desc = make_descriptor(vec![4], Dtype::Int64);
    let values = [i64::MIN, 0i64, i64::MAX / 2, i64::MAX];
    let payload = i64_payload(&values);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let raw_vec: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(raw_vec, payload);
}

#[wasm_bindgen_test]
fn round_trip_u16() {
    let desc = make_descriptor(vec![4], Dtype::Uint16);
    let values: Vec<u16> = vec![0, 255, 65534, 65535];
    let payload: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let raw_vec: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(raw_vec, payload);
}

#[wasm_bindgen_test]
fn round_trip_u32() {
    let desc = make_descriptor(vec![4], Dtype::Uint32);
    let values: Vec<u32> = vec![0, 1, u32::MAX - 1, u32::MAX];
    let payload: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let raw_vec: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(raw_vec, payload);
}

#[wasm_bindgen_test]
fn round_trip_u64() {
    let desc = make_descriptor(vec![3], Dtype::Uint64);
    let values: Vec<u64> = vec![0, u64::MAX / 2, u64::MAX];
    let payload: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let raw_vec: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(raw_vec, payload);
}

#[wasm_bindgen_test]
fn round_trip_i16() {
    let desc = make_descriptor(vec![4], Dtype::Int16);
    let values: Vec<i16> = vec![i16::MIN, -1, 0, i16::MAX];
    let payload: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let raw_vec: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(raw_vec, payload);
}

#[wasm_bindgen_test]
fn round_trip_with_hash_verification() {
    let desc = make_descriptor(vec![4], Dtype::Float32);
    let payload = f32_payload(&[1.0, 2.0, 3.0, 4.0]);
    let msg = encode_native(&default_metadata(), &[(&desc, &payload)]);

    // Hashed message + verify_hash=true → succeeds.  The third
    // positional arg is `verify_hash`; passing `Some(true)`
    // exercises the verification path.
    let decoded = tensogram_wasm::decode(&msg, None, Some(true), None).unwrap();
    let raw_vec: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(raw_vec, payload);
}

// ═══════════════════════════════════════════════════════════════════════════════
// 3. COMPRESSION CODEC ROUND-TRIPS
// ═══════════════════════════════════════════════════════════════════════════════

#[wasm_bindgen_test]
fn round_trip_lz4_compression() {
    let desc = DataObjectDescriptor {
        compression: "lz4".to_string(),
        ..make_descriptor(vec![1024], Dtype::Float32)
    };
    let values: Vec<f32> = (0..1024).map(|i| (i as f32).sin()).collect();
    let payload = f32_payload(&values);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let raw_vec: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(raw_vec, payload, "lz4 round-trip payload mismatch");
}

#[wasm_bindgen_test]
fn round_trip_lz4_large() {
    // 64K elements — tests lz4 with larger payloads
    let desc = DataObjectDescriptor {
        compression: "lz4".to_string(),
        ..make_descriptor(vec![65536], Dtype::Float32)
    };
    let values: Vec<f32> = (0..65536).map(|i| (i as f32 * 0.001).cos()).collect();
    let payload = f32_payload(&values);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let raw_vec: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(raw_vec, payload);
}

#[wasm_bindgen_test]
fn round_trip_lz4_u8() {
    let desc = DataObjectDescriptor {
        compression: "lz4".to_string(),
        ..make_descriptor(vec![4096], Dtype::Uint8)
    };
    let payload: Vec<u8> = (0..4096).map(|i| (i % 256) as u8).collect();
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let raw_vec: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(raw_vec, payload);
}

#[wasm_bindgen_test]
fn round_trip_lz4_f64() {
    let desc = DataObjectDescriptor {
        compression: "lz4".to_string(),
        ..make_descriptor(vec![2048], Dtype::Float64)
    };
    let values: Vec<f64> = (0..2048).map(|i| (i as f64 * 0.1).sin()).collect();
    let payload = f64_payload(&values);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let raw_vec: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(raw_vec, payload);
}

#[wasm_bindgen_test]
fn round_trip_lz4_constant_data() {
    // Constant data compresses extremely well — verifies decompressor handles it
    let desc = DataObjectDescriptor {
        compression: "lz4".to_string(),
        ..make_descriptor(vec![8192], Dtype::Float32)
    };
    let values = vec![42.0f32; 8192];
    let payload = f32_payload(&values);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let raw_vec: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(raw_vec, payload);
}

#[wasm_bindgen_test]
fn round_trip_lz4_with_hash_verification() {
    let desc = DataObjectDescriptor {
        compression: "lz4".to_string(),
        ..make_descriptor(vec![512], Dtype::Float32)
    };
    let values: Vec<f32> = (0..512).map(|i| i as f32).collect();
    let payload = f32_payload(&values);
    let msg = encode_native(&default_metadata(), &[(&desc, &payload)]);

    // Decode with hash verification — verifies that the hash is
    // computed over the compressed (post-encoding) bytes.
    let decoded = tensogram_wasm::decode(&msg, None, Some(true), None).unwrap();
    let raw_vec: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(raw_vec, payload);
}

#[wasm_bindgen_test]
fn round_trip_szip_pure() {
    // szip needs specific params in the descriptor
    let mut params = BTreeMap::new();
    params.insert("szip_rsi".to_string(), ciborium::Value::Integer(128.into()));
    params.insert(
        "szip_block_size".to_string(),
        ciborium::Value::Integer(16.into()),
    );
    params.insert(
        "szip_flags".to_string(),
        ciborium::Value::Integer((AEC_DATA_PREPROCESS as i64).into()),
    );
    params.insert(
        "szip_bits_per_sample".to_string(),
        ciborium::Value::Integer(8.into()),
    );
    let desc = DataObjectDescriptor {
        compression: "szip".to_string(),
        params,
        ..make_descriptor(vec![2048], Dtype::Uint8)
    };
    let payload: Vec<u8> = (0..2048).map(|i| (i % 256) as u8).collect();
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let raw_vec: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(raw_vec, payload, "szip-pure round-trip mismatch");
}

#[wasm_bindgen_test]
fn round_trip_szip_pure_constant_data() {
    let mut params = BTreeMap::new();
    params.insert("szip_rsi".to_string(), ciborium::Value::Integer(128.into()));
    params.insert(
        "szip_block_size".to_string(),
        ciborium::Value::Integer(16.into()),
    );
    params.insert(
        "szip_flags".to_string(),
        ciborium::Value::Integer((AEC_DATA_PREPROCESS as i64).into()),
    );
    params.insert(
        "szip_bits_per_sample".to_string(),
        ciborium::Value::Integer(8.into()),
    );
    let desc = DataObjectDescriptor {
        compression: "szip".to_string(),
        params,
        ..make_descriptor(vec![4096], Dtype::Uint8)
    };
    let payload = vec![42u8; 4096];
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let raw_vec: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(raw_vec, payload);
}

#[wasm_bindgen_test]
fn round_trip_zstd_pure() {
    let mut params = BTreeMap::new();
    params.insert("zstd_level".to_string(), ciborium::Value::Integer(3.into()));
    let desc = DataObjectDescriptor {
        compression: "zstd".to_string(),
        params,
        ..make_descriptor(vec![4096], Dtype::Uint8)
    };
    let payload: Vec<u8> = (0..4096).map(|i| (i % 256) as u8).collect();
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let raw_vec: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(raw_vec, payload, "zstd-pure round-trip mismatch");
}

#[wasm_bindgen_test]
fn round_trip_zstd_pure_f32() {
    let mut params = BTreeMap::new();
    params.insert("zstd_level".to_string(), ciborium::Value::Integer(1.into()));
    let desc = DataObjectDescriptor {
        compression: "zstd".to_string(),
        params,
        ..make_descriptor(vec![2048], Dtype::Float32)
    };
    let values: Vec<f32> = (0..2048).map(|i| (i as f32).sin()).collect();
    let payload = f32_payload(&values);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let raw_vec: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(raw_vec, payload);
}

#[wasm_bindgen_test]
fn round_trip_shuffle_plus_lz4() {
    // Shuffle filter + lz4 compression — a common high-performance combo
    let mut params = BTreeMap::new();
    params.insert(
        "shuffle_element_size".to_string(),
        ciborium::Value::Integer(4.into()), // f32 = 4 bytes
    );
    let desc = DataObjectDescriptor {
        filter: "shuffle".to_string(),
        compression: "lz4".to_string(),
        params,
        ..make_descriptor(vec![2048], Dtype::Float32)
    };
    let values: Vec<f32> = (0..2048).map(|i| (i as f32 * 0.01).sin()).collect();
    let payload = f32_payload(&values);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let raw_vec: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(raw_vec, payload, "shuffle+lz4 round-trip mismatch");
}

#[wasm_bindgen_test]
fn round_trip_shuffle_plus_zstd_pure() {
    let mut params = BTreeMap::new();
    params.insert("zstd_level".to_string(), ciborium::Value::Integer(3.into()));
    params.insert(
        "shuffle_element_size".to_string(),
        ciborium::Value::Integer(4.into()), // f32 = 4 bytes
    );
    let desc = DataObjectDescriptor {
        filter: "shuffle".to_string(),
        compression: "zstd".to_string(),
        params,
        ..make_descriptor(vec![2048], Dtype::Float32)
    };
    let values: Vec<f32> = (0..2048).map(|i| (i as f32 * 0.01).cos()).collect();
    let payload = f32_payload(&values);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let raw_vec: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(raw_vec, payload, "shuffle+zstd-pure round-trip mismatch");
}

// ═══════════════════════════════════════════════════════════════════════════════
// 4. ZERO-COPY TYPED ARRAY VIEWS
// ═══════════════════════════════════════════════════════════════════════════════

#[wasm_bindgen_test]
fn zero_copy_f32_view_values_correct() {
    let desc = make_descriptor(vec![4], Dtype::Float32);
    let values = [1.0f32, 2.0, 3.0, 4.0];
    let payload = f32_payload(&values);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let view = decoded.object_data_f32(0).unwrap();

    assert_eq!(view.length(), 4);
    assert_eq!(view.get_index(0), 1.0);
    assert_eq!(view.get_index(1), 2.0);
    assert_eq!(view.get_index(2), 3.0);
    assert_eq!(view.get_index(3), 4.0);
}

#[wasm_bindgen_test]
fn zero_copy_f64_view_values_correct() {
    let desc = make_descriptor(vec![3], Dtype::Float64);
    // Arbitrary test values — not named mathematical constants
    // (clippy::approx_constant).
    let values = [3.5f64, 2.2, 1.4];
    let payload = f64_payload(&values);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let view = decoded.object_data_f64(0).unwrap();

    assert_eq!(view.length(), 3);
    assert_eq!(view.get_index(0), 3.5);
    assert_eq!(view.get_index(1), 2.2);
    assert_eq!(view.get_index(2), 1.4);
}

#[wasm_bindgen_test]
fn zero_copy_i32_view_values_correct() {
    let desc = make_descriptor(vec![4], Dtype::Int32);
    let values = [-100i32, 0, 42, i32::MAX];
    let payload: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let view = decoded.object_data_i32(0).unwrap();

    assert_eq!(view.length(), 4);
    assert_eq!(view.get_index(0), -100);
    assert_eq!(view.get_index(1), 0);
    assert_eq!(view.get_index(2), 42);
    assert_eq!(view.get_index(3), i32::MAX);
}

#[wasm_bindgen_test]
fn safe_copy_f32_survives_independently() {
    let desc = make_descriptor(vec![2], Dtype::Float32);
    let payload = f32_payload(&[42.0, 99.0]);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let copy = decoded.object_data_copy_f32(0).unwrap();

    assert_eq!(copy.length(), 2);
    assert_eq!(copy.get_index(0), 42.0);
    assert_eq!(copy.get_index(1), 99.0);
}

#[wasm_bindgen_test]
fn typed_array_wrong_alignment_returns_error() {
    let desc = make_descriptor(vec![3], Dtype::Uint8);
    let payload = vec![1u8, 2, 3]; // 3 bytes — not a multiple of 4 for f32
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    // f32 view should fail — 3 bytes not divisible by 4
    assert!(decoded.object_data_f32(0).is_err());
    // f64 view should also fail — 3 not divisible by 8
    assert!(decoded.object_data_f64(0).is_err());
    // i32 view should also fail — 3 not divisible by 4
    assert!(decoded.object_data_i32(0).is_err());
    // u8 view should work
    assert!(decoded.object_data_u8(0).is_ok());
}

#[wasm_bindgen_test]
fn f32_view_on_5_byte_payload_errors() {
    let desc = make_descriptor(vec![5], Dtype::Uint8);
    let payload = vec![0u8; 5];
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    assert!(decoded.object_data_f32(0).is_err());
}

#[wasm_bindgen_test]
fn f64_view_on_4_byte_payload_errors() {
    // 4 bytes is a valid f32 but not f64
    let desc = make_descriptor(vec![1], Dtype::Float32);
    let payload = f32_payload(&[1.0]);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    assert!(decoded.object_data_f64(0).is_err());
    assert!(decoded.object_data_f32(0).is_ok());
}

#[wasm_bindgen_test]
fn safe_copy_f32_on_misaligned_errors() {
    let desc = make_descriptor(vec![3], Dtype::Uint8);
    let payload = vec![1u8, 2, 3];
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    assert!(decoded.object_data_copy_f32(0).is_err());
}

// ═══════════════════════════════════════════════════════════════════════════════
// 5. DECODE METADATA ONLY
// ═══════════════════════════════════════════════════════════════════════════════

#[wasm_bindgen_test]
fn decode_metadata_only() {
    let mut extra = BTreeMap::new();
    extra.insert(
        "source".to_string(),
        ciborium::Value::Text("test".to_string()),
    );
    let meta = GlobalMetadata {
        extra,
        ..Default::default()
    };
    let desc = make_descriptor(vec![100], Dtype::Float32);
    let payload = vec![0u8; 400];
    let msg = encode_native(&meta, &[(&desc, &payload)]);

    let meta_js = tensogram_wasm::decode_metadata(&msg).unwrap();
    assert!(
        meta_js.is_object(),
        "decode_metadata should return an object"
    );

    let version = js_sys::Reflect::get(&meta_js, &"version".into()).unwrap();
    assert_eq!(version.as_f64().unwrap(), 3.0, "v3 wire format");
}

#[wasm_bindgen_test]
fn decode_metadata_does_not_require_large_payload() {
    // Verify metadata-only path works regardless of payload size
    let desc = make_descriptor(vec![100000], Dtype::Float32);
    let payload = vec![0u8; 400000]; // 400KB payload
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    // decode_metadata should succeed without decoding the 400KB payload
    let meta_js = tensogram_wasm::decode_metadata(&msg).unwrap();
    assert!(meta_js.is_object());
}

// ═══════════════════════════════════════════════════════════════════════════════
// 6. DECODE SINGLE OBJECT BY INDEX
// ═══════════════════════════════════════════════════════════════════════════════

#[wasm_bindgen_test]
fn decode_object_by_index() {
    let desc0 = make_descriptor(vec![2], Dtype::Float32);
    let desc1 = make_descriptor(vec![3], Dtype::Float32);
    let payload0 = f32_payload(&[1.0, 2.0]);
    let payload1 = f32_payload(&[10.0, 20.0, 30.0]);
    let msg = encode_native_no_hash(
        &default_metadata(),
        &[(&desc0, &payload0), (&desc1, &payload1)],
    );

    // Decode only object 1
    let decoded = tensogram_wasm::decode_object(&msg, 1, None, None, None).unwrap();
    assert_eq!(decoded.object_count(), 1);
    assert_eq!(decoded.object_byte_length(0).unwrap(), 12);
}

#[wasm_bindgen_test]
fn decode_object_first_index() {
    let desc0 = make_descriptor(vec![2], Dtype::Float32);
    let desc1 = make_descriptor(vec![3], Dtype::Float64);
    let payload0 = f32_payload(&[1.0, 2.0]);
    let payload1 = f64_payload(&[10.0, 20.0, 30.0]);
    let msg = encode_native_no_hash(
        &default_metadata(),
        &[(&desc0, &payload0), (&desc1, &payload1)],
    );

    // Decode object 0
    let decoded = tensogram_wasm::decode_object(&msg, 0, None, None, None).unwrap();
    assert_eq!(decoded.object_count(), 1);
    assert_eq!(decoded.object_byte_length(0).unwrap(), 8);
    let raw: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(raw, payload0);
}

#[wasm_bindgen_test]
fn decode_object_out_of_range_returns_error() {
    let desc = make_descriptor(vec![2], Dtype::Float32);
    let payload = vec![0u8; 8];
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let result = tensogram_wasm::decode_object(&msg, 99, None, None, None);
    assert!(result.is_err());
}

#[wasm_bindgen_test]
fn decode_object_with_hash_verification() {
    let desc = make_descriptor(vec![4], Dtype::Float32);
    let payload = f32_payload(&[1.0, 2.0, 3.0, 4.0]);
    let msg = encode_native(&default_metadata(), &[(&desc, &payload)]);

    // verify_hash is the fourth positional arg on decode_object.
    let decoded = tensogram_wasm::decode_object(&msg, 0, None, Some(true), None).unwrap();
    assert_eq!(decoded.object_count(), 1);
    let raw: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(raw, payload);
}

// ═══════════════════════════════════════════════════════════════════════════════
// 7. SCAN MULTI-MESSAGE BUFFER
// ═══════════════════════════════════════════════════════════════════════════════

#[wasm_bindgen_test]
fn scan_multi_message() {
    let desc = make_descriptor(vec![2], Dtype::Float32);
    let payload1 = f32_payload(&[1.0, 2.0]);
    let payload2 = f32_payload(&[3.0, 4.0]);
    let msg1 = encode_native_no_hash(&default_metadata(), &[(&desc, &payload1)]);
    let msg2 = encode_native_no_hash(&default_metadata(), &[(&desc, &payload2)]);

    let mut multi = msg1.clone();
    multi.extend_from_slice(&msg2);

    let result = tensogram_wasm::scan(&multi).unwrap();
    let arr = js_sys::Array::from(&result);
    assert_eq!(arr.length(), 2);
}

#[wasm_bindgen_test]
fn scan_empty_buffer() {
    let result = tensogram_wasm::scan(&[]).unwrap();
    let arr = js_sys::Array::from(&result);
    assert_eq!(arr.length(), 0);
}

#[wasm_bindgen_test]
fn scan_single_message() {
    let desc = make_descriptor(vec![1], Dtype::Uint8);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &[42u8])]);

    let result = tensogram_wasm::scan(&msg).unwrap();
    let arr = js_sys::Array::from(&result);
    assert_eq!(arr.length(), 1);
}

#[wasm_bindgen_test]
fn scan_three_messages() {
    let desc = make_descriptor(vec![1], Dtype::Uint8);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &[1u8])]);

    let mut multi = msg.clone();
    multi.extend_from_slice(&msg);
    multi.extend_from_slice(&msg);

    let result = tensogram_wasm::scan(&multi).unwrap();
    let arr = js_sys::Array::from(&result);
    assert_eq!(arr.length(), 3);
}

#[wasm_bindgen_test]
fn scan_garbage_prefix_skipped() {
    let desc = make_descriptor(vec![1], Dtype::Uint8);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &[1u8])]);

    // Prepend garbage bytes — scanner should skip them
    let mut data = vec![0xFF; 100];
    data.extend_from_slice(&msg);

    let result = tensogram_wasm::scan(&data).unwrap();
    let arr = js_sys::Array::from(&result);
    assert_eq!(
        arr.length(),
        1,
        "scanner should find the message after garbage"
    );
}

// ═══════════════════════════════════════════════════════════════════════════════
// 8. ERROR HANDLING
// ═══════════════════════════════════════════════════════════════════════════════

#[wasm_bindgen_test]
fn decode_corrupt_data_returns_error() {
    let result = tensogram_wasm::decode(b"this is not a tgm file", None, None, None);
    assert!(result.is_err());
}

#[wasm_bindgen_test]
fn decode_truncated_message_returns_error() {
    let desc = make_descriptor(vec![4], Dtype::Float32);
    let payload = vec![0u8; 16];
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let truncated = &msg[..msg.len() / 2];
    let result = tensogram_wasm::decode(truncated, None, None, None);
    assert!(result.is_err());
}

#[wasm_bindgen_test]
fn decode_empty_buffer_returns_error() {
    let result = tensogram_wasm::decode(&[], None, None, None);
    assert!(result.is_err());
}

#[wasm_bindgen_test]
fn decode_single_byte_returns_error() {
    let result = tensogram_wasm::decode(&[0x42], None, None, None);
    assert!(result.is_err());
}

#[wasm_bindgen_test]
fn decode_just_preamble_magic_returns_error() {
    // TENSOGRM = [0x54, 0x45, 0x4E, 0x53, 0x4F, 0x47, 0x52, 0x4D]
    let result = tensogram_wasm::decode(b"TENSOGRM", None, None, None);
    assert!(result.is_err());
}

#[wasm_bindgen_test]
fn decode_metadata_corrupt_returns_error() {
    let result = tensogram_wasm::decode_metadata(b"this is not a tgm file");
    assert!(result.is_err());
}

#[wasm_bindgen_test]
fn decode_metadata_empty_returns_error() {
    let result = tensogram_wasm::decode_metadata(&[]);
    assert!(result.is_err());
}

/// The reason `result` failed with.
fn refusal<T>(result: Result<T, wasm_bindgen::JsValue>) -> String {
    let error = result.err().expect("decoded");
    js_sys::Error::from(error).to_string().into()
}

#[wasm_bindgen_test]
fn lz4_size_prefix_above_the_descriptor_returns_error() {
    let desc = DataObjectDescriptor {
        compression: "lz4".to_string(),
        ..make_descriptor(vec![1024], Dtype::Float32)
    };
    let payload = f32_payload(&[1.5; 1024]);
    let mut msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);
    let at = {
        let message = tensogram::framing::decode_message(&msg).unwrap();
        message.objects[0].1.as_ptr() as usize - msg.as_ptr() as usize
    };
    // Far more than the descriptor says; reserving the largest value the
    // prefix can hold would end the module, not return.
    msg[at..at + 4].copy_from_slice(&(32_u32 << 20).to_le_bytes());

    let reason = refusal(tensogram_wasm::decode(&msg, None, None, None));
    assert!(reason.contains("decoded size mismatch"), "{reason}");
}

/// A damaged shape, on a payload that records no size of its own.
#[wasm_bindgen_test]
fn payload_of_another_size_returns_error() {
    for compression in ["lz4", "zstd", "rle", "roaring"] {
        let bits = matches!(compression, "rle" | "roaring");
        let dtype = if bits { Dtype::Bitmask } else { Dtype::Float32 };
        let desc = DataObjectDescriptor {
            compression: compression.to_string(),
            ..make_descriptor(vec![1024], dtype)
        };
        let payload = vec![0x5A; if bits { 128 } else { 4096 }];
        let mut msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);
        // The CBOR of `shape: [1024]`, the last one being the descriptor's.
        let entry = b"\x65shape\x81\x19\x04\x00";
        let at = msg
            .windows(entry.len())
            .rposition(|window| window == entry)
            .expect("a shape entry");
        for shape in [512u16, 2048] {
            msg[at + entry.len() - 2..at + entry.len()].copy_from_slice(&shape.to_be_bytes());
            let reason = refusal(tensogram_wasm::decode(&msg, None, None, None));
            assert!(
                reason.contains("decoded size mismatch"),
                "{compression}, {shape}: {reason}"
            );
        }
    }
}

#[wasm_bindgen_test]
fn object_index_out_of_bounds_returns_error() {
    let desc = make_descriptor(vec![2], Dtype::Float32);
    let payload = vec![0u8; 8];
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    assert!(decoded.object_data_f32(99).is_err());
    assert!(decoded.object_descriptor(99).is_err());
    assert!(decoded.object_byte_length(99).is_err());
}

#[wasm_bindgen_test]
fn object_data_u8_oob_returns_error() {
    let desc = make_descriptor(vec![2], Dtype::Float32);
    let payload = vec![0u8; 8];
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    assert!(decoded.object_data_u8(1).is_err());
}

#[wasm_bindgen_test]
fn decode_object_corrupt_returns_error() {
    let result = tensogram_wasm::decode_object(b"garbage data", 0, None, None, None);
    assert!(result.is_err());
}

// ═══════════════════════════════════════════════════════════════════════════════
// 9. STREAMING DECODER — basic operations
// ═══════════════════════════════════════════════════════════════════════════════

#[wasm_bindgen_test]
fn streaming_single_message() {
    let desc = make_descriptor(vec![4], Dtype::Float32);
    let payload = f32_payload(&[1.0, 2.0, 3.0, 4.0]);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let mut decoder = tensogram_wasm::StreamingDecoder::new();
    decoder.feed(&msg).unwrap();

    assert!(decoder.has_metadata());
    assert_eq!(decoder.pending_count(), 1);

    let frame = decoder.next_frame().unwrap();
    assert_eq!(frame.byte_length(), 16);
    assert!(decoder.next_frame().is_none());
}

#[wasm_bindgen_test]
fn streaming_chunked_feed() {
    let desc = make_descriptor(vec![4], Dtype::Float32);
    let payload = f32_payload(&[1.0, 2.0, 3.0, 4.0]);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let mut decoder = tensogram_wasm::StreamingDecoder::new();

    // Feed in small chunks
    let chunk_size = 16;
    for chunk in msg.chunks(chunk_size) {
        decoder.feed(chunk).unwrap();
    }

    assert_eq!(decoder.pending_count(), 1);
    let frame = decoder.next_frame().unwrap();
    assert_eq!(frame.byte_length(), 16);
}

#[wasm_bindgen_test]
fn streaming_byte_by_byte_feed() {
    // Extreme case: feed one byte at a time
    let desc = make_descriptor(vec![2], Dtype::Float32);
    let payload = f32_payload(&[1.0, 2.0]);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let mut decoder = tensogram_wasm::StreamingDecoder::new();

    for &byte in &msg {
        decoder.feed(&[byte]).unwrap();
    }

    assert_eq!(decoder.pending_count(), 1);
    let frame = decoder.next_frame().unwrap();
    assert_eq!(frame.byte_length(), 8);
}

#[wasm_bindgen_test]
fn streaming_multi_message() {
    let desc = make_descriptor(vec![2], Dtype::Float32);
    let payload1 = f32_payload(&[1.0, 2.0]);
    let payload2 = f32_payload(&[3.0, 4.0]);
    let msg1 = encode_native_no_hash(&default_metadata(), &[(&desc, &payload1)]);
    let msg2 = encode_native_no_hash(&default_metadata(), &[(&desc, &payload2)]);

    let mut multi = msg1;
    multi.extend_from_slice(&msg2);

    let mut decoder = tensogram_wasm::StreamingDecoder::new();
    decoder.feed(&multi).unwrap();

    assert_eq!(decoder.pending_count(), 2);

    let frame1 = decoder.next_frame().unwrap();
    assert_eq!(frame1.byte_length(), 8);

    let frame2 = decoder.next_frame().unwrap();
    assert_eq!(frame2.byte_length(), 8);

    assert!(decoder.next_frame().is_none());
}

#[wasm_bindgen_test]
fn streaming_multi_object_message() {
    let desc0 = make_descriptor(vec![2], Dtype::Float32);
    let desc1 = make_descriptor(vec![3], Dtype::Uint8);
    let payload0 = vec![0u8; 8];
    let payload1 = vec![0u8; 3];
    let msg = encode_native_no_hash(
        &default_metadata(),
        &[(&desc0, &payload0), (&desc1, &payload1)],
    );

    let mut decoder = tensogram_wasm::StreamingDecoder::new();
    decoder.feed(&msg).unwrap();

    assert_eq!(decoder.pending_count(), 2);

    let f0 = decoder.next_frame().unwrap();
    assert_eq!(f0.byte_length(), 8);

    let f1 = decoder.next_frame().unwrap();
    assert_eq!(f1.byte_length(), 3);
}

#[wasm_bindgen_test]
fn streaming_incomplete_message_no_output() {
    let desc = make_descriptor(vec![4], Dtype::Float32);
    let payload = vec![0u8; 16];
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let mut decoder = tensogram_wasm::StreamingDecoder::new();
    // Feed only half the message
    decoder.feed(&msg[..msg.len() / 2]).unwrap();

    assert_eq!(decoder.pending_count(), 0);
    assert!(decoder.next_frame().is_none());
    assert!(!decoder.has_metadata());

    // Feed the rest
    decoder.feed(&msg[msg.len() / 2..]).unwrap();
    assert_eq!(decoder.pending_count(), 1);
    assert!(decoder.has_metadata());
}

#[wasm_bindgen_test]
fn streaming_reset_clears_state() {
    let desc = make_descriptor(vec![2], Dtype::Float32);
    let payload = vec![0u8; 8];
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let mut decoder = tensogram_wasm::StreamingDecoder::new();
    decoder.feed(&msg).unwrap();
    assert_eq!(decoder.pending_count(), 1);

    decoder.reset();
    assert_eq!(decoder.pending_count(), 0);
    assert!(!decoder.has_metadata());
    assert_eq!(decoder.buffered_bytes(), 0);
}

#[wasm_bindgen_test]
fn streaming_reset_then_reuse() {
    let desc = make_descriptor(vec![2], Dtype::Float32);
    let payload1 = f32_payload(&[1.0, 2.0]);
    let payload2 = f32_payload(&[3.0, 4.0]);
    let msg1 = encode_native_no_hash(&default_metadata(), &[(&desc, &payload1)]);
    let msg2 = encode_native_no_hash(&default_metadata(), &[(&desc, &payload2)]);

    let mut decoder = tensogram_wasm::StreamingDecoder::new();

    // First use
    decoder.feed(&msg1).unwrap();
    assert_eq!(decoder.pending_count(), 1);
    let _ = decoder.next_frame();

    // Reset and reuse
    decoder.reset();
    decoder.feed(&msg2).unwrap();
    assert_eq!(decoder.pending_count(), 1);

    let frame = decoder.next_frame().unwrap();
    assert_eq!(frame.byte_length(), 8);
}

#[wasm_bindgen_test]
fn streaming_empty_feed_is_noop() {
    let mut decoder = tensogram_wasm::StreamingDecoder::new();
    decoder.feed(&[]).unwrap();
    assert_eq!(decoder.pending_count(), 0);
    assert!(!decoder.has_metadata());
    assert_eq!(decoder.buffered_bytes(), 0);
}

#[wasm_bindgen_test]
fn streaming_garbage_feed_produces_no_frames() {
    let mut decoder = tensogram_wasm::StreamingDecoder::new();
    decoder
        .feed(b"this is not tensogram data at all and is quite long")
        .unwrap();
    assert_eq!(decoder.pending_count(), 0);
}

#[wasm_bindgen_test]
fn streaming_with_lz4_compressed_message() {
    let desc = DataObjectDescriptor {
        compression: "lz4".to_string(),
        ..make_descriptor(vec![1024], Dtype::Float32)
    };
    let values: Vec<f32> = (0..1024).map(|i| i as f32).collect();
    let payload = f32_payload(&values);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let mut decoder = tensogram_wasm::StreamingDecoder::new();
    decoder.feed(&msg).unwrap();

    assert_eq!(decoder.pending_count(), 1);
    let frame = decoder.next_frame().unwrap();
    assert_eq!(frame.byte_length(), 4096); // 1024 * 4 decoded
}

#[wasm_bindgen_test]
fn streaming_metadata_accessor() {
    let mut extra = BTreeMap::new();
    extra.insert(
        "source".to_string(),
        ciborium::Value::Text("stream-test".to_string()),
    );
    let meta = GlobalMetadata {
        extra,
        ..Default::default()
    };
    let desc = make_descriptor(vec![1], Dtype::Uint8);
    let msg = encode_native_no_hash(&meta, &[(&desc, &[42u8])]);

    let mut decoder = tensogram_wasm::StreamingDecoder::new();

    // Before feeding: metadata is null
    let meta_before = decoder.metadata().unwrap();
    assert!(meta_before.is_null());

    // After feeding:
    decoder.feed(&msg).unwrap();
    let meta_after = decoder.metadata().unwrap();
    assert!(meta_after.is_object());
}

// ═══════════════════════════════════════════════════════════════════════════════
// 10. EDGE CASES
// ═══════════════════════════════════════════════════════════════════════════════

#[wasm_bindgen_test]
fn decode_zero_element_tensor() {
    let desc = make_descriptor(vec![0], Dtype::Float32);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &[])]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    assert_eq!(decoded.object_count(), 1);
    assert_eq!(decoded.object_byte_length(0).unwrap(), 0);
}

#[wasm_bindgen_test]
fn decode_scalar_tensor() {
    let desc = DataObjectDescriptor {
        obj_type: "ntensor".to_string(),
        ndim: 0,
        shape: vec![],
        strides: vec![],
        dtype: Dtype::Float64,
        byte_order: ByteOrder::Big,
        encoding: "none".to_string(),
        filter: "none".to_string(),
        compression: "none".to_string(),
        params: BTreeMap::new(),
        masks: None,
    };
    let payload = 42.0f64.to_le_bytes().to_vec();
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    assert_eq!(decoded.object_count(), 1);
    assert_eq!(decoded.object_byte_length(0).unwrap(), 8);
}

#[wasm_bindgen_test]
fn decode_single_element_tensor() {
    let desc = make_descriptor(vec![1], Dtype::Float32);
    let payload = f32_payload(&[99.5]);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    assert_eq!(decoded.object_count(), 1);
    assert_eq!(decoded.object_byte_length(0).unwrap(), 4);
    let raw: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(raw, payload);
}

#[wasm_bindgen_test]
fn decode_preserves_metadata_version() {
    let meta = GlobalMetadata {
        ..Default::default()
    };
    let desc = make_descriptor(vec![1], Dtype::Uint8);
    let msg = encode_native_no_hash(&meta, &[(&desc, &[0u8])]);

    let meta_js = tensogram_wasm::decode_metadata(&msg).unwrap();
    let version = js_sys::Reflect::get(&meta_js, &"version".into()).unwrap();
    assert_eq!(version.as_f64().unwrap(), 3.0, "v3 wire format");
}

#[wasm_bindgen_test]
fn decode_large_metadata_survives() {
    let mut extra = BTreeMap::new();
    for i in 0..50 {
        extra.insert(
            format!("key_{i:03}"),
            ciborium::Value::Text(format!("value_{i}")),
        );
    }
    let meta = GlobalMetadata {
        extra,
        ..Default::default()
    };
    let desc = make_descriptor(vec![1], Dtype::Uint8);
    let msg = encode_native_no_hash(&meta, &[(&desc, &[0u8])]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let meta_js = decoded.metadata().unwrap();
    assert!(meta_js.is_object(), "large metadata should be an object");

    let extra_js = js_sys::Reflect::get(&meta_js, &"_extra_".into()).unwrap();
    assert!(extra_js.is_object(), "extra should be an object");
}

#[wasm_bindgen_test]
fn decode_unicode_metadata_keys() {
    let mut extra = BTreeMap::new();
    extra.insert(
        "日本語キー".to_string(),
        ciborium::Value::Text("値".to_string()),
    );
    extra.insert(
        "emoji_🌍".to_string(),
        ciborium::Value::Text("earth".to_string()),
    );
    let meta = GlobalMetadata {
        extra,
        ..Default::default()
    };
    let desc = make_descriptor(vec![1], Dtype::Uint8);
    let msg = encode_native_no_hash(&meta, &[(&desc, &[0u8])]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let meta_js = decoded.metadata().unwrap();
    assert!(meta_js.is_object());
}

#[wasm_bindgen_test]
fn decode_many_objects() {
    // 20 objects in a single message — stress test object count
    let desc = make_descriptor(vec![1], Dtype::Uint8);
    let pairs: Vec<(&DataObjectDescriptor, &[u8])> =
        (0..20).map(|_| (&desc, [0u8].as_slice())).collect();
    let msg = encode_native_no_hash(&default_metadata(), &pairs);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    assert_eq!(decoded.object_count(), 20);

    // Verify every object is accessible
    for i in 0..20 {
        assert_eq!(decoded.object_byte_length(i).unwrap(), 1);
    }
}

#[wasm_bindgen_test]
fn decode_mixed_dtype_objects() {
    // Message with one object of each commonly-used dtype
    let desc_f32 = make_descriptor(vec![2], Dtype::Float32);
    let desc_f64 = make_descriptor(vec![2], Dtype::Float64);
    let desc_i32 = make_descriptor(vec![2], Dtype::Int32);
    let desc_u8 = make_descriptor(vec![4], Dtype::Uint8);

    let p_f32 = f32_payload(&[1.0, 2.0]);
    let p_f64 = f64_payload(&[3.0, 4.0]);
    let p_i32 = i32_payload(&[-1, 42]);
    let p_u8 = vec![10u8, 20, 30, 40];

    let msg = encode_native_no_hash(
        &default_metadata(),
        &[
            (&desc_f32, &p_f32),
            (&desc_f64, &p_f64),
            (&desc_i32, &p_i32),
            (&desc_u8, &p_u8),
        ],
    );

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    assert_eq!(decoded.object_count(), 4);
    assert_eq!(decoded.object_byte_length(0).unwrap(), 8); // 2*f32
    assert_eq!(decoded.object_byte_length(1).unwrap(), 16); // 2*f64
    assert_eq!(decoded.object_byte_length(2).unwrap(), 8); // 2*i32
    assert_eq!(decoded.object_byte_length(3).unwrap(), 4); // 4*u8
}

#[wasm_bindgen_test]
fn decode_high_dimensional_tensor() {
    // 5D tensor: 2x2x2x2x2 = 32 elements
    let desc = make_descriptor(vec![2, 2, 2, 2, 2], Dtype::Float32);
    let values: Vec<f32> = (0..32).map(|i| i as f32).collect();
    let payload = f32_payload(&values);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    assert_eq!(decoded.object_count(), 1);
    assert_eq!(decoded.object_byte_length(0).unwrap(), 128); // 32 * 4
}

// ═══════════════════════════════════════════════════════════════════════════════
// 11. API STABILITY — verify the shape of returned JS values
// ═══════════════════════════════════════════════════════════════════════════════

#[wasm_bindgen_test]
fn api_metadata_returns_object() {
    let desc = make_descriptor(vec![2], Dtype::Float32);
    let payload = vec![0u8; 8];
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let meta = decoded.metadata().unwrap();

    assert!(meta.is_object());
    assert!(!meta.is_null());
    assert!(!meta.is_undefined());
}

#[wasm_bindgen_test]
fn api_descriptor_returns_object_with_expected_keys() {
    let desc = make_descriptor(vec![4, 3], Dtype::Float32);
    let payload = vec![0u8; 48]; // 4*3*4
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let desc_js = decoded.object_descriptor(0).unwrap();

    assert!(
        !desc_js.is_null() && !desc_js.is_undefined(),
        "descriptor must not be null/undefined"
    );

    // serde-wasm-bindgen may serialize as Map or plain Object
    let keys = if desc_js.is_instance_of::<js_sys::Map>() {
        let map: &js_sys::Map = desc_js.unchecked_ref();
        assert!(map.size() > 0, "Map descriptor should have entries");
        let ndim_val = map.get(&"ndim".into());
        assert!(!ndim_val.is_undefined(), "Map should have 'ndim' key");
        let encoding_val = map.get(&"encoding".into());
        assert!(
            !encoding_val.is_undefined(),
            "Map should have 'encoding' key"
        );
        map.size()
    } else {
        let obj: js_sys::Object = desc_js.unchecked_into();
        let keys = js_sys::Object::keys(&obj);
        assert!(keys.length() > 0, "Object descriptor should have keys");
        keys.length()
    };
    assert!(
        keys >= 5,
        "descriptor should have at least 5 fields, got {keys}"
    );
}

#[wasm_bindgen_test]
fn api_object_count_is_stable() {
    let desc = make_descriptor(vec![1], Dtype::Uint8);
    let msg = encode_native_no_hash(
        &default_metadata(),
        &[(&desc, &[1u8]), (&desc, &[2u8]), (&desc, &[3u8])],
    );

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    // Calling object_count() multiple times should return the same value
    assert_eq!(decoded.object_count(), 3);
    assert_eq!(decoded.object_count(), 3);
}

#[wasm_bindgen_test]
fn api_typed_array_length_matches_byte_length() {
    let desc = make_descriptor(vec![8], Dtype::Float32);
    let payload = vec![0u8; 32]; // 8 * 4
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();

    let byte_len = decoded.object_byte_length(0).unwrap();
    let f32_view = decoded.object_data_f32(0).unwrap();
    let u8_view = decoded.object_data_u8(0).unwrap();

    assert_eq!(byte_len, 32);
    assert_eq!(f32_view.length(), 8); // 32 bytes / 4 bytes per f32
    assert_eq!(u8_view.length(), 32); // raw bytes
}

#[wasm_bindgen_test]
fn api_metadata_version_field_accessible() {
    let desc = make_descriptor(vec![1], Dtype::Uint8);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &[0u8])]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let meta = decoded.metadata().unwrap();

    // Version should be accessible as a number
    let version = js_sys::Reflect::get(&meta, &"version".into()).unwrap();
    assert!(version.is_truthy());
    assert_eq!(version.as_f64().unwrap(), 3.0);
}

// ═══════════════════════════════════════════════════════════════════════════════
// 12. STREAMING FRAME DATA CORRECTNESS
// ═══════════════════════════════════════════════════════════════════════════════

#[wasm_bindgen_test]
fn streaming_frame_data_matches_direct_decode() {
    let desc = make_descriptor(vec![4], Dtype::Float32);
    let values = [1.0f32, 2.0, 3.0, 4.0];
    let payload = f32_payload(&values);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    // Direct decode
    let direct = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let direct_bytes: Vec<u8> = direct.object_data_u8(0).unwrap().to_vec();

    // Streaming decode
    let mut decoder = tensogram_wasm::StreamingDecoder::new();
    decoder.feed(&msg).unwrap();
    let frame = decoder.next_frame().unwrap();
    let stream_bytes: Vec<u8> = frame.data_u8().unwrap().to_vec();

    assert_eq!(
        direct_bytes, stream_bytes,
        "streaming frame data must match direct decode"
    );
}

#[wasm_bindgen_test]
fn streaming_frame_descriptor_matches_direct() {
    let desc = make_descriptor(vec![4, 3], Dtype::Float64);
    let payload = vec![0u8; 96]; // 4*3*8
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let direct = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let direct_desc: String = js_sys::JSON::stringify(&direct.object_descriptor(0).unwrap())
        .unwrap()
        .into();

    let mut decoder = tensogram_wasm::StreamingDecoder::new();
    decoder.feed(&msg).unwrap();
    let frame = decoder.next_frame().unwrap();
    let stream_desc: String = js_sys::JSON::stringify(&frame.descriptor().unwrap())
        .unwrap()
        .into();

    assert_eq!(
        direct_desc, stream_desc,
        "streaming descriptor must match direct decode"
    );
}

#[wasm_bindgen_test]
fn streaming_frame_typed_views_correct() {
    // Verify f32 typed view values from streaming match expected
    let desc = make_descriptor(vec![3], Dtype::Float32);
    let values = [10.0f32, 20.0, 30.0];
    let payload = f32_payload(&values);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let mut decoder = tensogram_wasm::StreamingDecoder::new();
    decoder.feed(&msg).unwrap();
    let frame = decoder.next_frame().unwrap();

    let f32_view = frame.data_f32().unwrap();
    assert_eq!(f32_view.length(), 3);
    assert_eq!(f32_view.get_index(0), 10.0);
    assert_eq!(f32_view.get_index(1), 20.0);
    assert_eq!(f32_view.get_index(2), 30.0);
}

#[wasm_bindgen_test]
fn streaming_frame_base_entry_available() {
    let mut mars = BTreeMap::new();
    mars.insert("class".to_string(), ciborium::Value::Text("od".to_string()));
    let mut base_entry = BTreeMap::new();
    base_entry.insert(
        "mars".to_string(),
        ciborium::Value::Map(
            mars.into_iter()
                .map(|(k, v)| (ciborium::Value::Text(k), v))
                .collect(),
        ),
    );
    let meta = GlobalMetadata {
        base: vec![base_entry],
        ..Default::default()
    };
    let desc = make_descriptor(vec![1], Dtype::Uint8);
    let msg = encode_native_no_hash(&meta, &[(&desc, &[42u8])]);

    let mut decoder = tensogram_wasm::StreamingDecoder::new();
    decoder.feed(&msg).unwrap();
    let frame = decoder.next_frame().unwrap();

    // base_entry should be available and be an object (not null)
    let base = frame.base_entry().unwrap();
    assert!(base.is_object(), "base_entry should be an object");
    assert!(!base.is_null(), "base_entry should not be null");
}

#[wasm_bindgen_test]
fn streaming_multi_object_base_entries() {
    let mut base0 = BTreeMap::new();
    base0.insert(
        "name".to_string(),
        ciborium::Value::Text("temperature".to_string()),
    );
    let mut base1 = BTreeMap::new();
    base1.insert(
        "name".to_string(),
        ciborium::Value::Text("pressure".to_string()),
    );

    let meta = GlobalMetadata {
        base: vec![base0, base1],
        ..Default::default()
    };

    let desc0 = make_descriptor(vec![2], Dtype::Float32);
    let desc1 = make_descriptor(vec![3], Dtype::Float32);
    let p0 = f32_payload(&[1.0, 2.0]);
    let p1 = f32_payload(&[3.0, 4.0, 5.0]);

    let msg = encode_native_no_hash(&meta, &[(&desc0, &p0), (&desc1, &p1)]);

    let mut decoder = tensogram_wasm::StreamingDecoder::new();
    decoder.feed(&msg).unwrap();

    assert_eq!(decoder.pending_count(), 2);

    let frame0 = decoder.next_frame().unwrap();
    let frame1 = decoder.next_frame().unwrap();

    // Both frames should have base entries
    assert!(frame0.base_entry().unwrap().is_object());
    assert!(frame1.base_entry().unwrap().is_object());
}

// ═══════════════════════════════════════════════════════════════════════════════
// 13. HASH VERIFICATION EDGE CASES
// ═══════════════════════════════════════════════════════════════════════════════
//
// `decode`'s third positional argument is `verify_hash` (default
// `false`).  These tests pin the strict-input contract added with
// per-frame `HASH_PRESENT` (see `plans/WIRE_FORMAT.md` §2.5):
//   * verify_hash=false: never inspects the slot, decode succeeds.
//   * verify_hash=true on a hashed message: succeeds.
//   * verify_hash=true on an unhashed message: errors (the
//     equivalent of `MissingHashError` on the TS side).
// The full happy-path matrix lives in
// `typescript/tests/decodeVerifyHash.test.ts`; here we cover only
// the WASM-bridge boundary cases.

#[wasm_bindgen_test]
fn decode_verify_hash_false_succeeds_on_hashed_message() {
    let desc = make_descriptor(vec![4], Dtype::Float32);
    let payload = f32_payload(&[1.0, 2.0, 3.0, 4.0]);
    let msg = encode_native(&default_metadata(), &[(&desc, &payload)]);

    // verify_hash=false (third arg) is a no-op even on a hashed
    // message — the slot and per-frame flag are both ignored.
    let decoded = tensogram_wasm::decode(&msg, None, Some(false), None).unwrap();
    assert_eq!(decoded.object_count(), 1);
}

#[wasm_bindgen_test]
fn decode_verify_hash_true_errors_on_unhashed_message() {
    let desc = make_descriptor(vec![4], Dtype::Float32);
    let payload = f32_payload(&[1.0, 2.0, 3.0, 4.0]);
    // Encoded with hashing off — every frame's HASH_PRESENT bit
    // is clear and the slot is undefined.
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    // verify_hash=true on a flag-clear frame must surface a
    // MissingHash error (TS routes this to `MissingHashError`).
    let result = tensogram_wasm::decode(&msg, None, Some(true), None);
    assert!(
        result.is_err(),
        "expected error on verify_hash=true with unhashed message"
    );
}

// ═══════════════════════════════════════════════════════════════════════════════
// 14. METADATA FIDELITY — verify rich metadata survives encode→decode
// ═══════════════════════════════════════════════════════════════════════════════

#[wasm_bindgen_test]
fn metadata_extra_survives_round_trip() {
    let mut extra = BTreeMap::new();
    extra.insert(
        "experiment".to_string(),
        ciborium::Value::Text("climate_run_42".to_string()),
    );
    extra.insert("priority".to_string(), ciborium::Value::Integer(1.into()));
    let meta = GlobalMetadata {
        extra,
        ..Default::default()
    };
    let desc = make_descriptor(vec![1], Dtype::Uint8);
    let msg = encode_native_no_hash(&meta, &[(&desc, &[0u8])]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let meta_js = decoded.metadata().unwrap();
    let extra_js = js_sys::Reflect::get(&meta_js, &"_extra_".into()).unwrap();
    assert!(extra_js.is_object(), "_extra_ should survive encode→decode");
}

#[wasm_bindgen_test]
fn metadata_deep_nested_mars_keys() {
    // Deeply nested MARS metadata structure
    let mut param_info = BTreeMap::new();
    param_info.insert(
        "shortName".to_string(),
        ciborium::Value::Text("2t".to_string()),
    );
    param_info.insert("units".to_string(), ciborium::Value::Text("K".to_string()));

    let mut mars = BTreeMap::new();
    mars.insert("class".to_string(), ciborium::Value::Text("od".to_string()));
    mars.insert("type".to_string(), ciborium::Value::Text("fc".to_string()));
    mars.insert(
        "stream".to_string(),
        ciborium::Value::Text("oper".to_string()),
    );
    mars.insert("step".to_string(), ciborium::Value::Integer(6.into()));
    mars.insert(
        "levtype".to_string(),
        ciborium::Value::Text("sfc".to_string()),
    );
    mars.insert(
        "param".to_string(),
        ciborium::Value::Map(
            param_info
                .into_iter()
                .map(|(k, v)| (ciborium::Value::Text(k), v))
                .collect(),
        ),
    );

    let mut base_entry = BTreeMap::new();
    base_entry.insert(
        "mars".to_string(),
        ciborium::Value::Map(
            mars.into_iter()
                .map(|(k, v)| (ciborium::Value::Text(k), v))
                .collect(),
        ),
    );

    let meta = GlobalMetadata {
        base: vec![base_entry],
        ..Default::default()
    };
    let desc = make_descriptor(vec![10], Dtype::Float32);
    let payload = f32_payload(&[0.0f32; 10]);
    let msg = encode_native_no_hash(&meta, &[(&desc, &payload)]);

    // Just verify it decodes without error — metadata fidelity
    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    assert_eq!(decoded.object_count(), 1);
    let meta_js = decoded.metadata().unwrap();
    assert!(meta_js.is_object());
}

#[wasm_bindgen_test]
fn metadata_empty_base_array() {
    // Message with zero base entries but one object
    let meta = GlobalMetadata {
        base: vec![],
        ..Default::default()
    };
    let desc = make_descriptor(vec![2], Dtype::Float32);
    let payload = f32_payload(&[1.0, 2.0]);
    let msg = encode_native_no_hash(&meta, &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    assert_eq!(decoded.object_count(), 1);
}

// ═══════════════════════════════════════════════════════════════════════════════
// 15. DETERMINISM — same input always produces identical output
// ═══════════════════════════════════════════════════════════════════════════════

#[wasm_bindgen_test]
fn encode_is_deterministic() {
    // Provenance includes a random UUID, so full message bytes differ.
    // Verify the *data payload* round-trips identically each time.
    let desc = make_descriptor(vec![4], Dtype::Float32);
    let payload = f32_payload(&[1.0, 2.0, 3.0, 4.0]);

    let msg1 = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);
    let msg2 = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded1 = tensogram_wasm::decode(&msg1, None, None, None).unwrap();
    let decoded2 = tensogram_wasm::decode(&msg2, None, None, None).unwrap();

    let d1: Vec<u8> = decoded1.object_data_u8(0).unwrap().to_vec();
    let d2: Vec<u8> = decoded2.object_data_u8(0).unwrap().to_vec();
    assert_eq!(d1, d2, "encode must produce deterministic payloads");
    assert_eq!(d1, payload, "payload must match original");
}

#[wasm_bindgen_test]
fn decode_is_deterministic() {
    let desc = make_descriptor(vec![4], Dtype::Float32);
    let payload = f32_payload(&[1.0, 2.0, 3.0, 4.0]);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded1 = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let decoded2 = tensogram_wasm::decode(&msg, None, None, None).unwrap();

    let raw1: Vec<u8> = decoded1.object_data_u8(0).unwrap().to_vec();
    let raw2: Vec<u8> = decoded2.object_data_u8(0).unwrap().to_vec();
    assert_eq!(raw1, raw2, "decode must be deterministic");
}

// ═══════════════════════════════════════════════════════════════════════════════
// 16. LARGE PAYLOAD — verify WASM handles substantial data
// ═══════════════════════════════════════════════════════════════════════════════

#[wasm_bindgen_test]
fn decode_100k_element_f32() {
    let n = 100_000;
    let desc = make_descriptor(vec![n as u64], Dtype::Float32);
    let values: Vec<f32> = (0..n).map(|i| (i as f32 * 0.001).sin()).collect();
    let payload = f32_payload(&values);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    assert_eq!(decoded.object_count(), 1);
    assert_eq!(decoded.object_byte_length(0).unwrap(), n * 4);
}

#[wasm_bindgen_test]
fn round_trip_lz4_100k_elements() {
    let n = 100_000;
    let desc = DataObjectDescriptor {
        compression: "lz4".to_string(),
        ..make_descriptor(vec![n as u64], Dtype::Float32)
    };
    let values: Vec<f32> = (0..n).map(|i| (i as f32 * 0.001).cos()).collect();
    let payload = f32_payload(&values);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let raw: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(raw, payload, "100K element lz4 round-trip mismatch");
}

// ═══════════════════════════════════════════════════════════════════════════════
// 17. DECODE → RE-ENCODE SYMMETRY
// ═══════════════════════════════════════════════════════════════════════════════

#[wasm_bindgen_test]
fn decode_then_reencode_produces_same_data() {
    let desc = make_descriptor(vec![8], Dtype::Float32);
    let values: Vec<f32> = (0..8).map(|i| i as f32 * 2.5).collect();
    let original_payload = f32_payload(&values);
    let msg1 = encode_native_no_hash(&default_metadata(), &[(&desc, &original_payload)]);

    // Decode
    let decoded = tensogram_wasm::decode(&msg1, None, None, None).unwrap();
    let decoded_payload: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();

    // Re-encode with same descriptor and metadata
    let msg2 = encode_native_no_hash(&default_metadata(), &[(&desc, &decoded_payload)]);

    // Decode again
    let decoded2 = tensogram_wasm::decode(&msg2, None, None, None).unwrap();
    let final_payload: Vec<u8> = decoded2.object_data_u8(0).unwrap().to_vec();

    assert_eq!(
        original_payload, final_payload,
        "decode→re-encode must preserve data"
    );
}

// ═══════════════════════════════════════════════════════════════════════════════
// 18. STREAMING DECODER — ADVANCED SCENARIOS
// ═══════════════════════════════════════════════════════════════════════════════

#[wasm_bindgen_test]
fn streaming_interleaved_feed_and_consume() {
    let desc = make_descriptor(vec![2], Dtype::Float32);
    let payload1 = f32_payload(&[1.0, 2.0]);
    let payload2 = f32_payload(&[3.0, 4.0]);
    let msg1 = encode_native_no_hash(&default_metadata(), &[(&desc, &payload1)]);
    let msg2 = encode_native_no_hash(&default_metadata(), &[(&desc, &payload2)]);

    let mut decoder = tensogram_wasm::StreamingDecoder::new();

    // Feed first message, consume it
    decoder.feed(&msg1).unwrap();
    assert_eq!(decoder.pending_count(), 1);
    let frame1 = decoder.next_frame().unwrap();
    assert_eq!(frame1.byte_length(), 8);
    assert_eq!(decoder.pending_count(), 0);

    // Feed second message, consume it
    decoder.feed(&msg2).unwrap();
    assert_eq!(decoder.pending_count(), 1);
    let frame2 = decoder.next_frame().unwrap();
    assert_eq!(frame2.byte_length(), 8);
    assert_eq!(decoder.pending_count(), 0);
}

#[wasm_bindgen_test]
fn streaming_five_messages_sequential() {
    let desc = make_descriptor(vec![1], Dtype::Uint8);
    let mut all_bytes = Vec::new();
    for i in 0..5u8 {
        let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &[i])]);
        all_bytes.extend_from_slice(&msg);
    }

    let mut decoder = tensogram_wasm::StreamingDecoder::new();
    decoder.feed(&all_bytes).unwrap();
    assert_eq!(decoder.pending_count(), 5);

    for _ in 0..5 {
        let frame = decoder.next_frame().unwrap();
        assert_eq!(frame.byte_length(), 1);
    }
    assert!(decoder.next_frame().is_none());
}

#[wasm_bindgen_test]
fn streaming_buffered_bytes_tracks_correctly() {
    let desc = make_descriptor(vec![4], Dtype::Float32);
    let payload = f32_payload(&[1.0, 2.0, 3.0, 4.0]);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let mut decoder = tensogram_wasm::StreamingDecoder::new();

    // Feed partial data
    let half = msg.len() / 2;
    decoder.feed(&msg[..half]).unwrap();
    assert!(decoder.buffered_bytes() > 0, "should have buffered data");

    // Feed the rest
    decoder.feed(&msg[half..]).unwrap();
    // After decoding, buffered bytes should be consumed
    // (the exact value depends on implementation, but pending count should be 1)
    assert_eq!(decoder.pending_count(), 1);
}

// ═══════════════════════════════════════════════════════════════════════════════
// 19. BYTE ORDER HANDLING
// ═══════════════════════════════════════════════════════════════════════════════

#[wasm_bindgen_test]
fn round_trip_big_endian_f32_decoded_to_native() {
    // Encode in BE — decode should auto-swap to native (LE) order.
    // Verify via Float32Array that the *values* are correct.
    let desc = make_descriptor_be(vec![4], Dtype::Float32);
    let payload: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|v| v.to_be_bytes())
        .collect();
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let view = decoded.object_data_f32(0).unwrap();
    assert_eq!(view.get_index(0), 1.0);
    assert_eq!(view.get_index(3), 4.0);
}

#[wasm_bindgen_test]
fn round_trip_little_endian_f32_bytes_identical() {
    // Encode in LE (native) — raw bytes should round-trip identically.
    let desc = make_descriptor(vec![4], Dtype::Float32);
    let payload = f32_payload(&[1.0, 2.0, 3.0, 4.0]);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let raw: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(raw, payload);
}

#[wasm_bindgen_test]
fn round_trip_big_endian_f64_decoded_to_native() {
    let desc = make_descriptor_be(vec![3], Dtype::Float64);
    let payload: Vec<u8> = [1.1f64, 2.2, 3.3]
        .iter()
        .flat_map(|v| v.to_be_bytes())
        .collect();
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let view = decoded.object_data_f64(0).unwrap();
    assert_eq!(view.get_index(0), 1.1);
    assert_eq!(view.get_index(2), 3.3);
}

#[wasm_bindgen_test]
fn round_trip_little_endian_f64_bytes_identical() {
    let desc = make_descriptor(vec![3], Dtype::Float64);
    let payload = f64_payload(&[1.1, 2.2, 3.3]);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let raw: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(raw, payload);
}

// ═══════════════════════════════════════════════════════════════════════════════
// 20. STREAMING ERROR VISIBILITY — last_error() and skipped_count()
// ═══════════════════════════════════════════════════════════════════════════════

#[wasm_bindgen_test]
fn streaming_no_error_initially() {
    let decoder = tensogram_wasm::StreamingDecoder::new();
    assert!(decoder.last_error().is_none());
    assert_eq!(decoder.skipped_count(), 0);
}

#[wasm_bindgen_test]
fn streaming_last_error_cleared_on_feed() {
    let desc = make_descriptor(vec![2], Dtype::Float32);
    let payload = f32_payload(&[1.0, 2.0]);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let mut decoder = tensogram_wasm::StreamingDecoder::new();
    decoder.feed(&msg).unwrap();
    assert!(decoder.last_error().is_none(), "no error on valid message");
}

#[wasm_bindgen_test]
fn streaming_reset_clears_error_state() {
    let mut decoder = tensogram_wasm::StreamingDecoder::new();
    decoder.feed(b"garbage that does nothing").unwrap();
    decoder.reset();
    assert!(decoder.last_error().is_none());
    assert_eq!(decoder.skipped_count(), 0);
}

// ═══════════════════════════════════════════════════════════════════════════════
// 21. STREAMING BUFFER LIMIT — prevents unbounded memory growth
// ═══════════════════════════════════════════════════════════════════════════════

#[wasm_bindgen_test]
fn streaming_buffer_limit_rejects_overflow() {
    let mut decoder = tensogram_wasm::StreamingDecoder::new();
    decoder.set_max_buffer(100); // tiny limit for testing

    // First feed: fits
    let small = vec![0u8; 50];
    assert!(decoder.feed(&small).is_ok());

    // Second feed: would exceed limit
    let more = vec![0u8; 60];
    assert!(
        decoder.feed(&more).is_err(),
        "should reject buffer overflow"
    );
}

#[wasm_bindgen_test]
fn streaming_buffer_limit_allows_within_budget() {
    let desc = make_descriptor(vec![1], Dtype::Uint8);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &[42u8])]);

    let mut decoder = tensogram_wasm::StreamingDecoder::new();
    decoder.set_max_buffer(1024 * 1024); // 1 MiB — plenty
    assert!(decoder.feed(&msg).is_ok());
    assert_eq!(decoder.pending_count(), 1);
}

#[wasm_bindgen_test]
fn streaming_buffer_reclaims_after_consume() {
    let desc = make_descriptor(vec![1], Dtype::Uint8);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &[42u8])]);
    let msg_len = msg.len();

    let mut decoder = tensogram_wasm::StreamingDecoder::new();
    // Set limit to 2× one message — room for exactly one buffered + one incoming
    decoder.set_max_buffer(msg_len * 3);

    // First message
    assert!(decoder.feed(&msg).is_ok());
    let _ = decoder.next_frame(); // consume

    // Second message — should work because decoder consumed first
    assert!(decoder.feed(&msg).is_ok());
    assert_eq!(decoder.pending_count(), 1);
}

// ═══════════════════════════════════════════════════════════════════════════════
// 22. EDGE CASES — boundary conditions and corner cases
// ═══════════════════════════════════════════════════════════════════════════════

#[wasm_bindgen_test]
fn streaming_feed_returns_ok_on_empty_chunk() {
    let mut decoder = tensogram_wasm::StreamingDecoder::new();
    assert!(decoder.feed(&[]).is_ok());
    assert_eq!(decoder.buffered_bytes(), 0);
}

#[wasm_bindgen_test]
fn decode_zero_byte_payload_all_dtypes() {
    // Shape [0] means zero elements — should work for every dtype
    for dtype in [
        Dtype::Float32,
        Dtype::Float64,
        Dtype::Int8,
        Dtype::Int16,
        Dtype::Int32,
        Dtype::Int64,
        Dtype::Uint8,
        Dtype::Uint16,
        Dtype::Uint32,
        Dtype::Uint64,
    ] {
        let desc = make_descriptor(vec![0], dtype);
        let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &[])]);
        let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
        assert_eq!(decoded.object_count(), 1);
        assert_eq!(decoded.object_byte_length(0).unwrap(), 0);
    }
}

#[wasm_bindgen_test]
fn decode_object_index_exactly_at_boundary() {
    // 3 objects, try index 2 (last valid) and index 3 (first invalid)
    let desc = make_descriptor(vec![1], Dtype::Uint8);
    let msg = encode_native_no_hash(
        &default_metadata(),
        &[(&desc, &[1u8]), (&desc, &[2u8]), (&desc, &[3u8])],
    );

    // Last valid index
    let decoded = tensogram_wasm::decode_object(&msg, 2, None, None, None).unwrap();
    assert_eq!(decoded.object_count(), 1);

    // First invalid index
    assert!(tensogram_wasm::decode_object(&msg, 3, None, None, None).is_err());
}

#[wasm_bindgen_test]
fn streaming_skipped_count_persists_across_feeds() {
    let mut decoder = tensogram_wasm::StreamingDecoder::new();

    // Feed valid message
    let desc = make_descriptor(vec![1], Dtype::Uint8);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &[42u8])]);
    decoder.feed(&msg).unwrap();
    assert_eq!(decoder.skipped_count(), 0);

    // Feed another valid message
    decoder.feed(&msg).unwrap();
    assert_eq!(decoder.skipped_count(), 0);
}

#[wasm_bindgen_test]
fn typed_view_on_zero_length_payload() {
    let desc = make_descriptor(vec![0], Dtype::Float32);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &[])]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();

    // Zero-length views should succeed (not error)
    let f32_view = decoded.object_data_f32(0).unwrap();
    assert_eq!(f32_view.length(), 0);

    let u8_view = decoded.object_data_u8(0).unwrap();
    assert_eq!(u8_view.length(), 0);
}

#[wasm_bindgen_test]
fn safe_copy_on_zero_length_payload() {
    let desc = make_descriptor(vec![0], Dtype::Float32);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &[])]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let copy = decoded.object_data_copy_f32(0).unwrap();
    assert_eq!(copy.length(), 0);
}

#[wasm_bindgen_test]
fn streaming_valid_after_garbage_in_same_feed() {
    let desc = make_descriptor(vec![1], Dtype::Uint8);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &[42u8])]);

    // Prepend garbage that doesn't look like framing
    let mut data = vec![0xDE, 0xAD, 0xBE, 0xEF];
    data.extend_from_slice(&msg);

    let mut decoder = tensogram_wasm::StreamingDecoder::new();
    decoder.feed(&data).unwrap();

    // The scanner should find the valid message after garbage
    assert!(
        decoder.pending_count() >= 1,
        "should find message after garbage"
    );
}

// ═══════════════════════════════════════════════════════════════════════════════
// 23. CODE COVERAGE — previously untested code paths
// ═══════════════════════════════════════════════════════════════════════════════

// -- encode() JS-facing API (lib.rs:92-155) ---------------------------------

// encode() is wasm_bindgen-only and requires constructing JS values.
// We can't call it directly from Rust tests but we verify the encode
// pipeline through the Rust core API used by encode_native helpers.
// The following tests exercise the branches inside encode() indirectly.

#[wasm_bindgen_test]
fn encode_no_hash_round_trips() {
    // Exercises the hash=false branch of the encode pipeline
    let desc = make_descriptor(vec![4], Dtype::Float32);
    let payload = f32_payload(&[1.0, 2.0, 3.0, 4.0]);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);
    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    assert_eq!(decoded.object_count(), 1);
}

#[wasm_bindgen_test]
fn encode_with_hash_round_trips() {
    // Exercises the hash=true branch
    let desc = make_descriptor(vec![4], Dtype::Float32);
    let payload = f32_payload(&[1.0, 2.0, 3.0, 4.0]);
    let msg = encode_native(&default_metadata(), &[(&desc, &payload)]);
    let decoded = tensogram_wasm::decode(&msg, Some(true), None, None).unwrap();
    assert_eq!(decoded.object_count(), 1);
}

// -- Streaming DecodedFrame typed views (data_f64, data_i32) ----------------

#[wasm_bindgen_test]
fn streaming_frame_f64_view() {
    let desc = make_descriptor(vec![3], Dtype::Float64);
    let values = [1.1f64, 2.2, 3.3];
    let payload = f64_payload(&values);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let mut decoder = tensogram_wasm::StreamingDecoder::new();
    decoder.feed(&msg).unwrap();
    let frame = decoder.next_frame().unwrap();

    let view = frame.data_f64().unwrap();
    assert_eq!(view.length(), 3);
    assert_eq!(view.get_index(0), 1.1);
    assert_eq!(view.get_index(2), 3.3);
}

#[wasm_bindgen_test]
fn streaming_frame_i32_view() {
    let desc = make_descriptor(vec![2], Dtype::Int32);
    let values = [-42i32, 99];
    let payload: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let mut decoder = tensogram_wasm::StreamingDecoder::new();
    decoder.feed(&msg).unwrap();
    let frame = decoder.next_frame().unwrap();

    let view = frame.data_i32().unwrap();
    assert_eq!(view.length(), 2);
    assert_eq!(view.get_index(0), -42);
    assert_eq!(view.get_index(1), 99);
}

#[wasm_bindgen_test]
fn streaming_frame_u8_view() {
    let desc = make_descriptor(vec![4], Dtype::Uint8);
    let payload = vec![10u8, 20, 30, 40];
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let mut decoder = tensogram_wasm::StreamingDecoder::new();
    decoder.feed(&msg).unwrap();
    let frame = decoder.next_frame().unwrap();

    let view = frame.data_u8().unwrap();
    assert_eq!(view.length(), 4);
}

// -- Zero-length typed views for all types ----------------------------------

#[wasm_bindgen_test]
fn zero_length_f64_view() {
    let desc = make_descriptor(vec![0], Dtype::Float64);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &[])]);
    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let view = decoded.object_data_f64(0).unwrap();
    assert_eq!(view.length(), 0);
}

#[wasm_bindgen_test]
fn zero_length_i32_view() {
    let desc = make_descriptor(vec![0], Dtype::Int32);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &[])]);
    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let view = decoded.object_data_i32(0).unwrap();
    assert_eq!(view.length(), 0);
}

// -- Streaming: max_buffer edge cases ---------------------------------------

#[wasm_bindgen_test]
fn streaming_max_buffer_zero_rejects_any_feed() {
    let mut decoder = tensogram_wasm::StreamingDecoder::new();
    decoder.set_max_buffer(0);
    assert!(decoder.feed(&[1u8]).is_err());
}

#[wasm_bindgen_test]
fn streaming_max_buffer_exact_limit_accepts() {
    let mut decoder = tensogram_wasm::StreamingDecoder::new();
    let data = vec![0u8; 100];
    decoder.set_max_buffer(100);
    assert!(decoder.feed(&data).is_ok());
}

#[wasm_bindgen_test]
fn streaming_max_buffer_one_over_limit_rejects() {
    let mut decoder = tensogram_wasm::StreamingDecoder::new();
    decoder.set_max_buffer(100);
    assert!(decoder.feed(&[0u8; 101]).is_err());
}

// -- szip-pure 16-bit samples through WASM ----------------------------------

#[wasm_bindgen_test]
fn round_trip_szip_pure_16bit() {
    let mut params = BTreeMap::new();
    params.insert("szip_rsi".to_string(), ciborium::Value::Integer(128.into()));
    params.insert(
        "szip_block_size".to_string(),
        ciborium::Value::Integer(16.into()),
    );
    params.insert(
        "szip_flags".to_string(),
        ciborium::Value::Integer((AEC_DATA_PREPROCESS as i64).into()),
    );
    params.insert(
        "szip_bits_per_sample".to_string(),
        ciborium::Value::Integer(16.into()),
    );
    let desc = DataObjectDescriptor {
        compression: "szip".to_string(),
        params,
        ..make_descriptor(vec![2048], Dtype::Uint16)
    };
    // 2048 u16 samples in big-endian
    let payload: Vec<u8> = (0..2048u16)
        .flat_map(|i| (i.wrapping_mul(7)).to_le_bytes())
        .collect();
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);
    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let raw: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(raw, payload, "szip-pure 16-bit round-trip mismatch");
}

// -- zstd-pure constant data through WASM -----------------------------------

#[wasm_bindgen_test]
fn round_trip_zstd_pure_constant() {
    let mut params = BTreeMap::new();
    params.insert("zstd_level".to_string(), ciborium::Value::Integer(1.into()));
    let desc = DataObjectDescriptor {
        compression: "zstd".to_string(),
        params,
        ..make_descriptor(vec![4096], Dtype::Uint8)
    };
    let payload = vec![42u8; 4096]; // constant → high compression ratio
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);
    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let raw: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(raw, payload);
}

// -- Streaming frame: zero-length payload -----------------------------------

#[wasm_bindgen_test]
fn streaming_frame_zero_length_views() {
    let desc = make_descriptor(vec![0], Dtype::Float32);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &[])]);

    let mut decoder = tensogram_wasm::StreamingDecoder::new();
    decoder.feed(&msg).unwrap();
    let frame = decoder.next_frame().unwrap();

    assert_eq!(frame.byte_length(), 0);
    assert_eq!(frame.data_f32().unwrap().length(), 0);
    assert_eq!(frame.data_f64().unwrap().length(), 0);
    assert_eq!(frame.data_i32().unwrap().length(), 0);
    assert_eq!(frame.data_u8().unwrap().length(), 0);
}

// -- DecodedMessage: object_descriptor OOB ----------------------------------

#[wasm_bindgen_test]
fn object_descriptor_oob_returns_error() {
    let desc = make_descriptor(vec![1], Dtype::Uint8);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &[0u8])]);
    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    assert!(decoded.object_descriptor(1).is_err());
    assert!(decoded.object_descriptor(999).is_err());
}

// -- DecodedMessage: typed views on compressed data -------------------------

#[wasm_bindgen_test]
fn compressed_data_f64_view_correct() {
    let desc = DataObjectDescriptor {
        compression: "lz4".to_string(),
        ..make_descriptor(vec![3], Dtype::Float64)
    };
    let values = [1.5f64, 2.5, 3.5];
    let payload = f64_payload(&values);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let view = decoded.object_data_f64(0).unwrap();
    assert_eq!(view.length(), 3);
    assert_eq!(view.get_index(0), 1.5);
}

#[wasm_bindgen_test]
fn compressed_data_i32_view_correct() {
    let desc = DataObjectDescriptor {
        compression: "lz4".to_string(),
        ..make_descriptor(vec![4], Dtype::Int32)
    };
    let values = [-10i32, 0, 10, 20];
    let payload: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let view = decoded.object_data_i32(0).unwrap();
    assert_eq!(view.length(), 4);
    assert_eq!(view.get_index(0), -10);
    assert_eq!(view.get_index(3), 20);
}

// ═══════════════════════════════════════════════════════════════════════════════
// 16. SCOPE-C EXPORTS — decode_range / compute_hash / simple_packing_params /
//     encode_pre_encoded / validate_buffer / StreamingEncoder
// ═══════════════════════════════════════════════════════════════════════════════

use js_sys::{Array, BigUint64Array, Uint8Array};
use wasm_bindgen::JsCast;

fn flatten_ranges(ranges: &[(u64, u64)]) -> BigUint64Array {
    let flat: Vec<u64> = ranges.iter().flat_map(|(a, b)| [*a, *b]).collect();
    let out = BigUint64Array::new_with_length(flat.len() as u32);
    for (i, v) in flat.iter().enumerate() {
        out.set_index(i as u32, *v);
    }
    out
}

// -- decode_range -----------------------------------------------------------

#[wasm_bindgen_test]
fn decode_range_single_range_uncompressed() {
    let desc = make_descriptor(vec![16], Dtype::Float32);
    let values: Vec<f32> = (0..16).map(|i| i as f32).collect();
    let payload = f32_payload(&values);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    // Elements 4..8 (count = 4) — byte range [16, 32).
    let ranges = flatten_ranges(&[(4, 4)]);
    let result = tensogram_wasm::decode_range(&msg, 0, &ranges).unwrap();
    let parts = js_sys::Reflect::get(&result, &"parts".into()).unwrap();
    let parts_arr = Array::from(&parts);
    assert_eq!(parts_arr.length(), 1);

    let part = parts_arr.get(0);
    let u8 = part.dyn_into::<Uint8Array>().unwrap();
    assert_eq!(u8.length(), 16); // 4 × f32 = 16 bytes
    let bytes = u8.to_vec();
    assert_eq!(bytes, &payload[16..32]);
}

#[wasm_bindgen_test]
fn decode_range_multiple_ranges() {
    let desc = make_descriptor(vec![32], Dtype::Float32);
    let values: Vec<f32> = (0..32).map(|i| i as f32).collect();
    let payload = f32_payload(&values);
    let msg = encode_native_no_hash(&default_metadata(), &[(&desc, &payload)]);

    // Two disjoint ranges: [0..4] and [20..24].
    let ranges = flatten_ranges(&[(0, 4), (20, 4)]);
    let result = tensogram_wasm::decode_range(&msg, 0, &ranges).unwrap();
    let parts = js_sys::Reflect::get(&result, &"parts".into()).unwrap();
    let parts_arr = Array::from(&parts);
    assert_eq!(parts_arr.length(), 2);

    let p0 = parts_arr.get(0).dyn_into::<Uint8Array>().unwrap().to_vec();
    let p1 = parts_arr.get(1).dyn_into::<Uint8Array>().unwrap().to_vec();
    assert_eq!(p0, &payload[0..16]);
    assert_eq!(p1, &payload[80..96]);
}

#[wasm_bindgen_test]
fn decode_range_empty_ranges_returns_empty_parts() {
    let desc = make_descriptor(vec![4], Dtype::Float32);
    let msg = encode_native_no_hash(
        &default_metadata(),
        &[(&desc, &f32_payload(&[1.0, 2.0, 3.0, 4.0]))],
    );
    let ranges = flatten_ranges(&[]);
    let result = tensogram_wasm::decode_range(&msg, 0, &ranges).unwrap();
    let parts = js_sys::Reflect::get(&result, &"parts".into()).unwrap();
    assert_eq!(Array::from(&parts).length(), 0);
}

#[wasm_bindgen_test]
fn decode_range_odd_length_rejected() {
    let desc = make_descriptor(vec![4], Dtype::Float32);
    let msg = encode_native_no_hash(
        &default_metadata(),
        &[(&desc, &f32_payload(&[1.0, 2.0, 3.0, 4.0]))],
    );
    // Odd number of u64 values — not valid [off, count] pairs.
    let odd = BigUint64Array::new_with_length(3);
    odd.set_index(0, 0);
    odd.set_index(1, 2);
    odd.set_index(2, 4);
    assert!(tensogram_wasm::decode_range(&msg, 0, &odd).is_err());
}

#[wasm_bindgen_test]
fn decode_range_filter_shuffle_rejected() {
    use std::collections::BTreeMap as Map;
    let mut params = Map::new();
    params.insert(
        "shuffle_element_size".to_string(),
        ciborium::Value::Integer(4i64.into()),
    );
    let desc = DataObjectDescriptor {
        filter: "shuffle".to_string(),
        params,
        ..make_descriptor(vec![4], Dtype::Float32)
    };
    let msg = encode_native_no_hash(
        &default_metadata(),
        &[(&desc, &f32_payload(&[1.0, 2.0, 3.0, 4.0]))],
    );
    let ranges = flatten_ranges(&[(0, 2)]);
    let res = tensogram_wasm::decode_range(&msg, 0, &ranges);
    assert!(res.is_err(), "filter=shuffle should reject decode_range");
}

// -- compute_hash -----------------------------------------------------------

#[wasm_bindgen_test]
fn compute_hash_xxh3_default() {
    let data = b"hello world";
    let hex = tensogram_wasm::compute_hash(data, None).unwrap();
    assert_eq!(hex.len(), 16);
    // Same bytes produce the same hash.
    let again = tensogram_wasm::compute_hash(data, None).unwrap();
    assert_eq!(hex, again);
}

#[wasm_bindgen_test]
fn compute_hash_explicit_xxh3() {
    let hex = tensogram_wasm::compute_hash(b"test", Some("xxh3".to_string())).unwrap();
    assert_eq!(hex.len(), 16);
}

#[wasm_bindgen_test]
fn compute_hash_empty_buffer() {
    let hex = tensogram_wasm::compute_hash(&[], None).unwrap();
    assert_eq!(hex.len(), 16);
}

#[wasm_bindgen_test]
fn compute_hash_unknown_algo_errors() {
    let res = tensogram_wasm::compute_hash(b"x", Some("sha256".to_string()));
    assert!(res.is_err());
}

#[wasm_bindgen_test]
fn compute_hash_is_stable_for_raw_bytes() {
    // v3: the per-object hash is no longer stamped on the CBOR
    // descriptor — it lives in the frame footer's inline slot
    // (plans/WIRE_FORMAT.md §2.4).  Testing cross-equality with
    // the inline slot from the WASM side requires a public
    // slot-accessor API that isn't yet surfaced.  Until then, we
    // pin `compute_hash` stability: the same raw bytes always
    // produce the same 16-character hex digest.
    let payload = f32_payload(&[1.0, 2.0, 3.0, 4.0]);
    let a = tensogram_wasm::compute_hash(&payload, None).unwrap();
    let b = tensogram_wasm::compute_hash(&payload, None).unwrap();
    assert_eq!(a, b);
    assert_eq!(a.len(), 16);
}

// -- simple_packing_compute_params -----------------------------------------

#[wasm_bindgen_test]
fn simple_packing_compute_params_basic() {
    let values = [200.0f64, 210.0, 220.0, 230.0, 240.0];
    let result = tensogram_wasm::simple_packing_compute_params(&values, 16, 0).unwrap();
    let obj = js_sys::Object::from(result);
    let ref_v = js_sys::Reflect::get(&obj, &"sp_reference_value".into())
        .unwrap()
        .as_f64()
        .unwrap();
    let bpv = js_sys::Reflect::get(&obj, &"sp_bits_per_value".into())
        .unwrap()
        .as_f64()
        .unwrap();
    assert_eq!(ref_v, 200.0);
    assert_eq!(bpv, 16.0);
}

#[wasm_bindgen_test]
fn simple_packing_compute_params_nan_rejected() {
    let values = [1.0f64, f64::NAN, 3.0];
    assert!(tensogram_wasm::simple_packing_compute_params(&values, 16, 0).is_err());
}

#[wasm_bindgen_test]
fn simple_packing_compute_params_zero_bits() {
    // bits=0 → constant-field packing, reference = first value
    let values = [42.0f64, 42.0, 42.0];
    let result = tensogram_wasm::simple_packing_compute_params(&values, 0, 0).unwrap();
    let bpv = js_sys::Reflect::get(&result, &"sp_bits_per_value".into())
        .unwrap()
        .as_f64()
        .unwrap();
    assert_eq!(bpv, 0.0);
}

#[wasm_bindgen_test]
fn simple_packing_compute_params_f32_matches_f64() {
    let narrow = [200.1f32, 210.7, -3.25, 230.0, 1.0e-3];
    let wide: Vec<f64> = narrow.iter().map(|&v| f64::from(v)).collect();
    let a = tensogram_wasm::simple_packing_compute_params_f32(&narrow, 16, 2).unwrap();
    let b = tensogram_wasm::simple_packing_compute_params(&wide, 16, 2).unwrap();
    for key in [
        "sp_reference_value",
        "sp_binary_scale_factor",
        "sp_decimal_scale_factor",
        "sp_bits_per_value",
    ] {
        let get = |obj: &wasm_bindgen::JsValue| {
            js_sys::Reflect::get(obj, &key.into())
                .unwrap()
                .as_f64()
                .unwrap()
        };
        assert_eq!(get(&a), get(&b), "{key}");
    }
}

#[wasm_bindgen_test]
fn simple_packing_compute_params_f32_nan_rejected() {
    let values = [1.0f32, f32::NAN, 3.0];
    assert!(tensogram_wasm::simple_packing_compute_params_f32(&values, 16, 0).is_err());
}

// -- encode_pre_encoded -----------------------------------------------------

#[wasm_bindgen_test]
fn encode_pre_encoded_round_trip_uncompressed() {
    // A pre-encoded object with encoding=filter=compression=none is just
    // the raw bytes — the simplest round-trip.
    let desc = make_descriptor(vec![4], Dtype::Float32);
    let payload = f32_payload(&[10.0, 20.0, 30.0, 40.0]);

    let meta_js = serde_wasm_bindgen::to_value(&default_metadata()).unwrap();
    let objects = Array::new();
    let entry = js_sys::Object::new();
    let desc_js = serde_wasm_bindgen::to_value(&desc).unwrap();
    js_sys::Reflect::set(&entry, &"descriptor".into(), &desc_js).unwrap();
    js_sys::Reflect::set(
        &entry,
        &"data".into(),
        &Uint8Array::from(payload.as_slice()).into(),
    )
    .unwrap();
    objects.push(&entry);

    let msg = tensogram_wasm::encode_pre_encoded(meta_js, objects, Some(true)).unwrap();
    let msg_bytes = msg.to_vec();
    let decoded = tensogram_wasm::decode(&msg_bytes, None, None, None).unwrap();
    assert_eq!(decoded.object_count(), 1);
    let data: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(data, payload);
}

// -- validate_buffer --------------------------------------------------------

#[wasm_bindgen_test]
fn validate_buffer_valid_message() {
    let desc = make_descriptor(vec![4], Dtype::Float32);
    let payload = f32_payload(&[1.0, 2.0, 3.0, 4.0]);
    let msg = encode_native(&default_metadata(), &[(&desc, &payload)]);

    let json = tensogram_wasm::validate_buffer(&msg, None, false).unwrap();
    assert!(json.contains("\"object_count\":1"));
    assert!(json.contains("\"hash_verified\":true"));
}

#[wasm_bindgen_test]
fn validate_buffer_truncated_message_reports_issues() {
    let desc = make_descriptor(vec![4], Dtype::Float32);
    let msg = encode_native(
        &default_metadata(),
        &[(&desc, &f32_payload(&[1.0, 2.0, 3.0, 4.0]))],
    );
    let truncated = &msg[..msg.len() / 2];
    let json = tensogram_wasm::validate_buffer(truncated, None, false).unwrap();
    // Should report issues rather than throwing.
    assert!(json.contains("\"issues\""));
}

#[wasm_bindgen_test]
fn validate_buffer_full_mode_scans_nan() {
    // A finite, non-NaN payload passes full-mode validation.
    let desc = make_descriptor(vec![4], Dtype::Float64);
    let msg = encode_native(
        &default_metadata(),
        &[(&desc, &f64_payload(&[1.0, 2.0, 3.0, 4.0]))],
    );
    let json = tensogram_wasm::validate_buffer(&msg, Some("full".to_string()), false).unwrap();
    assert!(json.contains("\"hash_verified\":true"));
}

#[wasm_bindgen_test]
fn validate_buffer_unknown_level_errors() {
    let msg = encode_native(
        &default_metadata(),
        &[(
            &make_descriptor(vec![1], Dtype::Float32),
            &f32_payload(&[1.0]),
        )],
    );
    assert!(tensogram_wasm::validate_buffer(&msg, Some("bogus".to_string()), false).is_err());
}

// -- StreamingEncoder --------------------------------------------------------

#[wasm_bindgen_test]
fn streaming_encoder_single_object_round_trip() {
    let meta_js = serde_wasm_bindgen::to_value(&default_metadata()).unwrap();
    let mut enc = tensogram_wasm::StreamingEncoder::new(
        meta_js,
        Some(true),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(enc.object_count().unwrap(), 0);

    let desc = make_descriptor(vec![3], Dtype::Float32);
    let desc_js = serde_wasm_bindgen::to_value(&desc).unwrap();
    let payload = f32_payload(&[1.0, 2.0, 3.0]);
    enc.write_object(desc_js, Uint8Array::from(payload.as_slice()).into())
        .unwrap();
    assert_eq!(enc.object_count().unwrap(), 1);

    let bytes = enc.finish().unwrap();
    let msg_vec = bytes.to_vec();
    let decoded = tensogram_wasm::decode(&msg_vec, None, None, None).unwrap();
    assert_eq!(decoded.object_count(), 1);
    let got: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(got, payload);
}

#[wasm_bindgen_test]
fn streaming_encoder_finish_closes_handle() {
    let meta_js = serde_wasm_bindgen::to_value(&default_metadata()).unwrap();
    let mut enc = tensogram_wasm::StreamingEncoder::new(
        meta_js,
        Some(false),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    let _ = enc.finish().unwrap();
    // Further access raises an error rather than panicking.
    let meta_js2 = serde_wasm_bindgen::to_value(&default_metadata()).unwrap();
    let desc_js = serde_wasm_bindgen::to_value(&make_descriptor(vec![1], Dtype::Float32)).unwrap();
    // Re-using the closed encoder via write_object should fail.
    assert!(
        enc.write_object(desc_js, Uint8Array::from([0u8; 4].as_slice()).into())
            .is_err()
    );
    // And constructing a brand-new encoder still works.
    let mut enc2 = tensogram_wasm::StreamingEncoder::new(
        meta_js2, None, None, None, None, None, None, None, None, None,
    )
    .unwrap();
    assert_eq!(enc2.object_count().unwrap(), 0);
    let _ = enc2.finish().unwrap();
}

#[wasm_bindgen_test]
fn streaming_encoder_preceder_merges_into_base() {
    use std::collections::BTreeMap as Map;
    let meta_js = serde_wasm_bindgen::to_value(&default_metadata()).unwrap();
    let mut enc = tensogram_wasm::StreamingEncoder::new(
        meta_js,
        Some(false),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();

    let mut prec: Map<String, ciborium::Value> = Map::new();
    prec.insert("units".to_string(), ciborium::Value::Text("K".to_string()));
    let prec_js = serde_wasm_bindgen::to_value(&prec).unwrap();
    enc.write_preceder(prec_js).unwrap();

    let desc_js = serde_wasm_bindgen::to_value(&make_descriptor(vec![2], Dtype::Float32)).unwrap();
    let payload = f32_payload(&[273.15, 274.0]);
    enc.write_object(desc_js, Uint8Array::from(payload.as_slice()).into())
        .unwrap();

    let bytes = enc.finish().unwrap().to_vec();
    let decoded = tensogram_wasm::decode(&bytes, None, None, None).unwrap();
    assert_eq!(decoded.object_count(), 1);
    let meta = decoded.metadata().unwrap();
    assert!(meta.is_object());
}

#[wasm_bindgen_test]
fn streaming_encoder_consecutive_preceders_rejected() {
    let meta_js = serde_wasm_bindgen::to_value(&default_metadata()).unwrap();
    let mut enc = tensogram_wasm::StreamingEncoder::new(
        meta_js, None, None, None, None, None, None, None, None, None,
    )
    .unwrap();
    let empty_js = serde_wasm_bindgen::to_value(&serde_json::json!({})).unwrap();
    enc.write_preceder(empty_js.clone()).unwrap();
    assert!(enc.write_preceder(empty_js).is_err());
}

// ─── Streaming-callback mode (Pass 6) ────────────────────────────────────────

/// Helper: build a JS function that pushes each chunk into a
/// JS-side `Array`.  Returns the `(callback, chunks_array)` pair so
/// the test body can inspect what the encoder emitted.
fn make_collector() -> (js_sys::Function, js_sys::Array) {
    let chunks = js_sys::Array::new();
    let chunks_ref = chunks.clone();
    let closure =
        Closure::<dyn FnMut(js_sys::Uint8Array)>::new(move |chunk: js_sys::Uint8Array| {
            // The callback receives a *borrowed* JS-heap view into the
            // bytes the encoder emitted for this frame.  We copy it into
            // a freshly owned `Uint8Array` so later encoder writes cannot
            // mutate what the collector has remembered.
            let owned = js_sys::Uint8Array::new_with_length(chunk.length());
            owned.set(&chunk, 0);
            chunks_ref.push(&owned.into());
        });
    let cb: js_sys::Function = closure.into_js_value().unchecked_into();
    (cb, chunks)
}

/// Concatenate every `Uint8Array` chunk the collector saw into a
/// single contiguous byte buffer.
fn flatten_chunks(chunks: &js_sys::Array) -> Vec<u8> {
    let mut out = Vec::new();
    for i in 0..chunks.length() {
        let u8: js_sys::Uint8Array = chunks.get(i).unchecked_into();
        let mut buf = vec![0u8; u8.length() as usize];
        u8.copy_to(&mut buf);
        out.extend_from_slice(&buf);
    }
    out
}

#[wasm_bindgen_test]
fn streaming_encoder_callback_mode_round_trip() {
    // Streaming mode must produce the same wire bytes as buffered mode
    // for the same input — the callback just chunks the delivery.
    let (cb, chunks) = make_collector();
    let meta_js = serde_wasm_bindgen::to_value(&default_metadata()).unwrap();
    let mut enc = tensogram_wasm::StreamingEncoder::new(
        meta_js,
        Some(true),
        Some(cb),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();

    let desc = make_descriptor(vec![3], Dtype::Float32);
    let desc_js = serde_wasm_bindgen::to_value(&desc).unwrap();
    let payload = f32_payload(&[1.5, 2.5, 3.5]);
    enc.write_object(desc_js, Uint8Array::from(payload.as_slice()).into())
        .unwrap();

    // `finish()` in streaming mode returns an empty Uint8Array — every
    // byte flowed through the callback.
    let final_bytes = enc.finish().unwrap();
    assert_eq!(final_bytes.length(), 0);

    let streamed = flatten_chunks(&chunks);
    let decoded = tensogram_wasm::decode(&streamed, None, None, None).unwrap();
    assert_eq!(decoded.object_count(), 1);
    let got: Vec<u8> = decoded.object_data_u8(0).unwrap().to_vec();
    assert_eq!(got, payload);
}

#[wasm_bindgen_test]
fn streaming_encoder_callback_invoked_during_construction() {
    // The preamble + header metadata frame are written during
    // construction, so the callback must have seen bytes before the
    // first user call.
    let (cb, chunks) = make_collector();
    let meta_js = serde_wasm_bindgen::to_value(&default_metadata()).unwrap();
    let _enc = tensogram_wasm::StreamingEncoder::new(
        meta_js,
        Some(false),
        Some(cb),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(chunks.length() > 0);
    // And the first bytes emitted must start with the Tensogram magic.
    let first: js_sys::Uint8Array = chunks.get(0).unchecked_into();
    let mut magic = [0u8; 8];
    first.slice(0, 8).copy_to(&mut magic);
    assert_eq!(&magic, b"TENSOGRM");
}

#[wasm_bindgen_test]
fn streaming_encoder_bytes_written_tracks_callback_bytes() {
    // `bytes_written` must report the total across every chunk sent,
    // not zero (which would be the buffered interpretation of "nothing
    // in the internal buffer").
    let (cb, _) = make_collector();
    let meta_js = serde_wasm_bindgen::to_value(&default_metadata()).unwrap();
    let mut enc = tensogram_wasm::StreamingEncoder::new(
        meta_js,
        Some(false),
        Some(cb),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();

    let before = enc.bytes_written().unwrap();
    assert!(before > 0.0); // preamble + header already emitted

    let desc_js = serde_wasm_bindgen::to_value(&make_descriptor(vec![4], Dtype::Float32)).unwrap();
    enc.write_object(desc_js, Uint8Array::from([0u8; 16].as_slice()).into())
        .unwrap();
    let after = enc.bytes_written().unwrap();
    assert!(after > before);
}

#[wasm_bindgen_test]
fn streaming_encoder_callback_error_propagates() {
    // A callback that throws must cause the encoder to surface an
    // error rather than silently drop the exception.  We construct
    // with a callback that raises synchronously — the preamble +
    // header-metadata write happens inside `new()`, so the Err comes
    // out of the constructor itself.
    let bad_cb = js_sys::Function::new_no_args("throw new Error('sink failed');");
    let meta_js = serde_wasm_bindgen::to_value(&default_metadata()).unwrap();
    let result = tensogram_wasm::StreamingEncoder::new(
        meta_js,
        Some(false),
        Some(bad_cb),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    );
    assert!(result.is_err(), "throwing callback must propagate as error");
}

#[wasm_bindgen_test]
fn streaming_encoder_rejects_non_function_callback() {
    // wasm-bindgen's `Option<js_sys::Function>` conversion rejects
    // non-callable inputs with a TypeError before our code runs — we
    // document and test that a number does not reach the sink.
    let meta_js = serde_wasm_bindgen::to_value(&default_metadata()).unwrap();
    // Passing `None` is the well-formed "buffered" path, so we only
    // need to assert that the streaming variant builds cleanly with a
    // real function.  Non-function inputs are rejected at the wasm-
    // bindgen conversion layer — covered by the TS-side test.
    let cb = js_sys::Function::new_no_args("");
    let enc = tensogram_wasm::StreamingEncoder::new(
        meta_js,
        None,
        Some(cb),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    );
    assert!(enc.is_ok());
}

// ═══════════════════════════════════════════════════════════════════════════════
// Large integers in metadata — `BigInt` beyond the safe range, `number` within
// ═══════════════════════════════════════════════════════════════════════════════

const MAX_SAFE: i128 = (1 << 53) - 1;

/// Integers around every boundary of the safe, `i64`, `u64` and CBOR ranges.
const BOUNDARY_INTEGERS: [i128; 13] = [
    0,
    MAX_SAFE,
    MAX_SAFE + 1,
    MAX_SAFE + 2,
    i64::MAX as i128,
    i64::MAX as i128 + 1,
    u64::MAX as i128,
    -MAX_SAFE,
    -MAX_SAFE - 1,
    -MAX_SAFE - 2,
    i64::MIN as i128,
    i64::MIN as i128 - 1,
    -(1 << 64),
];

fn cbor_integer(value: i128) -> ciborium::Value {
    ciborium::Value::Integer(ciborium::value::Integer::try_from(value).unwrap())
}

/// Assert that `value` is exactly `expected`, typed by whether it is safe.
fn assert_js_integer(value: &wasm_bindgen::JsValue, expected: i128) {
    if expected.unsigned_abs() <= MAX_SAFE as u128 {
        assert_eq!(value.as_f64(), Some(expected as f64), "{expected}");
    } else {
        assert!(value.is_bigint(), "{expected} should be a BigInt");
        let digits = js_sys::BigInt::from(value.clone()).to_string(10).unwrap();
        assert_eq!(digits.as_string().unwrap(), expected.to_string());
    }
}

fn get(value: &wasm_bindgen::JsValue, key: &str) -> wasm_bindgen::JsValue {
    js_sys::Reflect::get(value, &key.into()).unwrap()
}

#[wasm_bindgen_test]
fn metadata_integers_decode_exactly_over_the_cbor_range() {
    let values =
        ciborium::Value::Array(BOUNDARY_INTEGERS.iter().map(|&v| cbor_integer(v)).collect());
    let nested = ciborium::Value::Map(vec![(ciborium::Value::Text("values".into()), values)]);
    let meta = GlobalMetadata {
        base: vec![BTreeMap::from([("nested".to_string(), nested.clone())])],
        extra: BTreeMap::from([("nested".to_string(), nested)]),
        ..Default::default()
    };
    let mut desc = make_descriptor(vec![1], Dtype::Float32);
    desc.params
        .insert("big".to_string(), cbor_integer(u64::MAX as i128));
    let msg = encode_native(&meta, &[(&desc, &f32_payload(&[1.0]))]);

    let meta_js = tensogram_wasm::decode_metadata(&msg).unwrap();
    let entry = js_sys::Array::from(&get(&meta_js, "base")).get(0);
    for section in [entry, get(&meta_js, "_extra_")] {
        let values = js_sys::Array::from(&get(&get(&section, "nested"), "values"));
        for (i, &expected) in BOUNDARY_INTEGERS.iter().enumerate() {
            assert_js_integer(&values.get(i as u32), expected);
        }
    }

    let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
    let desc_js = decoded.object_descriptor(0).unwrap();
    assert_js_integer(&get(&desc_js, "big"), u64::MAX as i128);
    assert_js_integer(&get(&desc_js, "ndim"), 1);
}

/// A JS metadata object `{ base: [{ id: <value> }] }`.
fn metadata_with_bigint(value: &str) -> wasm_bindgen::JsValue {
    let entry = js_sys::Object::new();
    let big = js_sys::BigInt::new(&value.into()).unwrap();
    js_sys::Reflect::set(&entry, &"id".into(), &big).unwrap();
    let meta = js_sys::Object::new();
    js_sys::Reflect::set(&meta, &"base".into(), &js_sys::Array::of1(&entry)).unwrap();
    meta.into()
}

fn streaming_encoder_new(
    meta: wasm_bindgen::JsValue,
) -> Result<tensogram_wasm::StreamingEncoder, wasm_bindgen::JsValue> {
    tensogram_wasm::StreamingEncoder::new(
        meta, None, None, None, None, None, None, None, None, None,
    )
}

#[wasm_bindgen_test]
fn bigint_metadata_is_written_exactly() {
    for value in [u64::MAX as i128, i64::MIN as i128, MAX_SAFE + 2] {
        let mut encoder = streaming_encoder_new(metadata_with_bigint(&value.to_string())).unwrap();
        let desc = make_descriptor(vec![1], Dtype::Float32);
        let desc_js = serde_wasm_bindgen::to_value(&desc).unwrap();
        let data = js_sys::Float32Array::from(&[1.0f32][..]);
        encoder.write_object(desc_js, data.into()).unwrap();
        let msg = encoder.finish().unwrap().to_vec();

        let meta = tensogram::decode_metadata(&msg).unwrap();
        assert_eq!(meta.base[0]["id"], cbor_integer(value));
    }
}

#[wasm_bindgen_test]
fn bigint_outside_the_writable_range_names_its_key() {
    for value in [u64::MAX as i128 + 1, i64::MIN as i128 - 1] {
        let err = streaming_encoder_new(metadata_with_bigint(&value.to_string()))
            .err()
            .expect("the integer must be rejected");
        let message = String::from(js_sys::Error::from(err).message());
        assert!(
            message.contains(&format!(
                "integer at key 'base[0].id' is out of range: {value}."
            )),
            "{message}"
        );
    }
}

/// Whether two JS values have the same types and values, telling `-0` from
/// `0` and matching `NaN` with `NaN`.
fn same_js(a: &wasm_bindgen::JsValue, b: &wasm_bindgen::JsValue) -> bool {
    if !a.is_object() || !b.is_object() {
        return js_sys::Object::is(a, b);
    }
    let keys = |v: &wasm_bindgen::JsValue| js_sys::Object::keys(&v.clone().into());
    let (a_keys, b_keys) = (keys(a), keys(b));
    js_sys::Array::is_array(a) == js_sys::Array::is_array(b)
        && a_keys.length() == b_keys.length()
        && a_keys.iter().all(|key| {
            let get = |v| js_sys::Reflect::get(v, &key).unwrap();
            same_js(&get(a), &get(b))
        })
}

#[wasm_bindgen_test]
fn a_large_integer_changes_no_other_value() {
    use ciborium::Value;
    let text = |s: &str| Value::Text(s.to_string());
    let values = Value::Map(vec![
        (text("one"), Value::Float(1.0)),
        (text("negative_zero"), Value::Float(-0.0)),
        (text("nan"), Value::Float(f64::NAN)),
        (text("none"), Value::Null),
        (text("bytes"), Value::Bytes(vec![0, 1, 255])),
        (text("small"), cbor_integer(-5)),
        (
            text("nested"),
            Value::Map(vec![(text("list"), Value::Array(vec![Value::Float(2.0)]))]),
        ),
    ]);
    let read = |large: Option<i128>| {
        let mut extra = BTreeMap::from([("values".to_string(), values.clone())]);
        let mut desc = make_descriptor(vec![1], Dtype::Float32);
        desc.params.insert("values".to_string(), values.clone());
        if let Some(large) = large {
            extra.insert("large".to_string(), cbor_integer(large));
            desc.params.insert("large".to_string(), cbor_integer(large));
        }
        let meta = GlobalMetadata {
            extra,
            ..Default::default()
        };
        let msg = encode_native(&meta, &[(&desc, &f32_payload(&[1.0]))]);
        let meta_js = tensogram_wasm::decode_metadata(&msg).unwrap();
        let decoded = tensogram_wasm::decode(&msg, None, None, None).unwrap();
        [
            get(&get(&meta_js, "_extra_"), "values"),
            get(&decoded.object_descriptor(0).unwrap(), "values"),
        ]
    };

    let plain = read(None);
    let with_large = read(Some(u64::MAX as i128));
    for (plain, with_large) in plain.iter().zip(&with_large) {
        assert!(js_sys::Object::is(&get(plain, "one"), &1.0.into()));
        assert!(js_sys::Object::is(
            &get(plain, "negative_zero"),
            &(-0.0).into()
        ));
        assert!(same_js(plain, with_large));
    }
}

#[wasm_bindgen_test]
fn descriptor_structural_integers_must_be_safe() {
    let unsafe_integer = 1u64 << 53;
    for (field, edit) in [("ndim", 0), ("shape[0]", 1), ("strides[0]", 2)] {
        let mut desc = make_descriptor(vec![0], Dtype::Float32);
        match edit {
            0 => desc.ndim = unsafe_integer,
            1 => desc.shape[0] = unsafe_integer,
            _ => desc.strides[0] = unsafe_integer,
        }
        let mut cbor = Vec::new();
        ciborium::into_writer(&desc, &mut cbor).unwrap();

        let err = tensogram_wasm::parse_descriptor_cbor(&cbor).unwrap_err();
        let message = String::from(js_sys::Error::from(err).message());
        assert!(
            message.contains(&format!("descriptor field '{field}' is {unsafe_integer},")),
            "{message}"
        );
    }
}

/// The `cborIncomplete` mark of the error from parsing `cbor` as a
/// descriptor.
fn descriptor_error_is_incomplete(cbor: &[u8]) -> bool {
    let err = tensogram_wasm::parse_descriptor_cbor(cbor).expect_err("must be rejected");
    js_sys::Reflect::get(&err, &"cborIncomplete".into())
        .unwrap()
        .as_bool()
        .unwrap_or(false)
}

#[wasm_bindgen_test]
fn a_cut_off_descriptor_is_marked_incomplete() {
    use ciborium::Value;
    let mut desc = make_descriptor(vec![3, 4], Dtype::Float32);
    desc.params.insert(
        "nested".to_string(),
        Value::Map(vec![(
            Value::Text("text".to_string()),
            Value::Array(vec![
                Value::Text("é€𝄞".repeat(2000)),
                Value::Bytes(vec![7; 5000]),
                Value::Float(0.1),
                Value::Null,
                cbor_integer(u64::MAX as i128),
            ]),
        )]),
    );
    let mut cbor = Vec::new();
    ciborium::into_writer(&desc, &mut cbor).unwrap();
    tensogram_wasm::parse_descriptor_cbor(&cbor).expect("the whole descriptor parses");

    for length in 0..cbor.len() {
        assert!(
            descriptor_error_is_incomplete(&cbor[..length]),
            "{length} of {} bytes",
            cbor.len()
        );
    }
}

#[wasm_bindgen_test]
fn other_descriptor_errors_are_not_marked_incomplete() {
    // A reserved length, a break at the top level, a value that is no
    // descriptor and a descriptor that cannot be represented.
    assert!(!descriptor_error_is_incomplete(&[0xa1, 0x1c]));
    assert!(!descriptor_error_is_incomplete(&[0xff]));
    assert!(!descriptor_error_is_incomplete(&[0xa0]));

    let mut desc = make_descriptor(vec![0], Dtype::Float32);
    desc.shape[0] = 1 << 53;
    let mut cbor = Vec::new();
    ciborium::into_writer(&desc, &mut cbor).unwrap();
    assert!(!descriptor_error_is_incomplete(&cbor));
}

/// A hash frame that declares `total_length` bytes and ends in `ENDF` where
/// that length says it does.
fn frame_of_length(frame_type: u16, total_length: usize) -> Vec<u8> {
    let mut frame = b"FR".to_vec();
    frame.extend_from_slice(&frame_type.to_be_bytes());
    frame.extend_from_slice(&[0, 1, 0, 0]);
    frame.extend_from_slice(&(total_length as u64).to_be_bytes());
    frame.resize(32, 0);
    if total_length >= 20 {
        frame[total_length - 4..total_length].copy_from_slice(b"ENDF");
    }
    frame
}

/// Frame lengths too short to hold the 16-byte header and 12-byte footer.
const SHORT_FRAME_LENGTHS: [usize; 5] = [0, 15, 16, 20, 27];

fn assert_framing_error(result: Result<wasm_bindgen::JsValue, wasm_bindgen::JsValue>, len: usize) {
    let message = match result {
        Ok(_) => panic!("{len} bytes: accepted"),
        Err(err) => String::from(js_sys::Error::from(err).message()),
    };
    assert!(
        message.starts_with("framing error: "),
        "{len} bytes: {message}"
    );
}

#[wasm_bindgen_test]
fn header_chunk_rejects_frames_shorter_than_header_and_footer() {
    let parse = |len: usize| {
        let mut chunk = b"TENSOGRM".to_vec();
        chunk.resize(24, 0);
        chunk.extend_from_slice(&frame_of_length(3, len));
        tensogram_wasm::parse_header_chunk(&chunk)
    };
    for len in SHORT_FRAME_LENGTHS {
        assert_framing_error(parse(len), len);
    }
    parse(28).expect("a minimal frame is passed over");
}

#[wasm_bindgen_test]
fn footer_chunk_rejects_frames_shorter_than_header_and_footer() {
    let parse = |len: usize| tensogram_wasm::parse_footer_chunk(&frame_of_length(5, len));
    for len in SHORT_FRAME_LENGTHS {
        assert_framing_error(parse(len), len);
    }
    parse(28).expect("a minimal frame is passed over");
}

#[wasm_bindgen_test]
fn scan_with_options_takes_only_non_negative_safe_integers_as_a_byte_count() {
    let safe = js_sys::Number::MAX_SAFE_INTEGER;
    for bad in [-1.0, 0.5, 1.5, safe + 1.0, f64::NAN, f64::INFINITY] {
        let error = tensogram_wasm::scan_with_options(&[], None, Some(bad))
            .expect_err(&format!("{bad}: accepted"));
        let message = String::from(js_sys::Error::from(error).message());
        assert!(
            message.starts_with("max_message_size must be a non-negative safe integer"),
            "{bad}: {message}"
        );
    }
    for good in [0.0, 1.0, safe] {
        tensogram_wasm::scan_with_options(&[], None, Some(good)).expect("accepted");
    }
}

// -- offsets and positions beyond 32 bits ------------------------------------

/// A damaged szip block offset of 2^35 bits is byte 0 once cut to 32 bits.
#[wasm_bindgen_test]
fn szip_block_offset_beyond_32_bits_is_an_error() {
    let params = [
        ("szip_rsi", 128),
        ("szip_block_size", 16),
        ("szip_flags", AEC_DATA_PREPROCESS as i64),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), ciborium::Value::Integer(v.into())))
    .collect();
    let desc = DataObjectDescriptor {
        compression: "szip".to_string(),
        params,
        ..make_descriptor(vec![256], Dtype::Uint8)
    };
    let data: Vec<u8> = (0..=255).collect();
    let message = encode_native(&default_metadata(), &[(&desc, &data)]);
    let decoded = tensogram::framing::decode_message(&message).unwrap();
    let (mut desc, payload) = (decoded.objects[0].0.clone(), decoded.objects[0].1);
    desc.params.insert(
        "szip_block_offsets".to_string(),
        ciborium::Value::Array(vec![ciborium::Value::Integer((1u64 << 35).into())]),
    );
    let result = tensogram::decode::decode_range_from_payload(
        &desc,
        payload,
        &[(0, 4)],
        &tensogram::DecodeOptions::default(),
    );
    assert!(result.is_err(), "returned {result:?}");
}

/// Packed data of more than 512 MiB has bit positions beyond 32 bits.
#[wasm_bindgen_test]
fn simple_packing_reads_past_bit_position_2_to_the_32() {
    use tensogram_encodings::simple_packing::{SimplePackingParams, decode_range};

    // Two 32-bit values, the second starting at bit 2^32.
    let second = 1usize << 29;
    let mut packed = vec![0u8; second + 4];
    packed[..4].copy_from_slice(&99u32.to_be_bytes());
    packed[second..].copy_from_slice(&7u32.to_be_bytes());
    let params = SimplePackingParams {
        reference_value: 0.0,
        binary_scale_factor: 0,
        decimal_scale_factor: 0,
        bits_per_value: 32,
    };
    let values = decode_range(&packed, u32::MAX as usize - 31, 2, &params).unwrap();
    assert_eq!(values, [0.0, 7.0]);
}
