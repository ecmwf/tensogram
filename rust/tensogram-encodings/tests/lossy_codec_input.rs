// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! ZFP and SZ3 read their input as float64 numbers.  The pipeline refuses
//! every configuration that would hand them anything else, both ways.

#![cfg(any(feature = "zfp", feature = "sz3"))]

use tensogram_encodings::pipeline::*;
use tensogram_encodings::simple_packing;

const NUM_VALUES: usize = 64;

/// The lossy codecs built in, with the name their errors carry.
fn codecs() -> Vec<(&'static str, CompressionType)> {
    [
        #[cfg(feature = "zfp")]
        (
            "zfp",
            CompressionType::Zfp {
                mode: ZfpMode::FixedRate { rate: 32.0 },
            },
        ),
        #[cfg(feature = "sz3")]
        (
            "sz3",
            CompressionType::Sz3 {
                error_bound: Sz3ErrorBound::Absolute(1e-6),
            },
        ),
    ]
    .into()
}

fn values() -> Vec<f64> {
    (0..NUM_VALUES).map(|i| 250.0 + i as f64 * 0.5).collect()
}

fn bytes() -> Vec<u8> {
    values().iter().flat_map(|v| v.to_ne_bytes()).collect()
}

fn float64_config(compression: CompressionType) -> PipelineConfig {
    PipelineConfig {
        encoding: EncodingType::None,
        filter: FilterType::None,
        compression,
        num_values: NUM_VALUES,
        byte_order: ByteOrder::native(),
        dtype_byte_width: 8,
        swap_unit_size: 8,
        compression_backend: CompressionBackend::default(),
        intra_codec_threads: 0,
        compute_hash: false,
    }
}

/// Every way of asking for something other than plain float64 elements.
fn refused(compression: CompressionType) -> Vec<(&'static str, PipelineConfig)> {
    let base = float64_config(compression);
    let width = |dtype_byte_width, swap_unit_size| PipelineConfig {
        dtype_byte_width,
        swap_unit_size,
        ..base.clone()
    };
    let params = simple_packing::compute_params(&values(), 16, 0).unwrap();
    vec![
        ("bitmask elements", width(0, 1)),
        ("2-byte elements", width(2, 2)),
        ("4-byte elements", width(4, 4)),
        ("complex64 elements", width(8, 4)),
        ("16-byte elements", width(16, 8)),
        (
            "simple_packing",
            PipelineConfig {
                encoding: EncodingType::SimplePacking(params),
                ..base.clone()
            },
        ),
        (
            "shuffle",
            PipelineConfig {
                filter: FilterType::Shuffle { element_size: 8 },
                ..base.clone()
            },
        ),
    ]
}

fn assert_refused<T>(result: Result<T, PipelineError>, codec: &str, context: &str) {
    let Err(error) = result else {
        panic!("{context}: accepted");
    };
    let message = error.to_string();
    assert!(
        matches!(error, PipelineError::Compression(_))
            && message.contains(codec)
            && message.contains("float64"),
        "{context}: {message}"
    );
}

#[test]
fn encoding_refuses_anything_but_float64_elements() {
    for (codec, compression) in codecs() {
        for (given, config) in refused(compression.clone()) {
            let context = format!("{codec}, {given}");
            assert_refused(encode_pipeline(&bytes(), &config), codec, &context);
            assert_refused(encode_pipeline_f64(&values(), &config), codec, &context);
        }
    }
}

#[test]
fn decoding_refuses_anything_but_float64_elements() {
    for (codec, compression) in codecs() {
        let payload = encode_pipeline(&bytes(), &float64_config(compression.clone()))
            .unwrap()
            .encoded_bytes;
        for (given, config) in refused(compression.clone()) {
            let context = format!("{codec}, {given}");
            assert_refused(decode_pipeline(&payload, &config, true), codec, &context);

            let ranged = decode_range_pipeline(&payload, &config, &[], 0, 8, true);
            if matches!(config.filter, FilterType::None) {
                assert_refused(ranged, codec, &context);
            } else {
                // Range decoding refuses any filter before it gets this far.
                assert!(ranged.is_err(), "{context}: range accepted");
            }
        }
    }
}
