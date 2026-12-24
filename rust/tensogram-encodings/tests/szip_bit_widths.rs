// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! The pipeline refuses an szip configuration whose values would come back
//! wrong, on every path that builds the codec.

#![cfg(any(feature = "szip", feature = "szip-pure"))]

use tensogram_encodings::pipeline::*;
use tensogram_encodings::simple_packing::{self, PackingError};

fn values() -> Vec<f64> {
    (0..128).map(|i| 250.0 + f64::from(i % 17)).collect()
}

fn config(bits: u32, bits_per_sample: u32, flags: u32) -> PipelineConfig {
    let params = simple_packing::compute_params(&values(), bits, 0).unwrap();
    PipelineConfig {
        encoding: EncodingType::SimplePacking(params),
        filter: FilterType::None,
        compression: CompressionType::Szip {
            rsi: 128,
            block_size: 16,
            flags,
            bits_per_sample,
        },
        num_values: values().len(),
        byte_order: ByteOrder::native(),
        dtype_byte_width: 8,
        swap_unit_size: 8,
        compression_backend: CompressionBackend::default(),
        intra_codec_threads: 0,
        compute_hash: false,
    }
}

fn check_refused(config: &PipelineConfig, expected: &str) {
    let data: Vec<u8> = values().iter().flat_map(|v| v.to_ne_bytes()).collect();
    let errors = [
        encode_pipeline(&data, config).err(),
        encode_pipeline_f64(&values(), config).err(),
        decode_pipeline(&[0; 64], config, true).err(),
        decode_range_pipeline(&[0; 64], config, &[0], 0, 1, true).err(),
    ];
    for error in errors {
        let error = error.expect("refused").to_string();
        assert!(error.contains(expected), "{error}");
    }
}

#[test]
fn packing_that_does_not_fill_whole_bytes_is_refused() {
    for bits in [0, 1, 12, 17, 31, 40, 64] {
        check_refused(&config(bits, bits, 8), &format!("values of {bits} bits"));
    }
}

#[test]
fn sample_width_other_than_the_packing_width_is_refused() {
    check_refused(&config(16, 32, 8), "bits_per_sample 32 does not match");
}

#[test]
fn padded_reference_intervals_are_refused() {
    check_refused(&config(16, 16, 8 | 32), "AEC_PAD_RSI (32)");
}

/// The parallel path of a 0-bit packing has no loop over the values, so the
/// finite check has to run on its own.
#[test]
fn zero_bit_packing_checks_every_value_at_any_thread_count() {
    let params = simple_packing::compute_params(&[1.0], 0, 0).unwrap();
    for (bad, expected_nan) in [(f64::NAN, true), (f64::INFINITY, false)] {
        let mut values = vec![1.0; 20_000];
        values[12_345] = bad;
        for threads in [0, 1, 2, 8] {
            let result = simple_packing::encode_with_threads(&values, &params, threads);
            match result {
                Err(PackingError::NanValue(12_345)) if expected_nan => {}
                Err(PackingError::InfiniteValue(12_345)) if !expected_nan => {}
                other => panic!("{threads} threads, {bad}: {other:?}"),
            }
        }
    }
}
