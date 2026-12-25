// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! SZ3 reports faults by throwing C++ exceptions.  A damaged payload is an
//! error of the pipeline: an exception that crossed into Rust would end the
//! process, and this test program with it.

#![cfg(feature = "sz3")]

use tensogram_encodings::pipeline::{
    ByteOrder, CompressionBackend, CompressionType, EncodingType, FilterType, PipelineConfig,
    Sz3ErrorBound, decode_pipeline,
};

/// The payload that the fuzz target `fuzz_codec_decode` found, for 65536
/// float64 values: its input without the two bytes that select SZ3 and the
/// number of values.  The magic number of the stream is 0, on which SZ3 throws.
const FOUND_BY_FUZZING: [u8; 96] = [
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0xff, 0x32, 0x01, 0x04, 0x40, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x32, 0x01, 0x04, 0x40,
    0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x0b,
];

#[test]
fn the_payload_found_by_fuzzing_is_an_error() {
    let config = PipelineConfig {
        encoding: EncodingType::None,
        filter: FilterType::None,
        compression: CompressionType::Sz3 {
            error_bound: Sz3ErrorBound::Absolute(1e-3),
        },
        num_values: 1 << 16,
        byte_order: ByteOrder::Little,
        dtype_byte_width: 8,
        swap_unit_size: 8,
        compression_backend: CompressionBackend::default(),
        intra_codec_threads: 0,
        compute_hash: false,
    };

    let error = decode_pipeline(&FOUND_BY_FUZZING, &config, true).expect_err("damaged");

    assert!(
        error.to_string().contains("magic number mismatch"),
        "{error}"
    );
}
