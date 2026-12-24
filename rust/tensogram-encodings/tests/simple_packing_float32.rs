// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! `simple_packing` of float32 elements through the pipeline.

use tensogram_encodings::pipeline::{
    CompressionBackend, decode_pipeline, decode_range_pipeline, encode_pipeline,
    encode_pipeline_f64,
};
use tensogram_encodings::simple_packing::{
    self, PackingError, SimplePackingParams, compute_params, compute_params_f32,
    compute_params_f32_with_threads,
};
use tensogram_encodings::{ByteOrder, CompressionType, EncodingType, FilterType, PipelineConfig};

fn config(
    encoding: EncodingType,
    num_values: usize,
    width: usize,
    swap_unit_size: usize,
) -> PipelineConfig {
    PipelineConfig {
        encoding,
        filter: FilterType::None,
        compression: CompressionType::None,
        num_values,
        byte_order: ByteOrder::Big,
        dtype_byte_width: width,
        swap_unit_size,
        compression_backend: CompressionBackend::default(),
        intra_codec_threads: 0,
        compute_hash: false,
    }
}

fn field(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (i as f32 * 0.31).cos() * 1000.0 - 12.5)
        .collect()
}

fn widen(values: &[f32]) -> Vec<f64> {
    values.iter().map(|&v| f64::from(v)).collect()
}

fn big_endian(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_be_bytes()).collect()
}

fn params_bits(params: &SimplePackingParams) -> (u64, i32, i32, u32) {
    (
        params.reference_value.to_bits(),
        params.binary_scale_factor,
        params.decimal_scale_factor,
        params.bits_per_value,
    )
}

#[test]
fn parameters_of_float32_values_are_those_of_the_same_values_as_float64() {
    let values = field(20_000);
    for bits in [0u32, 1, 8, 12, 16, 24, 32, 64] {
        for decimal in [-1, 0, 3] {
            let expected = compute_params(&widen(&values), bits, decimal).unwrap();
            let actual = compute_params_f32(&values, bits, decimal).unwrap();
            assert_eq!(params_bits(&actual), params_bits(&expected), "bits={bits}");
            let threaded = compute_params_f32_with_threads(&values, bits, decimal, 4).unwrap();
            assert_eq!(
                params_bits(&threaded),
                params_bits(&expected),
                "bits={bits}"
            );
        }
    }
    assert!(matches!(
        compute_params_f32(&[1.0, f32::NAN], 16, 0),
        Err(PackingError::NanValue(1))
    ));
    assert!(matches!(
        compute_params_f32(&[f32::INFINITY], 16, 0),
        Err(PackingError::InfiniteValue(0))
    ));
    assert_eq!(compute_params_f32(&[], 16, 0).unwrap().reference_value, 0.0);
}

#[test]
fn float32_elements_are_read_and_written_in_every_byte_order() {
    let values = field(1000);
    let params = compute_params_f32(&values, 16, 0).unwrap();
    let cfg = config(
        EncodingType::SimplePackingFloat32(params.clone()),
        values.len(),
        4,
        4,
    );
    let packed = encode_pipeline(&big_endian(&values), &cfg)
        .unwrap()
        .encoded_bytes;
    assert_eq!(
        packed,
        simple_packing::encode(&widen(&values), &params).unwrap()
    );

    let expected: Vec<f32> = simple_packing::decode(&packed, values.len(), &params)
        .unwrap()
        .iter()
        .map(|&v| v as f32)
        .collect();
    let wire = decode_pipeline(&packed, &cfg, false).unwrap();
    assert_eq!(wire, big_endian(&expected));
    let native = decode_pipeline(&packed, &cfg, true).unwrap();
    assert_eq!(
        native,
        expected
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect::<Vec<u8>>()
    );
    let range = decode_range_pipeline(&packed, &cfg, &[], 7, 20, false).unwrap();
    assert_eq!(range, big_endian(&expected[7..27]));
}

#[test]
fn only_float32_and_float64_elements_are_packed() {
    let params = SimplePackingParams {
        reference_value: 0.0,
        binary_scale_factor: 0,
        decimal_scale_factor: 0,
        bits_per_value: 8,
    };
    let float32 = EncodingType::SimplePackingFloat32(params.clone());
    let float64 = EncodingType::SimplePacking(params);
    let data = [0u8; 16];
    for (encoding, width, swap_unit) in [
        (float64.clone(), 4, 4),
        (float64.clone(), 2, 2),
        (float64.clone(), 8, 4), // complex64
        (float64.clone(), 0, 1), // bitmask
        (float32.clone(), 8, 8),
        (float32.clone(), 2, 2),
        (float32.clone(), 4, 2),
        (float32.clone(), 1, 1),
    ] {
        let cfg = config(encoding, 16 / width.max(1), width, swap_unit);
        let packed = vec![0u8; cfg.num_values];
        let errors = [
            encode_pipeline(&data, &cfg).map(|_| ()),
            encode_pipeline_f64(&[0.0, 1.0], &cfg).map(|_| ()),
            decode_pipeline(&packed, &cfg, false).map(|_| ()),
            decode_range_pipeline(&packed, &cfg, &[], 0, 1, false).map(|_| ()),
        ];
        for result in errors {
            let error = result.unwrap_err().to_string();
            assert!(
                error.contains("float32") && error.contains("float64"),
                "width {width}, swap unit {swap_unit}: {error}"
            );
        }
    }
}

#[test]
fn typed_values_get_the_same_range_check() {
    let values = [0.0, f64::from(f32::MAX)];
    for bits in [1u32, 16] {
        let params = compute_params(&values, bits, 0).unwrap();
        let cfg = config(EncodingType::SimplePackingFloat32(params), 2, 4, 4);
        assert!(matches!(
            encode_pipeline_f64(&values, &cfg),
            Err(tensogram_encodings::pipeline::PipelineError::Encoding(
                PackingError::OutsideFloat32Range { .. }
            ))
        ));
    }
}

#[test]
fn a_decoded_value_outside_float32_is_reported_with_its_position() {
    // q = 0, 1 with R = 0 and E = 128: the second value is 2^128.
    let params = SimplePackingParams {
        reference_value: 0.0,
        binary_scale_factor: 128,
        decimal_scale_factor: 0,
        bits_per_value: 8,
    };
    let cfg = config(EncodingType::SimplePackingFloat32(params), 2, 4, 4);
    let error = decode_pipeline(&[0, 1], &cfg, false).unwrap_err();
    assert!(
        matches!(
            error,
            tensogram_encodings::pipeline::PipelineError::Encoding(
                PackingError::NotFiniteAsFloat32 { index: 1, .. }
            )
        ),
        "{error}"
    );
}
