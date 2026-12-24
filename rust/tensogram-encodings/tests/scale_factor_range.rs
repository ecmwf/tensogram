// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! The accepted range of the two scale factors of `simple_packing`.
//!
//! Descriptors may hold any `i32`, so every value must give either a result or
//! a structured error: never a panic, a wrapped number or an infinity.

use tensogram_encodings::pipeline::{
    CompressionBackend, decode_pipeline, decode_range_pipeline, encode_pipeline,
};
use tensogram_encodings::simple_packing::{
    MAX_REASONABLE_BINARY_SCALE, MAX_REASONABLE_DECIMAL_SCALE, PackingError, SimplePackingParams,
    compute_params, compute_params_f32, decode, decode_range, decode_with_threads, encode,
    encode_with_threads, validate_params,
};
use tensogram_encodings::{ByteOrder, CompressionType, EncodingType, FilterType, PipelineConfig};

fn params(bits: u32, reference: f64, binary: i32, decimal: i32) -> SimplePackingParams {
    SimplePackingParams {
        reference_value: reference,
        binary_scale_factor: binary,
        decimal_scale_factor: decimal,
        bits_per_value: bits,
    }
}

fn config(encoding: EncodingType, num_values: usize, width: usize) -> PipelineConfig {
    PipelineConfig {
        encoding,
        filter: FilterType::None,
        compression: CompressionType::None,
        num_values,
        byte_order: ByteOrder::Little,
        dtype_byte_width: width,
        swap_unit_size: width,
        compression_backend: CompressionBackend::default(),
        intra_codec_threads: 0,
        compute_hash: false,
    }
}

/// The field a refusal of the parameters names.
fn refused_field<T: std::fmt::Debug>(result: Result<T, PackingError>) -> &'static str {
    match result {
        Err(PackingError::InvalidParams { field, .. }) => field,
        other => panic!("expected InvalidParams, got {other:?}"),
    }
}

/// Encoding, full decoding and range decoding all refuse `params`, naming
/// `field`.
fn assert_refused_everywhere(params: &SimplePackingParams, field: &'static str) {
    let case = format!("{params:?}");
    assert_eq!(refused_field(encode(&[1.0, 2.0], params)), field, "{case}");
    let packed = vec![1u8; (2 * params.bits_per_value).div_ceil(8) as usize];
    assert_eq!(refused_field(decode(&packed, 2, params)), field, "{case}");
    assert_eq!(
        refused_field(decode_range(&packed, 0, 1, params)),
        field,
        "{case}"
    );
    for (encoding, width) in [
        (EncodingType::SimplePacking(params.clone()), 8),
        (EncodingType::SimplePackingFloat32(params.clone()), 4),
    ] {
        let cfg = config(encoding, 2, width);
        let data = vec![0u8; 2 * width];
        for result in [
            encode_pipeline(&data, &cfg).map(|_| ()),
            decode_pipeline(&packed, &cfg, false).map(|_| ()),
            decode_range_pipeline(&packed, &cfg, &[], 0, 1, false).map(|_| ()),
        ] {
            let error = result.unwrap_err().to_string();
            assert!(error.contains(field), "{case}: {error}");
        }
    }
}

#[test]
fn the_accepted_ranges_cover_the_powers_that_float64_can_hold() {
    assert_eq!(MAX_REASONABLE_BINARY_SCALE, 1023);
    assert_eq!(MAX_REASONABLE_DECIMAL_SCALE, 308);
    for (base, max) in [
        (2f64, MAX_REASONABLE_BINARY_SCALE),
        (10f64, MAX_REASONABLE_DECIMAL_SCALE),
    ] {
        for power in [base.powi(max), base.powi(-max)] {
            assert!(power.is_finite() && power > 0.0, "{base}^±{max}");
        }
    }
}

#[test]
fn decimal_scale_factors_out_of_range_are_refused() {
    for decimal in [i32::MIN, i32::MIN + 1, -309, 309, i32::MAX] {
        for bits in [1u32, 16] {
            assert_refused_everywhere(&params(bits, 0.0, 0, decimal), "decimal_scale_factor");
            assert_eq!(
                refused_field(compute_params(&[1.0, 2.0], bits, decimal)),
                "decimal_scale_factor"
            );
            assert_eq!(
                refused_field(compute_params_f32(&[1.0, 2.0], bits, decimal)),
                "decimal_scale_factor"
            );
            assert_eq!(
                refused_field(compute_params(&[], bits, decimal)),
                "decimal_scale_factor"
            );
        }
    }
}

#[test]
fn binary_scale_factors_out_of_range_are_refused() {
    for binary in [i32::MIN, i32::MIN + 1, -1024, 1024, i32::MAX] {
        for bits in [1u32, 16] {
            assert_refused_everywhere(&params(bits, 0.0, binary, 0), "binary_scale_factor");
        }
    }
}

#[test]
fn factors_whose_step_is_infinite_or_zero_are_refused() {
    // Each factor is in range; 2^E * 10^-D or its inverse is not a number
    // that float64 holds.
    for (binary, decimal) in [(1000, -308), (-1000, 308), (1023, -1), (-1023, 1)] {
        assert_refused_everywhere(&params(16, 0.0, binary, decimal), "binary_scale_factor");
    }
}

#[test]
fn scale_factors_take_no_part_in_a_constant_field() {
    // With no packed bits every value is the reference value.
    for (binary, decimal) in [
        (0, i32::MIN),
        (0, i32::MAX),
        (i32::MIN, 0),
        (i32::MAX, i32::MIN),
        (1000, -308),
        (0, 400),
    ] {
        let p = params(0, 2.5, binary, decimal);
        assert_eq!(encode(&[2.5; 3], &p).unwrap(), [0u8; 0], "{p:?}");
        assert_eq!(decode(&[], 3, &p).unwrap(), [2.5; 3], "{p:?}");
        assert_eq!(decode_with_threads(&[], 3, &p, 4).unwrap(), [2.5; 3]);
        assert_eq!(decode_range(&[], 0, 2, &p).unwrap(), [2.5; 2], "{p:?}");
        for (encoding, width) in [
            (EncodingType::SimplePacking(p.clone()), 8),
            (EncodingType::SimplePackingFloat32(p.clone()), 4),
        ] {
            let cfg = config(encoding, 3, width);
            assert_eq!(decode_pipeline(&[], &cfg, false).unwrap().len(), 3 * width);
            let range = decode_range_pipeline(&[], &cfg, &[], 1, 2, false).unwrap();
            assert_eq!(range.len(), 2 * width);
        }
        let computed = compute_params(&[2.5; 3], 0, decimal).unwrap();
        assert_eq!(computed.decimal_scale_factor, decimal);
        assert_eq!(decode(&[], 3, &computed).unwrap(), [2.5; 3]);
    }
}

#[test]
fn params_can_be_checked_without_a_payload() {
    assert!(validate_params(&params(16, 0.0, 0, 0)).is_ok());
    assert!(matches!(
        validate_params(&params(65, 0.0, 0, 0)),
        Err(PackingError::BitsPerValueTooLarge(65))
    ));
    assert_eq!(
        refused_field(validate_params(&params(16, f64::NAN, 0, 0))),
        "reference_value"
    );
    assert_eq!(
        refused_field(validate_params(&params(16, 0.0, 0, 309))),
        "decimal_scale_factor"
    );
}

#[test]
fn zero_and_the_extreme_accepted_factors_work() {
    for (binary, decimal) in [
        (0, 0),
        (1023, 0),
        (-1023, 0),
        (0, 308),
        (0, -308),
        (1023, 308),
        (-1023, -308),
    ] {
        // Every packed integer is zero, so every value is the reference value.
        let p = params(16, 0.0, binary, decimal);
        let packed = encode(&[0.0, 0.0], &p).unwrap();
        assert_eq!(decode(&packed, 2, &p).unwrap(), [0.0, 0.0], "{p:?}");
        assert_eq!(decode_range(&packed, 16, 1, &p).unwrap(), [0.0], "{p:?}");
    }
}

#[test]
fn a_decoded_value_that_overflows_is_an_error() {
    // 2^1023 * 1 is a float64; 2^1023 * 2 is not.
    let p = params(16, 0.0, 1023, 0);
    assert_eq!(
        decode(&[0, 1], 1, &p).unwrap(),
        [2f64.powi(1023)],
        "the largest packed integer overflowing does not matter by itself"
    );
    for result in [
        decode(&[0, 1, 0, 2], 2, &p),
        decode_range(&[0, 1, 0, 2], 0, 2, &p),
    ] {
        assert!(
            matches!(result, Err(PackingError::NotFinite { index: 1, .. })),
            "{result:?}"
        );
    }
    // The threaded paths report it too.
    let n = 20_000;
    let packed: Vec<u8> = (0..n).flat_map(|_| [0u8, 2]).collect();
    assert!(matches!(
        decode_with_threads(&packed, n, &p, 4),
        Err(PackingError::NotFinite { .. })
    ));
    // A large reference value can overflow with a modest scale.
    let p = params(8, f64::MAX, 1000, 0);
    assert!(matches!(
        decode(&[255], 1, &p),
        Err(PackingError::NotFinite { index: 0, .. })
    ));
}

#[test]
fn a_non_finite_reference_value_is_refused_by_the_decoders() {
    for reference in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for bits in [0u32, 8] {
            let p = params(bits, reference, 0, 0);
            assert_eq!(refused_field(decode(&[0], 1, &p)), "reference_value");
            assert_eq!(
                refused_field(decode_range(&[0], 0, 1, &p)),
                "reference_value"
            );
        }
    }
}

#[test]
fn the_encoder_does_not_write_values_that_overflow_on_reading() {
    // Given parameters.
    let p = params(16, 0.0, 1023, 0);
    let data = [0.0, f64::MAX];
    assert!(matches!(
        encode(&data, &p),
        Err(PackingError::OutsideFloat64Range { .. })
    ));
    let many: Vec<f64> = (0..20_000).map(|i| f64::from(i % 2) * f64::MAX).collect();
    assert!(matches!(
        encode_with_threads(&many, &p, 4),
        Err(PackingError::OutsideFloat64Range { .. })
    ));
    // Computed parameters: the grid of 2 bits lifts the largest value to 2^1024.
    let computed = compute_params(&data, 2, 0).unwrap();
    assert_eq!(computed.binary_scale_factor, 1023);
    assert!(matches!(
        encode(&data, &computed),
        Err(PackingError::OutsideFloat64Range { .. })
    ));
}

#[test]
fn computed_parameters_cover_the_float64_range() {
    for values in [
        [0.0, 1e300],
        [-8e307, 8e307],
        [0.0, 1e-300],
        [1e-300, 2e-300],
    ] {
        let p = compute_params(&values, 16, 0).unwrap();
        let packed = encode(&values, &p).unwrap();
        let decoded = decode(&packed, 2, &p).unwrap();
        let step = 2f64.powi(p.binary_scale_factor);
        for (&value, &out) in values.iter().zip(&decoded) {
            assert!(out.is_finite(), "{values:?}");
            assert!((out - value).abs() <= step, "{values:?}: {out}");
        }
    }
}

#[test]
fn computed_parameters_reach_the_largest_float64_or_refuse_it() {
    for values in [[0.0, f64::MAX], [f64::MIN, 0.0]] {
        // 53 bits hit both ends exactly.
        let p = compute_params(&values, 53, 0).unwrap();
        let packed = encode(&values, &p).unwrap();
        assert_eq!(decode(&packed, 2, &p).unwrap(), values);
        // The grid of 16 bits lifts an end to 2^1024: no unreadable payload.
        let p = compute_params(&values, 16, 0).unwrap();
        let result = encode(&values, &p);
        match result {
            Ok(packed) => assert!(
                decode(&packed, 2, &p)
                    .unwrap()
                    .iter()
                    .all(|v| v.is_finite())
            ),
            Err(error) => assert!(
                matches!(error, PackingError::OutsideFloat64Range { .. }),
                "{error}"
            ),
        }
    }
    let p = compute_params(&[0.0, f64::MAX], 16, 0).unwrap();
    assert!(encode(&[0.0, f64::MAX], &p).is_err());
}

#[test]
fn a_range_too_narrow_for_the_bits_is_refused_and_not_coarsened() {
    let too_narrow = |values: [f64; 2], bits, decimal| {
        let result = compute_params(&values, bits, decimal);
        assert!(
            matches!(
                result,
                Err(PackingError::UnpackableRange { .. }
                    | PackingError::InvalidParams {
                        field: "binary_scale_factor",
                        ..
                    })
            ),
            "{values:?} bits={bits} D={decimal}: {result:?}"
        );
    };
    let smallest = f64::from_bits(1);
    for bits in [1u32, 16, 64] {
        too_narrow([0.0, smallest], bits, 0);
    }
    too_narrow([0.0, 1e-305], 16, 0);
    // The step must be a float64 whatever the decimal scale factor.
    too_narrow([0.0, 1e-308], 16, 308);
    // Fewer bits need a wider step, which is accepted.
    let p = compute_params(&[0.0, 1e-305], 1, 0).unwrap();
    let packed = encode(&[0.0, 1e-305], &p).unwrap();
    let decoded = decode(&packed, 2, &p).unwrap();
    assert!((decoded[1] - 1e-305).abs() <= 2f64.powi(p.binary_scale_factor));
}

#[test]
fn computed_parameters_that_would_be_infinite_or_zero_are_refused() {
    // The range of the data times 10^D: infinite, then zero.
    for (values, decimal) in [
        ([0.0, 100.0], 308),
        ([0.0, 1e-30], -308),
        ([-f64::MAX, f64::MAX], 0),
    ] {
        let result = compute_params(&values, 16, decimal);
        assert!(
            matches!(result, Err(PackingError::UnpackableRange { .. })),
            "{values:?} D={decimal}: {result:?}"
        );
    }
    assert!(matches!(
        compute_params_f32(&[0.0, 100.0], 16, 308),
        Err(PackingError::UnpackableRange { .. })
    ));
    // 1 bit for the whole positive range would need a step of 2^1024.
    assert_eq!(
        refused_field(compute_params(&[0.0, f64::MAX], 1, 0)),
        "binary_scale_factor"
    );
    // A constant field has no range to lose.
    for decimal in [-308, 0, 308] {
        let p = compute_params(&[42.0; 4], 16, decimal).unwrap();
        assert_eq!(p.binary_scale_factor, 0);
        let packed = encode(&[42.0; 4], &p).unwrap();
        assert_eq!(decode(&packed, 4, &p).unwrap(), [42.0; 4]);
    }
}
