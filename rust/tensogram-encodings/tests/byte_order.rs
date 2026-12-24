// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! The pipeline's `byte_order` contract: it is the order of the elements
//! handed to the encoder, before any filter or compression, and the order
//! of the elements a decoder returns when native order is not asked for.
//!
//! Every test runs big-endian and little-endian input, so that one of the
//! two is foreign on whatever machine runs it.

use tensogram_encodings::pipeline::*;

const BOTH_ORDERS: [ByteOrder; 2] = [ByteOrder::Big, ByteOrder::Little];

/// Element ranges for partial decoding: the start, a range across codec
/// block boundaries, and the tail.
const RANGES: [(u64, u64); 3] = [(0, 4), (125, 260), (1021, 3)];

const NUM_VALUES: usize = 1024;

fn values_f64() -> Vec<f64> {
    (0..NUM_VALUES)
        .map(|i| 273.15 + 40.0 * (i as f64 * 0.013).sin())
        .collect()
}

fn values_f32() -> Vec<f32> {
    values_f64().into_iter().map(|v| v as f32).collect()
}

fn bytes_f64(values: &[f64], order: ByteOrder) -> Vec<u8> {
    values
        .iter()
        .flat_map(|v| match order {
            ByteOrder::Big => v.to_be_bytes(),
            ByteOrder::Little => v.to_le_bytes(),
        })
        .collect()
}

fn bytes_f32(values: &[f32], order: ByteOrder) -> Vec<u8> {
    values
        .iter()
        .flat_map(|v| match order {
            ByteOrder::Big => v.to_be_bytes(),
            ByteOrder::Little => v.to_le_bytes(),
        })
        .collect()
}

fn f64_from(bytes: &[u8], order: ByteOrder) -> Vec<f64> {
    bytes
        .chunks_exact(8)
        .map(|c| {
            let a: [u8; 8] = c.try_into().unwrap();
            match order {
                ByteOrder::Big => f64::from_be_bytes(a),
                ByteOrder::Little => f64::from_le_bytes(a),
            }
        })
        .collect()
}

fn config(
    encoding: EncodingType,
    filter: FilterType,
    compression: CompressionType,
    byte_order: ByteOrder,
    width: usize,
) -> PipelineConfig {
    PipelineConfig {
        encoding,
        filter,
        compression,
        num_values: NUM_VALUES,
        byte_order,
        dtype_byte_width: width,
        swap_unit_size: width,
        compression_backend: CompressionBackend::default(),
        intra_codec_threads: 0,
        compute_hash: false,
    }
}

fn assert_close(actual: &[f64], expected: &[f64], tolerance: f64, context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: length");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tolerance,
            "{context}: element {i}: got {a}, want {e} within {tolerance}"
        );
    }
}

/// Encode float64 values in both byte orders with a lossy compressor and
/// check every decode path.
///
/// Both orders describe the same numbers, so the compressed payloads must be
/// identical, whether they come from bytes or from typed values.
#[cfg(any(feature = "zfp", feature = "sz3"))]
fn check_lossy_f64(compression: CompressionType, tolerance: f64, ranged: bool) {
    let values = values_f64();
    let mut payloads = Vec::new();

    for order in BOTH_ORDERS {
        let context = format!("{compression:?}, {order:?} input");
        let cfg = config(
            EncodingType::None,
            FilterType::None,
            compression.clone(),
            order,
            8,
        );

        let encoded = encode_pipeline(&bytes_f64(&values, order), &cfg).unwrap();
        let typed = encode_pipeline_f64(&values, &cfg).unwrap();
        assert_eq!(
            typed.encoded_bytes, encoded.encoded_bytes,
            "{context}: typed and byte entry points disagree"
        );

        let native = decode_pipeline(&encoded.encoded_bytes, &cfg, true).unwrap();
        assert_close(
            &f64_from(&native, ByteOrder::native()),
            &values,
            tolerance,
            &context,
        );

        let wire = decode_pipeline(&encoded.encoded_bytes, &cfg, false).unwrap();
        assert_close(&f64_from(&wire, order), &values, tolerance, &context);

        if ranged {
            for (offset, count) in RANGES {
                for (native_order, out_order) in [(true, ByteOrder::native()), (false, order)] {
                    let part = decode_range_pipeline(
                        &encoded.encoded_bytes,
                        &cfg,
                        &[],
                        offset,
                        count,
                        native_order,
                    )
                    .unwrap();
                    assert_close(
                        &f64_from(&part, out_order),
                        &values[offset as usize..(offset + count) as usize],
                        tolerance,
                        &format!("{context}, range ({offset}, {count}), native={native_order}"),
                    );
                }
            }
        }

        payloads.push(encoded.encoded_bytes);
    }

    assert_eq!(
        payloads[0], payloads[1],
        "{compression:?}: the payload depends on the input byte order"
    );
}

#[cfg(feature = "zfp")]
#[test]
fn zfp_fixed_rate_reads_input_in_the_declared_byte_order() {
    check_lossy_f64(
        CompressionType::Zfp {
            mode: ZfpMode::FixedRate { rate: 32.0 },
        },
        1e-4,
        true,
    );
}

#[cfg(feature = "zfp")]
#[test]
fn zfp_fixed_precision_reads_input_in_the_declared_byte_order() {
    check_lossy_f64(
        CompressionType::Zfp {
            mode: ZfpMode::FixedPrecision { precision: 40 },
        },
        1e-4,
        true,
    );
}

#[cfg(feature = "zfp")]
#[test]
fn zfp_fixed_accuracy_reads_input_in_the_declared_byte_order() {
    check_lossy_f64(
        CompressionType::Zfp {
            mode: ZfpMode::FixedAccuracy { tolerance: 1e-6 },
        },
        1e-6,
        true,
    );
}

#[cfg(feature = "sz3")]
#[test]
fn sz3_absolute_bound_reads_input_in_the_declared_byte_order() {
    check_lossy_f64(
        CompressionType::Sz3 {
            error_bound: Sz3ErrorBound::Absolute(1e-6),
        },
        1e-6,
        false,
    );
}

#[cfg(feature = "sz3")]
#[test]
fn sz3_relative_bound_reads_input_in_the_declared_byte_order() {
    // The values span less than 80, so this bound is below 8e-4 absolute.
    check_lossy_f64(
        CompressionType::Sz3 {
            error_bound: Sz3ErrorBound::Relative(1e-5),
        },
        1e-3,
        false,
    );
}

#[cfg(feature = "sz3")]
#[test]
fn sz3_psnr_bound_reads_input_in_the_declared_byte_order() {
    check_lossy_f64(
        CompressionType::Sz3 {
            error_bound: Sz3ErrorBound::Psnr(100.0),
        },
        1e-2,
        false,
    );
}

#[test]
fn simple_packing_reads_input_in_the_declared_byte_order() {
    let values = values_f64();
    let params = tensogram_encodings::simple_packing::compute_params(&values, 32, 0).unwrap();
    let mut payloads = Vec::new();

    for order in BOTH_ORDERS {
        let cfg = config(
            EncodingType::SimplePacking(params.clone()),
            FilterType::None,
            CompressionType::None,
            order,
            8,
        );
        let encoded = encode_pipeline(&bytes_f64(&values, order), &cfg).unwrap();

        let native = decode_pipeline(&encoded.encoded_bytes, &cfg, true).unwrap();
        assert_close(
            &f64_from(&native, ByteOrder::native()),
            &values,
            1e-6,
            "simple_packing native",
        );
        let wire = decode_pipeline(&encoded.encoded_bytes, &cfg, false).unwrap();
        assert_close(
            &f64_from(&wire, order),
            &values,
            1e-6,
            "simple_packing wire",
        );
        let part =
            decode_range_pipeline(&encoded.encoded_bytes, &cfg, &[], 125, 260, true).unwrap();
        assert_close(
            &f64_from(&part, ByteOrder::native()),
            &values[125..385],
            1e-6,
            "simple_packing range",
        );
        payloads.push(encoded.encoded_bytes);
    }

    assert_eq!(payloads[0], payloads[1]);
}

/// A lossless pipeline must return the input bytes in wire order and the
/// same bit patterns in native order, for float32 and float64.
fn check_lossless(
    filtered: bool,
    compression: impl Fn(usize) -> CompressionType,
    widths: &[usize],
    ranged: bool,
) {
    for &width in widths {
        for order in BOTH_ORDERS {
            let data_in = |o: ByteOrder| match width {
                4 => bytes_f32(&values_f32(), o),
                _ => bytes_f64(&values_f64(), o),
            };
            let data = data_in(order);
            let native_data = data_in(ByteOrder::native());
            let filter = if filtered {
                FilterType::Shuffle {
                    element_size: width,
                }
            } else {
                FilterType::None
            };
            let cfg = config(EncodingType::None, filter, compression(width), order, width);
            let context = format!("{:?}, width {width}, {order:?}", cfg.compression);

            let encoded = encode_pipeline(&data, &cfg).unwrap();
            let wire = decode_pipeline(&encoded.encoded_bytes, &cfg, false).unwrap();
            assert_eq!(wire, data, "{context}: wire decode");
            let native = decode_pipeline(&encoded.encoded_bytes, &cfg, true).unwrap();
            assert_eq!(native, native_data, "{context}: native decode");

            if ranged {
                let offsets = encoded.block_offsets.unwrap_or_default();
                for (offset, count) in RANGES {
                    let bytes = offset as usize * width..(offset + count) as usize * width;
                    for (native_order, expected) in [(true, &native_data), (false, &data)] {
                        let part = decode_range_pipeline(
                            &encoded.encoded_bytes,
                            &cfg,
                            &offsets,
                            offset,
                            count,
                            native_order,
                        )
                        .unwrap();
                        assert_eq!(
                            part,
                            expected[bytes.clone()],
                            "{context}: range ({offset}, {count}), native={native_order}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn uncompressed_floats_keep_their_values_in_both_byte_orders() {
    check_lossless(false, |_| CompressionType::None, &[4, 8], true);
    check_lossless(true, |_| CompressionType::None, &[4, 8], false);
}

#[cfg(any(feature = "zstd", feature = "zstd-pure"))]
#[test]
fn zstd_keeps_float_values_in_both_byte_orders() {
    let zstd = |_| CompressionType::Zstd { level: 3 };
    check_lossless(false, zstd, &[4, 8], false);
    check_lossless(true, zstd, &[4, 8], false);
}

#[cfg(feature = "lz4")]
#[test]
fn lz4_keeps_float_values_in_both_byte_orders() {
    check_lossless(false, |_| CompressionType::Lz4, &[4, 8], false);
    check_lossless(true, |_| CompressionType::Lz4, &[4, 8], false);
}

#[cfg(feature = "blosc2")]
#[test]
fn blosc2_keeps_float_values_in_both_byte_orders() {
    let blosc2 = |typesize| CompressionType::Blosc2 {
        codec: Blosc2Codec::Lz4,
        clevel: 5,
        typesize,
    };
    check_lossless(false, blosc2, &[4, 8], true);
    // A shuffled stream is a stream of single bytes to blosc2.
    check_lossless(true, |_| blosc2(1), &[4, 8], false);
}

#[cfg(any(feature = "szip", feature = "szip-pure"))]
#[test]
fn szip_keeps_float_values_in_both_byte_orders() {
    // AEC_DATA_PREPROCESS.  szip treats samples as integers, of at most 32
    // bits, so float64 goes through the shuffle filter as bytes.
    let szip = |bits_per_sample| CompressionType::Szip {
        rsi: 128,
        block_size: 16,
        flags: 8,
        bits_per_sample,
    };
    check_lossless(false, |_| szip(32), &[4], true);
    check_lossless(true, |_| szip(8), &[4, 8], false);
}
