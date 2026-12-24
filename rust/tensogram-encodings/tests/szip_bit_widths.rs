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
    for bits in [1, 12, 17, 31, 40, 64] {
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

#[test]
fn restricted_coding_options_are_refused() {
    check_refused(&config(16, 16, 8 | 16), "AEC_RESTRICTED (16)");
}

/// libaec defines no flag 128 and ignores it.
#[test]
fn flag_128_has_no_effect() {
    let data: Vec<u8> = values().iter().flat_map(|v| v.to_ne_bytes()).collect();
    for bits in [8, 16, 24, 32] {
        let without = config(bits, bits, 8);
        let with = config(bits, bits, 8 | 128);
        let encoded = encode_pipeline(&data, &with).unwrap().encoded_bytes;
        assert!(
            encoded == encode_pipeline(&data, &without).unwrap().encoded_bytes,
            "{bits} bits"
        );
        assert!(
            decode_pipeline(&encoded, &with, true).unwrap()
                == decode_pipeline(&encoded, &without, true).unwrap(),
            "{bits} bits"
        );
    }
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

/// Unencoded elements of `width` bytes, optionally shuffled, as `len` bytes.
fn plain(width: usize, len: usize, shuffle: bool, bits_per_sample: u32) -> PipelineConfig {
    PipelineConfig {
        encoding: EncodingType::None,
        filter: if shuffle {
            FilterType::Shuffle {
                element_size: width,
            }
        } else {
            FilterType::None
        },
        num_values: len / width,
        dtype_byte_width: width,
        swap_unit_size: width,
        ..config(16, bits_per_sample, 8)
    }
}

/// szip reads `bits_per_sample` bits of each sample and drops the rest: the
/// width it is told must be the width of what it is given.
#[test]
fn sample_width_other_than_the_input_width_is_refused() {
    let data: Vec<u8> = (0..=255).cycle().take(960).collect();
    for (width, shuffle, expected) in [
        (1, false, 8),
        (2, false, 16),
        (4, false, 32),
        (2, true, 8),
        (4, true, 8),
        (8, true, 8),
    ] {
        for bits in [4, 8, 12, 16, 20, 24, 32] {
            let config = plain(width, data.len(), shuffle, bits);
            let context = format!("width {width}, shuffle {shuffle}, {bits} bits");
            if bits == expected {
                let encoded = encode_pipeline(&data, &config).unwrap().encoded_bytes;
                let decoded = decode_pipeline(&encoded, &config, false).unwrap();
                assert!(decoded == data, "{context}");
                continue;
            }
            let mut errors = vec![
                encode_pipeline(&data, &config).err(),
                decode_pipeline(&[0; 64], &config, false).err(),
            ];
            // A shuffled object has no partial decoding at all.
            if !shuffle {
                errors.push(decode_range_pipeline(&[0; 64], &config, &[0], 0, 1, false).err());
            }
            for error in errors {
                let error = error
                    .unwrap_or_else(|| panic!("{context}: accepted"))
                    .to_string();
                assert!(
                    error.contains(&format!("bits_per_sample {bits}")),
                    "{context}: {error}"
                );
            }
        }
    }
}

#[test]
fn block_size_above_64_is_refused() {
    let mut config = config(16, 16, 8 | 64);
    config.compression = CompressionType::Szip {
        rsi: 128,
        block_size: 128,
        flags: 8 | 64,
        bits_per_sample: 16,
    };
    check_refused(&config, "block_size 128");
}

/// A range past the last value has no values to return, although the last
/// byte, or szip's last block, may hold padding there.
#[test]
fn range_past_the_end_of_the_array_is_refused() {
    // 125 values: 3 short of a whole block, and at 4 bits half a byte short.
    let values = &values()[..125];
    let data: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let uncompressed = PipelineConfig {
        compression: CompressionType::None,
        ..config(4, 4, 8)
    };
    for mut config in [config(16, 16, 8), uncompressed] {
        config.num_values = values.len();
        let encoded = encode_pipeline(&data, &config).unwrap();
        let offsets = encoded.block_offsets.unwrap_or_default();
        let n = config.num_values as u64;
        for (offset, count) in [(n, 1), (n - 1, 2), (0, n + 1), (u64::MAX, 2)] {
            let result = decode_range_pipeline(
                &encoded.encoded_bytes,
                &config,
                &offsets,
                offset,
                count,
                true,
            );
            assert!(result.is_err(), "({offset}, {count}) of {n} returned bytes");
        }
    }
}

// ── float32 ──────────────────────────────────────────────────────────────────

/// [`config`] with float32 elements.
fn float32_config(bits: u32, bits_per_sample: u32, flags: u32) -> PipelineConfig {
    let mut config = config(bits, bits_per_sample, flags);
    let EncodingType::SimplePacking(params) = config.encoding else {
        unreachable!("config packs float64");
    };
    config.encoding = EncodingType::SimplePackingFloat32(params);
    config.dtype_byte_width = 4;
    config.swap_unit_size = 4;
    config
}

fn float32_bytes() -> Vec<u8> {
    values()
        .iter()
        .flat_map(|&v| (v as f32).to_ne_bytes())
        .collect()
}

fn check_float32_refused(config: &PipelineConfig, expected: &str) {
    let errors = [
        encode_pipeline(&float32_bytes(), config).err(),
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
fn float32_packing_that_does_not_fill_whole_bytes_is_refused() {
    for bits in [1, 12, 17, 31, 40, 64] {
        check_float32_refused(
            &float32_config(bits, bits, 8),
            &format!("values of {bits} bits"),
        );
    }
}

#[test]
fn float32_sample_width_other_than_the_packing_width_is_refused() {
    check_float32_refused(
        &float32_config(16, 32, 8),
        "bits_per_sample 32 does not match",
    );
}

#[test]
fn float32_whole_byte_widths_round_trip_with_both_backends() {
    let backends = [CompressionBackend::Ffi, CompressionBackend::Pure];
    for bits in [8, 16, 24, 32] {
        for writer in backends {
            let mut config = float32_config(bits, bits, 8);
            config.compression_backend = writer;
            let written = encode_pipeline(&float32_bytes(), &config).unwrap();
            let offsets = written.block_offsets.unwrap();
            for reader in backends {
                config.compression_backend = reader;
                let decoded = decode_pipeline(&written.encoded_bytes, &config, true).unwrap();
                assert_eq!(decoded.len(), float32_bytes().len(), "{bits} bits");
                for (value, bytes) in values().iter().zip(decoded.chunks_exact(4)) {
                    let out = f32::from_ne_bytes(bytes.try_into().unwrap());
                    let step = 17.0 / f64::from((1u32 << bits.min(16)) - 1) * 2.0;
                    assert!(
                        (f64::from(out) - value).abs() <= step,
                        "{bits} bits: {value} -> {out}"
                    );
                }
                let range =
                    decode_range_pipeline(&written.encoded_bytes, &config, &offsets, 10, 20, true)
                        .unwrap();
                assert_eq!(range, decoded[40..120], "{bits} bits");
            }
        }
    }
}

// ── simple_packing_aligned ───────────────────────────────────────────────────

const BACKENDS: [CompressionBackend; 2] = [CompressionBackend::Ffi, CompressionBackend::Pure];

/// [`config`] with the packed integers of `bits` bits in whole bytes.
fn aligned_config(bits: u32, flags: u32) -> PipelineConfig {
    let mut config = config(bits, bits, flags);
    let EncodingType::SimplePacking(params) = config.encoding else {
        unreachable!("config packs float64");
    };
    config.encoding = EncodingType::SimplePackingAligned(params);
    config
}

/// Each packed integer takes `ceil(bits / 8)` bytes, most significant first,
/// and stands for the value it stands for without gaps.
#[test]
fn aligned_packing_holds_each_value_in_whole_bytes() {
    let data: Vec<u8> = values().iter().flat_map(|v| v.to_ne_bytes()).collect();
    for bits in (1..=32).filter(|bits| bits % 8 != 0) {
        let dense = PipelineConfig {
            compression: CompressionType::None,
            ..config(bits, bits, 8)
        };
        let expected = decode_pipeline(
            &encode_pipeline(&data, &dense).unwrap().encoded_bytes,
            &dense,
            true,
        )
        .unwrap();
        for writer in BACKENDS {
            let mut config = aligned_config(bits, 8);
            config.compression_backend = writer;
            let written = encode_pipeline(&data, &config).unwrap();
            let offsets = written.block_offsets.unwrap();
            for reader in BACKENDS {
                config.compression_backend = reader;
                let decoded = decode_pipeline(&written.encoded_bytes, &config, true).unwrap();
                assert!(decoded == expected, "{bits} bits, {writer:?} to {reader:?}");
                let range =
                    decode_range_pipeline(&written.encoded_bytes, &config, &offsets, 100, 28, true)
                        .unwrap();
                assert!(range == expected[800..], "{bits} bits");
            }
        }
    }
}

#[test]
fn aligned_packing_is_refused_outside_its_use() {
    for bits in [0, 8, 16, 24, 32, 33, 64] {
        check_refused(&aligned_config(bits, 8), &format!("not {bits} bits"));
    }
    for compression in [CompressionType::None, CompressionType::Rle] {
        let mut config = aligned_config(12, 8);
        config.compression = compression;
        let data: Vec<u8> = values().iter().flat_map(|v| v.to_ne_bytes()).collect();
        let error = encode_pipeline(&data, &config).err().expect("refused");
        assert!(error.to_string().contains("only for compression \"szip\""));
        assert!(decode_pipeline(&[0; 256], &config, true).is_err());
        assert!(decode_range_pipeline(&[0; 256], &config, &[0], 0, 1, true).is_err());
    }
    let mut shuffled = aligned_config(12, 8);
    shuffled.filter = FilterType::Shuffle { element_size: 2 };
    let data: Vec<u8> = values().iter().flat_map(|v| v.to_ne_bytes()).collect();
    for error in [
        encode_pipeline(&data, &shuffled).err(),
        decode_pipeline(&[0; 64], &shuffled, true).err(),
    ] {
        let error = error.expect("refused").to_string();
        assert!(error.contains("filter \"none\""), "{error}");
    }
    check_refused(&aligned_config(12, 8 | 1), "AEC_DATA_SIGNED (1)");
    check_refused(&aligned_config(12, 8 | 256), "szip_flags 264");
}

/// Flags 2, 4 and 128 change nothing: 3-byte storage and the most significant
/// byte first are always in effect.
#[test]
fn aligned_packing_ignores_the_storage_flags() {
    let data: Vec<u8> = values().iter().flat_map(|v| v.to_ne_bytes()).collect();
    for bits in [7, 12, 20, 28] {
        let plain = encode_pipeline(&data, &aligned_config(bits, 8)).unwrap();
        for flags in [8 | 2, 8 | 4, 8 | 128, 8 | 2 | 4 | 128] {
            let written = encode_pipeline(&data, &aligned_config(bits, flags)).unwrap();
            assert!(
                written.encoded_bytes == plain.encoded_bytes,
                "{bits} bits, flags {flags}"
            );
        }
    }
}

/// A constant field at 0 bits has no szip stream.
#[test]
fn zero_bit_packing_makes_no_stream() {
    let params = simple_packing::compute_params(&[273.15], 0, 0).unwrap();
    let mut config = config(16, 0, 8);
    config.encoding = EncodingType::SimplePacking(params);
    let values = vec![273.15_f64; 128];
    let data: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let written = encode_pipeline(&data, &config).unwrap();
    assert!(written.encoded_bytes.is_empty());
    assert_eq!(written.block_offsets, Some(Vec::new()));
    assert_eq!(decode_pipeline(&[], &config, true).unwrap(), data);
    let range = decode_range_pipeline(&[], &config, &[], 100, 28, true).unwrap();
    assert_eq!(range, data[800..]);
    for error in [
        decode_pipeline(&[0; 4], &config, true).err(),
        decode_range_pipeline(&[0; 4], &config, &[], 0, 1, true).err(),
    ] {
        let error = error.expect("refused").to_string();
        assert!(error.contains("no szip stream"), "{error}");
    }
}
