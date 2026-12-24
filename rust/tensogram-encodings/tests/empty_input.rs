// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! An array with no elements is valid input: every codec takes it and gives
//! it back.

use tensogram_encodings::pipeline::*;

fn config(
    filter: FilterType,
    compression: CompressionType,
    num_values: usize,
    width: usize,
) -> PipelineConfig {
    PipelineConfig {
        encoding: EncodingType::None,
        filter,
        compression,
        num_values,
        byte_order: ByteOrder::native(),
        dtype_byte_width: width,
        swap_unit_size: width,
        compression_backend: CompressionBackend::default(),
        intra_codec_threads: 0,
        compute_hash: false,
    }
}

/// Every codec built in, with the element width it is used at here.
fn codecs() -> Vec<(CompressionType, usize)> {
    [
        (CompressionType::None, 8),
        // Bitmask codecs: a bitmask reports an element width of 0.
        (CompressionType::Rle, 0),
        (CompressionType::Roaring, 0),
        #[cfg(any(feature = "szip", feature = "szip-pure"))]
        (
            CompressionType::Szip {
                rsi: 128,
                block_size: 16,
                flags: 8,
                bits_per_sample: 32,
            },
            4,
        ),
        #[cfg(any(feature = "zstd", feature = "zstd-pure"))]
        (CompressionType::Zstd { level: 3 }, 8),
        #[cfg(feature = "lz4")]
        (CompressionType::Lz4, 8),
        #[cfg(feature = "blosc2")]
        (
            CompressionType::Blosc2 {
                codec: Blosc2Codec::Lz4,
                clevel: 5,
                typesize: 8,
            },
            8,
        ),
        #[cfg(feature = "zfp")]
        (
            CompressionType::Zfp {
                mode: ZfpMode::FixedRate { rate: 16.0 },
            },
            8,
        ),
        #[cfg(feature = "zfp")]
        (
            CompressionType::Zfp {
                mode: ZfpMode::FixedPrecision { precision: 32 },
            },
            8,
        ),
        #[cfg(feature = "zfp")]
        (
            CompressionType::Zfp {
                mode: ZfpMode::FixedAccuracy { tolerance: 1e-6 },
            },
            8,
        ),
        #[cfg(feature = "sz3")]
        (
            CompressionType::Sz3 {
                error_bound: Sz3ErrorBound::Absolute(1e-6),
            },
            8,
        ),
        #[cfg(feature = "sz3")]
        (
            CompressionType::Sz3 {
                error_bound: Sz3ErrorBound::Relative(1e-6),
            },
            8,
        ),
        #[cfg(feature = "sz3")]
        (
            CompressionType::Sz3 {
                error_bound: Sz3ErrorBound::Psnr(90.0),
            },
            8,
        ),
    ]
    .into()
}

#[test]
fn every_codec_round_trips_an_empty_array() {
    for (compression, width) in codecs() {
        let cfg = config(FilterType::None, compression, 0, width);
        let context = format!("{:?}", cfg.compression);
        let encoded =
            encode_pipeline(&[], &cfg).unwrap_or_else(|e| panic!("{context}: encode: {e}"));
        let typed = encode_pipeline_f64(&[], &cfg)
            .unwrap_or_else(|e| panic!("{context}: typed encode: {e}"));
        assert_eq!(typed.encoded_bytes, encoded.encoded_bytes, "{context}");
        for native in [true, false] {
            let decoded = decode_pipeline(&encoded.encoded_bytes, &cfg, native)
                .unwrap_or_else(|e| panic!("{context}: decode: {e}"));
            assert!(decoded.is_empty(), "{context}: {} bytes", decoded.len());
        }
    }
}

#[test]
fn shuffled_empty_array_round_trips() {
    let cfg = config(
        FilterType::Shuffle { element_size: 8 },
        CompressionType::None,
        0,
        8,
    );
    let encoded = encode_pipeline(&[], &cfg).unwrap();
    assert!(
        decode_pipeline(&encoded.encoded_bytes, &cfg, true)
            .unwrap()
            .is_empty()
    );
}

/// The lossy codecs know how many values they should produce, so a payload
/// that cannot hold them is an error, not a short or empty result.
#[cfg(any(feature = "zfp", feature = "sz3"))]
fn check_payload_must_fit_the_array(compression: CompressionType) {
    let data: Vec<u8> = (0..64)
        .flat_map(|i| (250.0 + f64::from(i)).to_ne_bytes())
        .collect();
    let of = |num_values| config(FilterType::None, compression.clone(), num_values, 8);
    let payload = encode_pipeline(&data, &of(64)).unwrap().encoded_bytes;

    for (payload, num_values) in [(&[][..], 64), (&payload[..], 0)] {
        let result = decode_pipeline(payload, &of(num_values), true);
        assert!(
            result.is_err(),
            "{compression:?}: {} payload bytes for {num_values} values: {:?}",
            payload.len(),
            result.map(|d| d.len())
        );
    }
}

/// Input of another length than the array would give a payload that its own
/// configuration cannot decode, or decodes to other values.
#[cfg(any(feature = "zfp", feature = "sz3"))]
fn check_input_must_fit_the_array(compression: CompressionType) {
    let values: Vec<f64> = (0..64).map(|i| 250.0 + f64::from(i)).collect();
    let data: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();

    for (used, num_values) in [(0, 64), (64, 0), (64, 63), (63, 64)] {
        let cfg = config(FilterType::None, compression.clone(), num_values, 8);
        assert!(
            encode_pipeline(&data[..used * 8], &cfg).is_err(),
            "{compression:?}: {used} values accepted for an array of {num_values}"
        );
        assert!(
            encode_pipeline_f64(&values[..used], &cfg).is_err(),
            "{compression:?}: {used} typed values accepted for an array of {num_values}"
        );
    }
}

#[cfg(feature = "zfp")]
#[test]
fn zfp_refuses_input_that_does_not_fit_the_array() {
    check_input_must_fit_the_array(CompressionType::Zfp {
        mode: ZfpMode::FixedRate { rate: 16.0 },
    });
}

#[cfg(feature = "sz3")]
#[test]
fn sz3_refuses_input_that_does_not_fit_the_array() {
    check_input_must_fit_the_array(CompressionType::Sz3 {
        error_bound: Sz3ErrorBound::Absolute(1e-6),
    });
}

#[cfg(feature = "zfp")]
#[test]
fn zfp_refuses_a_payload_that_does_not_fit_the_array() {
    check_payload_must_fit_the_array(CompressionType::Zfp {
        mode: ZfpMode::FixedRate { rate: 16.0 },
    });
}

#[cfg(feature = "sz3")]
#[test]
fn sz3_refuses_a_payload_that_does_not_fit_the_array() {
    check_payload_must_fit_the_array(CompressionType::Sz3 {
        error_bound: Sz3ErrorBound::Absolute(1e-6),
    });
}

/// An SZ3 stream records its own length, which must be the array's.
#[cfg(feature = "sz3")]
#[test]
fn sz3_refuses_a_stream_of_another_length() {
    let data: Vec<u8> = (0..64)
        .flat_map(|i| (250.0 + f64::from(i)).to_ne_bytes())
        .collect();
    let compression = CompressionType::Sz3 {
        error_bound: Sz3ErrorBound::Absolute(1e-6),
    };
    let of = |num_values| config(FilterType::None, compression.clone(), num_values, 8);
    let payload = encode_pipeline(&data, &of(64)).unwrap().encoded_bytes;

    for num_values in [1, 63, 65] {
        let result = decode_pipeline(&payload, &of(num_values), true);
        assert!(
            result.is_err(),
            "64 values accepted as {num_values}: {:?}",
            result.map(|d| d.len())
        );
    }
}
