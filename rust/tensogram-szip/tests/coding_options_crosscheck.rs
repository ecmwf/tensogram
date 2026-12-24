// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! Check bytes on all four writer/reader paths and read the coding-option
//! headers to prove the chosen inputs actually exercise each option.

use libaec_sys::{AEC_OK, aec_buffer_decode, aec_buffer_encode, aec_stream};
use tensogram_szip::{
    AEC_DATA_3BYTE, AEC_DATA_MSB, AEC_DATA_PREPROCESS, AEC_DATA_SIGNED, AecParams, aec_compress,
    aec_decompress,
};

fn libaec(input: &[u8], capacity: usize, params: &AecParams, encode: bool) -> Vec<u8> {
    let mut output = vec![0; capacity];
    // SAFETY: libaec initializes the zeroed stream's private state itself.
    let mut stream: aec_stream = unsafe { std::mem::zeroed() };
    stream.next_in = input.as_ptr();
    stream.avail_in = input.len();
    stream.next_out = output.as_mut_ptr();
    stream.avail_out = output.len();
    stream.bits_per_sample = params.bits_per_sample;
    stream.block_size = params.block_size;
    stream.rsi = params.rsi;
    stream.flags = params.flags
        | if (17..=24).contains(&params.bits_per_sample) {
            AEC_DATA_3BYTE
        } else {
            0
        };
    // SAFETY: the buffers are live and their lengths match the stream.
    let rc = unsafe {
        if encode {
            aec_buffer_encode(&mut stream)
        } else {
            aec_buffer_decode(&mut stream)
        }
    };
    assert_eq!(rc, AEC_OK as i32, "encode={encode}, {params:?}");
    if encode {
        assert_eq!(stream.avail_in, 0, "{params:?}");
        assert_ne!(stream.avail_out, 0, "{params:?}");
    }
    output.truncate(output.len() - stream.avail_out);
    output
}

fn crosscheck(data: &[u8], params: &AecParams) -> [Vec<u8>; 2] {
    let streams = [
        libaec(data, data.len() * 2 + 256, params, true),
        aec_compress(data, params).unwrap().0,
    ];
    for (writer, stream) in ["libaec", "Rust"].into_iter().zip(&streams) {
        assert!(
            libaec(stream, data.len(), params, false) == data,
            "{writer} → libaec, {params:?}"
        );
        assert!(
            aec_decompress(stream, data.len(), params).unwrap() == data,
            "{writer} → Rust, {params:?}"
        );
    }
    streams
}

#[test]
fn all_coding_options_are_interoperable() {
    let params = AecParams {
        bits_per_sample: 32,
        block_size: 64,
        rsi: 1,
        flags: 0,
    };
    // IDs 1..30 are sample splitting with k=0..29. k=0 is the
    // fundamental sequence option. Alternating either side of 2^k
    // makes the ID independent of a neighbouring k's cost.
    for k in 0..=29 {
        let data: Vec<u8> = (0..64)
            .flat_map(|i| {
                let value = if k == 0 {
                    1u32
                } else if i % 2 == 0 {
                    (1 << k) - 1
                } else {
                    (2 << k) - 1
                };
                value.to_le_bytes()
            })
            .collect();
        for stream in crosscheck(&data, &params) {
            assert_eq!(stream[0] >> 3, k + 1, "split k={k}");
        }
    }

    let uncomp: Vec<u8> = (0..64)
        .flat_map(|i| if i % 2 == 0 { 0 } else { u32::MAX }.to_le_bytes())
        .collect();
    for stream in crosscheck(&uncomp, &params) {
        assert_eq!(stream[0] >> 3, 31, "uncompressed");
    }

    let mut second_extension = [0; 64 * 4];
    second_extension[3 * 4] = 1;
    for stream in crosscheck(&second_extension, &params) {
        assert_eq!(stream[0] >> 2, 1, "second extension");
    }
    for stream in crosscheck(&[0; 64 * 4], &params) {
        assert_eq!(stream[0] >> 2, 0, "zero block");
    }
}

#[test]
fn second_extension_pairs_begin_at_the_reference_sample() {
    let data = [40, 39, 39, 39, 39, 39, 39, 39];
    let params = AecParams {
        bits_per_sample: 8,
        block_size: 8,
        rsi: 1,
        flags: AEC_DATA_PREPROCESS,
    };
    let [libaec_stream, _] = crosscheck(&data, &params);
    assert_eq!(
        libaec_stream[0] >> 4,
        1,
        "second extension in reference block"
    );
}

#[test]
fn zero_runs_cross_segments_and_reference_intervals() {
    let params = AecParams {
        bits_per_sample: 8,
        block_size: 8,
        rsi: 127,
        flags: AEC_DATA_PREPROCESS,
    };
    let block = params.block_size as usize;
    let interval = block * params.rsi as usize;
    let mut data = vec![40; 3 * interval + 3];
    for pos in [
        block,
        64 * block - 1,
        64 * block,
        interval,
        2 * interval + 1,
    ] {
        data[pos] = 41;
    }
    crosscheck(&data, &params);
}

#[test]
fn every_sample_width_crosses_partial_blocks_in_both_byte_orders() {
    for bits in 1..=32u32 {
        let width = bits.div_ceil(8) as usize;
        let mask = u32::MAX >> (32 - bits);
        for flags in [
            0,
            AEC_DATA_MSB,
            AEC_DATA_PREPROCESS,
            AEC_DATA_MSB | AEC_DATA_PREPROCESS,
        ] {
            let params = AecParams {
                bits_per_sample: bits,
                block_size: 8,
                rsi: 3,
                flags,
            };
            let mut seed = 0x9e37_79b9_u32;
            let mut data = Vec::new();
            for _ in 0..51 {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                let sample = seed & mask;
                if flags & AEC_DATA_MSB == 0 {
                    data.extend_from_slice(&sample.to_le_bytes()[..width]);
                } else {
                    data.extend_from_slice(&sample.to_be_bytes()[4 - width..]);
                }
            }
            crosscheck(&data, &params);
        }
    }
}

#[test]
fn libaec_restricted_option_flag_does_not_change_samples_across_backends() {
    let params = AecParams {
        bits_per_sample: 3,
        block_size: 8,
        rsi: 1,
        flags: libaec_sys::AEC_RESTRICTED,
    };
    crosscheck(&[4], &params);
}

#[test]
fn flag_128_does_not_silently_change_the_sample() {
    let params = AecParams {
        bits_per_sample: 2,
        block_size: 8,
        rsi: 1,
        flags: 128,
    };
    let data = [1];
    let stream = libaec(&data, 256, &params, true);
    // An unsupported flag may be rejected, but must not produce wrong values.
    if let Ok(decoded) = aec_decompress(&stream, data.len(), &params) {
        assert_eq!(decoded, data);
    }
}

#[test]
fn signed_sub_byte_sample_has_same_decoded_value_as_libaec() {
    let params = AecParams {
        bits_per_sample: 1,
        block_size: 8,
        rsi: 1,
        flags: AEC_DATA_SIGNED | AEC_DATA_PREPROCESS,
    };
    // Encode -1 as a one-bit value with the unused bits clear.
    let data = [1];
    let streams = [
        libaec(&data, 256, &params, true),
        aec_compress(&data, &params).unwrap().0,
    ];
    for stream in streams {
        let c = libaec(&stream, 1, &params, false);
        let rust = aec_decompress(&stream, 1, &params).unwrap();
        assert_eq!(i8::from_ne_bytes([c[0]]), -1);
        assert_eq!(i8::from_ne_bytes([rust[0]]), -1);
    }
}
