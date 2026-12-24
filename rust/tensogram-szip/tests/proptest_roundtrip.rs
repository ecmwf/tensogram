// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! Property-based tests for the pure-Rust AEC/SZIP codec.
//!
//! Uses proptest to generate arbitrary valid (params, data) pairs and
//! verifies roundtrip correctness across the full parameter space.

use proptest::prelude::*;
use proptest::strategy::ValueTree;
use tensogram_szip::{
    AEC_DATA_MSB, AEC_DATA_PREPROCESS, AEC_DATA_SIGNED, AEC_RESTRICTED, AecParams, aec_compress,
    aec_compress_no_offsets, aec_decompress,
};

// ── Strategies ──────────────────────────────────────────────────────────────

fn arb_params() -> impl Strategy<Value = AecParams> {
    (
        1u32..=32,
        prop::sample::select(vec![8u32, 16, 32, 64]),
        1u32..=128,
    )
        .prop_flat_map(|(bps, block_size, rsi)| {
            let mut possible_flags: Vec<u32> = vec![0, AEC_DATA_PREPROCESS];
            if bps > 1 {
                possible_flags.push(AEC_DATA_PREPROCESS | AEC_DATA_MSB);
                possible_flags.push(AEC_DATA_PREPROCESS | AEC_DATA_SIGNED);
            }
            if bps <= 4 {
                possible_flags.push(AEC_DATA_PREPROCESS | AEC_RESTRICTED);
            }
            prop::sample::select(possible_flags).prop_map(move |flags| AecParams {
                bits_per_sample: bps,
                block_size,
                rsi,
                flags,
            })
        })
}

fn arb_data(params: &AecParams) -> impl Strategy<Value = Vec<u8>> + use<> {
    let bps = params.bits_per_sample;
    let msb = params.flags & AEC_DATA_MSB != 0;
    let byte_width = {
        let nbytes = (bps as usize).div_ceil(8);
        if nbytes == 3 { 3 } else { nbytes }
    };
    let mask = if bps == 32 {
        u32::MAX
    } else {
        (1u32 << bps) - 1
    };

    // Generate 1..512 sample values, each within the valid range
    prop::collection::vec(0u32..=mask, 1..512).prop_map(move |samples| {
        let mut out = Vec::with_capacity(samples.len() * byte_width);
        for val in &samples {
            match byte_width {
                1 => out.push(*val as u8),
                2 if msb => out.extend_from_slice(&(*val as u16).to_be_bytes()),
                2 => out.extend_from_slice(&(*val as u16).to_le_bytes()),
                3 if msb => {
                    out.push((*val >> 16) as u8);
                    out.push((*val >> 8) as u8);
                    out.push(*val as u8);
                }
                3 => {
                    out.push(*val as u8);
                    out.push((*val >> 8) as u8);
                    out.push((*val >> 16) as u8);
                }
                4 if msb => out.extend_from_slice(&val.to_be_bytes()),
                4 => out.extend_from_slice(&val.to_le_bytes()),
                _ => unreachable!(),
            }
        }
        out
    })
}

/// What decoding gives back: the input, except that signed preprocessed
/// samples come out sign-extended into their containers, as from libaec.
fn decoded_form(data: &[u8], params: &AecParams) -> Vec<u8> {
    let flags = params.flags;
    if flags & AEC_DATA_SIGNED == 0 || flags & AEC_DATA_PREPROCESS == 0 {
        return data.to_vec();
    }
    let width = (params.bits_per_sample as usize).div_ceil(8);
    let msb = flags & AEC_DATA_MSB != 0;
    let unused = 32 - params.bits_per_sample;
    data.chunks_exact(width)
        .flat_map(|container| {
            let mut word = [0; 4];
            if msb {
                word[4 - width..].copy_from_slice(container);
            } else {
                word[..width].copy_from_slice(container);
            }
            let raw = if msb {
                u32::from_be_bytes(word)
            } else {
                u32::from_le_bytes(word)
            };
            let extended = ((raw << unused) as i32) >> unused;
            if msb {
                extended.to_be_bytes()[4 - width..].to_vec()
            } else {
                extended.to_le_bytes()[..width].to_vec()
            }
        })
        .collect()
}

// ── Property tests ──────────────────────────────────────────────────────────

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn roundtrip(params in arb_params()) {
        let data_strategy = arb_data(&params);
        let mut runner = proptest::test_runner::TestRunner::new(ProptestConfig::with_cases(1));
        let data = data_strategy.new_tree(&mut runner).unwrap().current();

        let (compressed, _) = aec_compress(&data, &params)?;
        let decompressed = aec_decompress(&compressed, data.len(), &params)?;
        prop_assert_eq!(decompressed, decoded_form(&data, &params));
    }

    #[test]
    fn no_offsets_matches(params in arb_params()) {
        let data_strategy = arb_data(&params);
        let mut runner = proptest::test_runner::TestRunner::new(ProptestConfig::with_cases(1));
        let data = data_strategy.new_tree(&mut runner).unwrap().current();

        let (with_offsets, _) = aec_compress(&data, &params)?;
        let without_offsets = aec_compress_no_offsets(&data, &params)?;
        prop_assert_eq!(with_offsets, without_offsets);
    }

    #[test]
    fn constant_roundtrip(params in arb_params(), sample_val in 0u32..1000) {
        let bps = params.bits_per_sample;
        let mask = if bps == 32 { u32::MAX } else { (1u32 << bps) - 1 };
        let val = sample_val & mask;
        let msb = params.flags & AEC_DATA_MSB != 0;
        let byte_width = {
            let nbytes = (bps as usize).div_ceil(8);
            if nbytes == 3 { 3 } else { nbytes }
        };

        let n_samples = 128;
        let mut data = Vec::with_capacity(n_samples * byte_width);
        for _ in 0..n_samples {
            match byte_width {
                1 => data.push(val as u8),
                2 if msb => data.extend_from_slice(&(val as u16).to_be_bytes()),
                2 => data.extend_from_slice(&(val as u16).to_le_bytes()),
                3 if msb => {
                    data.push((val >> 16) as u8);
                    data.push((val >> 8) as u8);
                    data.push(val as u8);
                }
                3 => {
                    data.push(val as u8);
                    data.push((val >> 8) as u8);
                    data.push((val >> 16) as u8);
                }
                4 if msb => data.extend_from_slice(&val.to_be_bytes()),
                4 => data.extend_from_slice(&val.to_le_bytes()),
                _ => unreachable!(),
            }
        }

        let (compressed, _) = aec_compress(&data, &params)?;
        let decompressed = aec_decompress(&compressed, data.len(), &params)?;
        prop_assert_eq!(decompressed, decoded_form(&data, &params));
    }
}
