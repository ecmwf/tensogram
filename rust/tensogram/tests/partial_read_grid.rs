// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! Every partial read gives what the complete decode gives, for parts that
//! start and end at, just before and just after the boundaries of the blocks in
//! which each codec reads.

#![cfg(all(feature = "blosc2", feature = "szip", feature = "zfp"))]

use std::collections::BTreeMap;

use ciborium::Value;
use tensogram::{
    ByteOrder, CompressionBackend, DataObjectDescriptor, DecodeOptions, Dtype, EncodeOptions,
    GlobalMetadata, decode, decode_range, encode,
};

/// Values that change slowly, so that every codec compresses them, with
/// neighbouring blocks that differ.
fn values(dtype: Dtype, count: usize) -> Vec<u8> {
    let value = |i: usize| (i / 37) % 30_011;
    match dtype {
        Dtype::Uint8 => (0..count).map(|i| (value(i) % 251) as u8).collect(),
        Dtype::Uint16 => (0..count)
            .flat_map(|i| (value(i) as u16).to_ne_bytes())
            .collect(),
        Dtype::Uint32 => (0..count)
            .flat_map(|i| (value(i) as u32).to_ne_bytes())
            .collect(),
        Dtype::Float32 => (0..count)
            .flat_map(|i| (value(i) as f32).to_ne_bytes())
            .collect(),
        _ => (0..count)
            .flat_map(|i| (250.0 + value(i) as f64 * 0.5).to_ne_bytes())
            .collect(),
    }
}

struct Case {
    compression: &'static str,
    params: Vec<(&'static str, Value)>,
    dtype: Dtype,
    /// Bits per value of `simple_packing`, or none for values as they are.
    packed: Option<u32>,
    /// The block sizes of the codec, in values.
    blocks: &'static [usize],
    count: usize,
}

/// Parts around the multiples of every block size, up to three blocks long.
fn parts(blocks: &[usize], count: usize) -> Vec<(usize, usize)> {
    let mut parts = Vec::new();
    for &block in blocks {
        let around = |at: usize| [at.saturating_sub(1), at, at + 1];
        let last = count / block;
        let starts: Vec<usize> = [0, 1, 2, 3, last.saturating_sub(1), last]
            .into_iter()
            .flat_map(|multiple| around(multiple * block))
            .chain([7, 100, 1234, block / 2, count % block, count - 1])
            .filter(|&start| start < count)
            .collect();
        let short = count % block;
        let lengths: Vec<usize> = [0, 1, 2, 3]
            .into_iter()
            .flat_map(|multiple| around(multiple * block))
            .chain(around(short))
            .chain([2, block / 2])
            .filter(|&length| length > 0)
            .collect();
        for &start in &starts {
            // Lengths that end in the data, and the rest of it.
            for &length in lengths.iter().chain([&(count - start)]) {
                if length <= count - start {
                    parts.push((start, length));
                }
            }
        }
        // The last block, read from just before it by its own length.
        if short > 0 && last > 0 {
            parts.push((last * block - short / 2 - 1, short));
        }
    }
    parts.sort_unstable();
    parts.dedup();
    parts
}

/// The number of parts compared, and those that are wrong.
fn check(case: &Case) -> (usize, Vec<(usize, usize)>) {
    let mut params: BTreeMap<String, Value> = case
        .params
        .iter()
        .map(|(key, value)| (key.to_string(), value.clone()))
        .collect();
    let encoding = match case.packed {
        Some(bits) => {
            params.insert("sp_bits_per_value".into(), Value::Integer(bits.into()));
            "simple_packing"
        }
        None => "none",
    };
    let descriptor = DataObjectDescriptor {
        obj_type: "ntensor".into(),
        ndim: 1,
        shape: vec![case.count as u64],
        strides: vec![1],
        dtype: case.dtype,
        byte_order: ByteOrder::native(),
        encoding: encoding.into(),
        filter: "none".into(),
        compression: case.compression.into(),
        masks: None,
        params,
    };
    let data = values(case.dtype, case.count);
    let width = data.len() / case.count;
    let message = encode(
        &GlobalMetadata::default(),
        &[(&descriptor, &data)],
        &EncodeOptions::default(),
    )
    .unwrap();

    let parts = parts(case.blocks, case.count);
    let mut wrong = Vec::new();
    let backends: &[CompressionBackend] = if case.compression == "szip" {
        &[CompressionBackend::Ffi, CompressionBackend::Pure]
    } else {
        &[CompressionBackend::Ffi]
    };
    for &compression_backend in backends {
        let options = DecodeOptions {
            compression_backend,
            ..Default::default()
        };
        let whole = decode(&message, &options).unwrap().1.remove(0).1;
        for &(start, length) in &parts {
            let (_, read) = decode_range(&message, 0, &[(start as u64, length as u64)], &options)
                .unwrap_or_else(|e| panic!("{length} from {start}: {e}"));
            if read[0] != whole[start * width..(start + length) * width] {
                wrong.push((start, length));
            }
        }
    }
    (parts.len() * backends.len(), wrong)
}

/// Run `cases`, print what was compared and fail with what is wrong.
fn check_all(cases: Vec<Case>) {
    let mut failures = Vec::new();
    for case in cases {
        let (compared, wrong) = check(&case);
        let what = format!(
            "{} {:?} {:?} {:?}",
            case.compression,
            case.dtype,
            case.packed,
            case.params.iter().map(|(_, v)| v).collect::<Vec<_>>()
        );
        println!("{what}: {compared} parts, {} wrong", wrong.len());
        if let Some(first) = wrong.first() {
            failures.push(format!(
                "{what}: {} of {compared} wrong, such as (start, length) {first:?}",
                wrong.len()
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Values as they are of every width, and packed values that fill their bytes
/// and that do not.
const KINDS: [(Dtype, Option<u32>); 9] = [
    (Dtype::Uint8, None),
    (Dtype::Uint16, None),
    (Dtype::Float32, None),
    (Dtype::Float64, None),
    (Dtype::Float64, Some(8)),
    (Dtype::Float64, Some(12)),
    (Dtype::Float64, Some(16)),
    (Dtype::Float64, Some(24)),
    (Dtype::Float64, Some(32)),
];

#[test]
fn every_part_with_blosc2_is_that_of_the_complete_decode() {
    // Every kind of values with the default codec, and two kinds with each of
    // the others, whose blocks differ; `tensogram-encodings` compares every
    // codec with every item size.
    let kinds_of = |codec| match codec {
        "lz4" => &KINDS[..],
        _ => &KINDS[2..4],
    };
    let cases = ["blosclz", "lz4", "lz4hc", "zlib", "zstd"]
        .into_iter()
        .flat_map(|codec| {
            kinds_of(codec).iter().map(move |&(dtype, packed)| Case {
                compression: "blosc2",
                params: vec![("blosc2_codec", Value::Text(codec.into()))],
                dtype,
                packed,
                // The block sizes of the writer are among these.
                blocks: &[16_384, 32_768, 65_536],
                count: 300_000,
            })
        })
        .collect();
    check_all(cases);
}

#[test]
fn every_part_with_szip_is_that_of_the_complete_decode() {
    // Reference sample intervals of `szip_rsi * szip_block_size` samples.
    let settings: [(u32, u32, &[usize]); 2] = [(128, 16, &[2048]), (4, 8, &[32])];
    let mut cases = Vec::new();
    for (rsi, block_size, blocks) in settings {
        for (dtype, packed) in [
            (Dtype::Uint8, None),
            (Dtype::Uint16, None),
            (Dtype::Uint32, None),
            (Dtype::Float32, None),
            (Dtype::Float64, Some(1)),
            (Dtype::Float64, Some(8)),
            (Dtype::Float64, Some(12)),
            (Dtype::Float64, Some(16)),
            (Dtype::Float64, Some(17)),
            (Dtype::Float64, Some(24)),
            (Dtype::Float64, Some(32)),
        ] {
            cases.push(Case {
                compression: "szip",
                params: vec![
                    ("szip_rsi", Value::Integer(rsi.into())),
                    ("szip_block_size", Value::Integer(block_size.into())),
                ],
                dtype,
                packed,
                blocks,
                count: 20_011,
            });
        }
    }
    check_all(cases);
}

#[test]
fn every_part_with_zfp_fixed_rate_is_that_of_the_complete_decode() {
    let cases = [4.0, 7.0, 12.5, 16.0, 33.0, 64.0]
        .into_iter()
        .map(|rate| Case {
            compression: "zfp",
            params: vec![
                ("zfp_mode", Value::Text("fixed_rate".into())),
                ("zfp_rate", Value::Float(rate)),
            ],
            dtype: Dtype::Float64,
            packed: None,
            // Four values, and the chunks of the library's words.
            blocks: &[4, 64, 4096],
            count: 20_011,
        })
        .collect();
    check_all(cases);
}

#[test]
fn every_part_of_uncompressed_values_is_that_of_the_complete_decode() {
    let cases = KINDS
        .into_iter()
        .chain([(Dtype::Float64, Some(1)), (Dtype::Float64, Some(33))])
        .map(|(dtype, packed)| Case {
            compression: "none",
            params: Vec::new(),
            dtype,
            packed,
            blocks: &[8, 4096],
            count: 20_011,
        })
        .collect();
    check_all(cases);
}
