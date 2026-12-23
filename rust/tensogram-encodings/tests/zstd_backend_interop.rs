// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! The C (libzstd) and pure-Rust (ruzstd) zstd backends must agree on the
//! frame format: each reads what the other writes, and both refuse a frame
//! that breaks the block size limit.
//!
//! Needs both backends:
//! `cargo test -p tensogram-encodings --features zstd-pure`

#![cfg(all(feature = "zstd", feature = "zstd-pure"))]

use tensogram_encodings::compression::{Compressor, ZstdCompressor, ZstdPureCompressor};

/// Negative (fast), default, low, medium, high and maximum libzstd levels.
/// The pure backend maps them to "uncompressed" (below 1) or "fastest".
const LEVELS: [i32; 6] = [-5, 0, 1, 3, 19, 22];

/// Deterministic bytes that do not compress (xorshift64).
fn noise(len: usize) -> Vec<u8> {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state.to_le_bytes()[0]
        })
        .collect()
}

/// Payloads from empty up to several 128 KiB blocks.
fn payloads() -> Vec<(&'static str, Vec<u8>)> {
    let ramp = (0..100_000_u32)
        .flat_map(|i| (250.0_f32 + (i % 1000) as f32 * 0.25).to_le_bytes())
        .collect();
    vec![
        ("empty", Vec::new()),
        ("one byte", vec![42]),
        ("short text", b"tensogram tensogram tensogram".to_vec()),
        ("constant", vec![0; 1 << 20]),
        ("float ramp", ramp),
        ("noise", noise(400_000)),
    ]
}

#[test]
fn pure_backend_decodes_frames_written_by_ffi_backend() {
    let pure = ZstdPureCompressor { level: 3 };
    for (name, data) in payloads() {
        for level in LEVELS {
            for nb_workers in [0, 2] {
                let ffi = ZstdCompressor { level, nb_workers };
                let frame = ffi.compress(&data).unwrap().data;
                let decoded = pure
                    .decompress(&frame, data.len())
                    .unwrap_or_else(|e| panic!("{name}, level {level}, workers {nb_workers}: {e}"));
                assert!(
                    decoded == data,
                    "{name}, level {level}, workers {nb_workers}: bytes differ"
                );
            }
        }
    }
}

#[test]
fn ffi_backend_decodes_frames_written_by_pure_backend() {
    let ffi = ZstdCompressor {
        level: 3,
        nb_workers: 0,
    };
    for (name, data) in payloads() {
        for level in LEVELS {
            let pure = ZstdPureCompressor { level };
            let frame = pure.compress(&data).unwrap().data;
            let decoded = ffi
                .decompress(&frame, data.len())
                .unwrap_or_else(|e| panic!("{name}, level {level}: {e}"));
            assert!(decoded == data, "{name}, level {level}: bytes differ");
        }
    }
}

/// A frame with a 128 KiB window and one compressed block of `sequences`
/// sequences (1 to 31). Each sequence emits one literal `A` and then a
/// 65 539 byte match at offset 1, so the block expands to
/// `sequences * 65_540` bytes.
fn frame_with_long_matches(sequences: u8) -> Vec<u8> {
    // Raw literals section: one header byte, then one `A` per sequence.
    let mut block = vec![sequences << 3];
    block.extend(std::iter::repeat_n(b'A', usize::from(sequences)));
    // Sequence count; literal length, offset and match length codes all in
    // RLE mode; then the three codes.
    block.extend([sequences, 0x54, 1, 0, 52]);
    // Sixteen zero match length bits per sequence, then the end marker.
    block.extend(std::iter::repeat_n(0, 2 * usize::from(sequences)));
    block.push(1);

    // Magic number, frame header descriptor, window descriptor (128 KiB).
    let mut frame = vec![0x28, 0xB5, 0x2F, 0xFD, 0x00, 0x38];
    // Block header: last block, compressed type, size.
    let header = 1 | (2 << 1) | ((block.len() as u32) << 3);
    frame.extend_from_slice(&header.to_le_bytes()[..3]);
    frame.extend(block);
    frame
}

#[test]
fn both_backends_bound_the_decoded_size_of_a_block() {
    let ffi = ZstdCompressor {
        level: 3,
        nb_workers: 0,
    };
    let pure = ZstdPureCompressor { level: 3 };

    // Within the limit: the frame is well formed and both decode it.
    let within = frame_with_long_matches(1);
    let expected = vec![b'A'; 65_540];
    assert!(ffi.decompress(&within, expected.len()).unwrap() == expected);
    assert!(pure.decompress(&within, expected.len()).unwrap() == expected);

    // Three sequences make 196 620 bytes, above the 128 KiB a block may hold.
    let oversized = frame_with_long_matches(3);
    assert!(ffi.decompress(&oversized, 196_620).is_err());
    assert!(pure.decompress(&oversized, 196_620).is_err());
}
