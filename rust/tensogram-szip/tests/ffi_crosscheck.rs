// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! Cross-validation tests: compress with libaec FFI, decompress with tensogram-szip
//! (and vice versa). Verifies byte-level compatibility.
//!
//! Run with: cargo test -p tensogram-szip --test ffi_crosscheck

use tensogram_szip::{
    AEC_DATA_MSB, AEC_DATA_PREPROCESS, AEC_DATA_SIGNED, AEC_NOT_ENFORCE, AecParams,
};

// ── Helpers: libaec FFI wrappers ─────────────────────────────────────────────

fn ffi_compress(data: &[u8], params: &AecParams) -> (Vec<u8>, Vec<u64>) {
    use libaec_sys::*;
    let flags = effective_flags_ffi(params);
    let out_capacity = data.len() + data.len() / 4 + 256;
    let mut out = vec![0u8; out_capacity];
    let mut offsets_raw: Vec<usize>;
    #[allow(unused_assignments)]
    let mut offsets = Vec::new();

    unsafe {
        let mut strm: aec_stream = std::mem::zeroed();
        strm.next_in = data.as_ptr();
        strm.avail_in = data.len();
        strm.next_out = out.as_mut_ptr();
        strm.avail_out = out.len();
        strm.bits_per_sample = params.bits_per_sample;
        strm.block_size = params.block_size;
        strm.rsi = params.rsi;
        strm.flags = flags;

        assert_eq!(aec_encode_init(&mut strm), AEC_OK as i32);
        assert_eq!(aec_encode_enable_offsets(&mut strm), AEC_OK as i32);
        assert_eq!(aec_encode(&mut strm, AEC_FLUSH as i32), AEC_OK as i32);

        let compressed_len = out.len() - strm.avail_out;
        out.truncate(compressed_len);

        let mut offset_count: usize = 0;
        assert_eq!(
            aec_encode_count_offsets(&mut strm, &mut offset_count),
            AEC_OK as i32
        );

        offsets_raw = vec![0usize; offset_count];
        if offset_count > 0 {
            assert_eq!(
                aec_encode_get_offsets(&mut strm, offsets_raw.as_mut_ptr(), offset_count),
                AEC_OK as i32
            );
        }
        offsets = offsets_raw.iter().map(|&o| o as u64).collect();

        aec_encode_end(&mut strm);
    }

    (out, offsets)
}

fn ffi_decompress(data: &[u8], expected_size: usize, params: &AecParams) -> Vec<u8> {
    use libaec_sys::*;
    let flags = effective_flags_ffi(params);
    let mut out = vec![0u8; expected_size];

    unsafe {
        let mut strm: aec_stream = std::mem::zeroed();
        strm.next_in = data.as_ptr();
        strm.avail_in = data.len();
        strm.next_out = out.as_mut_ptr();
        strm.avail_out = out.len();
        strm.bits_per_sample = params.bits_per_sample;
        strm.block_size = params.block_size;
        strm.rsi = params.rsi;
        strm.flags = flags;

        assert_eq!(aec_decode_init(&mut strm), AEC_OK as i32);
        assert_eq!(aec_decode(&mut strm, AEC_FLUSH as i32), AEC_OK as i32);

        let decoded_len = out.len() - strm.avail_out;
        out.truncate(decoded_len);
        aec_decode_end(&mut strm);
    }

    out
}

fn effective_flags_ffi(params: &AecParams) -> u32 {
    let mut flags = params.flags;
    if params.bits_per_sample > 16 && params.bits_per_sample <= 24 {
        flags |= libaec_sys::AEC_DATA_3BYTE;
    }
    flags
}

// ── Cross-validation tests ───────────────────────────────────────────────────

/// Compress with tensogram-szip, decompress with libaec FFI → verify identical
fn roundtrip_pure_to_ffi(data: &[u8], params: &AecParams) {
    let (compressed, _offsets) = tensogram_szip::aec_compress(data, params).unwrap();
    let decompressed = ffi_decompress(&compressed, data.len(), params);
    assert_eq!(
        decompressed, data,
        "pure→FFI mismatch for bps={} block={} rsi={} flags={}",
        params.bits_per_sample, params.block_size, params.rsi, params.flags
    );
}

/// Compress with libaec FFI, decompress with tensogram-szip → verify identical
fn roundtrip_ffi_to_pure(data: &[u8], params: &AecParams) {
    let (compressed, _offsets) = ffi_compress(data, params);
    let decompressed = tensogram_szip::aec_decompress(&compressed, data.len(), params).unwrap();
    assert_eq!(
        decompressed, data,
        "FFI→pure mismatch for bps={} block={} rsi={} flags={}",
        params.bits_per_sample, params.block_size, params.rsi, params.flags
    );
}

// ── 8-bit tests ──────────────────────────────────────────────────────────────

#[test]
fn crosscheck_8bit_ramp_pure_to_ffi() {
    let data: Vec<u8> = (0..2048).map(|i| (i % 256) as u8).collect();
    let params = AecParams {
        bits_per_sample: 8,
        block_size: 16,
        rsi: 128,
        flags: AEC_DATA_PREPROCESS,
    };
    roundtrip_pure_to_ffi(&data, &params);
}

#[test]
fn crosscheck_8bit_ramp_ffi_to_pure() {
    let data: Vec<u8> = (0..2048).map(|i| (i % 256) as u8).collect();
    let params = AecParams {
        bits_per_sample: 8,
        block_size: 16,
        rsi: 128,
        flags: AEC_DATA_PREPROCESS,
    };
    roundtrip_ffi_to_pure(&data, &params);
}

#[test]
fn crosscheck_8bit_constant_pure_to_ffi() {
    let data = vec![42u8; 2048];
    let params = AecParams {
        bits_per_sample: 8,
        block_size: 16,
        rsi: 128,
        flags: AEC_DATA_PREPROCESS,
    };
    roundtrip_pure_to_ffi(&data, &params);
}

#[test]
fn crosscheck_8bit_constant_ffi_to_pure() {
    let data = vec![42u8; 2048];
    let params = AecParams {
        bits_per_sample: 8,
        block_size: 16,
        rsi: 128,
        flags: AEC_DATA_PREPROCESS,
    };
    roundtrip_ffi_to_pure(&data, &params);
}

#[test]
fn crosscheck_8bit_no_preprocess_pure_to_ffi() {
    let data: Vec<u8> = (0..1024).map(|i| (i % 256) as u8).collect();
    let params = AecParams {
        bits_per_sample: 8,
        block_size: 16,
        rsi: 128,
        flags: 0,
    };
    roundtrip_pure_to_ffi(&data, &params);
}

#[test]
fn crosscheck_8bit_no_preprocess_ffi_to_pure() {
    let data: Vec<u8> = (0..1024).map(|i| (i % 256) as u8).collect();
    let params = AecParams {
        bits_per_sample: 8,
        block_size: 16,
        rsi: 128,
        flags: 0,
    };
    roundtrip_ffi_to_pure(&data, &params);
}

// ── 16-bit tests ─────────────────────────────────────────────────────────────

#[test]
fn crosscheck_16bit_ramp_pure_to_ffi() {
    let values: Vec<u16> = (0..2048).map(|i| (i * 7 % 65536) as u16).collect();
    let data: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let params = AecParams {
        bits_per_sample: 16,
        block_size: 16,
        rsi: 128,
        flags: AEC_DATA_PREPROCESS,
    };
    roundtrip_pure_to_ffi(&data, &params);
}

#[test]
fn crosscheck_16bit_ramp_ffi_to_pure() {
    let values: Vec<u16> = (0..2048).map(|i| (i * 7 % 65536) as u16).collect();
    let data: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let params = AecParams {
        bits_per_sample: 16,
        block_size: 16,
        rsi: 128,
        flags: AEC_DATA_PREPROCESS,
    };
    roundtrip_ffi_to_pure(&data, &params);
}

// ── 32-bit tests ─────────────────────────────────────────────────────────────

#[test]
fn crosscheck_32bit_ramp_pure_to_ffi() {
    let values: Vec<u32> = (0..4096).map(|i| i * 13).collect();
    let data: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let params = AecParams {
        bits_per_sample: 32,
        block_size: 16,
        rsi: 128,
        flags: AEC_DATA_PREPROCESS,
    };
    roundtrip_pure_to_ffi(&data, &params);
}

#[test]
fn crosscheck_32bit_ramp_ffi_to_pure() {
    let values: Vec<u32> = (0..4096).map(|i| i * 13).collect();
    let data: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let params = AecParams {
        bits_per_sample: 32,
        block_size: 16,
        rsi: 128,
        flags: AEC_DATA_PREPROCESS,
    };
    roundtrip_ffi_to_pure(&data, &params);
}

// ── MSB tests ────────────────────────────────────────────────────────────────

#[test]
fn crosscheck_8bit_msb_pure_to_ffi() {
    let data: Vec<u8> = (0..1024).map(|i| (i % 256) as u8).collect();
    let params = AecParams {
        bits_per_sample: 8,
        block_size: 16,
        rsi: 128,
        flags: AEC_DATA_PREPROCESS | AEC_DATA_MSB,
    };
    roundtrip_pure_to_ffi(&data, &params);
}

#[test]
fn crosscheck_8bit_msb_ffi_to_pure() {
    let data: Vec<u8> = (0..1024).map(|i| (i % 256) as u8).collect();
    let params = AecParams {
        bits_per_sample: 8,
        block_size: 16,
        rsi: 128,
        flags: AEC_DATA_PREPROCESS | AEC_DATA_MSB,
    };
    roundtrip_ffi_to_pure(&data, &params);
}

// ── Block size variations ────────────────────────────────────────────────────

#[test]
fn crosscheck_block8_pure_to_ffi() {
    let data: Vec<u8> = (0..512).map(|i| (i % 256) as u8).collect();
    let params = AecParams {
        bits_per_sample: 8,
        block_size: 8,
        rsi: 64,
        flags: AEC_DATA_PREPROCESS,
    };
    roundtrip_pure_to_ffi(&data, &params);
}

#[test]
fn crosscheck_block8_ffi_to_pure() {
    let data: Vec<u8> = (0..512).map(|i| (i % 256) as u8).collect();
    let params = AecParams {
        bits_per_sample: 8,
        block_size: 8,
        rsi: 64,
        flags: AEC_DATA_PREPROCESS,
    };
    roundtrip_ffi_to_pure(&data, &params);
}

// ── Coding options that only some data selects ───────────────────────────────

/// Small, rare steps make libaec code a reference block with the second
/// extension, whose first pair starts at the reference position.
#[test]
fn crosscheck_second_extension_in_reference_block() {
    let data: Vec<u8> = (0..4096).map(|i| 40 + u8::from(i % 7 == 3)).collect();
    for block_size in [8, 16, 32, 64] {
        let params = AecParams {
            bits_per_sample: 8,
            block_size,
            rsi: 4,
            flags: AEC_DATA_PREPROCESS,
        };
        roundtrip_ffi_to_pure(&data, &params);
        roundtrip_pure_to_ffi(&data, &params);
    }
}

/// Samples spread over the whole 32-bit range do not compress, so whole
/// blocks are written as they are, 32 bits at a time.
#[test]
fn crosscheck_32bit_incompressible() {
    let mut state = 0x9e37_79b9_u32;
    let data: Vec<u8> = (0..4099)
        .flat_map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state.to_le_bytes()
        })
        .collect();
    for flags in [0, AEC_DATA_PREPROCESS] {
        let params = AecParams {
            bits_per_sample: 32,
            block_size: 16,
            rsi: 128,
            flags,
        };
        let (compressed, _) = tensogram_szip::aec_compress(&data, &params).unwrap();
        let own = tensogram_szip::aec_decompress(&compressed, data.len(), &params).unwrap();
        assert!(own == data, "pure→pure mismatch for flags={flags}");
        roundtrip_pure_to_ffi(&data, &params);
        roundtrip_ffi_to_pure(&data, &params);
    }
}

// ── Range decode cross-check ─────────────────────────────────────────────────

#[test]
fn crosscheck_range_decode_ffi_compressed() {
    let data: Vec<u8> = (0..4096).map(|i| (i % 256) as u8).collect();
    let params = AecParams {
        bits_per_sample: 8,
        block_size: 16,
        rsi: 128,
        flags: AEC_DATA_PREPROCESS,
    };

    // Compress with FFI
    let (compressed, offsets) = ffi_compress(&data, &params);

    // Full decode with pure
    let full = tensogram_szip::aec_decompress(&compressed, data.len(), &params).unwrap();
    assert_eq!(full, data);

    // Range decode with pure using FFI offsets
    let pos = 200;
    let size = 500;
    let partial =
        tensogram_szip::aec_decompress_range(&compressed, &offsets, pos, size, &params).unwrap();
    assert_eq!(partial.len(), size);
    assert_eq!(&partial[..], &data[pos..pos + size]);
}

// ── Additional bit widths ───────────────────────────────────────────────────

#[test]
fn crosscheck_4bit_ramp() {
    // 4-bit samples in 1-byte containers
    let data: Vec<u8> = (0..1024).map(|i| (i % 16) as u8).collect();
    let params = AecParams {
        bits_per_sample: 4,
        block_size: 16,
        rsi: 128,
        flags: AEC_DATA_PREPROCESS,
    };
    roundtrip_pure_to_ffi(&data, &params);
    roundtrip_ffi_to_pure(&data, &params);
}

#[test]
fn crosscheck_12bit_ramp() {
    // 12-bit samples in 2-byte LE containers
    let values: Vec<u16> = (0..1024).map(|i| (i * 3 % 4096) as u16).collect();
    let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let params = AecParams {
        bits_per_sample: 12,
        block_size: 16,
        rsi: 128,
        flags: AEC_DATA_PREPROCESS,
    };
    roundtrip_pure_to_ffi(&data, &params);
    roundtrip_ffi_to_pure(&data, &params);
}

#[test]
fn crosscheck_20bit_ramp() {
    // 20-bit samples in 3-byte containers (auto AEC_DATA_3BYTE)
    let params = AecParams {
        bits_per_sample: 20,
        block_size: 16,
        rsi: 64,
        flags: AEC_DATA_PREPROCESS,
    };
    let mask = (1u32 << 20) - 1;
    let mut data = Vec::with_capacity(1024 * 3);
    for i in 0..1024u32 {
        let val = (i * 7) & mask;
        data.push(val as u8);
        data.push((val >> 8) as u8);
        data.push((val >> 16) as u8);
    }
    roundtrip_pure_to_ffi(&data, &params);
    roundtrip_ffi_to_pure(&data, &params);
}

#[test]
fn crosscheck_28bit_ramp() {
    // 28-bit samples in 4-byte LE containers
    let mask = (1u32 << 28) - 1;
    let values: Vec<u32> = (0..512).map(|i| (i * 97) & mask).collect();
    let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let params = AecParams {
        bits_per_sample: 28,
        block_size: 16,
        rsi: 64,
        flags: AEC_DATA_PREPROCESS,
    };
    roundtrip_pure_to_ffi(&data, &params);
    roundtrip_ffi_to_pure(&data, &params);
}

// ── Signed data cross-checks ────────────────────────────────────────────────

#[test]
fn crosscheck_16bit_signed() {
    // Signed 16-bit data with positive values in LE containers
    let values: Vec<u16> = (0..1024).map(|i| (i % 32768) as u16).collect();
    let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let params = AecParams {
        bits_per_sample: 16,
        block_size: 16,
        rsi: 128,
        flags: AEC_DATA_PREPROCESS | AEC_DATA_SIGNED,
    };
    roundtrip_pure_to_ffi(&data, &params);
    roundtrip_ffi_to_pure(&data, &params);
}

#[test]
fn crosscheck_32bit_signed_ramp() {
    // Signed 32-bit ramp of small positive values
    let values: Vec<u32> = (0..1024).map(|i| i * 5).collect();
    let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let params = AecParams {
        bits_per_sample: 32,
        block_size: 16,
        rsi: 128,
        flags: AEC_DATA_PREPROCESS | AEC_DATA_SIGNED,
    };
    roundtrip_pure_to_ffi(&data, &params);
    roundtrip_ffi_to_pure(&data, &params);
}

// ── Combined flags cross-check ──────────────────────────────────────────────

#[test]
fn crosscheck_preprocess_msb_signed() {
    // 16-bit MSB signed
    let values: Vec<u16> = (0..512).map(|i| (i % 16384) as u16).collect();
    let data: Vec<u8> = values.iter().flat_map(|v| v.to_be_bytes()).collect();
    let params = AecParams {
        bits_per_sample: 16,
        block_size: 16,
        rsi: 64,
        flags: AEC_DATA_PREPROCESS | AEC_DATA_MSB | AEC_DATA_SIGNED,
    };
    roundtrip_pure_to_ffi(&data, &params);
    roundtrip_ffi_to_pure(&data, &params);
}

// ── NOT_ENFORCE cross-check ─────────────────────────────────────────────────

#[test]
fn crosscheck_not_enforce_block12() {
    let data: Vec<u8> = (0..768).map(|i| (i % 256) as u8).collect();
    let params = AecParams {
        bits_per_sample: 8,
        block_size: 12,
        rsi: 64,
        flags: AEC_DATA_PREPROCESS | AEC_NOT_ENFORCE,
    };
    roundtrip_pure_to_ffi(&data, &params);
    roundtrip_ffi_to_pure(&data, &params);
}

// ── Steps between the limits of the sample range ────────────────────────────

/// Every ordered pair of the values at the limits of a `bits`-wide range, and
/// around its middle, as samples in little-endian containers.  A signed range
/// runs from `MIN` through -1, 0, 1 to `MAX`; an unsigned one from 0 to `MAX`.
fn limit_steps(bits: u32, signed: bool) -> Vec<u8> {
    let max = (1i64 << (bits - u32::from(signed))) - 1;
    let values: [i64; 7] = if signed {
        [-max - 1, -max, -1, 0, 1, max - 1, max]
    } else {
        [0, 1, max / 2, max / 2 + 1, max / 2 + 2, max - 1, max]
    };
    let width = bits as usize / 8;
    let mut data = Vec::new();
    for a in values {
        for b in values {
            for sample in [a, b, a, a, b] {
                data.extend_from_slice(&sample.to_le_bytes()[..width]);
            }
        }
    }
    data
}

#[test]
fn crosscheck_steps_between_the_limits() {
    for bits in [8, 16, 24, 32] {
        for signed in [false, true] {
            let data = limit_steps(bits, signed);
            for block_size in [8, 16, 32, 64] {
                let mut flags = AEC_DATA_PREPROCESS;
                if signed {
                    flags |= AEC_DATA_SIGNED;
                }
                let params = AecParams {
                    bits_per_sample: bits,
                    block_size,
                    rsi: 3,
                    flags,
                };
                let context = format!("{bits} bits, signed={signed}, block={block_size}");
                let (pure, _) = tensogram_szip::aec_compress(&data, &params).unwrap();
                let (ffi, _) = ffi_compress(&data, &params);
                for (writer, stream) in [("pure", &pure), ("libaec", &ffi)] {
                    let own = tensogram_szip::aec_decompress(stream, data.len(), &params).unwrap();
                    assert!(own == data, "{context}: {writer} → pure");
                    assert!(
                        ffi_decompress(stream, data.len(), &params) == data,
                        "{context}: {writer} → libaec"
                    );
                }
            }
        }
    }
}

// ── Block sizes ──────────────────────────────────────────────────────────────

/// libaec holds one coded block in a buffer for 64 samples of 32 bits, so no
/// larger block is accepted.
#[test]
fn block_sizes_above_64_are_rejected() {
    for block_size in [66, 128, 4096, u32::MAX - 1] {
        let params = AecParams {
            bits_per_sample: 32,
            block_size,
            rsi: 1,
            flags: AEC_DATA_PREPROCESS | AEC_NOT_ENFORCE,
        };
        for result in [
            tensogram_szip::aec_compress(&[0; 64], &params).map(|_| ()),
            tensogram_szip::aec_decompress(&[0; 64], 64, &params).map(|_| ()),
            tensogram_szip::aec_decompress_range(&[0; 64], &[0], 0, 4, &params).map(|_| ()),
        ] {
            let error = result.expect_err("rejected").to_string();
            assert!(error.contains("block_size"), "{block_size}: {error}");
        }
    }
}

/// Every block size that is accepted works in both implementations.
#[test]
fn crosscheck_every_even_block_size() {
    let mut state = 0x9e37_79b9_u32;
    let mut noise = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for bits in [8u32, 16, 24, 32] {
        let width = bits as usize / 8;
        // Incompressible, then runs of equal and of nearly equal samples.
        let data: Vec<u8> = (0..1500)
            .flat_map(|i| {
                let sample = match i / 500 {
                    0 => noise(),
                    1 => 7,
                    _ => 40 + u32::from(i % 7 == 3),
                };
                sample.to_le_bytes()[..width].to_vec()
            })
            .collect();
        for block_size in (2..=64).step_by(2) {
            for (rsi, flags) in [
                (1, 0),
                (5, AEC_DATA_PREPROCESS),
                (4096, AEC_DATA_PREPROCESS),
            ] {
                let params = AecParams {
                    bits_per_sample: bits,
                    block_size,
                    rsi,
                    flags: flags | AEC_NOT_ENFORCE,
                };
                roundtrip_ffi_to_pure(&data, &params);
                roundtrip_pure_to_ffi(&data, &params);
            }
        }
    }
}

// ── Ranges of the pure reader ───────────────────────────────────────────────

/// A range in the last, partly filled reference sample interval, or across
/// two intervals, is the same slice of the full decode.
#[test]
fn pure_range_decode_covers_any_range_of_the_stream() {
    for bits in [8u32, 16, 24, 32] {
        let width = bits as usize / 8;
        for (samples, block_size, rsi) in [
            (1, 8, 1),
            (7, 16, 128),
            (100, 8, 2),
            (1000, 16, 4),
            (1024, 8, 8),
        ] {
            for flags in [0, AEC_DATA_PREPROCESS] {
                let data: Vec<u8> = (0..samples as u32)
                    .flat_map(|i| (i * i % 251).to_le_bytes()[..width].to_vec())
                    .collect();
                let params = AecParams {
                    bits_per_sample: bits,
                    block_size,
                    rsi,
                    flags,
                };
                let interval = block_size as usize * rsi as usize * width;
                let len = data.len();
                let mut ranges = vec![
                    (0, len),
                    (0, width),
                    (len - width, width),
                    (len / 3, len / 2),
                ];
                for start in (interval..len).step_by(interval) {
                    // Across the boundary, and up to the end from before it.
                    ranges.push((start - width, 2 * width));
                    ranges.push((start - width, len - start + width));
                }
                for (writer, (stream, offsets)) in [
                    (
                        "pure",
                        tensogram_szip::aec_compress(&data, &params).unwrap(),
                    ),
                    ("libaec", ffi_compress(&data, &params)),
                ] {
                    for &(pos, size) in &ranges {
                        let part = tensogram_szip::aec_decompress_range(
                            &stream, &offsets, pos, size, &params,
                        )
                        .unwrap_or_else(|e| {
                            panic!("{writer}, {bits} bits, {samples} samples, ({pos}, {size}): {e}")
                        });
                        assert!(
                            part == data[pos..pos + size],
                            "{writer}, {bits} bits, {samples} samples, ({pos}, {size})"
                        );
                    }
                }
            }
        }
    }
}

// ── Signed samples narrower than their container ────────────────────────────

/// `count` pseudo-random `bits`-wide samples, unused container bits clear.
fn narrow_samples(bits: u32, count: usize, msb: bool) -> Vec<u8> {
    let width = bits.div_ceil(8) as usize;
    let mut state = 0x2545_f491_u32;
    let mut data = Vec::new();
    for i in 0..count {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        // Noise, then a run that takes the low-entropy options.
        let sample = if i < count / 2 { state } else { u32::MAX } >> (32 - bits);
        if msb {
            data.extend_from_slice(&sample.to_be_bytes()[4 - width..]);
        } else {
            data.extend_from_slice(&sample.to_le_bytes()[..width]);
        }
    }
    data
}

/// Where libaec extends the sign into the unused bits of a container, so does
/// this crate: the bytes are the same for every width, 3-byte containers
/// included, in full and in ranges.
#[test]
fn signed_output_is_the_same_as_libaec_at_every_width() {
    for bits in 1..=32u32 {
        for flags in [
            AEC_DATA_SIGNED,
            AEC_DATA_SIGNED | AEC_DATA_PREPROCESS,
            AEC_DATA_SIGNED | AEC_DATA_PREPROCESS | AEC_DATA_MSB,
        ] {
            let data = narrow_samples(bits, 200, flags & AEC_DATA_MSB != 0);
            let params = AecParams {
                bits_per_sample: bits,
                block_size: 8,
                rsi: 4,
                flags,
            };
            let width = bits.div_ceil(8) as usize;
            for (stream, offsets) in [
                tensogram_szip::aec_compress(&data, &params).unwrap(),
                ffi_compress(&data, &params),
            ] {
                let expected = ffi_decompress(&stream, data.len(), &params);
                let got = tensogram_szip::aec_decompress(&stream, data.len(), &params).unwrap();
                assert!(got == expected, "bps={bits} flags={flags}");
                let (pos, size) = (31 * width, 100 * width);
                let part =
                    tensogram_szip::aec_decompress_range(&stream, &offsets, pos, size, &params)
                        .unwrap();
                assert!(
                    part == expected[pos..pos + size],
                    "range, bps={bits} flags={flags}"
                );
            }
        }
    }
}

// ── Flags 16 and 128 ────────────────────────────────────────────────────────

/// libaec's restricted set of coding options is flag 16, for samples of up to
/// 4 bits; it defines no flag 128.
#[test]
fn crosscheck_restricted_coding_options() {
    for bits in 1..=4u32 {
        let data = narrow_samples(bits, 500, false);
        for flags in [16, 16 | AEC_DATA_PREPROCESS, 128, 128 | AEC_DATA_PREPROCESS] {
            let params = AecParams {
                bits_per_sample: bits,
                block_size: 8,
                rsi: 4,
                flags,
            };
            roundtrip_ffi_to_pure(&data, &params);
            roundtrip_pure_to_ffi(&data, &params);
        }
    }
}

/// libaec ignores flag 128, so neither implementation writes another byte for
/// it, and every writer and reader still agree.
#[test]
fn flag_128_has_no_effect_at_whole_byte_widths() {
    for bits in [8u32, 16, 24, 32] {
        let data = narrow_samples(bits, 2000, false);
        for flags in [0, AEC_DATA_PREPROCESS] {
            let params = |flags| AecParams {
                bits_per_sample: bits,
                block_size: 16,
                rsi: 32,
                flags,
            };
            let (without, with) = (params(flags), params(flags | 128));
            assert!(
                tensogram_szip::aec_compress(&data, &with).unwrap().0
                    == tensogram_szip::aec_compress(&data, &without).unwrap().0,
                "pure, {bits} bits"
            );
            assert!(
                ffi_compress(&data, &with).0 == ffi_compress(&data, &without).0,
                "libaec, {bits} bits"
            );
            roundtrip_ffi_to_pure(&data, &with);
            roundtrip_pure_to_ffi(&data, &with);
            assert!(ffi_decompress(&ffi_compress(&data, &with).0, data.len(), &with) == data);
            let own = tensogram_szip::aec_compress(&data, &with).unwrap().0;
            assert!(tensogram_szip::aec_decompress(&own, data.len(), &with).unwrap() == data);
        }
    }
}
