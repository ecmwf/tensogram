// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! Where the reference sample intervals of a stream start.
//!
//! A stream records no positions, but the codes of an interval say where it
//! ends.  They are only counted here: no value is computed and nothing is
//! written out, which takes a fraction of the time of a decode.

use crate::AecError;
use crate::AecParams;
use crate::params;

/// The bit offsets of the first `count` reference sample intervals of `data`:
/// 0, and each where the interval before ends.
pub(crate) fn interval_offsets(
    data: &[u8],
    count: usize,
    p: &AecParams,
) -> Result<Vec<u64>, AecError> {
    let walker = Walker::new(data, p);
    let mut offsets: Vec<u64> = Vec::new();
    offsets.try_reserve_exact(count).map_err(|e| {
        AecError::Data(format!("failed to reserve {count} szip block offsets: {e}"))
    })?;
    let mut position = 0u64;
    for interval in 0..count {
        if interval > 0 {
            position = walker.skip_interval(position)?;
        }
        offsets.push(position);
    }
    Ok(offsets)
}

/// The bit offset after the reference sample interval that starts at bit
/// `offset` of `data`.  The interval must be a whole one.
pub(crate) fn next_interval(data: &[u8], offset: u64, p: &AecParams) -> Result<u64, AecError> {
    Walker::new(data, p).skip_interval(offset)
}

struct Walker<'a> {
    data: &'a [u8],
    /// The number of bits of `data`.
    bits: u64,
    bits_per_sample: u32,
    block_size: u32,
    /// Blocks in a reference sample interval.
    rsi: u32,
    id_len: u32,
    preprocessed: bool,
    padded: bool,
}

impl<'a> Walker<'a> {
    fn new(data: &'a [u8], p: &AecParams) -> Self {
        let flags = params::effective_flags(p);
        Self {
            data,
            bits: (data.len() as u64).saturating_mul(8),
            bits_per_sample: p.bits_per_sample,
            block_size: p.block_size,
            rsi: p.rsi,
            id_len: params::id_len(p.bits_per_sample, flags),
            preprocessed: flags & params::AEC_DATA_PREPROCESS != 0,
            padded: flags & params::AEC_PAD_RSI != 0,
        }
    }

    /// The bits from `position` on, the first in the highest place: at least 57
    /// of them, or all that are left, and zeros after them.
    fn word(&self, position: u64) -> u64 {
        // A position past `data` gives bits that are never used: `skip` refuses
        // to move over them.
        let start = (position / 8) as usize;
        let tail = self.data.get(start..).unwrap_or_default();
        let word = match tail.first_chunk::<8>() {
            Some(bytes) => u64::from_be_bytes(*bytes),
            None => {
                let mut bytes = [0u8; 8];
                bytes[..tail.len()].copy_from_slice(tail);
                u64::from_be_bytes(bytes)
            }
        };
        word << (position % 8)
    }

    /// Move `position` over `count` bits.
    fn skip(&self, position: &mut u64, count: u64) -> Result<(), AecError> {
        if count > self.bits.saturating_sub(*position) {
            return Err(truncated());
        }
        *position += count;
        Ok(())
    }

    /// The `count` bits (1 to 32) at `position`, and move over them.
    fn read(&self, position: &mut u64, count: u32) -> Result<u32, AecError> {
        let word = self.word(*position);
        self.skip(position, u64::from(count))?;
        Ok((word >> (64 - count)) as u32)
    }

    /// Move `position` over `count` fundamental sequences, so past the
    /// `count`-th 1 bit from there.
    fn skip_sequences(&self, position: &mut u64, mut count: u32) -> Result<(), AecError> {
        while count > 0 {
            if *position >= self.bits {
                return Err(truncated());
            }
            let mut word = self.word(*position);
            let ones = word.count_ones();
            if ones < count {
                count -= ones;
                *position += 64 - *position % 8;
                continue;
            }
            for _ in 1..count {
                word &= !(1u64 << (63 - word.leading_zeros()));
            }
            *position += u64::from(word.leading_zeros()) + 1;
            count = 0;
        }
        Ok(())
    }

    /// The bit offset after the interval that starts at `position`.
    fn skip_interval(&self, mut position: u64) -> Result<u64, AecError> {
        let uncompressed = (1u32 << self.id_len) - 1;
        let mut blocks = 0u32;
        // The first block of a preprocessed interval holds the reference sample.
        let mut reference = self.preprocessed;
        while blocks < self.rsi {
            let id = self.read(&mut position, self.id_len)?;
            let samples = self.block_size - u32::from(reference);
            let reference_bits = if reference { self.bits_per_sample } else { 0 };
            let mut covered = 1;
            if id == 0 {
                let second_extension = self.read(&mut position, 1)? == 1;
                self.skip(&mut position, u64::from(reference_bits))?;
                if second_extension {
                    // One sequence for each pair of samples; the reference
                    // takes the first place of the first pair.
                    self.skip_sequences(&mut position, self.block_size / 2)?;
                } else {
                    let start = position;
                    self.skip_sequences(&mut position, 1)?;
                    let left = self.rsi - blocks;
                    covered = match position - start {
                        // The rest of the segment of 64 blocks, or of the
                        // interval.
                        5 => left.min(64 - blocks % 64),
                        length @ 1..=4 => length as u32,
                        length => u32::try_from(length - 1).unwrap_or(u32::MAX),
                    };
                    if covered > left {
                        return Err(AecError::Data(format!(
                            "zero-block run of {covered} blocks, but {left} are left in the \
                             reference sample interval"
                        )));
                    }
                }
            } else if id < uncompressed {
                let split = u64::from(id - 1);
                self.skip(&mut position, u64::from(reference_bits))?;
                self.skip_sequences(&mut position, samples)?;
                self.skip(&mut position, u64::from(samples) * split)?;
            } else {
                // The reference is the first of the samples written whole.
                let length = u64::from(self.block_size) * u64::from(self.bits_per_sample);
                self.skip(&mut position, length)?;
            }
            blocks += covered;
            reference = false;
        }
        if self.padded {
            position = position.next_multiple_of(8);
        }
        Ok(position)
    }
}

fn truncated() -> AecError {
    AecError::Data("unexpected end of stream".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder;

    fn noise(len: usize, seed: u32) -> Vec<u32> {
        let mut state = seed.wrapping_mul(0x9e37_79b9) | 1;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state
            })
            .collect()
    }

    /// Samples of `bytes` bytes, little-endian, in runs: constant, small steps,
    /// or noise, so that every coding option turns up.
    fn samples(count: usize, bits: u32, bytes: usize, seed: u32) -> Vec<u8> {
        let random = noise(count * 3 + 1, seed);
        let mask = if bits == 32 {
            u32::MAX
        } else {
            (1u32 << bits) - 1
        };
        let mut out = Vec::with_capacity(count * bytes);
        let (mut value, mut kind, mut left) = (0u32, 0u32, 0u32);
        for i in 0..count {
            if left == 0 {
                kind = random[i] % 3;
                left = 1 + random[count + i] % 90;
            }
            left -= 1;
            let next = random[2 * count + i];
            value = match kind {
                0 => value,
                1 => value.wrapping_add(next % 3),
                _ => next,
            } & mask;
            out.extend_from_slice(&value.to_le_bytes()[..bytes]);
        }
        out
    }

    #[test]
    fn walks_to_the_positions_the_encoder_records() {
        let mut seed = 0;
        for bits in [1, 4, 8, 12, 16, 24, 32] {
            for block_size in [8, 16, 64] {
                for rsi in [1, 2, 5, 70, 130] {
                    for flags in [0, params::AEC_DATA_PREPROCESS] {
                        seed += 1;
                        let p = AecParams {
                            bits_per_sample: bits,
                            block_size,
                            rsi,
                            flags,
                        };
                        let bytes = params::sample_byte_width(bits, params::effective_flags(&p));
                        let count = (rsi * block_size) as usize * 3 + 5;
                        let data = samples(count, bits, bytes, seed);
                        let (stream, offsets) = encoder::encode(&data, &p, true).unwrap();
                        let walked = interval_offsets(&stream, offsets.len(), &p).unwrap();
                        assert_eq!(
                            walked, offsets,
                            "{bits} bits, {block_size} x {rsi}, {flags}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn walks_restricted_and_signed_streams() {
        for (bits, flags) in [
            (2, params::AEC_RESTRICTED | params::AEC_DATA_PREPROCESS),
            (4, params::AEC_RESTRICTED),
            (8, params::AEC_DATA_SIGNED | params::AEC_DATA_PREPROCESS),
        ] {
            let p = AecParams {
                bits_per_sample: bits,
                block_size: 8,
                rsi: 4,
                flags,
            };
            // Signed samples are the bytes of the unsigned ones, sign extended
            // by the encoder.
            let data = samples(700, bits, 1, bits);
            let (stream, offsets) = encoder::encode(&data, &p, true).unwrap();
            let walked = interval_offsets(&stream, offsets.len(), &p).unwrap();
            assert_eq!(walked, offsets, "{bits} bits, {flags}");
        }
    }

    #[test]
    fn a_truncated_stream_is_an_error() {
        let p = AecParams {
            bits_per_sample: 16,
            block_size: 16,
            rsi: 4,
            flags: params::AEC_DATA_PREPROCESS,
        };
        let data = samples(1000, 16, 2, 9);
        let (stream, offsets) = encoder::encode(&data, &p, true).unwrap();
        for len in [0, 1, stream.len() / 3, stream.len() / 2] {
            assert!(
                interval_offsets(&stream[..len], offsets.len(), &p).is_err(),
                "{len}"
            );
        }
        assert!(next_interval(&stream, u64::MAX, &p).is_err());
    }

    /// Bytes that are not a stream end in an error or in positions, never in a
    /// read past them.
    #[test]
    fn any_bytes_are_walked_safely() {
        for round in 0..2000 {
            let bytes: Vec<u8> = noise(64, round as u32)
                .iter()
                .map(|&v| (v >> 7) as u8)
                .collect();
            let data = &bytes[..round % bytes.len()];
            let p = AecParams {
                bits_per_sample: 1 + (round % 32) as u32,
                block_size: 8 << (round % 4),
                rsi: 1 + (round % 100) as u32,
                flags: (round % 2) as u32 * params::AEC_DATA_PREPROCESS,
            };
            if let Ok(offsets) = interval_offsets(data, 8, &p) {
                assert!(offsets.iter().all(|&o| o <= data.len() as u64 * 8));
            }
        }
    }
}
