// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! Where an szip stream ends.
//!
//! An szip stream records no number of samples.  Read whole with fewer samples
//! than were written, it is refused when a 1 bit follows the block holding the
//! last sample asked for; a partial read is refused when the block offsets list
//! a further interval.  No stream our writers produce may be refused when read
//! with the samples it was written from: this covers every sample width and
//! block size, several interval lengths, and sample counts on both sides of the
//! borders of blocks, of the segments of 64 blocks and of intervals.

#![cfg(any(feature = "szip", feature = "szip-pure"))]

#[cfg(feature = "szip")]
use tensogram_encodings::compression::SzipCompressor;
#[cfg(feature = "szip-pure")]
use tensogram_encodings::compression::SzipPureCompressor;
use tensogram_encodings::compression::{CompressionError, Compressor};

/// libaec's `AEC_DATA_SIGNED`, `AEC_DATA_MSB`, `AEC_DATA_PREPROCESS` and
/// `AEC_PAD_RSI`.
const SIGNED: u32 = 1;
const MSB: u32 = 4;
const PREPROCESS: u32 = 8;
#[cfg(feature = "szip")]
const PAD_RSI: u32 = 32;

#[derive(Clone, Copy, Debug)]
struct Params {
    bits: u32,
    block_size: u32,
    rsi: u32,
    flags: u32,
}

impl Params {
    /// Bytes per sample.
    fn width(self) -> usize {
        self.bits as usize / 8
    }

    /// Samples per reference sample interval.
    fn interval(self) -> usize {
        (self.rsi * self.block_size) as usize
    }

    /// Every writer and reader compiled in.
    fn codecs(self) -> Vec<(&'static str, Box<dyn Compressor>)> {
        let Params {
            bits,
            block_size,
            rsi,
            flags,
        } = self;
        vec![
            #[cfg(feature = "szip")]
            (
                "libaec",
                Box::new(SzipCompressor {
                    rsi,
                    block_size,
                    flags,
                    bits_per_sample: bits,
                }) as Box<dyn Compressor>,
            ),
            #[cfg(feature = "szip-pure")]
            (
                "pure",
                Box::new(SzipPureCompressor {
                    rsi,
                    block_size,
                    flags,
                    bits_per_sample: bits,
                }) as Box<dyn Compressor>,
            ),
        ]
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Pattern {
    Zeros,
    Constant,
    Ramp,
    /// Every block is coded on its own.
    Noise,
    /// Ends in a run of zero blocks.
    NoiseThenConstant,
    ConstantThenNoise,
}

const PATTERNS: [Pattern; 6] = [
    Pattern::Zeros,
    Pattern::Constant,
    Pattern::Ramp,
    Pattern::Noise,
    Pattern::NoiseThenConstant,
    Pattern::ConstantThenNoise,
];

/// `n` samples of `width` bytes.
fn samples(pattern: Pattern, n: usize, width: usize) -> Vec<u8> {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut noise = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    (0..n)
        .flat_map(|i| {
            let random = noise();
            let value = match pattern {
                Pattern::Zeros => 0,
                Pattern::Constant => 0x5A5A_5A5A,
                Pattern::Ramp => i as u64 / 3,
                Pattern::Noise => random,
                Pattern::NoiseThenConstant if i < n / 3 => random,
                Pattern::ConstantThenNoise if i >= n / 3 => random,
                Pattern::NoiseThenConstant | Pattern::ConstantThenNoise => 7,
            };
            value.to_le_bytes()[..width].to_vec()
        })
        .collect()
}

/// Sample counts on both sides of every border.
fn counts(p: Params) -> Vec<usize> {
    let block = p.block_size as usize;
    let interval = p.interval();
    let segment = 64 * block;
    let mut counts = vec![
        1,
        block - 1,
        block,
        block + 1,
        interval - 1,
        interval,
        interval + 1,
        2 * interval - 1,
        2 * interval,
        2 * interval + 1,
        3 * interval + block + 1,
        segment - 1,
        segment,
        segment + 1,
    ];
    counts.sort_unstable();
    counts.dedup();
    counts
}

fn is_surplus(result: Result<Vec<u8>, CompressionError>) -> bool {
    matches!(
        result,
        Err(CompressionError::PayloadSizeMismatch { codec: "szip", .. })
    )
}

/// Both readers give `data` back from `stream`, whole and its first samples,
/// and refuse it where fewer samples are asked for than a further block holds.
///
/// Only the first interval is read in part: libaec, as a writer, records some
/// of the later offsets too early.
fn check(p: Params, pattern: Pattern, data: &[u8], stream: &[u8], offsets: &[u64]) {
    let width = p.width();
    let n = data.len() / width;
    let block = p.block_size as usize;
    let context = |reader: &str| format!("{p:?}, {pattern:?}, {n} samples, read by {reader}");

    // Fewer samples than written: the end of the previous interval always
    // shows the rest; the end of the previous block does where every block is
    // coded on its own.
    let mut shorter = vec![0, (n - 1) / p.interval() * p.interval()];
    if pattern == Pattern::Noise {
        shorter.push((n - 1) / block * block);
    }

    for (name, reader) in p.codecs() {
        let decoded = reader.decompress(stream, data.len());
        assert!(
            decoded.as_deref().is_ok_and(|d| d == data),
            "{}: {:?}",
            context(name),
            decoded.map(|d| d.len())
        );
        let first = n.min(p.interval()) * width;
        let part = reader.decompress_range_sized(stream, offsets, 0, first, data.len() as u64);
        assert!(
            part.as_deref().is_ok_and(|d| d == &data[..first]),
            "{}, first interval",
            context(name)
        );
        for &fewer in &shorter {
            assert!(
                is_surplus(reader.decompress(stream, fewer * width)),
                "{}, asked for {fewer}",
                context(name)
            );
            // A part shows it by the offsets, one for each interval: two
            // further ones always do.
            if fewer > 0 && offsets.len() > fewer.div_ceil(p.interval()) + 1 {
                let part = reader.decompress_range_sized(
                    stream,
                    offsets,
                    0,
                    width,
                    (fewer * width) as u64,
                );
                assert!(is_surplus(part), "{}, part of {fewer}", context(name));
            }
        }
    }
}

fn write_and_check(p: Params, pattern: Pattern, n: usize) {
    let data = samples(pattern, n, p.width());
    for (writer, codec) in p.codecs() {
        let written = codec
            .compress(&data)
            .unwrap_or_else(|e| panic!("{p:?}, {pattern:?}, {n} samples, {writer}: {e}"));
        let offsets = written.block_offsets.unwrap();
        assert_eq!(offsets.len(), n.div_ceil(p.interval()), "{p:?}, {n}");
        check(p, pattern, &data, &written.data, &offsets);
    }
}

fn table(bits: u32) {
    for block_size in [8, 16, 32, 64] {
        for rsi in [1, 2, 65, 128] {
            for flags in [PREPROCESS, PREPROCESS | SIGNED | MSB, 0] {
                let p = Params {
                    bits,
                    block_size,
                    rsi,
                    flags,
                };
                for n in counts(p) {
                    for pattern in PATTERNS {
                        write_and_check(p, pattern, n);
                    }
                }
            }
        }
    }
}

#[test]
fn streams_of_8_bit_samples_end_where_the_reader_expects() {
    table(8);
}

#[test]
fn streams_of_16_bit_samples_end_where_the_reader_expects() {
    table(16);
}

#[test]
fn streams_of_24_bit_samples_end_where_the_reader_expects() {
    table(24);
}

#[test]
fn streams_of_32_bit_samples_end_where_the_reader_expects() {
    table(32);
}

/// The longest interval: 4096 blocks of 64 samples.
#[test]
fn streams_of_the_longest_interval_end_where_the_reader_expects() {
    let p = Params {
        bits: 16,
        block_size: 64,
        rsi: 4096,
        flags: PREPROCESS,
    };
    for n in [p.interval() - 1, p.interval(), p.interval() + 1] {
        for pattern in [Pattern::Noise, Pattern::NoiseThenConstant] {
            write_and_check(p, pattern, n);
        }
    }
}

/// Zero bytes after the stream are padding; a 1 bit is not.
#[test]
fn zero_bytes_after_a_stream_are_padding() {
    for flags in [PREPROCESS, 0] {
        for pattern in PATTERNS {
            let p = Params {
                bits: 16,
                block_size: 16,
                rsi: 4,
                flags,
            };
            let data = samples(pattern, 100, 2);
            for (_, codec) in p.codecs() {
                let written = codec.compress(&data).unwrap();
                let mut stream = written.data;
                stream.extend([0; 9]);
                check(p, pattern, &data, &stream, &written.block_offsets.unwrap());
                // A 1 bit after the zeros is refused, as surplus or as a
                // block that does not fit.
                stream.push(1);
                for (name, reader) in p.codecs() {
                    assert!(
                        reader.decompress(&stream, data.len()).is_err(),
                        "{pattern:?}, flags {flags}, {name}"
                    );
                }
            }
        }
    }
}

/// Other CCSDS writers may pad every interval to a whole byte (`AEC_PAD_RSI`).
/// Our writers do not, so each interval is written here as a stream of its own,
/// which ends at a whole byte.
#[cfg(feature = "szip")]
#[test]
fn padded_intervals_are_not_taken_for_surplus() {
    use tensogram_encodings::libaec::{AecParams, aec_compress_no_offsets, aec_decompress};

    let params = |flags| AecParams {
        bits_per_sample: 8,
        block_size: 8,
        rsi: 2,
        flags,
    };
    let data: Vec<u8> = (0..160u32).map(|i| (i * i * 7 % 251) as u8).collect();
    let mut stream = Vec::new();
    let mut padded = 0;
    for interval in data.chunks(16) {
        let part = aec_compress_no_offsets(interval, &params(PREPROCESS)).unwrap();
        // The last bit of a block is a 1 or part of a sample: with a 0 there,
        // the interval may end before the whole byte.
        padded += usize::from(part.last().is_some_and(|byte| byte & 1 == 0));
        stream.extend(part);
    }
    assert!(padded > 1, "no padding to test");

    let pad_rsi = params(PREPROCESS | PAD_RSI);
    for intervals in 1..=10 {
        let end: usize = data[..intervals * 16]
            .chunks(16)
            .map(|part| {
                aec_compress_no_offsets(part, &params(PREPROCESS))
                    .unwrap()
                    .len()
            })
            .sum();
        let n = intervals * 16;
        assert_eq!(
            aec_decompress(&stream[..end], n, &pad_rsi).unwrap(),
            data[..n]
        );
        if intervals < 10 {
            assert!(is_surplus(aec_decompress(&stream, n, &pad_rsi)));
        }
    }
}
