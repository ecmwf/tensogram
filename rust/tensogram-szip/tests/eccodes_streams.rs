// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! Streams that ecCodes wrote as CCSDS packing from real forecast fields, read
//! against the samples that ecCodes reads from them with libaec.
//! `data/eccodes/README.md` says where they come from and how to make them again.
//!
//! Each stream starts with a Second Extension block in the place that holds the
//! reference sample, where one sample of the first pair is not coded.

use tensogram_szip::{
    AEC_DATA_3BYTE, AEC_DATA_MSB, AEC_DATA_PREPROCESS, AecParams, aec_decompress,
    aec_decompress_range, aec_interval_offsets,
};

const BLOCK_SIZE: u32 = 32;
const RSI: u32 = 128;
const INTERVAL: usize = (BLOCK_SIZE * RSI) as usize;

struct Stream {
    name: &'static str,
    bits: u32,
    compressed: &'static [u8],
    /// The samples, most significant byte first, in whole bytes each.
    samples: &'static [u8],
}

impl Stream {
    fn params(&self) -> AecParams {
        AecParams {
            bits_per_sample: self.bits,
            block_size: BLOCK_SIZE,
            rsi: RSI,
            flags: AEC_DATA_3BYTE | AEC_DATA_MSB | AEC_DATA_PREPROCESS,
        }
    }

    fn width(&self) -> usize {
        self.bits.div_ceil(8) as usize
    }

    fn count(&self) -> usize {
        self.samples.len() / self.width()
    }

    /// Require `got` to be the samples from `first` on, `count` of them.
    fn assert_samples(&self, got: &[u8], first: usize, count: usize) {
        let width = self.width();
        let want = &self.samples[first * width..(first + count) * width];
        assert_eq!(got.len(), want.len(), "{}: bytes returned", self.name);
        let wrong: Vec<usize> = got
            .chunks(width)
            .zip(want.chunks(width))
            .enumerate()
            .filter(|(_, (got, want))| got != want)
            .map(|(i, _)| first + i)
            .collect();
        assert!(
            wrong.is_empty(),
            "{}: {} of {count} samples from {first} on are wrong, the first at {}",
            self.name,
            wrong.len(),
            wrong[0]
        );
    }

    fn check_complete(&self) {
        let got = aec_decompress(self.compressed, self.samples.len(), &self.params()).unwrap();
        self.assert_samples(&got, 0, self.count());
    }

    fn check_parts(&self) {
        let params = self.params();
        let width = self.width();
        let count = self.count();
        let intervals = count.div_ceil(INTERVAL);
        assert_eq!(intervals, 2, "{}: the parts below need two", self.name);
        let offsets = aec_interval_offsets(self.compressed, intervals, &params).unwrap();

        let parts = [
            // Inside the first block, with and without the reference sample.
            (0, BLOCK_SIZE as usize),
            (5, 1),
            // Over the border of the two intervals.
            (INTERVAL - 40, 80),
            // The second interval, to the last sample.
            (INTERVAL, count - INTERVAL),
            (count - 1, 1),
        ];
        for (first, length) in parts {
            let got = aec_decompress_range(
                self.compressed,
                &offsets,
                first * width,
                length * width,
                &params,
            )
            .unwrap();
            self.assert_samples(&got, first, length);
        }
    }

    /// The code of a Second Extension block is one more zero bit than the other
    /// codes have bits, then a 1.
    fn check_starts_with_second_extension(&self) {
        let code_bits = if self.bits > 8 { 4 } else { 3 };
        assert_eq!(
            self.compressed[0] >> (7 - code_bits),
            1,
            "{}: the first block is not coded with Second Extension",
            self.name
        );
    }

    fn check(&self) {
        self.check_starts_with_second_extension();
        self.check_complete();
        self.check_parts();
    }
}

macro_rules! stream {
    ($name:literal, $bits:literal) => {
        Stream {
            name: $name,
            bits: $bits,
            compressed: include_bytes!(concat!("data/eccodes/", $name, ".ccsds")),
            samples: include_bytes!(concat!("data/eccodes/", $name, ".samples")),
        }
    };
}

#[test]
fn relative_humidity_in_8_bits() {
    stream!("r850_8bit", 8).check();
}

#[test]
fn geopotential_height_in_12_bits() {
    stream!("gh300_12bit", 12).check();
}

#[test]
fn precipitation_rate_in_16_bits() {
    stream!("tprate_16bit", 16).check();
}
