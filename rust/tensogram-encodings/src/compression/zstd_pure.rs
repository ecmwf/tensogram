// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

use super::{CompressResult, CompressionError, Compressor};

use std::io::{self, Read};

use ruzstd::decoding::errors::{FrameDecoderError, ReadFrameHeaderError};
use ruzstd::decoding::{BlockDecodingStrategy, FrameDecoder};

pub struct ZstdPureCompressor {
    pub level: i32,
}

/// Read `decoder` to its end, into at most `expected_size` bytes.
///
/// The buffer grows with the output, from a first guess based on the length of
/// the payload, and never past `expected_size`.  The decoder's own window is
/// not bounded by it: ruzstd reserves what a frame header asks, up to 128 MiB.
fn read_up_to(
    mut decoder: impl Read,
    payload_len: usize,
    expected_size: usize,
) -> Result<Vec<u8>, CompressionError> {
    let failed = |e: io::Error| CompressionError::Zstd(e.to_string());
    let mut out: Vec<u8> = Vec::new();
    let mut step = payload_len.saturating_mul(4).max(64 * 1024);
    while out.len() < expected_size {
        let room = step.min(expected_size - out.len());
        out.try_reserve_exact(room).map_err(|e| {
            CompressionError::Zstd(format!(
                "failed to reserve {room} more bytes for decompression: {e}"
            ))
        })?;
        let read = (&mut decoder)
            .take(room as u64)
            .read_to_end(&mut out)
            .map_err(failed)?;
        if read < room {
            return Ok(out);
        }
        step = out.len();
    }
    // The decoder must be at its end: this also reads what follows the last
    // output, so that a damaged tail is reported.
    if decoder.read(&mut [0]).map_err(failed)? != 0 {
        return Err(CompressionError::DecodedSizeExceeded {
            codec: "zstd",
            expected: expected_size,
        });
    }
    Ok(out)
}

/// The content of every zstd frame of a payload, one after the other, as
/// libzstd reads them.  Skippable frames hold no content.
struct Frames<'a> {
    /// What the decoder has not read yet.
    rest: &'a [u8],
    decoder: FrameDecoder,
}

impl Frames<'_> {
    /// Start the next frame, or step over a skippable one.
    fn start_frame(&mut self) -> io::Result<()> {
        match self.decoder.reset(&mut self.rest) {
            Ok(()) => Ok(()),
            Err(FrameDecoderError::ReadFrameHeaderError(ReadFrameHeaderError::SkipFrame {
                length,
                ..
            })) => {
                self.rest = usize::try_from(length)
                    .ok()
                    .and_then(|length| self.rest.get(length..))
                    .ok_or_else(|| io::Error::other("truncated skippable frame"))?;
                Ok(())
            }
            Err(e) => Err(io::Error::other(e)),
        }
    }
}

impl Read for Frames<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            while self.decoder.can_collect() == 0 && !self.decoder.is_finished() {
                self.decoder
                    .decode_blocks(&mut self.rest, BlockDecodingStrategy::UptoBlocks(1))
                    .map_err(io::Error::other)?;
            }
            let read = self.decoder.read(buf)?;
            if read > 0 || self.rest.is_empty() {
                return Ok(read);
            }
            self.start_frame()?;
        }
    }
}

impl Compressor for ZstdPureCompressor {
    fn compress(&self, data: &[u8]) -> Result<CompressResult, CompressionError> {
        // ruzstd currently only supports Uncompressed and Fastest levels.
        // Map all compression levels to Fastest (level ≥ 1).
        let level = if self.level < 1 {
            ruzstd::encoding::CompressionLevel::Uncompressed
        } else {
            ruzstd::encoding::CompressionLevel::Fastest
        };
        let cursor = std::io::Cursor::new(data);
        let compressed = ruzstd::encoding::compress_to_vec(cursor, level);
        Ok(CompressResult {
            data: compressed,
            block_offsets: None,
        })
    }

    fn decompress(&self, data: &[u8], expected_size: usize) -> Result<Vec<u8>, CompressionError> {
        let frames = Frames {
            rest: data,
            decoder: FrameDecoder::new(),
        };
        read_up_to(frames, data.len(), expected_size)
    }

    fn decompress_range(
        &self,
        _data: &[u8],
        _block_offsets: &[u64],
        _byte_pos: usize,
        _byte_size: usize,
    ) -> Result<Vec<u8>, CompressionError> {
        Err(CompressionError::RangeNotSupported)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zstd_pure_round_trip() {
        let data: Vec<u8> = (0..4096).map(|i| (i % 256) as u8).collect();
        let compressor = ZstdPureCompressor { level: 3 };

        let result = compressor.compress(&data).unwrap();
        assert!(result.block_offsets.is_none());

        let decompressed = compressor.decompress(&result.data, data.len()).unwrap();
        assert_eq!(decompressed, data);
    }

    #[test]
    fn zstd_pure_range_not_supported() {
        let compressor = ZstdPureCompressor { level: 3 };
        let result = compressor.decompress_range(&[0], &[], 0, 1);
        assert!(matches!(result, Err(CompressionError::RangeNotSupported)));
    }
}
