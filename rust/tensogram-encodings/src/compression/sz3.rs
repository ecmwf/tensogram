// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

use super::{CompressResult, CompressionError, Compressor};
use crate::pipeline::{ByteOrder, Sz3ErrorBound, bytes_to_f64, f64_to_bytes};

fn map_err(e: tensogram_sz3::SZ3Error) -> CompressionError {
    CompressionError::Sz3(format!("{e:?}"))
}

fn to_sz3_bound(bound: &Sz3ErrorBound) -> tensogram_sz3::ErrorBound {
    match bound {
        Sz3ErrorBound::Absolute(v) => tensogram_sz3::ErrorBound::Absolute(*v),
        Sz3ErrorBound::Relative(v) => tensogram_sz3::ErrorBound::Relative(*v),
        Sz3ErrorBound::Psnr(v) => tensogram_sz3::ErrorBound::PSNR(*v),
    }
}

/// SZ3 error-bounded lossy compressor for floating-point data.
///
/// Like ZFP, SZ3 operates on typed floating-point arrays. Use with
/// `encoding: "none"`, `filter: "none"`, `compression: "sz3"`.
pub struct Sz3Compressor {
    pub error_bound: Sz3ErrorBound,
    pub num_values: usize,
    /// Byte order of the float64 bytes on both sides of the codec: the
    /// input to `compress` is read in this order and the output of
    /// `decompress` is written in it, as a lossless codec would hand the
    /// bytes back.  It is the descriptor's `byte_order`; the compressed
    /// stream itself does not depend on it.
    pub byte_order: ByteOrder,
}

impl Compressor for Sz3Compressor {
    fn compress(&self, data: &[u8]) -> Result<CompressResult, CompressionError> {
        let values = bytes_to_f64(data, self.byte_order)
            .map_err(|e| CompressionError::Sz3(e.to_string()))?;
        if values.len() != self.num_values {
            return Err(CompressionError::Sz3(format!(
                "the input holds {} values, but the array has {}",
                values.len(),
                self.num_values
            )));
        }
        // SZ3 has no dimension of length zero (its builder panics on one), so
        // an empty array is an empty payload.
        if values.is_empty() {
            return Ok(CompressResult {
                data: Vec::new(),
                block_offsets: None,
            });
        }
        let dimensioned = tensogram_sz3::DimensionedData::<f64, _>::build(&values)
            .dim(values.len())
            .map_err(map_err)?
            .finish()
            .map_err(map_err)?;

        let compressed = tensogram_sz3::compress(&dimensioned, to_sz3_bound(&self.error_bound))
            .map_err(map_err)?;

        Ok(CompressResult {
            data: compressed,
            block_offsets: None,
        })
    }

    fn decompress(&self, data: &[u8], _expected_size: usize) -> Result<Vec<u8>, CompressionError> {
        match (self.num_values, data.is_empty()) {
            (0, true) => return Ok(Vec::new()),
            (0, false) | (_, true) => {
                return Err(CompressionError::PayloadSizeMismatch {
                    codec: "sz3",
                    reason: format!(
                        "a {}-byte stream cannot hold {} values (truncated or malformed payload)",
                        data.len(),
                        self.num_values
                    ),
                });
            }
            _ => {}
        }
        // Before the values are reserved: the count in the stream is only the
        // payload's claim.  SZ3 itself still sizes the buffer of its inner
        // zstd step from the stream.
        let held = tensogram_sz3::decompressed_len(data).map_err(map_err)?;
        if held != self.num_values {
            return Err(CompressionError::DecodedSizeMismatch {
                codec: "sz3",
                expected: (self.num_values as u64).saturating_mul(8),
                actual: (held as u64).saturating_mul(8),
            });
        }
        let (_config, dimensioned) = tensogram_sz3::decompress::<f64, _>(data).map_err(map_err)?;
        f64_to_bytes(dimensioned.data(), self.byte_order)
            .map_err(|e| CompressionError::Sz3(e.to_string()))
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

    fn smooth_data(n: usize) -> Vec<u8> {
        (0..n)
            .map(|i| (i as f64 / n as f64 * std::f64::consts::PI).sin())
            .flat_map(|v| v.to_ne_bytes())
            .collect()
    }

    #[test]
    fn sz3_round_trip_absolute() {
        let data = smooth_data(512);
        let tol = 1e-4;
        let compressor = Sz3Compressor {
            error_bound: Sz3ErrorBound::Absolute(tol),
            num_values: 512,
            byte_order: ByteOrder::native(),
        };

        let result = compressor.compress(&data).unwrap();
        let decompressed = compressor.decompress(&result.data, data.len()).unwrap();
        assert_eq!(decompressed.len(), data.len());

        // Verify within tolerance
        let orig: Vec<f64> = data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_ne_bytes(*c))
            .collect();
        let dec: Vec<f64> = decompressed
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_ne_bytes(*c))
            .collect();
        for (o, d) in orig.iter().zip(dec.iter()) {
            assert!(
                (o - d).abs() <= tol,
                "orig={o}, dec={d}, diff={}",
                (o - d).abs()
            );
        }
    }

    #[test]
    fn sz3_compress_rejects_misaligned_length() {
        // 13 bytes is not a multiple of 8 (f64 width) — a structured Sz3
        // error, not a panic.
        let compressor = Sz3Compressor {
            error_bound: Sz3ErrorBound::Absolute(1e-4),
            num_values: 1,
            byte_order: ByteOrder::native(),
        };
        let result = compressor.compress(&[0u8; 13]);
        assert!(result.is_err(), "non-8-aligned input must be rejected");
        match result {
            Err(CompressionError::Sz3(msg)) => assert!(msg.contains("multiple of 8")),
            Err(other) => panic!("expected Sz3 misalignment error, got {other:?}"),
            Ok(_) => unreachable!(),
        }
    }

    #[test]
    fn sz3_decompress_big_endian_output() {
        // Big-endian in, big-endian out.
        let data: Vec<u8> = smooth_data(256)
            .as_chunks::<8>()
            .0
            .iter()
            .flat_map(|c| f64::from_ne_bytes(*c).to_be_bytes())
            .collect();
        let tol = 1e-4;
        let compressor = Sz3Compressor {
            error_bound: Sz3ErrorBound::Absolute(tol),
            num_values: 256,
            byte_order: ByteOrder::Big,
        };
        let result = compressor.compress(&data).unwrap();
        let decoded = compressor.decompress(&result.data, data.len()).unwrap();
        assert_eq!(decoded.len(), data.len());

        let orig: Vec<f64> = data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_be_bytes(*c))
            .collect();
        let dec: Vec<f64> = decoded
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_be_bytes(*c))
            .collect();
        for (o, d) in orig.iter().zip(dec.iter()) {
            assert!((o - d).abs() <= tol, "orig={o}, dec={d}");
        }
    }

    #[test]
    fn sz3_round_trip_relative_and_psnr() {
        // Exercise the `Relative` and `PSNR` arms of `to_sz3_bound`, which
        // the absolute-only round-trip test never reaches.
        let data = smooth_data(512);
        for bound in [Sz3ErrorBound::Relative(1e-3), Sz3ErrorBound::Psnr(80.0)] {
            let compressor = Sz3Compressor {
                error_bound: bound,
                num_values: 512,
                byte_order: ByteOrder::native(),
            };
            let result = compressor.compress(&data).unwrap();
            let decoded = compressor.decompress(&result.data, data.len()).unwrap();
            assert_eq!(decoded.len(), data.len());
        }
    }

    #[test]
    fn sz3_range_not_supported() {
        let compressor = Sz3Compressor {
            error_bound: Sz3ErrorBound::Absolute(1e-4),
            num_values: 100,
            byte_order: ByteOrder::native(),
        };
        let result = compressor.decompress_range(&[0], &[], 0, 1);
        assert!(matches!(result, Err(CompressionError::RangeNotSupported)));
    }

    /// SEC-010 (HIGH, found by `fuzz_codec_decode`): the SZ3 C++ header
    /// parser (`sz3_decompress_config`) read the 16-byte header and a
    /// config trailer from an attacker buffer without bounds-checking it
    /// against the length, causing out-of-bounds reads (ASan SEGV) in
    /// `SZ3::read` / `Config::load` — reachable from a hostile `.tgm`
    /// with `compression=sz3`.  Truncated / malformed streams must now
    /// return a structured error instead of reading out of bounds.
    #[test]
    fn sec010_sz3_truncated_stream_rejected_not_oob() {
        let compressor = Sz3Compressor {
            error_bound: Sz3ErrorBound::Absolute(1e-4),
            num_values: 512,
            byte_order: ByteOrder::native(),
        };
        // The exact fuzzer trigger class: a few bytes claiming many values.
        let err = compressor
            .decompress(&[87u8], 512 * 8)
            .expect_err("a 1-byte SZ3 stream must be rejected, not read OOB");
        assert!(matches!(
            err,
            CompressionError::Sz3(_) | CompressionError::Unknown(_)
        ));

        // Sweep tiny/short buffers — none may read out of bounds.
        for len in [0usize, 1, 7, 8, 15, 16, 17, 24] {
            let tiny = vec![0xCDu8; len];
            let _ = compressor.decompress(&tiny, 512 * 8); // must not SEGV
        }
    }
}
