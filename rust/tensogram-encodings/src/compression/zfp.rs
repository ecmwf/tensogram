// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

use super::{CompressResult, CompressionError, Compressor};
use crate::pipeline::{ByteOrder, ZfpMode, bytes_to_f64, f64_to_bytes};
use crate::zfp_ffi;

/// ZFP compressor for floating-point data.
///
/// ZFP operates directly on typed floating-point arrays, so it replaces
/// both encoding and compression in the pipeline. Use with
/// `encoding: "none"`, `filter: "none"`, `compression: "zfp"`.
///
/// In fixed-rate mode, each block compresses to a fixed number of bits,
/// enabling random access via `decompress_range`.
pub struct ZfpCompressor {
    pub mode: ZfpMode,
    pub num_values: usize,
    /// Byte order of the float64 bytes on both sides of the codec: the
    /// input to `compress` is read in this order and the output of
    /// `decompress` is written in it, as a lossless codec would hand the
    /// bytes back.  It is the descriptor's `byte_order`; the compressed
    /// stream itself does not depend on it.
    pub byte_order: ByteOrder,
}

impl Compressor for ZfpCompressor {
    fn compress(&self, data: &[u8]) -> Result<CompressResult, CompressionError> {
        let values = bytes_to_f64(data, self.byte_order)
            .map_err(|e| CompressionError::Zfp(e.to_string()))?;
        // The stream does not record its length, so a decoder could not
        // notice the difference.
        if values.len() != self.num_values {
            return Err(CompressionError::Zfp(format!(
                "the input holds {} values, but the array has {}",
                values.len(),
                self.num_values
            )));
        }
        let compressed = zfp_ffi::zfp_compress_f64(&values, &self.mode)?;
        Ok(CompressResult {
            data: compressed,
            block_offsets: None,
        })
    }

    fn decompress(&self, data: &[u8], _expected_size: usize) -> Result<Vec<u8>, CompressionError> {
        let values = zfp_ffi::zfp_decompress_f64(data, self.num_values, &self.mode)?;
        f64_to_bytes(&values, self.byte_order).map_err(|e| CompressionError::Zfp(e.to_string()))
    }

    fn decompress_range(
        &self,
        data: &[u8],
        _block_offsets: &[u64],
        byte_pos: usize,
        byte_size: usize,
    ) -> Result<Vec<u8>, CompressionError> {
        // Convert byte range to sample range (f64 = 8 bytes)
        let sample_offset = byte_pos / 8;
        let sample_count = byte_size / 8;

        let values = zfp_ffi::zfp_decompress_range_f64(
            data,
            self.num_values,
            &self.mode,
            sample_offset,
            sample_count,
        )?;

        f64_to_bytes(&values, self.byte_order).map_err(|e| CompressionError::Zfp(e.to_string()))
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
    fn zfp_compressor_round_trip() {
        let data = smooth_data(512);
        let compressor = ZfpCompressor {
            mode: ZfpMode::FixedRate { rate: 16.0 },
            num_values: 512,
            byte_order: ByteOrder::native(),
        };

        let result = compressor.compress(&data).unwrap();
        let decompressed = compressor.decompress(&result.data, data.len()).unwrap();
        assert_eq!(decompressed.len(), data.len());
    }

    #[test]
    fn zfp_compressor_range_out_of_bounds_propagates_error() {
        // The compressor's `decompress_range` must propagate the underlying
        // `zfp_decompress_range_f64` error when the requested byte range
        // exceeds the stored values.
        let data = smooth_data(64);
        let compressor = ZfpCompressor {
            mode: ZfpMode::FixedRate { rate: 16.0 },
            num_values: 64,
            byte_order: ByteOrder::native(),
        };
        let result = compressor.compress(&data).unwrap();
        // Ask for samples beyond the 64 encoded (byte_pos 512 = sample 64).
        let err = compressor
            .decompress_range(&result.data, &[], 512, 512)
            .expect_err("range past the encoded values must propagate an error");
        assert!(matches!(err, CompressionError::Zfp(_)));
    }

    #[test]
    fn zfp_compress_rejects_misaligned_length() {
        // 12 bytes is not a multiple of 8 (f64 width) — must surface a
        // structured Zfp error, not panic.
        let compressor = ZfpCompressor {
            mode: ZfpMode::FixedRate { rate: 16.0 },
            num_values: 1,
            byte_order: ByteOrder::native(),
        };
        let result = compressor.compress(&[0u8; 12]);
        assert!(result.is_err(), "non-8-aligned input must be rejected");
        match result {
            Err(CompressionError::Zfp(msg)) => assert!(msg.contains("multiple of 8")),
            Err(other) => panic!("expected Zfp misalignment error, got {other:?}"),
            Ok(_) => unreachable!(),
        }
    }

    #[test]
    fn zfp_decompress_big_endian_output() {
        // Big-endian in, big-endian out.
        let data: Vec<u8> = smooth_data(64)
            .as_chunks::<8>()
            .0
            .iter()
            .flat_map(|c| f64::from_ne_bytes(*c).to_be_bytes())
            .collect();
        let compressor = ZfpCompressor {
            mode: ZfpMode::FixedRate { rate: 24.0 },
            num_values: 64,
            byte_order: ByteOrder::Big,
        };
        let result = compressor.compress(&data).unwrap();
        let decoded = compressor.decompress(&result.data, data.len()).unwrap();
        assert_eq!(decoded.len(), data.len());

        for (input, output) in data
            .as_chunks::<8>()
            .0
            .iter()
            .zip(decoded.as_chunks::<8>().0.iter())
        {
            let original = f64::from_be_bytes(*input);
            let v = f64::from_be_bytes(*output);
            assert!((original - v).abs() < 1e-4, "orig={original}, dec={v}");
        }
    }

    #[test]
    fn zfp_compressor_range_decode() {
        let data = smooth_data(512);
        let compressor = ZfpCompressor {
            mode: ZfpMode::FixedRate { rate: 16.0 },
            num_values: 512,
            byte_order: ByteOrder::native(),
        };

        let result = compressor.compress(&data).unwrap();
        let full = compressor.decompress(&result.data, data.len()).unwrap();

        // Decode samples 100..200 (byte range 800..1600)
        let partial = compressor
            .decompress_range(&result.data, &[], 800, 800)
            .unwrap();
        assert_eq!(partial.len(), 800);
        assert_eq!(&partial[..], &full[800..1600]);
    }
}
