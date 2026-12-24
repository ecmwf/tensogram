// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

use super::{CompressResult, CompressionError, Compressor};

pub struct Lz4Compressor;

/// Decompress a block that starts with its decoded size, which must be
/// `expected_size`.
///
/// Nothing vouches for the size in the block, so it is compared before any
/// memory is reserved.
pub(crate) fn decompress_to_size(
    data: &[u8],
    expected_size: usize,
) -> Result<Vec<u8>, CompressionError> {
    let failed = |e: &dyn std::fmt::Display| CompressionError::Lz4(e.to_string());
    let (size, block) = lz4_flex::block::uncompressed_size(data).map_err(|e| failed(&e))?;
    if size != expected_size {
        return Err(CompressionError::DecodedSizeMismatch {
            codec: "lz4",
            expected: expected_size,
            actual: size as u64,
        });
    }
    let mut out = try_zeroed(size).ok_or_else(|| {
        CompressionError::Lz4(format!(
            "failed to reserve {size} bytes for decompression"
        ))
    })?;
    let written = lz4_flex::block::decompress_into(block, &mut out).map_err(|e| failed(&e))?;
    out.truncate(written);
    Ok(out)
}

/// `vec![0; len]`, or `None` where that would end the process for lack of
/// memory.  Filling a reserved `Vec` with zeros instead would write the whole
/// buffer once more than needed: the allocator hands out large zeroed blocks
/// without touching them.
fn try_zeroed(len: usize) -> Option<Vec<u8>> {
    if len == 0 {
        return Some(Vec::new());
    }
    let layout = std::alloc::Layout::array::<u8>(len).ok()?;
    // SAFETY: the layout is not empty.
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    if ptr.is_null() {
        return None;
    }
    // SAFETY: the global allocator returned `len` initialised bytes with the
    // layout of a `Vec<u8>` of that capacity.
    Some(unsafe { Vec::from_raw_parts(ptr, len, len) })
}

impl Compressor for Lz4Compressor {
    fn compress(&self, data: &[u8]) -> Result<CompressResult, CompressionError> {
        let compressed = lz4_flex::compress_prepend_size(data);
        Ok(CompressResult {
            data: compressed,
            block_offsets: None,
        })
    }

    fn decompress(&self, data: &[u8], expected_size: usize) -> Result<Vec<u8>, CompressionError> {
        decompress_to_size(data, expected_size)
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
    fn lz4_round_trip() {
        let data: Vec<u8> = (0..4096).map(|i| (i % 256) as u8).collect();
        let compressor = Lz4Compressor;

        let result = compressor.compress(&data).unwrap();
        assert!(result.block_offsets.is_none());

        let decompressed = compressor.decompress(&result.data, data.len()).unwrap();
        assert_eq!(decompressed, data);
    }

    #[test]
    fn try_zeroed_gives_up_instead_of_ending_the_process() {
        assert_eq!(try_zeroed(0), Some(Vec::new()));
        assert_eq!(try_zeroed(3), Some(vec![0; 3]));
        assert_eq!(try_zeroed(isize::MAX as usize), None);
        assert_eq!(try_zeroed(usize::MAX), None);
    }

    #[test]
    fn lz4_range_not_supported() {
        let compressor = Lz4Compressor;
        let result = compressor.decompress_range(&[0], &[], 0, 1);
        assert!(matches!(result, Err(CompressionError::RangeNotSupported)));
    }
}
