// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

use std::sync::Once;

use blosc2::chunk::{Chunk, SChunk};
use blosc2::{CParams, CompressAlgo, DParams};

use super::blosc2_frame::{self, Content, StoredChunk};
use super::{CompressResult, CompressionError, Compressor};
use crate::pipeline::Blosc2Codec;

/// Default maximum size of a single SChunk chunk, in bytes (256 MiB).
///
/// Blosc2 enforces a hard per-call limit of
/// `BLOSC2_MAX_BUFFERSIZE = INT_MAX - 32 ≈ 2 GiB` on every compression call
/// (see `c-blosc2/include/blosc2.h`, `BLOSC2_MAX_BUFFERSIZE`), so any buffer
/// larger than this limit passed in a single `SChunk::append()` fails with
/// `MaxBufsizeExceeded`. To support arrays bigger than that, the compressor
/// splits its input across multiple SChunk chunks of up to
/// `DEFAULT_BLOSC2_CHUNK_BYTES` bytes each.
///
/// 256 MiB matches the upper cap used by python-blosc2's `SChunk.__init__`
/// (see `python-blosc2/src/blosc2/schunk.py`). It keeps the number of
/// chunks small on multi-GiB payloads while staying comfortably below the
/// 2 GiB per-call limit and the per-append working-set pressure that a
/// larger chunk would impose.
pub const DEFAULT_BLOSC2_CHUNK_BYTES: usize = 256 * 1024 * 1024;

/// C-Blosc2's hard per-call compression buffer limit, in bytes.
///
/// Any single `SChunk::append()` whose input exceeds this returns
/// `MaxBufsizeExceeded`.  Defined as `INT_MAX - BLOSC2_MAX_OVERHEAD`
/// in `c-blosc2/include/blosc2.h` (overhead = extended header = 32 B).
/// Crate-private — the chunking logic in `compress_with_chunk_bytes`
/// clamps the requested chunk size to this value so the multi-append
/// path is always legal even if a caller (or a future regression)
/// requests something larger.
const BLOSC2_MAX_BUFFERSIZE: usize = (i32::MAX as usize) - 32;

/// Ensure the blosc2 C library is initialized.
///
/// Workaround: the `blosc2` crate (v0.2.2) calls `blosc2_init()` inside
/// `SChunk::new()` but not where it only decompresses. Decode-only processes
/// that never compress will hit an uninitialized library and fail.
fn ensure_blosc2_init() {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        // SAFETY: blosc2_init() has no preconditions and is safe to call multiple times.
        unsafe { blosc2_sys::blosc2_init() };
    });
}

pub(super) fn map_err(e: blosc2::Error) -> CompressionError {
    CompressionError::Blosc2(format!("{e:?}"))
}

pub(crate) fn codec_to_algo(codec: &Blosc2Codec) -> CompressAlgo {
    match codec {
        Blosc2Codec::Blosclz => CompressAlgo::Blosclz,
        Blosc2Codec::Lz4 => CompressAlgo::Lz4,
        Blosc2Codec::Lz4hc => CompressAlgo::Lz4hc,
        Blosc2Codec::Zlib => CompressAlgo::Zlib,
        Blosc2Codec::Zstd => CompressAlgo::Zstd,
    }
}

pub struct Blosc2Compressor {
    pub codec: Blosc2Codec,
    pub clevel: i32,
    pub typesize: usize,
    /// Number of threads blosc2 may use internally (forwarded to
    /// `CParams::nthreads` / `DParams::nthreads`).  `0` means
    /// "sequential" — blosc2 is told to use exactly 1 thread, giving
    /// byte-identical output to previous releases.  Values `>= 1` are
    /// passed through verbatim.
    pub nthreads: u32,
}

/// Normalise the tensogram `nthreads` semantics (0 == sequential) to
/// blosc2's which has `.nthreads(x).max(1)` as its internal clamp but
/// where an explicit 1 is the canonical single-threaded setting.
#[inline]
fn blosc2_nthreads(n: u32) -> usize {
    if n == 0 { 1 } else { n as usize }
}

/// Derive the effective per-chunk byte size from a caller's request.
///
/// - Floored to a multiple of `typesize` so non-tail SChunk appends
///   are aligned for blosc2's shuffle / bitshuffle filters.
/// - Clamped downward to [`BLOSC2_MAX_BUFFERSIZE`] so every
///   `SChunk::append()` call stays legal regardless of how the caller
///   (or a mis-validated `typesize`) arrived here.
/// - Clamped upward to at least one `typesize` so chunks always hold
///   at least one element; in the `requested < typesize` edge case
///   the effective size therefore exceeds the request.
/// - `typesize == 0` is treated as 1 for arithmetic well-definedness
///   (blosc2 itself rejects 0 in `CParams::typesize()` earlier, this
///   is defence in depth).
///
/// Extracted from `Blosc2Compressor::compress_with_chunk_bytes` so the
/// clamp properties can be unit-tested without allocating multi-GiB
/// buffers.
#[inline]
fn effective_chunk_bytes(requested: usize, typesize: usize) -> usize {
    let ts = typesize.max(1);
    let capped = requested.min(BLOSC2_MAX_BUFFERSIZE);
    ((capped / ts).max(1) * ts).min(BLOSC2_MAX_BUFFERSIZE)
}

impl Blosc2Compressor {
    fn build_cparams(&self) -> Result<CParams, CompressionError> {
        let algo = codec_to_algo(&self.codec);
        let mut cparams = CParams::default();
        cparams
            .compressor(algo)
            .clevel(self.clevel as u32)
            .typesize(self.typesize)
            .map_err(map_err)?;
        cparams.nthreads(blosc2_nthreads(self.nthreads));
        Ok(cparams)
    }

    fn build_dparams(&self) -> DParams {
        let mut dparams = DParams::default();
        dparams.nthreads(blosc2_nthreads(self.nthreads));
        dparams
    }

    /// Compress `data` into an SChunk.  The effective per-chunk byte size
    /// is `requested_chunk_bytes` floored to a multiple of `typesize` and
    /// clamped to [`BLOSC2_MAX_BUFFERSIZE`] at the top.  In the edge case
    /// `requested_chunk_bytes < typesize` it is rounded UP to exactly one
    /// `typesize`, so the effective size can exceed the requested value
    /// when the caller asks for less than a single element.  Production
    /// callers never hit that edge because [`DEFAULT_BLOSC2_CHUNK_BYTES`]
    /// (256 MiB) is always comfortably larger than blosc2's maximum
    /// typesize (255 bytes).
    ///
    /// Private test seam so that unit tests can exercise the multi-chunk
    /// path with small buffers without having to allocate
    /// [`DEFAULT_BLOSC2_CHUNK_BYTES`] worth of scratch memory.  Production
    /// callers reach this via [`Compressor::compress`], which passes
    /// [`DEFAULT_BLOSC2_CHUNK_BYTES`].
    fn compress_with_chunk_bytes(
        &self,
        data: &[u8],
        requested_chunk_bytes: usize,
    ) -> Result<CompressResult, CompressionError> {
        ensure_blosc2_init();
        let mut cparams = self.build_cparams()?;
        let dparams = self.build_dparams();

        let chunk_bytes = effective_chunk_bytes(requested_chunk_bytes, self.typesize);

        // c-blosc2 keeps a chunk of zeros as a mark without bytes, and cannot
        // make it anew when its size is no multiple of the item size (packed
        // values can give such a size): releases up to 0.25.0 crash on it.
        // Only the last chunk can be of such a size.  Such data is written as
        // items of one byte.
        let zeros_of_odd_size = data.chunks(chunk_bytes).last().is_some_and(|last| {
            !last.len().is_multiple_of(self.typesize.max(1)) && last.iter().all(|&byte| byte == 0)
        });
        if zeros_of_odd_size {
            cparams.typesize(1).map_err(map_err)?;
        }

        let mut schunk = SChunk::new(cparams, dparams).map_err(map_err)?;

        if data.is_empty() {
            // Blosc2 cannot append an empty buffer.  A frame with no chunks
            // is how it holds no data, and `decompress` reads it as such.
        } else if data.len() <= chunk_bytes {
            // Fast path: inputs that fit in one chunk produce byte-identical
            // output to the pre-fix single-append codepath.
            schunk.append(data).map_err(map_err)?;
        } else {
            // Large input: split to stay below blosc2's per-call
            // `BLOSC2_MAX_BUFFERSIZE = INT_MAX - 32` limit.  The SChunk
            // format tolerates a single short trailing chunk (see
            // `blosc2_schunk_fill_special` in c-blosc2/blosc/schunk.c).
            for slice in data.chunks(chunk_bytes) {
                schunk.append(slice).map_err(map_err)?;
            }
        }

        let buf = schunk.to_buffer().map_err(map_err)?;
        Ok(CompressResult {
            data: buf.as_slice().to_vec(),
            block_offsets: None,
        })
    }
}

impl Compressor for Blosc2Compressor {
    fn compress(&self, data: &[u8]) -> Result<CompressResult, CompressionError> {
        self.compress_with_chunk_bytes(data, DEFAULT_BLOSC2_CHUNK_BYTES)
    }

    fn decompress(&self, data: &[u8], expected_size: usize) -> Result<Vec<u8>, CompressionError> {
        decompress_to_size(data, expected_size)
    }

    fn decompress_range(
        &self,
        data: &[u8],
        _block_offsets: &[u64],
        byte_pos: usize,
        byte_size: usize,
    ) -> Result<Vec<u8>, CompressionError> {
        ensure_blosc2_init();
        // See note in `decompress_to_size()` — decompression is single-threaded.
        let chunks = blosc2_frame::chunks(data)?;
        range_of(&chunks, byte_pos, byte_size, BLOSC2_MAX_BUFFERSIZE)
    }

    fn decompress_range_sized(
        &self,
        data: &[u8],
        _block_offsets: &[u64],
        byte_pos: usize,
        byte_size: usize,
        decoded_size: u64,
    ) -> Result<Vec<u8>, CompressionError> {
        ensure_blosc2_init();
        let chunks = blosc2_frame::chunks(data)?;
        // As for a complete decode: no chunk is larger than what is declared.
        check_decoded_size(&chunks, decoded_size)?;
        // No chunk is larger than the whole.
        let limit = usize::try_from(decoded_size).unwrap_or(usize::MAX);
        range_of(&chunks, byte_pos, byte_size, limit)
    }
}

/// Require `chunks` to hold `expected_size` bytes in all, going by their
/// headers, before anything is allocated for them.
fn check_decoded_size(
    chunks: &[StoredChunk<'_>],
    expected_size: u64,
) -> Result<(), CompressionError> {
    let total = chunks
        .iter()
        .fold(0u64, |total, chunk| total.saturating_add(chunk.size as u64));
    if total != expected_size {
        return Err(CompressionError::DecodedSizeMismatch {
            codec: "blosc2",
            expected: expected_size,
            actual: total,
        });
    }
    Ok(())
}

/// Decompress every chunk of the frame `data`, which must hold `expected_size`
/// bytes.
pub(crate) fn decompress_to_size(
    data: &[u8],
    expected_size: usize,
) -> Result<Vec<u8>, CompressionError> {
    ensure_blosc2_init();
    // Decompression runs on one thread: compress is the expensive direction,
    // and blosc2 decompress is largely memory-bound anyway.
    let chunks = blosc2_frame::chunks(data)?;
    check_decoded_size(&chunks, expected_size as u64)?;

    let mut out: Vec<u8> = Vec::new();
    out.try_reserve_exact(expected_size).map_err(|e| {
        CompressionError::Blosc2(format!(
            "failed to reserve {expected_size} bytes for decompression: {e}"
        ))
    })?;
    for chunk in &chunks {
        match chunk.content {
            Content::Compressed(bytes) => {
                let start = out.len();
                out.resize(start + chunk.size, 0);
                blosc2_frame::decompress_into(bytes, &mut out[start..])?;
            }
            _ => append_from_chunk(chunk, 0, chunk.size, chunk.size, &mut out)?,
        }
    }
    Ok(out)
}

/// The bytes `byte_pos..byte_pos + byte_size` of what `chunks` hold, read from
/// the chunks that the range touches.  A chunk that has to be decompressed
/// whole may hold at most `limit` bytes.
fn range_of(
    chunks: &[StoredChunk<'_>],
    byte_pos: usize,
    byte_size: usize,
    limit: usize,
) -> Result<Vec<u8>, CompressionError> {
    // `byte_pos + byte_size` can wrap on hostile input.
    let byte_end = byte_pos
        .checked_add(byte_size)
        .ok_or_else(|| CompressionError::Blosc2("byte range overflow".to_string()))?;

    let mut out: Vec<u8> = Vec::new();
    out.try_reserve_exact(byte_size).map_err(|e| {
        CompressionError::Blosc2(format!(
            "failed to reserve {byte_size} bytes for blosc2 range output: {e}"
        ))
    })?;

    // Where the chunk starts in the decoded bytes.
    let mut start = 0usize;
    for chunk in chunks {
        if start >= byte_end {
            break;
        }
        let end = start.saturating_add(chunk.size);
        if end > byte_pos {
            let from = byte_pos.saturating_sub(start);
            append_from_chunk(chunk, from, byte_end.min(end) - start, limit, &mut out)?;
        }
        start = end;
    }
    if out.len() != byte_size {
        return Err(CompressionError::Blosc2(format!(
            "range exceeds decompressed data: need {byte_end} bytes, got {start}"
        )));
    }
    Ok(out)
}

/// Append the bytes `from..to` of `chunk` to `out`, which has room for them.
///
/// Of a compressed chunk blosc2 reads whole items, only the blocks that hold
/// them.  The bytes need not fill the last item (packed values with 9 bits make
/// 2-byte items of 9 bytes): for those, and for a chunk whose items cannot be
/// read (see [`blosc2_frame::item_blocks`]), the chunk is decompressed
/// whole.
fn append_from_chunk(
    chunk: &StoredChunk<'_>,
    from: usize,
    to: usize,
    limit: usize,
    out: &mut Vec<u8>,
) -> Result<(), CompressionError> {
    let bytes = match chunk.content {
        Content::Zeros => {
            out.resize(out.len() + (to - from), 0);
            return Ok(());
        }
        Content::Nans(typesize) => {
            // The NaNs that c-blosc2 makes for such a mark.
            let four = f32::NAN.to_ne_bytes();
            let eight = f64::NAN.to_ne_bytes();
            let nan: &[u8] = if typesize == 4 { &four } else { &eight };
            out.extend((from..to).map(|i| nan[i % typesize]));
            return Ok(());
        }
        Content::Compressed(bytes) => bytes,
    };
    // The bytes that are read as items, none where the chunk cannot be read
    // that way.
    let mut in_items = 0;
    if let Some((typesize, per_block)) = blosc2_frame::item_blocks(bytes) {
        in_items = chunk.size / typesize * typesize;
        if from < in_items {
            let compressed = Chunk::from_compressed(bytes.into()).map_err(map_err)?;
            let first = from / typesize;
            let end = to.min(in_items);
            let last = end.div_ceil(typesize);
            let mut items = blosc2_frame::zeroed((last - first) * typesize)?;
            // In two reads, up to the first block boundary after `first` and
            // from there: neither begins in one block and takes another from
            // its start with the length of that block (see `item_blocks`).
            let boundary = last.min((first / per_block + 1) * per_block);
            let (head, tail) = items.split_at_mut((boundary - first) * typesize);
            for (part, into) in [(first..boundary, head), (boundary..last, tail)] {
                if part.is_empty() {
                    continue;
                }
                let expected = into.len();
                let written = compressed
                    .items_into(part, blosc2_frame::as_output(into))
                    .map_err(map_err)?;
                if written != expected {
                    return Err(CompressionError::Blosc2(
                        "blosc2 returned too few bytes".to_string(),
                    ));
                }
            }
            let skip = first * typesize;
            out.extend_from_slice(&items[from - skip..end - skip]);
        }
    }
    if to > in_items {
        let whole = decompress_chunk(bytes, chunk.size, limit)?;
        out.extend_from_slice(&whole[from.max(in_items)..to]);
    }
    Ok(())
}

/// Decompress the whole of the chunk `bytes`, whose header says that it holds
/// `size`, which may be at most `limit`: that is checked before anything is
/// allocated, and an allocation that fails is an error.
fn decompress_chunk(bytes: &[u8], size: usize, limit: usize) -> Result<Vec<u8>, CompressionError> {
    if size > limit {
        return Err(CompressionError::Blosc2(format!(
            "a chunk of {size} bytes is over the limit of {limit} bytes"
        )));
    }
    let mut out = blosc2_frame::zeroed(size)?;
    blosc2_frame::decompress_into(bytes, &mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use blosc2::Filter;
    use blosc2::chunk::{Encoder, RepeatedValue};

    fn small_chunk_compressor() -> Blosc2Compressor {
        Blosc2Compressor {
            codec: Blosc2Codec::Lz4,
            clevel: 5,
            typesize: 1,
            nthreads: 0,
        }
    }

    #[test]
    fn blosc2_round_trip() {
        let data: Vec<u8> = (0..4096).map(|i| (i % 256) as u8).collect();
        let compressor = Blosc2Compressor {
            codec: Blosc2Codec::Lz4,
            clevel: 5,
            typesize: 1,
            nthreads: 0,
        };

        let result = compressor.compress(&data).unwrap();
        let decompressed = compressor.decompress(&result.data, data.len()).unwrap();
        assert_eq!(decompressed, data);
    }

    #[test]
    fn blosc2_round_trip_4byte() {
        let data: Vec<u8> = (0..4000).flat_map(|i: u32| i.to_ne_bytes()).collect();
        let compressor = Blosc2Compressor {
            codec: Blosc2Codec::Blosclz,
            clevel: 5,
            typesize: 4,
            nthreads: 0,
        };

        let result = compressor.compress(&data).unwrap();
        let decompressed = compressor.decompress(&result.data, data.len()).unwrap();
        assert_eq!(decompressed, data);
    }

    #[test]
    fn blosc2_range_decode() {
        let data: Vec<u8> = (0..8192).map(|i| (i % 256) as u8).collect();
        let compressor = Blosc2Compressor {
            codec: Blosc2Codec::Lz4,
            clevel: 5,
            typesize: 1,
            nthreads: 0,
        };

        let result = compressor.compress(&data).unwrap();
        let partial = compressor
            .decompress_range(&result.data, &[], 200, 500)
            .unwrap();
        assert_eq!(partial.len(), 500);
        assert_eq!(&partial[..], &data[200..700]);
    }

    #[test]
    fn blosc2_round_trip_zstd() {
        let data: Vec<u8> = (0..4096).map(|i| (i % 256) as u8).collect();
        let compressor = Blosc2Compressor {
            codec: Blosc2Codec::Zstd,
            clevel: 3,
            typesize: 1,
            nthreads: 0,
        };
        let result = compressor.compress(&data).unwrap();
        let decompressed = compressor.decompress(&result.data, data.len()).unwrap();
        assert_eq!(decompressed, data);
    }

    #[test]
    fn blosc2_round_trip_zlib() {
        let data: Vec<u8> = (0..4096).map(|i| (i % 256) as u8).collect();
        let compressor = Blosc2Compressor {
            codec: Blosc2Codec::Zlib,
            clevel: 5,
            typesize: 1,
            nthreads: 0,
        };
        let result = compressor.compress(&data).unwrap();
        let decompressed = compressor.decompress(&result.data, data.len()).unwrap();
        assert_eq!(decompressed, data);
    }

    /// nthreads > 1 must produce losslessly-decodable output that
    /// round-trips to the original bytes.
    ///
    /// Determinism contract for opaque codecs (blosc2, zstd with
    /// `nbWorkers > 0`): compressed bytes MAY differ between parallel
    /// and sequential runs because the codec reorders blocks in the
    /// offset table by worker completion order.  What MUST hold is
    /// that every parallel variant round-trips losslessly and that
    /// cross-thread-count decode works (encode with nthreads=N,
    /// decompress with any M).
    ///
    /// This is the honest contract — callers wanting byte-identical
    /// output across thread counts should use `threads = 0`.  See
    /// docs/src/guide/multi-threaded-pipeline.md for the full policy.
    #[test]
    fn blosc2_nthreads_round_trip_lossless() {
        let data: Vec<u8> = (0..256 * 1024).map(|i| ((i * 31) % 256) as u8).collect();

        let seq_compressor = Blosc2Compressor {
            codec: Blosc2Codec::Zstd,
            clevel: 3,
            typesize: 4,
            nthreads: 0,
        };
        let seq_bytes = seq_compressor.compress(&data).unwrap().data;
        let seq_rt = seq_compressor.decompress(&seq_bytes, data.len()).unwrap();
        assert_eq!(seq_rt, data);

        for n in [1u32, 2, 4, 8] {
            let par_compressor = Blosc2Compressor {
                codec: Blosc2Codec::Zstd,
                clevel: 3,
                typesize: 4,
                nthreads: n,
            };
            let par_bytes = par_compressor.compress(&data).unwrap().data;
            // Decoded values must always round-trip exactly.
            let par_rt = par_compressor.decompress(&par_bytes, data.len()).unwrap();
            assert_eq!(
                par_rt, data,
                "blosc2 nthreads={n} round-trip must match original"
            );
            // Cross-thread-count decode: encode with N threads, decode
            // with 0 threads (single-threaded) — must still work.
            let cross_rt = seq_compressor.decompress(&par_bytes, data.len()).unwrap();
            assert_eq!(cross_rt, data);
        }
    }

    /// At `nthreads=0` (default), blosc2 compress output is stable
    /// across runs and matches the pre-0.13.0 byte layout.  Together
    /// with the cross-language golden tests, this locks in the
    /// "sequential is byte-identical" guarantee.
    #[test]
    fn blosc2_nthreads_zero_is_deterministic_across_runs() {
        let data: Vec<u8> = (0..64 * 1024).map(|i| ((i * 17) % 256) as u8).collect();
        let compressor = Blosc2Compressor {
            codec: Blosc2Codec::Zstd,
            clevel: 3,
            typesize: 4,
            nthreads: 0,
        };
        let a = compressor.compress(&data).unwrap().data;
        let b = compressor.compress(&data).unwrap().data;
        assert_eq!(a, b, "blosc2 nthreads=0 must be deterministic");
    }

    /// Regression guard for the decompress path.
    ///
    /// The real bug (missing blosc2_init in decode-only processes) cannot be
    /// fully reproduced in a unit test because blosc2_init is global state —
    /// once called by compress(), it stays initialized. This test still guards
    /// against regressions in the decompress wiring itself.
    #[test]
    fn blosc2_decompress_path() {
        let data: Vec<u8> = (0..4096).map(|i| (i % 256) as u8).collect();
        let compressor = Blosc2Compressor {
            codec: Blosc2Codec::Lz4,
            clevel: 5,
            typesize: 1,
            nthreads: 0,
        };
        let compressed = compressor.compress(&data).unwrap().data;

        let decoder = Blosc2Compressor {
            codec: Blosc2Codec::Lz4,
            clevel: 0,
            typesize: 1,
            nthreads: 0,
        };
        let decompressed = decoder.decompress(&compressed, data.len()).unwrap();
        assert_eq!(decompressed, data);
    }

    /// `decompress`/`decompress_range`/`from_buffer` on garbage bytes must
    /// surface a structured `Blosc2` error via `map_err`, never panic.
    #[test]
    fn blosc2_decompress_garbage_returns_error() {
        ensure_blosc2_init();
        let compressor = small_chunk_compressor();
        let garbage = vec![0xABu8; 64];
        assert!(matches!(
            compressor.decompress(&garbage, 64),
            Err(CompressionError::Blosc2(_))
        ));
        assert!(matches!(
            compressor.decompress_range(&garbage, &[], 0, 16),
            Err(CompressionError::Blosc2(_))
        ));
    }

    /// Regression test for issue #68: a buffer larger than `chunk_bytes`
    /// with a non-multiple size splits into N full chunks plus one short
    /// trailing chunk. Both encode and decode must handle the short tail.
    ///
    /// This would fail with the pre-fix `decompress()` that used
    /// `schunk.items(0..schunk.items_num())`, because `items_num()` in
    /// blosc2-0.2.2 over-reports when the final chunk is short — see
    /// the note in `Blosc2Compressor::decompress`.
    #[test]
    fn blosc2_multi_chunk_round_trip_short_tail() {
        let chunk_bytes = 4096;
        let len = 3 * chunk_bytes + 777;
        let data: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();

        let compressor = small_chunk_compressor();
        let compressed = compressor
            .compress_with_chunk_bytes(&data, chunk_bytes)
            .unwrap()
            .data;

        let decompressed = compressor.decompress(&compressed, data.len()).unwrap();
        assert_eq!(decompressed.len(), data.len());
        assert_eq!(decompressed, data);

        let schunk = blosc2::chunk::SChunk::from_buffer(compressed.as_slice().into()).unwrap();
        assert!(
            schunk.num_chunks() >= 2,
            "multi-chunk path not exercised: num_chunks = {}",
            schunk.num_chunks()
        );
    }

    /// Multi-chunk path with input length that is an exact multiple of
    /// `chunk_bytes` (no short trailing chunk).  Guards that the equal-
    /// size case stays correct alongside the short-tail case.
    #[test]
    fn blosc2_multi_chunk_round_trip_exact_multiple() {
        let chunk_bytes = 4096;
        let len = 4 * chunk_bytes;
        let data: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();

        let compressor = small_chunk_compressor();
        let compressed = compressor
            .compress_with_chunk_bytes(&data, chunk_bytes)
            .unwrap()
            .data;
        let decompressed = compressor.decompress(&compressed, data.len()).unwrap();

        assert_eq!(decompressed, data);
    }

    /// Partial-decode across a chunk boundary.  The range starts in one
    /// SChunk chunk and ends in the next; the C `get_slice_buffer` path
    /// used by `decompress_range()` must stitch the two halves together.
    #[test]
    fn blosc2_range_decode_spans_chunk_boundary() {
        let chunk_bytes = 4096;
        let len = 3 * chunk_bytes + 500;
        let data: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();

        let compressor = small_chunk_compressor();
        let compressed = compressor
            .compress_with_chunk_bytes(&data, chunk_bytes)
            .unwrap()
            .data;

        let range_start = chunk_bytes - 200;
        let range_len = 500;
        let partial = compressor
            .decompress_range(&compressed, &[], range_start, range_len)
            .unwrap();

        assert_eq!(partial.len(), range_len);
        assert_eq!(&partial[..], &data[range_start..range_start + range_len]);
    }

    /// The bytes left over after the last whole item, with several chunks.
    #[test]
    fn blosc2_range_decode_reaches_the_bytes_that_fill_no_item() {
        let data: Vec<u8> = (0..2 * 4096 + 3).map(|i| (i % 251) as u8).collect();
        let compressor = Blosc2Compressor {
            codec: Blosc2Codec::Lz4,
            clevel: 5,
            typesize: 4,
            nthreads: 0,
        };
        let compressed = compressor
            .compress_with_chunk_bytes(&data, 4096)
            .unwrap()
            .data;
        for (start, end) in [(8192, 8195), (8194, 8195), (8190, 8193), (4000, 8195)] {
            let part = compressor
                .decompress_range(&compressed, &[], start, end - start)
                .unwrap();
            assert_eq!(part, data[start..end], "{start}..{end}");
        }
        assert!(
            compressor
                .decompress_range(&compressed, &[], 8192, 4)
                .is_err()
        );
    }

    /// A frame as another writer may make it: chunks of `chunk_bytes`, which
    /// need not be a multiple of the item size.
    fn frame_of_chunks(data: &[u8], chunk_bytes: usize, typesize: usize) -> Vec<u8> {
        ensure_blosc2_init();
        let compressor = Blosc2Compressor {
            codec: Blosc2Codec::Lz4,
            clevel: 5,
            typesize,
            nthreads: 0,
        };
        let mut schunk = SChunk::new(
            compressor.build_cparams().unwrap(),
            compressor.build_dparams(),
        )
        .unwrap();
        for chunk in data.chunks(chunk_bytes) {
            schunk.append(chunk).unwrap();
        }
        schunk.to_buffer().unwrap().as_slice().to_vec()
    }

    #[test]
    fn blosc2_range_decode_of_chunks_that_are_no_multiple_of_the_item_size() {
        let data: Vec<u8> = (0..3 * 4097 + 6).map(|i| (i % 251) as u8).collect();
        let frame = frame_of_chunks(&data, 4097, 4);
        let compressor = small_chunk_compressor();
        let ranges = [
            (0, 4),
            (4092, 4096),
            (4096, 4098),
            (4100, 4104),
            (8190, 8200),
            (1, data.len() - 1),
            (data.len() - 1, data.len()),
        ];
        for (start, end) in ranges {
            let expected = &data[start..end];
            let part = compressor
                .decompress_range(&frame, &[], start, end - start)
                .unwrap();
            assert_eq!(part, expected, "{start}..{end}");
            let part = compressor
                .decompress_range_sized(&frame, &[], start, end - start, data.len() as u64)
                .unwrap();
            assert_eq!(part, expected, "sized {start}..{end}");
        }
    }

    /// A read with the decoded size decompresses no chunk of a frame that
    /// holds more than that, also not for one byte of its end.
    #[test]
    fn blosc2_range_decode_refuses_more_than_the_decoded_size() {
        let data = vec![0u8; 4097];
        let frame = frame_of_chunks(&data, 4097, 4);
        let result = small_chunk_compressor().decompress_range_sized(&frame, &[], 0, 1, 16);
        assert!(matches!(
            result,
            Err(CompressionError::DecodedSizeMismatch {
                expected: 16,
                actual: 4097,
                ..
            })
        ));
    }

    /// Zeros of every size, as they are written now and in one chunk, as
    /// releases up to 0.25.0 wrote them.
    #[test]
    fn blosc2_zeros_that_fill_no_whole_item_are_read() {
        for typesize in [2, 3, 4, 5, 8] {
            for len in (1..=80).chain([1505, 4097, 65_537]) {
                let data = vec![0u8; len];
                let compressor = Blosc2Compressor {
                    codec: Blosc2Codec::Lz4,
                    clevel: 5,
                    typesize,
                    nthreads: 0,
                };
                let written = compressor.compress(&data).unwrap().data;
                // Items of one byte where the size fills no whole item, which
                // releases up to 0.25.0 can read.
                let items = if len.is_multiple_of(typesize) {
                    typesize
                } else {
                    1
                };
                assert_eq!(written[48..52], (items as i32).to_be_bytes());
                for frame in [written, frame_of_chunks(&data, len, typesize)] {
                    let what = format!("{len} bytes, items of {typesize}");
                    assert_eq!(compressor.decompress(&frame, len).unwrap(), data, "{what}");
                    let part = compressor
                        .decompress_range_sized(&frame, &[], len - 1, 1, len as u64)
                        .unwrap();
                    assert_eq!(part, [0], "{what}");
                    let part = compressor.decompress_range(&frame, &[], 0, len).unwrap();
                    assert_eq!(part, data, "{what}");
                }
            }
        }
    }

    #[test]
    fn blosc2_a_chunk_over_the_limit_is_not_decompressed() {
        let data: Vec<u8> = (0..4097).map(|i| (i % 251) as u8).collect();
        let bytes = frame_of_chunks(&data, 4097, 4);
        let chunks = blosc2_frame::chunks(&bytes).unwrap();
        let Content::Compressed(chunk) = chunks[0].content else {
            panic!("a compressed chunk");
        };
        let error = decompress_chunk(chunk, chunks[0].size, 4096)
            .unwrap_err()
            .to_string();
        assert!(error.contains("over the limit"), "{error}");
        assert_eq!(decompress_chunk(chunk, chunks[0].size, 4097).unwrap(), data);
    }

    /// A chunk of zeros with chunks of other values after it, as a payload
    /// larger than one chunk can give.
    #[test]
    fn blosc2_a_chunk_of_zeros_before_other_chunks_is_read() {
        let mut data = vec![0u8; 4 * 4096];
        for (i, byte) in data.iter_mut().enumerate().skip(4096) {
            *byte = (i % 251) as u8;
        }
        let compressor = small_chunk_compressor();
        let frame = compressor
            .compress_with_chunk_bytes(&data, 4096)
            .unwrap()
            .data;
        assert_eq!(compressor.decompress(&frame, data.len()).unwrap(), data);
        let part = compressor
            .decompress_range_sized(&frame, &[], 4000, 5000, data.len() as u64)
            .unwrap();
        assert_eq!(part, data[4000..9000]);
    }

    /// A frame with a chunk of `value` repeated `count` times, as c-blosc2
    /// marks it, and then a chunk of `tail`.
    fn frame_with_special_chunk(value: &RepeatedValue, count: usize, tail: &[u8]) -> Vec<u8> {
        ensure_blosc2_init();
        let compressor = Blosc2Compressor {
            codec: Blosc2Codec::Lz4,
            clevel: 5,
            typesize: 4,
            nthreads: 0,
        };
        let chunk = Encoder::new(compressor.build_cparams().unwrap())
            .unwrap()
            .compress_repeatval(count, value)
            .unwrap();
        let mut schunk = SChunk::new(
            compressor.build_cparams().unwrap(),
            compressor.build_dparams(),
        )
        .unwrap();
        schunk.append_chunk(chunk).unwrap();
        if !tail.is_empty() {
            schunk.append(tail).unwrap();
        }
        schunk.to_buffer().unwrap().as_slice().to_vec()
    }

    /// Every way of reading `frame` as `size` bytes gives an error.
    fn assert_refused(frame: &[u8], size: usize) {
        let compressor = small_chunk_compressor();
        assert!(compressor.decompress(frame, size).is_err(), "complete");
        assert!(
            compressor
                .decompress_range_sized(frame, &[], 0, 4, size as u64)
                .is_err(),
            "sized range"
        );
        assert!(
            compressor.decompress_range(frame, &[], 0, 4).is_err(),
            "range"
        );
    }

    #[test]
    fn blosc2_a_chunk_marked_as_uninitialised_is_refused() {
        // Marked in the index of the frame.
        let frame = frame_with_special_chunk(&RepeatedValue::Uninit, 16, &[1, 2, 3, 4]);
        assert_refused(&frame, 68);

        // Marked in the header of a chunk: byte 31, after the header of the
        // frame, whose length is at byte 11.
        let data: Vec<u8> = (0..64).collect();
        let mut frame = frame_of_chunks(&data, 64, 4);
        let chunk = u32::from_be_bytes(frame[11..15].try_into().unwrap()) as usize;
        frame[chunk + 31] = 4 << 4;
        assert_refused(&frame, 64);
    }

    #[test]
    fn blosc2_nan_chunks_are_read() {
        // A tail that fills no whole item, as `readable` once met it.
        let tail = [1u8, 2, 3, 4, 5, 6];
        let frame = frame_with_special_chunk(&RepeatedValue::Nan, 16, &tail);
        let expected: Vec<u8> = std::iter::repeat_n(f32::NAN.to_ne_bytes(), 16)
            .flatten()
            .chain(tail)
            .collect();
        let compressor = small_chunk_compressor();
        assert_eq!(compressor.decompress(&frame, 70).unwrap(), expected);
        let part = compressor
            .decompress_range_sized(&frame, &[], 62, 8, 70)
            .unwrap();
        assert_eq!(part, expected[62..]);
    }

    /// Reading `frame`, which holds `size` bytes unless it is damaged, gives an
    /// error or as many bytes as asked for.
    fn read_damaged(frame: &[u8], size: usize) {
        let compressor = small_chunk_compressor();
        if let Ok(all) = compressor.decompress(frame, size) {
            assert_eq!(all.len(), size);
        }
        for (at, count) in [(0, 1), (size / 2 - 1, 3), (size - 1, 1), (0, size)] {
            if let Ok(part) = compressor.decompress_range_sized(frame, &[], at, count, size as u64)
            {
                assert_eq!(part.len(), count);
            }
        }
        for at in [0, size - 1] {
            if let Ok(part) = compressor.decompress_range(frame, &[], at, 1) {
                assert_eq!(part.len(), 1);
            }
        }
    }

    /// Every truncation and every single changed byte of small frames.  All
    /// values are tried in the header of the frame and of its first chunk, and
    /// every bit, 0 and 255 in the rest.
    #[test]
    fn blosc2_damaged_frames_are_refused_or_read_whole() {
        let repeating: Vec<u8> = (0..1030).map(|i| (i / 64) as u8).collect();
        let compressed_by = |codec| {
            let compressor = Blosc2Compressor {
                codec,
                clevel: 5,
                typesize: 4,
                nthreads: 0,
            };
            (
                compressor.compress(&repeating).unwrap().data,
                repeating.len(),
            )
        };
        let varied: Vec<u8> = (0..70u32)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
            .collect();
        let zeros_first: Vec<u8> = (0..134).map(|i| if i < 64 { 0 } else { i as u8 }).collect();
        let frames = [
            (frame_of_chunks(&repeating, 512, 4), repeating.len()),
            compressed_by(Blosc2Codec::Blosclz),
            compressed_by(Blosc2Codec::Zstd),
            // Enough chunks for the index to be compressed.
            (frame_of_chunks(&[0u8; 40 * 40], 40, 4), 40 * 40),
            (frame_of_chunks(&varied, 70, 4), varied.len()),
            (frame_of_chunks(&zeros_first, 64, 4), zeros_first.len()),
            (
                frame_with_special_chunk(&RepeatedValue::Nan, 16, &[1, 2, 3, 4, 5, 6]),
                70,
            ),
        ];
        // Between them the frames hold every kind of chunk.
        let contents = || {
            frames
                .iter()
                .flat_map(|(frame, _)| blosc2_frame::chunks(frame).unwrap())
        };
        assert!(contents().any(|chunk| matches!(chunk.content, Content::Zeros)));
        assert!(contents().any(|chunk| matches!(chunk.content, Content::Nans(4))));
        assert!(contents().any(|chunk| matches!(
            chunk.content,
            Content::Compressed(bytes) if bytes.len() < chunk.size
        )));
        for (frame, size) in &frames {
            let size = *size;
            for length in 0..frame.len() {
                read_damaged(&frame[..length], size);
                // Cut off, with the length in the header saying so.
                if length >= 24 {
                    let mut cut = frame[..length].to_vec();
                    cut[16..24].copy_from_slice(&(length as u64).to_be_bytes());
                    read_damaged(&cut, size);
                }
            }
            let header = u32::from_be_bytes(frame[11..15].try_into().unwrap()) as usize;
            let mut damaged = frame.clone();
            for at in 0..frame.len() {
                let values: Vec<u8> = if at < header + 32 {
                    (0..=255).collect()
                } else {
                    (0..8)
                        .map(|bit| frame[at] ^ (1 << bit))
                        .chain([0, 255])
                        .collect()
                };
                for value in values {
                    damaged[at] = value;
                    read_damaged(&damaged, size);
                }
                damaged[at] = frame[at];
            }
        }
    }

    /// Partial reads stay partial: the chunks that the writer makes are read
    /// by items, stored or compressed.
    #[test]
    fn blosc2_written_chunks_are_read_by_items() {
        let repeating: Vec<u8> = (0..100_000).map(|i| (i / 64) as u8).collect();
        let varied: Vec<u8> = (0..100_000u32)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
            .collect();
        for codec in [
            Blosc2Codec::Blosclz,
            Blosc2Codec::Lz4,
            Blosc2Codec::Lz4hc,
            Blosc2Codec::Zlib,
            Blosc2Codec::Zstd,
        ] {
            for typesize in 1..=8 {
                for data in [&repeating[..], &varied[..], &varied[..40]] {
                    let compressor = Blosc2Compressor {
                        codec,
                        clevel: 5,
                        typesize,
                        nthreads: 0,
                    };
                    let frame = compressor.compress(data).unwrap().data;
                    for chunk in blosc2_frame::chunks(&frame).unwrap() {
                        let Content::Compressed(bytes) = chunk.content else {
                            panic!("a compressed chunk");
                        };
                        assert!(
                            blosc2_frame::item_blocks(bytes).is_some(),
                            "{codec:?}, items of {typesize}, {} bytes",
                            data.len()
                        );
                    }
                }
            }
        }
    }

    /// Every part is what the complete decode gives, for parts that start and
    /// end at, just before and just after the block boundaries, over several
    /// chunks with short last blocks, for every codec, item sizes 1 to 8, and
    /// the shuffle filters and none.
    #[test]
    fn blosc2_every_part_is_that_of_the_complete_decode() {
        ensure_blosc2_init();
        let codecs = [
            Blosc2Codec::Blosclz,
            Blosc2Codec::Lz4,
            Blosc2Codec::Lz4hc,
            Blosc2Codec::Zlib,
            Blosc2Codec::Zstd,
        ];
        let filters: [(&str, &[Filter]); 3] = [
            ("byte shuffle", &[Filter::ByteShuffle]),
            ("bit shuffle", &[Filter::BitShuffle]),
            ("no filter", &[]),
        ];
        let mut wrong = Vec::new();
        let mut compared = 0usize;
        let mut compressed_cases = 0usize;
        for codec in codecs {
            for typesize in 1..=8usize {
                for (filter_name, filter) in filters {
                    let block = 64 * typesize;
                    // Chunks of three whole blocks and a short one, the last
                    // chunk shorter still, with a short block of its own.
                    let chunk = 3 * block + 24 * typesize;
                    let length = 2 * chunk + block + 8 * typesize;
                    // Runs that compress well and differ between blocks.
                    let data: Vec<u8> = (0..length).map(|i| ((i / 32) % 251) as u8).collect();
                    let compressor = Blosc2Compressor {
                        codec,
                        clevel: 5,
                        typesize,
                        nthreads: 0,
                    };
                    let mut cparams = compressor.build_cparams().unwrap();
                    cparams.blocksize(Some(block));
                    cparams.filters(filter).unwrap();
                    let mut schunk = SChunk::new(cparams, compressor.build_dparams()).unwrap();
                    for part in data.chunks(chunk) {
                        schunk.append(part).unwrap();
                    }
                    let frame = schunk.to_buffer().unwrap().as_slice().to_vec();
                    assert_eq!(compressor.decompress(&frame, length).unwrap(), data);
                    let chunks = blosc2_frame::chunks(&frame).unwrap();
                    assert_eq!(chunks.len(), 3);
                    // Whether blosc2 compresses the chunks or stores them as
                    // they are, which it does with blocks as small as these
                    // for some codecs: the flag in the chunk header.
                    compressed_cases += usize::from(chunks.iter().any(|chunk| {
                        matches!(chunk.content, Content::Compressed(bytes) if bytes[2] & 0x02 == 0)
                    }));

                    let around = |at: usize| {
                        [0, 1, typesize, block / 2]
                            .into_iter()
                            .flat_map(move |by| [at + by, at.saturating_sub(by)])
                    };
                    let mut starts: Vec<usize> = (0..=length / chunk)
                        .flat_map(|c| (0..=4).map(move |b| c * chunk + b * block))
                        .chain([chunk, 2 * chunk, length])
                        .flat_map(around)
                        .filter(|&start| start < length)
                        .collect();
                    // Before the short blocks by their length.
                    for short in [24 * typesize, 8 * typesize] {
                        starts.extend((1..=2 * chunk).step_by(block).filter_map(|end| {
                            (end + block - 1).checked_sub(short).filter(|&s| s < length)
                        }));
                    }
                    let mut lengths: Vec<usize> = [0, 1, 2, 3]
                        .into_iter()
                        .flat_map(|blocks| around(blocks * block))
                        .chain(around(24 * typesize))
                        .chain(around(8 * typesize))
                        .filter(|&count| count > 0 && count <= length)
                        .collect();
                    starts.sort_unstable();
                    starts.dedup();
                    lengths.sort_unstable();
                    lengths.dedup();

                    for &start in &starts {
                        for &count in lengths.iter().filter(|&&count| count <= length - start) {
                            compared += 1;
                            let part = compressor
                                .decompress_range_sized(&frame, &[], start, count, length as u64)
                                .unwrap();
                            if part != data[start..start + count] {
                                wrong.push(format!(
                                    "{codec:?}, items of {typesize}, {filter_name}: \
                                     {count} bytes from {start} (blocks of {block})"
                                ));
                            }
                        }
                    }
                }
            }
        }
        // Most are compressed: only those are read in blocks.
        let cases = codecs.len() * 8 * filters.len();
        assert!(
            compressed_cases > cases / 2,
            "{compressed_cases} of {cases}"
        );
        assert!(
            wrong.is_empty(),
            "{} of {compared} parts are wrong, such as:\n{}",
            wrong.len(),
            wrong[..wrong.len().min(8)].join("\n")
        );
    }

    /// A frame of more than 4 GiB, all marks for zeros, is read in part.  The
    /// decoded size does not fit in a 32-bit `usize`.
    #[test]
    fn blosc2_a_part_of_a_frame_over_4_gib_is_read() {
        ensure_blosc2_init();
        let compressor = small_chunk_compressor();
        let gib = 1usize << 30;
        let mut schunk = SChunk::new(
            compressor.build_cparams().unwrap(),
            compressor.build_dparams(),
        )
        .unwrap();
        for _ in 0..5 {
            let chunk = Encoder::new(compressor.build_cparams().unwrap())
                .unwrap()
                .compress_repeatval(gib, &RepeatedValue::Zero)
                .unwrap();
            schunk.append_chunk(chunk).unwrap();
        }
        let frame = schunk.to_buffer().unwrap().as_slice().to_vec();
        let part = compressor
            .decompress_range_sized(&frame, &[], 100, 8, 5u64 << 30)
            .unwrap();
        assert_eq!(part, [0u8; 8]);
    }

    /// A small input with the production default `chunk_bytes` must stay
    /// in the single-append fast path and produce a single SChunk chunk.
    /// This preserves byte-level compatibility with the pre-fix output
    /// for anything that previously worked.
    #[test]
    fn blosc2_small_input_is_single_chunk() {
        let data: Vec<u8> = (0..8192).map(|i| (i % 251) as u8).collect();
        let compressor = Blosc2Compressor {
            codec: Blosc2Codec::Lz4,
            clevel: 5,
            typesize: 1,
            nthreads: 0,
        };
        let compressed = compressor.compress(&data).unwrap().data;

        let schunk = blosc2::chunk::SChunk::from_buffer(compressed.as_slice().into()).unwrap();
        assert_eq!(
            schunk.num_chunks(),
            1,
            "small input should stay on single-append fast path"
        );

        let decompressed = compressor.decompress(&compressed, data.len()).unwrap();
        assert_eq!(decompressed, data);
    }

    /// Input that exactly equals `chunk_bytes` must still take the
    /// single-append path — the fast-path predicate is `<=`, not `<`.
    /// Guards against a common off-by-one that would force a trivial
    /// multi-chunk encode for any N-aligned buffer.
    #[test]
    fn blosc2_input_equal_to_chunk_bytes_stays_single_chunk() {
        let chunk_bytes = 4096;
        let data: Vec<u8> = (0..chunk_bytes).map(|i| (i % 251) as u8).collect();

        let compressor = small_chunk_compressor();
        let compressed = compressor
            .compress_with_chunk_bytes(&data, chunk_bytes)
            .unwrap()
            .data;

        let schunk = blosc2::chunk::SChunk::from_buffer(compressed.as_slice().into()).unwrap();
        assert_eq!(schunk.num_chunks(), 1);

        let decompressed = compressor.decompress(&compressed, data.len()).unwrap();
        assert_eq!(decompressed, data);
    }

    /// Typesize-aligned chunking: with typesize = 4 and chunk_bytes
    /// explicitly set smaller than the input, every internal append
    /// except the possible trailing chunk must receive a buffer whose
    /// length is a multiple of typesize.  This is asserted indirectly:
    /// blosc2's shuffle filter corrupts data if typesize alignment is
    /// wrong on non-tail chunks, so round-trip success is the guard.
    #[test]
    fn blosc2_multi_chunk_typesize_alignment() {
        let chunk_bytes = 4096;
        let num_values: usize = 2 * chunk_bytes + 37;
        let data: Vec<u8> = (0..num_values)
            .flat_map(|i: usize| (i as u32).to_ne_bytes())
            .collect();
        assert_eq!(data.len() % 4, 0);

        let compressor = Blosc2Compressor {
            codec: Blosc2Codec::Blosclz,
            clevel: 5,
            typesize: 4,
            nthreads: 0,
        };
        let compressed = compressor
            .compress_with_chunk_bytes(&data, chunk_bytes)
            .unwrap()
            .data;
        let decompressed = compressor.decompress(&compressed, data.len()).unwrap();
        assert_eq!(decompressed, data);
    }

    /// Input whose total length is NOT a multiple of `typesize`.  This
    /// is reachable in production from `simple_packing` with a
    /// non-byte-aligned `bits_per_value` (packed length =
    /// `ceil(num_values * bpv / 8)`), and is explicitly tolerated by
    /// c-blosc2's shuffle/bitshuffle filters, which pass leftover
    /// trailing bytes through unchanged.  Round-trip must still be
    /// lossless.
    #[test]
    fn blosc2_multi_chunk_non_typesize_aligned_tail() {
        let chunk_bytes = 4096;
        let len = 2 * chunk_bytes + 13;
        assert_ne!(len % 4, 0, "test setup: length must not be 4-aligned");
        let data: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();

        let compressor = Blosc2Compressor {
            codec: Blosc2Codec::Blosclz,
            clevel: 5,
            typesize: 4,
            nthreads: 0,
        };
        let compressed = compressor
            .compress_with_chunk_bytes(&data, chunk_bytes)
            .unwrap()
            .data;
        let decompressed = compressor.decompress(&compressed, data.len()).unwrap();
        assert_eq!(decompressed, data);
    }

    /// Accepting an oversized chunk-size request without error.  This
    /// is a shallow integration test — the small input takes the
    /// single-append fast path, so it only proves `compress()` does
    /// not crash or error when the caller asks for more than 2 GiB.
    /// The actual clamp-value property is verified directly by the
    /// unit tests on `effective_chunk_bytes` below, without requiring
    /// a > 2 GiB allocation at test time.
    #[test]
    fn blosc2_oversized_chunk_bytes_request_round_trips() {
        let data: Vec<u8> = (0..8192).map(|i| (i % 251) as u8).collect();
        let compressor = small_chunk_compressor();
        let compressed = compressor
            .compress_with_chunk_bytes(&data, BLOSC2_MAX_BUFFERSIZE + (1 << 30))
            .unwrap()
            .data;
        let decompressed = compressor.decompress(&compressed, data.len()).unwrap();
        assert_eq!(decompressed, data);
    }

    /// Direct unit test for the clamp: any request above
    /// `BLOSC2_MAX_BUFFERSIZE` must be capped below it so every
    /// `SChunk::append()` call stays legal.  Regression guard against
    /// issue #68 re-emerging via a mis-configured request.
    #[test]
    fn effective_chunk_bytes_never_exceeds_blosc2_max() {
        for ts in [1usize, 2, 4, 8, 16, 32, 64, 128, 255] {
            for &req in &[
                0usize,
                1,
                BLOSC2_MAX_BUFFERSIZE / 2,
                BLOSC2_MAX_BUFFERSIZE - 1,
                BLOSC2_MAX_BUFFERSIZE,
                BLOSC2_MAX_BUFFERSIZE + 1,
                BLOSC2_MAX_BUFFERSIZE + (1 << 30),
                usize::MAX,
            ] {
                let got = effective_chunk_bytes(req, ts);
                assert!(
                    got <= BLOSC2_MAX_BUFFERSIZE,
                    "effective_chunk_bytes({req}, {ts}) = {got} exceeds BLOSC2_MAX_BUFFERSIZE = {BLOSC2_MAX_BUFFERSIZE}",
                );
            }
        }
    }

    /// Every result is a multiple of `typesize` (or `1` if `typesize`
    /// is `0`), guaranteeing non-tail SChunk appends are aligned for
    /// blosc2's shuffle / bitshuffle filters.
    #[test]
    fn effective_chunk_bytes_is_typesize_aligned() {
        for ts in [1usize, 2, 3, 4, 7, 8, 16, 32, 64, 128, 255] {
            for &req in &[0usize, 1, 7, 8, 9, 4095, 4096, 4097, 1 << 20, 1 << 30] {
                let got = effective_chunk_bytes(req, ts);
                assert_eq!(
                    got % ts,
                    0,
                    "effective_chunk_bytes({req}, {ts}) = {got} not a multiple of {ts}",
                );
                assert!(
                    got >= ts,
                    "effective_chunk_bytes({req}, {ts}) = {got} below typesize",
                );
            }
        }
    }

    /// When `requested < typesize` the helper rounds UP to exactly one
    /// `typesize` so chunks always hold at least one whole element.
    /// This is the edge case called out in
    /// `compress_with_chunk_bytes`'s docstring.
    #[test]
    fn effective_chunk_bytes_rounds_up_below_typesize() {
        assert_eq!(effective_chunk_bytes(0, 8), 8);
        assert_eq!(effective_chunk_bytes(1, 8), 8);
        assert_eq!(effective_chunk_bytes(7, 8), 8);
        assert_eq!(effective_chunk_bytes(8, 8), 8);
    }

    /// `typesize == 0` is rejected earlier by `CParams::typesize()`
    /// in blosc2, but the helper defensively treats it as `1` so the
    /// arithmetic is well-defined even if that validation is bypassed
    /// in some future code path.
    #[test]
    fn effective_chunk_bytes_zero_typesize_is_defensive() {
        assert_eq!(effective_chunk_bytes(0, 0), 1);
        assert_eq!(effective_chunk_bytes(4096, 0), 4096);
        assert_eq!(
            effective_chunk_bytes(BLOSC2_MAX_BUFFERSIZE + 1, 0),
            BLOSC2_MAX_BUFFERSIZE
        );
    }
}
