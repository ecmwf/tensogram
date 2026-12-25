// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! Safe Rust wrapper around libaec (CCSDS 121.0-B-3) compression.
//!
//! Provides compress/decompress with RSI block offset tracking for partial
//! range decode support.

use crate::compression::CompressionError;
use crate::pipeline::SZIP_MAX_BLOCK_SIZE;

/// Parameters for AEC encoding/decoding.
#[derive(Debug, Clone)]
pub struct AecParams {
    pub bits_per_sample: u32,
    pub block_size: u32,
    pub rsi: u32,
    pub flags: u32,
}

/// Compress data using libaec, returning compressed bytes and RSI block bit offsets.
pub fn aec_compress(
    data: &[u8],
    params: &AecParams,
) -> Result<(Vec<u8>, Vec<u64>), CompressionError> {
    aec_compress_impl(data, params, true, output_capacity(data.len()))
}

pub fn aec_compress_no_offsets(
    data: &[u8],
    params: &AecParams,
) -> Result<Vec<u8>, CompressionError> {
    let (bytes, _) = aec_compress_impl(data, params, false, output_capacity(data.len()))?;
    Ok(bytes)
}

/// Reject AEC parameter combinations that libaec would fail on, that would
/// drive the decoder into divide-by-zero / infinite-loop territory
/// (`block_size == 0`, `rsi == 0`), or that do not fit its buffers
/// (`block_size` above [`SZIP_MAX_BLOCK_SIZE`]).  Mirrors the pure-Rust backend's
/// `params::validate` so both szip implementations reject the same
/// malformed input up front, before any FFI boundary is crossed.
fn validate_params(params: &AecParams) -> Result<(), CompressionError> {
    use libaec_sys::*;

    if params.bits_per_sample == 0 || params.bits_per_sample > 32 {
        return Err(CompressionError::Szip(format!(
            "bits_per_sample must be 1..=32, got {}",
            params.bits_per_sample
        )));
    }
    if params.block_size == 0 {
        return Err(CompressionError::Szip(
            "block_size must be non-zero".to_string(),
        ));
    }
    if params.block_size > SZIP_MAX_BLOCK_SIZE {
        return Err(CompressionError::Szip(format!(
            "block_size must be at most {SZIP_MAX_BLOCK_SIZE}, got {}",
            params.block_size
        )));
    }
    if params.flags & AEC_NOT_ENFORCE != 0 {
        if params.block_size & 1 != 0 {
            return Err(CompressionError::Szip(format!(
                "block_size must be even, got {}",
                params.block_size
            )));
        }
    } else if !matches!(params.block_size, 8 | 16 | 32 | 64) {
        return Err(CompressionError::Szip(format!(
            "block_size must be 8, 16, 32, or 64, got {}",
            params.block_size
        )));
    }
    if params.rsi == 0 || params.rsi > 4096 {
        return Err(CompressionError::Szip(format!(
            "rsi must be 1..=4096, got {}",
            params.rsi
        )));
    }
    if params.flags & AEC_RESTRICTED != 0 && params.bits_per_sample > 4 {
        return Err(CompressionError::Szip(format!(
            "AEC_RESTRICTED requires bits_per_sample <= 4, got {}",
            params.bits_per_sample
        )));
    }
    Ok(())
}

/// The buffer libaec holds one coded block in (`CDSLEN` in its `encode.h`).
/// While less room than this is left in the output, it writes blocks through
/// the buffer and records no block offset.
const CODED_BLOCK_BYTES: usize = 258;

/// Room for the compressed stream of `input_len` bytes: more than the largest
/// expansion of incompressible input, and [`CODED_BLOCK_BYTES`] after it.
fn output_capacity(input_len: usize) -> usize {
    input_len + input_len / 4 + 256 + CODED_BLOCK_BYTES
}

fn aec_compress_impl(
    data: &[u8],
    params: &AecParams,
    track_offsets: bool,
    out_capacity: usize,
) -> Result<(Vec<u8>, Vec<u64>), CompressionError> {
    use libaec_sys::*;

    validate_params(params)?;

    if data.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }

    let flags = effective_flags(params);
    let sample_bytes = sample_byte_width(params.bits_per_sample, flags);
    if !data.len().is_multiple_of(sample_bytes) {
        return Err(CompressionError::Szip(format!(
            "data length {} is not a multiple of sample byte width {}",
            data.len(),
            sample_bytes
        )));
    }

    let num_samples = data.len() / sample_bytes;

    let mut out = vec![0u8; out_capacity];

    // SAFETY: the stream reads `data` and writes at most `out.len()` bytes
    // into `out`, both of which outlive it.  Once initialised it is ended
    // exactly once, on success and on failure.
    let (compressed_len, offsets) = unsafe {
        let mut strm: aec_stream = std::mem::zeroed();
        strm.next_in = data.as_ptr();
        strm.avail_in = data.len();
        strm.next_out = out.as_mut_ptr();
        strm.avail_out = out.len();
        strm.bits_per_sample = params.bits_per_sample;
        strm.block_size = params.block_size;
        strm.rsi = params.rsi;
        strm.flags = flags;

        check_aec(aec_encode_init(&mut strm), "aec_encode_init")?;
        let offsets = encode_stream(&mut strm, track_offsets);
        let compressed_len = out.len() - strm.avail_out;
        // Only the end of the stream tells whether all of it was written.
        let ended = aec_encode_end(&mut strm);
        let offsets = offsets?;
        check_aec(ended, "aec_encode_end")?;
        (compressed_len, offsets)
    };

    let samples_per_rsi = params.rsi as usize * params.block_size as usize;
    let num_rsi_blocks = num_samples.div_ceil(samples_per_rsi);
    let mut bit_offsets: Vec<u64> = offsets
        .iter()
        .take(num_rsi_blocks)
        .map(|&o| o as u64)
        .collect();

    out.truncate(compressed_len);
    if track_offsets {
        if bit_offsets.len() != num_rsi_blocks {
            return Err(CompressionError::Szip(format!(
                "libaec recorded {} of {num_rsi_blocks} block offsets",
                bit_offsets.len()
            )));
        }
        correct_offsets(data, &out, &mut bit_offsets, params)?;
    }
    Ok((out, bit_offsets))
}

/// Put right the block offsets that libaec recorded while it wrote `stream`
/// from `data`.
///
/// libaec records where an interval starts when it writes the first code after
/// the last block of the one before was taken.  When that block is not zero and
/// follows zero blocks, the first code is the run of zero blocks, and the code
/// of the last block is still to come: the offset is short by its length
/// (`m_flush_block` in `encode.c`, up to 1.1.8 at least).  So it is wrong only
/// where the block before the last is zero and the last is not.  There the
/// codes of the interval are read again, which gives the offset whatever libaec
/// recorded.
fn correct_offsets(
    data: &[u8],
    stream: &[u8],
    offsets: &mut [u64],
    params: &AecParams,
) -> Result<(), CompressionError> {
    use libaec_sys::{AEC_DATA_PREPROCESS, AEC_PAD_RSI};

    // An interval of one block has none before the last.
    if params.rsi < 2 {
        return Ok(());
    }
    let flags = effective_flags(params);
    let sample_bytes = sample_byte_width(params.bits_per_sample, flags);
    // At most 4096 x 64 samples of 4 bytes, by `validate_params`.
    let block = params.block_size as usize * sample_bytes;
    let interval = params.rsi as usize * block;
    let written = tensogram_szip::AecParams {
        bits_per_sample: params.bits_per_sample,
        block_size: params.block_size,
        rsi: params.rsi,
        // libaec pads no interval, whatever the flags ask for.
        flags: flags & !AEC_PAD_RSI,
    };

    // Whether the preprocessed values of a block of the interval, other than
    // its first block, are all zero.  Without preprocessing these are the
    // samples; with it a zero block repeats the sample before it.
    let zero_block = |start: usize| {
        let end = start + block;
        if flags & AEC_DATA_PREPROCESS != 0 {
            data[start..end] == data[start - sample_bytes..end - sample_bytes]
        } else {
            data[start..end].iter().all(|&byte| byte == 0)
        }
    };

    for next in 1..offsets.len() {
        let last = next * interval - block;
        let before_last = last - block;
        // The first block of an interval holds the reference sample, which
        // repeats nothing and counts as zero after preprocessing.
        let before_last_is_zero = if params.rsi == 2 && flags & AEC_DATA_PREPROCESS != 0 {
            data[before_last + sample_bytes..last] == data[before_last..last - sample_bytes]
        } else {
            zero_block(before_last)
        };
        if before_last_is_zero && !zero_block(last) {
            offsets[next] = tensogram_szip::aec_next_interval(stream, offsets[next - 1], &written)
                .map_err(|e| {
                    CompressionError::Szip(format!(
                        "libaec wrote a stream that cannot be read back ({e}): do all samples \
                         fit in bits_per_sample = {} bits?",
                        params.bits_per_sample
                    ))
                })?;
        }
    }
    Ok(())
}

/// Compress the whole input of an initialised stream, and return the bit
/// offsets of its reference sample intervals if asked for.
///
/// # Safety
///
/// `strm` must be initialised by `aec_encode_init`, with input and output
/// pointers valid for their declared lengths.
unsafe fn encode_stream(
    strm: &mut libaec_sys::aec_stream,
    track_offsets: bool,
) -> Result<Vec<usize>, CompressionError> {
    use libaec_sys::*;

    // SAFETY: upheld by the caller.
    unsafe {
        if track_offsets {
            check_aec(aec_encode_enable_offsets(strm), "aec_encode_enable_offsets")?;
        }
        check_aec(aec_encode(strm, AEC_FLUSH as _), "aec_encode")?;
        if !track_offsets {
            return Ok(Vec::new());
        }
        let mut offset_count: usize = 0;
        check_aec(
            aec_encode_count_offsets(strm, &mut offset_count),
            "aec_encode_count_offsets",
        )?;
        let mut offsets = vec![0usize; offset_count];
        if offset_count > 0 {
            check_aec(
                aec_encode_get_offsets(strm, offsets.as_mut_ptr(), offset_count),
                "aec_encode_get_offsets",
            )?;
        }
        Ok(offsets)
    }
}

/// Decompress an entire AEC-compressed stream of `expected_size` bytes.
///
/// A stream that goes on after them is refused: one in which a 1 bit follows
/// the block, or the run of zero blocks, that holds the last sample.  What is
/// coded together with that sample cannot be told from padding.
///
/// # Trust model
///
/// `expected_size` is treated as **untrusted**. It originates from the
/// tensor descriptor in the wire format (via
/// `estimate_decompressed_size`) and a malformed `.tgm` file can inflate
/// it to an arbitrary value. The buffer is therefore reserved with
/// [`Vec::try_reserve_exact`]; an oversized request surfaces as
/// [`CompressionError::Szip`] with a `"failed to reserve"` prefix rather
/// than aborting the process.
pub fn aec_decompress(
    data: &[u8],
    expected_size: usize,
    params: &AecParams,
) -> Result<Vec<u8>, CompressionError> {
    use libaec_sys::*;

    validate_params(params)?;

    // Reject the two malformed pairings that would otherwise silently
    // return `Ok(empty)`:
    //   * `expected_size == 0` with non-empty compressed data would
    //     discard whatever the data decodes to.
    //   * `expected_size > 0` with empty compressed data would claim a
    //     successful decode of a truncated/missing payload.
    // The only honest case is both sides empty, which round-trips as
    // an empty Vec.
    match (expected_size, data.is_empty()) {
        (0, true) => return Ok(Vec::new()),
        (0, false) => {
            return Err(CompressionError::PayloadSizeMismatch {
                codec: "szip",
                reason: "expected_size=0 with non-empty compressed stream (malformed descriptor)"
                    .to_string(),
            });
        }
        (_, true) => {
            return Err(CompressionError::PayloadSizeMismatch {
                codec: "szip",
                reason: format!(
                    "expected_size={expected_size} with empty compressed stream (truncated or \
                     malformed payload)"
                ),
            });
        }
        _ => {}
    }

    let flags = effective_flags(params);

    // Reserve capacity fallibly — untrusted `expected_size` must not be
    // allowed to abort the process via an infallible allocator panic.
    // We deliberately do NOT zero-initialise the buffer: libaec writes
    // every byte it produces (see SAFETY note below), and the previous
    // `vec![0u8; N]` form forced the kernel to commit every page up
    // front, which was both slower and the mechanism that made hostile
    // sizes lethal under Linux overcommit.
    let mut out: Vec<u8> = Vec::new();
    out.try_reserve_exact(expected_size).map_err(|e| {
        CompressionError::Szip(format!(
            "failed to reserve {expected_size} bytes for szip decompression: {e}"
        ))
    })?;

    // SAFETY contract for the FFI call below:
    //   * The `expected_size == 0` early return above means we reach
    //     this point with `expected_size >= 1`, so the preceding
    //     `try_reserve_exact` gave us `capacity() >= 1` — `as_mut_ptr`
    //     is therefore a valid pointer into the backing allocation
    //     rather than the `NonNull::dangling()` that would be returned
    //     for a zero-capacity `Vec`.
    //   * libaec writes forward into `next_out` for at most `avail_out`
    //     bytes and never reads from it.
    //   * `out.len()` remains `0` during the entire FFI call, so no
    //     uninitialised bytes are ever logically "inside" the `Vec`.
    //   * After decode we `set_len(decoded_len)`, where `decoded_len` is
    //     `checked_sub`'d from `expected_size` against the reported
    //     `avail_out`. Every byte in `0..decoded_len` is initialised by
    //     libaec.
    //   * On any error path we return before `set_len`, so the `Vec` is
    //     dropped with `len == 0` and no destructor runs on
    //     uninitialised memory.
    unsafe {
        let mut strm: aec_stream = std::mem::zeroed();
        strm.next_in = data.as_ptr();
        strm.avail_in = data.len();
        strm.next_out = out.as_mut_ptr();
        strm.avail_out = expected_size;
        strm.bits_per_sample = params.bits_per_sample;
        strm.block_size = params.block_size;
        strm.rsi = params.rsi;
        strm.flags = flags;

        check_aec(aec_decode_init(&mut strm), "aec_decode_init")?;
        // Where the reference sample intervals start, for the check of the
        // end of the stream.
        if let Err(e) = check_aec(
            aec_decode_enable_offsets(&mut strm),
            "aec_decode_enable_offsets",
        ) {
            aec_decode_end(&mut strm);
            return Err(e);
        }

        let rc = aec_decode(&mut strm, AEC_FLUSH as _);
        if rc != AEC_OK as _ {
            aec_decode_end(&mut strm);
            return Err(CompressionError::Szip(format!(
                "aec_decode failed with code {rc}"
            )));
        }

        // `checked_sub` guards against a misbehaving libaec leaving
        // `avail_out > expected_size` (not legal per the libaec contract,
        // but cheap insurance against the wrapping arithmetic that would
        // otherwise feed `set_len` an absurd length).  Call
        // `aec_decode_end` unconditionally on this error path too so
        // the stream state is never leaked.
        let decoded_len = match expected_size.checked_sub(strm.avail_out) {
            Some(n) => n,
            None => {
                let avail = strm.avail_out;
                aec_decode_end(&mut strm);
                return Err(CompressionError::Szip(format!(
                    "aec_decode reported avail_out={avail} > expected_size={expected_size}"
                )));
            }
        };
        // Strict equality: a full decompress is only honest when the
        // codec writes exactly the descriptor-declared number of bytes.
        // A short decode (even with `AEC_OK`) indicates a truncated /
        // malformed stream that should not be accepted silently.
        if decoded_len != expected_size {
            aec_decode_end(&mut strm);
            return Err(CompressionError::Szip(format!(
                "aec_decode wrote {decoded_len} bytes, expected {expected_size} (truncated or malformed stream)"
            )));
        }
        let offsets = decode_offsets(&mut strm);
        let ended = check_aec(aec_decode_end(&mut strm), "aec_decode_end");
        let offsets = offsets?;
        ended?;

        out.set_len(decoded_len);
        check_stream_end(data, &offsets, expected_size, params)?;
        Ok(out)
    }
}

/// The bit offsets of the reference sample intervals a stream has read.
///
/// # Safety
///
/// `strm` must be initialised by `aec_decode_init`, with offsets enabled.
unsafe fn decode_offsets(strm: &mut libaec_sys::aec_stream) -> Result<Vec<u64>, CompressionError> {
    use libaec_sys::*;

    // SAFETY: upheld by the caller; `offsets` holds the `count` entries asked
    // for.
    unsafe {
        let mut count: usize = 0;
        check_aec(
            aec_decode_count_offsets(strm, &mut count),
            "aec_decode_count_offsets",
        )?;
        let mut offsets = vec![0usize; count];
        if count > 0 {
            check_aec(
                aec_decode_get_offsets(strm, offsets.as_mut_ptr(), count),
                "aec_decode_get_offsets",
            )?;
        }
        Ok(offsets.into_iter().map(|offset| offset as u64).collect())
    }
}

/// Refuse a stream that goes on after the `decompressed_size` bytes just
/// decoded from it: one in which a 1 bit follows the block, or the run of zero
/// blocks, that holds the last sample.  Every further block holds one, and
/// padding holds none.
///
/// The stream records no number of samples, so what is coded together with the
/// last one cannot be told from padding: the rest of its block, and the rest of
/// a run of zero blocks (with preprocessing, constant values; a run ends at the
/// next 64 blocks or at the end of the reference sample interval).
///
/// `block_offsets` are those the decoder recorded, which give the start of the
/// interval holding the last sample: only that interval is read again.  Those
/// of a descriptor may be wrong.
fn check_stream_end(
    data: &[u8],
    block_offsets: &[u64],
    decompressed_size: usize,
    params: &AecParams,
) -> Result<(), CompressionError> {
    let flags = effective_flags(params);
    let sample_bytes = sample_byte_width(params.bits_per_sample, flags);
    let samples = decompressed_size / sample_bytes;
    // At most 4096 x 64 samples, by `validate_params`.
    let samples_per_rsi = params.rsi as usize * params.block_size as usize;

    // Read from the start of the interval holding the last sample to the end of
    // the block of that sample.
    let last = samples.saturating_sub(1) / samples_per_rsi;
    let start = last.min(block_offsets.len().saturating_sub(1));
    let mut offset = block_offsets.get(start).copied().unwrap_or(0);
    // Padded intervals start at a whole byte, and libaec records the position
    // before the padding.
    if flags & libaec_sys::AEC_PAD_RSI != 0 {
        offset = offset.next_multiple_of(8);
    }
    let first_byte = usize::try_from(offset / 8).unwrap_or(usize::MAX);
    let Some(tail) = data.get(first_byte..) else {
        return Ok(());
    };
    // libaec tells no position, so the last 1 bit of the stream is cleared:
    // the values up to the end of that block stay the same only if it is not
    // one of theirs.
    let Some(last_one) = tail.iter().rposition(|&byte| byte != 0) else {
        return Ok(());
    };
    let surplus = CompressionError::PayloadSizeMismatch {
        codec: "szip",
        reason: format!(
            "the stream goes on after the {decompressed_size} byte(s) the descriptor says"
        ),
    };
    let samples = samples - start * samples_per_rsi;
    if samples == 0 {
        return Err(surplus);
    }
    let wanted = samples
        .checked_next_multiple_of(params.block_size as usize)
        .and_then(|n| n.checked_mul(sample_bytes))
        .ok_or_else(|| CompressionError::Szip("szip stream end: size overflow".to_string()))?;

    let mut cleared: Vec<u8> = Vec::new();
    cleared.try_reserve_exact(tail.len()).map_err(|e| {
        CompressionError::Szip(format!(
            "failed to reserve {} bytes for the szip stream end: {e}",
            tail.len()
        ))
    })?;
    cleared.extend_from_slice(tail);
    cleared[last_one] &= cleared[last_one] - 1;

    let bit = (offset % 8) as usize;
    match read_tail(tail, bit, wanted, params)? {
        Tail::Short => Ok(()),
        Tail::GoesOn => Err(surplus),
        Tail::Values(values) => match read_tail(&cleared, bit, wanted, params)? {
            Tail::Values(without) if without == values => Err(surplus),
            _ => Ok(()),
        },
    }
}

/// What [`read_tail`] found.
enum Tail {
    /// The stream does not hold the bytes asked for.
    Short,
    /// The bytes asked for, and nothing libaec could not read after them.
    Values(Vec<u8>),
    /// The bytes asked for, and then a 1 bit that starts no block which fits.
    /// Padding holds no 1 bit, and libaec waits for one, so zero bits after
    /// the values are never an error.
    GoesOn,
}

/// Decode `wanted` bytes of whole samples from bit `offset` of `data`, the
/// start of a reference sample interval.
fn read_tail(
    data: &[u8],
    offset: usize,
    wanted: usize,
    params: &AecParams,
) -> Result<Tail, CompressionError> {
    use libaec_sys::*;

    let mut out: Vec<u8> = Vec::new();
    out.try_reserve_exact(wanted).map_err(|e| {
        CompressionError::Szip(format!(
            "failed to reserve {wanted} bytes for the szip stream end: {e}"
        ))
    })?;

    // SAFETY: the stream reads `data` and writes at most `wanted` bytes into
    // the capacity of `out`, both of which outlive it.  `set_len` runs only
    // once libaec has succeeded and written all of them.
    unsafe {
        let mut strm: aec_stream = std::mem::zeroed();
        strm.next_in = data.as_ptr();
        strm.avail_in = data.len();
        strm.next_out = out.as_mut_ptr();
        strm.avail_out = wanted;
        strm.bits_per_sample = params.bits_per_sample;
        strm.block_size = params.block_size;
        strm.rsi = params.rsi;
        strm.flags = effective_flags(params);

        check_aec(aec_decode_init(&mut strm), "aec_decode_init")?;
        let sought = aec_buffer_seek(&mut strm, offset) == AEC_OK as i32;
        let decoded = sought && aec_decode(&mut strm, AEC_FLUSH as _) == AEC_OK as i32;
        let filled = sought && strm.avail_out == 0;
        check_aec(aec_decode_end(&mut strm), "aec_decode_end")?;
        match (filled, decoded) {
            (false, _) => Ok(Tail::Short),
            (true, false) => Ok(Tail::GoesOn),
            (true, true) => {
                out.set_len(wanted);
                Ok(Tail::Values(out))
            }
        }
    }
}

/// Decode a partial range from AEC-compressed data using pre-computed RSI block offsets.
///
/// `block_offsets` are bit offsets of RSI block boundaries in the compressed stream.
/// `byte_pos` and `byte_size` specify the byte range within the decompressed output to extract.
///
/// # Trust model
///
/// `byte_size` is treated as **untrusted**. For honest callers it is the
/// requested range length, but an attacker-supplied descriptor can make
/// upstream range-math produce arbitrary values. The output buffer is
/// reserved with [`Vec::try_reserve_exact`]; an oversized request
/// surfaces as [`CompressionError::Szip`] with a `"failed to reserve"`
/// prefix rather than aborting the process.
pub fn aec_decompress_range(
    data: &[u8],
    block_offsets: &[u64],
    byte_pos: usize,
    byte_size: usize,
    params: &AecParams,
) -> Result<Vec<u8>, CompressionError> {
    use libaec_sys::*;

    validate_params(params)?;

    if byte_size == 0 {
        return Ok(Vec::new());
    }
    if data.is_empty() {
        return Err(CompressionError::Szip(
            "cannot decompress range from empty data".to_string(),
        ));
    }

    let flags = effective_flags(params);
    let sample_bytes = sample_byte_width(params.bits_per_sample, flags);
    // At most 4096 x 64 samples of 4 bytes, by `validate_params`.
    let interval = params.rsi as usize * params.block_size as usize * sample_bytes;
    let rsi_n = byte_pos / interval;
    let skip = byte_pos % interval;

    // libaec's own `aec_decode_range` returns bytes it never decoded when
    // the stream ends early, so the range is decoded here: from the start of
    // its first interval into a buffer of whole samples.
    let wanted = skip
        .checked_add(byte_size)
        .and_then(|n| n.checked_next_multiple_of(sample_bytes))
        .ok_or_else(|| {
            CompressionError::Szip(format!(
                "failed to reserve {byte_size} bytes for szip range decode: size overflow"
            ))
        })?;

    // Fallible reservation — mirrors `aec_decompress` above; see its
    // trust-model doc comment for the full rationale.
    let mut out: Vec<u8> = Vec::new();
    out.try_reserve_exact(wanted).map_err(|e| {
        CompressionError::Szip(format!(
            "failed to reserve {byte_size} bytes for szip range decode: {e}"
        ))
    })?;

    let offset = *block_offsets.get(rsi_n).ok_or_else(|| {
        CompressionError::Szip(format!(
            "RSI index {rsi_n} out of range (have {} offsets)",
            block_offsets.len()
        ))
    })?;
    let offset = usize::try_from(offset).map_err(|_| {
        CompressionError::Szip(format!(
            "RSI block offset {offset} exceeds usize on this target"
        ))
    })?;

    // SAFETY: identical reasoning to `aec_decompress`; `out.len() == 0`
    // throughout the FFI calls, `capacity >= wanted`, libaec only writes
    // forward into `next_out`, and `set_len(wanted)` runs only once it has
    // written all `wanted` bytes.
    unsafe {
        let mut strm: aec_stream = std::mem::zeroed();
        strm.next_in = data.as_ptr();
        strm.avail_in = data.len();
        strm.next_out = out.as_mut_ptr();
        strm.avail_out = wanted;
        strm.bits_per_sample = params.bits_per_sample;
        strm.block_size = params.block_size;
        strm.rsi = params.rsi;
        strm.flags = flags;

        check_aec(aec_decode_init(&mut strm), "aec_decode_init")?;
        let decoded = check_aec(aec_buffer_seek(&mut strm, offset), "aec_buffer_seek")
            .and_then(|()| check_aec(aec_decode(&mut strm, AEC_FLUSH as _), "aec_decode"));
        let ended = aec_decode_end(&mut strm);
        decoded?;
        check_aec(ended, "aec_decode_end")?;

        if strm.avail_out != 0 {
            return Err(CompressionError::Szip(format!(
                "szip range decode stopped {} bytes short of byte {} (truncated or malformed range)",
                strm.avail_out,
                byte_pos.saturating_add(byte_size),
            )));
        }
        out.set_len(wanted);
    }

    out.truncate(skip + byte_size);
    out.drain(..skip);
    Ok(out)
}

/// Ensure AEC_DATA_3BYTE is set for 17-24 bit samples so libaec reads
/// 3-byte containers instead of defaulting to 4-byte.
fn effective_flags(params: &AecParams) -> u32 {
    let mut flags = params.flags;
    if params.bits_per_sample > 16 && params.bits_per_sample <= 24 {
        flags |= libaec_sys::AEC_DATA_3BYTE;
    }
    flags
}

fn sample_byte_width(bits_per_sample: u32, flags: u32) -> usize {
    let nbytes = (bits_per_sample as usize).div_ceil(8);
    if nbytes == 3 && flags & libaec_sys::AEC_DATA_3BYTE == 0 {
        4
    } else {
        nbytes
    }
}

fn check_aec(rc: i32, context: &str) -> Result<(), CompressionError> {
    if rc != libaec_sys::AEC_OK as i32 {
        Err(CompressionError::Szip(format!(
            "{context} failed with code {rc}"
        )))
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn default_params(bits_per_sample: u32) -> AecParams {
        AecParams {
            bits_per_sample,
            block_size: 16,
            rsi: 128,
            flags: libaec_sys::AEC_DATA_PREPROCESS,
        }
    }

    #[test]
    fn round_trip_u8_data() {
        let data: Vec<u8> = (0..1024).map(|i| (i % 256) as u8).collect();
        let params = default_params(8);

        let (compressed, offsets) = aec_compress(&data, &params).unwrap();
        assert!(!compressed.is_empty());
        assert!(!offsets.is_empty());

        let decompressed = aec_decompress(&compressed, data.len(), &params).unwrap();
        assert_eq!(decompressed, data);
    }

    #[test]
    fn round_trip_u16_data() {
        let values: Vec<u16> = (0..2048).map(|i| (i * 7 % 65536) as u16).collect();
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let params = default_params(16);

        let (compressed, offsets) = aec_compress(&data, &params).unwrap();
        assert!(!compressed.is_empty());
        assert!(!offsets.is_empty());

        let decompressed = aec_decompress(&compressed, data.len(), &params).unwrap();
        assert_eq!(decompressed, data);
    }

    #[test]
    fn round_trip_u24_data() {
        // 24-bit samples in 3-byte containers — requires AEC_DATA_3BYTE
        // (automatically set by effective_flags for bits_per_sample 17-24).
        let n = 4096;
        let data: Vec<u8> = (0..n * 3).map(|i| (i % 256) as u8).collect();
        let params = default_params(24);

        let (compressed, offsets) = aec_compress(&data, &params).unwrap();
        assert!(!compressed.is_empty());
        assert!(!offsets.is_empty());

        let decompressed = aec_decompress(&compressed, data.len(), &params).unwrap();
        assert_eq!(decompressed, data);
    }

    #[test]
    fn round_trip_u32_data() {
        let values: Vec<u32> = (0..4096).map(|i| i * 13).collect();
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let params = default_params(32);

        let (compressed, offsets) = aec_compress(&data, &params).unwrap();
        assert!(!compressed.is_empty());
        assert!(!offsets.is_empty());

        let decompressed = aec_decompress(&compressed, data.len(), &params).unwrap();
        assert_eq!(decompressed, data);
    }

    #[test]
    fn empty_input_returns_empty() {
        let params = default_params(8);
        let (compressed, offsets) = aec_compress(&[], &params).unwrap();
        assert!(compressed.is_empty());
        assert!(offsets.is_empty());

        let decompressed = aec_decompress(&[], 0, &params).unwrap();
        assert!(decompressed.is_empty());
    }

    #[test]
    fn misaligned_data_returns_error() {
        // 3 bytes is not a multiple of u16 sample width (2 bytes)
        let data = vec![1u8, 2, 3];
        let params = default_params(16);
        assert!(aec_compress(&data, &params).is_err());
    }

    #[test]
    fn offsets_match_rsi_block_count() {
        // 4096 samples / (128 rsi * 16 block_size) = 2 RSI blocks
        let data: Vec<u8> = (0..4096).map(|i| (i % 256) as u8).collect();
        let params = default_params(8);
        let (_, offsets) = aec_compress(&data, &params).unwrap();
        let expected_blocks = 4096_usize.div_ceil(128 * 16);
        assert_eq!(offsets.len(), expected_blocks);
    }

    #[test]
    fn range_decode_matches_full_decode_slice() {
        let data: Vec<u8> = (0..4096).map(|i| (i % 256) as u8).collect();
        let params = default_params(8);

        let (compressed, offsets) = aec_compress(&data, &params).unwrap();
        let full = aec_decompress(&compressed, data.len(), &params).unwrap();

        // Decode a range from the middle
        let pos = 100;
        let size = 200;
        let partial = aec_decompress_range(&compressed, &offsets, pos, size, &params).unwrap();

        assert_eq!(partial.len(), size);
        assert_eq!(&partial[..], &full[pos..pos + size]);
    }

    #[test]
    fn range_decode_first_block() {
        let data: Vec<u8> = (0..4096).map(|i| (i % 256) as u8).collect();
        let params = default_params(8);

        let (compressed, offsets) = aec_compress(&data, &params).unwrap();
        let full = aec_decompress(&compressed, data.len(), &params).unwrap();

        // First 50 bytes
        let partial = aec_decompress_range(&compressed, &offsets, 0, 50, &params).unwrap();
        assert_eq!(&partial[..], &full[..50]);
    }

    #[test]
    fn range_decode_last_block() {
        let data: Vec<u8> = (0..4096).map(|i| (i % 256) as u8).collect();
        let params = default_params(8);

        let (compressed, offsets) = aec_compress(&data, &params).unwrap();
        let full = aec_decompress(&compressed, data.len(), &params).unwrap();

        // Last 100 bytes
        let pos = data.len() - 100;
        let partial = aec_decompress_range(&compressed, &offsets, pos, 100, &params).unwrap();
        assert_eq!(&partial[..], &full[pos..]);
    }

    #[test]
    fn range_decode_entire_stream() {
        let data: Vec<u8> = (0..4096).map(|i| (i % 256) as u8).collect();
        let params = default_params(8);

        let (compressed, offsets) = aec_compress(&data, &params).unwrap();

        let partial = aec_decompress_range(&compressed, &offsets, 0, data.len(), &params).unwrap();
        assert_eq!(partial, data);
    }

    #[test]
    fn range_decode_zero_size_returns_empty() {
        let data: Vec<u8> = (0..1024).map(|i| (i % 256) as u8).collect();
        let params = default_params(8);

        let (compressed, offsets) = aec_compress(&data, &params).unwrap();

        let partial = aec_decompress_range(&compressed, &offsets, 0, 0, &params).unwrap();
        assert!(partial.is_empty());
    }

    #[test]
    fn corrupted_data_produces_wrong_output() {
        // libaec may not always return an error for corrupt data, but the
        // decompressed output will differ from the original — this is caught
        // by the hash verification layer in tensogram, not the compressor
        let data: Vec<u8> = (0..2048).map(|i| (i % 256) as u8).collect();
        let params = default_params(8);
        let (mut compressed, _) = aec_compress(&data, &params).unwrap();
        // Flip some bytes in the middle of the compressed stream
        for b in compressed[10..20].iter_mut() {
            *b ^= 0xFF;
        }
        // Decompression may succeed but produce wrong data, or may fail
        let result = aec_decompress(&compressed, data.len(), &params);
        match result {
            Err(_) => {} // Error is acceptable
            Ok(decompressed) => assert_ne!(decompressed, data, "corruption should change output"),
        }
    }

    // ── Preallocation-DoS hardening ──────────────────────────────────────
    //
    // Regression tests for the cross-codec `expected_size` preallocation
    // hardening.  Before the fix, a malicious descriptor whose shape
    // product was close to `usize::MAX` could drive `aec_decompress` (or
    // `aec_decompress_range`) into an infallible `vec![0u8; N]` that
    // aborted the process.  After the fix, the untrusted size is
    // reserved fallibly and rejected cleanly as `CompressionError::Szip`.

    fn small_real_compressed_blob() -> (Vec<u8>, AecParams) {
        let params = default_params(8);
        let data: Vec<u8> = (0..256).map(|i| i as u8).collect();
        let (compressed, _) = aec_compress(&data, &params).unwrap();
        (compressed, params)
    }

    #[test]
    fn aec_decompress_rejects_pathological_expected_size() {
        let (compressed, params) = small_real_compressed_blob();

        let err = aec_decompress(&compressed, usize::MAX, &params)
            .expect_err("expected allocation failure, not success nor abort");
        let msg = format!("{err}");
        assert!(
            msg.contains("failed to reserve"),
            "error should report allocation failure, got: {msg}"
        );
    }

    #[test]
    fn aec_decompress_range_rejects_pathological_byte_size() {
        let (compressed, params) = small_real_compressed_blob();
        let offsets: Vec<u64> = Vec::new();

        let err = aec_decompress_range(&compressed, &offsets, 0, usize::MAX, &params)
            .expect_err("expected allocation failure, not success nor abort");
        let msg = format!("{err}");
        assert!(
            msg.contains("failed to reserve"),
            "error should report allocation failure, got: {msg}"
        );
    }

    // ── FFI parameter validator parity ──────────────────────────────────
    //
    // The FFI backend must reject the same invalid `AecParams` as the
    // pure-Rust backend's `params::validate`. These tests assert the
    // parity contract — without them the FFI path could drift from the
    // pure-Rust path unnoticed.

    fn tiny_compressed_blob() -> Vec<u8> {
        let data: Vec<u8> = (0..32).map(|i| i as u8).collect();
        let (compressed, _) = aec_compress(&data, &default_params(8)).unwrap();
        compressed
    }

    #[test]
    fn validate_rejects_bits_per_sample_zero() {
        let mut params = default_params(8);
        params.bits_per_sample = 0;
        let err = aec_decompress(&tiny_compressed_blob(), 32, &params)
            .expect_err("bits_per_sample=0 must be rejected");
        assert!(format!("{err}").contains("bits_per_sample"));
    }

    #[test]
    fn validate_rejects_bits_per_sample_over_32() {
        let mut params = default_params(8);
        params.bits_per_sample = 33;
        let err = aec_decompress(&tiny_compressed_blob(), 32, &params)
            .expect_err("bits_per_sample=33 must be rejected");
        assert!(format!("{err}").contains("bits_per_sample"));
    }

    #[test]
    fn validate_rejects_block_size_zero() {
        let mut params = default_params(8);
        params.block_size = 0;
        let err = aec_decompress(&tiny_compressed_blob(), 32, &params)
            .expect_err("block_size=0 must be rejected");
        assert!(format!("{err}").contains("block_size"));
    }

    #[test]
    fn validate_rejects_invalid_block_size_without_not_enforce() {
        let mut params = default_params(8);
        params.block_size = 7;
        let err = aec_decompress(&tiny_compressed_blob(), 32, &params)
            .expect_err("block_size=7 must be rejected without AEC_NOT_ENFORCE");
        assert!(format!("{err}").contains("block_size"));
    }

    #[test]
    fn validate_rejects_rsi_zero() {
        let mut params = default_params(8);
        params.rsi = 0;
        let err = aec_decompress(&tiny_compressed_blob(), 32, &params)
            .expect_err("rsi=0 must be rejected");
        assert!(format!("{err}").contains("rsi"));
    }

    #[test]
    fn validate_rejects_rsi_over_4096() {
        let mut params = default_params(8);
        params.rsi = 4097;
        let err = aec_decompress(&tiny_compressed_blob(), 32, &params)
            .expect_err("rsi=4097 must be rejected");
        assert!(format!("{err}").contains("rsi"));
    }

    #[test]
    fn validate_rejects_restricted_with_bps_over_4() {
        let mut params = default_params(8);
        params.flags |= libaec_sys::AEC_RESTRICTED;
        let err = aec_decompress(&tiny_compressed_blob(), 32, &params)
            .expect_err("AEC_RESTRICTED with bits_per_sample>4 must be rejected");
        assert!(format!("{err}").contains("RESTRICTED"));
    }

    // ── Parameters and streams that must not be taken ────────────────────

    fn noise(len: usize) -> Vec<u8> {
        let mut state = 0x9e37_79b9_u32;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state as u8
            })
            .collect()
    }

    /// libaec holds one coded block in a buffer for 64 samples of 32 bits;
    /// a larger block is written past its end.
    #[test]
    fn validate_rejects_block_size_above_64() {
        for block_size in [66, 128, 4096, u32::MAX - 1] {
            let params = AecParams {
                bits_per_sample: 32,
                block_size,
                rsi: 1,
                flags: libaec_sys::AEC_DATA_PREPROCESS | libaec_sys::AEC_NOT_ENFORCE,
            };
            for result in [
                aec_compress(&[0; 64], &params).map(|_| ()),
                aec_decompress(&[0; 64], 64, &params).map(|_| ()),
                aec_decompress_range(&[0; 64], &[0], 0, 4, &params).map(|_| ()),
            ] {
                let error = result.expect_err("rejected").to_string();
                assert!(error.contains("block_size"), "{block_size}: {error}");
            }
        }
    }

    #[test]
    fn stream_that_does_not_fit_the_output_is_an_error() {
        let data = noise(4096);
        let params = default_params(8);
        for capacity in [1, 100, 2048, 4096] {
            let error = aec_compress_impl(&data, &params, true, capacity)
                .expect_err("an incomplete stream was taken")
                .to_string();
            assert!(error.contains("aec_encode_end"), "{capacity}: {error}");
        }
    }

    #[test]
    fn range_decode_of_truncated_stream_errors() {
        let data = noise(4096);
        let params = default_params(8);
        let (compressed, offsets) = aec_compress(&data, &params).unwrap();
        let truncated = &compressed[..compressed.len() / 4];
        let result = aec_decompress_range(truncated, &offsets, 2000, 100, &params);
        assert!(result.is_err(), "bytes that were not decoded were returned");
    }

    #[test]
    fn range_decode_returns_the_slice_of_the_full_decode() {
        let data = noise(5000);
        for bits in [8, 16, 24, 32] {
            let width = bits as usize / 8;
            let data = &data[..data.len() / width * width];
            let params = AecParams {
                rsi: 4,
                ..default_params(bits)
            };
            let (compressed, offsets) = aec_compress(data, &params).unwrap();
            let interval = 4 * 16 * width;
            let len = data.len();
            for (pos, size) in [
                (0, len),
                (1, 1),
                (interval - width, 2 * width),
                (interval + 1, 3 * interval),
                (len - width, width),
            ] {
                let part = aec_decompress_range(&compressed, &offsets, pos, size, &params).unwrap();
                assert!(
                    part == data[pos..pos + size],
                    "{bits} bits, ({pos}, {size})"
                );
            }
        }
    }

    // ── Block offsets ────────────────────────────────────────────────────

    /// Where the decoder finds the reference sample intervals of `stream`.
    fn decoder_offsets(stream: &[u8], size: usize, params: &AecParams) -> Vec<u64> {
        use libaec_sys::*;

        let mut out = vec![0u8; size];
        // SAFETY: the stream reads `stream` and writes at most `size` bytes
        // into `out`, both of which outlive it.
        let mut offsets = unsafe {
            let mut strm: aec_stream = std::mem::zeroed();
            strm.next_in = stream.as_ptr();
            strm.avail_in = stream.len();
            strm.next_out = out.as_mut_ptr();
            strm.avail_out = size;
            strm.bits_per_sample = params.bits_per_sample;
            strm.block_size = params.block_size;
            strm.rsi = params.rsi;
            strm.flags = effective_flags(params);
            assert_eq!(aec_decode_init(&mut strm), AEC_OK as i32);
            assert_eq!(aec_decode_enable_offsets(&mut strm), AEC_OK as i32);
            assert_eq!(aec_decode(&mut strm, AEC_FLUSH as _), AEC_OK as i32);
            let offsets = decode_offsets(&mut strm).unwrap();
            aec_decode_end(&mut strm);
            offsets
        };
        let sample_bytes = sample_byte_width(params.bits_per_sample, effective_flags(params));
        let interval = params.rsi as usize * params.block_size as usize * sample_bytes;
        offsets.truncate(size.div_ceil(interval));
        offsets
    }

    /// Compress `values`, and require the offsets the decoder finds.
    fn check_offsets(values: &[u32], params: &AecParams) {
        let bytes = sample_byte_width(params.bits_per_sample, effective_flags(params));
        let msb = params.flags & libaec_sys::AEC_DATA_MSB != 0;
        let data: Vec<u8> = values
            .iter()
            .flat_map(|v| {
                let mut sample = v.to_le_bytes()[..bytes].to_vec();
                if msb {
                    sample.reverse();
                }
                sample
            })
            .collect();
        let (stream, offsets) = aec_compress(&data, params)
            .unwrap_or_else(|e| panic!("{params:?}, {} values: {e}", values.len()));
        assert!(
            aec_decompress(&stream, data.len(), params).unwrap() == data,
            "{params:?}"
        );
        assert_eq!(
            offsets,
            decoder_offsets(&stream, data.len(), params),
            "{params:?}, {} values",
            values.len()
        );
    }

    fn szip_params(bits: u32, block_size: u32, rsi: u32, preprocess: bool) -> AecParams {
        AecParams {
            bits_per_sample: bits,
            block_size,
            rsi,
            flags: if preprocess {
                libaec_sys::AEC_DATA_PREPROCESS
            } else {
                0
            },
        }
    }

    /// The interval before the second ends in zero blocks and one block of
    /// noise: libaec records the start of the second too early.
    #[test]
    fn offset_after_zero_blocks_and_one_more_is_right() {
        let mut values = vec![7u32; 9];
        values.extend([200, 3, 90, 17, 255, 0, 128]);
        values.extend((0..15).map(|i| i * 37 % 256));
        let params = szip_params(8, 8, 2, true);
        let data: Vec<u8> = values.iter().map(|&v| v as u8).collect();
        let (_, offsets) = aec_compress(&data, &params).unwrap();
        assert_eq!(offsets, [0, 80]);
        check_offsets(&values, &params);
    }

    /// A constant area at every place of an interval, of several lengths.
    #[test]
    fn offsets_are_right_wherever_values_are_constant() {
        for bits in [8, 16, 24, 32] {
            for (block_size, rsi) in [(8, 1), (8, 2), (8, 4), (16, 2)] {
                for preprocess in [false, true] {
                    let params = szip_params(bits, block_size, rsi, preprocess);
                    let block = block_size as usize;
                    let interval = block * rsi as usize;
                    // Without preprocessing only zeros make zero blocks.
                    let constant = if preprocess { 5 } else { 0 };
                    for start in 0..interval {
                        for length in [block, block + 1, 2 * block, interval] {
                            let mut values: Vec<u32> = (0..5 * interval as u32 + 3)
                                .map(|i| (i * 89 + 1) % 251)
                                .collect();
                            values[interval + start..][..length].fill(constant);
                            check_offsets(&values, &params);
                        }
                    }
                }
            }
        }
    }

    /// Intervals of more than 64 blocks, where a run of zero blocks ends at
    /// every 64th block.
    #[test]
    fn offsets_are_right_in_long_intervals() {
        for rsi in [64, 65, 66, 128, 130] {
            let params = szip_params(8, 8, rsi, true);
            let interval = 8 * rsi as usize;
            for noise_blocks in [1, 2] {
                for start_block in [0, rsi as usize / 2, rsi as usize - 8] {
                    let mut values = vec![3u32; 3 * interval];
                    for i in 1..3 {
                        let end = i * interval;
                        for (j, v) in values[end - noise_blocks * 8..end].iter_mut().enumerate() {
                            *v = (j as u32 * 77 + 9) % 256;
                        }
                        for (j, v) in values[end - interval..][..start_block * 8]
                            .iter_mut()
                            .enumerate()
                        {
                            *v = (j as u32 * 41 + 1) % 256;
                        }
                    }
                    check_offsets(&values, &params);
                }
            }
        }
    }

    #[test]
    fn offsets_are_right_for_random_piecewise_constant_fields() {
        let mut state = 0x2545_f491_u32;
        let mut random = move |below: u32| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state % below
        };
        for round in 0..3000 {
            let bits = [1, 7, 8, 12, 16, 24, 32][random(7) as usize];
            let mut params = szip_params(
                bits,
                8 << random(2),
                [1, 2, 3, 8, 70][random(5) as usize],
                random(4) != 0,
            );
            if round % 7 == 0 && bits > 8 {
                params.flags |= libaec_sys::AEC_DATA_MSB;
            }
            let top = if bits == 32 {
                u32::MAX
            } else {
                (1 << bits) - 1
            };
            let length = 1 + random(1500) as usize;
            let mut values: Vec<u32> = Vec::with_capacity(length);
            while values.len() < length {
                let run = 1 + random(4 * params.block_size) as usize;
                let value = if random(3) == 0 { 0 } else { random(top) };
                match random(3) {
                    0 => values.extend((0..run).map(|_| random(top))),
                    _ => values.extend(std::iter::repeat_n(value, run)),
                }
            }
            values.truncate(length);
            check_offsets(&values, &params);
        }
    }

    /// libaec writes a broken stream for samples wider than `bits_per_sample`.
    /// Where its codes are read again for the offsets, that shows, and the
    /// stream is refused: only one that nothing can read.
    #[test]
    fn only_a_stream_that_cannot_be_read_is_refused() {
        let params = szip_params(12, 8, 3, true);
        let mut refused = 0;
        for seed in 0..200u32 {
            let mut state = seed.wrapping_mul(0x9e37_79b9) | 1;
            let mut random = move |below: u32| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state % below
            };
            let mut data = Vec::new();
            while data.len() < 700 {
                let run = 1 + random(32) as usize;
                let value = random(1 << 16) as u16;
                let constant = random(2) == 0;
                for _ in 0..run {
                    let sample = if constant {
                        value
                    } else {
                        random(1 << 16) as u16
                    };
                    data.extend(sample.to_le_bytes());
                }
            }
            data.truncate(700);
            if let Err(e) = aec_compress(&data, &params) {
                assert!(e.to_string().contains("bits_per_sample"), "{e}");
                let stream = aec_compress_no_offsets(&data, &params).unwrap();
                assert!(aec_decompress(&stream, data.len(), &params).is_err());
                refused += 1;
            }
        }
        assert!(refused > 0);
    }

    // ── Coverage: aec_compress_no_offsets ────────────────────────────────

    #[test]
    fn compress_no_offsets_round_trips() {
        // Exercises the `aec_compress_no_offsets` wrapper (which drops the
        // offsets vector) and its `track_offsets = false` codepath in
        // `aec_compress_impl` (the `else { Vec::new() }` branch).
        let data: Vec<u8> = (0..2048).map(|i| (i % 256) as u8).collect();
        let params = default_params(8);

        let compressed = aec_compress_no_offsets(&data, &params).unwrap();
        assert!(!compressed.is_empty());

        let decompressed = aec_decompress(&compressed, data.len(), &params).unwrap();
        assert_eq!(decompressed, data);
    }

    #[test]
    fn compress_no_offsets_empty_input() {
        let params = default_params(8);
        let compressed = aec_compress_no_offsets(&[], &params).unwrap();
        assert!(compressed.is_empty());
    }

    // ── Coverage: NOT_ENFORCE odd block_size rejection ───────────────────

    #[test]
    fn validate_rejects_not_enforce_odd_block_size() {
        // With AEC_NOT_ENFORCE the block_size must still be even; an odd
        // value hits the dedicated 62-65 error branch in `validate_params`.
        let params = AecParams {
            bits_per_sample: 8,
            block_size: 7,
            rsi: 64,
            flags: libaec_sys::AEC_DATA_PREPROCESS | libaec_sys::AEC_NOT_ENFORCE,
        };
        let err = aec_compress(&[0u8; 64], &params)
            .expect_err("odd block_size under AEC_NOT_ENFORCE must be rejected");
        assert!(format!("{err}").contains("block_size must be even"));
    }

    // ── Coverage: aec_decompress malformed size/stream pairings ──────────

    #[test]
    fn aec_decompress_rejects_expected_size_zero_with_data() {
        // expected_size == 0 but a non-empty compressed stream is a
        // malformed-descriptor symptom and must not silently succeed.
        let (compressed, params) = small_real_compressed_blob();
        let err = aec_decompress(&compressed, 0, &params)
            .expect_err("expected_size=0 with non-empty data must be rejected");
        assert!(format!("{err}").contains("malformed descriptor"));
    }

    #[test]
    fn aec_decompress_rejects_nonzero_size_with_empty_stream() {
        let params = default_params(8);
        let err = aec_decompress(&[], 256, &params)
            .expect_err("non-zero expected_size with empty stream must be rejected");
        assert!(format!("{err}").contains("empty compressed stream"));
    }

    // ── Coverage: aec_decompress / range decode error paths ──────────────

    #[test]
    fn aec_decompress_truncated_stream_errors() {
        // A real compressed blob truncated to a few bytes must surface a
        // structured error (short decode or aec_decode failure), never an
        // OOB read or process abort.
        let (compressed, params) = small_real_compressed_blob();
        let truncated = &compressed[..compressed.len().min(3)];
        // expected_size matches the original payload, but the stream is
        // truncated — decode must fail (short write / decode error).
        let result = aec_decompress(truncated, 256, &params);
        assert!(result.is_err(), "truncated stream must error");
    }

    #[test]
    fn aec_decompress_range_empty_data_errors() {
        let params = default_params(8);
        let err = aec_decompress_range(&[], &[0], 0, 100, &params)
            .expect_err("range decode from empty data must error");
        assert!(format!("{err}").contains("empty data"));
    }

    #[test]
    fn aec_decompress_range_zero_size_returns_empty_blob() {
        let (compressed, params) = small_real_compressed_blob();
        let out = aec_decompress_range(&compressed, &[0], 0, 0, &params).unwrap();
        assert!(out.is_empty());
    }

    #[test]
    fn aec_decompress_range_with_bogus_offsets_errors() {
        // Bogus bit offsets pointing past the stream make aec_decode_range
        // fail or return a short write — either way a structured error,
        // never an OOB read.
        let data: Vec<u8> = (0..4096).map(|i| (i % 256) as u8).collect();
        let params = default_params(8);
        let (compressed, mut offsets) = aec_compress(&data, &params).unwrap();
        // Corrupt the offsets so the range decoder seeks to a wrong place.
        for o in offsets.iter_mut() {
            *o = u64::from(u32::MAX);
        }
        let result = aec_decompress_range(&compressed, &offsets, 100, 200, &params);
        assert!(
            result.is_err(),
            "range decode with bogus offsets must error, not abort"
        );
    }

    #[test]
    fn validate_accepts_not_enforce_even_block_size() {
        // Even block sizes outside {8,16,32,64} are valid under
        // AEC_NOT_ENFORCE. Round-trip must succeed.
        let params = AecParams {
            bits_per_sample: 8,
            block_size: 6,
            rsi: 64,
            flags: libaec_sys::AEC_DATA_PREPROCESS | libaec_sys::AEC_NOT_ENFORCE,
        };
        let data: Vec<u8> = (0..96).map(|i| i as u8).collect();
        let (compressed, _) = aec_compress(&data, &params).unwrap();
        let decoded = aec_decompress(&compressed, data.len(), &params).unwrap();
        assert_eq!(decoded, data);
    }
}
