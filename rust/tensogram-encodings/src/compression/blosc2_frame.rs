// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! Finding the chunks of a blosc2 contiguous frame.
//!
//! c-blosc2 does not open the frame: its reader trusts the offsets, lengths
//! and marks that the frame holds, so damaged bytes make it read past the
//! frame or give memory that it never wrote.  Here every range is checked
//! against the frame before anything is borrowed, and c-blosc2 only
//! decompresses whole chunks that lie inside it.
//!
//! The layout is that of `c-blosc2/blosc/frame.c`: a header, the chunks, a
//! compressed index of where each chunk starts, and a trailer.

use std::mem::MaybeUninit;

use blosc2::DParams;
use blosc2::chunk::Decoder;

use super::CompressionError;

/// What a frame keeps for a chunk.
pub(super) enum Content<'a> {
    /// A mark for zeros, without bytes.
    Zeros,
    /// A mark for `float32` or `float64` NaNs, of this many bytes each.
    Nans(usize),
    /// A compressed chunk, inside the frame.
    Compressed(&'a [u8]),
}

/// A chunk of a frame and the number of bytes that it decodes to.
pub(super) struct StoredChunk<'a> {
    pub(super) size: usize,
    pub(super) content: Content<'a>,
}

/// The frame header is at least this long.
const HEADER_MIN: usize = 87;
/// A chunk header, and the longer one that all chunks of blosc2 have.
const CHUNK_HEADER_MIN: usize = 16;
const CHUNK_HEADER_EXTENDED: usize = 32;

fn damaged(what: &str) -> CompressionError {
    CompressionError::Blosc2(format!("damaged frame: {what}"))
}

/// The number at `at` of the frame header, most significant byte first, which
/// must not be negative.
fn header_number(
    frame: &[u8],
    at: std::ops::Range<usize>,
    what: &str,
) -> Result<u64, CompressionError> {
    let bytes = frame.get(at).ok_or_else(|| damaged("too short"))?;
    if bytes.first().is_some_and(|&first| first >= 0x80) {
        return Err(damaged(what));
    }
    Ok(bytes
        .iter()
        .fold(0u64, |number, &byte| (number << 8) | u64::from(byte)))
}

/// A [`header_number`] that counts bytes or items that are in memory.
fn header_length(
    frame: &[u8],
    at: std::ops::Range<usize>,
    what: &str,
) -> Result<usize, CompressionError> {
    usize::try_from(header_number(frame, at, what)?).map_err(|_| damaged(what))
}

/// The number at `at` of a chunk header, least significant byte first, which
/// must not be negative.
fn chunk_number(chunk: &[u8], at: usize, what: &str) -> Result<usize, CompressionError> {
    let bytes = chunk
        .get(at..at + 4)
        .and_then(|bytes| bytes.try_into().ok())
        .ok_or_else(|| damaged("chunk header cut off"))?;
    usize::try_from(i32::from_le_bytes(bytes)).map_err(|_| damaged(what))
}

/// The compressed chunk that starts at `at` and must end by `end`, which is
/// inside the frame, with the number of bytes that it decodes to.
///
/// What would make c-blosc2 give memory that it did not write, or go beyond
/// the chunk, is refused: a chunk marked as uninitialised, one marked as lazy
/// (its length is then not checked), codecs and filters of plugins, and a
/// length that does not fit what the chunk says it holds.
fn compressed_chunk(
    frame: &[u8],
    at: usize,
    end: usize,
) -> Result<(&[u8], usize), CompressionError> {
    let outside = || damaged("a chunk starts outside the frame");
    let rest = frame.get(at..end).ok_or_else(outside)?;
    if rest.len() < CHUNK_HEADER_MIN {
        return Err(outside());
    }
    let size = chunk_number(rest, 4, "chunk size")?;
    let block_size = chunk_number(rest, 8, "block size")?;
    let length = chunk_number(rest, 12, "chunk length")?;
    if length < CHUNK_HEADER_MIN || length > rest.len() {
        return Err(damaged("a chunk ends outside the frame"));
    }
    let chunk = &rest[..length];

    let flags = chunk[2];
    // The codec of a plugin.
    if flags >> 5 == 6 {
        return Err(damaged("unknown codec"));
    }
    let (header, special) = if is_extended(flags) {
        if length < CHUNK_HEADER_EXTENDED {
            return Err(damaged("chunk header cut off"));
        }
        let marks = chunk[31];
        let special = (marks >> 4) & 0x7;
        if special == 4 {
            return Err(damaged("a chunk is marked as uninitialised"));
        }
        if marks & 0x08 != 0 {
            return Err(damaged("a chunk is marked as lazy"));
        }
        // Filter codes from 32 on are those of plugins.
        if chunk[16..22].iter().any(|&filter| filter >= 32) {
            return Err(damaged("unknown filter"));
        }
        (CHUNK_HEADER_EXTENDED, special)
    } else {
        (CHUNK_HEADER_MIN, 0)
    };
    // A chunk of a repeated value is its header and the value.
    if special == 0 && size > 0 {
        let fits = if flags & 0x02 != 0 {
            // Stored as it is.
            header.checked_add(size) == Some(length)
        } else {
            // A table of where each block starts, and the blocks.
            block_size > 0
                && size
                    .div_ceil(block_size)
                    .checked_mul(4)
                    .and_then(|table| table.checked_add(header))
                    .is_some_and(|end| end <= length)
        };
        if !fits {
            return Err(damaged("a chunk does not have the length of its content"));
        }
    }
    Ok((chunk, size))
}

/// Both shuffle bits of the flags say that a chunk has the extended header.
fn is_extended(flags: u8) -> bool {
    flags & 0x01 != 0 && flags & 0x04 != 0
}

/// The item size of `chunk`, one that [`compressed_chunk`] accepted, and the
/// number of items in a block, or `None` where c-blosc2 is not to read single
/// items of it and it is decompressed whole.
///
/// Its partial read (`_blosc_getitem`) takes on trust what a complete
/// decompression checks, and reads past its output with the delta filter.
/// What [`compressed_chunk`] checks makes it safe for chunks as writers of
/// data make them, shuffled or not, with blocks of whole items.
///
/// The partial read also has a flaw, which the caller must keep clear of.  A
/// block that the read covers from its first byte, and whose size is that of
/// the whole read, is decoded straight to the start of the output.  It does so
/// too where the read began in the block before, and then returns that whole
/// block instead of the bytes asked for.  A read that starts on a block
/// boundary, or ends within the block that it starts in, is never affected.
pub(super) fn item_blocks(chunk: &[u8]) -> Option<(usize, usize)> {
    let plain = chunk.len() >= CHUNK_HEADER_EXTENDED
        && is_extended(chunk[2])
        // No filter, shuffle or bitshuffle.
        && chunk[16..22].iter().all(|&filter| filter <= 2)
        // No special value and no dictionary.
        && chunk[31] & 0x71 == 0;
    if !plain {
        return None;
    }
    let block_size = chunk_number(chunk, 8, "block size").ok()?;
    let typesize = usize::from(chunk[3]);
    (block_size > 0 && block_size.checked_rem(typesize) == Some(0))
        .then(|| (typesize, block_size / typesize))
}

/// `bytes` as memory for c-blosc2 to write to.  It is set already, so nothing
/// that c-blosc2 leaves unwritten is uninitialised.
pub(super) fn as_output(bytes: &mut [u8]) -> &mut [MaybeUninit<u8>] {
    // SAFETY: `MaybeUninit<u8>` has the layout of `u8`, and c-blosc2 only
    // writes bytes through it, so `bytes` stay initialised.
    unsafe { std::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast(), bytes.len()) }
}

/// Decompress `chunk` into `out`, which is as long as its header says.
pub(super) fn decompress_into(chunk: &[u8], out: &mut [u8]) -> Result<(), CompressionError> {
    let expected = out.len();
    let written = Decoder::new(DParams::default())
        .and_then(|mut decoder| decoder.decompress_into(chunk, as_output(out)))
        .map_err(super::blosc2::map_err)?;
    if written != expected {
        return Err(damaged("a chunk is shorter than its header says"));
    }
    Ok(())
}

/// A zeroed buffer of `size` bytes, or an error when there is no memory for it.
pub(super) fn zeroed(size: usize) -> Result<Vec<u8>, CompressionError> {
    let mut bytes: Vec<u8> = Vec::new();
    bytes
        .try_reserve_exact(size)
        .map_err(|e| CompressionError::Blosc2(format!("failed to reserve {size} bytes: {e}")))?;
    bytes.resize(size, 0);
    Ok(bytes)
}

/// The chunks of the frame `frame`, in order.
pub(super) fn chunks(frame: &[u8]) -> Result<Vec<StoredChunk<'_>>, CompressionError> {
    if frame.len() < HEADER_MIN || &frame[2..10] != b"b2frame\0" {
        return Err(CompressionError::Blosc2(
            "the bytes are no blosc2 frame".to_string(),
        ));
    }
    // A contiguous frame, not the index of a directory.
    if frame[26] != 0 {
        return Err(damaged("frame type"));
    }
    let header = header_length(frame, 11..15, "header length")?;
    if header < HEADER_MIN || header > frame.len() {
        return Err(damaged("header length"));
    }
    if header_length(frame, 16..24, "frame length")? != frame.len() {
        return Err(damaged("frame length"));
    }
    let nbytes = header_number(frame, 30..38, "decoded size")?;
    let cbytes = header_length(frame, 39..47, "compressed size")?;
    // A frame without data holds no chunk, and -1 as its chunk size.
    if nbytes == 0 {
        return Ok(Vec::new());
    }
    let typesize = header_length(frame, 48..52, "item size")?;
    let chunksize = header_length(frame, 58..62, "chunk size")?;
    if chunksize == 0 {
        return Err(damaged("chunk size"));
    }
    // What the frame decodes to may not fit in a `usize`; its chunks do.
    let left_over =
        usize::try_from(nbytes % chunksize as u64).map_err(|_| damaged("chunk size"))?;
    let count =
        usize::try_from(nbytes.div_ceil(chunksize as u64)).map_err(|_| damaged("decoded size"))?;

    // The index follows the chunks: one `int64` for each, compressed as a
    // chunk itself.
    let data_end = header
        .checked_add(cbytes)
        .filter(|&end| end <= frame.len())
        .ok_or_else(|| damaged("compressed size"))?;
    let (index, index_size) = compressed_chunk(frame, data_end, frame.len())?;
    if Some(index_size) != count.checked_mul(8) {
        return Err(damaged("the index does not list every chunk"));
    }
    let mut offsets = zeroed(index_size)?;
    decompress_into(index, &mut offsets)?;

    let mut chunks = Vec::new();
    chunks
        .try_reserve_exact(count)
        .map_err(|e| CompressionError::Blosc2(format!("failed to reserve {count} chunks: {e}")))?;
    for (i, offset) in offsets.as_chunks::<8>().0.iter().enumerate() {
        let offset = i64::from_le_bytes(*offset);
        // A mark for a chunk without bytes: its size is that of the others,
        // or for the last what is left.
        let marked_size = if i + 1 == count && left_over > 0 {
            left_over
        } else {
            chunksize
        };
        let chunk = match usize::try_from(offset) {
            Ok(offset) => {
                let at = header
                    .checked_add(offset)
                    .ok_or_else(|| damaged("chunk offset"))?;
                let (chunk, size) = compressed_chunk(frame, at, data_end)?;
                StoredChunk {
                    size,
                    content: Content::Compressed(chunk),
                }
            }
            // The top byte of a negative offset says what the chunk holds.
            Err(_) => {
                let content = match offset.to_be_bytes()[0] {
                    0x81 => Content::Zeros,
                    0x82 if typesize == 4 || typesize == 8 => Content::Nans(typesize),
                    _ => return Err(damaged("unknown mark for a chunk")),
                };
                StoredChunk {
                    size: marked_size,
                    content,
                }
            }
        };
        chunks.push(chunk);
    }
    Ok(chunks)
}
