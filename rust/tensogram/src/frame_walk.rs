// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! Structural introspection of a message: walk its frames and read its
//! envelope, without decoding payloads or CBOR.
//!
//! This is the reference implementation every binding mirrors (see
//! `docs/src/guide/frame-introspection.md`). Two entry points:
//!
//! - [`message_header`] — the 24-byte preamble as typed values: wire
//!   [`version`](MessageHeader::version), [`total_length`](MessageHeader::total_length),
//!   and the eight structural predicates (`has_header_metadata`, …). Tells you
//!   whether a message is random-access (metadata/index/hashes in the *header*)
//!   or streaming (in the *footer*) without reading a single frame.
//! - [`frames`] — a lazy iterator over the message's frames (types 1–9). The
//!   preamble and postamble are *not* frames and are not yielded; use
//!   [`message_header`] for the envelope.
//!
//! # Borrowing
//!
//! [`FrameInfo::payload`] borrows the caller's message buffer — it is a view,
//! not a copy, and is valid for as long as that buffer lives. The iterator
//! itself is just a cursor.

use crate::error::{Result, TensogramError};
use crate::wire::{
    FRAME_END, FRAME_HEADER_SIZE, FrameFlags, FrameHeader, FrameType, MessageFlags, POSTAMBLE_SIZE,
    PREAMBLE_SIZE, Postamble, Preamble, footer_size_for,
};

/// One frame's structural description plus a borrowed view of its content.
#[derive(Debug, Clone, Copy)]
pub struct FrameInfo<'a> {
    /// The frame's type (1–9).
    pub frame_type: FrameType,
    /// Frame-type-specific version field from the frame header.
    pub version: u16,
    /// Raw 16-bit frame flags.  Bit 1 is `HASH_PRESENT` (see
    /// [`has_hash`](Self::has_hash)); bit 2 of a data object frame is
    /// [`SZIP_OFFSETS_EXACT`](crate::wire::DataObjectFlags::SZIP_OFFSETS_EXACT).
    pub flags: u16,
    /// Byte offset of the frame header, **relative to the start of the
    /// message** that was passed to [`frames`].
    pub offset: usize,
    /// Whole-frame span in bytes: frame header through `ENDF`, excluding any
    /// alignment padding that follows.
    pub length: usize,
    /// The frame's content: everything between the 16-byte frame header and
    /// the type-specific footer.
    ///
    /// For a data-object frame (type 9) this is the encoded payload *and* the
    /// trailing CBOR descriptor (the 20-byte footer `[cbor_offset][hash][ENDF]`
    /// is excluded). For every other frame type it is the CBOR body (the
    /// 12-byte footer `[hash][ENDF]` is excluded). Use
    /// [`offset`](Self::offset)/[`length`](Self::length) for the whole frame.
    pub payload: &'a [u8],
}

impl FrameInfo<'_> {
    /// `true` if this frame's `HASH_PRESENT` flag is set, i.e. its hash slot
    /// holds a meaningful digest.
    #[must_use]
    pub fn has_hash(&self) -> bool {
        self.flags & FrameFlags::HASH_PRESENT != 0
    }
}

/// A message's envelope (preamble), decoded into typed values.
#[derive(Debug, Clone, Copy)]
pub struct MessageHeader {
    /// Wire-format version (3 in v3).
    pub version: u16,
    /// Total message length in bytes, preamble through postamble. `0` in a
    /// streaming message whose length was never back-filled.
    pub total_length: u64,
    /// Raw preamble flag bits; prefer the `has_*` predicates.
    pub flags: MessageFlags,
}

impl MessageHeader {
    /// A `HeaderMetadata` frame is present (random-access mode).
    #[must_use]
    pub fn has_header_metadata(&self) -> bool {
        self.flags.has(MessageFlags::HEADER_METADATA)
    }
    /// A `FooterMetadata` frame is present (streaming mode).
    #[must_use]
    pub fn has_footer_metadata(&self) -> bool {
        self.flags.has(MessageFlags::FOOTER_METADATA)
    }
    /// A `HeaderIndex` frame is present.
    #[must_use]
    pub fn has_header_index(&self) -> bool {
        self.flags.has(MessageFlags::HEADER_INDEX)
    }
    /// A `FooterIndex` frame is present.
    #[must_use]
    pub fn has_footer_index(&self) -> bool {
        self.flags.has(MessageFlags::FOOTER_INDEX)
    }
    /// A `HeaderHash` frame is present.
    #[must_use]
    pub fn has_header_hashes(&self) -> bool {
        self.flags.has(MessageFlags::HEADER_HASHES)
    }
    /// A `FooterHash` frame is present.
    #[must_use]
    pub fn has_footer_hashes(&self) -> bool {
        self.flags.has(MessageFlags::FOOTER_HASHES)
    }
    /// Every data-object frame has a `PrecederMetadata` frame directly before
    /// it; when `false`, none has one.  Says nothing of a message without
    /// data objects.  [`validate_message`](crate::validate_message) reports
    /// a message that breaks this.
    #[must_use]
    pub fn has_preceder_metadata(&self) -> bool {
        self.flags.has(MessageFlags::PRECEDER_METADATA)
    }
    /// Advisory: every frame in this message has its per-frame `HASH_PRESENT`
    /// bit set. The per-frame bit remains authoritative for any single frame.
    #[must_use]
    pub fn has_hashes_present(&self) -> bool {
        self.flags.has(MessageFlags::HASHES_PRESENT)
    }
}

/// Read a message's envelope without walking its frames.
///
/// `message` must start at the `TENSOGRM` preamble magic.
pub fn message_header(message: &[u8]) -> Result<MessageHeader> {
    let p = Preamble::read_from(message)?;
    Ok(MessageHeader {
        version: p.version,
        total_length: p.total_length,
        flags: p.flags,
    })
}

/// Lazily iterate the frames of one message.
///
/// `message` must start at the `TENSOGRM` preamble magic — typically a slice
/// obtained from [`crate::scan`].
///
/// Between two frames, and before the postamble, only the zero padding that
/// reaches the next 8-byte boundary of the message is accepted (see
/// `plans/WIRE_FORMAT.md` §2.3). Each frame must fit its declared length and
/// end with `ENDF`.
///
/// The walk ends without an error only if the message is all there:
///
/// - with a declared `total_length`, `message` holds at least that many bytes,
///   the frames reach the postamble that length implies, and that postamble
///   ends with its end magic;
/// - with an unknown one (`total_length == 0`), the walk arrives at a valid
///   postamble at a frame boundary. Bytes after it are not read.
///
/// Otherwise the iterator yields every whole frame, then `Err` once, and then
/// stops for good.
pub fn frames(message: &[u8]) -> Result<FrameIter<'_>> {
    let p = Preamble::read_from(message)?;
    // Where the frames stop at the latest: in front of the declared postamble,
    // so that it is never mistaken for a frame, or at the end of a buffer that
    // is cut before that. A message of unknown length has no declared end.
    let end = match p.total_length {
        0 => message.len(),
        total => usize::try_from(total)
            .unwrap_or(usize::MAX)
            .saturating_sub(POSTAMBLE_SIZE)
            .min(message.len()),
    };
    Ok(FrameIter {
        buf: message,
        pos: PREAMBLE_SIZE,
        end,
        total_length: p.total_length,
        done: false,
    })
}

/// Lazy cursor over a message's frames. See [`frames`].
#[derive(Debug)]
pub struct FrameIter<'a> {
    buf: &'a [u8],
    pos: usize,
    end: usize,
    /// The preamble's `total_length`; `0` when unknown.
    total_length: u64,
    done: bool,
}

impl<'a> FrameIter<'a> {
    /// Step over the alignment padding in front of the next frame.
    ///
    /// A frame may start right where the previous one ended. Otherwise only
    /// zero bytes up to the next 8-byte boundary may come first.
    fn skip_padding(&mut self) {
        if self.pos < self.end && self.buf[self.pos] == 0 {
            let boundary = self.pos.next_multiple_of(8).min(self.end);
            if self.buf[self.pos..boundary].iter().all(|&b| b == 0) {
                self.pos = boundary;
            }
        }
    }

    /// `true` if the message has no declared length and its postamble starts
    /// at `pos`.
    fn at_postamble(&self) -> bool {
        self.total_length == 0
            && Postamble::read_from(&self.buf[self.pos..]).is_ok_and(|postamble| {
                postamble.total_length == 0
                    && (PREAMBLE_SIZE as u64..=self.pos as u64)
                        .contains(&postamble.first_footer_offset)
            })
    }

    /// No frame is left before `end`: was that the whole message?
    fn check_complete(&self) -> Result<()> {
        let available = self.buf.len() as u64;
        let problem = match self.total_length {
            0 => format!("truncated message: no postamble in its {available} bytes"),
            total if total < (PREAMBLE_SIZE + POSTAMBLE_SIZE) as u64 => {
                format!("total_length {total} is too small for a preamble and a postamble")
            }
            total if total > available => {
                format!("truncated message: {available} of {total} bytes")
            }
            // The declared length fits the buffer, so it fits a `usize`.
            // Reading the postamble checks its end magic.
            total => {
                let postamble = total as usize - POSTAMBLE_SIZE;
                return Postamble::read_from(&self.buf[postamble..]).map(drop);
            }
        };
        Err(TensogramError::Framing(problem))
    }

    /// The next frame, the error that ends the walk, or `None` at the end of a
    /// complete message.
    fn step(&mut self) -> Option<Result<FrameInfo<'a>>> {
        // A postamble starts with zero bytes, so look for it before the
        // padding is skipped as well as after.
        if self.at_postamble() {
            return None;
        }
        self.skip_padding();
        if self.at_postamble() {
            return None;
        }
        if self.pos >= self.end {
            return self.check_complete().err().map(Err);
        }
        Some(self.read_next())
    }

    /// Read the frame that starts at `pos`, which is inside the frame region.
    fn read_next(&mut self) -> Result<FrameInfo<'a>> {
        let available = self.end - self.pos;
        let rest = &self.buf[self.pos..self.end];
        if !rest.starts_with(b"FR") {
            return Err(TensogramError::Framing(format!(
                "broken frame chain: expected a frame at offset {}",
                self.pos
            )));
        }
        if available < FRAME_HEADER_SIZE {
            return Err(TensogramError::Framing(format!(
                "truncated frame header at offset {}: {available} bytes available, {FRAME_HEADER_SIZE} required",
                self.pos
            )));
        }
        let fh = FrameHeader::read_from(rest)?;
        let footer = footer_size_for(fh.frame_type);
        // Compare against the bytes left: adding the declared length to the
        // position could overflow.
        let total = usize::try_from(fh.total_length)
            .ok()
            .filter(|&total| (FRAME_HEADER_SIZE + footer..=available).contains(&total))
            .ok_or_else(|| {
                TensogramError::Framing(format!(
                    "frame at offset {} declares total_length {} which does not fit the message",
                    self.pos, fh.total_length
                ))
            })?;
        if !rest[..total].ends_with(FRAME_END) {
            return Err(TensogramError::Framing(format!(
                "frame at offset {} does not end with ENDF",
                self.pos
            )));
        }
        let info = FrameInfo {
            frame_type: fh.frame_type,
            version: fh.version,
            flags: fh.flags,
            offset: self.pos,
            length: total,
            payload: &self.buf[self.pos + FRAME_HEADER_SIZE..self.pos + total - footer],
        };
        self.pos += total;
        Ok(info)
    }
}

impl<'a> Iterator for FrameIter<'a> {
    type Item = Result<FrameInfo<'a>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let item = self.step();
        self.done = !matches!(item, Some(Ok(_)));
        item
    }
}

impl std::iter::FusedIterator for FrameIter<'_> {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ByteOrder, DataObjectDescriptor, Dtype, EncodeOptions, GlobalMetadata, StreamingEncoder,
        encode,
    };
    use std::collections::BTreeMap;

    fn desc(shape: Vec<u64>) -> DataObjectDescriptor {
        let strides = {
            let mut s = vec![1u64; shape.len()];
            for i in (0..shape.len().saturating_sub(1)).rev() {
                s[i] = s[i + 1] * shape[i + 1];
            }
            s
        };
        DataObjectDescriptor {
            obj_type: "ntensor".to_string(),
            ndim: shape.len() as u64,
            shape,
            strides,
            dtype: Dtype::Float32,
            byte_order: ByteOrder::Little,
            encoding: "none".to_string(),
            filter: "none".to_string(),
            compression: "none".to_string(),
            params: BTreeMap::new(),
            masks: None,
        }
    }

    /// Buffered encode → random-access layout (metadata/index in the header).
    fn buffered_message(n_objects: usize) -> Vec<u8> {
        let meta = GlobalMetadata::default();
        let d = desc(vec![4]);
        let data = vec![0u8; 16];
        let objs: Vec<(&DataObjectDescriptor, &[u8])> =
            (0..n_objects).map(|_| (&d, data.as_slice())).collect();
        encode(&meta, &objs, &EncodeOptions::default()).expect("encode")
    }

    /// Streaming encode → footer-side index/hashes.
    fn streamed_message() -> Vec<u8> {
        let meta = GlobalMetadata::default();
        let d = desc(vec![4]);
        let data = vec![0u8; 16];
        let mut enc = StreamingEncoder::new(
            std::io::Cursor::new(Vec::new()),
            &meta,
            &EncodeOptions::default(),
        )
        .expect("streaming new");
        enc.write_object(&d, &data).expect("write");
        enc.finish().expect("finish").into_inner()
    }

    fn collect(msg: &[u8]) -> Vec<FrameInfo<'_>> {
        frames(msg)
            .expect("frames")
            .map(|r| r.expect("frame ok"))
            .collect()
    }

    #[test]
    fn walks_frames_and_finds_one_data_object_per_object() {
        let msg = buffered_message(3);
        let fs = collect(&msg);
        assert!(!fs.is_empty(), "expected frames");
        let data_objects = fs.iter().filter(|f| f.frame_type.is_data_object()).count();
        assert_eq!(data_objects, 3, "one data-object frame per encoded object");
        // The preamble/postamble are NOT frames.
        assert!(
            fs[0].offset >= PREAMBLE_SIZE,
            "first frame starts after the preamble"
        );
    }

    #[test]
    fn frames_are_ordered_in_bounds_and_do_not_overlap() {
        let msg = buffered_message(2);
        let fs = collect(&msg);
        let mut prev_end = PREAMBLE_SIZE;
        for f in &fs {
            assert!(f.offset >= prev_end, "frames must not overlap");
            assert!(f.offset + f.length <= msg.len(), "frame must be in bounds");
            assert!(
                f.length >= FRAME_HEADER_SIZE,
                "frame spans at least its header"
            );
            prev_end = f.offset + f.length;
        }
    }

    #[test]
    fn payload_excludes_header_and_footer_and_lies_inside_the_frame() {
        let msg = buffered_message(1);
        for f in collect(&msg) {
            // Content starts after the 16-byte frame header ...
            let frame = &msg[f.offset..f.offset + f.length];
            let start = FRAME_HEADER_SIZE;
            let end = start + f.payload.len();
            assert!(end <= frame.len(), "payload must fit inside the frame");
            assert_eq!(
                f.payload,
                &frame[start..end],
                "payload is the content slice"
            );
            // ... and stops before the footer, which always ends with ENDF.
            assert_eq!(&frame[frame.len() - 4..], b"ENDF");
            assert!(
                f.payload.len() < f.length - FRAME_HEADER_SIZE,
                "payload must exclude the type-specific footer"
            );
        }
    }

    #[test]
    fn buffered_message_header_flags_match_its_frames_exactly() {
        // In buffered (random-access) mode the encoder knows the whole message
        // up front, so every preamble flag is an exact statement about the
        // frames present.
        let msg = buffered_message(2);
        let h = message_header(&msg).expect("header");
        assert_eq!(h.version, crate::WIRE_VERSION);
        assert_eq!(h.total_length as usize, msg.len());
        let types: Vec<FrameType> = collect(&msg).iter().map(|f| f.frame_type).collect();
        let has = |t: FrameType| types.contains(&t);

        assert_eq!(h.has_header_metadata(), has(FrameType::HeaderMetadata));
        assert_eq!(h.has_footer_metadata(), has(FrameType::FooterMetadata));
        assert_eq!(h.has_header_index(), has(FrameType::HeaderIndex));
        assert_eq!(h.has_footer_index(), has(FrameType::FooterIndex));
        assert_eq!(h.has_header_hashes(), has(FrameType::HeaderHash));
        assert_eq!(h.has_footer_hashes(), has(FrameType::FooterHash));
        assert_eq!(h.has_preceder_metadata(), has(FrameType::PrecederMetadata));
    }

    #[test]
    fn streaming_message_header_flags_never_understate() {
        // In streaming mode the preamble is written before any object, so the
        // encoder cannot know what will follow and may leave total_length at
        // 0.  The invariant that holds for every frame is one-directional: a
        // frame that IS present must be advertised.  PRECEDER_METADATA is
        // exact: the encoder writes a preceder before every object.
        let msg = streamed_message();
        let h = message_header(&msg).expect("header");
        assert_eq!(h.version, crate::WIRE_VERSION);
        let types: Vec<FrameType> = collect(&msg).iter().map(|f| f.frame_type).collect();
        let implies = |present: bool, flag: bool| !present || flag;

        assert!(implies(
            types.contains(&FrameType::HeaderMetadata),
            h.has_header_metadata()
        ));
        assert!(implies(
            types.contains(&FrameType::FooterMetadata),
            h.has_footer_metadata()
        ));
        assert!(implies(
            types.contains(&FrameType::HeaderIndex),
            h.has_header_index()
        ));
        assert!(implies(
            types.contains(&FrameType::FooterIndex),
            h.has_footer_index()
        ));
        assert!(implies(
            types.contains(&FrameType::HeaderHash),
            h.has_header_hashes()
        ));
        assert!(implies(
            types.contains(&FrameType::FooterHash),
            h.has_footer_hashes()
        ));
        let count = |t: FrameType| types.iter().filter(|&&found| found == t).count();
        assert!(h.has_preceder_metadata());
        assert_eq!(
            count(FrameType::PrecederMetadata),
            count(FrameType::NTensorFrame)
        );
        // The walk must still stop cleanly at the postamble even though
        // total_length was never back-filled.
        assert!(
            types.contains(&FrameType::FooterIndex),
            "footer frames are reachable"
        );
    }

    #[test]
    fn has_hash_matches_the_per_frame_flag() {
        // Default options hash frames, so at least one frame must advertise it,
        // and every frame's has_hash() must mirror its raw flag bit.
        let msg = buffered_message(1);
        let fs = collect(&msg);
        assert!(
            fs.iter().any(FrameInfo::has_hash),
            "default encode hashes frames"
        );
        for f in &fs {
            assert_eq!(f.has_hash(), f.flags & (1 << 1) != 0);
        }
    }

    #[test]
    fn rejects_a_buffer_that_is_not_a_message() {
        assert!(message_header(b"not a tensogram message").is_err());
        assert!(frames(b"not a tensogram message").is_err());
        assert!(message_header(&[]).is_err());
    }

    /// Walk `msg`, expect `good` frames, then one framing error, then nothing.
    fn assert_breaks_after(msg: &[u8], good: usize, case: &str) {
        let mut it = frames(msg).expect("preamble parses");
        for i in 0..good {
            assert!(
                matches!(it.next(), Some(Ok(_))),
                "{case}: frame {i} must be yielded"
            );
        }
        match it.next() {
            Some(Err(TensogramError::Framing(_))) => {}
            other => panic!("{case}: expected a framing error, got {other:?}"),
        }
        assert!(it.next().is_none(), "{case}: an error ends the walk");
        assert!(it.next().is_none(), "{case}: and it stays ended");
    }

    #[test]
    fn hostile_frame_lengths_are_rejected_without_overflow() {
        let msg = buffered_message(1);
        let first = collect(&msg)[0];
        let just_past_end = (msg.len() - POSTAMBLE_SIZE - first.offset) as u64 + 1;
        for length in [0, 15, 27, just_past_end, u64::MAX] {
            let mut bad = msg.clone();
            bad[first.offset + 8..first.offset + 16].copy_from_slice(&length.to_be_bytes());
            assert_breaks_after(&bad, 0, &format!("total_length {length}"));
        }
    }

    /// A buffered message and the index of a frame that ends off an 8-byte
    /// boundary, so that padding follows it.
    fn message_with_padding() -> (Vec<u8>, usize) {
        for extra in 0..8 {
            let meta = GlobalMetadata {
                extra: BTreeMap::from([(
                    "k".to_string(),
                    ciborium::Value::Text("x".repeat(extra)),
                )]),
                ..Default::default()
            };
            let msg = encode(
                &meta,
                &[(&desc(vec![4]), &[0u8; 16][..])],
                &EncodeOptions::default(),
            )
            .expect("encode");
            let padded = collect(&msg)
                .iter()
                .position(|f| !(f.offset + f.length).is_multiple_of(8));
            if let Some(i) = padded {
                return (msg, i);
            }
        }
        panic!("no frame with padding after it");
    }

    #[test]
    fn a_non_zero_padding_byte_breaks_the_chain() {
        let (mut msg, i) = message_with_padding();
        let frame_end = {
            let f = collect(&msg)[i];
            f.offset + f.length
        };
        msg[frame_end] = 0x5A;
        assert_breaks_after(&msg, i + 1, "non-zero padding");
    }

    #[test]
    fn a_damaged_frame_magic_breaks_the_chain() {
        let msg = buffered_message(2);
        let fs = collect(&msg);
        for i in [1, fs.len() - 1] {
            let mut bad = msg.clone();
            bad[fs[i].offset] = b'X';
            assert_breaks_after(&bad, i, &format!("magic of frame {i}"));
        }
    }

    #[test]
    fn zeros_beyond_the_alignment_boundary_break_the_chain() {
        let mut msg = buffered_message(1);
        let second = collect(&msg)[1].offset;
        msg.splice(second..second, [0u8; 8]);
        let total = (msg.len() as u64).to_be_bytes();
        msg[16..24].copy_from_slice(&total);
        assert_breaks_after(&msg, 1, "eight extra zero bytes");
    }

    /// The walk must cover every byte of the frame region: frames, then only
    /// alignment padding up to the postamble.
    fn assert_walks_completely(msg: &[u8], objects: usize, case: &str) {
        let fs = collect(msg);
        let data = fs.iter().filter(|f| f.frame_type.is_data_object()).count();
        assert_eq!(data, objects, "{case}: data-object frames");
        let last = fs.last().expect("at least one frame");
        assert_eq!(
            (last.offset + last.length).next_multiple_of(8),
            msg.len() - POSTAMBLE_SIZE,
            "{case}: the walk stops at the postamble"
        );
    }

    #[test]
    fn every_encoder_layout_walks_completely() {
        use crate::encode::AggregateHashPolicy;

        for n in 0..9u64 {
            let d = desc(vec![n + 1]);
            let data = vec![0u8; 4 * (n as usize + 1)];
            let meta = GlobalMetadata::default();
            for (hashing, aggregate_hash) in [
                (true, AggregateHashPolicy::Both),
                (true, AggregateHashPolicy::Footer),
                (false, AggregateHashPolicy::None),
            ] {
                let opts = EncodeOptions {
                    hashing,
                    aggregate_hash,
                    ..Default::default()
                };
                let msg = encode(&meta, &[(&d, &data), (&d, &data)], &opts).expect("encode");
                assert_walks_completely(&msg, 2, &format!("buffered {aggregate_hash:?} n={n}"));
            }

            for backfill in [false, true] {
                let mut enc = StreamingEncoder::new(
                    std::io::Cursor::new(Vec::new()),
                    &meta,
                    &EncodeOptions::default(),
                )
                .expect("streaming new");
                enc.write_preceder(BTreeMap::from([(
                    "k".to_string(),
                    ciborium::Value::Text("x".repeat(n as usize)),
                )]))
                .expect("preceder");
                enc.write_object(&d, &data).expect("write");
                enc.write_object(&d, &data).expect("write");
                let msg = if backfill {
                    enc.finish_with_backfill().expect("finish").into_inner()
                } else {
                    enc.finish().expect("finish").into_inner()
                };
                assert_walks_completely(&msg, 2, &format!("streamed backfill={backfill} n={n}"));
            }
        }
    }

    #[test]
    fn a_frame_without_its_end_marker_is_rejected() {
        for msg in [buffered_message(2), streamed_message()] {
            let spans: Vec<(usize, usize)> =
                collect(&msg).iter().map(|f| (f.offset, f.length)).collect();
            for (i, (offset, length)) in spans.into_iter().enumerate() {
                let mut bad = msg.clone();
                bad[offset + length - 1] = b'X';
                assert_breaks_after(&bad, i, &format!("end marker of frame {i}"));
            }
        }
    }

    /// Cut `msg` at every byte.  Each cut yields the frames that are still
    /// whole, then one framing error, then nothing.
    fn assert_every_cut_is_reported(msg: &[u8], case: &str) {
        let spans: Vec<(usize, usize)> =
            collect(msg).iter().map(|f| (f.offset, f.length)).collect();
        for cut in 0..msg.len() {
            if cut < PREAMBLE_SIZE {
                assert!(frames(&msg[..cut]).is_err(), "{case}, cut at {cut}");
                continue;
            }
            let whole = spans
                .iter()
                .filter(|(offset, length)| offset + length <= cut)
                .count();
            assert_breaks_after(&msg[..cut], whole, &format!("{case}, cut at {cut}"));
        }
    }

    #[test]
    fn a_message_of_declared_length_cut_anywhere_is_reported() {
        let buffered = buffered_message(2);
        assert_every_cut_is_reported(&buffered, "buffered");
        assert_every_cut_is_reported(&message_with_padding().0, "buffered with padding");

        let mut enc = StreamingEncoder::new(
            std::io::Cursor::new(Vec::new()),
            &GlobalMetadata::default(),
            &EncodeOptions::default(),
        )
        .expect("streaming new");
        enc.write_object(&desc(vec![4]), &[0u8; 16]).expect("write");
        let backfilled = enc.finish_with_backfill().expect("finish").into_inner();
        assert_eq!(
            message_header(&backfilled).expect("header").total_length,
            backfilled.len() as u64
        );
        assert_every_cut_is_reported(&backfilled, "streamed and back-filled");
    }

    #[test]
    fn a_message_of_unknown_length_cut_anywhere_is_reported() {
        let msg = streamed_message();
        assert_eq!(message_header(&msg).expect("header").total_length, 0);
        assert_every_cut_is_reported(&msg, "streamed");
    }

    #[test]
    fn a_message_of_unknown_length_ends_at_its_postamble() {
        let msg = streamed_message();
        let frame_count = collect(&msg).len();
        for (tail, case) in [
            (streamed_message(), "a streamed message"),
            (buffered_message(1), "a buffered message"),
            (vec![0x5A; 40], "other bytes"),
        ] {
            let joined = [msg.clone(), tail].concat();
            assert_eq!(collect(&joined).len(), frame_count, "followed by {case}");
        }
    }

    #[test]
    fn a_message_of_unknown_length_needs_a_valid_postamble() {
        let msg = streamed_message();
        let frame_count = collect(&msg).len();
        let postamble = msg.len() - POSTAMBLE_SIZE;
        for (at, case) in [
            (postamble, "first_footer_offset"),
            (postamble + 8, "total_length"),
            (msg.len() - 1, "end magic"),
        ] {
            let mut bad = msg.clone();
            bad[at] ^= 0x55;
            assert_breaks_after(&bad, frame_count, case);
        }
    }

    #[test]
    fn a_message_of_declared_length_needs_the_end_magic_of_its_postamble() {
        let msg = buffered_message(2);
        let frame_count = collect(&msg).len();
        for at in msg.len() - 8..msg.len() {
            let mut bad = msg.clone();
            bad[at] ^= 0x55;
            assert_breaks_after(&bad, frame_count, &format!("end magic byte at {at}"));
            // What follows the declared length does not stand in for it.
            bad.extend_from_slice(&msg);
            assert_breaks_after(&bad, frame_count, &format!("end magic at {at}, more bytes"));
        }
    }

    #[test]
    fn a_declared_length_too_short_for_an_envelope_is_rejected() {
        let mut msg = buffered_message(1);
        for total in [1u64, (PREAMBLE_SIZE + POSTAMBLE_SIZE - 1) as u64] {
            msg[16..24].copy_from_slice(&total.to_be_bytes());
            assert_breaks_after(&msg, 0, &format!("total_length {total}"));
        }
    }

    #[test]
    fn truncated_frame_chain_yields_an_error_item_then_stops() {
        let msg = buffered_message(2);
        // Cut *inside* the last frame: the preamble stays valid, the chain does not.
        let last = *collect(&msg).last().expect("at least one frame");
        let truncated = &msg[..last.offset + 8];
        let mut it = frames(truncated).expect("preamble still parses");
        let mut saw_err = false;
        for item in it.by_ref() {
            if item.is_err() {
                saw_err = true;
                break;
            }
        }
        assert!(saw_err, "a truncated chain must surface an error");
        assert!(it.next().is_none(), "iteration stops after an error");
    }
}
