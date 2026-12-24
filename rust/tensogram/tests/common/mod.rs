// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! Rearranging the frames of encoded messages, to build layouts that the
//! encoders do not write.

use std::collections::BTreeMap;

use ciborium::Value;
use tensogram::framing::decode_message;
use tensogram::metadata::{global_metadata_to_cbor, index_to_cbor};
use tensogram::types::IndexFrame;
use tensogram::wire::{
    FRAME_END, FrameFlags, FrameHeader, MessageFlags, POSTAMBLE_SIZE, PREAMBLE_SIZE, Postamble,
    Preamble,
};
use tensogram::{FrameType, GlobalMetadata};

/// A frame's type and bytes, without its alignment padding.
pub type Frame = (FrameType, Vec<u8>);

/// Every frame of `message`, with the offset it starts at.
pub fn frames(message: &[u8]) -> Vec<(usize, Frame)> {
    let mut frames = Vec::new();
    let mut pos = PREAMBLE_SIZE;
    while pos < message.len() - POSTAMBLE_SIZE {
        let header = FrameHeader::read_from(&message[pos..]).unwrap();
        let end = pos + header.total_length as usize;
        frames.push((pos, (header.frame_type, message[pos..end].to_vec())));
        pos = end.next_multiple_of(8);
    }
    frames
}

/// A metadata, index or hash frame holding `payload`.
pub fn frame(kind: FrameType, payload: &[u8]) -> Frame {
    let mut bytes = Vec::new();
    FrameHeader {
        frame_type: kind,
        version: 1,
        flags: FrameFlags::HASH_PRESENT,
        total_length: (16 + payload.len() + 12) as u64,
    }
    .write_to(&mut bytes);
    bytes.extend_from_slice(payload);
    bytes.extend_from_slice(&xxhash_rust::xxh3::xxh3_64(payload).to_be_bytes());
    bytes.extend_from_slice(FRAME_END);
    (kind, bytes)
}

/// Put `frames` together as a message like `original`, rewriting the index
/// frames and the postamble to match where the frames end up.
pub fn reassemble(original: &[u8], mut frames: Vec<Frame>) -> Vec<u8> {
    // An index frame's length can change with the offsets it holds, which in
    // turn moves the offsets: rewrite until nothing changes.
    loop {
        let mut index = IndexFrame {
            offsets: Vec::new(),
            lengths: Vec::new(),
        };
        let mut pos = PREAMBLE_SIZE;
        for (kind, bytes) in &frames {
            if *kind == FrameType::NTensorFrame {
                index.offsets.push(pos as u64);
                index.lengths.push(bytes.len() as u64);
            }
            pos = (pos + bytes.len()).next_multiple_of(8);
        }
        let payload = index_to_cbor(&index).unwrap();
        let mut changed = false;
        for entry in &mut frames {
            if matches!(entry.0, FrameType::HeaderIndex | FrameType::FooterIndex) {
                let rewritten = frame(entry.0, &payload);
                changed |= rewritten.1 != entry.1;
                *entry = rewritten;
            }
        }
        if !changed {
            break;
        }
    }

    let mut preamble = Preamble::read_from(original).unwrap();
    let mut flags = MessageFlags::new(preamble.flags.bits() & !MessageFlags::HEADER_INDEX);
    let mut out = vec![0; PREAMBLE_SIZE];
    let mut first_footer_offset = None;
    for (kind, bytes) in &frames {
        match kind {
            FrameType::HeaderIndex => flags.set(MessageFlags::HEADER_INDEX),
            FrameType::PrecederMetadata => flags.set(MessageFlags::PRECEDER_METADATA),
            FrameType::FooterMetadata => flags.set(MessageFlags::FOOTER_METADATA),
            _ => {}
        }
        if matches!(
            kind,
            FrameType::FooterMetadata | FrameType::FooterIndex | FrameType::FooterHash
        ) {
            first_footer_offset.get_or_insert(out.len() as u64);
        }
        out.extend_from_slice(bytes);
        out.resize(out.len().next_multiple_of(8), 0);
    }

    let total_length = match preamble.total_length {
        0 => 0,
        _ => (out.len() + POSTAMBLE_SIZE) as u64,
    };
    Postamble {
        first_footer_offset: first_footer_offset.unwrap_or(out.len() as u64),
        total_length,
    }
    .write_to(&mut out);
    preamble.flags = flags;
    preamble.total_length = total_length;
    let mut preamble_bytes = Vec::new();
    preamble.write_to(&mut preamble_bytes);
    out[..PREAMBLE_SIZE].copy_from_slice(&preamble_bytes);
    out
}

/// The index of `message` must point at its data-object frames.
#[track_caller]
pub fn assert_index_matches_objects(message: &[u8]) {
    let decoded = decode_message(message).unwrap();
    let offsets: Vec<u64> = decoded.objects.iter().map(|o| o.3 as u64).collect();
    assert_eq!(decoded.index.unwrap().offsets, offsets);
}

/// `message` with `base` as the per-object entries of its header metadata.
pub fn with_header_base(message: &[u8], base: Vec<BTreeMap<String, Value>>) -> Vec<u8> {
    let payload = global_metadata_to_cbor(&GlobalMetadata {
        base,
        ..Default::default()
    })
    .unwrap();
    let parts = frames(message)
        .into_iter()
        .map(|(_, part)| match part.0 {
            FrameType::HeaderMetadata => frame(FrameType::HeaderMetadata, &payload),
            _ => part,
        })
        .collect();
    reassemble(message, parts)
}
