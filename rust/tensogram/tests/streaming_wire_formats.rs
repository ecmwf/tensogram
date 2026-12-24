// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

use std::collections::BTreeMap;
use std::io::Cursor;

use ciborium::Value;
use common::{Frame, assert_index_matches_objects, frame, frames, reassemble, with_header_base};
use tensogram::framing::{data_object_inline_hashes, decode_message};
use tensogram::metadata::global_metadata_to_cbor;
use tensogram::wire::{
    DATA_OBJECT_FOOTER_SIZE, FRAME_COMMON_FOOTER_SIZE, FRAME_END, FrameHeader, MessageFlags,
    POSTAMBLE_SIZE, PREAMBLE_SIZE, Postamble, Preamble, WIRE_VERSION,
};
use tensogram::{
    AggregateHashPolicy, ByteOrder, DataObjectDescriptor, DecodeOptions, Dtype, EncodeOptions,
    FrameType, GlobalMetadata, IssueCode, IssueSeverity, StreamingEncoder, TensogramError,
    TensogramFile, ValidateOptions, decode, decode_descriptors, decode_metadata, decode_object,
    decode_range, decode_with_masks, encode, message_header, objects, objects_metadata,
    validate_message,
};

mod common;

fn descriptor() -> DataObjectDescriptor {
    DataObjectDescriptor {
        obj_type: "ntensor".into(),
        ndim: 1,
        shape: vec![1],
        strides: vec![1],
        dtype: Dtype::Float32,
        byte_order: ByteOrder::native(),
        encoding: "none".into(),
        filter: "none".into(),
        compression: "none".into(),
        masks: None,
        params: Default::default(),
    }
}

fn station(name: &str) -> BTreeMap<String, Value> {
    [("station".into(), Value::Text(name.into()))].into()
}

fn message_metadata() -> GlobalMetadata {
    GlobalMetadata {
        extra: [("campaign".into(), Value::Text("winter".into()))].into(),
        ..Default::default()
    }
}

/// Stream one object per entry, preceded by station metadata where given.
fn stream_objects(
    stations: &[Option<&str>],
    options: &EncodeOptions,
) -> StreamingEncoder<Cursor<Vec<u8>>> {
    let mut stream =
        StreamingEncoder::new(Cursor::new(Vec::new()), &message_metadata(), options).unwrap();
    for name in stations {
        if let Some(name) = name {
            stream.write_preceder(station(name)).unwrap();
        }
        stream
            .write_object(&descriptor(), &1.0f32.to_ne_bytes())
            .unwrap();
    }
    stream
}

fn stream_one_object(options: &EncodeOptions) -> Vec<u8> {
    stream_objects(&[Some("test-station")], options)
        .finish()
        .unwrap()
        .into_inner()
}

/// Where the first frame of type `kind` starts, and its bytes.
fn frame_of(message: &[u8], kind: FrameType) -> (usize, Vec<u8>) {
    frames(message)
        .into_iter()
        .find_map(|(start, (actual, bytes))| (actual == kind).then_some((start, bytes)))
        .unwrap()
}

/// Give the first data-object frame a preceder naming `name`, in place of the
/// one it may have, as a producer that does not repeat preceder entries in its
/// other metadata frames would.
fn with_preceder(message: &[u8], name: &str) -> Vec<u8> {
    let payload = global_metadata_to_cbor(&GlobalMetadata {
        base: vec![station(name)],
        ..Default::default()
    })
    .unwrap();
    let mut parts: Vec<Frame> = frames(message).into_iter().map(|(_, part)| part).collect();
    let mut first_object = parts
        .iter()
        .position(|(kind, _)| *kind == FrameType::NTensorFrame)
        .unwrap();
    if parts[first_object - 1].0 == FrameType::PrecederMetadata {
        first_object -= 1;
        parts.remove(first_object);
    }
    parts.insert(first_object, frame(FrameType::PrecederMetadata, &payload));
    let out = reassemble(message, parts);
    assert_index_matches_objects(&out);
    out
}

#[track_caller]
fn assert_metadata_only_matches_full_decode(message: &[u8]) -> GlobalMetadata {
    let (full, _) = decode(message, &DecodeOptions::default()).unwrap();
    let metadata_only = decode_metadata(message).unwrap();
    assert_eq!(metadata_only.base, full.base);
    assert_eq!(metadata_only.extra, full.extra);
    assert_eq!(metadata_only.reserved, full.reserved);
    metadata_only
}

#[test]
fn streaming_metadata_only_matches_full_decode() {
    let message = stream_one_object(&EncodeOptions::default());
    let (full, _) = decode(&message, &DecodeOptions::default()).unwrap();
    assert_eq!(
        full.get_at(0, "station").unwrap().as_str(),
        Some("test-station")
    );

    let metadata_only = decode_metadata(&message).unwrap();
    assert_eq!(metadata_only.base, full.base);
}

#[test]
fn streaming_footers_are_emitted_in_wire_spec_order() {
    use FrameType::{FooterHash, FooterIndex, FooterMetadata};

    let message = stream_one_object(&EncodeOptions {
        aggregate_hash: AggregateHashPolicy::Footer,
        ..Default::default()
    });
    let footers: Vec<Frame> = frames(&message)
        .into_iter()
        .map(|(_, part)| part)
        .filter(|(kind, _)| matches!(kind, FooterHash | FooterIndex | FooterMetadata))
        .collect();
    let written: Vec<FrameType> = footers.iter().map(|(kind, _)| *kind).collect();
    assert_eq!(written, [FooterHash, FooterIndex, FooterMetadata]);

    // Readers take the order of the specification and the one streams had
    // before, metadata first.
    let body: Vec<Frame> = frames(&message)
        .into_iter()
        .map(|(_, part)| part)
        .take_while(|(kind, _)| *kind != FooterHash)
        .collect();
    for order in [
        written.as_slice(),
        &[FooterMetadata, FooterHash, FooterIndex],
    ] {
        let mut parts = body.clone();
        for kind in order {
            parts.push(footers.iter().find(|(k, _)| k == kind).unwrap().clone());
        }
        let message = reassemble(&message, parts);
        let framed = decode_message(&message).unwrap();
        assert_eq!(framed.index.unwrap().offsets.len(), 1);
        assert!(framed.hash_frame.is_some());
        assert_metadata_only_matches_full_decode(&message);
        let report = validate_message(&message, &ValidateOptions::default());
        assert!(report.issues.is_empty(), "{order:?}: {:?}", report.issues);
    }
}

#[test]
fn validate_refuses_both_metadata_frames_with_a_header_index() {
    let buffered = two_object_message();
    let (_, footer) = frame_of(&backfilled_stream(), FrameType::FooterMetadata);
    let mut parts: Vec<Frame> = frames(&buffered).into_iter().map(|(_, p)| p).collect();
    parts.push((FrameType::FooterMetadata, footer));
    let both = reassemble(&buffered, parts.clone());
    // Without its header index the same message is a valid layout.
    parts.retain(|(kind, _)| *kind != FrameType::HeaderIndex);
    let without_index = reassemble(&buffered, parts);

    let conflicts = |message: &[u8]| {
        validate_message(message, &ValidateOptions::default())
            .issues
            .into_iter()
            .filter(|issue| issue.code == IssueCode::ConflictingMetadataFrames)
            .map(|issue| issue.severity)
            .collect::<Vec<_>>()
    };
    assert_eq!(conflicts(&both), [IssueSeverity::Error]);
    assert_eq!(conflicts(&without_index), []);
    for written_by_the_library in [buffered, backfilled_stream()] {
        assert_eq!(conflicts(&written_by_the_library), []);
    }
}

#[test]
fn an_empty_hashed_stream_has_the_footer_hash_frame_its_flag_announces() {
    for aggregate_hash in [AggregateHashPolicy::Auto, AggregateHashPolicy::Footer] {
        let message = stream_objects(
            &[],
            &EncodeOptions {
                aggregate_hash,
                ..Default::default()
            },
        )
        .finish()
        .unwrap()
        .into_inner();

        assert!(message_header(&message).unwrap().has_footer_hashes());
        let framed = decode_message(&message).unwrap();
        assert!(framed.hash_frame.unwrap().hashes.is_empty());
        let report = validate_message(&message, &ValidateOptions::default());
        assert!(report.issues.is_empty(), "{:?}", report.issues);
    }
}

#[test]
fn metadata_only_covers_every_streamed_object_whatever_the_frame_options() {
    let stations = [Some("first"), None, Some("third")];
    for hashing in [true, false] {
        for aggregate_hash in [AggregateHashPolicy::None, AggregateHashPolicy::Auto] {
            let options = EncodeOptions {
                hashing,
                aggregate_hash,
                ..Default::default()
            };
            let plain = stream_objects(&stations, &options)
                .finish()
                .unwrap()
                .into_inner();
            let backfilled = stream_objects(&stations, &options)
                .finish_with_backfill()
                .unwrap()
                .into_inner();
            for message in [plain, backfilled] {
                let metadata = assert_metadata_only_matches_full_decode(&message);
                assert_eq!(metadata.base.len(), 3);
                assert!(!metadata.base[1].contains_key("station"));
            }
        }
    }
}

#[test]
fn metadata_only_merges_preceders_the_footer_frame_does_not_repeat() {
    let message = stream_objects(&[None], &EncodeOptions::default())
        .finish()
        .unwrap()
        .into_inner();
    let message = with_preceder(&message, "preceder-only");

    let metadata = assert_metadata_only_matches_full_decode(&message);
    assert_eq!(
        metadata.get_at(0, "station").unwrap().as_str(),
        Some("preceder-only")
    );
}

#[test]
fn metadata_only_merges_preceders_of_a_finished_message_without_a_footer_frame() {
    let buffered = encode(
        &message_metadata(),
        &[(&descriptor(), &1.0f32.to_ne_bytes())],
        &EncodeOptions::default(),
    )
    .unwrap();
    let message = with_preceder(&buffered, "preceder-only");

    let metadata = assert_metadata_only_matches_full_decode(&message);
    assert_eq!(
        metadata.get_at(0, "station").unwrap().as_str(),
        Some("preceder-only")
    );
}

#[test]
fn metadata_only_sees_the_end_of_a_stream_without_a_footer_frame() {
    let two_objects = with_header_base(&two_object_message(), vec![station("first")]);
    for mut message in [
        with_preceder(&two_object_message(), "preceder-only"),
        without_header_index(&two_objects),
    ] {
        // The length of a stream that was not filled in afterwards.
        message[16..PREAMBLE_SIZE].fill(0);
        let slot = message.len() - 16;
        message[slot..slot + 8].fill(0);

        let metadata = assert_metadata_only_matches_full_decode(&message);
        assert_eq!(metadata.base.len(), 2);
    }
}

#[test]
fn metadata_only_returns_the_header_frame_of_a_stream_still_being_written() {
    let message = stream_one_object(&EncodeOptions::default());
    let (header_start, header) = frame_of(&message, FrameType::HeaderMetadata);
    let header_end = (header_start + header.len()).next_multiple_of(8);
    let postamble = Postamble::read_from(&message[message.len() - POSTAMBLE_SIZE..]).unwrap();

    for written in header_end..=postamble.first_footer_offset as usize {
        let metadata = decode_metadata(&message[..written])
            .unwrap_or_else(|err| panic!("{written} bytes written: {err}"));
        assert!(metadata.base.is_empty(), "{written} bytes written");
        assert_eq!(metadata.extra, message_metadata().extra);
    }
}

#[test]
fn an_endless_frame_is_an_error_only_when_the_length_is_declared() {
    let endless = |mut message: Vec<u8>| {
        let (object_start, _) = frame_of(&message, FrameType::NTensorFrame);
        let length_slot = object_start + 8..object_start + 16;
        message[length_slot].copy_from_slice(&u64::MAX.to_be_bytes());
        assert!(decode(&message, &DecodeOptions::default()).is_err());
        message
    };

    let declared = endless(backfilled_stream());
    assert!(matches!(
        decode_metadata(&declared),
        Err(TensogramError::Framing(_))
    ));

    // A stream of unknown length may simply not have been written that far.
    let unknown = endless(stream_one_object(&EncodeOptions::default()));
    let metadata = decode_metadata(&unknown).unwrap();
    assert!(metadata.base.is_empty());
    assert_eq!(metadata.extra, message_metadata().extra);
}

#[test]
fn file_metadata_matches_full_decode_for_a_streamed_message() {
    let message = stream_one_object(&EncodeOptions::default());
    let (full, _) = decode(&message, &DecodeOptions::default()).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("stream.tgm");
    std::fs::write(&path, [message.as_slice(), &message].concat()).unwrap();

    let file = TensogramFile::open(&path).unwrap();
    assert_eq!(file.message_count().unwrap(), 2);
    for index in 0..2 {
        assert_eq!(file.decode_metadata(index).unwrap().base, full.base);
        assert_eq!(file.decode_descriptors(index).unwrap().0.base, full.base);
    }
}

#[cfg(feature = "async")]
#[tokio::test]
async fn async_file_metadata_matches_full_decode_for_a_streamed_message() {
    let message = stream_one_object(&EncodeOptions::default());
    let (full, _) = decode(&message, &DecodeOptions::default()).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("stream.tgm");
    std::fs::write(&path, &message).unwrap();

    let file = TensogramFile::open_async(&path).await.unwrap();
    assert_eq!(file.decode_metadata_async(0).await.unwrap().base, full.base);
}

/// `TensogramFile::decode_descriptors`, which reads a local message without
/// its payloads where it can, must agree with a full decode of `message`.
/// Returns that metadata.
#[track_caller]
fn assert_file_descriptors_match_full_decode(message: &[u8]) -> GlobalMetadata {
    let full = decode_descriptors(message).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("descriptors.tgm");
    // Two copies: the second one does not start at the start of the file.
    std::fs::write(&path, [message, message].concat()).unwrap();

    let file = TensogramFile::open(&path).unwrap();
    assert_eq!(file.message_count().unwrap(), 2);
    for index in 0..2 {
        let got = file.decode_descriptors(index).unwrap();
        assert_eq!(format!("{got:?}"), format!("{full:?}"), "message {index}");
    }
    full.0
}

#[test]
fn file_descriptors_match_full_decode_of_a_stream_of_unknown_length() {
    for hashing in [true, false] {
        let options = EncodeOptions {
            hashing,
            ..Default::default()
        };
        let message = stream_objects(&[None, None], &options)
            .finish()
            .unwrap()
            .into_inner();
        assert_eq!(Preamble::read_from(&message).unwrap().total_length, 0);
        let metadata = assert_file_descriptors_match_full_decode(&message);
        assert_eq!(metadata.base.len(), 2);
    }
}

#[test]
fn file_descriptors_match_full_decode_of_a_stream_of_declared_length() {
    for hashing in [true, false] {
        let options = EncodeOptions {
            hashing,
            ..Default::default()
        };
        let message = stream_objects(&[None, None], &options)
            .finish_with_backfill()
            .unwrap()
            .into_inner();
        assert_eq!(
            Preamble::read_from(&message).unwrap().total_length,
            message.len() as u64
        );
        let metadata = assert_file_descriptors_match_full_decode(&message);
        assert_eq!(metadata.base.len(), 2);
    }
}

#[test]
fn file_descriptors_match_full_decode_with_a_preceder_before_every_object() {
    let stations = [Some("first"), Some("second"), Some("third")];
    let unknown_length = stream_objects(&stations, &EncodeOptions::default())
        .finish()
        .unwrap()
        .into_inner();
    let declared_length = stream_objects(&stations, &EncodeOptions::default())
        .finish_with_backfill()
        .unwrap()
        .into_inner();

    for message in [unknown_length, declared_length] {
        let metadata = assert_file_descriptors_match_full_decode(&message);
        for (index, name) in ["first", "second", "third"].into_iter().enumerate() {
            assert_eq!(
                metadata.get_at(index, "station").unwrap().as_str(),
                Some(name)
            );
        }
    }
}

#[test]
fn file_descriptors_match_full_decode_wherever_the_hash_frames_are() {
    let data = 1.0f32.to_ne_bytes();
    for aggregate_hash in [
        AggregateHashPolicy::None,
        AggregateHashPolicy::Header,
        AggregateHashPolicy::Footer,
        AggregateHashPolicy::Both,
    ] {
        let options = EncodeOptions {
            aggregate_hash,
            ..Default::default()
        };
        let message = encode(
            &message_metadata(),
            &[(&descriptor(), &data[..]), (&descriptor(), &data[..])],
            &options,
        )
        .unwrap();
        let metadata = assert_file_descriptors_match_full_decode(&message);
        assert_eq!(metadata.base.len(), 2);
    }
}

#[test]
fn file_descriptors_take_footer_metadata_whatever_the_preamble_flags_say() {
    // Header metadata and a header index, then a footer metadata frame that
    // says something else.
    let footer = global_metadata_to_cbor(&GlobalMetadata {
        base: vec![station("from-footer")],
        ..Default::default()
    })
    .unwrap();
    let buffered = encode(
        &message_metadata(),
        &[(&descriptor(), &1.0f32.to_ne_bytes())],
        &EncodeOptions::default(),
    )
    .unwrap();
    let mut parts: Vec<Frame> = frames(&buffered).into_iter().map(|(_, p)| p).collect();
    parts.push(frame(FrameType::FooterMetadata, &footer));
    let flagged = reassemble(&buffered, parts);

    let mut preamble = Preamble::read_from(&flagged).unwrap();
    preamble.flags = MessageFlags::new(preamble.flags.bits() & !MessageFlags::FOOTER_METADATA);
    let mut preamble_bytes = Vec::new();
    preamble.write_to(&mut preamble_bytes);
    let mut unflagged = flagged.clone();
    unflagged[..PREAMBLE_SIZE].copy_from_slice(&preamble_bytes);

    for message in [flagged, unflagged] {
        let metadata = assert_file_descriptors_match_full_decode(&message);
        assert_eq!(
            metadata.get_at(0, "station").unwrap().as_str(),
            Some("from-footer")
        );
    }
}

/// A buffered message of two objects, so indexed in its header.
fn two_object_message() -> Vec<u8> {
    let data = 1.0f32.to_ne_bytes();
    encode(
        &GlobalMetadata::default(),
        &[(&descriptor(), &data[..]), (&descriptor(), &data[..])],
        &EncodeOptions::default(),
    )
    .unwrap()
}

fn without_header_index(message: &[u8]) -> Vec<u8> {
    let parts = frames(message)
        .into_iter()
        .map(|(_, part)| part)
        .filter(|(kind, _)| *kind != FrameType::HeaderIndex)
        .collect();
    reassemble(message, parts)
}

#[test]
fn metadata_only_gives_every_object_a_base_entry_like_a_full_decode() {
    let message = with_header_base(&two_object_message(), vec![station("first")]);
    assert_index_matches_objects(&message);

    for message in [without_header_index(&message), message] {
        let metadata = assert_metadata_only_matches_full_decode(&message);
        assert_eq!(metadata.base.len(), 2);
    }
}

#[test]
fn metadata_only_rejects_surplus_base_entries_like_a_full_decode() {
    let base = vec![station("a"), station("b"), station("c")];
    let message = with_header_base(&two_object_message(), base);

    for message in [without_header_index(&message), message] {
        for result in [
            decode(&message, &DecodeOptions::default()).map(|_| ()),
            decode_metadata(&message).map(|_| ()),
        ] {
            let error = result.unwrap_err().to_string();
            assert!(error.contains("base has 3 entries"), "{error}");
        }
    }
}

/// A message whose second frame declares `length` bytes and ends in `ENDF`
/// where that length says it does.
fn message_with_frame_length(kind: FrameType, length: u64) -> Vec<u8> {
    let payload = global_metadata_to_cbor(&GlobalMetadata::default()).unwrap();
    let mut body = frame(FrameType::HeaderMetadata, &payload).1;
    body.resize(body.len().next_multiple_of(8), 0);

    let mut malformed = Vec::new();
    FrameHeader {
        frame_type: kind,
        version: 1,
        flags: 0,
        total_length: length,
    }
    .write_to(&mut malformed);
    malformed.resize(32, 0);
    if length >= 20 {
        malformed[length as usize - 4..length as usize].copy_from_slice(FRAME_END);
    }
    body.extend_from_slice(&malformed);

    let total_length = (PREAMBLE_SIZE + body.len() + POSTAMBLE_SIZE) as u64;
    let mut flags = MessageFlags::default();
    flags.set(MessageFlags::HEADER_METADATA);
    // Makes a metadata-only read follow the frames past the header metadata.
    flags.set(MessageFlags::FOOTER_METADATA);
    let mut message = Vec::new();
    Preamble {
        version: WIRE_VERSION,
        flags,
        reserved: 0,
        total_length,
    }
    .write_to(&mut message);
    message.extend_from_slice(&body);
    Postamble {
        first_footer_offset: total_length - POSTAMBLE_SIZE as u64,
        total_length,
    }
    .write_to(&mut message);
    message
}

#[test]
fn frames_shorter_than_their_header_and_footer_are_framing_errors() {
    let verifying = DecodeOptions {
        verify_hash: true,
        ..Default::default()
    };
    for kind in [
        FrameType::HeaderIndex,
        FrameType::HeaderHash,
        FrameType::NTensorFrame,
    ] {
        for length in [0, 15, 16, 20, 27] {
            let message = message_with_frame_length(kind, length);
            for (reader, result) in [
                ("decode_message", decode_message(&message).map(|_| ())),
                ("verifying decode", decode(&message, &verifying).map(|_| ())),
                ("decode_metadata", decode_metadata(&message).map(|_| ())),
                (
                    "inline hashes",
                    data_object_inline_hashes(&message).map(|_| ()),
                ),
            ] {
                assert!(
                    matches!(result, Err(TensogramError::Framing(_))),
                    "{reader}, {kind:?} of {length} bytes: {result:?}"
                );
            }
        }
    }
}

#[test]
fn a_frame_of_header_and_footer_alone_is_long_enough() {
    let message = message_with_frame_length(FrameType::HeaderHash, 28);
    decode_metadata(&message).unwrap();
    assert!(data_object_inline_hashes(&message).unwrap().is_empty());
    let error = decode_message(&message).unwrap_err();
    assert!(!matches!(error, TensogramError::Framing(_)), "{error}");
}

/// Make the frame at `start` declare that it ends at `end`.
fn lengthen_frame(message: &mut [u8], start: usize, end: usize) {
    let length = (end - start) as u64;
    message[start + 8..start + 16].copy_from_slice(&length.to_be_bytes());
}

/// `first` with its `kind` frame lengthened to end `beyond` bytes past the
/// last place a frame of it may, with a copy of that frame's footer there and
/// `second` following.
fn overrun_into(first: &[u8], second: &[u8], kind: FrameType, beyond: usize) -> Vec<u8> {
    let (start, frame) = frame_of(first, kind);
    let footer = if kind == FrameType::NTensorFrame {
        &frame[frame.len() - DATA_OBJECT_FOOTER_SIZE..]
    } else {
        &frame[frame.len() - FRAME_COMMON_FOOTER_SIZE..]
    };
    let end = first.len() - POSTAMBLE_SIZE + beyond;
    let mut buffer = [first, second].concat();
    buffer[end - footer.len()..end].copy_from_slice(footer);
    lengthen_frame(&mut buffer, start, end);
    buffer
}

/// The outcome of every reader that parses the frames of a whole message.
fn full_readers(message: &[u8]) -> Vec<(&'static str, Result<(), TensogramError>)> {
    let options = DecodeOptions::default();
    let verifying = DecodeOptions {
        verify_hash: true,
        ..Default::default()
    };
    vec![
        ("decode", decode(message, &options).map(drop)),
        ("verifying decode", decode(message, &verifying).map(drop)),
        ("decode_message", decode_message(message).map(drop)),
        (
            "decode_object",
            decode_object(message, 0, &options).map(drop),
        ),
        (
            "decode_range",
            decode_range(message, 0, &[(0, 1)], &options).map(drop),
        ),
        ("decode_descriptors", decode_descriptors(message).map(drop)),
        (
            "decode_with_masks",
            decode_with_masks(message, &options).map(drop),
        ),
        ("objects", objects(message, options.clone()).map(drop)),
        ("objects_metadata", objects_metadata(message).map(drop)),
        (
            "inline hashes",
            data_object_inline_hashes(message).map(drop),
        ),
    ]
}

fn backfilled_stream() -> Vec<u8> {
    stream_objects(&[Some("test-station")], &EncodeOptions::default())
        .finish_with_backfill()
        .unwrap()
        .into_inner()
}

#[test]
fn a_frame_may_not_reach_past_the_frames_of_a_declared_length() {
    // The buffered layouts: an index frame after the header metadata, and a
    // hash frame before it.
    let buffered = two_object_message();
    let mut parts: Vec<Frame> = frames(&buffered).into_iter().map(|(_, p)| p).collect();
    let hash = parts
        .iter()
        .position(|(kind, _)| *kind == FrameType::HeaderHash)
        .unwrap();
    parts[..=hash].rotate_right(1);
    let hash_first = reassemble(&buffered, parts);
    let one_object = encode(
        &message_metadata(),
        &[(&descriptor(), &1.0f32.to_ne_bytes())],
        &EncodeOptions::default(),
    )
    .unwrap();
    let streamed = backfilled_stream();

    // `false` where the header index answers a metadata-only read, which
    // then never reaches the lengthened frame.
    let cases = [
        (&buffered, FrameType::HeaderIndex, true),
        (&hash_first, FrameType::HeaderHash, true),
        (&one_object, FrameType::NTensorFrame, false),
        (&streamed, FrameType::NTensorFrame, true),
    ];
    for (first, kind, metadata_only_reads_it) in cases {
        // Into its own postamble, and into the message that follows.
        for beyond in [8, POSTAMBLE_SIZE + 40] {
            let buffer = overrun_into(first, &streamed, kind, beyond);
            // The whole buffer, the first message alone, and a buffer that
            // stops before the message does.
            for length in [buffer.len(), first.len(), first.len() - 8] {
                let message = &buffer[..length];
                let mut results = full_readers(message);
                if metadata_only_reads_it {
                    results.push(("decode_metadata", decode_metadata(message).map(drop)));
                }
                for (reader, result) in results {
                    assert!(
                        matches!(result, Err(TensogramError::Framing(_))),
                        "{reader}: {kind:?}, {beyond} beyond, {length} bytes: {result:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_stream_of_unknown_length_does_not_read_the_message_that_follows() {
    let first = stream_one_object(&EncodeOptions::default());
    let second = {
        let metadata = GlobalMetadata {
            extra: [("campaign".into(), Value::Text("summer".into()))].into(),
            ..Default::default()
        };
        let mut stream =
            StreamingEncoder::new(Vec::new(), &metadata, &EncodeOptions::default()).unwrap();
        stream
            .write_object(&descriptor(), &1.0f32.to_ne_bytes())
            .unwrap();
        stream.finish().unwrap()
    };
    let (object_start, _) = frame_of(&first, FrameType::NTensorFrame);
    let (second_header, _) = frame_of(&second, FrameType::HeaderMetadata);
    let (second_footer, _) = frame_of(&second, FrameType::FooterMetadata);

    // Ends in its own postamble, and at places inside the second message.
    for end in [
        first.len() - 16,
        first.len(),
        first.len() + second_header,
        first.len() + second_footer,
    ] {
        let mut buffer = [first.as_slice(), &second].concat();
        lengthen_frame(&mut buffer, object_start, end);
        let metadata = decode_metadata(&buffer).unwrap();
        assert!(metadata.base.is_empty(), "ends at {end}");
        assert_eq!(metadata.extra, message_metadata().extra, "ends at {end}");
    }
}

/// A stream cut off inside an object's payload, the payload ending in `tail`.
fn cut_after_payload_ending_in(tail: &[u8]) -> Vec<u8> {
    let mut payload = vec![7u8; 64];
    payload[64 - tail.len()..].copy_from_slice(tail);
    let descriptor = DataObjectDescriptor {
        dtype: Dtype::Uint8,
        shape: vec![64],
        ..descriptor()
    };
    let mut stream =
        StreamingEncoder::new(Vec::new(), &message_metadata(), &EncodeOptions::default()).unwrap();
    stream.write_object(&descriptor, &payload).unwrap();
    let message = stream.finish().unwrap();
    let (object_start, _) = frame_of(&message, FrameType::NTensorFrame);
    message[..object_start + 16 + payload.len()].to_vec()
}

#[test]
fn a_stream_cut_after_the_end_magic_in_a_payload_is_still_unfinished() {
    let mut postamble = Vec::new();
    Postamble {
        first_footer_offset: PREAMBLE_SIZE as u64,
        total_length: 0,
    }
    .write_to(&mut postamble);

    for tail in [&postamble[16..], &postamble[..]] {
        let partial = cut_after_payload_ending_in(tail);
        assert!(partial.ends_with(tail));
        let metadata = decode_metadata(&partial).unwrap();
        assert!(metadata.base.is_empty());
        assert_eq!(metadata.extra, message_metadata().extra);
    }
}

#[test]
fn a_finished_stream_cut_anywhere_gives_header_or_complete_metadata() {
    let stations = [Some("first"), None];
    let unknown_length = stream_objects(&stations, &EncodeOptions::default())
        .finish()
        .unwrap()
        .into_inner();
    let declared_length = stream_objects(&stations, &EncodeOptions::default())
        .finish_with_backfill()
        .unwrap()
        .into_inner();

    for message in [unknown_length, declared_length] {
        let full = assert_metadata_only_matches_full_decode(&message);
        let (header_start, header) = frame_of(&message, FrameType::HeaderMetadata);
        let (footer_start, footer) = frame_of(&message, FrameType::FooterMetadata);
        let header_end = header_start + header.len();
        let footer_end = footer_start + footer.len();

        for length in 0..=message.len() {
            match decode_metadata(&message[..length]) {
                Ok(metadata) if length >= footer_end => {
                    assert_eq!(metadata.base, full.base, "{length} bytes");
                }
                Ok(metadata) => {
                    assert!(length >= header_end, "{length} bytes");
                    assert!(metadata.base.is_empty(), "{length} bytes");
                    assert_eq!(metadata.extra, message_metadata().extra);
                }
                Err(error) => assert!(length < header_end, "{length} bytes: {error}"),
            }
        }
    }
}
