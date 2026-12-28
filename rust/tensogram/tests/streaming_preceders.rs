// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! A streamed message has a preceder metadata frame before every data object,
//! so its `PRECEDER_METADATA` flag is true.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::io::{self, Cursor, Write};
use std::rc::Rc;

use ciborium::Value;
use tensogram::framing::decode_message;
use tensogram::metadata::cbor_to_global_metadata;
use tensogram::wire::{POSTAMBLE_SIZE, Postamble};
use tensogram::{
    ByteOrder, DataObjectDescriptor, DecodeOptions, Dtype, EncodeOptions, FrameInfo, FrameType,
    GlobalMetadata, IssueCode, IssueSeverity, RESERVED_KEY, StreamingEncoder, TensogramError,
    TensogramFile, ValidateOptions, decode, decode_metadata, frames, message_header,
    validate_message,
};

type Entry = BTreeMap<String, Value>;

/// A stream written by the published 0.24.0 package: two objects, the flag
/// set and no preceder frame.
const STREAM_0_24_0: &[u8] = include_bytes!("fixtures/stream_0.24.0.tgm");

fn descriptor(length: u64) -> DataObjectDescriptor {
    DataObjectDescriptor {
        obj_type: "ntensor".into(),
        ndim: 1,
        shape: vec![length],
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

fn values(length: u64, value: f32) -> Vec<u8> {
    (0..length).flat_map(|_| value.to_ne_bytes()).collect()
}

fn station(name: &str) -> Entry {
    [("station".into(), Value::Text(name.into()))].into()
}

/// The `_reserved_` map the library gives an object of `descriptor(length)`,
/// its keys in the canonical order.
fn tensor_of(length: u64) -> Value {
    let text = |s: &str| Value::Text(s.into());
    let integers = |n: u64| Value::Array(vec![Value::Integer(n.into())]);
    Value::Map(vec![(
        text("tensor"),
        Value::Map(vec![
            (text("ndim"), Value::Integer(1.into())),
            (text("dtype"), text("float32")),
            (text("shape"), integers(length)),
            (text("strides"), integers(1)),
        ]),
    )])
}

fn walk(message: &[u8]) -> Vec<FrameInfo<'_>> {
    frames(message).unwrap().map(|f| f.unwrap()).collect()
}

/// The entry of the preceder directly before each data object of `message`,
/// which must be all the preceders there are.
#[track_caller]
fn preceder_entries(message: &[u8]) -> Vec<Entry> {
    let frames = walk(message);
    let count = |kind| frames.iter().filter(|f| f.frame_type == kind).count();
    assert_eq!(
        count(FrameType::PrecederMetadata),
        count(FrameType::NTensorFrame)
    );
    frames
        .iter()
        .enumerate()
        .filter(|(_, f)| f.frame_type == FrameType::NTensorFrame)
        .map(|(i, _)| {
            let before = &frames[i - 1];
            assert_eq!(before.frame_type, FrameType::PrecederMetadata);
            assert!(before.has_hash());
            let meta = cbor_to_global_metadata(before.payload).unwrap();
            assert_eq!(meta.base.len(), 1);
            assert!(meta.reserved.is_empty() && meta.extra.is_empty());
            meta.base.into_iter().next().unwrap()
        })
        .collect()
}

/// One object for each way of writing one, with and without caller metadata.
fn write_every_way<W: Write>(encoder: &mut StreamingEncoder<W>) {
    encoder.write_preceder(station("first")).unwrap();
    encoder
        .write_object(&descriptor(1), &values(1, 1.0))
        .unwrap();
    encoder
        .write_object(&descriptor(2), &values(2, 2.0))
        .unwrap();
    encoder.write_preceder(station("third")).unwrap();
    encoder
        .write_object_pre_encoded(&descriptor(3), &values(3, 3.0))
        .unwrap();
    encoder
        .write_object_pre_encoded(&descriptor(4), &values(4, 4.0))
        .unwrap();
}

const STATIONS_OF_EVERY_WAY: [Option<&str>; 4] = [Some("first"), None, Some("third"), None];

#[test]
fn every_streamed_object_has_a_preceder_describing_its_tensor() {
    // A header entry is the message's, not the preceder's.
    let global = GlobalMetadata {
        base: vec![[("origin".into(), Value::Text("header".into()))].into()],
        ..Default::default()
    };
    let mut encoder =
        StreamingEncoder::new(Cursor::new(Vec::new()), &global, &EncodeOptions::default()).unwrap();
    write_every_way(&mut encoder);
    let message = encoder.finish().unwrap().into_inner();

    let preceders = preceder_entries(&message);
    let expected: Vec<Entry> = STATIONS_OF_EVERY_WAY
        .iter()
        .zip(1..)
        .map(|(name, length)| {
            let mut entry = name.map(station).unwrap_or_default();
            entry.insert(RESERVED_KEY.into(), tensor_of(length));
            entry
        })
        .collect();
    assert_eq!(preceders, expected);

    // What is read back is what the same calls gave without the preceders
    // the library adds: the caller's entries and the tensor descriptions.
    let mut base = expected;
    base[0].insert("origin".into(), Value::Text("header".into()));
    let (meta, objects) = decode(&message, &DecodeOptions::default()).unwrap();
    assert_eq!(meta.base, base);
    assert_eq!(decode_metadata(&message).unwrap().base, base);
    for ((_, data), length) in objects.iter().zip(1..) {
        assert_eq!(*data, values(length, length as f32));
    }

    assert!(message_header(&message).unwrap().has_preceder_metadata());
    let report = validate_message(&message, &ValidateOptions::default());
    assert!(report.issues.is_empty(), "{:?}", report.issues);
}

/// An output the test can watch, which fails once it holds `room` bytes.
#[derive(Clone)]
struct Sink {
    written: Rc<RefCell<Vec<u8>>>,
    room: Rc<Cell<usize>>,
}

impl Sink {
    fn new() -> Self {
        Sink {
            written: Rc::default(),
            room: Rc::new(Cell::new(usize::MAX)),
        }
    }

    fn len(&self) -> usize {
        self.written.borrow().len()
    }
}

impl Write for Sink {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let free = self.room.get().saturating_sub(self.len());
        if free == 0 {
            return Err(io::Error::other("the output is full"));
        }
        let taken = free.min(buf.len());
        self.written.borrow_mut().extend_from_slice(&buf[..taken]);
        Ok(taken)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn open(sink: &Sink) -> StreamingEncoder<Sink> {
    StreamingEncoder::new(
        sink.clone(),
        &GlobalMetadata::default(),
        &EncodeOptions::default(),
    )
    .unwrap()
}

#[test]
fn a_preceder_goes_out_with_its_object() {
    let sink = Sink::new();
    let mut encoder = open(&sink);
    let before = sink.len();

    encoder.write_preceder(station("held")).unwrap();
    assert_eq!(sink.len(), before);
    assert_eq!(encoder.bytes_written(), before as u64);

    encoder
        .write_object(&descriptor(1), &values(1, 1.0))
        .unwrap();
    assert!(sink.len() > before);
    assert_eq!(encoder.bytes_written(), sink.len() as u64);
}

#[test]
fn an_object_that_fails_validation_writes_nothing_and_keeps_the_preceder() {
    let sink = Sink::new();
    let mut encoder = open(&sink);
    encoder.write_preceder(station("kept")).unwrap();
    let before = sink.len();

    let unknown_compression = DataObjectDescriptor {
        compression: "nonesuch".into(),
        ..descriptor(1)
    };
    let failures = [
        // The data does not fit the shape.
        encoder.write_object(&descriptor(2), &values(1, 1.0)),
        // NaN is refused without a mask.
        encoder.write_object(&descriptor(1), &values(1, f32::NAN)),
        // The pipeline cannot be built.
        encoder.write_object(&unknown_compression, &values(1, 1.0)),
        encoder.write_object_pre_encoded(&unknown_compression, &values(1, 1.0)),
    ];
    for failure in failures {
        assert!(failure.is_err());
    }
    assert_eq!(sink.len(), before);
    assert_eq!(encoder.bytes_written(), before as u64);
    assert_eq!(encoder.object_count(), 0);
    // Still held: a second one is refused.
    assert!(encoder.write_preceder(station("other")).is_err());

    encoder
        .write_object(&descriptor(1), &values(1, 1.0))
        .unwrap();
    encoder.finish().unwrap();
    let preceders = preceder_entries(&sink.written.borrow());
    assert_eq!(preceders.len(), 1);
    assert_eq!(preceders[0]["station"], Value::Text("kept".into()));
}

#[test]
fn a_held_preceder_without_an_object_stops_the_finish_and_is_kept() {
    let mut encoder = StreamingEncoder::new(
        Cursor::new(Vec::new()),
        &GlobalMetadata::default(),
        &EncodeOptions::default(),
    )
    .unwrap();
    encoder.write_preceder(station("late")).unwrap();
    let before = encoder.bytes_written();

    let error = encoder.finish_and_reset().unwrap_err().to_string();
    assert!(error.contains("dangling PrecederMetadata"), "{error}");
    assert_eq!(encoder.bytes_written(), before);

    encoder
        .write_object(&descriptor(1), &values(1, 1.0))
        .unwrap();
    let message = encoder.finish_and_reset().unwrap();
    assert_eq!(
        preceder_entries(&message)[0]["station"],
        Value::Text("late".into())
    );
}

#[track_caller]
fn assert_refused<T>(result: Result<T, TensogramError>) {
    let error = result.map(drop).unwrap_err().to_string();
    assert!(error.contains("cannot be used any further"), "{error}");
}

#[test]
fn an_output_that_fails_half_way_makes_the_encoder_unusable() {
    // Where the parts of the first object go.
    let sink = Sink::new();
    let mut encoder = open(&sink);
    let start = sink.len();
    encoder.write_preceder(station("torn")).unwrap();
    encoder
        .write_object(&descriptor(1), &values(1, 1.0))
        .unwrap();
    encoder.finish().unwrap();
    let message = sink.written.borrow().clone();
    let body: Vec<(usize, usize)> = walk(&message)
        .iter()
        .filter(|f| {
            matches!(
                f.frame_type,
                FrameType::PrecederMetadata | FrameType::NTensorFrame
            )
        })
        .map(|f| (f.offset, f.offset + f.length))
        .collect();
    let [(preceder, preceder_end), (object, object_end)] = body[..] else {
        panic!("one preceder and one object: {body:?}");
    };
    assert_eq!(preceder, start);
    assert!(!object_end.is_multiple_of(8), "needs padding to cut");

    // Inside the preceder, between the two, inside the object, in its padding.
    for room in [
        preceder + 4,
        preceder_end.next_multiple_of(8),
        object + 20,
        object_end,
    ] {
        let sink = Sink::new();
        let mut encoder = open(&sink);
        encoder.write_preceder(station("torn")).unwrap();
        sink.room.set(room);
        let error = encoder.write_object(&descriptor(1), &values(1, 1.0));
        assert!(matches!(error, Err(TensogramError::Io(_))), "{error:?}");
        assert_eq!(encoder.object_count(), 0);

        // The output has room again, yet nothing more may go into it.
        sink.room.set(usize::MAX);
        assert_refused(encoder.write_preceder(station("next")));
        assert_refused(encoder.write_object(&descriptor(1), &values(1, 1.0)));
        assert_refused(encoder.write_object_pre_encoded(&descriptor(1), &values(1, 1.0)));
        assert_refused(encoder.set_footer_metadata(station("late")));
        assert_refused(encoder.finish());
        assert_eq!(sink.len(), room);
    }
}

/// Message metadata with a `base` entry for each of two objects.
fn two_entries() -> GlobalMetadata {
    GlobalMetadata {
        base: ["first", "second"].into_iter().map(station).collect(),
        ..Default::default()
    }
}

#[track_caller]
fn assert_surplus_base(result: Result<(), TensogramError>, objects: usize) {
    let expected = format!("2 entries but the stream has {objects} data objects");
    assert!(
        matches!(&result, Err(TensogramError::Metadata(m)) if m.contains(&expected)),
        "{result:?}"
    );
}

#[test]
fn a_stream_with_more_base_entries_than_objects_is_not_finished() {
    for objects in [0, 1] {
        for backfill in [false, true] {
            let mut output = Cursor::new(Vec::new());
            let mut encoder =
                StreamingEncoder::new(&mut output, &two_entries(), &EncodeOptions::default())
                    .unwrap();
            for _ in 0..objects {
                encoder
                    .write_object(&descriptor(1), &values(1, 1.0))
                    .unwrap();
            }
            let written = encoder.bytes_written();
            let result = if backfill {
                encoder.finish_with_backfill().map(drop)
            } else {
                encoder.finish().map(drop)
            };
            assert_surplus_base(result, objects);
            assert_eq!(output.into_inner().len() as u64, written);
        }
    }
}

#[test]
fn a_refused_reset_leaves_the_encoder_to_write_the_missing_objects() {
    for backfill in [false, true] {
        let mut encoder = StreamingEncoder::new(
            Cursor::new(Vec::new()),
            &two_entries(),
            &EncodeOptions::default(),
        )
        .unwrap();
        for objects in [0, 1] {
            if objects == 1 {
                encoder
                    .write_object(&descriptor(1), &values(1, 1.0))
                    .unwrap();
            }
            let written = encoder.bytes_written();
            let result = if backfill {
                encoder.finish_and_reset_with_backfill()
            } else {
                encoder.finish_and_reset()
            };
            assert_surplus_base(result.map(drop), objects);
            assert_eq!(encoder.bytes_written(), written);
            assert_eq!(encoder.object_count(), objects);
        }
        encoder
            .write_object(&descriptor(1), &values(1, 2.0))
            .unwrap();
        let message = if backfill {
            encoder.finish_and_reset_with_backfill()
        } else {
            encoder.finish_and_reset()
        }
        .unwrap();

        assert_eq!(
            decode_message(&message)
                .unwrap()
                .index
                .unwrap()
                .offsets
                .len(),
            2
        );
        let (meta, data) = decode(&message, &DecodeOptions::default()).unwrap();
        assert_eq!(meta.base[0]["station"], Value::Text("first".into()));
        assert_eq!(meta.base[1]["station"], Value::Text("second".into()));
        assert_eq!(data[1].1, values(1, 2.0));
        let report = validate_message(&message, &ValidateOptions::default());
        assert!(report.issues.is_empty(), "{:?}", report.issues);
    }
}

#[test]
fn index_and_lengths_cover_the_object_frames_alone() {
    for backfill in [false, true] {
        let mut encoder = StreamingEncoder::new(
            Cursor::new(Vec::new()),
            &GlobalMetadata::default(),
            &EncodeOptions::default(),
        )
        .unwrap();
        write_every_way(&mut encoder);
        let message = if backfill {
            encoder.finish_with_backfill()
        } else {
            encoder.finish()
        }
        .unwrap()
        .into_inner();

        let frames = walk(&message);
        let objects: Vec<&FrameInfo> = frames
            .iter()
            .filter(|f| f.frame_type == FrameType::NTensorFrame)
            .collect();
        let index = decode_message(&message).unwrap().index.unwrap();
        let offsets: Vec<u64> = objects.iter().map(|f| f.offset as u64).collect();
        let lengths: Vec<u64> = objects.iter().map(|f| f.length as u64).collect();
        assert_eq!(index.offsets, offsets);
        assert_eq!(index.lengths, lengths);

        let footer = frames
            .iter()
            .find(|f| f.frame_type == FrameType::FooterHash)
            .unwrap();
        let postamble = Postamble::read_from(&message[message.len() - POSTAMBLE_SIZE..]).unwrap();
        assert_eq!(postamble.first_footer_offset, footer.offset as u64);
        let length = if backfill { message.len() as u64 } else { 0 };
        assert_eq!(postamble.total_length, length);
        assert_eq!(message_header(&message).unwrap().total_length, length);
    }
}

#[test]
fn a_file_of_reset_streams_gives_back_each_object_and_its_metadata() {
    let mut encoder = StreamingEncoder::new(
        Cursor::new(Vec::new()),
        &GlobalMetadata::default(),
        &EncodeOptions::default(),
    )
    .unwrap();
    let mut file = Vec::new();
    for _ in 0..3 {
        write_every_way(&mut encoder);
        let message = encoder.finish_and_reset_with_backfill().unwrap();
        assert_eq!(preceder_entries(&message).len(), 4);
        let report = validate_message(&message, &ValidateOptions::default());
        assert!(report.issues.is_empty(), "{:?}", report.issues);
        file.extend(message);
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("streams.tgm");
    std::fs::write(&path, file).unwrap();

    let file = TensogramFile::open(&path).unwrap();
    assert_eq!(file.message_count().unwrap(), 3);
    for message in 0..3 {
        for (object, length) in (1..=4).enumerate() {
            let (meta, desc, data) = file
                .decode_object(message, object, &DecodeOptions::default())
                .unwrap();
            assert_eq!(desc.shape, vec![length]);
            assert_eq!(data, values(length, length as f32));
            assert_eq!(
                meta.base[object].get("station").cloned(),
                STATIONS_OF_EVERY_WAY[object].map(|name| Value::Text(name.into()))
            );
        }
    }
}

#[test]
fn a_stream_of_0_24_0_still_decodes_and_is_reported_as_faulty() {
    assert!(
        message_header(STREAM_0_24_0)
            .unwrap()
            .has_preceder_metadata()
    );
    assert!(
        walk(STREAM_0_24_0)
            .iter()
            .all(|f| f.frame_type != FrameType::PrecederMetadata)
    );

    let (meta, objects) = decode(STREAM_0_24_0, &DecodeOptions::default()).unwrap();
    assert_eq!(meta.base, decode_metadata(STREAM_0_24_0).unwrap().base);
    let names: Vec<_> = meta
        .base
        .iter()
        .map(|entry| entry["name"].clone())
        .collect();
    assert_eq!(
        names,
        [Value::Text("first".into()), Value::Text("second".into())]
    );
    let little =
        |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_ne_bytes()).collect() };
    assert_eq!(objects[0].1, little(&[1.0, 2.0, 3.0, 4.0]));
    assert_eq!(objects[1].1, little(&[5.0, 6.0]));

    let report = validate_message(STREAM_0_24_0, &ValidateOptions::default());
    let [issue] = &report.issues[..] else {
        panic!("one finding: {:?}", report.issues);
    };
    assert_eq!(issue.code, IssueCode::FlagMismatch);
    assert_eq!(issue.severity, IssueSeverity::Error);
    assert_eq!(issue.object_index, Some(0));
}
