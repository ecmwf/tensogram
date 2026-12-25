// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! Every partial read of szip data returns the values of the complete read,
//! whether or not the `szip_block_offsets` of the object are right.
//!
//! libaec records an offset too early when the interval before ends in zero
//! blocks and one block that is not, and releases up to 0.24.0 wrote it so.
//! Offsets are trusted only where the frame header says that they are exact.

#![cfg(any(feature = "szip", feature = "szip-pure"))]

use std::collections::BTreeMap;

use ciborium::Value;
use tensogram::decode::decode_range_from_frame;
use tensogram::framing::{self, EncodedObject, HashFramePolicy};
use tensogram::streaming::StreamingEncoder;
use tensogram::wire::{DataObjectFlags, FrameHeader};
use tensogram::{
    ByteOrder, CompressionBackend, DataObjectDescriptor, DecodeOptions, Dtype, EncodeOptions,
    GlobalMetadata, IssueCode, IssueSeverity, TensogramFile, ValidateOptions, ValidationIssue,
    decode, decode_descriptors, decode_object, decode_range, decode_range_from_payload, encode,
    encode_pre_encoded, validate_message,
};

const OFFSETS: &str = "szip_block_offsets";
/// The parameter that stands for the header bit until a frame is written.
const EXACT: &str = "szip_block_offsets_exact";

/// The two szip libraries, when both are built in.
fn backends() -> &'static [CompressionBackend] {
    if cfg!(all(feature = "szip", feature = "szip-pure")) {
        &[CompressionBackend::Ffi, CompressionBackend::Pure]
    } else {
        &[CompressionBackend::Auto]
    }
}

fn descriptor(
    dtype: Dtype,
    len: u64,
    rsi: u64,
    block_size: u64,
    flags: u64,
) -> DataObjectDescriptor {
    let params = [
        ("szip_rsi", rsi),
        ("szip_block_size", block_size),
        ("szip_flags", flags),
    ];
    DataObjectDescriptor {
        obj_type: "ntensor".to_string(),
        ndim: 1,
        shape: vec![len],
        strides: vec![1],
        dtype,
        byte_order: ByteOrder::native(),
        encoding: "none".to_string(),
        filter: "none".to_string(),
        compression: "szip".to_string(),
        params: params
            .into_iter()
            .map(|(k, v)| (k.to_string(), Value::Integer(v.into())))
            .collect::<BTreeMap<_, _>>(),
        masks: None,
    }
}

/// Integers as the bytes of `dtype`.
fn bytes(dtype: Dtype, values: &[u32]) -> Vec<u8> {
    match dtype {
        Dtype::Uint8 => values.iter().map(|&v| v as u8).collect(),
        Dtype::Uint16 => values
            .iter()
            .flat_map(|&v| (v as u16).to_ne_bytes())
            .collect(),
        Dtype::Uint32 => values.iter().flat_map(|v| v.to_ne_bytes()).collect(),
        other => panic!("{other}"),
    }
}

fn encode_one(
    desc: &DataObjectDescriptor,
    data: &[u8],
    backend: CompressionBackend,
    streaming: bool,
) -> Vec<u8> {
    let options = EncodeOptions {
        compression_backend: backend,
        ..Default::default()
    };
    let meta = GlobalMetadata::default();
    if streaming {
        let mut encoder = StreamingEncoder::new(Vec::new(), &meta, &options).unwrap();
        encoder.write_object(desc, data).unwrap();
        encoder.finish().unwrap()
    } else {
        encode(&meta, &[(desc, data)], &options).unwrap()
    }
}

/// The descriptor of the first object, and its payload with the masks after
/// the encoded values.
fn parts(message: &[u8]) -> (DataObjectDescriptor, Vec<u8>) {
    let decoded = framing::decode_message(message).unwrap();
    let (desc, payload, masks, _) = &decoded.objects[0];
    (desc.clone(), [*payload, *masks].concat())
}

/// The bytes of the data object frame of the object at `index`.
fn frame_of(message: &[u8], index: usize) -> &[u8] {
    let frame = tensogram::frames(message)
        .unwrap()
        .map(Result::unwrap)
        .filter(|frame| frame.frame_type.is_data_object())
        .nth(index)
        .expect("an object frame");
    &message[frame.offset..frame.offset + frame.length]
}

/// For every object, whether the header of its frame says that the offsets are
/// exact.
fn marks(message: &[u8]) -> Vec<bool> {
    tensogram::frames(message)
        .unwrap()
        .map(Result::unwrap)
        .filter(|frame| frame.frame_type.is_data_object())
        .map(|frame| frame.flags & DataObjectFlags::SZIP_OFFSETS_EXACT != 0)
        .collect()
}

fn offsets(desc: &DataObjectDescriptor) -> Vec<u64> {
    let Some(Value::Array(offsets)) = desc.params.get(OFFSETS) else {
        panic!("no offsets: {:?}", desc.params);
    };
    offsets
        .iter()
        .map(|o| u64::try_from(o.as_integer().unwrap()).unwrap())
        .collect()
}

fn set_offsets(desc: &mut DataObjectDescriptor, offsets: &[u64]) {
    desc.params.insert(
        OFFSETS.to_string(),
        Value::Array(offsets.iter().map(|&o| Value::Integer(o.into())).collect()),
    );
}

/// Offsets that are wrong for every interval but the first, as early as a
/// libaec one can be and more.
fn too_early(offsets: &[u64]) -> Vec<u64> {
    offsets
        .iter()
        .enumerate()
        .map(|(i, &o)| if i == 0 { 0 } else { o - 3 })
        .collect()
}

/// The same object with these descriptor and bytes, as a caller of
/// `encode_pre_encoded` writes it.
fn pre_encoded(desc: &DataObjectDescriptor, payload: &[u8], streaming: bool) -> Vec<u8> {
    let meta = GlobalMetadata::default();
    let options = EncodeOptions::default();
    if streaming {
        let mut encoder = StreamingEncoder::new(Vec::new(), &meta, &options).unwrap();
        encoder.write_object_pre_encoded(desc, payload).unwrap();
        encoder.finish().unwrap()
    } else {
        encode_pre_encoded(&meta, &[(desc, payload)], &options).unwrap()
    }
}

/// A message holding `payload` under `desc`, written without any check.
fn message_of(desc: &DataObjectDescriptor, payload: &[u8]) -> Vec<u8> {
    framing::encode_message(
        &GlobalMetadata::default(),
        &[EncodedObject {
            descriptor: desc.clone(),
            encoded_payload: payload.to_vec(),
        }],
        true,
        HashFramePolicy::default(),
    )
    .unwrap()
}

/// The message with no mark, and `change` made to its offsets.
fn unmarked(message: &[u8], change: impl Fn(&[u64]) -> Vec<u64>) -> Vec<u8> {
    let (mut desc, payload) = parts(message);
    let changed = change(&offsets(&desc));
    set_offsets(&mut desc, &changed);
    let message = message_of(&desc, &payload);
    assert_eq!(marks(&message), [false]);
    message
}

/// Require every one of `ranges` to be that part of `full`, alone, all in one
/// call, and in the reverse order, with both readers.
fn check_ranges(message: &[u8], full: &[u8], width: usize, ranges: &[(u64, u64)], what: &str) {
    let part = |&(offset, count): &(u64, u64)| {
        full[offset as usize * width..(offset + count) as usize * width].to_vec()
    };
    let reversed: Vec<(u64, u64)> = ranges.iter().rev().copied().collect();
    for &backend in backends() {
        let options = DecodeOptions {
            compression_backend: backend,
            ..Default::default()
        };
        for range in ranges {
            let (_, read) = decode_range(message, 0, &[*range], &options).unwrap();
            assert!(read[0] == part(range), "{what}: {backend:?} {range:?}");
        }
        for together in [ranges, &reversed] {
            let (_, read) = decode_range(message, 0, together, &options).unwrap();
            for (range, read) in together.iter().zip(read) {
                assert!(read == part(range), "{what}: {backend:?} {range:?} of many");
            }
        }
    }
}

/// Ranges at every limit of intervals of `interval` elements.
fn limits(len: u64, interval: u64) -> Vec<(u64, u64)> {
    let mut ranges = vec![(0, len), (len - 1, 1), (len, 0)];
    for start in (0..len).step_by(interval as usize) {
        for offset in [start.saturating_sub(1), start, start + 1] {
            for count in [1, interval, interval + 1] {
                if offset + count <= len {
                    ranges.push((offset, count));
                }
            }
        }
    }
    ranges
}

fn complete(message: &[u8], backend: CompressionBackend) -> Vec<u8> {
    let options = DecodeOptions {
        compression_backend: backend,
        ..Default::default()
    };
    decode(message, &options).unwrap().1.remove(0).1
}

fn issues(message: &[u8]) -> Vec<ValidationIssue> {
    validate_message(message, &ValidateOptions::default()).issues
}

/// The severity of the report on the block offsets, if there is one.
fn offsets_issue(message: &[u8]) -> Option<(IssueSeverity, String)> {
    let found = issues(message);
    let mut found = found
        .iter()
        .filter(|issue| issue.code == IssueCode::SzipBlockOffsetsWrong);
    let issue = found.next()?;
    assert!(found.next().is_none(), "one report for each object");
    Some((issue.severity, issue.description.clone()))
}

fn xorshift(seed: u32) -> impl FnMut(u32) -> u32 {
    let mut state = seed.wrapping_mul(0x9e37_79b9) | 1;
    move |below| {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state % below
    }
}

/// Values in runs: constant, or noise.
fn piecewise(random: &mut impl FnMut(u32) -> u32, len: usize, longest: u32, top: u32) -> Vec<u32> {
    let mut values = Vec::with_capacity(len);
    while values.len() < len {
        let run = 1 + random(longest) as usize;
        let value = random(top);
        if random(2) == 0 {
            values.extend(std::iter::repeat_n(value, run));
        } else {
            values.extend((0..run).map(|_| random(top)));
        }
    }
    values.truncate(len);
    values
}

#[test]
fn every_range_of_random_piecewise_constant_fields() {
    let mut random = xorshift(7);
    for round in 0..150 {
        let dtype = [Dtype::Uint8, Dtype::Uint16, Dtype::Uint32][random(3) as usize];
        let block_size = [8, 16][random(2) as usize];
        let rsi = [1, 2, 4, 66][random(4) as usize];
        let flags = [0, 8, 8, 8][random(4) as usize];
        let len = 1 + random(1200) as usize;
        let width = dtype.byte_width();
        let top = if width == 4 {
            u32::MAX
        } else {
            1 << (8 * width)
        };
        let values = piecewise(&mut random, len, 4 * block_size, top);
        let data = bytes(dtype, &values);
        let desc = descriptor(dtype, len as u64, rsi.into(), block_size.into(), flags);
        let interval = u64::from(rsi * block_size);
        let ranges: Vec<(u64, u64)> = (0..12)
            .map(|_| {
                let offset = random(len as u32);
                (offset.into(), (1 + random(len as u32 - offset)).into())
            })
            .chain(limits(len as u64, interval).into_iter().skip(1).take(9))
            .collect();
        for &writer in backends() {
            let what = format!("round {round}: {dtype} {block_size} x {rsi}, {flags}, {writer:?}");
            let message = encode_one(&desc, &data, writer, round % 5 == 0);
            assert!(complete(&message, writer) == data, "{what}");
            check_ranges(&message, &data, width, &ranges, &what);
            check_ranges(
                &unmarked(&message, <[u64]>::to_vec),
                &data,
                width,
                &ranges,
                &what,
            );
        }
    }
}

/// Packed values, in the encoding whose values fill their bytes and in the one
/// whose values do not.
#[test]
fn every_range_of_packed_values() {
    let values: Vec<f64> = {
        let mut random = xorshift(3);
        piecewise(&mut random, 700, 40, 4000)
            .into_iter()
            .map(f64::from)
            .collect()
    };
    let data: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
    for bits in [12u64, 16, 24] {
        let mut desc = descriptor(Dtype::Float64, 700, 4, 16, 8);
        desc.encoding = "simple_packing".to_string();
        desc.params
            .insert("sp_bits_per_value".to_string(), Value::Integer(bits.into()));
        for &writer in backends() {
            let message = encode_one(&desc, &data, writer, false);
            let full = complete(&message, writer);
            assert_eq!(marks(&message), [true], "{bits}");
            assert!(!parts(&message).0.params.contains_key(EXACT), "{bits}");
            let what = format!("{bits} bits, {writer:?}");
            check_ranges(&message, &full, 8, &limits(700, 64), &what);
            assert!(offsets_issue(&message).is_none(), "{what}");
            // `simple_packing_aligned` as any other encoding.
            let message = unmarked(&message, too_early);
            check_ranges(&message, &full, 8, &limits(700, 64), &what);
        }
    }
}

/// 400 whole numbers in runs, packed to 16 bits with a step of 1 and stored in
/// intervals of 32: values that are read back as they are, and whose encoded
/// bytes `encode_pre_encoded` takes.
fn sample() -> (DataObjectDescriptor, Vec<u8>) {
    let mut random = xorshift(11);
    let data = piecewise(&mut random, 400, 30, 60_000)
        .into_iter()
        .flat_map(|v| f64::from(v).to_ne_bytes())
        .collect();
    let mut desc = descriptor(Dtype::Float64, 400, 4, 8, 8);
    desc.encoding = "simple_packing".to_string();
    for (key, value) in [
        ("sp_reference_value", Value::Float(0.0)),
        ("sp_binary_scale_factor", Value::Integer(0.into())),
        ("sp_decimal_scale_factor", Value::Integer(0.into())),
        ("sp_bits_per_value", Value::Integer(16.into())),
    ] {
        desc.params.insert(key.to_string(), value);
    }
    (desc, data)
}

#[test]
fn written_offsets_are_right_and_say_so() {
    let (desc, data) = sample();
    let mut lists = Vec::new();
    for &writer in backends() {
        for streaming in [false, true] {
            let message = encode_one(&desc, &data, writer, streaming);
            assert_eq!(marks(&message), [true], "{writer:?}, {streaming}");
            let (written, _) = parts(&message);
            assert!(!written.params.contains_key(EXACT), "{:?}", written.params);
            assert!(offsets_issue(&message).is_none());
            lists.push(offsets(&written));
        }
    }
    assert!(lists.iter().all(|list| *list == lists[0]), "{lists:?}");
}

/// A caller of `decode_range_from_payload` gives no frame, so nothing says that
/// the offsets are exact.
#[test]
fn a_read_of_a_payload_alone_does_not_trust_the_offsets() {
    let (desc, data) = sample();
    let (mut written, payload) = parts(&encode_one(&desc, &data, backends()[0], false));
    let wrong = too_early(&offsets(&written));
    set_offsets(&mut written, &wrong);
    written.params.insert(EXACT.to_string(), Value::Bool(true));
    let parts =
        decode_range_from_payload(&written, &payload, &[(390, 10)], &DecodeOptions::default())
            .unwrap();
    assert_eq!(parts[0], data[390 * 8..]);
}

#[test]
fn file_and_frame_reads_of_unmarked_objects_are_right() {
    let (desc, data) = sample();
    let message = unmarked(&encode_one(&desc, &data, backends()[0], false), too_early);
    let ranges = [(390, 10), (40, 100), (0, 5)];
    let part = |&(offset, count): &(u64, u64)| {
        data[offset as usize * 8..(offset + count) as usize * 8].to_vec()
    };
    let expected: Vec<Vec<u8>> = ranges.iter().map(part).collect();

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("unmarked.tgm");
    std::fs::write(&path, &message).unwrap();
    let file = TensogramFile::open(&path).unwrap();
    let (_, read) = file
        .decode_range(0, 0, &ranges, &DecodeOptions::default())
        .unwrap();
    assert_eq!(read, expected);

    let frame = frame_of(&message, 0);
    let (_, read) = decode_range_from_frame(frame, &ranges, &DecodeOptions::default()).unwrap();
    assert_eq!(read, expected);
}

#[test]
fn a_truncated_unmarked_stream_is_an_error() {
    let (desc, data) = sample();
    let message = encode_one(&desc, &data, backends()[0], false);
    let (mut written, payload) = parts(&message);
    written.params.remove(EXACT);
    set_offsets(&mut written, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    let short = message_of(&written, &payload[..40]);
    for &backend in backends() {
        let options = DecodeOptions {
            compression_backend: backend,
            ..Default::default()
        };
        assert!(decode_range(&short, 0, &[(390, 5)], &options).is_err());
    }
}

/// Right values do not show that a read has seen the bit: they come out either
/// way.  An object whose frame vouches for wrong offsets does, as only a read
/// that looks at the frame header is misled by it.
#[test]
fn every_read_of_a_frame_looks_at_its_header() {
    let (desc, data) = sample();
    let (mut written, payload) = parts(&encode_one(&desc, &data, backends()[0], false));
    let wrong = too_early(&offsets(&written));
    set_offsets(&mut written, &wrong);
    written.params.insert(EXACT.to_string(), Value::Bool(true));
    let message = pre_encoded(&written, &payload, false);
    assert_eq!(marks(&message), [true]);

    let ranges = [(390, 10)];
    let right = data[390 * 8..].to_vec();
    let misled = |read: tensogram::Result<(DataObjectDescriptor, Vec<Vec<u8>>)>| match read {
        Ok((_, parts)) => parts[0] != right,
        Err(_) => true,
    };
    let options = DecodeOptions::default();
    assert!(misled(decode_range(&message, 0, &ranges, &options)));

    let frame = frame_of(&message, 0);
    assert!(misled(decode_range_from_frame(frame, &ranges, &options)));

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("forged.tgm");
    std::fs::write(&path, &message).unwrap();
    let file = TensogramFile::open(&path).unwrap();
    assert!(misled(file.decode_range(0, 0, &ranges, &options)));
}

// ── The mark of already encoded bytes ────────────────────────────────────────

#[test]
fn a_caller_vouches_for_its_offsets_with_true() {
    let (desc, data) = sample();
    let message = encode_one(&desc, &data, backends()[0], false);
    let (written, payload) = parts(&message);
    let mut given = written.clone();
    given.params.insert(EXACT.to_string(), Value::Bool(true));
    for streaming in [false, true] {
        let copy = pre_encoded(&given, &payload, streaming);
        assert_eq!(marks(&copy), [true]);
        assert_eq!(parts(&copy).0.params, written.params);
    }
}

#[test]
fn offsets_without_a_mark_are_not_trusted() {
    let (desc, data) = sample();
    let message = encode_one(&desc, &data, backends()[0], false);
    let (written, payload) = parts(&message);
    let mut given = written.clone();
    set_offsets(&mut given, &too_early(&offsets(&written)));
    // A decoded descriptor and its payload, copied, carry no mark.
    for mark in [None, Some(Value::Bool(false))] {
        given.params.remove(EXACT);
        if let Some(mark) = &mark {
            given.params.insert(EXACT.to_string(), mark.clone());
        }
        for streaming in [false, true] {
            let message = pre_encoded(&given, &payload, streaming);
            assert_eq!(marks(&message), [false], "{mark:?}");
            assert!(!parts(&message).0.params.contains_key(EXACT), "{mark:?}");
            check_ranges(&message, &data, 8, &limits(400, 32), "given offsets");
        }
    }
}

#[test]
fn a_mark_that_cannot_be_one_is_refused() {
    let (desc, data) = sample();
    let (written, payload) = parts(&encode_one(&desc, &data, backends()[0], false));
    let meta = GlobalMetadata::default();
    let with = |mark: Value| {
        let mut given = written.clone();
        given.params.insert(EXACT.to_string(), mark);
        given
    };
    let mut nothing_to_vouch_for = with(Value::Bool(true));
    nothing_to_vouch_for.params.remove(OFFSETS);
    for given in [
        with(Value::Integer(1.into())),
        with(Value::Text("true".to_string())),
        nothing_to_vouch_for,
    ] {
        let error = encode_pre_encoded(
            &meta,
            &[(&given, payload.as_slice())],
            &EncodeOptions::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains(EXACT), "{error}");
    }
}

/// A descriptor that goes into another encode with a mark in it leaves none
/// where there is no szip stream.
#[test]
fn another_encode_leaves_no_old_mark() {
    let (desc, data) = sample();
    let (mut written, _) = parts(&encode_one(&desc, &data, backends()[0], false));
    written.compression = "none".to_string();
    written.params.insert(EXACT.to_string(), Value::Bool(true));
    let message = encode_one(&written, &data, backends()[0], false);
    assert_eq!(marks(&message), [false]);
    assert!(!parts(&message).0.params.contains_key(EXACT));
}

// ── Masked float32 ───────────────────────────────────────────────────────────

#[test]
fn every_range_of_a_masked_float32_object() {
    let mut random = xorshift(23);
    let mut values: Vec<f32> = piecewise(&mut random, 600, 40, 50_000)
        .into_iter()
        .map(|v| v as f32)
        .collect();
    values[100..170].fill(f32::NAN);
    for i in (3..600).step_by(31) {
        values[i] = f32::NAN;
    }
    let data: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let (mut desc, _) = sample();
    desc.shape = vec![600];
    desc.dtype = Dtype::Float32;
    for &writer in backends() {
        let options = EncodeOptions {
            allow_nan: true,
            compression_backend: writer,
            ..Default::default()
        };
        let message = encode(&GlobalMetadata::default(), &[(&desc, &data)], &options).unwrap();
        assert!(parts(&message).0.masks.is_some());
        assert_eq!(marks(&message), [true]);
        assert!(offsets_issue(&message).is_none());
        let full = complete(&message, writer);
        check_ranges(&message, &full, 4, &limits(600, 32), "masked");
        let message = unmarked(&message, too_early);
        check_ranges(&message, &full, 4, &limits(600, 32), "masked, unmarked");
        let (severity, _) = offsets_issue(&message).unwrap();
        assert_eq!(severity, IssueSeverity::Warning);
    }
}

// ── Asynchronous streaming ───────────────────────────────────────────────────

#[cfg(feature = "async")]
#[tokio::test]
async fn asynchronous_streaming_marks_exact_offsets() {
    use tensogram::AsyncStreamingEncoder;

    let (desc, data) = sample();
    let (written, payload) = parts(&encode_one(&desc, &data, backends()[0], false));
    let mut vouched = written.clone();
    vouched.params.insert(EXACT.to_string(), Value::Bool(true));

    let meta = GlobalMetadata::default();
    let mut encoder = AsyncStreamingEncoder::new(Vec::new(), &meta, &EncodeOptions::default())
        .await
        .unwrap();
    encoder.write_object(&desc, &data).await.unwrap();
    for given in [&vouched, &written] {
        encoder
            .write_object_pre_encoded(given, &payload)
            .await
            .unwrap();
    }
    let message = encoder.finish().await.unwrap();

    assert_eq!(marks(&message), [true, true, false]);
    for index in 0..3 {
        let (desc, read) =
            decode_range(&message, index, &[(390, 10)], &DecodeOptions::default()).unwrap();
        assert!(!desc.params.contains_key(EXACT));
        assert_eq!(read[0], data[390 * 8..], "object {index}");
    }
}

// ── validate ─────────────────────────────────────────────────────────────────

#[test]
fn validate_reports_wrong_offsets() {
    let (desc, data) = sample();
    let message = encode_one(&desc, &data, backends()[0], false);
    assert!(offsets_issue(&message).is_none());
    // Right offsets without the mark are not worth a report.
    assert!(offsets_issue(&unmarked(&message, <[u64]>::to_vec)).is_none());

    // Without the mark this release reads right: a warning.
    let (severity, text) = offsets_issue(&unmarked(&message, too_early)).unwrap();
    assert_eq!(severity, IssueSeverity::Warning);
    assert!(text.contains("12 of 13"), "{text}");
    assert!(
        text.contains("partial reads by releases up to 0.24.0 return wrong values"),
        "{text}"
    );
    assert!(text.contains("tensogram reshuffle"), "{text}");

    // With the header bit, this release reads wrong too: an error.
    let (mut written, payload) = parts(&message);
    let wrong = too_early(&offsets(&written));
    set_offsets(&mut written, &wrong);
    written.params.insert(EXACT.to_string(), Value::Bool(true));
    let (severity, text) = offsets_issue(&pre_encoded(&written, &payload, false)).unwrap();
    assert_eq!(severity, IssueSeverity::Error);
    assert!(text.contains("wrong values"), "{text}");
}

// ── Written by 0.24.0 ────────────────────────────────────────────────────────

const WRONG_0_24_0: &[u8] = include_bytes!("wrong_offsets_0_24_0/szip.tgm");

/// The values `wrong_offsets_0_24_0/make.py` wrote: intervals of 32 samples,
/// noise but for the third block of every second one.
fn fixture_values() -> Vec<u32> {
    let mut values: Vec<u32> = (0..197).map(|i| (i * 37 + 11) % 251).collect();
    for start in (0..values.len()).step_by(64) {
        if start + 24 <= values.len() {
            values[start + 15..start + 24].fill(5);
        }
    }
    values
}

fn fixture_data() -> Vec<Vec<u8>> {
    let values = fixture_values();
    let mut data: Vec<Vec<u8>> = [Dtype::Uint8, Dtype::Uint16, Dtype::Uint32]
        .into_iter()
        .map(|dtype| bytes(dtype, &values))
        .collect();
    let packed: Vec<u8> = values
        .iter()
        .flat_map(|&v| f64::from(v).to_ne_bytes())
        .collect();
    data.extend([packed.clone(), packed]);
    data
}

fn check_fixture(message: &[u8], what: &str) {
    let (_, objects) = decode(message, &DecodeOptions::default()).unwrap();
    for (index, (data, (_, decoded))) in fixture_data().iter().zip(&objects).enumerate() {
        assert!(decoded == data, "{what}: object {index}");
        let width = data.len() / 197;
        for range in limits(197, 32) {
            let (offset, count) = (range.0 as usize, range.1 as usize);
            for &backend in backends() {
                let options = DecodeOptions {
                    compression_backend: backend,
                    ..Default::default()
                };
                let (_, read) = decode_range(message, index, &[range], &options).unwrap();
                assert!(
                    read[0] == data[offset * width..(offset + count) * width],
                    "{what}: {backend:?}, object {index}, {range:?}"
                );
            }
        }
    }
}

#[test]
fn files_of_0_24_0_are_read_right() {
    assert_eq!(marks(WRONG_0_24_0), [false; 5]);
    check_fixture(WRONG_0_24_0, "as written");
}

#[test]
fn validate_finds_the_files_of_0_24_0_and_reencoding_repairs_them() {
    let found = issues(WRONG_0_24_0);
    let reports: Vec<_> = found
        .iter()
        .filter(|issue| issue.code == IssueCode::SzipBlockOffsetsWrong)
        .collect();
    assert_eq!(reports.len(), 5, "{found:?}");
    for (index, issue) in reports.iter().enumerate() {
        assert_eq!(issue.object_index, Some(index));
        assert_eq!(issue.severity, IssueSeverity::Warning);
        assert!(
            issue.description.contains("3 of 7"),
            "{}",
            issue.description
        );
    }

    // As `tensogram reshuffle` does: decode in the byte order of the wire, and
    // encode again.
    let wire = DecodeOptions {
        native_byte_order: false,
        ..Default::default()
    };
    let (meta, objects) = decode(WRONG_0_24_0, &wire).unwrap();
    let mut meta = meta;
    meta.reserved.clear();
    for entry in &mut meta.base {
        entry.remove(tensogram::RESERVED_KEY);
    }
    let refs: Vec<_> = objects.iter().map(|(d, b)| (d, b.as_slice())).collect();
    let repaired = encode(&meta, &refs, &EncodeOptions::default()).unwrap();

    assert!(
        issues(&repaired)
            .iter()
            .all(|issue| issue.code != IssueCode::SzipBlockOffsetsWrong)
    );
    assert_eq!(marks(&repaired), [true; 5]);
    let written = framing::decode_message(&repaired).unwrap();
    for (desc, ..) in &written.objects {
        assert!(!desc.params.contains_key(EXACT));
    }
    check_fixture(&repaired, "repaired");
}

/// Object 3 of the fixture, whose stored descriptor says that its wrong offsets
/// are exact.
const VOUCHED_OBJECT: usize = 3;

/// The descriptor of that object as every reader of a stored one gives it, and
/// its encoded bytes.
fn vouched_object() -> (Vec<(&'static str, DataObjectDescriptor)>, Vec<u8>) {
    assert!(
        WRONG_0_24_0
            .windows(EXACT.len())
            .any(|window| window == EXACT.as_bytes()),
        "the fixture stores the parameter"
    );
    let message = framing::decode_message(WRONG_0_24_0).unwrap();
    let (from_message, payload, ..) = &message.objects[VOUCHED_OBJECT];
    let frame = frame_of(WRONG_0_24_0, VOUCHED_OBJECT);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fixture.tgm");
    std::fs::write(&path, WRONG_0_24_0).unwrap();
    let file = TensogramFile::open(&path).unwrap();
    let options = DecodeOptions::default();
    let ranges = [(0, 1)];
    let readers = vec![
        ("the message", from_message.clone()),
        (
            "decode",
            decode(WRONG_0_24_0, &options)
                .unwrap()
                .1
                .swap_remove(VOUCHED_OBJECT)
                .0,
        ),
        (
            "decode_object",
            decode_object(WRONG_0_24_0, VOUCHED_OBJECT, &options)
                .unwrap()
                .1,
        ),
        (
            "decode_range",
            decode_range(WRONG_0_24_0, VOUCHED_OBJECT, &ranges, &options)
                .unwrap()
                .0,
        ),
        (
            "a frame",
            framing::decode_data_object_frame(frame).unwrap().0,
        ),
        (
            "decode_descriptors",
            decode_descriptors(WRONG_0_24_0)
                .unwrap()
                .1
                .swap_remove(VOUCHED_OBJECT),
        ),
        (
            "the descriptors of a file",
            file.decode_descriptors(0)
                .unwrap()
                .1
                .swap_remove(VOUCHED_OBJECT),
        ),
    ];
    (readers, payload.to_vec())
}

#[test]
fn a_stored_parameter_reaches_no_reader() {
    for (reader, desc) in vouched_object().0 {
        assert!(desc.params.contains_key(OFFSETS), "{reader}");
        assert!(!desc.params.contains_key(EXACT), "{reader}");
    }
}

/// Every writer of already encoded bytes takes `true` in the descriptor as the
/// word of its caller, so what a file says must not reach it.
#[test]
fn a_copy_of_a_stored_object_is_not_certified() {
    let (readers, payload) = vouched_object();
    let right = fixture_data().swap_remove(VOUCHED_OBJECT);
    for (reader, desc) in &readers {
        for streaming in [false, true] {
            let copy = pre_encoded(desc, &payload, streaming);
            assert_eq!(marks(&copy), [false], "{reader}, {streaming}");
            check_ranges(&copy, &right, 8, &limits(197, 32), reader);
        }
        let frame = framing::encode_data_object_frame(desc, &payload, false, true).unwrap();
        let header = FrameHeader::read_from(&frame).unwrap();
        assert_eq!(
            header.flags & DataObjectFlags::SZIP_OFFSETS_EXACT,
            0,
            "{reader}"
        );
        let (_, read) =
            decode_range_from_frame(&frame, &[(32, 8)], &DecodeOptions::default()).unwrap();
        assert_eq!(read[0], right[32 * 8..40 * 8], "{reader}");
    }
}

/// `encode` writes the offsets itself, and so says itself whether they are
/// exact, whatever the descriptor of its caller says about them.
#[test]
fn encode_replaces_what_the_caller_says_about_offsets() {
    let (desc, data) = sample();
    for given in [
        Value::Bool(true),
        Value::Bool(false),
        Value::Text("yes".to_string()),
        Value::Integer(1.into()),
    ] {
        for compression in ["szip", "none"] {
            let mut desc = desc.clone();
            desc.compression = compression.to_string();
            desc.params.insert(EXACT.to_string(), given.clone());
            for &writer in backends() {
                for streaming in [false, true] {
                    let message = encode_one(&desc, &data, writer, streaming);
                    let what = format!("{given:?}, {compression}, {streaming}");
                    assert_eq!(marks(&message), [compression == "szip"], "{what}");
                    assert!(!parts(&message).0.params.contains_key(EXACT), "{what}");
                }
            }
        }
    }
}

/// An object written with right offsets, and written again with other values by
/// 0.24.0, which keeps every parameter and records the same list of offsets,
/// now wrong.
#[test]
fn an_object_written_again_by_0_24_0_is_not_trusted() {
    let exact = include_bytes!("wrong_offsets_0_24_0/exact.tgm");
    let rewritten = include_bytes!("wrong_offsets_0_24_0/rewritten.tgm");
    let second = (0..24u32).map(|i| i * 7);
    let first: Vec<u8> = [63]
        .into_iter()
        .chain([64; 7])
        .chain([0; 16])
        .chain(second.clone())
        .map(|v| v as u8)
        .collect();
    let other: Vec<u8> = [255; 8]
        .into_iter()
        .chain([0; 8])
        .chain([255; 8])
        .chain(second)
        .map(|v| v as u8)
        .collect();

    // The same list in both, and only the header tells which to believe.
    for (message, data, marked) in [(&exact[..], &first, true), (rewritten, &other, false)] {
        assert_eq!(offsets(&parts(message).0), [0, 72]);
        assert_eq!(marks(message), [marked]);
        assert_eq!(complete(message, backends()[0]), *data);
        check_ranges(message, data, 1, &limits(48, 24), "written again");
    }
    let (severity, text) = offsets_issue(rewritten).unwrap();
    assert_eq!(severity, IssueSeverity::Warning);
    assert!(text.contains("bit 139, not 72"), "{text}");
    assert!(offsets_issue(exact).is_none());

    // The frame that this release writes for the first values is the one that
    // the script made by setting the bit.
    let (desc, payload) = parts(exact);
    for &writer in backends() {
        let mut given = descriptor(Dtype::Uint8, 48, 3, 8, 0);
        given.byte_order = desc.byte_order;
        let message = encode_one(&given, &first, writer, false);
        assert_eq!(marks(&message), [true]);
        let (written, bytes) = parts(&message);
        assert_eq!(written.params, desc.params);
        assert_eq!(bytes, payload);
    }
}
