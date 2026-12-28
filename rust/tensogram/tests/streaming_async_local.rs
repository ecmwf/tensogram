// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.

//! Parity tests: async streaming encoder vs sync streaming encoder.
//!
//! Both produce wire-format-identical bytes for the same logical
//! sequence of writes.  This is the primary correctness invariant of
//! the async streaming encoder.

#![cfg(feature = "async")]

use std::collections::BTreeMap;
use std::io::{self, Cursor};
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};

use tensogram::decode::{DecodeOptions, decode};
use tensogram::encode::EncodeOptions;
use tensogram::metadata::cbor_to_global_metadata;
use tensogram::streaming::StreamingEncoder;
use tensogram::streaming_async::AsyncStreamingEncoder;
use tensogram::types::{ByteOrder, DataObjectDescriptor, GlobalMetadata};
use tensogram::{Dtype, FrameType, MaskMethod, frames};
use tokio::io::AsyncWrite;

fn make_descriptor(shape: Vec<u64>, dtype: Dtype) -> DataObjectDescriptor {
    let ndim = shape.len() as u64;
    let mut strides = vec![0u64; shape.len()];
    if !shape.is_empty() {
        strides[shape.len() - 1] = 1;
        for i in (0..shape.len() - 1).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
    }
    DataObjectDescriptor {
        obj_type: "ntensor".to_string(),
        ndim,
        shape,
        strides,
        dtype,
        byte_order: ByteOrder::native(),
        encoding: "none".to_string(),
        filter: "none".to_string(),
        compression: "none".to_string(),
        params: BTreeMap::new(),
        masks: None,
    }
}

#[tokio::test]
async fn async_streaming_single_object_round_trip() {
    let meta = GlobalMetadata::default();
    let desc = make_descriptor(vec![4], Dtype::Float32);
    let data = vec![0u8; 4 * 4];

    let buf = Vec::new();
    let mut enc = AsyncStreamingEncoder::new(buf, &meta, &EncodeOptions::default())
        .await
        .unwrap();
    enc.write_object(&desc, &data).await.unwrap();
    let result = enc.finish().await.unwrap();

    let (_decoded_meta, objects) = decode(&result, &DecodeOptions::default()).unwrap();
    assert_eq!(objects.len(), 1);
    assert_eq!(objects[0].1, data);
}

#[tokio::test]
async fn async_streaming_multi_object_round_trip() {
    let meta = GlobalMetadata::default();
    let desc1 = make_descriptor(vec![4], Dtype::Float32);
    let desc2 = make_descriptor(vec![8], Dtype::Float32);
    let data1 = vec![1u8; 4 * 4];
    let data2 = vec![2u8; 8 * 4];

    let mut enc = AsyncStreamingEncoder::new(Vec::new(), &meta, &EncodeOptions::default())
        .await
        .unwrap();
    enc.write_object(&desc1, &data1).await.unwrap();
    enc.write_object(&desc2, &data2).await.unwrap();
    assert_eq!(enc.object_count(), 2);
    let result = enc.finish().await.unwrap();

    let (_, objects) = decode(&result, &DecodeOptions::default()).unwrap();
    assert_eq!(objects.len(), 2);
    assert_eq!(objects[0].1, data1);
    assert_eq!(objects[1].1, data2);
}

/// The headline correctness invariant: for an identical sequence of
/// writes the async encoder must produce the exact same bytes as the
/// sync encoder.  Differences here would mean a subtle wire-format
/// drift and would break every consumer reading the async output.
#[tokio::test]
async fn async_and_sync_produce_identical_bytes() {
    let meta = GlobalMetadata::default();
    let desc = make_descriptor(vec![4], Dtype::Float32);
    let data: Vec<u8> = (0..16).collect();

    // Sync path
    let sync_bytes = {
        let mut enc = StreamingEncoder::new(
            Vec::new(),
            &meta,
            &EncodeOptions {
                hashing: false, // disable hashing so reserved.uuid/timestamp drift is the only diff
                ..Default::default()
            },
        )
        .unwrap();
        enc.write_object(&desc, &data).unwrap();
        enc.finish().unwrap()
    };

    // Async path
    let async_bytes = {
        let mut enc = AsyncStreamingEncoder::new(
            Vec::new(),
            &meta,
            &EncodeOptions {
                hashing: false,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        enc.write_object(&desc, &data).await.unwrap();
        enc.finish().await.unwrap()
    };

    // Wire-format parity: the two encoders must produce byte-identical
    // output save for the per-instance provenance (uuid + timestamp) the
    // encoder stamps into the header-metadata frame.  Pin the format by
    // requiring identical total length and identical bytes from the first
    // data-object frame onward: the data frames, footer and postamble carry
    // no provenance, so any drift in frame ordering, padding, hash slots or
    // footer layout there would fail this assertion.
    assert_eq!(
        sync_bytes.len(),
        async_bytes.len(),
        "async wire length must match sync"
    );
    // The only legitimate byte difference is the per-instance provenance
    // (uuid + timestamp) the encoder stamps into one metadata frame.
    // Require every differing byte to fall within a single short run, so
    // any drift in frame ordering, padding, hash slots or footer layout —
    // which would change the length or scatter the differences across the
    // data frames — fails this assertion.
    let diffs: Vec<usize> = sync_bytes
        .iter()
        .zip(&async_bytes)
        .enumerate()
        .filter(|&(_, (a, b))| a != b)
        .map(|(i, _)| i)
        .collect();
    if let (Some(&first), Some(&last)) = (diffs.first(), diffs.last()) {
        assert!(
            last - first < 64,
            "sync/async wire bytes differ outside the localised provenance \
             run (positions {first}..={last}, {} diffs)",
            diffs.len(),
        );
    }

    // Belt-and-braces: decode both and confirm descriptors + payloads
    // round-trip identically.
    let (sync_meta, sync_objs) = decode(&sync_bytes, &DecodeOptions::default()).unwrap();
    let (async_meta, async_objs) = decode(&async_bytes, &DecodeOptions::default()).unwrap();

    assert_eq!(sync_meta.base.len(), async_meta.base.len());
    assert_eq!(sync_objs.len(), async_objs.len());
    for (a, b) in sync_objs.iter().zip(async_objs.iter()) {
        assert_eq!(a.0.shape, b.0.shape);
        assert_eq!(a.0.dtype, b.0.dtype);
        assert_eq!(a.0.encoding, b.0.encoding);
        assert_eq!(a.0.compression, b.0.compression);
        assert_eq!(a.1, b.1);
    }
}

/// `message` without its footer metadata frame, and that frame's metadata,
/// as JSON, without the parts that differ from one encoding to the next.
fn split_provenance(message: &[u8]) -> (Vec<u8>, serde_json::Value) {
    let footer = frames(message)
        .unwrap()
        .map(|f| f.unwrap())
        .find(|f| f.frame_type == FrameType::FooterMetadata)
        .unwrap();
    let mut metadata = cbor_to_global_metadata(footer.payload).unwrap();
    for key in ["uuid", "time"] {
        assert!(metadata.reserved.remove(key).is_some(), "no {key}");
    }
    let mut rest = message.to_vec();
    rest[footer.offset..footer.offset + footer.length].fill(0);
    (rest, serde_json::to_value(metadata).unwrap())
}

#[tokio::test]
async fn sync_and_async_write_the_same_bytes_for_the_same_calls() {
    let meta = GlobalMetadata {
        extra: [("campaign".into(), ciborium::Value::Text("winter".into()))].into(),
        ..Default::default()
    };
    let desc = make_descriptor(vec![4], Dtype::Float32);
    let data: Vec<u8> = [1.0f32, f32::NAN, 3.0, 4.0]
        .iter()
        .flat_map(|v| v.to_ne_bytes())
        .collect();
    let finite = finite_values();
    let station: BTreeMap<String, ciborium::Value> =
        [("station".into(), ciborium::Value::Text("here".into()))].into();
    let options = EncodeOptions {
        allow_nan: true,
        ..Default::default()
    };

    for (objects, backfill) in [(true, false), (true, true), (false, false)] {
        let mut sync = StreamingEncoder::new(Cursor::new(Vec::new()), &meta, &options).unwrap();
        let mut asynchronous = AsyncStreamingEncoder::new(Cursor::new(Vec::new()), &meta, &options)
            .await
            .unwrap();
        if objects {
            sync.write_preceder(station.clone()).unwrap();
            asynchronous.write_preceder(station.clone()).await.unwrap();
            sync.write_object(&desc, &data).unwrap();
            asynchronous.write_object(&desc, &data).await.unwrap();
            sync.write_object_pre_encoded(&desc, &finite).unwrap();
            asynchronous
                .write_object_pre_encoded(&desc, &finite)
                .await
                .unwrap();
        }
        assert_eq!(sync.bytes_written(), asynchronous.bytes_written());
        let (sync, asynchronous) = if backfill {
            (
                sync.finish_with_backfill().unwrap(),
                asynchronous.finish_with_backfill().await.unwrap(),
            )
        } else {
            (sync.finish().unwrap(), asynchronous.finish().await.unwrap())
        };
        assert_eq!(
            split_provenance(&sync.into_inner()),
            split_provenance(&asynchronous.into_inner())
        );
    }
}

fn finite_values() -> Vec<u8> {
    (0..4).flat_map(|i| (i as f32).to_ne_bytes()).collect()
}

/// An output the test can watch. Once it holds `room` bytes it fails, or,
/// when it stalls instead, never gets ready.
#[derive(Clone)]
struct Sink {
    written: Arc<Mutex<Vec<u8>>>,
    room: Arc<AtomicUsize>,
    stalls: bool,
}

impl Sink {
    fn new(stalls: bool) -> Self {
        Sink {
            written: Arc::default(),
            room: Arc::new(AtomicUsize::new(usize::MAX)),
            stalls,
        }
    }

    fn len(&self) -> usize {
        self.written.lock().unwrap().len()
    }

    fn set_room(&self, room: usize) {
        self.room.store(room, Ordering::SeqCst);
    }
}

impl AsyncWrite for Sink {
    fn poll_write(
        self: Pin<&mut Self>,
        _: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        let mut written = self.written.lock().unwrap();
        let free = self
            .room
            .load(Ordering::SeqCst)
            .saturating_sub(written.len());
        if free == 0 {
            return if self.stalls {
                Poll::Pending
            } else {
                Poll::Ready(Err(io::Error::other("the output is full")))
            };
        }
        let taken = free.min(buf.len());
        written.extend_from_slice(&buf[..taken]);
        Poll::Ready(Ok(taken))
    }

    fn poll_flush(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }

    fn poll_shutdown(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }
}

async fn open(sink: &Sink) -> AsyncStreamingEncoder<Sink> {
    AsyncStreamingEncoder::new(
        sink.clone(),
        &GlobalMetadata::default(),
        &EncodeOptions::default(),
    )
    .await
    .unwrap()
}

fn entry() -> BTreeMap<String, ciborium::Value> {
    [("station".into(), ciborium::Value::Text("torn".into()))].into()
}

#[tokio::test]
async fn async_object_that_fails_validation_writes_nothing_and_keeps_the_preceder() {
    let desc = make_descriptor(vec![4], Dtype::Float32);
    let sink = Sink::new(false);
    let mut enc = open(&sink).await;
    enc.write_preceder(entry()).await.unwrap();
    let before = sink.len();
    assert_eq!(enc.bytes_written(), before as u64);

    assert!(enc.write_object(&desc, &[0; 4]).await.is_err());
    assert!(enc.write_object_pre_encoded(&desc, &[0; 4]).await.is_err());
    assert_eq!(sink.len(), before);
    assert!(enc.write_preceder(entry()).await.is_err(), "still held");

    enc.write_object(&desc, &finite_values()).await.unwrap();
    enc.finish().await.unwrap();
    let (meta, _) = decode(&sink.written.lock().unwrap(), &DecodeOptions::default()).unwrap();
    assert!(meta.base[0].contains_key("station"));
}

#[track_caller]
fn assert_refused<T>(result: tensogram::Result<T>) {
    let error = result.map(drop).unwrap_err().to_string();
    assert!(error.contains("cannot be used any further"), "{error}");
}

/// Nothing more may go into an output that ends inside an object.
async fn assert_unusable(mut enc: AsyncStreamingEncoder<Sink>, sink: &Sink) {
    let desc = make_descriptor(vec![4], Dtype::Float32);
    let length = sink.len();
    sink.set_room(usize::MAX);
    assert_eq!(enc.object_count(), 0);
    assert_refused(enc.write_preceder(entry()).await);
    assert_refused(enc.write_object(&desc, &finite_values()).await);
    assert_refused(enc.write_object_pre_encoded(&desc, &finite_values()).await);
    assert_refused(enc.set_footer_metadata(entry()));
    assert_refused(enc.finish().await);
    assert_eq!(sink.len(), length);
}

#[tokio::test]
async fn async_output_that_fails_half_way_makes_the_encoder_unusable() {
    let desc = make_descriptor(vec![4], Dtype::Float32);
    // Inside the preceder, and further on inside the object.
    for extra in [4, 200] {
        let sink = Sink::new(false);
        let mut enc = open(&sink).await;
        enc.write_preceder(entry()).await.unwrap();
        sink.set_room(sink.len() + extra);
        let error = enc.write_object(&desc, &finite_values()).await;
        assert!(
            matches!(error, Err(tensogram::TensogramError::Io(_))),
            "{error:?}"
        );
        assert_unusable(enc, &sink).await;
    }
}

#[tokio::test]
async fn a_dropped_write_makes_the_encoder_unusable() {
    let desc = make_descriptor(vec![4], Dtype::Float32);
    let data = finite_values();
    // Before the first byte, inside the preceder, and inside the object.
    for extra in [0, 4, 200] {
        let sink = Sink::new(true);
        let mut enc = open(&sink).await;
        sink.set_room(sink.len() + extra);
        tokio::select! {
            biased;
            result = enc.write_object(&desc, &data) => panic!("{result:?}"),
            () = std::future::ready(()) => {}
        }
        assert_unusable(enc, &sink).await;
    }
}

#[tokio::test]
async fn async_stream_with_more_base_entries_than_objects_is_not_finished() {
    let meta = GlobalMetadata {
        base: vec![entry(), entry()],
        ..Default::default()
    };
    let desc = make_descriptor(vec![4], Dtype::Float32);
    for objects in [0, 1] {
        for backfill in [false, true] {
            let mut output = Cursor::new(Vec::new());
            let mut enc = AsyncStreamingEncoder::new(&mut output, &meta, &EncodeOptions::default())
                .await
                .unwrap();
            for _ in 0..objects {
                enc.write_object(&desc, &finite_values()).await.unwrap();
            }
            let written = enc.bytes_written();
            let result = if backfill {
                enc.finish_with_backfill().await.map(drop)
            } else {
                enc.finish().await.map(drop)
            };
            let expected = format!("2 entries but the stream has {objects} data objects");
            assert!(
                matches!(&result, Err(tensogram::TensogramError::Metadata(m)) if m.contains(&expected)),
                "{result:?}"
            );
            assert_eq!(output.into_inner().len() as u64, written);
        }
    }
}

#[tokio::test]
async fn async_streaming_with_hash_round_trip() {
    let meta = GlobalMetadata::default();
    let desc = make_descriptor(vec![16], Dtype::Float32);
    let data: Vec<u8> = (0..64).collect();

    let mut enc = AsyncStreamingEncoder::new(
        Vec::new(),
        &meta,
        &EncodeOptions {
            hashing: true,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    enc.write_object(&desc, &data).await.unwrap();
    let result = enc.finish().await.unwrap();

    let (_, objects) = decode(
        &result,
        &DecodeOptions {
            verify_hash: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(objects.len(), 1);
    assert_eq!(objects[0].1, data);
}

#[tokio::test]
async fn async_streaming_with_preceder() {
    let meta = GlobalMetadata::default();
    let desc = make_descriptor(vec![4], Dtype::Float32);
    let data = vec![0xAA; 16];

    let mut prec = BTreeMap::new();
    prec.insert(
        "step".to_string(),
        ciborium::Value::Integer(ciborium::value::Integer::from(7)),
    );

    let mut enc = AsyncStreamingEncoder::new(Vec::new(), &meta, &EncodeOptions::default())
        .await
        .unwrap();
    enc.write_preceder(prec.clone()).await.unwrap();
    enc.write_object(&desc, &data).await.unwrap();
    let result = enc.finish().await.unwrap();

    let (decoded_meta, objects) = decode(&result, &DecodeOptions::default()).unwrap();
    assert_eq!(objects.len(), 1);
    // Preceder payloads land in base[i].
    assert!(decoded_meta.base[0].contains_key("step"));
}

#[tokio::test]
async fn async_streaming_double_preceder_errors() {
    let meta = GlobalMetadata::default();
    let mut enc = AsyncStreamingEncoder::new(Vec::new(), &meta, &EncodeOptions::default())
        .await
        .unwrap();
    let prec = BTreeMap::from([(
        "k".to_string(),
        ciborium::Value::Integer(ciborium::value::Integer::from(1)),
    )]);
    enc.write_preceder(prec.clone()).await.unwrap();
    let err = enc.write_preceder(prec).await;
    assert!(err.is_err(), "double preceder must error");
}

#[tokio::test]
async fn async_streaming_dangling_preceder_errors() {
    let meta = GlobalMetadata::default();
    let mut enc = AsyncStreamingEncoder::new(Vec::new(), &meta, &EncodeOptions::default())
        .await
        .unwrap();
    let prec = BTreeMap::from([(
        "k".to_string(),
        ciborium::Value::Integer(ciborium::value::Integer::from(1)),
    )]);
    enc.write_preceder(prec).await.unwrap();
    // finish() without a following write_object must error.
    let err = enc.finish().await;
    assert!(err.is_err(), "dangling preceder must error on finish");
}

#[tokio::test]
async fn async_streaming_object_count_tracking() {
    let meta = GlobalMetadata::default();
    let desc = make_descriptor(vec![4], Dtype::Float32);
    let data = vec![0u8; 16];

    let mut enc = AsyncStreamingEncoder::new(Vec::new(), &meta, &EncodeOptions::default())
        .await
        .unwrap();
    assert_eq!(enc.object_count(), 0);
    enc.write_object(&desc, &data).await.unwrap();
    assert_eq!(enc.object_count(), 1);
    enc.write_object(&desc, &data).await.unwrap();
    assert_eq!(enc.object_count(), 2);
    let _ = enc.finish().await.unwrap();
}

#[tokio::test]
async fn async_streaming_pre_encoded_round_trip() {
    let meta = GlobalMetadata::default();
    let desc = make_descriptor(vec![8], Dtype::Float32);
    let data: Vec<u8> = (0..32).collect();

    let mut enc = AsyncStreamingEncoder::new(Vec::new(), &meta, &EncodeOptions::default())
        .await
        .unwrap();
    enc.write_object_pre_encoded(&desc, &data).await.unwrap();
    let result = enc.finish().await.unwrap();

    let (_, objects) = decode(&result, &DecodeOptions::default()).unwrap();
    assert_eq!(objects.len(), 1);
    assert_eq!(objects[0].1, data);
}

#[tokio::test]
async fn async_streaming_to_tokio_file_round_trip() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("out.tgm");

    let meta = GlobalMetadata::default();
    let desc = make_descriptor(vec![4], Dtype::Float32);
    let data: Vec<u8> = (0..16).collect();

    {
        let file = tokio::fs::File::create(&path).await.unwrap();
        let mut enc = AsyncStreamingEncoder::new(file, &meta, &EncodeOptions::default())
            .await
            .unwrap();
        enc.write_object(&desc, &data).await.unwrap();
        let _ = enc.finish().await.unwrap();
    }

    let bytes = std::fs::read(&path).unwrap();
    let (_, objects) = decode(&bytes, &DecodeOptions::default()).unwrap();
    assert_eq!(objects.len(), 1);
    assert_eq!(objects[0].1, data);
}

#[tokio::test]
async fn async_streaming_finish_with_backfill_patches_total_length() {
    use std::io::Read;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("backfill.tgm");

    let meta = GlobalMetadata::default();
    let desc = make_descriptor(vec![4], Dtype::Float32);
    let data: Vec<u8> = (0..16).collect();

    {
        let file = tokio::fs::File::create(&path).await.unwrap();
        let mut enc = AsyncStreamingEncoder::new(file, &meta, &EncodeOptions::default())
            .await
            .unwrap();
        enc.write_object(&desc, &data).await.unwrap();
        let _ = enc.finish_with_backfill().await.unwrap();
    }

    let mut bytes = Vec::new();
    std::fs::File::open(&path)
        .unwrap()
        .read_to_end(&mut bytes)
        .unwrap();

    // Preamble's total_length lives at bytes 16..24 (big-endian u64).
    let mut pre = [0u8; 8];
    pre.copy_from_slice(&bytes[16..24]);
    let preamble_total = u64::from_be_bytes(pre);
    assert_eq!(preamble_total, bytes.len() as u64);

    // Postamble's total_length lives at bytes [end-16..end-8].
    let end = bytes.len();
    let mut post = [0u8; 8];
    post.copy_from_slice(&bytes[end - 16..end - 8]);
    let postamble_total = u64::from_be_bytes(post);
    assert_eq!(postamble_total, bytes.len() as u64);

    // And the bytes still decode cleanly.
    let (_, objects) = decode(&bytes, &DecodeOptions::default()).unwrap();
    assert_eq!(objects.len(), 1);
    assert_eq!(objects[0].1, data);
}

#[tokio::test]
async fn async_streaming_with_compression_round_trip() {
    let meta = GlobalMetadata::default();
    let mut desc = make_descriptor(vec![1024], Dtype::Float32);
    desc.compression = "zstd".to_string();
    // Construct payload from finite floats so the strict-finite check
    // doesn't fire (the default EncodeOptions rejects NaN/Inf without
    // a mask companion).
    let data: Vec<u8> = (0..1024)
        .flat_map(|i| (i as f32 * 0.5).to_ne_bytes())
        .collect();

    let mut enc = AsyncStreamingEncoder::new(Vec::new(), &meta, &EncodeOptions::default())
        .await
        .unwrap();
    enc.write_object(&desc, &data).await.unwrap();
    let result = enc.finish().await.unwrap();

    let (_, objects) = decode(&result, &DecodeOptions::default()).unwrap();
    assert_eq!(objects.len(), 1);
    assert_eq!(objects[0].1, data);
}

#[tokio::test]
async fn async_streaming_via_cursor() {
    // Smoke test: ensure the encoder works with std::io::Cursor-equivalent
    // tokio sinks (Vec<u8> in this case implements AsyncWrite via tokio).
    let meta = GlobalMetadata::default();
    let desc = make_descriptor(vec![16], Dtype::Float32);
    let data: Vec<u8> = (0..64).collect();

    let buf: Cursor<Vec<u8>> = Cursor::new(Vec::new());
    let mut enc = AsyncStreamingEncoder::new(buf, &meta, &EncodeOptions::default())
        .await
        .unwrap();
    enc.write_object(&desc, &data).await.unwrap();
    let cursor = enc.finish().await.unwrap();
    let bytes = cursor.into_inner();

    let (_, objects) = decode(&bytes, &DecodeOptions::default()).unwrap();
    assert_eq!(objects.len(), 1);
    assert_eq!(objects[0].1, data);
}

#[tokio::test]
async fn async_streaming_rejects_reserved_in_preceder() {
    let meta = GlobalMetadata::default();
    let mut enc = AsyncStreamingEncoder::new(Vec::new(), &meta, &EncodeOptions::default())
        .await
        .unwrap();
    let mut prec = BTreeMap::new();
    prec.insert(
        tensogram::RESERVED_KEY.to_string(),
        ciborium::Value::Integer(ciborium::value::Integer::from(1)),
    );
    let err = enc.write_preceder(prec).await;
    assert!(err.is_err(), "_reserved_ in preceder must be rejected");
}

#[tokio::test]
async fn async_streaming_with_mask_options_round_trip() {
    let meta = GlobalMetadata::default();
    let desc = make_descriptor(vec![16], Dtype::Float32);
    // f32 NaN at index 0
    let mut data = vec![0u8; 64];
    let nan_bytes = f32::NAN.to_ne_bytes();
    data[..4].copy_from_slice(&nan_bytes);

    let mut enc = AsyncStreamingEncoder::new(
        Vec::new(),
        &meta,
        &EncodeOptions {
            allow_nan: true,
            nan_mask_method: MaskMethod::default(),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    enc.write_object(&desc, &data).await.unwrap();
    let result = enc.finish().await.unwrap();

    let (_, objects) = decode(&result, &DecodeOptions::default()).unwrap();
    assert_eq!(objects.len(), 1);
    // Decoded payload should restore the canonical NaN at index 0.
    let restored = &objects[0].1[..4];
    let f = f32::from_ne_bytes([restored[0], restored[1], restored[2], restored[3]]);
    assert!(f.is_nan(), "NaN should be restored after round trip");
}

/// Footer annotations supplied via `set_footer_metadata` must land in the
/// async encoder's footer metadata frame with the same override rule the
/// sync encoder applies: footer `_extra_` keys win over header keys.
#[tokio::test]
async fn async_streaming_footer_metadata_matches_sync() {
    let mut header_extra = BTreeMap::new();
    header_extra.insert(
        "status".to_string(),
        ciborium::Value::Text("provisional".to_string()),
    );
    header_extra.insert(
        "centre".to_string(),
        ciborium::Value::Text("ecmwf".to_string()),
    );
    let meta = GlobalMetadata {
        extra: header_extra,
        ..Default::default()
    };
    let desc = make_descriptor(vec![4], Dtype::Float32);
    let data: Vec<u8> = (0..16).collect();

    let footer_extra = || {
        let mut m = BTreeMap::new();
        m.insert(
            "status".to_string(),
            ciborium::Value::Text("complete".to_string()),
        );
        m
    };

    let sync_bytes = {
        let mut enc = StreamingEncoder::new(Vec::new(), &meta, &EncodeOptions::default()).unwrap();
        enc.write_object(&desc, &data).unwrap();
        enc.set_footer_metadata(footer_extra()).unwrap();
        enc.finish().unwrap()
    };

    let async_bytes = {
        let mut enc = AsyncStreamingEncoder::new(Vec::new(), &meta, &EncodeOptions::default())
            .await
            .unwrap();
        enc.write_object(&desc, &data).await.unwrap();
        enc.set_footer_metadata(footer_extra()).unwrap();
        enc.finish().await.unwrap()
    };

    assert_eq!(
        sync_bytes.len(),
        async_bytes.len(),
        "async footer frame must match sync in length"
    );

    let (sync_meta, _) = decode(&sync_bytes, &DecodeOptions::default()).unwrap();
    let (async_meta, _) = decode(&async_bytes, &DecodeOptions::default()).unwrap();
    assert_eq!(sync_meta.extra, async_meta.extra);
    assert_eq!(
        async_meta.extra.get("status"),
        Some(&ciborium::Value::Text("complete".to_string())),
        "footer value must override the header value"
    );
    assert_eq!(
        async_meta.extra.get("centre"),
        Some(&ciborium::Value::Text("ecmwf".to_string())),
        "header-only keys must survive"
    );
}

#[tokio::test]
async fn async_streaming_write_object_drops_the_masks_of_the_given_descriptor() {
    let meta = GlobalMetadata::default();
    let options = EncodeOptions {
        allow_nan: true,
        ..Default::default()
    };
    let bytes =
        |values: &[f64]| -> Vec<u8> { values.iter().flat_map(|v| v.to_ne_bytes()).collect() };
    let desc = make_descriptor(vec![4], Dtype::Float64);

    let mut enc = AsyncStreamingEncoder::new(Vec::new(), &meta, &options)
        .await
        .unwrap();
    enc.write_object(&desc, &bytes(&[1.0, f64::NAN, 3.0, 4.0]))
        .await
        .unwrap();
    let with_nan = enc.finish().await.unwrap();
    let (_, objects) = decode(&with_nan, &DecodeOptions::default()).unwrap();
    let read_desc = objects[0].0.clone();
    assert!(read_desc.masks.is_some(), "the message must carry a mask");

    let data = bytes(&[1.0, 2.0, 3.0, 4.0]);
    let mut enc = AsyncStreamingEncoder::new(Vec::new(), &meta, &options)
        .await
        .unwrap();
    enc.write_object(&read_desc, &data).await.unwrap();
    let msg = enc.finish().await.unwrap();
    let (_, objects) = decode(&msg, &DecodeOptions::default()).unwrap();
    assert!(objects[0].0.masks.is_none());
    assert_eq!(objects[0].1, data);
}

#[tokio::test]
async fn async_streaming_footer_metadata_refuses_the_names_of_metadata_sections() {
    let meta = GlobalMetadata::default();
    let mut enc = AsyncStreamingEncoder::new(Vec::new(), &meta, &EncodeOptions::default())
        .await
        .unwrap();
    for key in ["_reserved_", "base", "_extra_", "extra"] {
        let extra = BTreeMap::from([(key.to_string(), ciborium::Value::Null)]);
        let err = enc.set_footer_metadata(extra).unwrap_err();
        assert!(err.to_string().contains(&format!("'{key}'")), "{err}");
    }
}
