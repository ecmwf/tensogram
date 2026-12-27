// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! The order of the keys of the `masks` map: canonical CBOR puts the shorter
//! key first, and readers take any order.

use ciborium::Value;
use tensogram::wire::{DATA_OBJECT_FOOTER_SIZE, FrameHeader};
use tensogram::{
    ByteOrder, DataObjectDescriptor, DecodeOptions, Dtype, EncodeOptions, GlobalMetadata,
    IssueCode, ValidateOptions, ValidationLevel, decode, decode_descriptors, decode_object,
    decode_range, encode, validate_message,
};

#[test]
fn mask_map_order_only_matters_for_canonical_validation() {
    let values = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 4.0];
    let descriptor = DataObjectDescriptor {
        obj_type: "ntensor".into(),
        ndim: 1,
        shape: vec![4],
        strides: vec![1],
        dtype: Dtype::Float64,
        byte_order: ByteOrder::native(),
        encoding: "none".into(),
        filter: "none".into(),
        compression: "none".into(),
        masks: None,
        params: Default::default(),
    };
    let raw: Vec<_> = values.into_iter().flat_map(f64::to_ne_bytes).collect();
    let canonical = encode(
        &GlobalMetadata::default(),
        &[(&descriptor, &raw)],
        &EncodeOptions {
            hashing: false,
            allow_nan: true,
            allow_inf: true,
            ..Default::default()
        },
    )
    .unwrap();

    let framed = tensogram::framing::decode_message(&canonical).unwrap();
    let frame_start = framed.objects[0].3;
    let header = FrameHeader::read_from(&canonical[frame_start..]).unwrap();
    let cbor_end = frame_start + header.total_length as usize - DATA_OBJECT_FOOTER_SIZE;
    let cbor_offset = u64::from_be_bytes(canonical[cbor_end..cbor_end + 8].try_into().unwrap());
    let cbor_start = frame_start + cbor_offset as usize;
    let mut cbor: Value = ciborium::from_reader(&canonical[cbor_start..cbor_end]).unwrap();
    let masks = cbor
        .as_map_mut()
        .unwrap()
        .iter_mut()
        .find(|(key, _)| key.as_text() == Some("masks"))
        .unwrap()
        .1
        .as_map_mut()
        .unwrap();
    let keys: Vec<_> = masks
        .iter()
        .map(|(key, _)| key.as_text().unwrap())
        .collect();
    assert_eq!(keys, ["nan", "inf+", "inf-"]);
    masks.rotate_left(1); // the order of the key texts
    let mut cbor_bytes = Vec::new();
    ciborium::into_writer(&cbor, &mut cbor_bytes).unwrap();
    assert_eq!(cbor_bytes.len(), cbor_end - cbor_start);
    let mut text_order = canonical.clone();
    text_order[cbor_start..cbor_end].copy_from_slice(&cbor_bytes);

    let opts = DecodeOptions::default();
    for (message, noncanonical) in [(&canonical, false), (&text_order, true)] {
        assert_eq!(
            decode_descriptors(message).unwrap().1[0].masks,
            framed.objects[0].0.masks
        );
        let (_, objects) = decode(message, &opts).unwrap();
        let (_, _, one) = decode_object(message, 0, &opts).unwrap();
        let (_, ranges) = decode_range(message, 0, &[(0, 4)], &opts).unwrap();
        for output in [&objects[0].1, &one, &ranges[0]] {
            let restored: Vec<_> = output
                .as_chunks::<8>()
                .0
                .iter()
                .map(|bytes| f64::from_ne_bytes(*bytes))
                .collect();
            assert!(restored[0].is_nan());
            assert_eq!(restored[1..], values[1..]);
        }

        let report = validate_message(
            message,
            &ValidateOptions {
                max_level: ValidationLevel::Metadata,
                check_canonical: true,
                ..Default::default()
            },
        );
        assert!(report.is_ok(), "{:?}", report.issues);
        assert_eq!(
            report
                .issues
                .iter()
                .any(|issue| issue.code == IssueCode::DescriptorCborNonCanonical),
            noncanonical,
            "{:?}",
            report.issues
        );
    }
}
