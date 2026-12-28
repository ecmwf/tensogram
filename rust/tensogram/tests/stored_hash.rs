// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! Whether a data object frame has a stored hash is said by its
//! `HASH_PRESENT` flag, not by the value in the slot: zero is a valid digest.
//! Every path that gives a stored hash goes by the flag.

use std::collections::BTreeMap;

use tensogram::{
    ByteOrder, DataObjectDescriptor, DecodeOptions, Dtype, EncodeOptions, GlobalMetadata,
    TensogramFile, data_object_inline_hashes, encode, frames,
};

/// A small object, and one whose frame is too large to be fetched whole from a
/// remote source when only its descriptor is read.
const SIZES: [usize; 2] = [16, 80_000];

/// Two objects with the hash flag set or not, and `slot` written into both
/// hash slots.
fn message(hashed: bool, slot: u64) -> Vec<u8> {
    let descriptors: Vec<DataObjectDescriptor> = SIZES
        .iter()
        .map(|&n| DataObjectDescriptor {
            obj_type: "ntensor".into(),
            ndim: 1,
            shape: vec![n as u64],
            strides: vec![1],
            dtype: Dtype::Uint8,
            byte_order: ByteOrder::native(),
            encoding: "none".into(),
            filter: "none".into(),
            compression: "none".into(),
            masks: None,
            params: BTreeMap::new(),
        })
        .collect();
    let data: Vec<Vec<u8>> = SIZES.iter().map(|&n| vec![7u8; n]).collect();
    let objects: Vec<_> = descriptors
        .iter()
        .zip(&data)
        .map(|(desc, data)| (desc, data.as_slice()))
        .collect();
    let options = EncodeOptions {
        hashing: hashed,
        ..Default::default()
    };
    let mut message = encode(&GlobalMetadata::default(), &objects, &options).unwrap();
    let slots: Vec<usize> = frames(&message)
        .unwrap()
        .map(|frame| frame.unwrap())
        .filter(|frame| frame.frame_type.is_data_object())
        // The frame ends with `[hash u64][ENDF]`.
        .map(|frame| frame.offset + frame.length - 12)
        .collect();
    assert_eq!(slots.len(), SIZES.len());
    for at in slots {
        message[at..at + 8].copy_from_slice(&slot.to_be_bytes());
    }
    message
}

/// The flag, the value in the slot, and the hash that is to be given.
const CASES: [(bool, u64, Option<u64>); 4] = [
    (true, 0, Some(0)),
    (true, 9, Some(9)),
    (false, 0, None),
    (false, 9, None),
];

#[test]
fn the_flag_says_whether_a_message_has_hashes() {
    for (hashed, slot, expected) in CASES {
        let hashes = data_object_inline_hashes(&message(hashed, slot)).unwrap();
        assert_eq!(hashes, [expected; 2], "flag {hashed}, slot {slot}");
    }
}

#[test]
fn the_flag_says_whether_a_local_file_has_hashes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("hash.tgm");
    for (hashed, slot, expected) in CASES {
        std::fs::write(&path, message(hashed, slot)).unwrap();
        let file = TensogramFile::open(&path).unwrap();
        let (_, descriptors) = file.decode_descriptors_with_hashes(0).unwrap();
        for (_, hash) in descriptors {
            assert_eq!(hash, expected, "flag {hashed}, slot {slot}");
        }
        for index in 0..SIZES.len() {
            let (.., hash) = file
                .decode_object_with_hash(0, index, &DecodeOptions::default())
                .unwrap();
            assert_eq!(hash, expected, "flag {hashed}, slot {slot}");
        }
    }
}
