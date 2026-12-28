// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! Partial reads of packed values compressed with blosc2.  The packed bytes
//! need not fill the last blosc2 item.

#![cfg(feature = "blosc2")]

use std::collections::BTreeMap;

use ciborium::Value;
use tensogram::{
    ByteOrder, DataObjectDescriptor, DecodeOptions, Dtype, EncodeOptions, GlobalMetadata, decode,
    decode_range, encode,
};

fn check_every_range(values: usize, bits: u32) {
    let input: Vec<u8> = (0..values)
        .flat_map(|i| (250.0 + 1.3 * i as f64).to_ne_bytes())
        .collect();
    let desc = DataObjectDescriptor {
        obj_type: "ntensor".into(),
        ndim: 1,
        shape: vec![values as u64],
        strides: vec![1],
        dtype: Dtype::Float64,
        byte_order: ByteOrder::native(),
        encoding: "simple_packing".into(),
        filter: "none".into(),
        compression: "blosc2".into(),
        masks: None,
        params: BTreeMap::from([("sp_bits_per_value".into(), Value::Integer(bits.into()))]),
    };
    let message = encode(
        &GlobalMetadata::default(),
        &[(&desc, &input)],
        &EncodeOptions::default(),
    )
    .unwrap();
    let whole = decode(&message, &DecodeOptions::default()).unwrap().1[0]
        .1
        .clone();

    for start in 0..values {
        for count in 1..=values - start {
            let range = [(start as u64, count as u64)];
            let (_, parts) = decode_range(&message, 0, &range, &DecodeOptions::default())
                .unwrap_or_else(|e| panic!("{values} values, {bits} bits, {start}+{count}: {e}"));
            assert_eq!(
                parts[0],
                whole[start * 8..(start + count) * 8],
                "{values} values, {bits} bits, {start}+{count}"
            );
        }
    }
}

#[test]
fn every_range_of_a_short_field_gives_what_the_complete_decode_gives() {
    for bits in 1..=33 {
        for values in 1..=17 {
            check_every_range(values, bits);
        }
    }
}
