// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

#![cfg(all(feature = "szip", feature = "szip-pure"))]

use std::collections::BTreeMap;

use ciborium::Value;
use tensogram::{
    ByteOrder, CompressionBackend, DataObjectDescriptor, DecodeOptions, Dtype, EncodeOptions,
    GlobalMetadata, decode_range, encode,
};

const BACKENDS: [CompressionBackend; 2] = [CompressionBackend::Ffi, CompressionBackend::Pure];

fn check_ranges(input: &[u8], rsi: u32, ranges: &[(u64, u64)]) {
    let desc = DataObjectDescriptor {
        obj_type: "ntensor".into(),
        ndim: 1,
        shape: vec![input.len() as u64],
        strides: vec![1],
        dtype: Dtype::Uint8,
        byte_order: ByteOrder::native(),
        encoding: "none".into(),
        filter: "none".into(),
        compression: "szip".into(),
        masks: None,
        params: BTreeMap::from([
            ("szip_block_size".into(), Value::Integer(8.into())),
            ("szip_rsi".into(), Value::Integer(rsi.into())),
            ("szip_flags".into(), Value::Integer(0.into())),
        ]),
    };
    for writer in BACKENDS {
        let message = encode(
            &GlobalMetadata::default(),
            &[(&desc, input)],
            &EncodeOptions {
                compression_backend: writer,
                ..Default::default()
            },
        )
        .unwrap();
        for reader in BACKENDS {
            let (_, parts) = decode_range(
                &message,
                0,
                ranges,
                &DecodeOptions {
                    compression_backend: reader,
                    ..Default::default()
                },
            )
            .unwrap_or_else(|e| panic!("{writer:?} → {reader:?}: {e}"));
            assert_eq!(parts.len(), ranges.len());
            for (&(offset, count), part) in ranges.iter().zip(parts) {
                let start = offset as usize;
                let end = start + count as usize;
                assert_eq!(
                    part,
                    input[start..end],
                    "{writer:?} → {reader:?}: {start}..{end}"
                );
            }
        }
    }
}

#[test]
fn decode_single_sample_in_short_final_interval() {
    check_ranges(&[255], 2, &[(0, 1)]);
}

#[test]
fn decode_range_across_reference_intervals() {
    let input: Vec<u8> = (0..9).collect();
    check_ranges(&input, 1, &[(7, 2)]);
}
