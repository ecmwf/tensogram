// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! `ndim` is a 64-bit number, also where `usize` has 32 bits: one that agrees
//! with the shape in its low half only is refused.

#![cfg(target_arch = "wasm32")]

use std::collections::BTreeMap;

use tensogram::framing::{EncodedObject, HashFramePolicy, encode_message};
use tensogram::{
    ByteOrder, DataObjectDescriptor, Dtype, EncodeOptions, GlobalMetadata, IssueCode,
    ValidateOptions, encode, validate_message,
};
use wasm_bindgen_test::wasm_bindgen_test;

/// One dimension, and an `ndim` of 2^32 + 1.
fn descriptor() -> DataObjectDescriptor {
    DataObjectDescriptor {
        obj_type: "ntensor".to_string(),
        ndim: (1 << 32) + 1,
        shape: vec![4],
        strides: vec![1],
        dtype: Dtype::Uint8,
        byte_order: ByteOrder::Little,
        encoding: "none".to_string(),
        filter: "none".to_string(),
        compression: "none".to_string(),
        masks: None,
        params: BTreeMap::new(),
    }
}

#[wasm_bindgen_test]
fn the_encoder_refuses_it() {
    let desc = descriptor();
    let meta = GlobalMetadata::default();

    let error = encode(&meta, &[(&desc, &[0u8; 4])], &EncodeOptions::default())
        .expect_err("refused")
        .to_string();

    assert!(error.contains("ndim 4294967297"), "{error}");
}

#[wasm_bindgen_test]
fn validation_reports_it() {
    let object = EncodedObject {
        descriptor: descriptor(),
        encoded_payload: vec![0; 4],
    };
    let policy = HashFramePolicy {
        header: false,
        footer: false,
    };
    let message = encode_message(&GlobalMetadata::default(), &[object], false, policy).unwrap();

    let report = validate_message(&message, &ValidateOptions::default());

    assert!(
        report
            .issues
            .iter()
            .any(|issue| issue.code == IssueCode::NdimShapeMismatch),
        "{:?}",
        report.issues
    );
}
