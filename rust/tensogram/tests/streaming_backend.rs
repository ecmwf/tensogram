// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! The streaming encoders use the compression backend the caller asks for.
//!
//! Only `CompressionBackend::Auto` consults `TENSOGRAM_COMPRESSION_BACKEND`,
//! so with an unusable value in it an encoder that replaces the requested
//! backend with the default fails.  This holds whichever codec implementations
//! are compiled in.
//!
//! The variable is process-wide and its resolution is cached, so this file
//! holds a single test.

#![cfg(any(feature = "zstd", feature = "zstd-pure"))]

use std::collections::BTreeMap;

use tensogram::{
    ByteOrder, CompressionBackend, DataObjectDescriptor, Dtype, EncodeOptions, GlobalMetadata,
    StreamingEncoder,
};
use tensogram_encodings::pipeline::ENV_COMPRESSION_BACKEND;

#[test]
fn an_explicit_backend_is_used_by_the_streaming_encoders() {
    // SAFETY: the only test of this binary, so no other thread reads or writes
    // the environment while it is set.
    unsafe { std::env::set_var(ENV_COMPRESSION_BACKEND, "not-a-backend") };

    let meta = GlobalMetadata::default();
    let desc = DataObjectDescriptor {
        obj_type: "ntensor".to_string(),
        ndim: 1,
        shape: vec![256],
        strides: vec![1],
        dtype: Dtype::Float32,
        byte_order: ByteOrder::native(),
        encoding: "none".to_string(),
        filter: "none".to_string(),
        compression: "zstd".to_string(),
        params: BTreeMap::new(),
        masks: None,
    };
    let data = vec![0u8; 1024];
    let options = |compression_backend| EncodeOptions {
        compression_backend,
        ..Default::default()
    };
    let encode = |backend| {
        let mut enc = StreamingEncoder::new(Vec::new(), &meta, &options(backend)).unwrap();
        enc.write_object(&desc, &data)
    };

    assert!(
        encode(CompressionBackend::Auto).is_err(),
        "the unusable environment value must be seen by Auto"
    );
    for backend in [CompressionBackend::Ffi, CompressionBackend::Pure] {
        encode(backend).unwrap_or_else(|e| panic!("sync {backend:?}: {e}"));
    }

    #[cfg(feature = "async")]
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(async {
            for backend in [CompressionBackend::Ffi, CompressionBackend::Pure] {
                let mut enc =
                    tensogram::AsyncStreamingEncoder::new(Vec::new(), &meta, &options(backend))
                        .await
                        .unwrap();
                enc.write_object(&desc, &data)
                    .await
                    .unwrap_or_else(|e| panic!("async {backend:?}: {e}"));
            }
        });
}
