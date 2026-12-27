// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! The encoders of the C interface take `szip` without its three settings and
//! write the ones they used into the object.

use std::ffi::{CStr, CString};
use std::ptr;

use tensogram::{DecodeOptions, decode};
use tensogram_ffi::*;

const VALUES: usize = 1000;

fn cstring(s: &str) -> CString {
    CString::new(s).unwrap()
}

/// The JSON of one float32 object of [`VALUES`] elements; `extra` is added to
/// it.
fn descriptor(extra: &str) -> String {
    format!(
        r#"{{"type":"ntensor","ndim":1,"shape":[{VALUES}],"strides":[1],
            "dtype":"float32","byte_order":"little","encoding":"none",
            "filter":"none","compression":"szip"{extra}}}"#
    )
}

fn message(extra: &str) -> CString {
    cstring(&format!(r#"{{"descriptors":[{}]}}"#, descriptor(extra)))
}

fn field() -> Vec<u8> {
    (0..VALUES)
        .flat_map(|i| (250.0 + (i as f32 * 0.01).sin()).to_le_bytes())
        .collect()
}

/// `wire` holds `settings` and the values of [`field`].
fn check(wire: &[u8], settings: [u64; 3]) {
    let options = DecodeOptions {
        native_byte_order: false,
        ..Default::default()
    };
    let (_, objects) = decode(wire, &options).unwrap();
    let (desc, values) = &objects[0];
    let stored = ["szip_rsi", "szip_block_size", "szip_flags"].map(|key| {
        desc.params[key]
            .as_integer()
            .and_then(|n| u64::try_from(n).ok())
            .unwrap()
    });
    assert_eq!(stored, settings);
    assert!(*values == field(), "other values than were given");
}

fn last_error() -> String {
    unsafe { CStr::from_ptr(tgm_last_error()) }
        .to_string_lossy()
        .into_owned()
}

/// The message `tgm_encode` or `tgm_encode_pre_encoded` wrote, or its error.
fn buffered(
    encode: extern "C" fn(
        *const std::ffi::c_char,
        *const *const u8,
        *const usize,
        usize,
        *const std::ffi::c_char,
        u32,
        *mut TgmBytes,
    ) -> TgmError,
    extra: &str,
) -> Result<Vec<u8>, String> {
    let json = message(extra);
    let data = field();
    let ptrs = [data.as_ptr()];
    let lens = [data.len()];
    let mut out = TgmBytes {
        data: ptr::null_mut(),
        len: 0,
    };
    let code = encode(
        json.as_ptr(),
        ptrs.as_ptr(),
        lens.as_ptr(),
        1,
        ptr::null(),
        0,
        &mut out,
    );
    if code != TgmError::Ok {
        return Err(last_error());
    }
    let wire = unsafe { std::slice::from_raw_parts(out.data, out.len) }.to_vec();
    tgm_bytes_free(out);
    Ok(wire)
}

#[test]
fn encode_fills_in_the_settings() {
    check(&buffered(tgm_encode, "").unwrap(), [128, 16, 8]);
}

#[test]
fn encode_keeps_the_given_settings() {
    for (extra, settings) in [
        (r#","szip_rsi":64"#, [64, 16, 8]),
        (r#","szip_block_size":32"#, [128, 32, 8]),
        (r#","szip_flags":72"#, [128, 16, 72]),
    ] {
        check(&buffered(tgm_encode, extra).unwrap(), settings);
    }
}

#[test]
fn encode_pre_encoded_needs_the_settings() {
    let error = buffered(tgm_encode_pre_encoded, "").expect_err("refused");
    assert!(error.contains("szip_rsi"), "{error}");
}

#[test]
fn the_streaming_encoder_fills_in_the_settings() {
    let path = tempfile::NamedTempFile::new().unwrap().into_temp_path();
    let c_path = cstring(path.to_str().unwrap());
    let meta = cstring("{}");
    let mut encoder: *mut TgmStreamingEncoder = ptr::null_mut();
    let code =
        tgm_streaming_encoder_create(c_path.as_ptr(), meta.as_ptr(), ptr::null(), 0, &mut encoder);
    assert_eq!(code, TgmError::Ok, "{}", last_error());

    let plain = cstring(&descriptor(""));
    let data = field();
    let refused =
        tgm_streaming_encoder_write_pre_encoded(encoder, plain.as_ptr(), data.as_ptr(), data.len());
    assert_ne!(refused, TgmError::Ok);
    assert!(last_error().contains("szip_rsi"), "{}", last_error());

    let code = tgm_streaming_encoder_write(encoder, plain.as_ptr(), data.as_ptr(), data.len());
    assert_eq!(code, TgmError::Ok, "{}", last_error());
    assert_eq!(tgm_streaming_encoder_finish(encoder), TgmError::Ok);
    tgm_streaming_encoder_free(encoder);

    check(&std::fs::read(&path).unwrap(), [128, 16, 8]);
}

#[cfg(feature = "async")]
#[test]
fn the_async_streaming_encoder_fills_in_the_settings() {
    use tensogram_ffi::async_core::*;
    use tensogram_ffi::async_streaming::*;

    let path = tempfile::NamedTempFile::new().unwrap().into_temp_path();
    let c_path = cstring(path.to_str().unwrap());
    let meta = cstring("{}");
    let mut task: *mut TgmAsyncTask = ptr::null_mut();
    let code = tgm_async_streaming_encoder_create(
        c_path.as_ptr(),
        meta.as_ptr(),
        ptr::null(),
        0,
        ptr::null_mut(),
        0,
        &mut task,
    );
    assert_eq!(code, TgmError::Ok, "{}", last_error());
    let mut encoder: *mut TgmAsyncStreamingEncoder = ptr::null_mut();
    let code = tgm_async_task_join_async_streaming_encoder(task, &mut encoder);
    assert_eq!(code, TgmError::Ok, "{}", last_error());
    tgm_async_task_free(task);

    let plain = cstring(&descriptor(""));
    let data = field();
    let code = tgm_async_streaming_encoder_write_object(
        encoder,
        plain.as_ptr(),
        data.as_ptr(),
        data.len(),
        ptr::null_mut(),
        0,
        &mut task,
    );
    assert_eq!(code, TgmError::Ok, "{}", last_error());
    assert_eq!(
        tgm_async_task_join_void(task),
        TgmError::Ok,
        "{}",
        last_error()
    );
    tgm_async_task_free(task);

    let code = tgm_async_streaming_encoder_finish(encoder, false, ptr::null_mut(), 0, &mut task);
    assert_eq!(code, TgmError::Ok, "{}", last_error());
    assert_eq!(
        tgm_async_task_join_void(task),
        TgmError::Ok,
        "{}",
        last_error()
    );
    tgm_async_task_free(task);
    tgm_async_streaming_encoder_free(encoder);

    check(&std::fs::read(&path).unwrap(), [128, 16, 8]);
}
