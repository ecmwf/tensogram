// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! Through the C interface, `allow_nan` and `allow_inf` work with
//! `simple_packing` parameters that the encoder computes.

use std::ffi::{CStr, CString};
use std::ptr;

use tensogram::{DecodeOptions, decode};
use tensogram_ffi::*;

fn last_error() -> String {
    unsafe { CStr::from_ptr(tgm_last_error()) }
        .to_string_lossy()
        .into_owned()
}

/// Values from 250 to 300, some of them missing.
fn field() -> Vec<f64> {
    let mut values: Vec<f64> = (0..1000)
        .map(|i| 250.0 + 50.0 * f64::from(i * 7919 % 2003) / 2002.0)
        .collect();
    for i in (0..values.len()).step_by(7) {
        values[i] = f64::NAN;
    }
    values[2] = f64::INFINITY;
    values[3] = f64::NEG_INFINITY;
    values
}

#[test]
fn computed_parameters_leave_the_masked_values_out() {
    let values = field();
    let data: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let json = CString::new(
        r#"{"descriptors":[{"type":"ntensor","ndim":1,"shape":[1000],"strides":[1],
            "dtype":"float64","encoding":"simple_packing","filter":"none",
            "compression":"szip","sp_bits_per_value":16}]}"#,
    )
    .unwrap();
    let options = TgmEncodeMaskOptions {
        allow_nan: true,
        allow_inf: true,
        nan_mask_method: ptr::null(),
        pos_inf_mask_method: ptr::null(),
        neg_inf_mask_method: ptr::null(),
        small_mask_threshold_bytes: -1,
    };
    let mut out = TgmBytes {
        data: ptr::null_mut(),
        len: 0,
    };
    let code = tgm_encode_with_options(
        json.as_ptr(),
        [data.as_ptr()].as_ptr(),
        [data.len()].as_ptr(),
        1,
        ptr::null(),
        0,
        &options,
        &mut out,
    );
    assert_eq!(code, TgmError::Ok, "{}", last_error());
    let wire = unsafe { std::slice::from_raw_parts(out.data, out.len) };
    let (_, objects) = decode(wire, &DecodeOptions::default()).unwrap();
    tgm_bytes_free(out);

    let (desc, bytes) = &objects[0];
    assert_eq!(
        desc.params["sp_reference_value"].as_float(),
        values
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .reduce(f64::min)
    );
    let decoded = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&b| f64::from_ne_bytes(b));
    for (&input, output) in values.iter().zip(decoded) {
        if input.is_nan() {
            assert!(output.is_nan());
        } else if input.is_infinite() {
            assert_eq!(output, input);
        } else {
            // 16 bits over a range of 50: steps of 2^-10.
            assert!(
                (output - input).abs() <= 2f64.powi(-10),
                "{input}: {output}"
            );
        }
    }
}
