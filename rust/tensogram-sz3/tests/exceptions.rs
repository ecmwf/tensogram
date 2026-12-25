// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! SZ3 reports faults by throwing C++ exceptions, which the C++ shim turns
//! into errors.  One that crossed the C ABI would end the process, and this
//! test program with it: that a test finishes is what it checks first.

use tensogram_sz3::{
    DimensionedData, ErrorBound, compress, compress_into, decompress, decompress_into_dimensioned,
};

const N: usize = 256;

/// A valid stream of [`N`] values.
fn valid() -> Vec<u8> {
    let data: Vec<f64> = (0..N).map(|i| (i as f64 / 16.0).sin()).collect();
    let dimensioned = DimensionedData::<f64, _>::build(&data)
        .dim(N)
        .unwrap()
        .finish()
        .unwrap();
    compress(&dimensioned, ErrorBound::Absolute(1e-3)).unwrap()
}

/// Read `damaged` in both ways: an error or values, either will do.
fn read(damaged: &[u8]) {
    let _ = decompress::<f64, _>(damaged);
    let mut values = vec![0.0f64; N];
    let mut into = DimensionedData::<f64, _>::build_mut(&mut values)
        .dim(N)
        .unwrap()
        .finish()
        .unwrap();
    let _ = decompress_into_dimensioned(damaged, &mut into);
}

/// The stream starts with a magic number and a version, which SZ3 checks by
/// throwing.  Byte 7 is the major version.
#[test]
fn another_magic_number_or_version_is_an_error() {
    for (at, expected) in [(0, "magic number mismatch"), (7, "to decompress the data")] {
        let mut damaged = valid();
        damaged[at] ^= 0xff;
        let error = decompress::<f64, _>(&*damaged).expect_err(expected);
        assert!(error.to_string().contains(expected), "{error}");

        let mut values = vec![0.0f64; N];
        let mut into = DimensionedData::<f64, _>::build_mut(&mut values)
            .dim(N)
            .unwrap()
            .finish()
            .unwrap();
        let error = decompress_into_dimensioned(&*damaged, &mut into).expect_err(expected);
        assert!(error.to_string().contains(expected), "{error}");
    }
}

/// The magic number, the version and the size of what follows.
const HEADER: usize = 16;

/// Only the header is changed here, and its size only to one that leaves no room
/// for the config, which the shim refuses.  After the header come the size of
/// the buffer that SZ3 decompresses into, and the zstd frame: SZ3 takes the size
/// as it is and looks neither at what `malloc` answers nor at what zstd does, so
/// damage there can end the process with a fault of memory, which is not an
/// exception and which nothing here can catch.
#[test]
fn a_changed_header_never_ends_the_process() {
    let valid = valid();
    for at in 0..8 {
        for flip in [0x01, 0x80, 0xff] {
            let mut damaged = valid.clone();
            damaged[at] ^= flip;
            read(&damaged);
        }
    }
    let length = valid.len() as u64;
    for size in [length - 16, length, 1 << 63, u64::MAX] {
        let mut damaged = valid.clone();
        damaged[8..HEADER].copy_from_slice(&size.to_le_bytes());
        assert!(decompress::<f64, _>(&*damaged).is_err(), "size {size}");
        read(&damaged);
    }
}

/// Only cuts before the config that ends a stream, which the shim refuses.
/// SZ3 reads that config again to decompress, without looking where the stream
/// ends, so a stream cut inside it can end the process with a fault of memory.
#[test]
fn a_stream_cut_before_its_config_is_an_error() {
    let valid = valid();
    let size = u64::from_le_bytes(valid[8..HEADER].try_into().unwrap());
    let config = HEADER + usize::try_from(size).unwrap();
    for kept in [
        0,
        1,
        4,
        8,
        15,
        16,
        17,
        24,
        32,
        config / 2,
        config - 1,
        config,
    ] {
        // A copy of that length, so that nothing lies after it.
        let cut = valid[..kept].to_vec();
        let error = decompress::<f64, _>(&*cut);
        assert!(error.is_err(), "{kept} of {} bytes", valid.len());
        read(&cut);
    }
}

/// SZ3 takes at most 4 dimensions, and throws on more.
#[test]
fn an_exception_while_compressing_is_an_error() {
    let data = vec![1.0f64; 32];
    let mut builder = DimensionedData::<f64, _>::build(&data);
    for _ in 0..5 {
        builder = builder.dim(2).unwrap();
    }
    let dimensioned = builder.finish().unwrap();

    let mut stream = vec![1, 2, 3];
    let error = compress_into(&dimensioned, ErrorBound::Absolute(1e-3), &mut stream)
        .expect_err("5 dimensions");

    assert!(
        error.to_string().contains("dimension higher than 4"),
        "{error}"
    );
    assert_eq!(stream, [1, 2, 3], "nothing is appended");
}
