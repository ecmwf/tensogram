// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! What the input of a conversion may be, and what happens to every message in
//! it: it is converted, or the conversion fails. None is dropped.
//!
//! `testdata/make_small.py` says what the small fixtures hold.

use std::path::{Path, PathBuf};
use std::process::Command;

use ciborium::Value as CborValue;
use tensogram_grib::{ConvertOptions, GribError, convert_grib_buffer, convert_grib_file, to_grib};

fn testdata(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("testdata")
        .join(name)
}

fn read(name: &str) -> Vec<u8> {
    std::fs::read(testdata(name)).expect("read fixture")
}

fn convert_file(path: &Path) -> Result<Vec<Vec<u8>>, GribError> {
    convert_grib_file(path, &ConvertOptions::default())
}

fn convert_buffer(buffer: Vec<u8>) -> Result<Vec<Vec<u8>>, GribError> {
    convert_grib_buffer(buffer, &ConvertOptions::default())
}

/// Convert through a file that holds `bytes`.
fn convert_as_file(bytes: &[u8]) -> Result<Vec<Vec<u8>>, GribError> {
    let file = tempfile::NamedTempFile::new().expect("temporary file");
    std::fs::write(file.path(), bytes).expect("write input");
    convert_file(file.path())
}

/// Convert through a FIFO that another thread writes `bytes` into.
fn convert_as_fifo(bytes: &[u8]) -> Result<Vec<Vec<u8>>, GribError> {
    let folder = tempfile::tempdir().expect("temporary folder");
    let fifo = folder.path().join("input.grib2");
    let made = Command::new("mkfifo").arg(&fifo).status().expect("mkfifo");
    assert!(made.success(), "mkfifo failed");
    let bytes = bytes.to_vec();
    let target = fifo.clone();
    let writer = std::thread::spawn(move || std::fs::write(target, bytes));
    let result = convert_file(&fifo);
    // A conversion that never opens the FIFO leaves the writer blocked, so it
    // is joined only once the input has been read.
    if result.is_ok() {
        writer.join().expect("writer thread").expect("write FIFO");
    }
    result
}

/// The `mars.param` and the values of every object of a single converted
/// message.
fn fields(messages: &[Vec<u8>]) -> Vec<(i128, Vec<f64>)> {
    assert_eq!(messages.len(), 1, "one Tensogram message");
    let (meta, objects) =
        tensogram::decode(&messages[0], &tensogram::DecodeOptions::default()).expect("decode");
    assert_eq!(meta.base.len(), objects.len());
    meta.base
        .iter()
        .zip(&objects)
        .map(|(entry, (_, payload))| {
            let param = mars(entry.get("mars").expect("mars"), "param")
                .and_then(CborValue::as_integer)
                .expect("mars.param");
            let values = payload
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| f64::from_le_bytes(*c))
                .collect();
            (i128::from(param), values)
        })
        .collect()
}

fn mars<'a>(map: &'a CborValue, key: &str) -> Option<&'a CborValue> {
    map.as_map()?
        .iter()
        .find(|(k, _)| k.as_text() == Some(key))
        .map(|(_, v)| v)
}

fn ramp(start: u32) -> Vec<f64> {
    (start..start + 496).map(f64::from).collect()
}

fn temperature() -> (i128, Vec<f64>) {
    (130, ramp(0))
}

fn humidity() -> (i128, Vec<f64>) {
    (157, ramp(1000))
}

/// `message` with `patch` written at `offset` of its section `number`.
fn patched(message: &[u8], number: u8, offset: usize, patch: &[u8]) -> Vec<u8> {
    let mut position = 16;
    loop {
        let length = u32::from_be_bytes(message[position..position + 4].try_into().unwrap());
        if message[position + 4] == number {
            let mut patched = message.to_vec();
            patched[position + offset..position + offset + patch.len()].copy_from_slice(patch);
            return patched;
        }
        position += length as usize;
    }
}

#[test]
fn fifo_is_read_like_a_file() {
    let from_fifo = convert_as_fifo(&read("small.grib2")).expect("convert FIFO");
    let from_file = convert_file(&testdata("small.grib2")).expect("convert file");
    assert_eq!(fields(&from_fifo), fields(&from_file));
    assert_eq!(fields(&from_fifo), vec![temperature()]);
}

#[test]
fn fifo_longer_than_the_pipe_is_read() {
    let messages = convert_as_fifo(&read("2t.grib2")).expect("convert FIFO");
    assert_eq!(fields(&messages)[0].1.len(), 721 * 1440);
}

#[test]
fn multi_field_message_gives_every_field() {
    let expected = vec![temperature(), humidity()];
    let multi = read("multi_field.grib2");
    let from_file = convert_file(&testdata("multi_field.grib2")).expect("convert file");
    assert_eq!(fields(&from_file), expected);
    let from_buffer = convert_buffer(multi.clone()).expect("convert buffer");
    assert_eq!(fields(&from_buffer), expected);
    let from_fifo = convert_as_fifo(&multi).expect("convert FIFO");
    assert_eq!(fields(&from_fifo), expected);
}

#[test]
fn multi_field_message_between_others_keeps_the_order() {
    let small = read("small.grib2");
    let input = [small.clone(), read("multi_field.grib2"), small].concat();
    let expected = vec![temperature(), temperature(), humidity(), temperature()];
    assert_eq!(fields(&convert_as_file(&input).expect("file")), expected);
    assert_eq!(fields(&convert_buffer(input).expect("buffer")), expected);
}

#[test]
fn junk_before_between_and_after_messages_is_skipped() {
    let small = read("small.grib2");
    let input = [
        b"PREFIX\0".repeat(100),
        small.clone(),
        b"\0JUNK\0".repeat(50),
        small,
        vec![0; 1024],
        b"JUNK".to_vec(),
    ]
    .concat();
    let expected = vec![temperature(), temperature()];
    assert_eq!(fields(&convert_as_file(&input).expect("file")), expected);
    assert_eq!(fields(&convert_as_fifo(&input).expect("FIFO")), expected);
    assert_eq!(fields(&convert_buffer(input).expect("buffer")), expected);
}

#[test]
fn input_without_messages_is_reported() {
    for input in [Vec::new(), b"this is not a grib message".to_vec()] {
        for result in [
            convert_as_file(&input),
            convert_as_fifo(&input),
            convert_buffer(input.clone()),
        ] {
            assert!(
                matches!(result, Err(GribError::NoMessages)),
                "{input:?}: {result:?}"
            );
        }
    }
}

#[test]
fn message_that_cannot_be_read_is_an_error() {
    let small = read("small.grib2");
    let end = small.len() - 4;
    let damaged = [
        ("cut short", small[..small.len() * 2 / 3].to_vec()),
        ("only its first four bytes", b"GRIB".to_vec()),
        ("no end marker", [&small[..end], b"XXXX"].concat()),
        ("unknown edition", {
            let mut message = small.clone();
            message[7] = 9;
            message
        }),
        (
            "unknown grid template",
            patched(&small, 3, 12, &[0xff, 0xf0]),
        ),
        (
            "unknown packing template",
            patched(&small, 5, 9, &[0xff, 0xf0]),
        ),
    ];
    for (what, message) in damaged {
        // A message cut short swallows what follows it, so it comes last.
        let input = match what {
            "cut short" | "only its first four bytes" => [small.clone(), message].concat(),
            _ => [small.clone(), message, small.clone()].concat(),
        };
        for result in [
            convert_as_file(&input),
            convert_as_fifo(&input),
            convert_buffer(input.clone()),
        ] {
            assert!(
                matches!(result, Err(GribError::EcCodes(_))),
                "{what}: {result:?}"
            );
        }
    }
}

#[test]
fn message_with_fewer_values_than_grid_points_is_refused() {
    let error = convert_file(&testdata("short_data.grib2")).unwrap_err();
    let GribError::InvalidData(text) = &error else {
        panic!("expected InvalidData, got {error:?}");
    };
    assert!(
        text.contains("message 1") && text.contains("496 points"),
        "{text}"
    );
}

/// A reduced grid has no `Ni`. It is not converted yet: the encoder refuses
/// the shape, and the message is not called damaged.
#[test]
fn reduced_grid_is_an_encoding_error() {
    let message = eccodes::GribMessage::from_sample("reduced_gg_sfc_grib2")
        .and_then(|sample| sample.to_vec())
        .expect("sample of a reduced grid");
    let result = convert_buffer(message);
    assert!(matches!(result, Err(GribError::Encode(_))), "{result:?}");
}

#[test]
fn file_that_cannot_be_opened_is_an_eccodes_error() {
    let folder = tempfile::tempdir().expect("temporary folder");
    for path in [folder.path().join("absent.grib2"), folder.path().into()] {
        let result = convert_file(&path);
        assert!(matches!(result, Err(GribError::EcCodes(_))), "{result:?}");
    }
}

/// Run the test `name` again, in a process of its own whose
/// `ECCODES_SAMPLES_PATH` is `samples`: ecCodes reads that variable once per
/// process. `true` in that process, where the test goes on.
fn in_process_with_samples(name: &str, samples: &Path) -> bool {
    const CHILD: &str = "TENSOGRAM_GRIB_CHILD";
    if std::env::var_os(CHILD).is_some() {
        return true;
    }
    let child = Command::new(std::env::current_exe().expect("test binary"))
        .args(["--exact", name, "--nocapture"])
        .env(CHILD, "1")
        .env("ECCODES_SAMPLES_PATH", samples)
        .output()
        .expect("run the test binary");
    let output = String::from_utf8_lossy(&child.stdout);
    assert!(
        child.status.success() && output.contains("1 passed"),
        "{output}\n{}",
        String::from_utf8_lossy(&child.stderr)
    );
    false
}

fn to_grib_of_small() -> Result<Vec<u8>, GribError> {
    let messages = convert_file(&testdata("small.grib2")).expect("convert");
    to_grib(&messages[0])
}

#[test]
fn samples_of_the_library_are_used_when_the_samples_path_has_none() {
    let folder = tempfile::tempdir().expect("temporary folder");
    let name = "samples_of_the_library_are_used_when_the_samples_path_has_none";
    if in_process_with_samples(name, folder.path()) {
        let grib = to_grib_of_small().expect("to_grib");
        assert_eq!(&grib[..4], b"GRIB");
    }
}

#[test]
fn samples_of_the_library_are_used_when_the_one_in_the_samples_path_is_damaged() {
    let folder = tempfile::tempdir().expect("temporary folder");
    std::fs::write(folder.path().join("regular_ll_sfc_grib2.tmpl"), "not GRIB")
        .expect("write sample");
    let name = "samples_of_the_library_are_used_when_the_one_in_the_samples_path_is_damaged";
    if in_process_with_samples(name, folder.path()) {
        let grib = to_grib_of_small().expect("to_grib");
        assert_eq!(&grib[..4], b"GRIB");
    }
}
