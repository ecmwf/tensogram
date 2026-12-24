// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

use std::path::Path;
use std::process::{Command, Output};

use ciborium::Value;
use tensogram::{
    AggregateHashPolicy, ByteOrder, DataObjectDescriptor, Dtype, EncodeOptions, GlobalMetadata,
    StreamingEncoder,
};

fn run_cli(path: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_tensogram"))
        .args(args)
        .arg(path)
        .output()
        .unwrap()
}

fn stream_message(path: &Path, object: bool, preceder: bool, aggregate_hash: AggregateHashPolicy) {
    let mut stream = StreamingEncoder::new(
        Vec::new(),
        &GlobalMetadata::default(),
        &EncodeOptions {
            aggregate_hash,
            ..Default::default()
        },
    )
    .unwrap();
    if preceder {
        stream
            .write_preceder([("station".into(), Value::Text("test-station".into()))].into())
            .unwrap();
    }
    if object {
        let descriptor = DataObjectDescriptor {
            obj_type: "ntensor".into(),
            ndim: 1,
            shape: vec![1],
            strides: vec![1],
            dtype: Dtype::Float32,
            byte_order: ByteOrder::native(),
            encoding: "none".into(),
            filter: "none".into(),
            compression: "none".into(),
            masks: None,
            params: Default::default(),
        };
        stream
            .write_object(&descriptor, &1.0f32.to_ne_bytes())
            .unwrap();
    }
    std::fs::write(path, stream.finish().unwrap()).unwrap();
}

#[test]
fn info_reports_summary_for_streamed_file() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("stream.tgm");
    stream_message(&file, true, true, AggregateHashPolicy::None);

    let output = run_cli(&file, &["info"]);
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("Messages: 1"), "{stdout}");
    assert!(
        stdout.contains(&format!("Version: {}", tensogram::WIRE_VERSION)),
        "{stdout}"
    );
}

#[test]
fn ls_and_get_show_per_object_metadata_for_streamed_file() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("stream.tgm");
    stream_message(&file, true, true, AggregateHashPolicy::None);

    let ls = run_cli(&file, &["ls", "-p", "station"]);
    let get = run_cli(&file, &["get", "-p", "station"]);
    let ls_stdout = String::from_utf8_lossy(&ls.stdout);
    let get_stdout = String::from_utf8_lossy(&get.stdout);
    assert!(
        ls.status.success()
            && get.status.success()
            && ls_stdout.contains("test-station")
            && get_stdout.contains("test-station"),
        "ls: {}, stdout: {ls_stdout:?}, stderr: {:?}\nget: {}, stdout: {get_stdout:?}, stderr: {:?}",
        ls.status,
        String::from_utf8_lossy(&ls.stderr),
        get.status,
        String::from_utf8_lossy(&get.stderr)
    );
}

#[test]
fn dump_and_where_clauses_see_per_object_metadata_of_a_streamed_file() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("stream.tgm");
    stream_message(&file, true, true, AggregateHashPolicy::None);
    let stdout = |args: &[&str]| {
        let output = run_cli(&file, args);
        assert!(output.status.success(), "{args:?}: {output:?}");
        String::from_utf8(output.stdout).unwrap()
    };

    let dump = stdout(&["dump", "-w", "station=test-station"]);
    assert!(dump.contains("test-station"), "{dump}");
    let filtered_out = stdout(&["dump", "-w", "station=elsewhere"]);
    assert!(filtered_out.is_empty(), "{filtered_out}");
    let ls = stdout(&["ls", "-w", "station=test-station", "-p", "station"]);
    assert!(ls.contains("test-station"), "{ls}");
}

#[test]
fn copy_and_set_select_a_streamed_message_by_per_object_metadata() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("stream.tgm");
    stream_message(&input, true, true, AggregateHashPolicy::None);
    let original = std::fs::read(&input).unwrap();
    let run = |args: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_tensogram"))
            .args(args)
            .current_dir(dir.path())
            .output()
            .unwrap();
        assert!(output.status.success(), "{args:?}: {output:?}");
    };

    run(&[
        "copy",
        "-w",
        "station=test-station",
        "stream.tgm",
        "copy.tgm",
    ]);
    assert_eq!(
        std::fs::read(dir.path().join("copy.tgm")).unwrap(),
        original
    );

    run(&["copy", "stream.tgm", "split-[station].tgm"]);
    let split = dir.path().join("split-test-station.tgm");
    assert_eq!(std::fs::read(split).unwrap(), original);

    run(&[
        "set",
        "-w",
        "station=test-station",
        "-s",
        "checked=yes",
        "stream.tgm",
        "set.tgm",
    ]);
    let updated =
        tensogram::decode_metadata(&std::fs::read(dir.path().join("set.tgm")).unwrap()).unwrap();
    assert_eq!(updated.get_at(0, "checked").unwrap().as_str(), Some("yes"));
    assert_eq!(
        updated.get_at(0, "station").unwrap().as_str(),
        Some("test-station")
    );
}

/// The way the documentation gives to repair a stream of 0.24.0 whose flag
/// promises preceders it does not have.
#[test]
fn reshuffle_repairs_a_stream_of_0_24_0() {
    let old =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../tensogram/tests/fixtures/stream_0.24.0.tgm");
    let dir = tempfile::tempdir().unwrap();
    let new = dir.path().join("rewritten.tgm");
    let report = run_cli(&old, &["validate"]);
    assert!(!report.status.success(), "{report:?}");

    let output = Command::new(env!("CARGO_BIN_EXE_tensogram"))
        .arg("reshuffle")
        .arg(&old)
        .arg("-o")
        .arg(&new)
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");

    let report = run_cli(&new, &["validate"]);
    assert!(report.status.success(), "{report:?}");
    assert!(report.stderr.is_empty(), "{report:?}");
    let read = |path: &Path| {
        let message = std::fs::read(path).unwrap();
        let (meta, objects) = tensogram::decode(&message, &Default::default()).unwrap();
        let names: Vec<Value> = meta
            .base
            .iter()
            .map(|entry| entry["name"].clone())
            .collect();
        let data: Vec<Vec<u8>> = objects.into_iter().map(|(_, data)| data).collect();
        (names, data)
    };
    assert_eq!(read(&new), read(&old));
}
