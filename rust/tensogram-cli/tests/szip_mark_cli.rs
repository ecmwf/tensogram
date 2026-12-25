// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! The frame header bit that says that `szip_block_offsets` are exact, through
//! the commands that write objects again or copy them.
//!
//! A command either copies a frame whole, bit and offsets and payload together,
//! or writes all of them anew.

use std::path::{Path, PathBuf};
use std::process::Command;

use tensogram::wire::DataObjectFlags;
use tensogram::{DecodeOptions, TensogramFile, decode, decode_range};

/// Written with exact offsets and the bit.
const EXACT: &str = "../tensogram/tests/wrong_offsets_0_24_0/exact.tgm";
/// Written by 0.24.0: wrong offsets, and no bit.
const WRONG: &str = "../tensogram/tests/wrong_offsets_0_24_0/szip.tgm";

fn run(args: &[&str]) {
    let status = Command::new(env!("CARGO_BIN_EXE_tensogram"))
        .args(args)
        .status()
        .unwrap();
    assert!(status.success(), "CLI failed: tensogram {}", args.join(" "));
}

/// Whether each object of the file says that its offsets are exact, after
/// requiring partial reads of it to be parts of the complete read.
fn marks(path: &Path) -> Vec<bool> {
    let file = TensogramFile::open(path).unwrap();
    let mut marks = Vec::new();
    for i in 0..file.message_count().unwrap() {
        let message = file.read_message(i).unwrap();
        let (_, objects) = decode(&message, &DecodeOptions::default()).unwrap();
        for (index, (desc, full)) in objects.iter().enumerate() {
            let len = desc.shape[0];
            let width = full.len() / len as usize;
            let (_, read) = decode_range(
                &message,
                index,
                &[(len / 2, len / 2)],
                &DecodeOptions::default(),
            )
            .unwrap();
            assert!(
                read[0] == full[(len / 2) as usize * width..(len / 2 * 2) as usize * width],
                "{}: object {index}",
                path.display()
            );
        }
        marks.extend(
            tensogram::frames(&message)
                .unwrap()
                .map(Result::unwrap)
                .filter(|frame| frame.frame_type.is_data_object())
                .map(|frame| frame.flags & DataObjectFlags::SZIP_OFFSETS_EXACT != 0),
        );
    }
    marks
}

/// The file that `command` writes from `input`.
fn written(dir: &Path, command: &str, input: &str) -> PathBuf {
    let out = dir.join(format!("{command}.tgm"));
    let out_arg = out.to_str().unwrap();
    match command {
        "set" => run(&["set", "-s", "centre=ecmwf", input, out_arg]),
        "copy" => run(&["copy", input, out_arg]),
        "merge" => run(&["merge", "-o", out_arg, input]),
        "reshuffle" => run(&["reshuffle", "-o", out_arg, input]),
        "split" => {
            let template = dir.join("split_[index].tgm");
            run(&["split", "-o", template.to_str().unwrap(), input]);
            // One message for each object, joined to look at them together.
            let mut parts: Vec<PathBuf> = std::fs::read_dir(dir)
                .unwrap()
                .map(|entry| entry.unwrap().path())
                .filter(|path| {
                    path.file_name()
                        .is_some_and(|name| name.to_string_lossy().starts_with("split_"))
                })
                .collect();
            parts.sort();
            let joined: Vec<u8> = parts
                .iter()
                .flat_map(|path| std::fs::read(path).unwrap())
                .collect();
            std::fs::write(&out, joined).unwrap();
        }
        other => panic!("{other}"),
    }
    out
}

#[test]
fn exact_objects_stay_marked() {
    for command in ["set", "copy", "merge", "reshuffle", "split"] {
        let dir = tempfile::tempdir().unwrap();
        let out = written(dir.path(), command, EXACT);
        assert_eq!(marks(&out), [true], "{command}");
    }
}

#[test]
fn rewritten_objects_get_the_bit_and_copied_ones_do_not() {
    for command in ["set", "copy", "merge", "reshuffle", "split"] {
        let dir = tempfile::tempdir().unwrap();
        let out = written(dir.path(), command, WRONG);
        assert_eq!(marks(&out), [command != "copy"; 5], "{command}");
    }
}
