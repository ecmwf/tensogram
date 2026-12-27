// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! NetCDF inputs built by a test, and the objects a conversion makes of them.

use std::path::{Path, PathBuf};
use std::sync::{PoisonError, RwLock};

use ciborium::Value as CborValue;
use tensogram::types::DataObjectDescriptor;
use tensogram::{DecodeOptions, Dtype, decode};
use tensogram_netcdf::{ConvertOptions, DataPipeline, NetcdfError, SplitBy, convert_netcdf_file};

/// Shared while a test has a NetCDF file open, and held alone while a child
/// process starts: a child inherits the open files of the other tests, and
/// with them their HDF5 locks, so they could not be opened again.
static OPEN_FILES: RwLock<()> = RwLock::new(());

/// Run `f`, which opens NetCDF files and closes them again.
pub fn with_files<T>(f: impl FnOnce() -> T) -> T {
    let _open = OPEN_FILES.read().unwrap_or_else(PoisonError::into_inner);
    f()
}

/// A NetCDF-4 file written by `fill`, in a directory that lives as long as
/// the returned value.
pub struct NcFile {
    _dir: tempfile::TempDir,
    pub path: PathBuf,
}

pub fn nc_file(fill: impl FnOnce(&mut netcdf::FileMut)) -> NcFile {
    let dir = tempfile::tempdir().expect("temporary directory");
    let path = dir.path().join("input.nc");
    with_files(|| {
        let mut file = netcdf::create(&path).expect("create NetCDF file");
        fill(&mut file);
    });
    NcFile { _dir: dir, path }
}

pub const SPLITS: [SplitBy; 3] = [SplitBy::File, SplitBy::Variable, SplitBy::Record];

pub fn packing(bits: u32) -> DataPipeline {
    DataPipeline {
        encoding: "simple_packing".to_string(),
        bits: Some(bits),
        ..Default::default()
    }
}

/// One decoded data object with its `base` entry.
pub struct Object {
    pub name: String,
    /// The message the object is in: the record, in a record split.
    pub message: usize,
    pub base: std::collections::BTreeMap<String, CborValue>,
    pub desc: DataObjectDescriptor,
    pub data: Vec<u8>,
}

impl Object {
    /// The values of a float32 or float64 object, as float64.
    pub fn floats(&self) -> Vec<f64> {
        match self.desc.dtype {
            Dtype::Float32 => self
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f64::from(f32::from_le_bytes(*b)))
                .collect(),
            Dtype::Float64 => self
                .data
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| f64::from_le_bytes(*b))
                .collect(),
            other => panic!("{}: not a float object but {other}", self.name),
        }
    }

    /// The map under `key` of the `base` entry (`netcdf` or `cf`).
    pub fn attributes(&self, key: &str) -> Vec<String> {
        match self.base.get(key) {
            Some(CborValue::Map(map)) => map
                .iter()
                .filter_map(|(k, _)| k.as_text().map(str::to_string))
                .collect(),
            None => Vec::new(),
            other => panic!("{}: '{key}' is not a map: {other:?}", self.name),
        }
    }
}

pub fn objects_of(messages: &[Vec<u8>]) -> Vec<Object> {
    let mut objects = Vec::new();
    for (message, bytes) in messages.iter().enumerate() {
        let (meta, decoded) = decode(bytes, &DecodeOptions::default()).expect("decode");
        for (base, (desc, data)) in meta.base.into_iter().zip(decoded) {
            let name = base
                .get("name")
                .and_then(|v| v.as_text())
                .expect("object name")
                .to_string();
            objects.push(Object {
                name,
                message,
                base,
                desc,
                data,
            });
        }
    }
    objects
}

pub fn messages(path: &Path, options: &ConvertOptions) -> Result<Vec<Vec<u8>>, NetcdfError> {
    with_files(|| convert_netcdf_file(path, options))
}

pub fn convert(path: &Path, options: &ConvertOptions) -> Vec<Object> {
    objects_of(&messages(path, options).expect("convert"))
}

pub fn named<'a>(objects: &'a [Object], name: &str) -> &'a Object {
    objects
        .iter()
        .find(|o| o.name == name)
        .unwrap_or_else(|| panic!("no object '{name}'"))
}

/// Set for the child process that [`warnings_of`] starts.
const CHILD_INPUT: &str = "TENSOGRAM_NETCDF_TEST_INPUT";
const CHILD_SPLIT: &str = "TENSOGRAM_NETCDF_TEST_SPLIT";
const CHILD_ENCODING: &str = "TENSOGRAM_NETCDF_TEST_ENCODING";

/// The body of the test `convert_in_a_child_process`, which every test binary
/// that calls [`warnings_of`] must have: warnings go to the standard error of
/// the process, so they are read from a process of their own.
pub fn child_conversion() {
    let Ok(path) = std::env::var(CHILD_INPUT) else {
        return;
    };
    let split_by = match std::env::var(CHILD_SPLIT).as_deref() {
        Ok("variable") => SplitBy::Variable,
        Ok("record") => SplitBy::Record,
        _ => SplitBy::File,
    };
    let options = ConvertOptions {
        split_by,
        cf: true,
        encode_options: tensogram::EncodeOptions {
            allow_inf: true,
            ..Default::default()
        },
        pipeline: DataPipeline {
            encoding: std::env::var(CHILD_ENCODING).expect("encoding"),
            ..Default::default()
        },
    };
    convert_netcdf_file(Path::new(&path), &options).expect("convert");
}

/// The warnings a conversion with `--cf` prints, one per line.
pub fn warnings_of(path: &Path, split_by: &SplitBy, encoding: &str) -> Vec<String> {
    let split_by = match split_by {
        SplitBy::File => "file",
        SplitBy::Variable => "variable",
        SplitBy::Record => "record",
    };
    let mut command = std::process::Command::new(std::env::current_exe().expect("test binary"));
    command
        .args(["--exact", "convert_in_a_child_process", "--nocapture"])
        .env(CHILD_INPUT, path)
        .env(CHILD_SPLIT, split_by)
        .env(CHILD_ENCODING, encoding)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    let child = {
        let _none_open = OPEN_FILES.write().unwrap_or_else(PoisonError::into_inner);
        command.spawn().expect("run the test binary")
    };
    let output = child.wait_with_output().expect("wait for the test binary");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "child conversion failed: {stderr}");
    stderr
        .lines()
        .filter(|line| line.starts_with("warning:"))
        .map(str::to_string)
        .collect()
}
