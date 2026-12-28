// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! Tensogram Python bindings via PyO3.
//!
//! Exposes the tensogram library as a native Python module with
//! numpy integration. All tensor data crosses the boundary as numpy arrays.

use std::collections::BTreeMap;
use std::ffi::CString;
use std::path::Path;

use numpy::{PyArrayDescrMethods, PyArrayMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::create_exception;
use pyo3::exceptions::{
    PyException, PyIOError, PyOverflowError, PyRuntimeError, PyUserWarning, PyValueError,
};
// `PyFileNotFoundError` is only referenced from the GRIB/NetCDF converter
// error-mapping helpers, which are themselves cfg-gated.  Gate the import
// so `--no-default-features --features async` builds do not warn.
#[cfg(any(feature = "grib", feature = "netcdf"))]
use pyo3::exceptions::PyFileNotFoundError;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::{PyBytes, PyDict, PyList, PyMemoryView};

#[cfg(feature = "async")]
use std::sync::Arc;

#[cfg(feature = "async")]
use tensogram_lib::AsyncStreamingEncoder;
use tensogram_lib::validate::{
    ValidateOptions, ValidationLevel, validate_buffer as core_validate_buffer,
    validate_file as core_validate_file, validate_message,
};
use tensogram_lib::{
    ByteOrder, DataObjectDescriptor, DecodeOptions, Dtype, EncodeOptions, FrameType,
    GlobalMetadata, MessageLayout, ObjectIter as CoreObjectIter, RESERVED_KEY, RemoteScanOptions,
    ScanOptions as CoreScanOptions, StreamingEncoder, TensogramError, TensogramFile,
    compute_common, data_object_inline_hashes, decode, decode_descriptors, decode_metadata,
    decode_object, decode_range, decode_range_from_payload, encode, encode_pre_encoded,
    frames as core_frames, message_header as core_message_header, objects as core_objects,
    objects_metadata as core_objects_metadata, parse_hash_name, scan, scan_file,
    scan_file_with_options, scan_with_options,
};

type PyObject = Py<PyAny>;

// ---------------------------------------------------------------------------
// Error conversion
// ---------------------------------------------------------------------------

// Dedicated exception types for decode-time integrity failures.
// Hierarchy:
//
//     Exception
//       └── tensogram.IntegrityError                       (base)
//             ├── tensogram.MissingHashError               (HASH_PRESENT clear)
//             └── tensogram.HashMismatchError              (slot disagrees)
//
// Lets users catch the family with `except IntegrityError:` and
// distinguish with `isinstance(...)` when they care.  Both
// classes also carry the structured `object_index` /
// `expected` / `actual` attributes via Python-side post-
// construction in the module init below.
create_exception!(tensogram, IntegrityError, PyException);
create_exception!(tensogram, MissingHashError, IntegrityError);
create_exception!(tensogram, HashMismatchError, IntegrityError);

fn to_py_err(e: TensogramError) -> PyErr {
    match e {
        TensogramError::Framing(msg) => PyValueError::new_err(format!("FramingError: {msg}")),
        TensogramError::Metadata(msg) => PyValueError::new_err(format!("MetadataError: {msg}")),
        TensogramError::Encoding(msg) => PyValueError::new_err(format!("EncodingError: {msg}")),
        TensogramError::Compression(msg) => {
            PyValueError::new_err(format!("CompressionError: {msg}"))
        }
        TensogramError::Object(msg) => PyValueError::new_err(format!("ObjectError: {msg}")),
        TensogramError::Io(e) => PyIOError::new_err(format!("{e}")),
        TensogramError::HashMismatch {
            object_index,
            expected,
            actual,
        } => {
            let idx = match object_index {
                Some(i) => i.to_string(),
                None => "?".to_string(),
            };
            // The Display form is the user-facing stringification;
            // structured fields are also attached to the exception
            // instance via `set_attr` below (see
            // `attach_hash_mismatch_attrs`) so user code can write
            // `except HashMismatchError as e: e.object_index`
            // rather than parsing the string.
            let err = HashMismatchError::new_err(format!(
                "HashMismatch: object_index={idx}, expected={expected}, actual={actual}"
            ));
            attach_hash_mismatch_attrs(&err, object_index, &expected, &actual);
            err
        }
        TensogramError::MissingHash { object_index } => {
            let err = MissingHashError::new_err(format!(
                "MissingHash: object_index={object_index}; \
                 the message was encoded with hashing=false (HASH_PRESENT flag clear) — \
                 re-encode with hashing=true or call decode without verify_hash=True"
            ));
            attach_missing_hash_attrs(&err, object_index);
            err
        }
        TensogramError::Remote(msg) => PyIOError::new_err(format!("RemoteError: {msg}")),
        // `TensogramError` is `#[non_exhaustive]` (Wave 4); future
        // variants surface here as a generic `ValueError` carrying
        // their `Display` form until a more specific Python
        // exception type is wired in.
        other => PyValueError::new_err(format!("TensogramError: {other}")),
    }
}

/// Best-effort attachment of structured fields to a Python
/// exception instance.  `set_attr` failure here is silent because
/// the user-visible string is still informative; we don't want to
/// shadow the underlying error with a meta-error.
fn attach_missing_hash_attrs(err: &PyErr, object_index: usize) {
    Python::attach(|py| {
        let value = err.value(py);
        let _ = value.setattr("object_index", object_index);
    });
}

fn attach_hash_mismatch_attrs(
    err: &PyErr,
    object_index: Option<usize>,
    expected: &str,
    actual: &str,
) {
    Python::attach(|py| {
        let value = err.value(py);
        let _ = value.setattr("object_index", object_index);
        let _ = value.setattr("expected", expected);
        let _ = value.setattr("actual", actual);
    });
}

// ---------------------------------------------------------------------------
// Open-method helpers
// ---------------------------------------------------------------------------

/// Parse a `storage_options` PyDict into the `BTreeMap<String, String>` shape
/// expected by `TensogramFile::open_remote*`.  Errors at the call site so
/// async entry points fail before any await.
fn parse_storage_options(
    storage_options: Option<&Bound<'_, PyDict>>,
) -> PyResult<BTreeMap<String, String>> {
    match storage_options {
        Some(dict) => {
            let mut map = BTreeMap::new();
            for (k, v) in dict.iter() {
                let key: String = k.extract()?;
                let val: String = v.extract::<String>().or_else(|_| {
                    v.str().map(|s| s.to_string()).map_err(|_| {
                        PyValueError::new_err(format!(
                            "storage_options value for key '{key}' must be convertible to string"
                        ))
                    })
                })?;
                map.insert(key, val);
            }
            Ok(map)
        }
        None => Ok(BTreeMap::new()),
    }
}

/// Always pass explicit `RemoteScanOptions` to the Rust layer so the
/// caller's `bidirectional=False` opt-out survives any future change
/// to `RemoteScanOptions::default()` — collapsing `false` to `None`
/// would silently flip with the default.
fn scan_opts_for(bidirectional: bool) -> Option<RemoteScanOptions> {
    Some(RemoteScanOptions { bidirectional })
}

// ---------------------------------------------------------------------------
// CBOR ↔ Python conversion
// ---------------------------------------------------------------------------

fn cbor_to_py(py: Python<'_>, val: &ciborium::Value) -> PyResult<PyObject> {
    match val {
        ciborium::Value::Text(s) => Ok(s.into_pyobject(py)?.into_any().unbind()),
        ciborium::Value::Integer(i) => {
            let n: i128 = (*i).into();
            Ok(n.into_pyobject(py)?.into_any().unbind())
        }
        ciborium::Value::Float(f) => Ok(f.into_pyobject(py)?.into_any().unbind()),
        ciborium::Value::Bool(b) => Ok((*b).into_pyobject(py)?.to_owned().into_any().unbind()),
        ciborium::Value::Null => Ok(py.None()),
        ciborium::Value::Array(arr) => {
            let items: PyResult<Vec<PyObject>> = arr.iter().map(|v| cbor_to_py(py, v)).collect();
            let list = PyList::new(py, items?)?;
            Ok(list.into_any().unbind())
        }
        ciborium::Value::Map(entries) => {
            let dict = PyDict::new(py);
            for (k, v) in entries {
                let key = cbor_to_py(py, k)?;
                let val = cbor_to_py(py, v)?;
                dict.set_item(key, val)?;
            }
            Ok(dict.into_any().unbind())
        }
        ciborium::Value::Bytes(b) => Ok(PyBytes::new(py, b).into_any().unbind()),
        _ => Ok(format!("{val:?}").into_pyobject(py)?.into_any().unbind()),
    }
}

/// Convert a Python value to CBOR.  `key` builds the path of the value
/// (such as `base[0].mars.levels[2]`) for error messages.
///
/// Integers are written exactly or rejected, never rounded: the range is that
/// of a signed or unsigned 64-bit integer, which every reader can hold.  CBOR
/// itself reaches down to -2^64, but below -2^63 C, C++ and Fortran could not
/// read the value back as an integer.
fn py_to_cbor(obj: &Bound<'_, pyo3::PyAny>, key: &dyn Fn() -> String) -> PyResult<ciborium::Value> {
    if let Ok(s) = obj.extract::<String>() {
        return Ok(ciborium::Value::Text(s));
    }
    if let Ok(b) = obj.extract::<bool>() {
        return Ok(ciborium::Value::Bool(b));
    }
    match obj.extract::<i64>() {
        Ok(i) => return Ok(ciborium::Value::Integer(i.into())),
        // Only an integer overflows, and it must not fall through to the
        // float conversion below.
        Err(e) if e.is_instance_of::<PyOverflowError>(obj.py()) => {
            return match obj.extract::<u64>() {
                Ok(u) => Ok(ciborium::Value::Integer(u.into())),
                Err(_) => Err(integer_out_of_range(obj, &key())),
            };
        }
        Err(_) => {}
    }
    if let Ok(f) = obj.extract::<f64>() {
        return Ok(ciborium::Value::Float(f));
    }
    if obj.is_none() {
        return Ok(ciborium::Value::Null);
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        let mut entries = Vec::new();
        for (k, v) in dict.iter() {
            let value_key = || format!("{}.{k}", key());
            entries.push((py_to_cbor(&k, key)?, py_to_cbor(&v, &value_key)?));
        }
        return Ok(ciborium::Value::Map(entries));
    }
    if let Ok(list) = obj.cast::<PyList>() {
        let items: PyResult<Vec<_>> = list
            .iter()
            .enumerate()
            .map(|(i, v)| py_to_cbor(&v, &|| format!("{}[{i}]", key())))
            .collect();
        return Ok(ciborium::Value::Array(items?));
    }
    Err(PyValueError::new_err(format!(
        "cannot convert {} to CBOR",
        obj.get_type().name()?
    )))
}

fn integer_out_of_range(obj: &Bound<'_, pyo3::PyAny>, key: &str) -> PyErr {
    // Python refuses to print integers of more than a few thousand digits.
    let value = obj.str().map_or_else(
        |_| "(too many digits to print)".to_string(),
        |s| s.to_string(),
    );
    PyValueError::new_err(format!(
        "integer at key '{key}' is out of range: {value}. Metadata integers go from \
         -2**63 to 2**64 - 1; store it as text, for example str(value)"
    ))
}

fn extra_to_py(py: Python<'_>, extra: &BTreeMap<String, ciborium::Value>) -> PyResult<PyObject> {
    let dict = PyDict::new(py);
    for (k, v) in extra {
        dict.set_item(k, cbor_to_py(py, v)?)?;
    }
    Ok(dict.into_any().unbind())
}

// ---------------------------------------------------------------------------
// PyDataObjectDescriptor — wraps DataObjectDescriptor (merged tensor + encoding)
// ---------------------------------------------------------------------------

/// Describes a single data object in a Tensogram message.
///
/// Contains both tensor metadata (shape, dtype, strides) and encoding
/// pipeline info (byte_order, encoding, filter, compression, params).
/// Returned alongside decoded numpy arrays from ``decode()`` and friends.
#[pyclass(name = "DataObjectDescriptor", from_py_object)]
#[derive(Clone)]
struct PyDataObjectDescriptor {
    inner: DataObjectDescriptor,
    /// The inline xxh3 hash of the object's frame, taken when it was read.
    hash: Option<u64>,
}

#[pymethods]
impl PyDataObjectDescriptor {
    // ── Tensor metadata ──

    #[getter]
    fn obj_type(&self) -> &str {
        &self.inner.obj_type
    }

    #[getter]
    fn ndim(&self) -> u64 {
        self.inner.ndim
    }

    #[getter]
    fn shape(&self) -> Vec<u64> {
        self.inner.shape.clone()
    }

    #[getter]
    fn strides(&self) -> Vec<u64> {
        self.inner.strides.clone()
    }

    #[getter]
    fn dtype(&self) -> String {
        self.inner.dtype.to_string()
    }

    // ── Encoding pipeline ──

    #[getter]
    fn byte_order(&self) -> &str {
        match self.inner.byte_order {
            ByteOrder::Big => "big",
            ByteOrder::Little => "little",
        }
    }

    #[getter]
    fn encoding(&self) -> &str {
        &self.inner.encoding
    }

    #[getter]
    fn filter(&self) -> &str {
        &self.inner.filter
    }

    #[getter]
    fn compression(&self) -> &str {
        &self.inner.compression
    }

    #[getter]
    fn params(&self, py: Python<'_>) -> PyResult<PyObject> {
        extra_to_py(py, &self.inner.params)
    }

    /// The hash stored with the object, as
    /// ``{"type": "xxh3", "value": "<16 hex digits>"}``, or ``None`` when
    /// the message was written without hashes.
    ///
    /// It is the xxh3-64 digest of the object's frame, read along with the
    /// object; reading it here does not check it against the data.  Decode
    /// with ``verify_hash=True`` or call :func:`tensogram.validate` for that.
    /// :func:`tensogram.object_inline_hashes` gives the digests of a whole
    /// message.
    #[getter]
    fn hash<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.hash
            .map(|digest| {
                let dict = PyDict::new(py);
                dict.set_item("type", tensogram_lib::HASH_ALGORITHM_NAME)?;
                dict.set_item("value", format!("{digest:016x}"))?;
                Ok(dict)
            })
            .transpose()
    }

    fn __repr__(&self) -> String {
        format!(
            "DataObjectDescriptor(type='{}', shape={:?}, dtype='{}', encoding='{}', compression='{}')",
            self.inner.obj_type,
            self.inner.shape,
            self.inner.dtype,
            self.inner.encoding,
            self.inner.compression,
        )
    }
}

// ---------------------------------------------------------------------------
// PyMetadata — wraps GlobalMetadata
//
// Python name kept as "Metadata" for backward compatibility with callers that
// already do `tensogram.Metadata`. Internals now use GlobalMetadata (v2).
// Per-object metadata lives in `base[i]`, with `_reserved_.tensor` auto-populated
// by the encoder. Client-writable message-level metadata goes in `extra`.
// ---------------------------------------------------------------------------

/// Message-level metadata.
///
/// Access wire-format version via ``meta.version`` (always ``3`` in the
/// current library — sourced from the preamble, not from any CBOR
/// field).  Per-object metadata lives in ``meta.base``; extra keys are
/// reachable via dict syntax (``meta["mars"]``, ``"mars" in meta``,
/// ``meta.extra``).
#[pyclass(name = "Metadata", from_py_object)]
#[derive(Clone)]
struct PyMetadata {
    inner: GlobalMetadata,
}

#[pymethods]
impl PyMetadata {
    /// Wire-format version of the message this metadata came from.
    ///
    /// The value is sourced from the preamble (see
    /// `plans/WIRE_FORMAT.md` §3) — not from any CBOR key.  In the
    /// current library this always returns :data:`tensogram.WIRE_VERSION`
    /// (``3``) because the decoder rejects any other preamble version.
    #[getter]
    fn version(&self) -> u16 {
        tensogram_lib::WIRE_VERSION
    }

    /// Per-object metadata list.  ``meta.base[i]`` is a dict of
    /// ALL metadata for the *i*-th data object.
    #[getter]
    fn base(&self, py: Python<'_>) -> PyResult<PyObject> {
        let items: Vec<PyObject> = self
            .inner
            .base
            .iter()
            .map(|m| extra_to_py(py, m))
            .collect::<PyResult<Vec<_>>>()?;
        let list = pyo3::types::PyList::new(py, items)?;
        Ok(list.into_any().unbind())
    }

    /// Library-reserved metadata (read-only — provenance info).
    #[getter]
    fn reserved(&self, py: Python<'_>) -> PyResult<PyObject> {
        extra_to_py(py, &self.inner.reserved)
    }

    /// Client-writable extra metadata (message-level annotations).
    #[getter]
    fn extra(&self, py: Python<'_>) -> PyResult<PyObject> {
        extra_to_py(py, &self.inner.extra)
    }

    /// Dictionary-style access: ``meta["key"]``.
    ///
    /// Searches ``base`` entries first (first match, skipping ``_reserved_``
    /// keys within each entry), then ``extra``.  Raises ``KeyError`` if the
    /// key is not found.
    fn __getitem__(&self, py: Python<'_>, key: &str) -> PyResult<PyObject> {
        match self.flat_get(key) {
            Some(v) => cbor_to_py(py, v),
            None => Err(pyo3::exceptions::PyKeyError::new_err(key.to_string())),
        }
    }

    /// Membership test: ``"key" in meta``.
    fn __contains__(&self, key: &str) -> bool {
        self.flat_get(key).is_some()
    }

    /// Number of data objects (length of ``base``).
    #[getter]
    fn num_objects(&self) -> usize {
        self.inner.num_objects()
    }

    /// Mapping-style ``meta.get(key, default=None)``.
    ///
    /// Flat (single top-level) key access with the same first-match search
    /// as ``meta[key]`` / ``key in meta`` — each ``base[i]`` (skipping
    /// ``_reserved_``) then ``extra`` — but returns *default* (``None`` when
    /// omitted) instead of raising ``KeyError``.  This is **not** dot-path
    /// access; use :meth:`get_path` for ``"a.b.c"`` navigation.
    #[pyo3(signature = (key, default=None))]
    fn get(&self, py: Python<'_>, key: &str, default: Option<PyObject>) -> PyResult<PyObject> {
        match self.flat_get(key) {
            Some(v) => cbor_to_py(py, v),
            None => Ok(default.unwrap_or_else(|| py.None())),
        }
    }

    /// Ordered, unique top-level keys reachable via ``meta[key]``.
    ///
    /// The union of each ``base[i]``'s keys (excluding ``_reserved_``) then
    /// ``extra``'s keys, de-duplicated preserving first-seen order.  Agrees
    /// with ``in`` / ``__getitem__`` / :meth:`get` / ``iter(meta)``.
    fn keys(&self, py: Python<'_>) -> PyResult<PyObject> {
        let keys: Vec<&str> = self
            .message_level_entries()
            .iter()
            .map(|&(k, _)| k)
            .collect();
        let list = PyList::new(py, keys)?;
        Ok(list.into_any().unbind())
    }

    /// First-match values paired with :meth:`keys`, in the same order.
    fn values(&self, py: Python<'_>) -> PyResult<PyObject> {
        let entries = self.message_level_entries();
        let mut vals: Vec<PyObject> = Vec::with_capacity(entries.len());
        for &(_, v) in &entries {
            vals.push(cbor_to_py(py, v)?);
        }
        let list = PyList::new(py, vals)?;
        Ok(list.into_any().unbind())
    }

    /// ``(key, value)`` pairs for :meth:`keys`, in the same order.
    fn items(&self, py: Python<'_>) -> PyResult<PyObject> {
        let entries = self.message_level_entries();
        let mut pairs: Vec<PyObject> = Vec::with_capacity(entries.len());
        for &(k, v) in &entries {
            let key_obj = k.into_pyobject(py)?.into_any().unbind();
            let val_obj = cbor_to_py(py, v)?;
            let tuple = pyo3::types::PyTuple::new(py, [key_obj, val_obj])?;
            pairs.push(tuple.into_any().unbind());
        }
        let list = PyList::new(py, pairs)?;
        Ok(list.into_any().unbind())
    }

    /// Iterate the message-level keys (mirrors :meth:`keys`).
    fn __iter__(&self, py: Python<'_>) -> PyResult<PyObject> {
        let keys: Vec<&str> = self
            .message_level_entries()
            .iter()
            .map(|&(k, _)| k)
            .collect();
        let list = PyList::new(py, keys)?;
        let iter = list.into_any().try_iter()?;
        Ok(iter.into_any().unbind())
    }

    /// Number of message-level keys (mirrors ``len(list(meta))``).
    fn __len__(&self) -> usize {
        self.message_level_entries().len()
    }

    // ── Dot-path helpers (precise, no coercion — delegate to core) ──

    /// ``True`` if a message-level dot-path resolves to a value (any type).
    ///
    /// Mirrors ``GlobalMetadata::contains``: first-match across ``base[i]``
    /// (``_reserved_`` hidden at the first segment) then ``_extra_``.
    fn has_path(&self, path: &str) -> bool {
        self.inner.contains(path)
    }

    /// Message-level dot-path lookup, e.g. ``meta.get_path("mars.class")``.
    ///
    /// Returns *default* (``None`` when omitted) if the path is absent.
    /// Precise — no cross-type coercion.
    #[pyo3(signature = (path, default=None))]
    fn get_path(
        &self,
        py: Python<'_>,
        path: &str,
        default: Option<PyObject>,
    ) -> PyResult<PyObject> {
        match self.inner.get_value(path) {
            Some(v) => cbor_to_py(py, v),
            None => Ok(default.unwrap_or_else(|| py.None())),
        }
    }

    /// ``True`` if a dot-path resolves within ``base[obj]`` only.
    ///
    /// No ``_extra_`` fallback, no cross-object first-match, ``_reserved_``
    /// hidden at the first segment.
    fn has_path_at(&self, obj: usize, path: &str) -> bool {
        self.inner.contains_at(obj, path)
    }

    /// Per-object dot-path lookup scoped to ``base[obj]``.
    ///
    /// Returns *default* (``None`` when omitted) if the path is absent.
    #[pyo3(signature = (obj, path, default=None))]
    fn get_path_at(
        &self,
        py: Python<'_>,
        obj: usize,
        path: &str,
        default: Option<PyObject>,
    ) -> PyResult<PyObject> {
        match self.inner.get_value_at(obj, path) {
            Some(v) => cbor_to_py(py, v),
            None => Ok(default.unwrap_or_else(|| py.None())),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "Metadata(version={}, base_len={}, extra_keys={:?})",
            tensogram_lib::WIRE_VERSION,
            self.inner.base.len(),
            self.inner.extra.keys().collect::<Vec<_>>()
        )
    }
}

// Private (non-Python) helpers shared by the Mapping methods above.  Kept in a
// plain `impl` block so they are NOT exported as `#[pymethods]`.
impl PyMetadata {
    /// Flat-key message-level first-match lookup (mirrors ``__getitem__``):
    /// the first ``base[i]`` containing `key` (skipping ``_reserved_``), then
    /// ``extra``.  Returns the borrowed CBOR value, or `None` if absent.
    fn flat_get(&self, key: &str) -> Option<&ciborium::Value> {
        if key != RESERVED_KEY {
            for entry in &self.inner.base {
                if let Some(v) = entry.get(key) {
                    return Some(v);
                }
            }
        }
        self.inner.extra.get(key)
    }

    /// Ordered, de-duplicated ``(key, value)`` view of the message-level keys
    /// reachable via ``__getitem__``: each ``base[i]``'s entries (excluding
    /// ``_reserved_``) then ``extra``'s, preserving first-seen order. Pairing
    /// each key with its first-match value in one pass lets ``keys`` /
    /// ``values`` / ``items`` share a single source of truth without a
    /// follow-up lookup (and thus no infallible `expect`).
    fn message_level_entries(&self) -> Vec<(&str, &ciborium::Value)> {
        let mut seen: std::collections::HashSet<&str> = std::collections::HashSet::new();
        let mut out: Vec<(&str, &ciborium::Value)> = Vec::new();
        for entry in &self.inner.base {
            for (k, v) in entry {
                if k == RESERVED_KEY {
                    continue;
                }
                if seen.insert(k.as_str()) {
                    out.push((k.as_str(), v));
                }
            }
        }
        for (k, v) in &self.inner.extra {
            if seen.insert(k.as_str()) {
                out.push((k.as_str(), v));
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// PyMessageLayout — wraps MessageLayout
// ---------------------------------------------------------------------------

/// Byte offset and length of a single message inside a ``.tgm`` file.
///
/// Direct binding of the Rust core :class:`tensogram::MessageLayout`,
/// returned in scan order by :meth:`TensogramFile.message_layouts`.
///
/// Exposes ``offset`` and ``length`` read-only attributes and also
/// behaves like a 2-tuple (``len(layout) == 2``; ``layout[0]`` is the
/// offset, ``layout[1]`` the length), so ``off, length = layout`` works.
#[pyclass(name = "MessageLayout", skip_from_py_object)]
#[derive(Clone)]
struct PyMessageLayout {
    /// Byte offset of the message preamble.
    #[pyo3(get)]
    offset: u64,
    /// Total message length in bytes (preamble through postamble).
    #[pyo3(get)]
    length: u64,
}

#[pymethods]
impl PyMessageLayout {
    fn __repr__(&self) -> String {
        format!(
            "MessageLayout(offset={}, length={})",
            self.offset, self.length
        )
    }

    fn __len__(&self) -> usize {
        2
    }

    /// Tuple-style access: ``layout[0]`` → offset, ``layout[1]`` → length.
    fn __getitem__(&self, py: Python<'_>, index: isize) -> PyResult<PyObject> {
        match index {
            0 | -2 => Ok(self.offset.into_pyobject(py)?.into_any().unbind()),
            1 | -1 => Ok(self.length.into_pyobject(py)?.into_any().unbind()),
            _ => Err(pyo3::exceptions::PyIndexError::new_err(
                "MessageLayout index out of range (expected 0 or 1)",
            )),
        }
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.offset == other.offset && self.length == other.length
    }
}

// ---------------------------------------------------------------------------
// PyTensogramFile — wraps TensogramFile
// ---------------------------------------------------------------------------

/// File-based Tensogram container.
///
/// Supports context manager protocol::
///
///     with tensogram.TensogramFile.create("out.tgm") as f:
///         f.append(meta, [(desc, data)])
///
///     with tensogram.TensogramFile.open("out.tgm") as f:
///         meta, objects = f.decode_message(0)
///
/// Use ``len(f)`` to get the message count.
#[pyclass(name = "TensogramFile")]
struct PyTensogramFile {
    file: TensogramFile,
}

#[pymethods]
impl PyTensogramFile {
    #[staticmethod]
    #[pyo3(signature = (source, *, bidirectional=true))]
    fn open(py: Python<'_>, source: &str, bidirectional: bool) -> PyResult<Self> {
        let scan_opts = scan_opts_for(bidirectional);
        let source = source.to_string();
        let file = py
            .detach(|| TensogramFile::open_source(&source, scan_opts))
            .map_err(to_py_err)?;
        Ok(PyTensogramFile { file })
    }

    #[staticmethod]
    #[pyo3(signature = (source, storage_options=None, *, bidirectional=true))]
    fn open_remote(
        py: Python<'_>,
        source: &str,
        storage_options: Option<&Bound<'_, PyDict>>,
        bidirectional: bool,
    ) -> PyResult<Self> {
        let opts = parse_storage_options(storage_options)?;
        let scan_opts = scan_opts_for(bidirectional);
        let source = source.to_string();
        let file = py
            .detach(|| TensogramFile::open_remote(&source, &opts, scan_opts))
            .map_err(to_py_err)?;
        Ok(PyTensogramFile { file })
    }

    /// Create a new file (truncates if exists).
    #[staticmethod]
    fn create(path: &str) -> PyResult<Self> {
        let file = TensogramFile::create(path).map_err(to_py_err)?;
        Ok(PyTensogramFile { file })
    }

    /// Open a local file with memory-mapped I/O for zero-copy scans.
    ///
    /// Direct binding of the Rust core ``TensogramFile::open_mmap``
    /// (Cargo feature ``mmap``, enabled by default in this build).  The
    /// file is mapped into memory and the boundary scan runs directly on
    /// the mapped buffer; :meth:`read_message` copies out of the mapped
    /// region.  Memory-mapped files are read-only — :meth:`append` raises.
    ///
    /// Availability can be probed at runtime via ``tensogram.__has_mmap__``.
    ///
    /// Args:
    ///     path: Path to a local ``.tgm`` file.
    ///
    /// Raises:
    ///     OSError: If the file cannot be opened or mapped.
    #[cfg(feature = "mmap")]
    #[staticmethod]
    fn open_mmap(py: Python<'_>, path: &str) -> PyResult<Self> {
        let path = path.to_string();
        let file = py
            .detach(|| TensogramFile::open_mmap(&path))
            .map_err(to_py_err)?;
        Ok(PyTensogramFile { file })
    }

    /// Number of valid messages in the file.
    fn message_count(&self, py: Python<'_>) -> PyResult<usize> {
        py.detach(|| self.file.message_count()).map_err(to_py_err)
    }

    /// Per-message ``(offset, length)`` layout, in scan order.
    ///
    /// Direct binding of the Rust core ``TensogramFile::message_layouts``.
    /// Triggers a full scan if the file has not yet been scanned, then
    /// returns one :class:`MessageLayout` per message — each carrying the
    /// byte ``offset`` of the preamble and the total ``length`` (preamble
    /// through postamble).  ``offset + length`` lands on the first byte of
    /// the next message, or EOF for the last one.
    ///
    /// A :class:`MessageLayout` also unpacks like a 2-tuple, so both
    /// ``layout.offset`` / ``layout.length`` and ``off, length = layout``
    /// work.
    ///
    /// Example::
    ///
    ///     with tensogram.TensogramFile.open("data.tgm") as f:
    ///         for layout in f.message_layouts():
    ///             print(layout.offset, layout.length)
    fn message_layouts(&self, py: Python<'_>) -> PyResult<Vec<PyMessageLayout>> {
        let layouts = py
            .detach(|| self.file.message_layouts())
            .map_err(to_py_err)?;
        Ok(layouts
            .into_iter()
            .map(|MessageLayout { offset, length }| PyMessageLayout { offset, length })
            .collect())
    }

    /// Append one message.
    ///
    /// Args:
    ///     global_meta_dict: ``{"base": [...], ...}`` with any extra keys.
    ///     descriptors_and_data: list of ``(descriptor_dict, data)`` pairs.
    ///         Each descriptor_dict requires ``type``, ``shape``, ``dtype`` and
    ///         optionally ``byte_order``, ``encoding``, ``filter``, ``compression``.
    ///         The data is taken as by :func:`encode`.
    ///     hash: ``"xxh3"`` (default) or ``None`` to skip hashing.
    ///     threads: thread budget (0 = sequential / env fallback).
    ///     parallel_threshold_bytes: payload size from which the thread budget
    ///         is used (``None`` = 64 KiB, ``0`` = always).
    ///     aggregate_hash: aggregate hash frame placement — ``"auto"``
    ///         (default), ``"none"``, ``"header"``, ``"footer"``, ``"both"``.
    ///     compression_backend: szip / zstd implementation — ``"auto"``
    ///         (default), ``"ffi"``, ``"pure"``.
    #[pyo3(
        signature = (
            global_meta_dict,
            descriptors_and_data,
            hash=Some("xxh3"),
            threads=0,
            allow_nan=false,
            allow_inf=false,
            nan_mask_method=None,
            pos_inf_mask_method=None,
            neg_inf_mask_method=None,
            small_mask_threshold_bytes=None,
            aggregate_hash=None,
            compression_backend=None,
            parallel_threshold_bytes=None,
        )
    )]
    #[allow(clippy::too_many_arguments)]
    fn append(
        &mut self,
        py: Python<'_>,
        global_meta_dict: &Bound<'_, PyDict>,
        descriptors_and_data: &Bound<'_, PyList>,
        hash: Option<&str>,
        threads: u32,
        allow_nan: bool,
        allow_inf: bool,
        nan_mask_method: Option<&str>,
        pos_inf_mask_method: Option<&str>,
        neg_inf_mask_method: Option<&str>,
        small_mask_threshold_bytes: Option<usize>,
        aggregate_hash: Option<&str>,
        compression_backend: Option<&str>,
        parallel_threshold_bytes: Option<usize>,
    ) -> PyResult<()> {
        let global_meta = dict_to_global_metadata(global_meta_dict)?;
        let pairs = extract_descriptor_data_pairs(py, descriptors_and_data, allow_nan)?;
        let refs: Vec<(&DataObjectDescriptor, &[u8])> =
            pairs.iter().map(|(d, b)| (d, b.as_slice())).collect();

        let options = make_encode_options_full(
            hash,
            threads,
            parallel_threshold_bytes,
            allow_nan,
            allow_inf,
            nan_mask_method,
            pos_inf_mask_method,
            neg_inf_mask_method,
            small_mask_threshold_bytes,
            aggregate_hash,
            compression_backend,
        )?;
        py.detach(|| self.file.append(&global_meta, &refs, &options))
            .map_err(to_py_err)
    }

    /// Decode message at *index* → ``Message(metadata, objects)``.
    ///
    /// Set *native_byte_order* to ``False`` to get wire-order bytes (default ``True``).
    /// Set *threads* to ``N`` to spend a budget of ``N`` threads on decoding
    /// (0 = sequential / env fallback).
    /// The budget is used for payloads of at least *parallel_threshold_bytes*
    /// bytes (``None`` = 64 KiB, ``0`` = always).
    #[pyo3(
        signature = (
            index,
            native_byte_order=true,
            threads=0,
            restore_non_finite=true,
            verify_hash=false,
            parallel_threshold_bytes=None,
        )
    )]
    #[allow(clippy::too_many_arguments)]
    fn decode_message(
        &self,
        py: Python<'_>,
        index: usize,
        native_byte_order: bool,
        threads: u32,
        restore_non_finite: bool,
        verify_hash: bool,
        parallel_threshold_bytes: Option<usize>,
    ) -> PyResult<PyObject> {
        let options = DecodeOptions {
            native_byte_order,
            threads,
            parallel_threshold_bytes,
            restore_non_finite,
            verify_hash,
            ..Default::default()
        };
        let (global_meta, data_objects, hashes) = py
            .detach(|| {
                let msg = self.file.read_message(index)?;
                decode_with_hashes(&msg, &options)
            })
            .map_err(to_py_err)?;
        let result_list = data_objects_to_python(py, &data_objects, &hashes)?;
        pack_message(py, PyMetadata { inner: global_meta }, result_list)
    }

    fn file_decode_metadata(&self, py: Python<'_>, msg_index: usize) -> PyResult<PyObject> {
        let meta = py
            .detach(|| self.file.decode_metadata(msg_index))
            .map_err(to_py_err)?;
        Ok(PyMetadata { inner: meta }
            .into_pyobject(py)?
            .into_any()
            .unbind())
    }

    fn file_decode_descriptors(&self, py: Python<'_>, msg_index: usize) -> PyResult<PyObject> {
        let (meta, descriptors) = py
            .detach(|| self.file.decode_descriptors_with_hashes(msg_index))
            .map_err(to_py_err)?;
        let desc_list: Vec<PyObject> = descriptors
            .iter()
            .map(|(d, hash)| {
                Ok(PyDataObjectDescriptor {
                    inner: d.clone(),
                    hash: *hash,
                }
                .into_pyobject(py)?
                .into_any()
                .unbind())
            })
            .collect::<PyResult<_>>()?;
        let result = PyDict::new(py);
        result.set_item("metadata", PyMetadata { inner: meta }.into_pyobject(py)?)?;
        result.set_item("descriptors", PyList::new(py, desc_list)?)?;
        Ok(result.into_any().unbind())
    }

    #[pyo3(signature = (msg_index, obj_index, native_byte_order=true, threads=0, verify_hash=false, parallel_threshold_bytes=None, restore_non_finite=true))]
    #[allow(clippy::too_many_arguments)]
    fn file_decode_object(
        &self,
        py: Python<'_>,
        msg_index: usize,
        obj_index: usize,
        native_byte_order: bool,
        threads: u32,
        verify_hash: bool,
        parallel_threshold_bytes: Option<usize>,
        restore_non_finite: bool,
    ) -> PyResult<PyObject> {
        let options = DecodeOptions {
            native_byte_order,
            threads,
            parallel_threshold_bytes,
            verify_hash,
            restore_non_finite,
            ..Default::default()
        };
        let (meta, desc, data, hash) = py
            .detach(|| {
                self.file
                    .decode_object_with_hash(msg_index, obj_index, &options)
            })
            .map_err(to_py_err)?;
        let arr = bytes_to_numpy(py, &desc, &data)?;
        let py_desc = PyDataObjectDescriptor { inner: desc, hash }
            .into_pyobject(py)?
            .into_any()
            .unbind();
        let result = PyDict::new(py);
        result.set_item("metadata", PyMetadata { inner: meta }.into_pyobject(py)?)?;
        result.set_item("descriptor", py_desc)?;
        result.set_item("data", arr)?;
        Ok(result.into_any().unbind())
    }

    #[pyo3(signature = (msg_index, obj_index, ranges, join=false, native_byte_order=true, threads=0, parallel_threshold_bytes=None, restore_non_finite=true, verify_hash=false))]
    #[allow(clippy::too_many_arguments)]
    fn file_decode_range(
        &self,
        py: Python<'_>,
        msg_index: usize,
        obj_index: usize,
        ranges: Vec<(u64, u64)>,
        join: bool,
        native_byte_order: bool,
        threads: u32,
        parallel_threshold_bytes: Option<usize>,
        restore_non_finite: bool,
        verify_hash: bool,
    ) -> PyResult<PyObject> {
        let options = DecodeOptions {
            native_byte_order,
            threads,
            parallel_threshold_bytes,
            restore_non_finite,
            verify_hash,
            ..Default::default()
        };

        let (desc, parts) = py
            .detach(|| {
                self.file
                    .decode_range(msg_index, obj_index, &ranges, &options)
            })
            .map_err(to_py_err)?;

        build_range_result(py, desc.dtype, parts, &ranges, join)
    }

    /// Batch-decode full objects across multiple messages. Remote only.
    #[pyo3(signature = (msg_indices, obj_index, native_byte_order=true, threads=0, verify_hash=false, parallel_threshold_bytes=None, restore_non_finite=true))]
    #[allow(clippy::too_many_arguments)]
    fn file_decode_object_batch(
        &self,
        py: Python<'_>,
        msg_indices: Vec<usize>,
        obj_index: usize,
        native_byte_order: bool,
        threads: u32,
        verify_hash: bool,
        parallel_threshold_bytes: Option<usize>,
        restore_non_finite: bool,
    ) -> PyResult<PyObject> {
        let options = DecodeOptions {
            native_byte_order,
            threads,
            parallel_threshold_bytes,
            verify_hash,
            restore_non_finite,
            ..Default::default()
        };

        let batch = py
            .detach(|| {
                self.file
                    .decode_object_batch_with_hashes(&msg_indices, obj_index, &options)
            })
            .map_err(to_py_err)?;

        let py_results: Vec<PyObject> = batch
            .into_iter()
            .map(|(meta, desc, data, hash)| {
                let arr = bytes_to_numpy(py, &desc, &data)?;
                let py_desc = PyDataObjectDescriptor { inner: desc, hash }
                    .into_pyobject(py)?
                    .into_any()
                    .unbind();
                let result = PyDict::new(py);
                result.set_item("metadata", PyMetadata { inner: meta }.into_pyobject(py)?)?;
                result.set_item("descriptor", py_desc)?;
                result.set_item("data", arr)?;
                Ok(result.into_any().unbind())
            })
            .collect::<PyResult<_>>()?;
        Ok(PyList::new(py, py_results)?.into_any().unbind())
    }

    /// Batch-decode a sub-array range from the same object across multiple
    /// messages via batched HTTP. Remote only.
    #[pyo3(signature = (msg_indices, obj_index, ranges, join=false, native_byte_order=true, threads=0, parallel_threshold_bytes=None, restore_non_finite=true, verify_hash=false))]
    #[allow(clippy::too_many_arguments)]
    fn file_decode_range_batch(
        &self,
        py: Python<'_>,
        msg_indices: Vec<usize>,
        obj_index: usize,
        ranges: Vec<(u64, u64)>,
        join: bool,
        native_byte_order: bool,
        threads: u32,
        parallel_threshold_bytes: Option<usize>,
        restore_non_finite: bool,
        verify_hash: bool,
    ) -> PyResult<PyObject> {
        let options = DecodeOptions {
            native_byte_order,
            threads,
            parallel_threshold_bytes,
            restore_non_finite,
            verify_hash,
            ..Default::default()
        };

        let batch = py
            .detach(|| {
                self.file
                    .decode_range_batch(&msg_indices, obj_index, &ranges, &options)
            })
            .map_err(to_py_err)?;

        let py_results: Vec<PyObject> = batch
            .into_iter()
            .map(|(desc, parts)| build_range_result(py, desc.dtype, parts, &ranges, join))
            .collect::<PyResult<_>>()?;
        Ok(PyList::new(py, py_results)?.into_any().unbind())
    }

    fn is_remote(&self) -> bool {
        self.file.is_remote()
    }

    fn source(&self) -> String {
        self.file.source()
    }

    /// Raw wire-format bytes for the message at *index*.
    fn read_message<'py>(&self, py: Python<'py>, index: usize) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = py
            .detach(|| self.file.read_message(index))
            .map_err(to_py_err)?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// All raw message bytes as a list of ``bytes`` objects.
    fn messages<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        #[allow(deprecated)]
        let msgs = py.detach(|| self.file.messages()).map_err(to_py_err)?;
        let items: Vec<PyObject> = msgs
            .iter()
            .map(|m| PyBytes::new(py, m).into_any().unbind())
            .collect();
        PyList::new(py, items)
    }

    fn __repr__(&self) -> String {
        format!("TensogramFile(source='{}')", self.file.source())
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    #[pyo3(signature = (_exc_type=None, _exc_val=None, _exc_tb=None))]
    fn __exit__(
        &mut self,
        _exc_type: Option<&Bound<'_, pyo3::PyAny>>,
        _exc_val: Option<&Bound<'_, pyo3::PyAny>>,
        _exc_tb: Option<&Bound<'_, pyo3::PyAny>>,
    ) -> bool {
        false // do not suppress exceptions
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        py.detach(|| self.file.message_count()).map_err(to_py_err)
    }

    /// Iterate over all messages in the file.
    ///
    /// Yields ``Message(metadata, objects)`` namedtuples,
    /// one per message, in file order.
    ///
    /// Example::
    ///
    ///     with tensogram.TensogramFile.open("data.tgm") as f:
    ///         for meta, objects in f:
    ///             desc, arr = objects[0]
    ///             print(arr.shape)
    fn __iter__(&self, py: Python<'_>) -> PyResult<PyFileIter> {
        let path = self
            .file
            .path()
            .ok_or_else(|| {
                pyo3::exceptions::PyRuntimeError::new_err("iteration not supported on remote files")
            })?
            .to_path_buf();
        let (iter_file, count) = py
            .detach(|| {
                let f = TensogramFile::open(&path)?;
                let c = f.message_count()?;
                Ok::<_, tensogram_lib::TensogramError>((f, c))
            })
            .map_err(to_py_err)?;
        Ok(PyFileIter {
            file: iter_file,
            index: 0,
            count,
        })
    }

    /// Index or slice messages.
    ///
    /// - ``file[i]`` returns ``Message(metadata, objects)``
    /// - ``file[-1]`` returns the last message
    /// - ``file[1:4]`` returns ``list[Message]``
    fn __getitem__(&self, py: Python<'_>, key: &Bound<'_, pyo3::PyAny>) -> PyResult<PyObject> {
        let count = py.detach(|| self.file.message_count()).map_err(to_py_err)?;

        if let Ok(index) = key.extract::<isize>() {
            let idx = if index < 0 {
                count as isize + index
            } else {
                index
            };
            if idx < 0 || idx >= count as isize {
                return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                    "message index {index} out of range for file with {count} messages"
                )));
            }
            return self.decode_message(py, idx as usize, true, 0, true, false, None);
        }

        if let Ok(slice) = key.cast::<pyo3::types::PySlice>() {
            let indices = slice.indices(count as isize)?;
            let mut items: Vec<PyObject> = Vec::with_capacity(indices.slicelength);
            let mut i = indices.start;
            while (indices.step > 0 && i < indices.stop) || (indices.step < 0 && i > indices.stop) {
                items.push(self.decode_message(py, i as usize, true, 0, true, false, None)?);
                i += indices.step;
            }
            return Ok(PyList::new(py, items)?.into_any().unbind());
        }

        Err(pyo3::exceptions::PyTypeError::new_err(
            "indices must be integers or slices",
        ))
    }
}

/// Construct a ``Message(metadata, objects)`` namedtuple.
///
/// The Message class is cached after first lookup to avoid repeated
/// import + getattr on every decode call.
fn pack_message(py: Python<'_>, meta: PyMetadata, objects: PyObject) -> PyResult<PyObject> {
    use pyo3::sync::PyOnceLock;
    static MESSAGE_TYPE: PyOnceLock<PyObject> = PyOnceLock::new();
    let msg_type = MESSAGE_TYPE
        .get_or_try_init(py, || {
            Ok::<_, PyErr>(py.import("tensogram")?.getattr("Message")?.unbind())
        })?
        .bind(py);
    let meta_obj = meta.into_pyobject(py)?.into_any();
    let objs_obj = objects.bind(py).clone().into_any();
    Ok(msg_type.call1((meta_obj, objs_obj))?.unbind())
}

// ---------------------------------------------------------------------------
// File iterator
// ---------------------------------------------------------------------------

/// Iterator over messages in a TensogramFile.
///
/// Owns an independent file handle — safe under free-threaded Python.
/// Yields ``Message(metadata, objects)`` namedtuples.
/// Created by ``iter(file)`` or ``for msg in file:``.
#[pyclass(name = "TensogramFileIter")]
struct PyFileIter {
    file: TensogramFile,
    index: usize,
    count: usize,
}

#[pymethods]
impl PyFileIter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<PyObject>> {
        if self.index >= self.count {
            return Ok(None);
        }
        let i = self.index;
        self.index += 1;
        let options = DecodeOptions::default();
        let (global_meta, data_objects, hashes) = py
            .detach(|| {
                let msg = self.file.read_message(i)?;
                decode_with_hashes(&msg, &options)
            })
            .map_err(to_py_err)?;
        let result_list = data_objects_to_python(py, &data_objects, &hashes)?;
        Ok(Some(pack_message(
            py,
            PyMetadata { inner: global_meta },
            result_list,
        )?))
    }

    fn __len__(&self) -> usize {
        self.count.saturating_sub(self.index)
    }

    fn __repr__(&self) -> String {
        let remaining = self.count.saturating_sub(self.index);
        format!(
            "TensogramFileIter(position={}, remaining={})",
            self.index, remaining
        )
    }
}

// ---------------------------------------------------------------------------
// Module-level functions
// ---------------------------------------------------------------------------

/// Encode arrays into a Tensogram wire-format message.
///
/// Args:
///     global_meta_dict: ``{"base": [...], ...}`` with any extra keys.
///     descriptors_and_data: list of ``(descriptor_dict, numpy_array)`` pairs.
///         An array is stored in the order of its shape (C order), whatever
///         its memory layout, and in the ``byte_order`` of its descriptor
///         (native without one), whatever its own.  ``bytes`` are stored as
///         they are and must already be in that order.  An array's type must
///         fit the dtype of its descriptor (``uint8`` and ``int8`` arrays are
///         raw bytes and fit any); another raises ``ValueError``.  With
///         ``allow_nan``, the masked values of a ``numpy.ma`` array of floats
///         are stored as NaN; any other masked value raises ``ValueError``.
///     hash: ``"xxh3"`` (default) or ``None`` to skip integrity hashing.
///     aggregate_hash: where to place the aggregate hash frame —
///         ``"auto"`` (default; buffered → header), ``"none"``,
///         ``"header"``, ``"footer"`` or ``"both"``.  Verifiable with
///         :func:`frames` (``HeaderHash`` / ``FooterHash``).
///     parallel_threshold_bytes: payload size from which the ``threads``
///         budget is used (``None`` = 64 KiB, ``0`` = always).  Every
///         function that takes ``threads`` takes it too.
///     compression_backend: which szip / zstd implementation to use when
///         both are compiled in — ``"auto"`` (default; consults
///         ``TENSOGRAM_COMPRESSION_BACKEND``), ``"ffi"`` or ``"pure"``.
///
/// Returns:
///     ``bytes`` — the complete wire-format message.
///
/// Raises:
///     ValueError: On an unknown ``aggregate_hash`` or
///         ``compression_backend`` value.
#[pyfunction]
#[pyo3(
    name = "encode",
    signature = (
        global_meta_dict,
        descriptors_and_data,
        hash=Some("xxh3"),
        threads=0,
        allow_nan=false,
        allow_inf=false,
        nan_mask_method=None,
        pos_inf_mask_method=None,
        neg_inf_mask_method=None,
        small_mask_threshold_bytes=None,
        aggregate_hash=None,
        compression_backend=None,
        parallel_threshold_bytes=None,
    )
)]
#[allow(clippy::too_many_arguments)]
fn py_encode<'py>(
    py: Python<'py>,
    global_meta_dict: &Bound<'_, PyDict>,
    descriptors_and_data: &Bound<'_, PyList>,
    hash: Option<&str>,
    threads: u32,
    allow_nan: bool,
    allow_inf: bool,
    nan_mask_method: Option<&str>,
    pos_inf_mask_method: Option<&str>,
    neg_inf_mask_method: Option<&str>,
    small_mask_threshold_bytes: Option<usize>,
    aggregate_hash: Option<&str>,
    compression_backend: Option<&str>,
    parallel_threshold_bytes: Option<usize>,
) -> PyResult<Bound<'py, PyBytes>> {
    let global_meta = dict_to_global_metadata(global_meta_dict)?;
    let pairs = extract_descriptor_data_pairs(py, descriptors_and_data, allow_nan)?;
    let refs: Vec<(&DataObjectDescriptor, &[u8])> =
        pairs.iter().map(|(d, b)| (d, b.as_slice())).collect();

    let options = make_encode_options_full(
        hash,
        threads,
        parallel_threshold_bytes,
        allow_nan,
        allow_inf,
        nan_mask_method,
        pos_inf_mask_method,
        neg_inf_mask_method,
        small_mask_threshold_bytes,
        aggregate_hash,
        compression_backend,
    )?;
    let msg = py.detach(|| encode(&global_meta, &refs, &options).map_err(to_py_err))?;
    Ok(PyBytes::new(py, &msg))
}

/// Encode already-encoded payloads into a Tensogram wire-format message.
///
/// Unlike :func:`encode`, this function does **not** run the encoding pipeline
/// (encoding/filter/compression/szip).  Each *data* element must be a
/// ``bytes`` object already carrying the encoded payload that matches the
/// descriptor's declared ``encoding`` / ``filter`` / ``compression`` and any
/// codec-specific ``params`` (e.g. ``szip_block_offsets``).  The library still
/// computes and stamps the payload hash.
///
/// ``szip_block_offsets`` are trusted by partial reads only with
/// ``"szip_block_offsets_exact": True`` next to them; give it only for
/// positions that are exactly where the intervals start.
///
/// Args:
///     global_meta_dict: ``{"base": [...], ...}`` with any extra keys.
///     descriptors_and_data: list of ``(descriptor_dict, bytes)`` pairs.  The
///         second element of each pair **must** be a ``bytes``-like object:
///         pre-encoded payloads are already in their final wire form.  A
///         numpy array is taken only if it is one-dimensional ``uint8``, as
///         the bytes it holds.
///     hash: ``"xxh3"`` (default) or ``None`` to skip integrity hashing.
///
/// Returns:
///     ``bytes`` — the complete wire-format message.
#[pyfunction]
#[pyo3(name = "encode_pre_encoded", signature = (global_meta_dict, descriptors_and_data, hash=Some("xxh3"), threads=0, parallel_threshold_bytes=None))]
fn py_encode_pre_encoded<'py>(
    py: Python<'py>,
    global_meta_dict: &Bound<'_, PyDict>,
    descriptors_and_data: &Bound<'_, PyList>,
    hash: Option<&str>,
    threads: u32,
    parallel_threshold_bytes: Option<usize>,
) -> PyResult<Bound<'py, PyBytes>> {
    let global_meta = dict_to_global_metadata(global_meta_dict)?;
    let pairs = extract_pre_encoded_pairs(descriptors_and_data)?;
    let refs: Vec<(&DataObjectDescriptor, &[u8])> =
        pairs.iter().map(|(d, b)| (d, b.as_slice())).collect();

    let options = make_encode_options(hash, threads, parallel_threshold_bytes)?;
    let msg = py.detach(|| encode_pre_encoded(&global_meta, &refs, &options).map_err(to_py_err))?;
    Ok(PyBytes::new(py, &msg))
}

/// Decode a wire-format message → ``Message(metadata, objects)``.
///
#[pyfunction]
#[pyo3(
    name = "decode",
    signature = (
        buf,
        native_byte_order=true,
        threads=0,
        restore_non_finite=true,
        verify_hash=false,
        parallel_threshold_bytes=None,
    )
)]
fn py_decode(
    py: Python<'_>,
    buf: PyBackedBytes,
    native_byte_order: bool,
    threads: u32,
    restore_non_finite: bool,
    verify_hash: bool,
    parallel_threshold_bytes: Option<usize>,
) -> PyResult<PyObject> {
    let options = DecodeOptions {
        native_byte_order,
        threads,
        parallel_threshold_bytes,
        restore_non_finite,
        verify_hash,
        ..Default::default()
    };
    let (global_meta, data_objects, hashes) =
        py.detach(|| decode_with_hashes(&buf, &options).map_err(to_py_err))?;
    let result_list = data_objects_to_python(py, &data_objects, &hashes)?;
    pack_message(py, PyMetadata { inner: global_meta }, result_list)
}

/// Decode a wire-format message, returning raw NaN / Inf bitmasks
/// alongside the `0.0`-substituted payload for advanced callers.
///
/// Unlike :func:`decode`, this entry point never writes canonical
/// NaN / ±Inf bits into the payload — callers see the substituted
/// zeros exactly as on disk, plus the raw mask booleans.  Use it
/// to aggregate missing-count statistics without materialising
/// canonical non-finite bytes, or to convert to a domain-specific
/// missing-value representation.
///
/// Returns a ``Message(metadata, objects)`` where each object is a
/// ``(descriptor, payload_array, masks_dict)`` tuple.  ``masks_dict``
/// holds any subset of ``"nan"``, ``"inf+"``, ``"inf-"`` keys, each
/// mapped to a boolean numpy array of length ``n_elements``.  An
/// empty dict means the frame carried no mask companion.
///
/// With ``verify_hash=True`` every object is checked against its hash,
/// as by :func:`decode`.
///
/// See :doc:`nan-inf-handling` and ``plans/WIRE_FORMAT.md`` §6.5.
#[pyfunction]
#[pyo3(
    name = "decode_with_masks",
    signature = (
        buf,
        native_byte_order=true,
        threads=0,
        parallel_threshold_bytes=None,
        verify_hash=false,
    )
)]
fn py_decode_with_masks(
    py: Python<'_>,
    buf: PyBackedBytes,
    native_byte_order: bool,
    threads: u32,
    parallel_threshold_bytes: Option<usize>,
    verify_hash: bool,
) -> PyResult<PyObject> {
    let options = DecodeOptions {
        native_byte_order,
        threads,
        parallel_threshold_bytes,
        // Forced false by the underlying `decode_with_masks`
        // regardless of what we pass; stated explicitly for
        // symmetry with the Rust API contract.
        restore_non_finite: false,
        verify_hash,
        ..Default::default()
    };
    let (global_meta, objects) =
        py.detach(|| tensogram_lib::decode_with_masks(&buf, &options).map_err(to_py_err))?;
    let hashes = data_object_inline_hashes(&buf).map_err(to_py_err)?;
    let result_list = objects_with_masks_to_python(py, &objects, &hashes)?;
    pack_message(py, PyMetadata { inner: global_meta }, result_list)
}

/// Decode only metadata (no payload decompression).
///
/// Faster than ``decode()`` when you only need metadata for filtering.
/// Hash verification is not available in this mode.
#[pyfunction]
#[pyo3(name = "decode_metadata")]
fn py_decode_metadata(buf: &[u8]) -> PyResult<PyMetadata> {
    let meta = decode_metadata(buf).map_err(to_py_err)?;
    Ok(PyMetadata { inner: meta })
}

/// Decode global metadata **and** per-object descriptors without decoding
/// any payload data.
///
/// Returns ``(Metadata, list[DataObjectDescriptor])``.  Cheaper than
/// :func:`decode` because no decompression or filter reversal is performed.
#[pyfunction]
#[pyo3(name = "decode_descriptors")]
fn py_decode_descriptors(py: Python<'_>, buf: &[u8]) -> PyResult<(PyMetadata, PyObject)> {
    let (gm, descs) = decode_descriptors(buf).map_err(to_py_err)?;
    let hashes = data_object_inline_hashes(buf).map_err(to_py_err)?;
    let py_descs: Vec<PyObject> = descs
        .into_iter()
        .enumerate()
        .map(|(i, d)| {
            let obj = PyDataObjectDescriptor {
                inner: d,
                hash: hashes.get(i).copied().flatten(),
            };
            Ok(Py::new(py, obj)?.into_any())
        })
        .collect::<PyResult<Vec<_>>>()?;
    let list = PyList::new(py, py_descs)?;
    Ok((PyMetadata { inner: gm }, list.into_any().unbind()))
}

/// Decode a single object by *index* -> ``(Metadata, DataObjectDescriptor, ndarray)``.
///
/// Only the header and the requested object's payload are read.
/// Raises ``ValueError`` if *index* is out of range.
#[pyfunction]
#[pyo3(
    name = "decode_object",
    signature = (
        buf,
        index,
        native_byte_order=true,
        threads=0,
        restore_non_finite=true,
        verify_hash=false,
        parallel_threshold_bytes=None,
    )
)]
#[allow(clippy::too_many_arguments)]
fn py_decode_object(
    py: Python<'_>,
    buf: PyBackedBytes,
    index: usize,
    native_byte_order: bool,
    threads: u32,
    restore_non_finite: bool,
    verify_hash: bool,
    parallel_threshold_bytes: Option<usize>,
) -> PyResult<(PyMetadata, PyDataObjectDescriptor, PyObject)> {
    let options = DecodeOptions {
        native_byte_order,
        threads,
        parallel_threshold_bytes,
        restore_non_finite,
        verify_hash,
        ..Default::default()
    };
    let (global_meta, desc, obj_bytes) =
        py.detach(|| decode_object(&buf, index, &options).map_err(to_py_err))?;
    let hash = data_object_inline_hashes(&buf)
        .map_err(to_py_err)?
        .get(index)
        .copied()
        .flatten();
    let arr = bytes_to_numpy(py, &desc, &obj_bytes)?;
    Ok((
        PyMetadata { inner: global_meta },
        PyDataObjectDescriptor { inner: desc, hash },
        arr,
    ))
}

/// Extract sub-ranges from a data object.
///
/// Args:
///     buf: wire-format message bytes.
///     object_index: which object in the message (0-based).
///     ranges: list of ``(start, count)`` element-offset tuples,
///         e.g. ``[(0, 10), (50, 5)]`` reads elements 0..10 and 50..55.
///     join: when ``True``, return a single concatenated 1-d ndarray
///         (like the pre-0.6 behaviour).  When ``False`` (default),
///         return a ``list`` of 1-d ndarrays, one per range.
///     verify_hash: Check the hash of the object's frame first, which
///         reads the whole payload (``False``, default).
///
/// Returns:
///     ``list[ndarray]`` (default) or ``ndarray`` (when ``join=True``).
#[pyfunction]
#[pyo3(
    name = "decode_range",
    signature = (
        buf,
        object_index,
        ranges,
        join=false,
        native_byte_order=true,
        threads=0,
        restore_non_finite=true,
        parallel_threshold_bytes=None,
        verify_hash=false,
    )
)]
// The argument list is the public Python ABI — each one is a documented
// keyword argument that other bindings (Rust core, FFI, WASM) also
// expose.  Collapsing them into an options struct would break the
// Pythonic kwargs calling convention.
#[allow(clippy::too_many_arguments)]
fn py_decode_range(
    py: Python<'_>,
    buf: PyBackedBytes,
    object_index: usize,
    ranges: Vec<(u64, u64)>,
    join: bool,
    native_byte_order: bool,
    threads: u32,
    restore_non_finite: bool,
    parallel_threshold_bytes: Option<usize>,
    verify_hash: bool,
) -> PyResult<PyObject> {
    let options = DecodeOptions {
        native_byte_order,
        threads,
        parallel_threshold_bytes,
        restore_non_finite,
        verify_hash,
        ..Default::default()
    };
    let (desc, parts) =
        py.detach(|| decode_range(&buf, object_index, &ranges, &options).map_err(to_py_err))?;

    build_range_result(py, desc.dtype, parts, &ranges, join)
}

/// Decode sub-ranges directly from a raw object *payload*.
///
/// Direct binding of the Rust core
/// :func:`tensogram::decode_range_from_payload` — the payload-relative
/// primitive that :func:`decode_range` calls internally after it has
/// located the frame.  Use it when you already hold a decoded
/// :class:`DataObjectDescriptor` and the object's raw encoded payload
/// bytes (e.g. from a custom container) and want to pull element
/// sub-ranges without re-parsing the whole message frame.
///
/// The payload must be the object's on-wire encoded bytes matching the
/// descriptor's ``encoding`` / ``filter`` / ``compression`` / ``params``.
/// Without the frame header nothing says that ``szip_block_offsets`` are
/// exact, so an szip stream is read from its beginning up to the ranges:
/// the same values as :func:`decode_range`, more slowly.
/// A ``filter`` other than ``"none"`` (e.g. ``shuffle``) and the
/// sub-byte ``bitmask`` dtype are rejected — the same constraints as the
/// Rust core.
///
/// Args:
///     descriptor: the object's :class:`DataObjectDescriptor` (from
///         :func:`decode_descriptors` / :func:`decode_object`).
///     payload: the object's raw encoded payload bytes.
///     ranges: list of ``(start, count)`` element-offset tuples,
///         e.g. ``[(0, 10), (50, 5)]`` reads elements 0..10 and 50..55.
///     join: when ``True``, return a single concatenated 1-d ndarray;
///         when ``False`` (default), a ``list`` of 1-d ndarrays, one per
///         range.
///     native_byte_order: return native-endian bytes (``True``, default)
///         or wire-order bytes (``False``).
///     threads: thread budget (``0`` = sequential / env fallback).
///     parallel_threshold_bytes: payload size from which the thread budget
///         is used (``None`` = 64 KiB, ``0`` = always).
///
/// Raises:
///     ValueError: on an unsupported ``filter``/dtype, a malformed
///         payload, or an out-of-bounds range.
#[pyfunction]
#[pyo3(
    name = "decode_range_from_payload",
    signature = (
        descriptor,
        payload,
        ranges,
        join=false,
        native_byte_order=true,
        threads=0,
        parallel_threshold_bytes=None,
    )
)]
#[allow(clippy::too_many_arguments)]
fn py_decode_range_from_payload(
    py: Python<'_>,
    descriptor: PyDataObjectDescriptor,
    payload: PyBackedBytes,
    ranges: Vec<(u64, u64)>,
    join: bool,
    native_byte_order: bool,
    threads: u32,
    parallel_threshold_bytes: Option<usize>,
) -> PyResult<PyObject> {
    let options = DecodeOptions {
        native_byte_order,
        threads,
        parallel_threshold_bytes,
        ..Default::default()
    };
    let desc = descriptor.inner;
    let parts = py.detach(|| {
        decode_range_from_payload(&desc, &payload, &ranges, &options).map_err(to_py_err)
    })?;
    build_range_result(py, desc.dtype, parts, &ranges, join)
}

/// Scan *buf* for message boundaries → ``list[(offset, length)]``.
///
/// Each tuple identifies one complete Tensogram message within the buffer.
/// Useful for multi-message buffers (e.g. from a network socket or mmap).
#[pyfunction]
#[pyo3(name = "scan")]
fn py_scan(py: Python<'_>, buf: PyBackedBytes) -> Vec<(usize, usize)> {
    py.detach(|| scan(&buf))
}

/// Reader-side options for the scan walkers.
///
/// Direct binding of the Rust core :class:`tensogram::ScanOptions` — the
/// options consumed by :func:`scan_with_options` (in-memory) and
/// :func:`scan_file_with_options` (streaming file I/O).
///
/// Args:
///     bidirectional: When ``True`` (the default) the scanner runs a
///         meet-in-the-middle walker pair — one forward from offset 0,
///         one backward from EOF using the v3 postamble's mirrored
///         ``total_length`` field — which can halve the hop count on
///         multi-message inputs.  Set ``False`` to force a forward-only
///         walk (pre-v3 behaviour; still correct).
///     max_message_size: Upper bound on the ``total_length`` advertised
///         by a postamble.  Anything larger is treated as corruption and
///         the backward walker yields to the forward walker.  Defaults to
///         4 GiB.  Lower it for producers that guarantee smaller messages
///         to tighten corruption detection.
///
/// Example::
///
///     opts = tensogram.ScanOptions(bidirectional=False)
///     spans = tensogram.scan_with_options(buf, opts)
#[pyclass(name = "ScanOptions", from_py_object)]
#[derive(Clone)]
struct PyScanOptions {
    inner: CoreScanOptions,
}

#[pymethods]
impl PyScanOptions {
    #[new]
    #[pyo3(signature = (*, bidirectional=true, max_message_size=None))]
    fn new(bidirectional: bool, max_message_size: Option<u64>) -> Self {
        let defaults = CoreScanOptions::default();
        PyScanOptions {
            inner: CoreScanOptions {
                bidirectional,
                max_message_size: max_message_size.unwrap_or(defaults.max_message_size),
            },
        }
    }

    #[getter]
    fn bidirectional(&self) -> bool {
        self.inner.bidirectional
    }

    #[setter]
    fn set_bidirectional(&mut self, value: bool) {
        self.inner.bidirectional = value;
    }

    #[getter]
    fn max_message_size(&self) -> u64 {
        self.inner.max_message_size
    }

    #[setter]
    fn set_max_message_size(&mut self, value: u64) {
        self.inner.max_message_size = value;
    }

    fn __repr__(&self) -> String {
        format!(
            "ScanOptions(bidirectional={}, max_message_size={})",
            if self.inner.bidirectional {
                "True"
            } else {
                "False"
            },
            self.inner.max_message_size,
        )
    }
}

/// Scan *buf* for message boundaries with explicit :class:`ScanOptions`.
///
/// Like :func:`scan` but lets the caller control the walker strategy
/// (bidirectional vs forward-only, corruption cap).  Returns the same
/// ``list[(offset, length)]`` — one tuple per complete message.
///
/// Args:
///     buf: bytes containing zero or more wire-format messages.
///     options: a :class:`ScanOptions` instance.
#[pyfunction]
#[pyo3(name = "scan_with_options")]
fn py_scan_with_options(
    py: Python<'_>,
    buf: PyBackedBytes,
    options: PyScanOptions,
) -> Vec<(usize, usize)> {
    py.detach(|| scan_with_options(&buf, &options.inner))
}

/// Scan a ``.tgm`` file for message boundaries using streaming I/O.
///
/// Direct binding of the Rust core :func:`tensogram::scan_file`.  Reads
/// preamble-sized chunks and seeks forward, so the whole file is never
/// loaded into memory — the counterpart to the in-memory :func:`scan`
/// for large local files.  Returns the same ``list[(offset, length)]``
/// pairs as :func:`scan`.
///
/// Args:
///     path: Path to a local ``.tgm`` file.
///
/// Raises:
///     OSError: If the file cannot be opened or read.
///     ValueError: If the file is structurally malformed.
#[pyfunction]
#[pyo3(name = "scan_file")]
fn py_scan_file(py: Python<'_>, path: &str) -> PyResult<Vec<(usize, usize)>> {
    let path = path.to_string();
    py.detach(|| {
        let mut file = std::fs::File::open(&path).map_err(|e| {
            TensogramError::Io(std::io::Error::new(e.kind(), format!("{path}: {e}")))
        })?;
        scan_file(&mut file)
    })
    .map_err(to_py_err)
}

/// Scan a ``.tgm`` file with explicit :class:`ScanOptions`.
///
/// Streaming-I/O sibling of :func:`scan_with_options`, binding the Rust
/// core :func:`tensogram::scan_file_with_options`.
///
/// Args:
///     path: Path to a local ``.tgm`` file.
///     options: a :class:`ScanOptions` instance.
///
/// Raises:
///     OSError: If the file cannot be opened or read.
///     ValueError: If the file is structurally malformed.
#[pyfunction]
#[pyo3(name = "scan_file_with_options")]
fn py_scan_file_with_options(
    py: Python<'_>,
    path: &str,
    options: PyScanOptions,
) -> PyResult<Vec<(usize, usize)>> {
    let path = path.to_string();
    py.detach(|| {
        let mut file = std::fs::File::open(&path).map_err(|e| {
            TensogramError::Io(std::io::Error::new(e.kind(), format!("{path}: {e}")))
        })?;
        scan_file_with_options(&mut file, &options.inner)
    })
    .map_err(to_py_err)
}

/// Read the per-object inline hash slots from a wire-format message.
///
/// Mirrors the Rust core :func:`tensogram::data_object_inline_hashes`
/// walker (and the C FFI ``tgm_object_hash_value`` accessor): it walks
/// the frame chain of a **single** message and collects the inline hash
/// slot of every data-object frame, in emission order.
///
/// This is the working accessor for the per-object integrity digests
/// that :attr:`DataObjectDescriptor.hash` cannot reach — in v3 the hash
/// lives in the frame footer, not the CBOR descriptor
/// (``plans/WIRE_FORMAT.md`` §2.4).
///
/// Args:
///     buf: Wire-format message bytes (a single message, not a file).
///
/// Returns:
///     ``list[str | None]`` with one entry per data object, in order:
///       - a 16-character lowercase xxh3-64 hex string (identical in
///         form to :func:`compute_hash`) when the frame carries a
///         non-zero digest — the common case with hashing enabled;
///       - ``None`` when the slot is empty, i.e. the message was
///         encoded with ``hash=None`` (the ``HASHES_PRESENT`` flag is
///         clear) or that specific frame opted out of hashing.
///
/// Raises:
///     ValueError: If *buf* is not a structurally valid message
///         (truncated, bad frame header, length overflow).
///
/// Example::
///
///     >>> msg = tensogram.encode({"base": [{}]}, [(desc, data)])
///     >>> tensogram.object_inline_hashes(msg)
///     ['1f3d9c0a4b7e5620']
///     >>> off = tensogram.encode({"base": [{}]}, [(desc, data)], hash=None)
///     >>> tensogram.object_inline_hashes(off)
///     [None]
#[pyfunction]
#[pyo3(name = "object_inline_hashes")]
fn py_object_inline_hashes(py: Python<'_>, buf: PyBackedBytes) -> PyResult<PyObject> {
    let hashes = py.detach(|| data_object_inline_hashes(&buf).map_err(to_py_err))?;
    let mut items: Vec<PyObject> = Vec::with_capacity(hashes.len());
    for h in hashes {
        match h {
            // Match `hash::format_xxh3_digest` / the FFI `tgm_object_hash_value`
            // 16-char zero-padded lowercase hex so the digest string is
            // byte-for-byte comparable across every binding.
            Some(digest) => items.push(
                format!("{digest:016x}")
                    .into_pyobject(py)?
                    .into_any()
                    .unbind(),
            ),
            None => items.push(py.None()),
        }
    }
    Ok(PyList::new(py, items)?.into_any().unbind())
}

/// Extract keys common to every ``base[i]`` metadata entry.
///
/// Direct binding of the Rust core :func:`tensogram::compute_common`.
/// **Commonalities are never encoded on the wire** — this is a
/// post-decode software convenience (e.g. for display or merge
/// operations) that inspects the per-object metadata already returned
/// by :func:`decode` / :func:`decode_metadata`.
///
/// A key is *common* only when it appears at the **top level** of every
/// entry with an identical CBOR value (nested maps are compared as
/// whole values — two ``mars`` sub-maps that differ in any field are
/// *not* common).  The library-managed ``_reserved_`` namespace is
/// always excluded.
///
/// Args:
///     base: The per-object metadata entries to compare.  Accepts either
///         a :class:`Metadata` object (its ``base`` list is used) or a
///         ``list[dict]`` such as ``meta.base``.
///
/// Returns:
///     ``(common, remaining)`` where *common* is a ``dict`` of the shared
///     keys/values and *remaining* is a ``list[dict]`` — one entry per
///     object holding only that object's non-common keys (``_reserved_``
///     stripped).  Mirrors the Rust tuple return exactly.
///
/// Example::
///
///     >>> meta = tensogram.decode_metadata(multi_object_msg)
///     >>> common, remaining = tensogram.compute_common(meta.base)
///     >>> common
///     {'class': 'od', 'stream': 'oper'}
#[pyfunction]
#[pyo3(name = "compute_common")]
fn py_compute_common(py: Python<'_>, base: &Bound<'_, PyAny>) -> PyResult<PyObject> {
    // Accept either a `Metadata` object (use its `base`) or a raw list of
    // per-object metadata dicts (e.g. `meta.base`).  Anything else is a
    // clear caller error surfaced up front.
    let entries: Vec<BTreeMap<String, ciborium::Value>> =
        if let Ok(meta) = base.extract::<PyMetadata>() {
            meta.inner.base
        } else if let Ok(list) = base.cast::<PyList>() {
            let mut out = Vec::with_capacity(list.len());
            for (i, item) in list.iter().enumerate() {
                out.push(py_dict_to_btree(&item, &|| format!("base[{i}]"))?);
            }
            out
        } else {
            return Err(PyValueError::new_err(
                "compute_common expects a Metadata object or a list of per-object \
                 metadata dicts (e.g. meta.base)",
            ));
        };

    let (common, remaining) = compute_common(&entries);
    let common_py = extra_to_py(py, &common)?;
    let remaining_items: Vec<PyObject> = remaining
        .iter()
        .map(|m| extra_to_py(py, m))
        .collect::<PyResult<Vec<_>>>()?;
    let remaining_py = PyList::new(py, remaining_items)?.into_any().unbind();
    let tuple = pyo3::types::PyTuple::new(py, [common_py, remaining_py])?;
    Ok(tuple.into_any().unbind())
}

/// Iterate over messages in a byte buffer.
///
/// Scans for message boundaries, then decodes each message on demand.
/// Equivalent to calling :func:`scan` then :func:`decode` on each entry,
/// but more convenient.
///
/// **Note:** The iterator copies the entire buffer into its own memory.
/// For large files (> 100 MB), prefer ``TensogramFile.open()`` for
/// stream-based iteration without the full buffer copy.
///
/// Args:
///     buf: bytes containing one or more wire-format messages.
///
/// Yields:
///     ``Message(metadata, objects)`` namedtuples per message.
///
/// Example::
///
///     buf = open("data.tgm", "rb").read()
///     for msg in tensogram.iter_messages(buf):
///         desc, arr = msg.objects[0]
#[pyfunction]
#[pyo3(name = "iter_messages", signature = (buf, *, verify_hash=false))]
fn py_iter_messages(buf: &[u8], verify_hash: bool) -> PyBufferIter {
    let offsets = scan(buf);
    PyBufferIter {
        buf: buf.to_vec(),
        offsets,
        index: 0,
        verify_hash,
    }
}

/// Iterator over messages in a byte buffer.
///
/// Created by :func:`iter_messages`. Owns a copy of the buffer.
#[pyclass(name = "MessageIter")]
struct PyBufferIter {
    buf: Vec<u8>,
    offsets: Vec<(usize, usize)>,
    index: usize,
    verify_hash: bool,
}

#[pymethods]
impl PyBufferIter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<PyObject>> {
        if self.index >= self.offsets.len() {
            return Ok(None);
        }
        let (offset, length) = self.offsets[self.index];
        // Per the iterator-failure contract (PLAN_DECODE_HASH_VERIFICATION
        // §11 Q4): on a verification failure we yield `Err` once,
        // then the next call returns `None`.  Here we advance the
        // index BEFORE the decode so a failure doesn't loop on
        // the same message; the iterator is exhausted on the next
        // call regardless of which item raised.
        self.index += 1;
        let msg_bytes = self.buf[offset..offset + length].to_vec();
        let options = DecodeOptions {
            verify_hash: self.verify_hash,
            ..Default::default()
        };
        let (global_meta, data_objects, hashes) =
            py.detach(|| decode_with_hashes(&msg_bytes, &options).map_err(to_py_err))?;
        let result_list = data_objects_to_python(py, &data_objects, &hashes)?;
        Ok(Some(pack_message(
            py,
            PyMetadata { inner: global_meta },
            result_list,
        )?))
    }

    fn __len__(&self) -> usize {
        self.offsets.len().saturating_sub(self.index)
    }

    fn __repr__(&self) -> String {
        let remaining = self.offsets.len().saturating_sub(self.index);
        format!(
            "MessageIter(position={}, remaining={})",
            self.index, remaining
        )
    }
}

/// Lazily decode each object (tensor) in a single message.
///
/// Direct binding of the Rust core :func:`tensogram::objects` iterator.
/// Unlike :func:`decode` (which eagerly materialises every object into a
/// ``list``), this returns an :class:`ObjectIter` that decodes one object
/// at a time on each ``next()`` — handy for large multi-object messages
/// where the caller streams objects and discards each after use.
///
/// Args:
///     buf: Wire-format message bytes (a single message, not a file).
///     native_byte_order: Return native-endian bytes (``True``, default)
///         or preserve the wire byte order (``False``).
///     threads: intra-object thread budget (``0`` = sequential / env
///         fallback).
///     parallel_threshold_bytes: payload size from which the thread budget
///         is used (``None`` = 64 KiB, ``0`` = always).
///     restore_non_finite: Re-materialise canonical NaN / ±Inf bit
///         patterns from the frame's mask companion (``True``, default).
///     verify_hash: Check every object against its hash before the first
///         one is yielded (``False``, default).
///
/// Yields:
///     ``(DataObjectDescriptor, ndarray)`` tuples, one per object.
///
/// Example::
///
///     for desc, arr in tensogram.objects(msg):
///         print(desc.shape, arr.mean())
#[pyfunction]
#[pyo3(
    name = "objects",
    signature = (
        buf,
        native_byte_order=true,
        threads=0,
        restore_non_finite=true,
        parallel_threshold_bytes=None,
        verify_hash=false,
    )
)]
fn py_objects(
    buf: PyBackedBytes,
    native_byte_order: bool,
    threads: u32,
    restore_non_finite: bool,
    parallel_threshold_bytes: Option<usize>,
    verify_hash: bool,
) -> PyResult<PyObjectIter> {
    let options = DecodeOptions {
        native_byte_order,
        threads,
        parallel_threshold_bytes,
        restore_non_finite,
        verify_hash,
        ..Default::default()
    };
    let inner = core_objects(&buf, options).map_err(to_py_err)?;
    let hashes = data_object_inline_hashes(&buf)
        .map_err(to_py_err)?
        .into_iter();
    Ok(PyObjectIter { inner, hashes })
}

/// Lazy iterator over the decoded objects in a single message.
///
/// Created by :func:`objects`.  Owns per-frame byte clones so it survives
/// independently of the source buffer.  Implements ``__len__`` (remaining
/// object count).
#[pyclass(name = "ObjectIter")]
struct PyObjectIter {
    inner: CoreObjectIter,
    hashes: std::vec::IntoIter<Option<u64>>,
}

#[pymethods]
impl PyObjectIter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<PyObject>> {
        // Decode the next object off-GIL; `bytes_to_numpy` runs under
        // the GIL because it constructs Python (numpy) objects.
        let hash = self.hashes.next().flatten();
        match py.detach(|| self.inner.next()) {
            None => Ok(None),
            Some(Ok((desc, bytes))) => {
                let arr = bytes_to_numpy(py, &desc, &bytes)?;
                let py_desc = PyDataObjectDescriptor { inner: desc, hash }
                    .into_pyobject(py)?
                    .into_any()
                    .unbind();
                let pair = pyo3::types::PyTuple::new(py, [py_desc, arr])?
                    .into_any()
                    .unbind();
                Ok(Some(pair))
            }
            Some(Err(e)) => Err(to_py_err(e)),
        }
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __repr__(&self) -> String {
        format!("ObjectIter(remaining={})", self.inner.len())
    }
}

/// Lazily iterate over the per-object descriptors in a message.
///
/// Direct binding of the Rust core :func:`tensogram::objects_metadata`.
/// Reads only the frame headers and CBOR descriptors — no payload
/// decompression — so it is much cheaper than :func:`objects` when the
/// caller only needs shape / dtype / encoding metadata.
///
/// Args:
///     buf: Wire-format message bytes (a single message, not a file).
///
/// Yields:
///     :class:`DataObjectDescriptor` objects, one per object.
///
/// Example::
///
///     for desc in tensogram.objects_metadata(msg):
///         print(desc.shape, desc.dtype)
#[pyfunction]
#[pyo3(name = "objects_metadata")]
fn py_objects_metadata(buf: PyBackedBytes) -> PyResult<PyObjectMetadataIter> {
    let descs: Vec<DataObjectDescriptor> =
        core_objects_metadata(&buf).map_err(to_py_err)?.collect();
    let hashes = data_object_inline_hashes(&buf).map_err(to_py_err)?;
    Ok(PyObjectMetadataIter {
        descs,
        hashes,
        index: 0,
    })
}

/// Lazy iterator over the per-object descriptors in a message.
///
/// Created by :func:`objects_metadata`.  Yields one
/// :class:`DataObjectDescriptor` per ``next()`` without decoding any
/// payload data.
#[pyclass(name = "ObjectMetadataIter")]
struct PyObjectMetadataIter {
    descs: Vec<DataObjectDescriptor>,
    hashes: Vec<Option<u64>>,
    index: usize,
}

#[pymethods]
impl PyObjectMetadataIter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<PyObject>> {
        if self.index >= self.descs.len() {
            return Ok(None);
        }
        let i = self.index;
        self.index += 1;
        let obj = PyDataObjectDescriptor {
            inner: self.descs[i].clone(),
            hash: self.hashes.get(i).copied().flatten(),
        };
        Ok(Some(obj.into_pyobject(py)?.into_any().unbind()))
    }

    fn __len__(&self) -> usize {
        self.descs.len().saturating_sub(self.index)
    }

    fn __repr__(&self) -> String {
        let remaining = self.descs.len().saturating_sub(self.index);
        format!(
            "ObjectMetadataIter(position={}, remaining={})",
            self.index, remaining
        )
    }
}

// ---------------------------------------------------------------------------
// Frame walker — Frame / FrameIter / MessageHeader
// ---------------------------------------------------------------------------

/// Canonical wire-format name of a frame type (`plans/WIRE_FORMAT.md` §4).
///
/// The name is the Python-facing identity of a frame type: it is what
/// :attr:`Frame.frame_type` returns, paired with the numeric wire code in
/// :attr:`Frame.frame_type_code`.  Type 4 is reserved (the obsolete v2
/// tensor frame) and never reaches this function — the core walker
/// rejects it while parsing the frame header.
fn frame_type_name(frame_type: FrameType) -> &'static str {
    match frame_type {
        FrameType::HeaderMetadata => "HeaderMetadata",
        FrameType::HeaderIndex => "HeaderIndex",
        FrameType::HeaderHash => "HeaderHash",
        FrameType::FooterHash => "FooterHash",
        FrameType::FooterIndex => "FooterIndex",
        FrameType::FooterMetadata => "FooterMetadata",
        FrameType::PrecederMetadata => "PrecederMetadata",
        FrameType::NTensorFrame => "NTensorFrame",
    }
}

/// One frame of a message, as reported by :func:`frames`.
///
/// Direct binding of the Rust core ``tensogram::FrameInfo``.  All byte
/// positions are relative to the start of the message that was handed to
/// :func:`frames`.
///
/// Attributes:
///     frame_type (str): Wire-format name — one of ``"HeaderMetadata"``,
///         ``"HeaderIndex"``, ``"HeaderHash"``, ``"FooterHash"``,
///         ``"FooterIndex"``, ``"FooterMetadata"``, ``"PrecederMetadata"``,
///         ``"NTensorFrame"``.
///     frame_type_code (int): The same type as its numeric wire code
///         (1, 2, 3, 5, 6, 7, 8, 9 — code 4 is reserved and never appears).
///     version (int): Frame-type-specific version from the frame header.
///     flags (int): Raw 16-bit frame flags; bit 1 is ``HASH_PRESENT``
///         (see :attr:`has_hash`), and bit 2 of a data object frame is
///         ``tensogram.FRAME_FLAG_SZIP_OFFSETS_EXACT``.
///     offset (int): Byte offset of the frame header within the message.
///     length (int): Whole-frame span in bytes, frame header through
///         ``ENDF``, excluding trailing alignment padding.
///     payload (bytes): The frame *content* — the 16-byte frame header and
///         the type-specific footer are excluded.  For a data-object frame
///         that is the encoded payload plus the trailing CBOR descriptor;
///         for every other type it is the CBOR body.  Materialised on
///         access from the source buffer, so walking frames for their
///         offsets costs no payload copies.
///     has_hash (bool): The frame's ``HASH_PRESENT`` flag — its hash slot
///         holds a real digest.
///     is_data_object (bool): ``True`` for data-object frames
///         (``NTensorFrame`` in v3).
#[pyclass(name = "Frame")]
struct PyFrame {
    #[pyo3(get)]
    frame_type: String,
    #[pyo3(get)]
    frame_type_code: u16,
    #[pyo3(get)]
    version: u16,
    #[pyo3(get)]
    flags: u16,
    #[pyo3(get)]
    offset: usize,
    #[pyo3(get)]
    length: usize,
    #[pyo3(get)]
    has_hash: bool,
    #[pyo3(get)]
    is_data_object: bool,
    /// The source message, retained so :attr:`payload` can be sliced on
    /// demand rather than copied for every frame the walk yields.
    buf: PyBackedBytes,
    payload_offset: usize,
    payload_len: usize,
}

#[pymethods]
impl PyFrame {
    /// The frame's content as ``bytes`` (header and footer excluded).
    #[getter]
    fn payload<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(
            py,
            &self.buf[self.payload_offset..self.payload_offset + self.payload_len],
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "Frame(frame_type='{}', offset={}, length={}, payload_len={}, has_hash={})",
            self.frame_type,
            self.offset,
            self.length,
            self.payload_len,
            if self.has_hash { "True" } else { "False" },
        )
    }
}

/// Structural description of one frame, without its payload bytes.
///
/// `payload_offset` is an absolute offset into the source message (the
/// core reports the payload as a borrowed slice; the binding keeps the
/// span so the bytes can be produced later from the retained buffer).
struct FrameRecord {
    frame_type: FrameType,
    version: u16,
    flags: u16,
    offset: usize,
    length: usize,
    has_hash: bool,
    payload_offset: usize,
    payload_len: usize,
}

/// Walk the frames of a **single** message.
///
/// Direct binding of the Rust core :func:`tensogram::frames`.  Yields one
/// :class:`Frame` per ``next()``, in wire order, for frame types 1–9.  The
/// preamble and postamble are *not* frames and are never yielded — use
/// :func:`message_header` for the envelope.
///
/// Args:
///     buf: The bytes of **one** message, starting at its ``TENSOGRM``
///         preamble.  For a multi-message buffer or file, slice it first::
///
///             for offset, length in tensogram.scan(buf):
///                 for frame in tensogram.frames(buf[offset:offset + length]):
///                     ...
///
///         Passing an unsliced multi-message buffer is not an error, but the
///         walk stops at the end of the first message.
///
/// Returns:
///     :class:`FrameIter` — an iterator of :class:`Frame` objects.
///
/// Raises:
///     ValueError: If ``buf`` does not start with a readable preamble.  A
///         preamble that parses but is followed by a malformed frame chain
///         raises from ``next()`` instead, after the frames that did parse:
///         a message that is cut short, bytes between frames that are not
///         alignment padding, and a frame without ``ENDF`` are all errors.
///
/// Example::
///
///     for frame in tensogram.frames(msg):
///         print(frame.frame_type, frame.offset, frame.length, len(frame.payload))
#[pyfunction]
#[pyo3(name = "frames")]
fn py_frames(buf: PyBackedBytes) -> PyResult<PyFrameIter> {
    use tensogram_lib::wire::FRAME_HEADER_SIZE;

    // The core iterator borrows `buf`, so the structural walk (frame
    // headers only — no payload is touched) runs here and the payload
    // spans are resolved against the retained buffer on demand.  This is
    // the same shape as `objects_metadata` / `ObjectMetadataIter`.
    let mut records: Vec<FrameRecord> = Vec::new();
    let mut error: Option<TensogramError> = None;
    for item in core_frames(&buf).map_err(to_py_err)? {
        match item {
            Ok(info) => records.push(FrameRecord {
                frame_type: info.frame_type,
                version: info.version,
                flags: info.flags,
                offset: info.offset,
                length: info.length,
                // The core owns the meaning of the flag bits.
                has_hash: info.has_hash(),
                // `FrameInfo::payload` starts right after the frame header
                // and stops before the type-specific footer.
                payload_offset: info.offset + FRAME_HEADER_SIZE,
                payload_len: info.payload.len(),
            }),
            // The core iterator yields at most one error and then stops;
            // it is surfaced from `__next__` in the position it occurred.
            Err(e) => {
                error = Some(e);
                break;
            }
        }
    }
    Ok(PyFrameIter {
        buf,
        records,
        index: 0,
        error,
    })
}

/// Iterator over the frames of a single message.
///
/// Created by :func:`frames`.  Implements ``__len__`` (frames left to
/// yield, not counting a trailing framing error).  A malformed frame chain
/// raises ``ValueError`` from ``next()`` once, after the frames that did
/// parse; iteration then stops cleanly.
///
/// Cost model: the structural walk reads frame *headers* only and never
/// touches payload bytes; each ``next()`` then materialises one
/// :class:`Frame`, whose ``payload`` is sliced out of the retained source
/// buffer on access.  Walking a large message to inspect offsets and
/// lengths therefore copies nothing.
#[pyclass(name = "FrameIter")]
struct PyFrameIter {
    buf: PyBackedBytes,
    records: Vec<FrameRecord>,
    index: usize,
    /// Framing error that ended the walk, replayed once in position.
    error: Option<TensogramError>,
}

#[pymethods]
impl PyFrameIter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<PyObject>> {
        if let Some(record) = self.records.get(self.index) {
            self.index += 1;
            let frame = PyFrame {
                frame_type: frame_type_name(record.frame_type).to_string(),
                frame_type_code: record.frame_type as u16,
                version: record.version,
                flags: record.flags,
                offset: record.offset,
                length: record.length,
                has_hash: record.has_hash,
                is_data_object: record.frame_type.is_data_object(),
                buf: self.buf.clone_ref(py),
                payload_offset: record.payload_offset,
                payload_len: record.payload_len,
            };
            return Ok(Some(frame.into_pyobject(py)?.into_any().unbind()));
        }
        // `take` makes the error a one-shot: the next call ends the walk.
        match self.error.take() {
            Some(e) => Err(to_py_err(e)),
            None => Ok(None),
        }
    }

    fn __len__(&self) -> usize {
        self.records.len().saturating_sub(self.index)
    }

    fn __repr__(&self) -> String {
        let remaining = self.records.len().saturating_sub(self.index);
        format!(
            "FrameIter(position={}, remaining={})",
            self.index, remaining
        )
    }
}

/// A message's envelope (its 24-byte preamble), decoded into typed values.
///
/// Direct binding of the Rust core ``tensogram::MessageHeader``, returned
/// by :func:`message_header`.  The eight structural predicates keep the
/// core's ``has_`` prefix and are plain read-only ``bool`` attributes, so
/// ``header.has_header_index`` reads the same in every binding.
///
/// Attributes:
///     version (int): Wire-format version (3 in v3).
///     total_length (int): Total message length in bytes, preamble through
///         postamble.  ``0`` for a streaming message whose length was never
///         back-filled.
///     flags (int): Raw preamble flag bits; prefer the predicates below.
///     has_header_metadata (bool): A ``HeaderMetadata`` frame is present
///         (random-access mode).
///     has_footer_metadata (bool): A ``FooterMetadata`` frame is present
///         (streaming mode).
///     has_header_index (bool): A ``HeaderIndex`` frame is present.
///     has_footer_index (bool): A ``FooterIndex`` frame is present.
///     has_header_hashes (bool): A ``HeaderHash`` frame is present.
///     has_footer_hashes (bool): A ``FooterHash`` frame is present.
///     has_preceder_metadata (bool): Every data-object frame has a
///         ``PrecederMetadata`` frame directly before it; when ``False``,
///         none has one.
///     has_hashes_present (bool): Advisory — every frame has its per-frame
///         ``HASH_PRESENT`` bit set.  The per-frame :attr:`Frame.has_hash`
///         stays authoritative for any single frame.
///
/// In a buffered (``encode``) message the flags describe the frames
/// exactly.  A streaming message writes its preamble before any object, so
/// in general only "frame present means flag set" holds there.
/// ``has_preceder_metadata`` is exact in every message the validator
/// accepts; streams of version 0.24.0 and earlier set it without having
/// the frames, and :func:`validate` reports them.
#[pyclass(name = "MessageHeader")]
struct PyMessageHeader {
    #[pyo3(get)]
    version: u16,
    #[pyo3(get)]
    total_length: u64,
    #[pyo3(get)]
    flags: u16,
    #[pyo3(get)]
    has_header_metadata: bool,
    #[pyo3(get)]
    has_footer_metadata: bool,
    #[pyo3(get)]
    has_header_index: bool,
    #[pyo3(get)]
    has_footer_index: bool,
    #[pyo3(get)]
    has_header_hashes: bool,
    #[pyo3(get)]
    has_footer_hashes: bool,
    #[pyo3(get)]
    has_preceder_metadata: bool,
    #[pyo3(get)]
    has_hashes_present: bool,
}

#[pymethods]
impl PyMessageHeader {
    fn __repr__(&self) -> String {
        let mut present: Vec<&str> = Vec::new();
        for (name, set) in [
            ("header_metadata", self.has_header_metadata),
            ("footer_metadata", self.has_footer_metadata),
            ("header_index", self.has_header_index),
            ("footer_index", self.has_footer_index),
            ("header_hashes", self.has_header_hashes),
            ("footer_hashes", self.has_footer_hashes),
            ("preceder_metadata", self.has_preceder_metadata),
            ("hashes_present", self.has_hashes_present),
        ] {
            if set {
                present.push(name);
            }
        }
        format!(
            "MessageHeader(version={}, total_length={}, flags=0x{:04x}, present=[{}])",
            self.version,
            self.total_length,
            self.flags,
            present.join(", ")
        )
    }
}

/// Read a message's envelope without walking its frames.
///
/// Direct binding of the Rust core :func:`tensogram::message_header`.
/// Parses only the 24-byte preamble, so it is the cheapest way to tell a
/// random-access message (metadata / index / hashes in the *header*) from a
/// streaming one (in the *footer*).
///
/// Args:
///     buf: The bytes of **one** message, starting at its ``TENSOGRM``
///         preamble.  For a multi-message buffer, slice it with
///         :func:`scan` first; reading an unsliced buffer describes only
///         the first message.
///
/// Returns:
///     :class:`MessageHeader`.
///
/// Raises:
///     ValueError: If ``buf`` does not start with a readable preamble.
///
/// Example::
///
///     header = tensogram.message_header(msg)
///     if header.has_header_index:
///         print("random-access message of", header.total_length, "bytes")
#[pyfunction]
#[pyo3(name = "message_header")]
fn py_message_header(buf: PyBackedBytes) -> PyResult<PyMessageHeader> {
    let header = core_message_header(&buf).map_err(to_py_err)?;
    Ok(PyMessageHeader {
        version: header.version,
        total_length: header.total_length,
        flags: header.flags.bits(),
        has_header_metadata: header.has_header_metadata(),
        has_footer_metadata: header.has_footer_metadata(),
        has_header_index: header.has_header_index(),
        has_footer_index: header.has_footer_index(),
        has_header_hashes: header.has_header_hashes(),
        has_footer_hashes: header.has_footer_hashes(),
        has_preceder_metadata: header.has_preceder_metadata(),
        has_hashes_present: header.has_hashes_present(),
    })
}

/// Compute a hash digest over arbitrary bytes.
///
/// Mirrors Rust :func:`tensogram::compute_hash`, the WASM
/// ``compute_hash`` export, and ``tgm_compute_hash`` in the C FFI.
/// Useful for verifying an encoded payload against the hash recorded
/// in a descriptor, or for pre-computing a hash before calling
/// :func:`encode_pre_encoded`.
///
/// Args:
///     data: Bytes to hash — ``bytes`` or ``bytearray``.  Zero-copy
///         for ``bytes`` via :class:`PyBackedBytes`.  For other
///         buffer-protocol objects (``memoryview``, ``numpy.ndarray``,
///         etc.) call ``bytes(obj)`` / ``obj.tobytes()`` first.
///     algo: Algorithm name.  ``"xxh3"`` is the only supported value
///         today and the default.
///
/// Returns:
///     The hex-encoded digest as a ``str`` (16 characters for xxh3-64).
///
/// Raises:
///     TypeError: If ``data`` is not ``bytes`` or ``bytearray``.
///     ValueError: If ``algo`` is not a recognised algorithm name.
///
/// Example::
///
///     >>> tensogram.compute_hash(b"hello world")
///     'd447b1ea40e6988b'
#[pyfunction]
#[pyo3(name = "compute_hash", signature = (data, algo="xxh3"))]
fn py_compute_hash(data: PyBackedBytes, algo: &str) -> PyResult<String> {
    // v3 has exactly one algorithm; the binding still accepts a
    // string for forward-compat and to reject typos cleanly.
    parse_hash_name(Some(algo)).map_err(to_py_err)?;
    Ok(tensogram_lib::compute_hash(&data))
}

/// Run environment diagnostics and return the report as a Python dict.
///
/// Mirrors the Rust :func:`tensogram::doctor::run_diagnostics`, the
/// WASM ``doctor()`` export, and the ``tensogram doctor`` CLI
/// subcommand.  The Python build does **not** run the GRIB or NetCDF
/// converter self-tests — those features are CLI-only — so the
/// ``self_test`` array covers only the core encode/decode pipeline
/// plus the codecs that were compiled into this Python wheel.
///
/// Returns:
///     A ``dict`` with three top-level keys:
///       - ``build`` (dict): version, wire-format version, target
///         triple, and build profile.
///       - ``features`` (list[dict]): one entry per known feature.
///         ``state == "on"`` rows additionally carry ``backend``,
///         ``linkage``, and (where available) ``version``.
///       - ``self_test`` (list[dict]): one entry per self-test step
///         with ``label`` and ``outcome`` (``"ok"`` / ``"failed"``
///         / ``"skipped"``).
///
///     The shape matches the JSON schema documented in
///     ``docs/src/cli/doctor.md``.
///
/// Example::
///
///     >>> import tensogram
///     >>> report = tensogram.doctor()
///     >>> report["build"]["version"]
///     '0.19.0'
///     >>> [f["name"] for f in report["features"] if f["state"] == "on"][:3]
///     ['szip', 'zstd', 'lz4']
#[pyfunction]
#[pyo3(name = "doctor")]
fn py_doctor(py: Python<'_>) -> PyResult<PyObject> {
    let report = tensogram_lib::doctor::run_diagnostics();
    // Round-trip through JSON: serde already produces the canonical
    // shape we promise across all language bindings, and Python's
    // built-in `json.loads` returns the matching native types
    // (`dict`/`list`/`str`/`int`) without pulling in pythonize.
    let json = serde_json::to_string(&report)
        .map_err(|e| PyValueError::new_err(format!("failed to serialise doctor report: {e}")))?;
    let json_module = py.import("json")?;
    json_module
        .call_method1("loads", (json,))
        .map(|v| v.unbind())
}

/// Compute simple-packing parameters for a float32 or float64 array.
///
/// The parameters of float32 values are those of the same values given as
/// float64; the values are not copied to a float64 array first.
///
/// Args:
///     values: 1-d float32 or float64 numpy array of any memory layout and
///         byte order (must not contain NaN, Inf or a masked value).
///     bits_per_value: quantization depth (e.g. 16).
///     decimal_scale_factor: decimal scaling (usually 0).
///
/// Returns a dict with ``sp_``-prefixed keys:
/// ``sp_reference_value``, ``sp_binary_scale_factor``,
/// ``sp_decimal_scale_factor``, ``sp_bits_per_value``.
///
/// The dict can be spread directly into a descriptor literal::
///
///     params = tensogram.compute_packing_params(data.ravel(), 16, 0)
///     desc = {"type": "ntensor", "encoding": "simple_packing",
///             "shape": [...], "dtype": "float64", **params}
///
/// The encoder also auto-computes these values when the descriptor
/// carries only ``sp_bits_per_value`` (and optionally
/// ``sp_decimal_scale_factor``) — calling this function explicitly
/// is only needed if the caller wants to cache or inspect the derived
/// params across multiple encodes (for example to pin
/// ``sp_reference_value`` across a time-series).
#[pyfunction]
fn compute_packing_params(
    py: Python<'_>,
    values: &Bound<'_, PyAny>,
    bits_per_value: u32,
    decimal_scale_factor: i32,
) -> PyResult<PyObject> {
    use tensogram_encodings::simple_packing::{compute_params, compute_params_f32};

    let contiguous = |e| PyValueError::new_err(format!("{e}"));
    let masked = masked_count(values)?;
    if masked > 0 {
        // A value filled in would widen the range that the parameters cover.
        return Err(refused_mask(masked, "pass the others, np.ma.compressed(a)"));
    }
    let values = c_ordered(values)?;
    let params = if let Ok(array) = values.extract::<numpy::PyReadonlyArray1<'_, f32>>() {
        compute_params_f32(
            array.as_slice().map_err(contiguous)?,
            bits_per_value,
            decimal_scale_factor,
        )
    } else if let Ok(array) = values.extract::<numpy::PyReadonlyArray1<'_, f64>>() {
        compute_params(
            array.as_slice().map_err(contiguous)?,
            bits_per_value,
            decimal_scale_factor,
        )
    } else {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "compute_packing_params expects a 1-d float32 or float64 numpy array",
        ));
    }
    .map_err(|e| PyValueError::new_err(format!("{e}")))?;

    let dict = PyDict::new(py);
    dict.set_item("sp_reference_value", params.reference_value)?;
    dict.set_item("sp_binary_scale_factor", params.binary_scale_factor)?;
    dict.set_item("sp_decimal_scale_factor", params.decimal_scale_factor)?;
    dict.set_item("sp_bits_per_value", params.bits_per_value)?;
    Ok(dict.into_any().unbind())
}

// ---------------------------------------------------------------------------
// PyStreamingEncoder — wraps StreamingEncoder<Cursor<Vec<u8>>>
// ---------------------------------------------------------------------------

/// Progressive, frame-at-a-time encoder backed by an in-memory ``bytes`` buffer.
///
/// Unlike :func:`encode`, which builds a complete message in one shot, the
/// streaming encoder writes each object frame as soon as
/// :meth:`write_object` (or :meth:`write_object_pre_encoded`) is called.
/// Call :meth:`finish` to flush the footer frames + postamble and retrieve the
/// complete wire-format message.
///
/// Two finish modes:
///
/// - :meth:`finish` writes the postamble with ``total_length = 0`` and the
///   preamble with ``total_length = 0`` — fastest path, but readers must
///   forward-scan to find the next message boundary because the
///   backward-locatability invariant in the wire format §7 is not met.
/// - :meth:`finish_backfilled` seeks back into the in-memory cursor and
///   patches both length slots with the real message length so readers can
///   backward-scan from EOF in O(1) using the postamble's mirrored
///   ``total_length``.  Required for fixtures or workloads that exercise
///   the bidirectional remote walker.
///
/// To produce a sequence of messages from a single encoder, use
/// :meth:`finish_and_reset` or :meth:`finish_and_reset_backfilled` instead
/// of constructing a new encoder per message.
///
/// Example::
///
///     enc = tensogram.StreamingEncoder({})
///     enc.write_object({"type": "ntensor", "shape": [4], "dtype": "float32"},
///                      np.ones(4, dtype=np.float32))
///     msg = enc.finish()              # streaming-mode (total_length=0)
///     # or
///     msg = enc.finish_backfilled()   # backfilled (full backward locatability)
///
/// Multi-message sequence without re-allocation::
///
///     enc = tensogram.StreamingEncoder({})
///     for field in fields:
///         enc.write_object(descriptor, data)
///         wire_bytes = enc.finish_and_reset_backfilled()
///         send(wire_bytes)
///
/// Message-level metadata learnt while encoding goes in via
/// :meth:`set_footer_metadata`; those keys reach the footer metadata frame,
/// which supersedes the header frame on decode.
#[pyclass(name = "StreamingEncoder")]
struct PyStreamingEncoder {
    inner: Option<StreamingEncoder<std::io::Cursor<Vec<u8>>>>,
    /// What `write_object` does with the masked values of an array.
    allow_nan: bool,
}

#[pymethods]
impl PyStreamingEncoder {
    /// Begin a new streaming message.
    ///
    /// Args:
    ///     global_meta_dict: ``{"base": [...], ...}`` with any extra keys.
    ///     hash: ``"xxh3"`` (default) or ``None`` to skip integrity hashing.
    ///     threads: thread budget for intra-codec parallelism inside
    ///         :meth:`write_object` (axis B only — streaming encoding
    ///         does not have cross-object parallelism by design).
    ///         Default ``0`` preserves the sequential path.
    ///     parallel_threshold_bytes: payload size from which the thread budget
    ///         is used (``None`` = 64 KiB, ``0`` = always).
    ///     aggregate_hash: aggregate hash frame placement — ``"auto"``
    ///         (default; streaming → footer), ``"none"`` or ``"footer"``.
    ///         ``"header"`` / ``"both"`` raise ``ValueError``: the
    ///         streaming header is written before any data object.
    ///     compression_backend: szip / zstd implementation — ``"auto"``
    ///         (default), ``"ffi"``, ``"pure"``.
    #[new]
    #[pyo3(
        signature = (
            global_meta_dict,
            hash=Some("xxh3"),
            threads=0,
            allow_nan=false,
            allow_inf=false,
            nan_mask_method=None,
            pos_inf_mask_method=None,
            neg_inf_mask_method=None,
            small_mask_threshold_bytes=None,
            aggregate_hash=None,
            compression_backend=None,
            parallel_threshold_bytes=None,
        )
    )]
    #[allow(clippy::too_many_arguments)]
    fn new(
        global_meta_dict: &Bound<'_, PyDict>,
        hash: Option<&str>,
        threads: u32,
        allow_nan: bool,
        allow_inf: bool,
        nan_mask_method: Option<&str>,
        pos_inf_mask_method: Option<&str>,
        neg_inf_mask_method: Option<&str>,
        small_mask_threshold_bytes: Option<usize>,
        aggregate_hash: Option<&str>,
        compression_backend: Option<&str>,
        parallel_threshold_bytes: Option<usize>,
    ) -> PyResult<Self> {
        let global_meta = dict_to_global_metadata(global_meta_dict)?;
        let options = make_encode_options_full(
            hash,
            threads,
            parallel_threshold_bytes,
            allow_nan,
            allow_inf,
            nan_mask_method,
            pos_inf_mask_method,
            neg_inf_mask_method,
            small_mask_threshold_bytes,
            aggregate_hash,
            compression_backend,
        )?;
        let inner = StreamingEncoder::new(std::io::Cursor::new(Vec::new()), &global_meta, &options)
            .map_err(to_py_err)?;
        Ok(Self {
            inner: Some(inner),
            allow_nan,
        })
    }

    /// Add metadata to the preceder of the next data object.
    ///
    /// The encoder writes a ``PrecederMetadata`` frame immediately *ahead*
    /// of every object, so a progressive reader learns its shape and dtype
    /// before its payload bytes arrive.  The keys of *metadata* go into that
    /// frame's ``base`` entry.  They are only held here: the frame goes out
    /// with the object, and :meth:`bytes_written` grows then.  An object
    /// that is refused leaves them held.  Must be followed by exactly one
    /// :meth:`write_object` or :meth:`write_object_pre_encoded` call before
    /// the next :meth:`write_preceder` or :meth:`finish`.
    ///
    /// Mirrors the Rust ``StreamingEncoder::write_preceder``.
    ///
    /// Args:
    ///     metadata: dict of per-object metadata.  Must not contain the
    ///         library-managed ``_reserved_`` key.
    ///
    /// Raises:
    ///     ValueError: if ``_reserved_`` is present, or a preceder is
    ///         already pending (two ``write_preceder`` calls in a row).
    ///     RuntimeError: if the encoder has already been finished.
    fn write_preceder(&mut self, metadata: &Bound<'_, PyDict>) -> PyResult<()> {
        let inner = self
            .inner
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("StreamingEncoder already finished"))?;
        // The entry is merged into `base` at the next object's index.
        let index = inner.object_count();
        let map = py_dict_to_btree(metadata.as_any(), &|| format!("base[{index}]"))?;
        inner.write_preceder(map).map_err(to_py_err)
    }

    /// Encode and write a single data object frame.
    ///
    /// Args:
    ///     descriptor: dict with ``type``/``shape``/``dtype`` plus encoding
    ///         pipeline fields (``encoding``, ``filter``, ``compression``,
    ///         ``params``, etc.).
    ///     data: numpy array or ``bytes``-like object with the payload to
    ///         encode.  An array is stored in the order of its shape (C order)
    ///         and in the descriptor's ``byte_order``; ``bytes`` are stored as
    ///         they are.  An array whose type does not fit the descriptor's
    ///         dtype raises ``ValueError``; ``uint8`` and ``int8`` arrays are
    ///         raw bytes and fit any dtype.  Masked values are taken as by
    ///         :func:`encode`, with the ``allow_nan`` of the encoder.
    fn write_object(
        &mut self,
        descriptor: &Bound<'_, PyDict>,
        data: &Bound<'_, pyo3::PyAny>,
    ) -> PyResult<()> {
        let desc = dict_to_data_object_descriptor(descriptor)?;
        let bytes = extract_payload(data, &desc, self.allow_nan)?;
        let inner = self
            .inner
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("StreamingEncoder already finished"))?;
        inner.write_object(&desc, &bytes).map_err(to_py_err)
    }

    /// Write a pre-encoded data object frame directly (no pipeline).
    ///
    /// ``data`` must already contain the encoded payload matching the
    /// descriptor's ``encoding`` / ``filter`` / ``compression`` / ``params``
    /// (e.g. ``szip_block_offsets`` as a ``list[int]``, with
    /// ``"szip_block_offsets_exact": True`` if they are exact).  The library
    /// still computes and stamps the payload hash.
    fn write_object_pre_encoded(
        &mut self,
        descriptor: &Bound<'_, PyDict>,
        data: &Bound<'_, pyo3::PyAny>,
    ) -> PyResult<()> {
        let desc = dict_to_data_object_descriptor(descriptor)?;
        let inner = self
            .inner
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("StreamingEncoder already finished"))?;
        // Zero-copy fast path for PyBytes; fall back to extract for bytearray / memoryview.
        if let Ok(py_bytes) = data.cast::<PyBytes>() {
            inner
                .write_object_pre_encoded(&desc, py_bytes.as_bytes())
                .map_err(to_py_err)
        } else {
            let bytes = extract_pre_encoded_item(data, "write_object_pre_encoded")?;
            inner
                .write_object_pre_encoded(&desc, &bytes)
                .map_err(to_py_err)
        }
    }

    /// Add message-level annotations to the footer metadata frame.
    ///
    /// Args:
    ///     extra: dict of keys to merge into the footer metadata frame's
    ///         ``_extra_`` map.
    ///
    /// Call this at any point before a finish method for facts only known
    /// once the objects are written — which requested parameters actually
    /// had data, value ranges, counts.  Keys override same-named keys from
    /// the constructor metadata's ``_extra_``, so the header can carry a
    /// provisional value and the footer the final one.
    ///
    /// Repeated calls accumulate; a repeated key takes the value from the
    /// later call.  The pending map is per-message: :meth:`finish_and_reset`
    /// and :meth:`finish_and_reset_backfilled` clear it.
    ///
    /// The keys ``_reserved_``, ``base``, ``_extra_`` and ``extra`` name
    /// sections of the message metadata: they raise ``ValueError``, and the
    /// refused call adds nothing.
    ///
    /// Example::
    ///
    ///     enc = tensogram.StreamingEncoder({"_extra_": {"status": "partial"}})
    ///     enc.write_object(descriptor, values)
    ///     enc.set_footer_metadata({"status": "complete", "written": 1})
    ///     msg = enc.finish()
    fn set_footer_metadata(&mut self, extra: &Bound<'_, PyDict>) -> PyResult<()> {
        let map = py_dict_to_btree(extra.as_any(), &|| "_extra_".to_string())?;
        let inner = self
            .inner
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("StreamingEncoder already finished"))?;
        inner.set_footer_metadata(map).map_err(to_py_err)
    }

    /// Finalize the stream and return the complete wire-format ``bytes``.
    ///
    /// Streaming mode: writes ``total_length = 0`` in both the preamble and
    /// postamble.  Readers fall back to forward-scan to find message
    /// boundaries.  See :meth:`finish_backfilled` for the backward-locatable
    /// alternative.
    ///
    /// Subsequent calls on this encoder raise ``RuntimeError``.
    fn finish<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let inner = self
            .inner
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("StreamingEncoder already finished"))?;
        let cursor = inner.finish().map_err(to_py_err)?;
        Ok(PyBytes::new(py, cursor.get_ref()))
    }

    /// Finalize the stream and back-fill ``total_length`` in both the
    /// preamble and postamble before returning the complete wire-format
    /// ``bytes``.
    ///
    /// Equivalent to :meth:`finish` but the produced message satisfies the
    /// backward-locatability invariant in the wire format §7: readers can
    /// O(1) seek to ``end - 16`` to read the mirrored ``total_length`` and
    /// jump straight to the message start.  Required for the bidirectional
    /// remote walker and any workload that needs efficient backward access.
    ///
    /// Subsequent calls on this encoder raise ``RuntimeError``.
    fn finish_backfilled<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let inner = self
            .inner
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("StreamingEncoder already finished"))?;
        let cursor = inner.finish_with_backfill().map_err(to_py_err)?;
        Ok(PyBytes::new(py, cursor.get_ref()))
    }

    /// Finalise the current message and immediately begin the next one.
    ///
    /// Returns the wire-format ``bytes`` of the completed message (streaming
    /// mode: ``total_length = 0`` in both preamble and postamble, matching
    /// the :meth:`finish` contract).
    ///
    /// The encoder's accumulated state is reset and a fresh preamble +
    /// header metadata frame are written so this encoder object is
    /// immediately ready for the next :meth:`write_object` call.
    ///
    /// This is semantically equivalent to::
    ///
    ///     msg = enc.finish()
    ///     enc = tensogram.StreamingEncoder(...)   # expensive re-init
    ///
    /// but without the re-allocation of the encoder object.
    ///
    /// Raises ``RuntimeError`` if the encoder has already been exhausted
    /// by :meth:`finish` or :meth:`finish_backfilled`, and ``ValueError``,
    /// with nothing written, if the metadata has more ``base`` entries than
    /// objects were written: the encoder then takes the missing objects.
    fn finish_and_reset<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let inner = self
            .inner
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("StreamingEncoder already finished"))?;
        let bytes = inner.finish_and_reset().map_err(to_py_err)?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// Finalise the current message with back-filled length fields and
    /// immediately begin the next one.
    ///
    /// Like :meth:`finish_and_reset` but patches ``total_length`` in both
    /// the preamble and postamble before returning the bytes, satisfying the
    /// backward-locatability invariant from wire-format §7.  Use this when
    /// the concatenated output must support the bidirectional remote walker
    /// or O(1) backward scans.
    ///
    /// Raises ``RuntimeError`` if the encoder has already been exhausted
    /// by :meth:`finish` or :meth:`finish_backfilled`.
    fn finish_and_reset_backfilled<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let inner = self
            .inner
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("StreamingEncoder already finished"))?;
        let bytes = inner.finish_and_reset_with_backfill().map_err(to_py_err)?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// Number of data object frames written so far.
    ///
    /// Mirrors the Rust ``StreamingEncoder::object_count``.  Raises
    /// ``RuntimeError`` once the encoder has been consumed by
    /// :meth:`finish` / :meth:`finish_backfilled` (its counters are
    /// moved into the footer at that point and no longer readable).
    fn object_count(&self) -> PyResult<usize> {
        let inner = self
            .inner
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("StreamingEncoder already finished"))?;
        Ok(inner.object_count())
    }

    /// Total bytes written to the in-memory buffer so far (including the
    /// preamble and header frame, excluding the not-yet-written footer +
    /// postamble).
    ///
    /// Mirrors the Rust ``StreamingEncoder::bytes_written``.  Raises
    /// ``RuntimeError`` once the encoder has been finished.
    fn bytes_written(&self) -> PyResult<u64> {
        let inner = self
            .inner
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("StreamingEncoder already finished"))?;
        Ok(inner.bytes_written())
    }
}

/// Parse a Python level string into ValidateOptions.
fn parse_validate_options(level: &str, check_canonical: bool) -> PyResult<ValidateOptions> {
    let (max_level, checksum_only) = match level {
        "quick" => (ValidationLevel::Structure, false),
        "default" => (ValidationLevel::Integrity, false),
        "checksum" => (ValidationLevel::Integrity, true),
        "full" => (ValidationLevel::Fidelity, false),
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown validation level: '{}', expected one of: quick, default, checksum, full",
                other
            )));
        }
    };
    Ok(ValidateOptions {
        max_level,
        check_canonical,
        checksum_only,
    })
}

/// Convert a serde_json::Value to a Python object.
fn json_value_to_py(py: Python<'_>, val: &serde_json::Value) -> PyResult<PyObject> {
    match val {
        serde_json::Value::Null => Ok(py.None()),
        serde_json::Value::Bool(b) => Ok((*b).into_pyobject(py)?.to_owned().into_any().unbind()),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(i.into_pyobject(py)?.into_any().unbind())
            } else if let Some(u) = n.as_u64() {
                Ok(u.into_pyobject(py)?.into_any().unbind())
            } else if let Some(f) = n.as_f64() {
                Ok(f.into_pyobject(py)?.into_any().unbind())
            } else {
                Err(PyValueError::new_err(format!(
                    "JSON number {n} cannot be represented as i64, u64, or f64"
                )))
            }
        }
        serde_json::Value::String(s) => Ok(s.into_pyobject(py)?.into_any().unbind()),
        serde_json::Value::Array(arr) => {
            let items: PyResult<Vec<PyObject>> =
                arr.iter().map(|v| json_value_to_py(py, v)).collect();
            let list = PyList::new(py, items?)?;
            Ok(list.into_any().unbind())
        }
        serde_json::Value::Object(map) => {
            let dict = PyDict::new(py);
            for (k, v) in map {
                dict.set_item(k, json_value_to_py(py, v)?)?;
            }
            Ok(dict.into_any().unbind())
        }
    }
}

/// Validate a single Tensogram message buffer.
///
/// Checks structural integrity, metadata correctness, hash verification,
/// and optionally data fidelity (NaN/Inf detection) depending on the
/// validation level.
///
/// Args:
///     buf: Wire-format message bytes (a single message, not a file).
///     level: Validation depth — ``"quick"`` (structure only),
///         ``"default"`` (up to hash verification), ``"checksum"``
///         (hash verification, suppress structural warnings),
///         ``"full"`` (full decode + NaN/Inf scan).
///     check_canonical: Check RFC 8949 deterministic CBOR key ordering.
///
/// Returns:
///     A dict with keys ``"issues"`` (list of issue dicts), ``"object_count"``
///     (int), and ``"hash_verified"`` (bool).  Each issue dict contains
///     ``"code"``, ``"level"``, ``"severity"``, ``"description"``, and
///     optionally ``"object_index"`` and ``"byte_offset"``.
#[pyfunction]
#[pyo3(name = "validate", signature = (buf, level="default", check_canonical=false))]
fn py_validate(
    py: Python<'_>,
    buf: PyBackedBytes,
    level: &str,
    check_canonical: bool,
) -> PyResult<PyObject> {
    let options = parse_validate_options(level, check_canonical)?;
    let report = py.detach(|| validate_message(&buf, &options));
    let json_val = serde_json::to_value(&report)
        .map_err(|e| PyValueError::new_err(format!("serialization error: {e}")))?;
    json_value_to_py(py, &json_val)
}

/// Validate all messages in a ``.tgm`` file.
///
/// Uses streaming I/O — only one message is in memory at a time.
/// Detects gaps, trailing bytes, and truncated messages between valid
/// messages.
///
/// Args:
///     path: Path to a ``.tgm`` file.
///     level: Validation depth (same as :func:`validate`).
///     check_canonical: Check RFC 8949 deterministic CBOR key ordering.
///
/// Returns:
///     A dict with keys ``"file_issues"`` (list of file-level issue dicts)
///     and ``"messages"`` (list of per-message validation report dicts).
///     Each file-level issue has ``"byte_offset"``, ``"length"``, and
///     ``"description"``.  Each message report has the same structure as
///     the return value of :func:`validate`.
///
/// Raises:
///     OSError: If the file cannot be opened or read.
#[pyfunction]
#[pyo3(name = "validate_file", signature = (path, level="default", check_canonical=false))]
fn py_validate_file(
    py: Python<'_>,
    path: &str,
    level: &str,
    check_canonical: bool,
) -> PyResult<PyObject> {
    let options = parse_validate_options(level, check_canonical)?;
    let path = path.to_string();
    let report = py
        .detach(|| core_validate_file(Path::new(&path), &options))
        .map_err(|e| PyIOError::new_err(format!("{e}")))?;
    let json_val = serde_json::to_value(&report)
        .map_err(|e| PyValueError::new_err(format!("serialization error: {e}")))?;
    json_value_to_py(py, &json_val)
}

/// Validate all messages in an in-memory multi-message buffer.
///
/// Direct binding of the Rust core :func:`tensogram::validate_buffer` —
/// the in-memory counterpart to :func:`validate_file`.  Distinct from
/// :func:`validate`, which checks a **single** message: this scans *buf*
/// for message boundaries, validates each message, and also reports
/// file-level issues (gaps between messages, trailing bytes).
///
/// Args:
///     buf: bytes containing zero or more wire-format messages.
///     level: Validation depth (same as :func:`validate`).
///     check_canonical: Check RFC 8949 deterministic CBOR key ordering.
///
/// Returns:
///     A dict with keys ``"file_issues"`` (list of file-level issue dicts)
///     and ``"messages"`` (list of per-message validation report dicts) —
///     the same shape as :func:`validate_file`.  Each file-level issue has
///     ``"byte_offset"``, ``"length"``, and ``"description"``.  Each
///     message report has the same structure as the return value of
///     :func:`validate` (``"issues"`` / ``"object_count"`` /
///     ``"hash_verified"``).
#[pyfunction]
#[pyo3(name = "validate_buffer", signature = (buf, level="default", check_canonical=false))]
fn py_validate_buffer(
    py: Python<'_>,
    buf: PyBackedBytes,
    level: &str,
    check_canonical: bool,
) -> PyResult<PyObject> {
    let options = parse_validate_options(level, check_canonical)?;
    let report = py.detach(|| core_validate_buffer(&buf, &options));
    let json_val = serde_json::to_value(&report)
        .map_err(|e| PyValueError::new_err(format!("serialization error: {e}")))?;
    json_value_to_py(py, &json_val)
}

// ---------------------------------------------------------------------------
// Module definition
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Awaitables of the asynchronous functions, and interpreter shutdown
// ---------------------------------------------------------------------------

/// How every asynchronous function returns its awaitable.
///
/// A Rust future ends on a thread of the Tokio runtime, which attaches to
/// Python to hand the result to the event loop.  The loop can go on, and the
/// program end, before that thread is done.  It then asks for the GIL of a
/// finalising interpreter: CPython up to 3.13.7 ends such a thread with
/// `pthread_exit`, and the process aborts when this unwinds through Rust
/// frames; later versions park it for ever.  Therefore:
///
/// - a future works on Rust values only: its result or error becomes a Python
///   object while it is delivered, the only time its thread attaches;
/// - the deliveries under way are counted, and interpreter shutdown waits for
///   them and lets no new one begin.  A future that is still running, or was
///   cancelled, is not waited for.
///
/// A call made from then on gets no result.  On the thread that shuts the
/// interpreter down it is refused, as that thread could wait for ever.  Other
/// threads still running then are daemon threads, which Python abandons: their
/// futures never end.  An exception there would have them report it while the
/// interpreter finalises, which can abort CPython.
///
/// Shutdown waits for as long as a delivery, or a call, takes.  An event loop
/// of one's own whose `call_soon_threadsafe` or `create_future` blocks until
/// something that happens after the exit functions can therefore make it wait
/// for ever.  Those of asyncio and uvloop do not wait for anything.
#[cfg(feature = "async")]
mod asyncio_bridge {
    use std::any::Any;
    use std::ffi::CStr;
    use std::future::Future;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::pin::Pin;
    use std::sync::atomic::{AtomicPtr, AtomicU32, Ordering};
    use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
    use std::thread::{self, ThreadId};

    use pyo3::exceptions::PyRuntimeError;
    use pyo3::prelude::*;
    use pyo3::sync::PyOnceLock;
    use pyo3::types::PyDict;
    use pyo3::{IntoPyObjectExt, ffi};
    use pyo3_async_runtimes::err::RustPanic;
    use pyo3_async_runtimes::{TaskLocals, generic, tokio as shared_runtime};
    use tensogram_lib::TensogramError;
    use tokio::task::{JoinError, JoinHandle};

    /// What one process knows of its deliveries and of its shutdown.
    struct Process {
        id: u32,
        state: Mutex<State>,
        idle: Condvar,
    }

    struct State {
        /// The thread that shuts the interpreter down, once it has begun to:
        /// no result is delivered from then on.
        shutting_down: Option<ThreadId>,
        /// [`ExitHook`] is registered with `atexit`.
        hooked: bool,
        /// Threads that shutdown waits for: see [`Busy`].
        busy: usize,
    }

    static PROCESS: AtomicPtr<Process> = AtomicPtr::new(std::ptr::null_mut());
    /// The process that started the Tokio runtime; 0 while none did.
    static RUNTIME_PROCESS: AtomicU32 = AtomicU32::new(0);

    /// The record of this process.  A forked child inherits that of its parent,
    /// which counts threads the child does not have, and whose mutex one of
    /// them may hold: the child never locks it, it starts its own.
    fn this_process() -> &'static Process {
        let id = std::process::id();
        let mut found = PROCESS.load(Ordering::Acquire);
        loop {
            // SAFETY: null, or published below and never freed.
            if let Some(process) = unsafe { found.as_ref() }
                && process.id == id
            {
                return process;
            }
            let own = Box::into_raw(Box::new(Process {
                id,
                state: Mutex::new(State {
                    shutting_down: None,
                    hooked: false,
                    busy: 0,
                }),
                idle: Condvar::new(),
            }));
            match PROCESS.compare_exchange(found, own, Ordering::AcqRel, Ordering::Acquire) {
                // SAFETY: published now, and never freed.
                Ok(_) => return unsafe { &*own },
                Err(other) => {
                    // SAFETY: never published, so no one else has it.
                    drop(unsafe { Box::from_raw(own) });
                    found = other;
                }
            }
        }
    }

    impl Process {
        /// Never held while a thread attaches to Python.
        fn state(&self) -> MutexGuard<'_, State> {
            self.state.lock().unwrap_or_else(PoisonError::into_inner)
        }

        /// Counts a thread that runs `future_into_py`, which calls Python
        /// code and so can lose the GIL in the middle: a daemon thread at exit.
        fn calling(&'static self) -> Busy {
            self.state().busy += 1;
            Busy(self)
        }

        /// Counts a delivery; `None` once shutdown has begun.
        fn delivering(&'static self) -> Option<Busy> {
            let mut state = self.state();
            if state.shutting_down.is_some() {
                return None;
            }
            state.busy += 1;
            Some(Busy(self))
        }
    }

    /// While one of these lives, interpreter shutdown waits.
    struct Busy(&'static Process);

    impl Drop for Busy {
        fn drop(&mut self) {
            let mut state = self.0.state();
            state.busy -= 1;
            if state.busy == 0 {
                self.0.idle.notify_all();
            }
        }
    }

    /// The Tokio runtime of `pyo3-async-runtimes`, with the deliveries counted:
    /// it runs each of them as a blocking task.
    struct CountedDelivery;

    impl generic::Runtime for CountedDelivery {
        type JoinError = JoinError;
        type JoinHandle = JoinHandle<()>;

        fn spawn<F>(future: F) -> Self::JoinHandle
        where
            F: Future<Output = ()> + Send + 'static,
        {
            RUNTIME_PROCESS.store(std::process::id(), Ordering::Relaxed);
            shared_runtime::get_runtime().spawn(future)
        }

        fn spawn_blocking<F>(deliver: F) -> Self::JoinHandle
        where
            F: FnOnce() + Send + 'static,
        {
            shared_runtime::get_runtime().spawn_blocking(move || {
                // A delivery that is not run is dropped unattached: PyO3
                // then leaves its Python references alone.
                if let Some(_busy) = this_process().delivering() {
                    deliver();
                }
            })
        }
    }

    impl generic::ContextExt for CountedDelivery {
        fn scope<F, R>(_: TaskLocals, future: F) -> Pin<Box<dyn Future<Output = R> + Send>>
        where
            F: Future<Output = R> + Send + 'static,
        {
            // No future here awaits a Python awaitable, so none needs the
            // event loop as a task-local value.
            Box::pin(future)
        }

        fn get_task_locals() -> Option<TaskLocals> {
            None
        }
    }

    /// Why a future failed, before it is a Python exception.
    pub(super) enum Failure {
        Core(TensogramError),
        Python(PyErr),
    }

    impl From<TensogramError> for Failure {
        fn from(error: TensogramError) -> Self {
            Failure::Core(error)
        }
    }

    impl From<PyErr> for Failure {
        fn from(error: PyErr) -> Self {
            Failure::Python(error)
        }
    }

    /// A result that needs Python to be built.
    pub(super) struct Later<C>(C);

    /// `convert` runs while the result is delivered.
    pub(super) fn later<C>(convert: C) -> Later<C>
    where
        C: FnOnce(Python<'_>) -> PyResult<Py<PyAny>> + Send + 'static,
    {
        Later(convert)
    }

    impl<'py, C> IntoPyObject<'py> for Later<C>
    where
        C: FnOnce(Python<'_>) -> PyResult<Py<PyAny>>,
    {
        type Target = PyAny;
        type Output = Bound<'py, PyAny>;
        type Error = PyErr;

        fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
            (self.0)(py).map(|object| object.into_bound(py))
        }
    }

    /// Results are delivered through the C API for threads that Python does
    /// not know, which attaches them to the main interpreter.
    fn in_main_interpreter(_py: Python<'_>) -> bool {
        // SAFETY: the calling thread is attached, as `_py` shows.
        unsafe { ffi::PyInterpreterState_GetID(ffi::PyInterpreterState_Get()) == 0 }
    }

    /// The exception that `pyo3-async-runtimes` raises for a panic.
    fn panic_error(panic: Box<dyn Any + Send>) -> PyErr {
        let message = panic
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
            .unwrap_or("unknown error");
        RustPanic::new_err(format!("rust future panicked: {message}"))
    }

    /// An `asyncio` future of the running loop for the outcome of `future`.
    pub(super) fn future_into_py<'py, F, T>(
        py: Python<'py>,
        future: F,
    ) -> PyResult<Bound<'py, PyAny>>
    where
        F: Future<Output = Result<T, Failure>> + Send + 'static,
        T: for<'a> IntoPyObject<'a> + Send + 'static,
    {
        if !in_main_interpreter(py) {
            return Err(PyRuntimeError::new_err(
                "tensogram's asynchronous functions work in the main interpreter only",
            ));
        }
        let runtime = RUNTIME_PROCESS.load(Ordering::Relaxed);
        if runtime != 0 && runtime != std::process::id() {
            return Err(PyRuntimeError::new_err(
                "this process was forked after its parent had used tensogram's asynchronous \
                 functions, and the threads that run them were not copied: fork before the \
                 first such call, or start the process with the \"spawn\" or \
                 \"forkserver\" method of multiprocessing",
            ));
        }
        let process = this_process();
        let _busy = process.calling();
        if process.state().shutting_down == Some(thread::current().id()) {
            return Err(PyRuntimeError::new_err(
                "the interpreter is shutting down: tensogram can no longer hand results to asyncio",
            ));
        }
        hook_into_exit(py)?;
        let locals = shared_runtime::get_current_locals(py)?;
        generic::future_into_py_with_locals::<CountedDelivery, _, _>(py, locals, async move {
            let outcome = future.await;
            Ok(later(move |py| {
                // `pyo3-async-runtimes` catches the panics of this future, not
                // those of its delivery: the Python future would never end.
                catch_unwind(AssertUnwindSafe(|| match outcome {
                    Ok(value) => value.into_py_any(py),
                    Err(Failure::Core(error)) => Err(super::to_py_err(error)),
                    Err(Failure::Python(error)) => Err(error),
                }))
                .unwrap_or_else(|panic| Err(panic_error(panic)))
            }))
        })
    }

    /// The class of the object that `atexit` holds for us.  Such an object
    /// acts when it is released, not when it is called: `atexit` releases its
    /// functions once all of them have run, and before CPython marks the
    /// interpreter as finalising.  So every exit function can still await,
    /// whenever it was registered.
    ///
    /// A forked child releases it too.  Releasing an object of PyO3 takes the
    /// lock of PyO3's pool of deferred references, which a thread of the parent
    /// may have held at the moment of the fork, and the child would hang.  So
    /// this is a class written in Python, which calls into the binding only in
    /// the process that registered the object.  `__del__` has all it needs in
    /// the object and in its defaults, as module globals can be gone by then.
    const EXIT_HOOK: &CStr = cr#"
import os
import sys


class ExitHook:
    __slots__ = ("process", "released")

    def __init__(self, process, released):
        self.process = process
        self.released = released

    def __call__(self):
        pass

    def __del__(self, getpid=os.getpid, getframe=sys._getframe):
        if getpid() == self.process:
            # At shutdown no Python code is below this frame.
            self.released(getframe().f_back is not None)
"#;

    fn new_exit_hook(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
        static CLASS: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
        let class = CLASS.get_or_try_init(py, || {
            let namespace = PyDict::new(py);
            namespace.set_item("__name__", "tensogram")?;
            py.run(EXIT_HOOK, Some(&namespace), None)?;
            namespace.as_any().get_item("ExitHook").map(Bound::unbind)
        })?;
        // A builtin function of CPython: releasing it runs no code of PyO3.
        let released = wrap_pyfunction!(hook_released, py)?;
        class.bind(py).call1((std::process::id(), released))
    }

    /// Registers an [`EXIT_HOOK`] object: at import, in a forked child at its
    /// first call, and again if the program released it itself
    /// (`atexit._clear()`, `atexit._run_exitfuncs()`).
    pub(super) fn hook_into_exit(py: Python<'_>) -> PyResult<()> {
        // A subinterpreter ends while the program goes on: its `atexit` says
        // nothing about the interpreter that the results are delivered to.
        if !in_main_interpreter(py) {
            return Ok(());
        }
        let process = this_process();
        {
            let mut state = process.state();
            if state.hooked || state.shutting_down.is_some() {
                return Ok(());
            }
            state.hooked = true;
        }
        let registered = new_exit_hook(py).and_then(|hook| {
            py.import("atexit")?.call_method1("register", (hook,))?;
            Ok(())
        });
        if registered.is_err() {
            process.state().hooked = false;
        }
        registered
    }

    #[pyfunction]
    fn hook_released(py: Python<'_>, by_the_program: bool) {
        let process = this_process();
        if by_the_program {
            process.state().hooked = false;
            return;
        }
        process.state().shutting_down = Some(thread::current().id());
        loop {
            py.detach(|| {
                let mut state = process.state();
                while state.busy > 0 {
                    state = process
                        .idle
                        .wait(state)
                        .unwrap_or_else(PoisonError::into_inner);
                }
            });
            // Attached again, so with a GIL a count of zero stays zero until
            // this thread gives it up: no call can have begun unseen.
            if process.state().busy == 0 {
                break;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// PyAsyncTensogramFile — async wrapper around TensogramFile
// ---------------------------------------------------------------------------

/// Async file-based Tensogram container for use with Python ``asyncio``.
///
/// Wraps :class:`TensogramFile` for non-blocking I/O.  Decode methods
/// return coroutines that can be composed with ``asyncio.gather``::
///
///     f = await tensogram.AsyncTensogramFile.open("data.tgm")
///     results = await asyncio.gather(
///         f.file_decode_object(0, 0),
///         f.file_decode_object(0, 1),
///     )
///
/// A single handle supports truly concurrent operations (no mutex).
#[cfg(feature = "async")]
#[pyclass(name = "AsyncTensogramFile")]
struct PyAsyncTensogramFile {
    file: Arc<TensogramFile>,
    cached_source: String,
    cached_is_remote: bool,
    cached_message_count: Arc<std::sync::OnceLock<usize>>,
}

#[cfg(feature = "async")]
#[pymethods]
impl PyAsyncTensogramFile {
    /// Open a local file or remote URL asynchronously.
    ///
    /// Auto-detects remote URLs (``s3://``, ``gs://``, ``http://``, etc.)
    /// when the ``remote`` feature is enabled.
    ///
    /// Returns a coroutine; use ``await``::
    ///
    ///     f = await AsyncTensogramFile.open("data.tgm")
    #[staticmethod]
    #[pyo3(signature = (source, *, bidirectional=true))]
    fn open<'py>(
        py: Python<'py>,
        source: &str,
        bidirectional: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let scan_opts = scan_opts_for(bidirectional);
        let source = source.to_string();
        asyncio_bridge::future_into_py(py, async move {
            let file = TensogramFile::open_source_async(&source, scan_opts).await?;
            let is_remote = file.is_remote();
            let source_str = file.source();
            let wrapped = PyAsyncTensogramFile {
                file: Arc::new(file),
                cached_source: source_str,
                cached_is_remote: is_remote,
                cached_message_count: Arc::new(std::sync::OnceLock::new()),
            };
            Ok(asyncio_bridge::later(move |py| {
                Ok(wrapped.into_pyobject(py)?.into_any().unbind())
            }))
        })
    }

    /// Open a remote URL with explicit storage options.
    ///
    /// Args:
    ///     source: Remote URL (``s3://``, ``gs://``, ``http://``, etc.).
    ///     storage_options: Optional dict of provider credentials / config.
    ///     bidirectional: Default ``True`` — pipelined bidirectional
    ///         remote scan walker.  Pass ``False`` to force a
    ///         forward-only walk.
    ///
    /// Type errors on ``storage_options`` and ``bidirectional`` surface
    /// at the call site, before any I/O.
    ///
    /// Returns a coroutine; use ``await``::
    ///
    ///     f = await AsyncTensogramFile.open_remote("s3://bucket/data.tgm",
    ///                                               {"region": "eu-west-1"})
    #[staticmethod]
    #[pyo3(signature = (source, storage_options=None, *, bidirectional=true))]
    fn open_remote<'py>(
        py: Python<'py>,
        source: &str,
        storage_options: Option<&Bound<'_, PyDict>>,
        bidirectional: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let opts = parse_storage_options(storage_options)?;
        let scan_opts = scan_opts_for(bidirectional);
        let source = source.to_string();
        asyncio_bridge::future_into_py(py, async move {
            let file = TensogramFile::open_remote_async(&source, &opts, scan_opts).await?;
            let is_remote = file.is_remote();
            let source_str = file.source();
            let wrapped = PyAsyncTensogramFile {
                file: Arc::new(file),
                cached_source: source_str,
                cached_is_remote: is_remote,
                cached_message_count: Arc::new(std::sync::OnceLock::new()),
            };
            Ok(asyncio_bridge::later(move |py| {
                Ok(wrapped.into_pyobject(py)?.into_any().unbind())
            }))
        })
    }

    // ── Async decode methods ─────────────────────────────────────────────

    /// Decode message at *index* asynchronously.
    ///
    /// Returns ``Message(metadata, objects)`` — identical to the sync
    /// :meth:`TensogramFile.decode_message`, which takes the same options in
    /// another order: pass them by name.
    #[pyo3(signature = (index, native_byte_order=true, threads=0, verify_hash=false, parallel_threshold_bytes=None, restore_non_finite=true))]
    #[allow(clippy::too_many_arguments)]
    fn decode_message<'py>(
        &self,
        py: Python<'py>,
        index: usize,
        native_byte_order: bool,
        threads: u32,
        verify_hash: bool,
        parallel_threshold_bytes: Option<usize>,
        restore_non_finite: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let file = Arc::clone(&self.file);
        let options = DecodeOptions {
            native_byte_order,
            threads,
            parallel_threshold_bytes,
            restore_non_finite,
            verify_hash,
            ..Default::default()
        };

        asyncio_bridge::future_into_py(py, async move {
            let msg = file.read_message_async(index).await?;
            let (global_meta, data_objects, hashes) =
                decode_with_hashes_blocking(msg, options).await?;
            Ok(asyncio_bridge::later(move |py| {
                let result_list = data_objects_to_python(py, &data_objects, &hashes)?;
                let msg = pack_message(py, PyMetadata { inner: global_meta }, result_list)?;
                Ok(msg)
            }))
        })
    }

    /// Decode only metadata for message *msg_index* asynchronously.
    fn file_decode_metadata<'py>(
        &self,
        py: Python<'py>,
        msg_index: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        let file = Arc::clone(&self.file);

        asyncio_bridge::future_into_py(py, async move {
            let meta = file.decode_metadata_async(msg_index).await?;
            Ok(asyncio_bridge::later(move |py| {
                Ok(PyMetadata { inner: meta }
                    .into_pyobject(py)?
                    .into_any()
                    .unbind())
            }))
        })
    }

    /// Decode metadata and descriptors for message *msg_index* asynchronously.
    fn file_decode_descriptors<'py>(
        &self,
        py: Python<'py>,
        msg_index: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        let file = Arc::clone(&self.file);

        asyncio_bridge::future_into_py(py, async move {
            let (meta, descriptors) = file.decode_descriptors_with_hashes_async(msg_index).await?;
            Ok(asyncio_bridge::later(move |py| {
                let desc_list: Vec<Py<PyAny>> = descriptors
                    .iter()
                    .map(|(d, hash)| {
                        Ok(PyDataObjectDescriptor {
                            inner: d.clone(),
                            hash: *hash,
                        }
                        .into_pyobject(py)?
                        .into_any()
                        .unbind())
                    })
                    .collect::<PyResult<_>>()?;
                let result = PyDict::new(py);
                result.set_item("metadata", PyMetadata { inner: meta }.into_pyobject(py)?)?;
                result.set_item("descriptors", PyList::new(py, desc_list)?)?;
                Ok(result.into_any().unbind())
            }))
        })
    }

    /// Decode a single data object asynchronously.
    ///
    /// Returns ``dict(metadata=Metadata, descriptor=DataObjectDescriptor, data=ndarray)``.
    #[pyo3(signature = (msg_index, obj_index, native_byte_order=true, threads=0, verify_hash=false, parallel_threshold_bytes=None, restore_non_finite=true))]
    #[allow(clippy::too_many_arguments)]
    fn file_decode_object<'py>(
        &self,
        py: Python<'py>,
        msg_index: usize,
        obj_index: usize,
        native_byte_order: bool,
        threads: u32,
        verify_hash: bool,
        parallel_threshold_bytes: Option<usize>,
        restore_non_finite: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let file = Arc::clone(&self.file);
        let options = DecodeOptions {
            native_byte_order,
            threads,
            parallel_threshold_bytes,
            verify_hash,
            restore_non_finite,
            ..Default::default()
        };

        asyncio_bridge::future_into_py(py, async move {
            let (meta, desc, data, hash) = file
                .decode_object_with_hash_async(msg_index, obj_index, &options)
                .await?;
            Ok(asyncio_bridge::later(move |py| {
                let arr = bytes_to_numpy(py, &desc, &data)?;
                let py_desc = PyDataObjectDescriptor { inner: desc, hash }
                    .into_pyobject(py)?
                    .into_any()
                    .unbind();
                let result = PyDict::new(py);
                result.set_item("metadata", PyMetadata { inner: meta }.into_pyobject(py)?)?;
                result.set_item("descriptor", py_desc)?;
                result.set_item("data", arr)?;
                Ok(result.into_any().unbind())
            }))
        })
    }

    // ── Async read ───────────────────────────────────────────────────────

    /// Raw wire-format bytes for the message at *index* (async).
    fn read_message<'py>(&self, py: Python<'py>, index: usize) -> PyResult<Bound<'py, PyAny>> {
        let file = Arc::clone(&self.file);
        asyncio_bridge::future_into_py(py, async move {
            let bytes = file.read_message_async(index).await?;
            Ok(asyncio_bridge::later(move |py| {
                Ok(PyBytes::new(py, &bytes).into_any().unbind())
            }))
        })
    }

    // ── Sync utility methods (no I/O, cached fields) ─────────────────────

    /// Number of messages in the file (async, lazy scan on first call).
    fn message_count<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        if let Some(&count) = self.cached_message_count.get() {
            return asyncio_bridge::future_into_py(py, async move { Ok(count) });
        }
        let file = Arc::clone(&self.file);
        let cache = Arc::clone(&self.cached_message_count);
        asyncio_bridge::future_into_py(py, async move {
            let count = file.message_count_async().await?;
            let _ = cache.set(count);
            Ok(count)
        })
    }

    /// Whether this file was opened from a remote URL.
    fn is_remote(&self) -> bool {
        self.cached_is_remote
    }

    /// The source path or URL this file was opened from.
    fn source(&self) -> &str {
        &self.cached_source
    }

    /// Batch-prefetch layouts for the given message indices. No-op for local files.
    fn prefetch_layouts<'py>(
        &self,
        py: Python<'py>,
        msg_indices: Vec<usize>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let file = Arc::clone(&self.file);
        asyncio_bridge::future_into_py(py, async move {
            file.prefetch_layouts_async(&msg_indices).await?;
            Ok(())
        })
    }

    // ── file_decode_range (native async for remote, spawn_blocking for local) ─

    #[pyo3(signature = (msg_index, obj_index, ranges, join=false, native_byte_order=true, threads=0, parallel_threshold_bytes=None, restore_non_finite=true, verify_hash=false))]
    #[allow(clippy::too_many_arguments)]
    fn file_decode_range<'py>(
        &self,
        py: Python<'py>,
        msg_index: usize,
        obj_index: usize,
        ranges: Vec<(u64, u64)>,
        join: bool,
        native_byte_order: bool,
        threads: u32,
        parallel_threshold_bytes: Option<usize>,
        restore_non_finite: bool,
        verify_hash: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let file = Arc::clone(&self.file);
        let options = DecodeOptions {
            native_byte_order,
            threads,
            parallel_threshold_bytes,
            restore_non_finite,
            verify_hash,
            ..Default::default()
        };
        let ranges_for_result = ranges.clone();

        asyncio_bridge::future_into_py(py, async move {
            let (desc, parts) = file
                .decode_range_async(msg_index, obj_index, &ranges, &options)
                .await?;
            let dtype = desc.dtype;
            Ok(asyncio_bridge::later(move |py| {
                build_range_result(py, dtype, parts, &ranges_for_result, join)
            }))
        })
    }

    /// Batch-decode full objects across multiple messages. Remote only.
    #[pyo3(signature = (msg_indices, obj_index, native_byte_order=true, threads=0, verify_hash=false, parallel_threshold_bytes=None, restore_non_finite=true))]
    #[allow(clippy::too_many_arguments)]
    fn file_decode_object_batch<'py>(
        &self,
        py: Python<'py>,
        msg_indices: Vec<usize>,
        obj_index: usize,
        native_byte_order: bool,
        threads: u32,
        verify_hash: bool,
        parallel_threshold_bytes: Option<usize>,
        restore_non_finite: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let file = Arc::clone(&self.file);
        let options = DecodeOptions {
            native_byte_order,
            threads,
            parallel_threshold_bytes,
            verify_hash,
            restore_non_finite,
            ..Default::default()
        };

        asyncio_bridge::future_into_py(py, async move {
            let batch = file
                .decode_object_batch_with_hashes_async(&msg_indices, obj_index, &options)
                .await?;

            Ok(asyncio_bridge::later(move |py| {
                let py_results: Vec<PyObject> = batch
                    .into_iter()
                    .map(|(meta, desc, data, hash)| {
                        let arr = bytes_to_numpy(py, &desc, &data)?;
                        let py_desc = PyDataObjectDescriptor { inner: desc, hash }
                            .into_pyobject(py)?
                            .into_any()
                            .unbind();
                        let result = PyDict::new(py);
                        result
                            .set_item("metadata", PyMetadata { inner: meta }.into_pyobject(py)?)?;
                        result.set_item("descriptor", py_desc)?;
                        result.set_item("data", arr)?;
                        Ok(result.into_any().unbind())
                    })
                    .collect::<PyResult<_>>()?;
                Ok(PyList::new(py, py_results)?.into_any().unbind())
            }))
        })
    }

    /// Batch-decode sub-array ranges across multiple messages via batched HTTP. Remote only. Call ``prefetch_layouts`` first to avoid per-message discovery overhead.
    #[pyo3(signature = (msg_indices, obj_index, ranges, join=false, native_byte_order=true, threads=0, parallel_threshold_bytes=None, restore_non_finite=true, verify_hash=false))]
    #[allow(clippy::too_many_arguments)]
    fn file_decode_range_batch<'py>(
        &self,
        py: Python<'py>,
        msg_indices: Vec<usize>,
        obj_index: usize,
        ranges: Vec<(u64, u64)>,
        join: bool,
        native_byte_order: bool,
        threads: u32,
        parallel_threshold_bytes: Option<usize>,
        restore_non_finite: bool,
        verify_hash: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let file = Arc::clone(&self.file);
        let options = DecodeOptions {
            native_byte_order,
            threads,
            parallel_threshold_bytes,
            restore_non_finite,
            verify_hash,
            ..Default::default()
        };
        let ranges_for_result = ranges.clone();

        asyncio_bridge::future_into_py(py, async move {
            let batch = file
                .decode_range_batch_async(&msg_indices, obj_index, &ranges, &options)
                .await?;

            Ok(asyncio_bridge::later(move |py| {
                let py_results: Vec<PyObject> = batch
                    .into_iter()
                    .map(|(desc, parts)| {
                        build_range_result(py, desc.dtype, parts, &ranges_for_result, join)
                    })
                    .collect::<PyResult<_>>()?;
                Ok(PyList::new(py, py_results)?.into_any().unbind())
            }))
        })
    }

    /// All raw message bytes as a list of ``bytes`` objects (async).
    fn messages<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let file = Arc::clone(&self.file);
        let cache = Arc::clone(&self.cached_message_count);
        asyncio_bridge::future_into_py(py, async move {
            let count = file.message_count_async().await?;
            let _ = cache.set(count);
            let mut raw_msgs = Vec::with_capacity(count);
            for i in 0..count {
                let bytes = file.read_message_async(i).await?;
                raw_msgs.push(bytes);
            }
            Ok(asyncio_bridge::later(move |py| {
                let items: Vec<PyObject> = raw_msgs
                    .iter()
                    .map(|m| PyBytes::new(py, m).into_any().unbind())
                    .collect();
                Ok(PyList::new(py, items)?.into_any().unbind())
            }))
        })
    }

    // ── Async context manager ────────────────────────────────────────────

    fn __aenter__<'py>(slf: Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let obj = slf.unbind();
        asyncio_bridge::future_into_py(py, async move { Ok(obj) })
    }

    #[pyo3(signature = (_exc_type=None, _exc_val=None, _exc_tb=None))]
    fn __aexit__<'py>(
        &self,
        py: Python<'py>,
        _exc_type: Option<&Bound<'_, pyo3::PyAny>>,
        _exc_val: Option<&Bound<'_, pyo3::PyAny>>,
        _exc_tb: Option<&Bound<'_, pyo3::PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        asyncio_bridge::future_into_py(py, async move { Ok(false) })
    }

    // ── __len__ (cached after first access via OnceLock) ───────────────

    fn __len__(&self) -> PyResult<usize> {
        if let Some(&count) = self.cached_message_count.get() {
            return Ok(count);
        }
        Err(PyRuntimeError::new_err(
            "message count not yet known; call 'await f.message_count()' first",
        ))
    }

    // ── Async iteration ──────────────────────────────────────────────────

    fn __aiter__(&self, _py: Python<'_>) -> PyResult<PyAsyncTensogramFileIter> {
        let count = self.__len__()?;
        Ok(PyAsyncTensogramFileIter {
            file: Arc::clone(&self.file),
            index: std::sync::atomic::AtomicUsize::new(0),
            count,
        })
    }

    fn __repr__(&self) -> String {
        format!("AsyncTensogramFile(source='{}')", self.cached_source)
    }
}

#[cfg(feature = "async")]
#[pyclass(name = "AsyncTensogramFileIter")]
struct PyAsyncTensogramFileIter {
    file: Arc<TensogramFile>,
    index: std::sync::atomic::AtomicUsize,
    count: usize,
}

#[cfg(feature = "async")]
#[pymethods]
impl PyAsyncTensogramFileIter {
    fn __aiter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __anext__<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let idx = self
            .index
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if idx >= self.count {
            return Ok(None);
        }
        let file = Arc::clone(&self.file);
        let options = DecodeOptions::default();
        Ok(Some(asyncio_bridge::future_into_py(py, async move {
            let msg = file.read_message_async(idx).await?;
            let (meta, objects, hashes) = decode_with_hashes_blocking(msg, options).await?;
            Ok(asyncio_bridge::later(move |py| {
                let result_list = data_objects_to_python(py, &objects, &hashes)?;
                pack_message(py, PyMetadata { inner: meta }, result_list)
            }))
        })?))
    }

    fn __len__(&self) -> usize {
        let current = self.index.load(std::sync::atomic::Ordering::Relaxed);
        self.count.saturating_sub(current)
    }

    fn __repr__(&self) -> String {
        let current = self.index.load(std::sync::atomic::Ordering::Relaxed);
        let remaining = self.count.saturating_sub(current);
        format!("AsyncTensogramFileIter(position={current}, remaining={remaining})")
    }
}

// ---------------------------------------------------------------------------
// PyAsyncStreamingEncoder — async wrapper around AsyncStreamingEncoder
// ---------------------------------------------------------------------------

/// `Option` so `finish`/`finish_backfilled` can move the encoder out
/// (they consume `self` in the core); `tokio::sync::Mutex` so the guard
/// can be held across `.await`, matching the C FFI wrapper.  The sink is
/// an in-memory `std::io::Cursor<Vec<u8>>` (tokio implements AsyncWrite +
/// AsyncSeek for it) so `finish` can return the wire bytes like the sync
/// `StreamingEncoder`.
#[cfg(feature = "async")]
type AsyncStreamingEncoderCell =
    Arc<tokio::sync::Mutex<Option<AsyncStreamingEncoder<std::io::Cursor<Vec<u8>>>>>>;

/// Asynchronous, frame-at-a-time streaming encoder for Python ``asyncio``.
///
/// The async sibling of :class:`StreamingEncoder` (and the read-side
/// :class:`AsyncTensogramFile`).  It wraps the Rust
/// ``AsyncStreamingEncoder`` over an in-memory buffer, so every method
/// returns a coroutine and :meth:`finish` yields the complete
/// wire-format ``bytes`` — byte-identical to what the synchronous
/// :class:`StreamingEncoder` would produce for the same sequence of
/// writes.
///
/// Construct it with the async :meth:`create` factory (the preamble and
/// header frame are written before the coroutine resolves), then
/// ``await`` each write::
///
///     enc = await tensogram.AsyncStreamingEncoder.create({"base": [{}]})
///     await enc.write_object(
///         {"type": "ntensor", "shape": [4], "dtype": "float32"},
///         np.ones(4, dtype=np.float32),
///     )
///     msg = await enc.finish()              # streaming-mode (total_length=0)
///     # or
///     msg = await enc.finish_backfilled()   # full backward locatability
///
/// The encoder is **single-task-owned**: it serialises concurrent calls
/// behind an async mutex (the underlying ``AsyncWrite`` is inherently
/// serial), so drive it from one task at a time.
///
/// **Cancellation.**  Cancelling an ``await`` stops the wait, not
/// necessarily the operation: a write that waits for the encoder may still
/// complete after Python has cancelled it.  The encoder stays usable and the
/// message never holds part of an object, but whether a cancelled write is in
/// it is unknown.  If the exact content matters, discard the encoder and its
/// output.  After a cancelled ``finish()``, call it again: it returns the
/// message, or raises ``RuntimeError`` if it had already run.
#[cfg(feature = "async")]
#[pyclass(name = "AsyncStreamingEncoder")]
struct PyAsyncStreamingEncoder {
    inner: AsyncStreamingEncoderCell,
    /// What `write_object` does with the masked values of an array.
    allow_nan: bool,
}

#[cfg(feature = "async")]
#[pymethods]
impl PyAsyncStreamingEncoder {
    /// Begin a new streaming message (async factory).
    ///
    /// Writes the preamble + header metadata frame to the in-memory sink
    /// before the returned coroutine resolves.  Accepts the same kwargs
    /// as :class:`StreamingEncoder`, including ``aggregate_hash`` and
    /// ``compression_backend``.  ``aggregate_hash="header"`` /
    /// ``"both"`` are rejected in streaming mode (the header is written
    /// before any data object).
    ///
    /// Returns a coroutine; use ``await``::
    ///
    ///     enc = await AsyncStreamingEncoder.create({"base": [{}]})
    #[staticmethod]
    #[pyo3(
        signature = (
            global_meta_dict,
            hash=Some("xxh3"),
            threads=0,
            allow_nan=false,
            allow_inf=false,
            nan_mask_method=None,
            pos_inf_mask_method=None,
            neg_inf_mask_method=None,
            small_mask_threshold_bytes=None,
            aggregate_hash=None,
            compression_backend=None,
            parallel_threshold_bytes=None,
        )
    )]
    #[allow(clippy::too_many_arguments)]
    fn create<'py>(
        py: Python<'py>,
        global_meta_dict: &Bound<'_, PyDict>,
        hash: Option<&str>,
        threads: u32,
        allow_nan: bool,
        allow_inf: bool,
        nan_mask_method: Option<&str>,
        pos_inf_mask_method: Option<&str>,
        neg_inf_mask_method: Option<&str>,
        small_mask_threshold_bytes: Option<usize>,
        aggregate_hash: Option<&str>,
        compression_backend: Option<&str>,
        parallel_threshold_bytes: Option<usize>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // Convert the caller's metadata + options while the GIL is held,
        // yielding owned `Send + 'static` values to move into the future.
        let global_meta = dict_to_global_metadata(global_meta_dict)?;
        let options = make_encode_options_full(
            hash,
            threads,
            parallel_threshold_bytes,
            allow_nan,
            allow_inf,
            nan_mask_method,
            pos_inf_mask_method,
            neg_inf_mask_method,
            small_mask_threshold_bytes,
            aggregate_hash,
            compression_backend,
        )?;
        asyncio_bridge::future_into_py(py, async move {
            let enc = AsyncStreamingEncoder::new(
                std::io::Cursor::new(Vec::new()),
                &global_meta,
                &options,
            )
            .await?;
            let wrapped = PyAsyncStreamingEncoder {
                inner: Arc::new(tokio::sync::Mutex::new(Some(enc))),
                allow_nan,
            };
            Ok(asyncio_bridge::later(move |py| {
                Ok(wrapped.into_pyobject(py)?.into_any().unbind())
            }))
        })
    }

    /// Encode and write a single data object frame (async).
    ///
    /// Mirrors :meth:`StreamingEncoder.write_object`.
    fn write_object<'py>(
        &self,
        py: Python<'py>,
        descriptor: &Bound<'_, PyDict>,
        data: &Bound<'_, pyo3::PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let desc = dict_to_data_object_descriptor(descriptor)?;
        let bytes = extract_payload(data, &desc, self.allow_nan)?;
        let inner = Arc::clone(&self.inner);
        asyncio_bridge::future_into_py(py, async move {
            let mut guard = inner.lock().await;
            let enc = guard
                .as_mut()
                .ok_or_else(|| PyRuntimeError::new_err("AsyncStreamingEncoder already finished"))?;
            enc.write_object(&desc, &bytes).await?;
            Ok(())
        })
    }

    /// Write a pre-encoded data object frame directly, no pipeline (async).
    ///
    /// Mirrors :meth:`StreamingEncoder.write_object_pre_encoded`.  ``data``
    /// must be a ``bytes``-like object already carrying the encoded payload.
    fn write_object_pre_encoded<'py>(
        &self,
        py: Python<'py>,
        descriptor: &Bound<'_, PyDict>,
        data: &Bound<'_, pyo3::PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let desc = dict_to_data_object_descriptor(descriptor)?;
        let bytes = extract_pre_encoded_item(data, "write_object_pre_encoded")?;
        let inner = Arc::clone(&self.inner);
        asyncio_bridge::future_into_py(py, async move {
            let mut guard = inner.lock().await;
            let enc = guard
                .as_mut()
                .ok_or_else(|| PyRuntimeError::new_err("AsyncStreamingEncoder already finished"))?;
            enc.write_object_pre_encoded(&desc, &bytes).await?;
            Ok(())
        })
    }

    /// Add metadata to the preceder of the next object (async).
    ///
    /// Mirrors :meth:`StreamingEncoder.write_preceder`: the keys are held,
    /// and the frame goes out with its object.  Must be followed by exactly
    /// one ``write_object`` / ``write_object_pre_encoded``.
    fn write_preceder<'py>(
        &self,
        py: Python<'py>,
        metadata: &Bound<'_, PyDict>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // The entry is merged into `base` at the next object's index.  The
        // index is unknown while another operation holds the encoder.
        let path = || match self.inner.try_lock().ok().as_deref() {
            Some(Some(enc)) => format!("base[{}]", enc.object_count()),
            _ => "preceder".to_string(),
        };
        let map = py_dict_to_btree(metadata.as_any(), &path)?;
        let inner = Arc::clone(&self.inner);
        asyncio_bridge::future_into_py(py, async move {
            let mut guard = inner.lock().await;
            let enc = guard
                .as_mut()
                .ok_or_else(|| PyRuntimeError::new_err("AsyncStreamingEncoder already finished"))?;
            enc.write_preceder(map).await?;
            Ok(())
        })
    }

    /// Add message-level annotations to the footer metadata frame (async).
    ///
    /// Mirror of :meth:`StreamingEncoder.set_footer_metadata`: the keys
    /// override same-named keys of the constructor metadata, repeated calls
    /// accumulate, and ``_reserved_``, ``base``, ``_extra_`` and ``extra``
    /// raise ``ValueError``.
    ///
    /// Await it before you call a finish method.
    fn set_footer_metadata<'py>(
        &self,
        py: Python<'py>,
        extra: &Bound<'_, PyDict>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let map = py_dict_to_btree(extra.as_any(), &|| "_extra_".to_string())?;
        let inner = Arc::clone(&self.inner);
        asyncio_bridge::future_into_py(py, async move {
            let mut guard = inner.lock().await;
            let enc = guard
                .as_mut()
                .ok_or_else(|| PyRuntimeError::new_err("AsyncStreamingEncoder already finished"))?;
            enc.set_footer_metadata(map)?;
            Ok(())
        })
    }

    /// Finalise the stream and return the complete wire-format ``bytes`` (async).
    ///
    /// Streaming mode: ``total_length = 0`` in both the preamble and
    /// postamble (readers forward-scan).  See :meth:`finish_backfilled`
    /// for the backward-locatable alternative.  Subsequent calls raise
    /// ``RuntimeError``.
    fn finish<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let inner = Arc::clone(&self.inner);
        asyncio_bridge::future_into_py(py, async move {
            let mut guard = inner.lock().await;
            let enc = guard
                .take()
                .ok_or_else(|| PyRuntimeError::new_err("AsyncStreamingEncoder already finished"))?;
            let cursor = enc.finish().await?;
            let bytes = cursor.into_inner();
            Ok(asyncio_bridge::later(move |py| {
                Ok(PyBytes::new(py, &bytes).into_any().unbind())
            }))
        })
    }

    /// Finalise the stream, back-filling ``total_length`` in the preamble
    /// and postamble, and return the complete wire-format ``bytes`` (async).
    ///
    /// Equivalent to :meth:`finish` but the produced message satisfies the
    /// backward-locatability invariant (wire-format §7) — readers can O(1)
    /// seek to ``end - 16`` for the mirrored length.  Subsequent calls
    /// raise ``RuntimeError``.
    fn finish_backfilled<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let inner = Arc::clone(&self.inner);
        asyncio_bridge::future_into_py(py, async move {
            let mut guard = inner.lock().await;
            let enc = guard
                .take()
                .ok_or_else(|| PyRuntimeError::new_err("AsyncStreamingEncoder already finished"))?;
            let cursor = enc.finish_with_backfill().await?;
            let bytes = cursor.into_inner();
            Ok(asyncio_bridge::later(move |py| {
                Ok(PyBytes::new(py, &bytes).into_any().unbind())
            }))
        })
    }

    /// Number of data object frames written so far.
    ///
    /// Synchronous (no I/O): a best-effort ``try_lock`` read of the live
    /// counter.  Raises ``RuntimeError`` if a concurrent async operation
    /// currently holds the encoder, or if it has already been finished.
    fn object_count(&self) -> PyResult<usize> {
        let guard = self.inner.try_lock().map_err(|_| {
            PyRuntimeError::new_err(
                "AsyncStreamingEncoder is busy: a concurrent async operation holds the encoder",
            )
        })?;
        let enc = guard
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("AsyncStreamingEncoder already finished"))?;
        Ok(enc.object_count())
    }

    /// Total bytes written to the in-memory buffer so far.
    ///
    /// Synchronous best-effort read; see :meth:`object_count` for the
    /// ``try_lock`` / finished-state semantics.
    fn bytes_written(&self) -> PyResult<u64> {
        let guard = self.inner.try_lock().map_err(|_| {
            PyRuntimeError::new_err(
                "AsyncStreamingEncoder is busy: a concurrent async operation holds the encoder",
            )
        })?;
        let enc = guard
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("AsyncStreamingEncoder already finished"))?;
        Ok(enc.bytes_written())
    }

    fn __repr__(&self) -> String {
        match self.inner.try_lock() {
            Ok(guard) => match guard.as_ref() {
                Some(enc) => format!(
                    "AsyncStreamingEncoder(objects={}, bytes_written={})",
                    enc.object_count(),
                    enc.bytes_written()
                ),
                None => "AsyncStreamingEncoder(finished)".to_string(),
            },
            Err(_) => "AsyncStreamingEncoder(busy)".to_string(),
        }
    }
}

/// Check whether a source string looks like a remote URL.
///
/// Returns ``True`` for sources starting with ``http://``, ``https://``,
/// ``s3://``, ``gs://``, or ``az://``; ``False`` for everything else
/// (local paths, unrecognised schemes).  Used by
/// :class:`TensogramFile` to dispatch between the local-file and
/// remote backends.
///
/// Args:
///     source: The source string to classify.
///
/// Returns:
///     ``True`` if ``source`` has a recognised remote scheme prefix.
///
/// Example::
///
///     >>> tensogram.is_remote_url("s3://bucket/key.tgm")
///     True
///     >>> tensogram.is_remote_url("/local/path.tgm")
///     False
#[pyfunction]
#[pyo3(name = "is_remote_url")]
fn py_is_remote_url(source: &str) -> bool {
    tensogram_lib::is_remote_url(source)
}

// ---------------------------------------------------------------------------
// GRIB / NetCDF conversion wrappers
//
// These wrap `tensogram-grib::convert_grib_file` / `convert_grib_buffer` and
// `tensogram-netcdf::convert_netcdf_file`.  They are *always* compiled into
// the Python module — when the `grib` / `netcdf` cargo feature is off, the
// function raises a `RuntimeError` at call time explaining how to rebuild
// the wheel with support enabled.  This matches the convention established
// by `tensogram.encode()` / `tensogram.decode()` (no feature-gated visibility
// on the Python side).
//
// The official manylinux PyPI wheels do NOT ship with these features enabled
// because libeccodes / libnetcdf are not part of the `manylinux_2_28` base
// image.  Users who need GRIB / NetCDF conversion either:
//   - install the C libraries + rebuild from source
//     (`maturin develop --features grib,netcdf`), or
//   - use the `tensogram` CLI binary which is distributed with these
//     features enabled on the platforms where they are supported.
// ---------------------------------------------------------------------------

/// Short-hand for the three converter-stub branches used when a Cargo
/// feature is off.  Eats the parameters (so clippy does not flag them
/// as unused) and returns the documented `RuntimeError`.
///
/// The macro is unused when BOTH `grib` and `netcdf` are on, which is the
/// common case — silence the warning rather than gate the definition on
/// a complex cfg expression.
#[allow(unused_macros)]
macro_rules! feature_disabled_stub {
    ($msg:expr, $( $arg:ident ),* $(,)?) => {{
        $( let _ = $arg; )*
        Err(PyRuntimeError::new_err($msg))
    }};
}

/// Build a [`tensogram_lib::DataPipeline`] from the shared pipeline
/// arguments (`encoding`, `bits`, `filter`, `compression`,
/// `compression_level`) exposed by the `convert_grib` and
/// `convert_netcdf` PyO3 wrappers.
///
/// Pure structural construction — all value-level validation (e.g.
/// rejecting an unknown codec name) happens later inside
/// `tensogram_encodings::pipeline::apply_pipeline`.  This helper only
/// converts the caller's `&str` arguments into the owned `String`
/// fields that `DataPipeline` stores.
///
/// Only compiled when at least one of the GRIB / NetCDF converters is
/// enabled; without those features the public `convert_grib` /
/// `convert_netcdf` entry points are stubs that never reach this code
/// path.
#[cfg(any(feature = "grib", feature = "netcdf"))]
fn build_data_pipeline(
    encoding: &str,
    bits: Option<u32>,
    filter: &str,
    compression: &str,
    compression_level: Option<i32>,
) -> tensogram_lib::DataPipeline {
    tensogram_lib::DataPipeline {
        encoding: encoding.to_string(),
        bits,
        filter: filter.to_string(),
        compression: compression.to_string(),
        compression_level,
    }
}

/// Build a `tensogram_grib::ConvertOptions` from the PyO3-level arguments,
/// rejecting unknown `grouping` / `hash` strings up front.
#[cfg(feature = "grib")]
#[allow(clippy::too_many_arguments)]
fn build_grib_options(
    grouping: &str,
    preserve_all_keys: bool,
    encoding: &str,
    bits: Option<u32>,
    filter: &str,
    compression: &str,
    compression_level: Option<i32>,
    threads: u32,
    parallel_threshold_bytes: Option<usize>,
    hash: Option<&str>,
    allow_nan: bool,
    allow_inf: bool,
) -> PyResult<tensogram_grib::ConvertOptions> {
    let grouping = match grouping {
        "one_to_one" => tensogram_grib::Grouping::OneToOne,
        "merge_all" => tensogram_grib::Grouping::MergeAll,
        other => {
            return Err(PyValueError::new_err(format!(
                "grouping must be 'one_to_one' or 'merge_all', got {other:?}"
            )));
        }
    };

    Ok(tensogram_grib::ConvertOptions {
        grouping,
        preserve_all_keys,
        pipeline: build_data_pipeline(encoding, bits, filter, compression, compression_level),
        encode_options: EncodeOptions {
            allow_nan,
            allow_inf,
            ..make_encode_options(hash, threads, parallel_threshold_bytes)?
        },
    })
}

/// Build a `tensogram_netcdf::ConvertOptions` from the PyO3-level arguments,
/// rejecting unknown `split_by` / `hash` strings up front.
#[cfg(feature = "netcdf")]
#[allow(clippy::too_many_arguments)]
fn build_netcdf_options(
    split_by: &str,
    cf: bool,
    encoding: &str,
    bits: Option<u32>,
    filter: &str,
    compression: &str,
    compression_level: Option<i32>,
    threads: u32,
    parallel_threshold_bytes: Option<usize>,
    hash: Option<&str>,
    allow_nan: bool,
    allow_inf: bool,
) -> PyResult<tensogram_netcdf::ConvertOptions> {
    let split_by = match split_by {
        "file" => tensogram_netcdf::SplitBy::File,
        "variable" => tensogram_netcdf::SplitBy::Variable,
        "record" => tensogram_netcdf::SplitBy::Record,
        other => {
            return Err(PyValueError::new_err(format!(
                "split_by must be 'file', 'variable' or 'record', got {other:?}"
            )));
        }
    };

    Ok(tensogram_netcdf::ConvertOptions {
        split_by,
        cf,
        pipeline: build_data_pipeline(encoding, bits, filter, compression, compression_level),
        encode_options: EncodeOptions {
            allow_nan,
            allow_inf,
            ..make_encode_options(hash, threads, parallel_threshold_bytes)?
        },
    })
}

/// Map a [`tensogram_grib::GribError`] to the most appropriate Python
/// exception. The routing follows the same convention as the rest of
/// the bindings (see `map_tensogram_error`):
///
/// - [`std::io::ErrorKind::NotFound`] → [`FileNotFoundError`]
///   (subclass of [`OSError`])
/// - Other [`GribError::Io`] variants → [`OSError`]
/// - Caller-input problems ([`GribError::NoMessages`],
///   [`GribError::InvalidData`], [`GribError::Encode`]) → [`ValueError`]
/// - Everything else (ecCodes C-library internal failures) → [`RuntimeError`]
#[cfg(feature = "grib")]
fn grib_error_to_pyerr(e: tensogram_grib::GribError) -> PyErr {
    use tensogram_grib::GribError;
    match &e {
        GribError::Io(io) if io.kind() == std::io::ErrorKind::NotFound => {
            PyFileNotFoundError::new_err(e.to_string())
        }
        GribError::Io(_) => PyIOError::new_err(e.to_string()),
        GribError::NoMessages | GribError::InvalidData(_) | GribError::Encode(_) => {
            PyValueError::new_err(e.to_string())
        }
        GribError::EcCodes(_) => PyRuntimeError::new_err(e.to_string()),
    }
}

/// Map a [`tensogram_netcdf::NetcdfError`] to the most appropriate Python
/// exception. Same routing convention as [`grib_error_to_pyerr`]:
///
/// - [`std::io::ErrorKind::NotFound`] → [`FileNotFoundError`]
/// - Other [`NetcdfError::Io`] variants → [`OSError`]
/// - Caller-input problems → [`ValueError`] (including
///   [`NetcdfError::NoUnlimitedDimension`] which is raised when the
///   caller asks for `split_by="record"` against a file without one)
/// - libnetcdf C-library errors → [`RuntimeError`]
#[cfg(feature = "netcdf")]
fn netcdf_error_to_pyerr(e: tensogram_netcdf::NetcdfError) -> PyErr {
    use tensogram_netcdf::NetcdfError;
    match &e {
        NetcdfError::Io(io) if io.kind() == std::io::ErrorKind::NotFound => {
            PyFileNotFoundError::new_err(e.to_string())
        }
        NetcdfError::Io(_) => PyIOError::new_err(e.to_string()),
        NetcdfError::NoVariables
        | NetcdfError::InvalidData(_)
        | NetcdfError::Encode(_)
        | NetcdfError::UnsupportedType { .. }
        | NetcdfError::NoUnlimitedDimension { .. } => PyValueError::new_err(e.to_string()),
        NetcdfError::Netcdf(_) => PyRuntimeError::new_err(e.to_string()),
    }
}

/// Wrap a list of Tensogram wire-format messages into a Python
/// `list[bytes]` for return from the `convert_grib` / `convert_netcdf`
/// PyO3 wrappers.
#[cfg(any(feature = "grib", feature = "netcdf"))]
fn messages_to_pybytes_list(py: Python<'_>, messages: Vec<Vec<u8>>) -> PyResult<PyObject> {
    let items: Vec<Bound<'_, PyBytes>> =
        messages.into_iter().map(|m| PyBytes::new(py, &m)).collect();
    Ok(PyList::new(py, items)?.into_any().unbind())
}

/// Convert a GRIB file to Tensogram wire-format messages.
///
/// Returns a list of `bytes`, one per produced Tensogram message.
/// Concatenate them (`b"".join(result)`) to get a complete multi-message
/// file, or write them sequentially to an open file handle.
///
/// # Python exceptions raised
/// - [`FileNotFoundError`] — `path` does not exist.
/// - [`OSError`] — other I/O failure (permission denied, etc.).
/// - [`ValueError`] — unknown `grouping` / `hash`; unknown codec name or
///   bit width in the pipeline; the buffer contained zero GRIB messages;
///   any other caller-input problem.
/// - [`RuntimeError`] — the `grib` Cargo feature is disabled, or an
///   ecCodes C-library internal error bubbled up.
///
/// # Arguments
/// - `path`: filesystem path to the GRIB file.
/// - `grouping`: `"merge_all"` (default — one Tensogram message per file
///   with N data objects) or `"one_to_one"` (one Tensogram message per
///   GRIB message).
/// - `preserve_all_keys`: when `True`, lift every ecCodes namespace key
///   into `base[i]["grib"]`.  Default `False` (MARS keys only).
/// - `encoding`: `"none"` (default) or `"simple_packing"`.
/// - `bits`: bits-per-value for `simple_packing` (1..=64). Defaults to
///   16 when `encoding="simple_packing"` and `bits=None`; ignored for
///   `encoding="none"`. With `simple_packing`, values above 64 raise
///   `ValueError`. With `compression="szip"`, at most 32; other counts than
///   8, 16, 24 and 32 are stored as encoding `"simple_packing_aligned"`,
///   which releases up to 0.24.0 cannot read.
/// - `filter`: `"none"` (default) or `"shuffle"`.
/// - `compression`: `"none"` (default), `"zstd"`, `"lz4"`, `"blosc2"`,
///   `"szip"`.
/// - `compression_level`: codec-specific integer (e.g. zstd 1..=22).
///   Defaults to the codec's own default when `None`.
/// - `threads`: parallelism budget. `0` uses the default behaviour and may
///   be overridden by `TENSOGRAM_THREADS=N`; use `1` to force
///   single-threaded execution.
/// - `parallel_threshold_bytes`: payload size from which the thread budget is
///   used (`None` = 64 KiB, `0` = always).
/// - `hash`: `"xxh3"` (default) or `None` to skip hashing.
/// - `allow_nan`: when `True`, NaN positions are stored in a mask that
///   `decode` restores (the CLI's `--allow-nan`).  Default `False`: NaN
///   raises `ValueError`.
/// - `allow_inf`: the same for ±Inf (the CLI's `--allow-inf`).
///
/// GRIB data is float64.  With `encoding="simple_packing"` a field with NaN
/// or ±Inf raises `ValueError` whatever the two flags say, because the
/// packing parameters are computed from the values as they are.
#[pyfunction]
#[pyo3(name = "convert_grib", signature = (
    path,
    *,
    grouping = "merge_all",
    preserve_all_keys = false,
    encoding = "none",
    bits = None,
    filter = "none",
    compression = "none",
    compression_level = None,
    threads = 0,
    hash = Some("xxh3"),
    parallel_threshold_bytes=None,
    allow_nan = false,
    allow_inf = false,
))]
#[allow(clippy::too_many_arguments)]
fn py_convert_grib(
    py: Python<'_>,
    path: &str,
    grouping: &str,
    preserve_all_keys: bool,
    encoding: &str,
    bits: Option<u32>,
    filter: &str,
    compression: &str,
    compression_level: Option<i32>,
    threads: u32,
    hash: Option<&str>,
    parallel_threshold_bytes: Option<usize>,
    allow_nan: bool,
    allow_inf: bool,
) -> PyResult<PyObject> {
    #[cfg(feature = "grib")]
    {
        let options = build_grib_options(
            grouping,
            preserve_all_keys,
            encoding,
            bits,
            filter,
            compression,
            compression_level,
            threads,
            parallel_threshold_bytes,
            hash,
            allow_nan,
            allow_inf,
        )?;
        let path_buf = std::path::PathBuf::from(path);

        // Pre-check path existence so callers receive a standard Python
        // FileNotFoundError rather than whatever ecCodes happens to
        // surface on a missing path (typically CodesError::LibcNonZero,
        // which would otherwise map to RuntimeError).
        if !path_buf.exists() {
            return Err(PyFileNotFoundError::new_err(format!(
                "no such file: {path}"
            )));
        }

        let messages = py
            .detach(|| tensogram_grib::convert_grib_file(&path_buf, &options))
            .map_err(grib_error_to_pyerr)?;
        messages_to_pybytes_list(py, messages)
    }
    #[cfg(not(feature = "grib"))]
    feature_disabled_stub!(
        "tensogram was built without GRIB support. Install libeccodes \
         (`brew install eccodes` or `apt install libeccodes-dev`) and \
         rebuild the Python bindings with `maturin develop --features grib`.",
        py,
        path,
        grouping,
        preserve_all_keys,
        encoding,
        bits,
        filter,
        compression,
        compression_level,
        threads,
        parallel_threshold_bytes,
        hash,
        allow_nan,
        allow_inf,
    )
}

/// Convert a GRIB byte buffer to Tensogram wire-format messages.
///
/// In-memory equivalent of [`convert_grib`].  Accepts any Python
/// bytes-like object (`bytes`, `bytearray`, memoryview, `numpy.uint8[:]`)
/// and releases the GIL during the conversion itself.  Accepts the
/// same keyword arguments as [`convert_grib`], `allow_nan` and `allow_inf`
/// included, with the same behaviour.
///
/// # Python exceptions raised
/// - [`ValueError`] — `buffer` is not a bytes-like object; the buffer
///   contained zero GRIB messages; or any other caller-input problem
///   (same taxonomy as [`convert_grib`]).
/// - [`RuntimeError`] — the `grib` Cargo feature is disabled, or an
///   ecCodes C-library internal error bubbled up.
///
/// Useful when:
/// - you already have GRIB bytes in memory (e.g. from a byte-range
///   HTTP fetch), and
/// - you do not want to stage the bytes through the filesystem.
#[pyfunction]
#[pyo3(name = "convert_grib_buffer", signature = (
    buffer,
    *,
    grouping = "merge_all",
    preserve_all_keys = false,
    encoding = "none",
    bits = None,
    filter = "none",
    compression = "none",
    compression_level = None,
    threads = 0,
    hash = Some("xxh3"),
    parallel_threshold_bytes=None,
    allow_nan = false,
    allow_inf = false,
))]
#[allow(clippy::too_many_arguments)]
fn py_convert_grib_buffer(
    py: Python<'_>,
    buffer: &Bound<'_, PyAny>,
    grouping: &str,
    preserve_all_keys: bool,
    encoding: &str,
    bits: Option<u32>,
    filter: &str,
    compression: &str,
    compression_level: Option<i32>,
    threads: u32,
    hash: Option<&str>,
    parallel_threshold_bytes: Option<usize>,
    allow_nan: bool,
    allow_inf: bool,
) -> PyResult<PyObject> {
    #[cfg(feature = "grib")]
    {
        // Accept any Python bytes-like object. PyO3's `extract::<Vec<u8>>`
        // goes through the buffer protocol, so `bytes`, `bytearray`,
        // `memoryview`, and numpy `uint8` arrays all work. We need an owned
        // `Vec<u8>` because ecCodes' `new_from_memory` takes ownership
        // (it hands the buffer to `fmemopen(3)`).
        let owned: Vec<u8> = buffer.extract().map_err(|_| {
            PyValueError::new_err(
                "convert_grib_buffer expects a bytes-like object \
                 (bytes, bytearray, memoryview, numpy.uint8[:])",
            )
        })?;

        let options = build_grib_options(
            grouping,
            preserve_all_keys,
            encoding,
            bits,
            filter,
            compression,
            compression_level,
            threads,
            parallel_threshold_bytes,
            hash,
            allow_nan,
            allow_inf,
        )?;

        let messages = py
            .detach(|| tensogram_grib::convert_grib_buffer(owned, &options))
            .map_err(grib_error_to_pyerr)?;
        messages_to_pybytes_list(py, messages)
    }
    #[cfg(not(feature = "grib"))]
    feature_disabled_stub!(
        "tensogram was built without GRIB support. Install libeccodes \
         (`brew install eccodes` or `apt install libeccodes-dev`) and \
         rebuild the Python bindings with `maturin develop --features grib`.",
        py,
        buffer,
        grouping,
        preserve_all_keys,
        encoding,
        bits,
        filter,
        compression,
        compression_level,
        threads,
        parallel_threshold_bytes,
        hash,
        allow_nan,
        allow_inf,
    )
}

/// Convert a NetCDF file to Tensogram wire-format messages.
///
/// Returns a list of `bytes`, one per produced Tensogram message.
///
/// # Python exceptions raised
/// - [`FileNotFoundError`] — `path` does not exist.
/// - [`OSError`] — other I/O failure.
/// - [`ValueError`] — unknown `split_by` / `hash`; unknown codec name or
///   bit width; the file contains no variables; `split_by="record"` was
///   requested on a file without an unlimited dimension; any other
///   caller-input problem.
/// - [`RuntimeError`] — the `netcdf` Cargo feature is disabled, or a
///   libnetcdf C-library internal error bubbled up.
///
/// # Arguments
/// - `path`: filesystem path to the NetCDF file (`.nc`, NetCDF-3 classic
///   or NetCDF-4/HDF5).
/// - `split_by`: `"file"` (default — one Tensogram message with N
///   variables), `"variable"` (one message per variable), or `"record"`
///   (one message per unlimited-dimension record).
/// - `cf`: when `True`, lift the 16 allow-listed CF attributes into
///   `base[i]["cf"]`.
/// - `encoding`: `"none"` (default) or `"simple_packing"`.
/// - `bits`: bits-per-value for `simple_packing` (1..=64). Defaults to
///   16 when `encoding="simple_packing"` and `bits=None`. See
///   [`convert_grib`] for the full behaviour.
/// - `filter` / `compression` / `compression_level`: see [`convert_grib`].
/// - `threads`: parallelism budget. `0` uses the default behaviour and may
///   be overridden by `TENSOGRAM_THREADS=N`; use `1` to force
///   single-threaded execution.
/// - `parallel_threshold_bytes`: see [`convert_grib`].
/// - `hash`: `"xxh3"` (default) or `None` to skip hashing.
///
/// - `allow_nan`: accepted for symmetry with [`convert_grib`]; it changes
///   nothing, because NaN is always accepted: NetCDF marks missing values
///   with it, so its positions are stored in a mask that `decode` restores.
/// - `allow_inf`: when `True`, ±Inf positions are masked too (the CLI's
///   `--allow-inf`).  Default `False`: ±Inf raises `ValueError`.
///
/// # `simple_packing`
///
/// `float32` and `float64` data variables are packed; a `float32` variable
/// decodes to `float32`.  Coordinate variables are never packed.  A data
/// variable that cannot be packed (an integer variable, or one with missing
/// values, NaN or an accepted ±Inf) is stored without `simple_packing`, with a
/// warning on standard error, and the conversion goes on.
#[pyfunction]
#[pyo3(name = "convert_netcdf", signature = (
    path,
    *,
    split_by = "file",
    cf = false,
    encoding = "none",
    bits = None,
    filter = "none",
    compression = "none",
    compression_level = None,
    threads = 0,
    hash = Some("xxh3"),
    parallel_threshold_bytes=None,
    allow_nan = false,
    allow_inf = false,
))]
#[allow(clippy::too_many_arguments)]
fn py_convert_netcdf(
    py: Python<'_>,
    path: &str,
    split_by: &str,
    cf: bool,
    encoding: &str,
    bits: Option<u32>,
    filter: &str,
    compression: &str,
    compression_level: Option<i32>,
    threads: u32,
    hash: Option<&str>,
    parallel_threshold_bytes: Option<usize>,
    allow_nan: bool,
    allow_inf: bool,
) -> PyResult<PyObject> {
    #[cfg(feature = "netcdf")]
    {
        let options = build_netcdf_options(
            split_by,
            cf,
            encoding,
            bits,
            filter,
            compression,
            compression_level,
            threads,
            parallel_threshold_bytes,
            hash,
            allow_nan,
            allow_inf,
        )?;
        let path_buf = std::path::PathBuf::from(path);

        // Pre-check path existence — same reasoning as `py_convert_grib`.
        if !path_buf.exists() {
            return Err(PyFileNotFoundError::new_err(format!(
                "no such file: {path}"
            )));
        }

        let messages = py
            .detach(|| tensogram_netcdf::convert_netcdf_file(&path_buf, &options))
            .map_err(netcdf_error_to_pyerr)?;
        messages_to_pybytes_list(py, messages)
    }
    #[cfg(not(feature = "netcdf"))]
    feature_disabled_stub!(
        "tensogram was built without NetCDF support. Install libnetcdf \
         (`brew install netcdf` or `apt install libnetcdf-dev`) and \
         rebuild the Python bindings with `maturin develop --features netcdf`.",
        py,
        path,
        split_by,
        cf,
        encoding,
        bits,
        filter,
        compression,
        compression_level,
        threads,
        parallel_threshold_bytes,
        hash,
        allow_nan,
        allow_inf,
    )
}

/// Reconstruct GRIB bytes from Tensogram messages (reverse of [`convert_grib`]).
///
/// `messages` is a list of `bytes`, one Tensogram message each — typically the
/// value returned by [`convert_grib`].  Each message is reconstructed and the
/// resulting GRIB messages are concatenated into a single `bytes` object, i.e. a
/// complete (possibly multi-message) GRIB file ready to write to disk.
///
/// # Python exceptions raised
/// - [`ValueError`] — a message is not a decodable Tensogram message, an object
///   is not `float64`, or it lacks the `grib_repro` key-set (i.e. was not
///   produced by [`convert_grib`]).
/// - [`RuntimeError`] — the `grib` Cargo feature is disabled, or ecCodes failed
///   to encode.
///
/// # Arguments
/// - `messages`: list of Tensogram wire-format messages (`list[bytes]`).
#[pyfunction]
#[pyo3(name = "to_grib", signature = (messages))]
fn py_to_grib(py: Python<'_>, messages: Vec<Vec<u8>>) -> PyResult<PyObject> {
    #[cfg(feature = "grib")]
    {
        let grib = py
            .detach(|| -> Result<Vec<u8>, tensogram_grib::GribError> {
                let mut out = Vec::new();
                for msg in &messages {
                    out.extend_from_slice(&tensogram_grib::to_grib(msg)?);
                }
                Ok(out)
            })
            .map_err(grib_error_to_pyerr)?;
        Ok(PyBytes::new(py, &grib).into_any().unbind())
    }
    #[cfg(not(feature = "grib"))]
    feature_disabled_stub!(
        "tensogram was built without GRIB support. Install libeccodes \
         (`brew install eccodes` or `apt install libeccodes-dev`) and \
         rebuild the Python bindings with `maturin develop --features grib`.",
        py,
        messages,
    )
}

/// Reconstruct a NetCDF file from Tensogram messages (reverse of
/// [`convert_netcdf`]).
///
/// Every message in `messages` is reassembled into the single file at `path`: a
/// file-split conversion is one message, and a variable-split conversion is one
/// message per variable.  The write is **atomic** (a temporary file is renamed
/// into place only on full success), so a failure never leaves a partial file
/// and never clobbers an existing `path`.
///
/// # Python exceptions raised
/// - [`ValueError`] — `messages` is empty, a message is not decodable,
///   dimensions conflict across messages, or a message lacks the structural
///   metadata written by [`convert_netcdf`].
/// - [`OSError`] — the output could not be renamed into place.
/// - [`RuntimeError`] — the `netcdf` Cargo feature is disabled, or a libnetcdf
///   internal error bubbled up.
///
/// # Arguments
/// - `messages`: list of Tensogram wire-format messages (`list[bytes]`).
/// - `path`: destination NetCDF file path.
#[pyfunction]
#[pyo3(name = "to_netcdf", signature = (messages, path))]
fn py_to_netcdf(py: Python<'_>, messages: Vec<Vec<u8>>, path: &str) -> PyResult<()> {
    #[cfg(feature = "netcdf")]
    {
        let out_path = std::path::PathBuf::from(path);
        py.detach(|| {
            let refs: Vec<&[u8]> = messages.iter().map(Vec::as_slice).collect();
            tensogram_netcdf::to_netcdf_messages(&refs, &out_path)
        })
        .map_err(netcdf_error_to_pyerr)?;
        Ok(())
    }
    #[cfg(not(feature = "netcdf"))]
    feature_disabled_stub!(
        "tensogram was built without NetCDF support. Install libnetcdf \
         (`brew install netcdf` or `apt install libnetcdf-dev`) and \
         rebuild the Python bindings with `maturin develop --features netcdf`.",
        py,
        messages,
        path,
    )
}

#[pymodule(gil_used = false)]
fn tensogram(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_is_remote_url, m)?)?;
    m.add_function(wrap_pyfunction!(py_encode, m)?)?;
    m.add_function(wrap_pyfunction!(py_encode_pre_encoded, m)?)?;
    m.add_function(wrap_pyfunction!(py_decode, m)?)?;
    m.add_function(wrap_pyfunction!(py_decode_with_masks, m)?)?;
    m.add_function(wrap_pyfunction!(py_decode_metadata, m)?)?;
    m.add_function(wrap_pyfunction!(py_decode_descriptors, m)?)?;
    m.add_function(wrap_pyfunction!(py_decode_object, m)?)?;
    m.add_function(wrap_pyfunction!(py_decode_range, m)?)?;
    m.add_function(wrap_pyfunction!(py_decode_range_from_payload, m)?)?;
    m.add_function(wrap_pyfunction!(py_scan, m)?)?;
    m.add_function(wrap_pyfunction!(py_scan_with_options, m)?)?;
    m.add_function(wrap_pyfunction!(py_scan_file, m)?)?;
    m.add_function(wrap_pyfunction!(py_scan_file_with_options, m)?)?;
    m.add_function(wrap_pyfunction!(py_objects, m)?)?;
    m.add_function(wrap_pyfunction!(py_objects_metadata, m)?)?;
    m.add_function(wrap_pyfunction!(py_object_inline_hashes, m)?)?;
    m.add_function(wrap_pyfunction!(py_frames, m)?)?;
    m.add_function(wrap_pyfunction!(py_message_header, m)?)?;
    m.add_function(wrap_pyfunction!(py_compute_common, m)?)?;
    m.add_function(wrap_pyfunction!(py_iter_messages, m)?)?;
    m.add_function(wrap_pyfunction!(py_validate, m)?)?;
    m.add_function(wrap_pyfunction!(py_validate_buffer, m)?)?;
    m.add_function(wrap_pyfunction!(py_validate_file, m)?)?;
    m.add_function(wrap_pyfunction!(py_compute_hash, m)?)?;
    m.add_function(wrap_pyfunction!(compute_packing_params, m)?)?;
    m.add_function(wrap_pyfunction!(py_convert_grib, m)?)?;
    m.add_function(wrap_pyfunction!(py_convert_grib_buffer, m)?)?;
    m.add_function(wrap_pyfunction!(py_convert_netcdf, m)?)?;
    m.add_function(wrap_pyfunction!(py_to_grib, m)?)?;
    m.add_function(wrap_pyfunction!(py_to_netcdf, m)?)?;
    m.add_function(wrap_pyfunction!(py_doctor, m)?)?;
    m.add_class::<PyMetadata>()?;
    m.add_class::<PyDataObjectDescriptor>()?;
    m.add_class::<PyMessageLayout>()?;
    m.add_class::<PyScanOptions>()?;
    m.add_class::<PyTensogramFile>()?;
    m.add_class::<PyFileIter>()?;
    m.add_class::<PyBufferIter>()?;
    m.add_class::<PyObjectIter>()?;
    m.add_class::<PyObjectMetadataIter>()?;
    m.add_class::<PyFrame>()?;
    m.add_class::<PyFrameIter>()?;
    m.add_class::<PyMessageHeader>()?;
    m.add_class::<PyStreamingEncoder>()?;
    #[cfg(feature = "async")]
    m.add_class::<PyAsyncTensogramFile>()?;
    #[cfg(feature = "async")]
    m.add_class::<PyAsyncTensogramFileIter>()?;
    #[cfg(feature = "async")]
    m.add_class::<PyAsyncStreamingEncoder>()?;
    #[cfg(feature = "async")]
    asyncio_bridge::hook_into_exit(m.py())?;

    // Feature-flag probes for Python consumers. Useful for tests and for
    // branching behaviour in notebooks / examples so they can skip cleanly
    // when the wheel was built without a converter feature:
    //   if tensogram.__has_grib__:
    //       msgs = tensogram.convert_grib(...)
    m.add("__has_grib__", cfg!(feature = "grib"))?;
    m.add("__has_netcdf__", cfg!(feature = "netcdf"))?;
    // Probe for memory-mapped file support. When true,
    // `TensogramFile.open_mmap(path)` is available.
    m.add("__has_mmap__", cfg!(feature = "mmap"))?;

    // Wire-format version constant.  See `plans/WIRE_FORMAT.md` §3 —
    // the version lives in the preamble of every message, never in the
    // CBOR metadata frame.  Exposed here so tooling and notebooks can
    // read it without having to decode a message first.
    m.add("WIRE_VERSION", tensogram_lib::WIRE_VERSION)?;
    // Bit of `Frame.flags` of a data object frame: its `szip_block_offsets`
    // are exact.  See `plans/WIRE_FORMAT.md` §6.5.7.
    m.add(
        "FRAME_FLAG_SZIP_OFFSETS_EXACT",
        tensogram_lib::wire::DataObjectFlags::SZIP_OFFSETS_EXACT,
    )?;

    // Package version (`tensogram.__version__`).  Sourced from the
    // bindings crate's `CARGO_PKG_VERSION` at compile time, so it always
    // matches the compiled extension and tracks the project `VERSION`
    // file via the `make bump-version` single-source-of-truth tooling
    // (the same env! the provenance encoder reads).  `__init__.py`
    // re-exports it explicitly because `from .tensogram import *` skips
    // dunder names.
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;

    // Decode-time integrity exceptions — see `to_py_err` for the
    // hierarchy and `plans/DESIGN.md` §"Integrity Hashing" for
    // the full contract.
    m.add("IntegrityError", m.py().get_type::<IntegrityError>())?;
    m.add("MissingHashError", m.py().get_type::<MissingHashError>())?;
    m.add("HashMismatchError", m.py().get_type::<HashMismatchError>())?;

    Ok(())
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn make_encode_options(
    hash: Option<&str>,
    threads: u32,
    parallel_threshold_bytes: Option<usize>,
) -> PyResult<EncodeOptions> {
    make_encode_options_full(
        hash,
        threads,
        parallel_threshold_bytes,
        false,
        false,
        None,
        None,
        None,
        None,
        None,
        None,
    )
}

/// Build an [`EncodeOptions`] from the full kwargs set exposed by the
/// Python-facing `encode` / `append` / `StreamingEncoder.create`
/// entry points.
///
/// Mask method names follow [`plans/WIRE_FORMAT.md` §6.5.1]:
/// `"none"` | `"rle"` | `"roaring"` | `"lz4"` | `"zstd"` |
/// `"blosc2"`.  Missing sentinels use the library defaults
/// (`Roaring` for methods, `128` for the small-mask fallback
/// threshold).
///
/// `aggregate_hash` controls the aggregate HashFrame placement.
/// Accepted values:
/// - `None` (or omitted) → `Auto`: encoder picks (buffered → Header,
///   streaming → Footer).
/// - `"auto"`, `"none"`, `"header"`, `"footer"`, `"both"` → explicit.
///
/// **Streaming mode** rejects `"header"` and `"both"` at construction
/// time because the streaming header is written before any data
/// object.  Earlier versions silently folded those into a footer
/// hash; the current contract surfaces the mismatch as a `ValueError`
/// from the encoder constructor.
///
/// `compression_backend` selects the szip / zstd implementation when
/// both an FFI and a pure-Rust one are compiled in.  Accepted values:
/// - `None` (or omitted) / `"auto"` → `Auto`: consult
///   `TENSOGRAM_COMPRESSION_BACKEND`, else the platform default.
/// - `"ffi"` → the C libraries (libaec / libzstd).
/// - `"pure"` → the pure-Rust codecs (tensogram-szip / ruzstd).
///
/// When only one implementation is compiled in, the value is ignored —
/// the available one is always used, so `"pure"` never fails at encode
/// time on an FFI-only build.
#[allow(clippy::too_many_arguments)]
fn make_encode_options_full(
    hash: Option<&str>,
    threads: u32,
    parallel_threshold_bytes: Option<usize>,
    allow_nan: bool,
    allow_inf: bool,
    nan_mask_method: Option<&str>,
    pos_inf_mask_method: Option<&str>,
    neg_inf_mask_method: Option<&str>,
    small_mask_threshold_bytes: Option<usize>,
    aggregate_hash: Option<&str>,
    compression_backend: Option<&str>,
) -> PyResult<EncodeOptions> {
    use tensogram_lib::CompressionBackend;
    use tensogram_lib::encode::{AggregateHashPolicy, MaskMethod};

    // Python-side `hash=` semantics — distinct from the Rust core
    // `parse_hash_name`:
    //   - `hash=None`     → no hashing (off)
    //   - `hash="xxh3"`   → on (the canonical algorithm)
    //   - `hash="none"`   → off
    //   - any other value → ValueError
    //
    // The Python convention `hash=None` ⇒ "off" is preserved from
    // pre-Wave-2.1; the Rust `parse_hash_name(None)` default is "on"
    // for callers that omit the field entirely.  The FFI follows the
    // same NULL → off rule as Python.
    let hashing = match hash {
        None => false,
        Some(name) => {
            parse_hash_name(Some(name)).map_err(|e| PyValueError::new_err(e.to_string()))?
        }
    };
    let parse_method = |s: Option<&str>, default: MaskMethod| -> PyResult<MaskMethod> {
        let Some(name) = s else {
            return Ok(default);
        };
        // Delegate the error message to `MaskError::UnknownMethod`'s
        // Display so the accepted-names list stays in one place
        // across every binding.
        MaskMethod::from_name(name).map_err(|e| PyValueError::new_err(e.to_string()))
    };

    let aggregate = match aggregate_hash {
        None | Some("auto") => AggregateHashPolicy::Auto,
        Some("none") => AggregateHashPolicy::None,
        Some("header") => AggregateHashPolicy::Header,
        Some("footer") => AggregateHashPolicy::Footer,
        Some("both") => AggregateHashPolicy::Both,
        Some(other) => {
            return Err(PyValueError::new_err(format!(
                "unknown aggregate_hash policy {other:?}; \
                 expected one of: 'auto', 'none', 'header', 'footer', 'both'"
            )));
        }
    };

    let backend = match compression_backend {
        None | Some("auto") => CompressionBackend::Auto,
        Some("ffi") => CompressionBackend::Ffi,
        Some("pure") => CompressionBackend::Pure,
        Some(other) => {
            return Err(PyValueError::new_err(format!(
                "unknown compression_backend {other:?}; \
                 expected one of: 'auto', 'ffi', 'pure'"
            )));
        }
    };

    let defaults = EncodeOptions::default();
    Ok(EncodeOptions {
        hashing,
        threads,
        parallel_threshold_bytes,
        allow_nan,
        allow_inf,
        nan_mask_method: parse_method(nan_mask_method, defaults.nan_mask_method)?,
        pos_inf_mask_method: parse_method(pos_inf_mask_method, defaults.pos_inf_mask_method)?,
        neg_inf_mask_method: parse_method(neg_inf_mask_method, defaults.neg_inf_mask_method)?,
        small_mask_threshold_bytes: small_mask_threshold_bytes
            .unwrap_or(defaults.small_mask_threshold_bytes),
        aggregate_hash: aggregate,
        compression_backend: backend,
    })
}

/// Extract a list of (descriptor, raw_bytes) pairs from a Python list of
/// (descriptor_dict, data) tuples used by `encode` and `append`.
fn extract_descriptor_data_pairs(
    _py: Python<'_>,
    pairs_list: &Bound<'_, PyList>,
    allow_nan: bool,
) -> PyResult<Vec<(DataObjectDescriptor, Vec<u8>)>> {
    let mut result = Vec::new();
    for item in pairs_list.iter() {
        let tuple = item.cast::<pyo3::types::PyTuple>().map_err(|_| {
            PyValueError::new_err("each element must be a (descriptor_dict, data) tuple")
        })?;
        if tuple.len() != 2 {
            return Err(PyValueError::new_err(
                "each element must be a (descriptor_dict, data) tuple of length 2",
            ));
        }
        let desc_dict = tuple.get_item(0)?.cast_into::<PyDict>().map_err(|_| {
            PyValueError::new_err("first element of each pair must be a descriptor dict")
        })?;
        let desc = dict_to_data_object_descriptor(&desc_dict)?;
        let data_item = tuple.get_item(1)?;
        let data = extract_payload(&data_item, &desc, allow_nan)?;
        result.push((desc, data));
    }
    Ok(result)
}

/// The NumPy array `item` with its elements in C order, aligned and in native
/// byte order: itself when it already is, else a copy with the same values.
/// Anything else is returned as it is.
///
/// Every reader of an array's memory goes through this.  `as_slice()` also
/// accepts a Fortran-contiguous array, whose memory is not in the order of its
/// shape.
fn c_ordered<'py>(item: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let Ok(array) = item.cast::<PyUntypedArray>() else {
        return Ok(item.clone());
    };
    let native = array.dtype().call_method1("newbyteorder", ("=",))?;
    item.py()
        .import("numpy")?
        .call_method1("require", (item, native, ("C", "A")))
}

/// The payload of one object handed to the encoder: the bytes of `item`, as
/// [`extract_single_data_item`] reads them, those of a NumPy array put in the
/// byte order that `desc` declares.  The core reads the payload in that order.
///
/// An array is taken only under a dtype that its type fits, see
/// [`array_fits`]: nothing is converted, and no values are read as another
/// type.  Arrays of bytes, `bytes` and other buffers of [`plain_bytes`] are
/// taken as they are under any dtype: the caller says what they are.
///
/// Anything else that has no buffer, such as a `list`, holds numbers rather
/// than bytes, each of which would be read as one byte.  It is taken only under
/// `uint8`, where the numbers are the values.
///
/// The masked values of a `numpy.ma` array are not values: with `allow_nan`,
/// those of floats are stored as NaN, else the array is refused (see
/// [`without_mask`]).
fn extract_payload(
    item: &Bound<'_, PyAny>,
    desc: &DataObjectDescriptor,
    allow_nan: bool,
) -> PyResult<Vec<u8>> {
    let Ok(array) = item.cast::<PyUntypedArray>() else {
        if let Some(bytes) = plain_bytes(item)? {
            return Ok(bytes);
        }
        if desc.dtype != Dtype::Uint8 {
            return Err(refused_numbers(item, desc.dtype)?);
        }
        return item
            .extract::<Vec<u8>>()
            .map_err(|_| PyValueError::new_err("data must be a numpy array or bytes"));
    };
    let array_type = array.dtype();
    let name: String = array_type.getattr("name")?.extract()?;
    let width = array_type.itemsize();
    let kind = array_type.kind();
    if !array_fits(&name, kind, width, desc.dtype) {
        return Err(refused_array(&name, width, desc.dtype));
    }
    // Only an array of floats, under a dtype of floats, can hold NaN.
    let unmasked = without_mask(item, kind == b'f', allow_nan)?;
    let mut bytes = extract_single_data_item(&unmasked)?;
    if width > 1 && desc.byte_order != ByteOrder::native() {
        bytes.chunks_exact_mut(width).for_each(<[u8]>::reverse);
    }
    Ok(bytes)
}

/// Whether a NumPy array of type `name`, with elements of this `kind` (NumPy's
/// type code) and `width` in bytes, may be given under `dtype`.
///
/// Arrays of bytes (`uint8`, `int8`) fit any dtype.  Any other array must hold
/// the values of the dtype: integers or floats of its own type, the parts of a
/// complex dtype, or the bits of a half-precision one as `uint16`.
fn array_fits(name: &str, kind: u8, width: usize, dtype: Dtype) -> bool {
    // By name: other packages have one-byte integer types of fewer bits.
    matches!(name, "uint8" | "int8")
        || matches!(
            (dtype, kind, width),
            (Dtype::Float16 | Dtype::Bfloat16 | Dtype::Uint16, b'u', 2)
                | (Dtype::Float32 | Dtype::Complex64, b'f', 4)
                | (Dtype::Float64 | Dtype::Complex128, b'f', 8)
                | (Dtype::Int16, b'i', 2)
                | (Dtype::Int32, b'i', 4)
                | (Dtype::Int64, b'i', 8)
                | (Dtype::Uint32, b'u', 4)
                | (Dtype::Uint64, b'u', 8)
        )
}

/// The error for an array that does not [`array_fits`] the `dtype`: it names
/// both types and the array that the dtype takes.
fn refused_array(name: &str, width: usize, dtype: Dtype) -> PyErr {
    let accepted = match dtype {
        // `np.ma.filled` returns other arrays as they are: a view keeps a mask,
        // or cannot be taken of a masked array.  `astype` makes the array
        // native: a view of bytes in the other order would read other values.
        Dtype::Float16 => {
            "a uint16 array of its bits (of a float16 array: \
             np.ma.filled(a, np.nan).astype(np.float16).view(np.uint16), \
             with allow_nan=True if values are masked)"
        }
        Dtype::Bfloat16 => {
            "a uint16 array of its bits (of a bfloat16 array: \
             np.ma.filled(a, np.nan).astype(ml_dtypes.bfloat16).view(np.uint16), \
             with allow_nan=True if values are masked)"
        }
        Dtype::Float32 => "a float32 array",
        Dtype::Float64 => "a float64 array",
        Dtype::Complex64 => {
            "a float32 array of its parts (of a complex64 array: \
             np.ravel(np.ma.filled(a, np.nan).astype(np.complex64)).view(np.float32), \
             with allow_nan=True if values are masked)"
        }
        Dtype::Complex128 => {
            "a float64 array of its parts (of a complex128 array: \
             np.ravel(np.ma.filled(a, np.nan).astype(np.complex128)).view(np.float64), \
             with allow_nan=True if values are masked)"
        }
        Dtype::Int8 => "an int8 array",
        Dtype::Int16 => "an int16 array",
        Dtype::Int32 => "an int32 array",
        Dtype::Int64 => "an int64 array",
        Dtype::Uint8 => "a uint8 array",
        Dtype::Uint16 => "a uint16 array",
        Dtype::Uint32 => "a uint32 array",
        Dtype::Uint64 => "a uint64 array",
        // `np.packbits` alone would pack what lies below a mask.
        Dtype::Bitmask => "a uint8 array of the packed bits (np.packbits(np.ma.filled(a, value)))",
    };
    // An array of the dtype's own type that has to be given in another form.
    if name == dtype.to_string() {
        return PyValueError::new_err(format!(
            "data must be a numpy array or bytes that hold what is stored: a '{name}' array is \
             not taken as it is, dtype '{dtype}' takes {accepted}"
        ));
    }
    let reason = if width == dtype.swap_unit_size() {
        "are of another type"
    } else {
        "have another width"
    };
    PyValueError::new_err(format!(
        "numpy array of dtype '{name}' does not fit the descriptor dtype '{dtype}', whose \
         elements {reason}: convert the array or correct the descriptor's dtype. '{dtype}' \
         takes {accepted}; bytes and uint8 or int8 arrays are taken as raw bytes"
    ))
}

/// The error for an `item` without a buffer under a `dtype` other than `uint8`:
/// it names both and how to make an array of the dtype from numbers.
fn refused_numbers(item: &Bound<'_, PyAny>, dtype: Dtype) -> PyResult<PyErr> {
    let array = match dtype {
        Dtype::Float16 => "np.asarray(data, dtype=np.float16).view(np.uint16)",
        Dtype::Bfloat16 => "np.asarray(data, dtype=ml_dtypes.bfloat16).view(np.uint16)",
        Dtype::Float32 => "np.asarray(data, dtype=np.float32)",
        Dtype::Float64 => "np.asarray(data, dtype=np.float64)",
        Dtype::Complex64 => "np.ravel(np.asarray(data, dtype=np.complex64)).view(np.float32)",
        Dtype::Complex128 => "np.ravel(np.asarray(data, dtype=np.complex128)).view(np.float64)",
        Dtype::Int8 => "np.asarray(data, dtype=np.int8)",
        Dtype::Int16 => "np.asarray(data, dtype=np.int16)",
        Dtype::Int32 => "np.asarray(data, dtype=np.int32)",
        Dtype::Int64 => "np.asarray(data, dtype=np.int64)",
        Dtype::Uint8 => "np.asarray(data, dtype=np.uint8)",
        Dtype::Uint16 => "np.asarray(data, dtype=np.uint16)",
        Dtype::Uint32 => "np.asarray(data, dtype=np.uint32)",
        Dtype::Uint64 => "np.asarray(data, dtype=np.uint64)",
        Dtype::Bitmask => "np.packbits(data), or bytes that are already packed",
    };
    Ok(PyValueError::new_err(format!(
        "cannot take a '{}' under dtype '{dtype}': only bytes and arrays are taken, as each \
         number would be stored as one byte; pass {array}",
        item.get_type().name()?
    )))
}

/// The `array` to store: itself when it has no masked value, whether it is a
/// `numpy.ma` array or not.  A masked value is never stored as what lies below
/// the mask.  With `allow_nan`, an array of `floats` gets NaN at the masked
/// places, in a copy; any other array with a masked value is refused.
fn without_mask<'py>(
    array: &Bound<'py, PyAny>,
    floats: bool,
    allow_nan: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let masked = masked_count(array)?;
    if masked == 0 {
        return Ok(array.clone());
    }
    if floats && allow_nan {
        let ma = array.py().import("numpy")?.getattr("ma")?;
        return ma.call_method1("filled", (array, f64::NAN));
    }
    let nan = if floats {
        "pass allow_nan=True to store them as NaN, as for np.ma.filled(a, np.nan), or "
    } else {
        "pass "
    };
    Err(refused_mask(
        masked,
        &format!("{nan}np.ma.filled(a, value) with a value of your choice"),
    ))
}

/// How many values of `array` are masked: 0 for anything but a `numpy.ma` array
/// with a masked value.
fn masked_count(array: &Bound<'_, PyAny>) -> PyResult<usize> {
    let ma = array.py().import("numpy")?.getattr("ma")?;
    // `count_masked` would first make a mask for an array that has none.
    if !ma.call_method1("is_masked", (array,))?.extract::<bool>()? {
        return Ok(0);
    }
    ma.call_method1("count_masked", (array,))?.extract()
}

/// The error for an array with `masked` masked values where none is taken.
fn refused_mask(masked: usize, advice: &str) -> PyErr {
    PyValueError::new_err(format!(
        "cannot take a masked array with {masked} masked value(s): {advice}"
    ))
}

/// The bytes of an `item` that has a buffer (`bytes`, `bytearray`,
/// `memoryview`, `array.array`, …), in the order of its elements, or `None`
/// without one.  Only a buffer of plain bytes is taken: `B`, `b` or `c` in the
/// format of the `struct` module.  Of another, each element would be read as a
/// byte, or changed into one (a `bool` into 0 or 1).
fn plain_bytes(item: &Bound<'_, PyAny>) -> PyResult<Option<Vec<u8>>> {
    if let Ok(bytes) = item.cast::<PyBytes>() {
        return Ok(Some(bytes.as_bytes().to_vec()));
    }
    let Ok(view) = PyMemoryView::from(item) else {
        return Ok(None);
    };
    let width: usize = view.getattr("itemsize")?.extract()?;
    if width != 1 {
        return Err(PyValueError::new_err(format!(
            "cannot take a buffer of {width}-byte elements as bytes; pass it as a numpy \
             array (np.asarray) or as its bytes (bytes(data))"
        )));
    }
    let format: String = view.getattr("format")?.extract()?;
    // A prefix says the byte order, which one byte does not have.
    let code = format.trim_start_matches(['@', '=', '<', '>', '!']);
    if !matches!(code, "B" | "b" | "c") {
        // `np.asarray` would give an array of that format, such as `bool`,
        // which is refused too.
        return Err(PyValueError::new_err(format!(
            "cannot take a buffer of format '{format}' as bytes; to store its bytes as they \
             are, pass bytes(data)"
        )));
    }
    let bytes = view.call_method0("tobytes")?;
    Ok(Some(bytes.cast::<PyBytes>()?.as_bytes().to_vec()))
}

/// Extract raw bytes from a numpy array (any supported dtype).  The elements
/// are taken in the order of the array's shape (C order), whatever its memory
/// layout, and in native byte order.
///
/// Tries each numpy scalar type in turn. Uses `to_ne_bytes()` to produce
/// the byte representation the Rust encoder expects.
fn extract_single_data_item(item: &Bound<'_, pyo3::PyAny>) -> PyResult<Vec<u8>> {
    let item = &c_ordered(item)?;

    // Macro: try to extract a numpy array of type $T, convert via to_ne_bytes.
    macro_rules! try_numpy {
        ($T:ty) => {
            if let Ok(arr) = item.extract::<numpy::PyReadonlyArrayDyn<'_, $T>>() {
                let s = arr
                    .as_slice()
                    .map_err(|e| PyValueError::new_err(format!("{e}")))?;
                return Ok(s.iter().flat_map(|v| v.to_ne_bytes()).collect());
            }
        };
    }

    // u8 is special — no byte-swap needed, just copy.
    if let Ok(arr) = item.extract::<numpy::PyReadonlyArrayDyn<'_, u8>>() {
        return arr
            .as_slice()
            .map(|s| s.to_vec())
            .map_err(|e| PyValueError::new_err(format!("{e}")));
    }

    try_numpy!(u16);
    try_numpy!(u32);
    try_numpy!(u64);
    try_numpy!(i8);
    try_numpy!(i16);
    try_numpy!(i32);
    try_numpy!(i64);
    try_numpy!(f32);
    try_numpy!(f64);

    Err(PyValueError::new_err("data must be a numpy array or bytes"))
}

/// Extract a list of (descriptor, raw_bytes) pairs for `encode_pre_encoded`.
///
/// Unlike [`extract_descriptor_data_pairs`] the data element is the payload in
/// its final wire form: bytes, see [`extract_pre_encoded_item`].
fn extract_pre_encoded_pairs(
    pairs_list: &Bound<'_, PyList>,
) -> PyResult<Vec<(DataObjectDescriptor, Vec<u8>)>> {
    let mut result = Vec::new();
    for item in pairs_list.iter() {
        let tuple = item.cast::<pyo3::types::PyTuple>().map_err(|_| {
            PyValueError::new_err("each element must be a (descriptor_dict, bytes) tuple")
        })?;
        if tuple.len() != 2 {
            return Err(PyValueError::new_err(
                "each element must be a (descriptor_dict, bytes) tuple of length 2",
            ));
        }
        let desc_dict = tuple.get_item(0)?.cast_into::<PyDict>().map_err(|_| {
            PyValueError::new_err("first element of each pair must be a descriptor dict")
        })?;
        let desc = dict_to_data_object_descriptor(&desc_dict)?;
        let data = extract_pre_encoded_item(&tuple.get_item(1)?, "encode_pre_encoded")?;
        result.push((desc, data));
    }
    Ok(result)
}

/// The bytes of a pre-encoded payload.  A numpy array is taken only as a
/// buffer of bytes, that is one-dimensional `uint8`: of any other dtype, each
/// element would be read as one byte.  Anything else must be a buffer of
/// [`plain_bytes`]: the numbers of a `list` are not bytes of the payload.
fn extract_pre_encoded_item(item: &Bound<'_, PyAny>, caller: &str) -> PyResult<Vec<u8>> {
    let error = |got: String| {
        PyValueError::new_err(format!(
            "{caller} requires bytes data (got {got}) — \
             the payload must already be in its final wire form",
        ))
    };
    if let Ok(array) = item.cast::<PyUntypedArray>() {
        let dtype = array.dtype();
        if array.ndim() != 1 || !dtype.is_equiv_to(&numpy::dtype::<u8>(item.py())) {
            return Err(error(format!(
                "a {}-dimensional {} array",
                array.ndim(),
                dtype.str()?
            )));
        }
        // Pre-encoded bytes hold no NaN.
        without_mask(item, false, false)?;
        return extract_single_data_item(item);
    }
    if let Some(bytes) = plain_bytes(item)? {
        return Ok(bytes);
    }
    let type_name = item
        .get_type()
        .name()
        .map(|n| n.to_string())
        .unwrap_or_else(|_| "<unknown>".to_string());
    Err(error(type_name))
}

/// Convert decoded data objects to a Python list of (descriptor, ndarray) tuples.
/// A decoded message with the inline hash of each object's frame.
type DecodedWithHashes = (
    GlobalMetadata,
    Vec<(DataObjectDescriptor, Vec<u8>)>,
    Vec<Option<u64>>,
);

/// Decode a whole message, and take the hash of each object from it.
fn decode_with_hashes(
    msg: &[u8],
    options: &DecodeOptions,
) -> Result<DecodedWithHashes, TensogramError> {
    let (meta, objects) = decode(msg, options)?;
    let hashes = data_object_inline_hashes(msg)?;
    Ok((meta, objects, hashes))
}

/// [`decode_with_hashes`] on a thread that may block, for the asynchronous
/// functions.
#[cfg(feature = "async")]
async fn decode_with_hashes_blocking(
    msg: Vec<u8>,
    options: DecodeOptions,
) -> Result<DecodedWithHashes, asyncio_bridge::Failure> {
    let decoded = pyo3_async_runtimes::tokio::get_runtime()
        .spawn_blocking(move || decode_with_hashes(&msg, &options))
        .await
        .map_err(|e| PyRuntimeError::new_err(format!("decoding task failed: {e}")))?;
    Ok(decoded?)
}

fn data_objects_to_python(
    py: Python<'_>,
    data_objects: &[(DataObjectDescriptor, Vec<u8>)],
    hashes: &[Option<u64>],
) -> PyResult<PyObject> {
    let items: PyResult<Vec<PyObject>> = data_objects
        .iter()
        .enumerate()
        .map(|(i, (desc, bytes))| {
            let arr = bytes_to_numpy(py, desc, bytes)?;
            let py_desc = PyDataObjectDescriptor {
                inner: desc.clone(),
                hash: hashes.get(i).copied().flatten(),
            }
            .into_pyobject(py)?
            .into_any()
            .unbind();
            let pair = pyo3::types::PyTuple::new(py, [py_desc, arr])?
                .into_any()
                .unbind();
            Ok(pair)
        })
        .collect();
    Ok(PyList::new(py, items?)?.into_any().unbind())
}

/// Build a Python list of `(descriptor, payload_array, masks_dict)`
/// tuples for [`py_decode_with_masks`].  Each `masks_dict` contains
/// only the kinds that were actually present in the frame (empty
/// dict for frames without a mask companion).
fn objects_with_masks_to_python(
    py: Python<'_>,
    objects: &[tensogram_lib::DecodedObjectWithMasks],
    hashes: &[Option<u64>],
) -> PyResult<PyObject> {
    use numpy::PyArray1;
    let items: PyResult<Vec<PyObject>> = objects
        .iter()
        .enumerate()
        .map(|(i, obj)| {
            let arr = bytes_to_numpy(py, &obj.descriptor, &obj.payload)?;
            let py_desc = PyDataObjectDescriptor {
                inner: obj.descriptor.clone(),
                hash: hashes.get(i).copied().flatten(),
            }
            .into_pyobject(py)?
            .into_any()
            .unbind();
            let masks_dict = PyDict::new(py);
            let add_kind = |key: &str, bits: &Option<Vec<bool>>| -> PyResult<()> {
                if let Some(bits) = bits {
                    let arr = PyArray1::<bool>::from_slice(py, bits.as_slice());
                    masks_dict.set_item(key, arr)?;
                }
                Ok(())
            };
            add_kind("nan", &obj.masks.nan)?;
            add_kind("inf+", &obj.masks.pos_inf)?;
            add_kind("inf-", &obj.masks.neg_inf)?;
            let triple =
                pyo3::types::PyTuple::new(py, [py_desc, arr, masks_dict.into_any().unbind()])?
                    .into_any()
                    .unbind();
            Ok(triple)
        })
        .collect();
    Ok(PyList::new(py, items?)?.into_any().unbind())
}

/// Build a GlobalMetadata from a Python dict.
///
/// The CBOR metadata frame is **fully free-form** (see
/// `plans/WIRE_FORMAT.md` §6.1).  The only top-level keys the library
/// interprets are ``"base"`` (list of per-object dicts) and ``"_extra_"``
/// / ``"extra"`` (convenience alias for message-level free-form keys).
///
/// Anything else supplied by the caller — including a stray legacy
/// ``"version"`` key — flows into ``_extra_``.  The wire-format version
/// lives exclusively in the preamble and is not settable from here.
///
/// ``"_reserved_"`` remains protected: it is the library-managed
/// provenance namespace and cannot be written by client code.
///
/// # Priority rule for `_extra_` collisions
///
/// When a caller supplies both an explicit ``_extra_`` (or ``extra``)
/// section AND a free-form top-level key with the same name (e.g.
/// ``{"_extra_": {"version": 1}, "version": 99}``), the **explicit
/// section wins**.  Free-form top-level keys only fill slots that
/// ``_extra_`` did not already claim — matching the "explicit beats
/// implicit" principle.
fn dict_to_global_metadata(dict: &Bound<'_, PyDict>) -> PyResult<GlobalMetadata> {
    let base = match dict.get_item("base")? {
        Some(v) => {
            let list = v
                .cast::<PyList>()
                .map_err(|_| PyValueError::new_err("'base' must be a list of dicts"))?;
            let mut entries = Vec::with_capacity(list.len());
            for (i, item) in list.iter().enumerate() {
                let entry = py_dict_to_btree(&item, &|| format!("base[{i}]"))?;
                // Validate: no _reserved_ keys in base entries
                if entry.contains_key(RESERVED_KEY) {
                    return Err(PyValueError::new_err(format!(
                        "base entries must not contain '{RESERVED_KEY}' key — the encoder populates it",
                    )));
                }
                entries.push(entry);
            }
            entries
        }
        None => Vec::new(),
    };

    // Accept both "_extra_" (wire name) and "extra" (convenience alias).
    // Either must be a dict when present — the error carries the key the
    // caller actually supplied so they can fix the right place.
    let explicit_extra = match dict.get_item("_extra_")? {
        Some(v) => {
            if v.cast::<PyDict>().is_err() {
                return Err(PyValueError::new_err("'_extra_' must be a dict"));
            }
            py_dict_to_btree(&v, &|| "_extra_".to_string())?
        }
        None => match dict.get_item("extra")? {
            Some(v) => {
                if v.cast::<PyDict>().is_err() {
                    return Err(PyValueError::new_err(
                        "'extra' must be a dict when provided as a convenience alias for '_extra_'",
                    ));
                }
                py_dict_to_btree(&v, &|| "extra".to_string())?
            }
            None => BTreeMap::new(),
        },
    };

    // Reject explicit _reserved_ — library-managed, encoder populates it
    if dict.get_item(RESERVED_KEY)?.is_some() {
        return Err(PyValueError::new_err(format!(
            "'{RESERVED_KEY}' must not be set by client code — the encoder populates it",
        )));
    }

    // Known (library-interpreted) top-level keys.  `"version"` is NOT
    // here: it is a free-form key like any other and flows into
    // ``_extra_`` when present.
    let known_keys = ["base", "_extra_", "extra", RESERVED_KEY];
    // Explicit `_extra_` beats implicit free-form top-level keys on
    // collision — only fill slots that `_extra_` did not already claim.
    let mut extra = explicit_extra;
    for (k, v) in dict.iter() {
        let key: String = k.extract()?;
        if !known_keys.contains(&key.as_str()) && !extra.contains_key(&key) {
            let value = py_to_cbor(&v, &|| key.clone())?;
            extra.insert(key, value);
        }
    }

    Ok(GlobalMetadata {
        base,
        reserved: BTreeMap::new(),
        extra,
    })
}

/// Convert a Python dict (or dict-like CBOR map value) to `BTreeMap<String, CborValue>`.
fn py_dict_to_btree(
    obj: &Bound<'_, pyo3::PyAny>,
    path: &dyn Fn() -> String,
) -> PyResult<BTreeMap<String, ciborium::Value>> {
    let dict = obj
        .cast::<PyDict>()
        .map_err(|_| PyValueError::new_err("expected a dict"))?;
    let mut map = BTreeMap::new();
    for (k, v) in dict.iter() {
        let key: String = k.extract()?;
        let value = py_to_cbor(&v, &|| format!("{}.{key}", path()))?;
        map.insert(key, value);
    }
    Ok(map)
}

/// Extract an optional string value from a Python dict, returning *default* if absent.
fn get_string_or_default(dict: &Bound<'_, PyDict>, key: &str, default: &str) -> PyResult<String> {
    dict.get_item(key)?
        .map(|v| v.extract::<String>())
        .transpose()?
        .map_or_else(|| Ok(default.to_string()), Ok)
}

/// Build a DataObjectDescriptor from a Python dict.
///
/// Required keys: `type`, `shape`, `dtype`.
/// Optional keys: `strides` (defaults to row-major from `shape`),
///   `byte_order` (defaults to native), `encoding` / `filter` /
///   `compression` (default "none").
/// All other keys are stored in `params`.
fn dict_to_data_object_descriptor(dict: &Bound<'_, PyDict>) -> PyResult<DataObjectDescriptor> {
    let obj_type: String = dict
        .get_item("type")?
        .ok_or_else(|| PyValueError::new_err("descriptor missing 'type'"))?
        .extract()?;
    let shape: Vec<u64> = dict
        .get_item("shape")?
        .ok_or_else(|| PyValueError::new_err("descriptor missing 'shape'"))?
        .extract()?;
    let dtype_str: String = dict
        .get_item("dtype")?
        .ok_or_else(|| PyValueError::new_err("descriptor missing 'dtype'"))?
        .extract()?;

    let ndim = shape.len() as u64;

    let strides: Vec<u64> = if let Some(s) = dict.get_item("strides")? {
        s.extract()?
    } else {
        compute_strides(&shape)?
    };

    let dtype = parse_dtype(&dtype_str)?;

    let byte_order = match dict.get_item("byte_order")? {
        None => ByteOrder::native(),
        Some(v) => match v.extract::<String>()?.as_str() {
            "little" => ByteOrder::Little,
            "big" => ByteOrder::Big,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown byte_order: '{other}', expected 'little' or 'big'"
                )));
            }
        },
    };

    let encoding = get_string_or_default(dict, "encoding", "none")?;
    let filter = get_string_or_default(dict, "filter", "none")?;
    let compression = get_string_or_default(dict, "compression", "none")?;

    // All remaining keys → params
    let reserved_keys = [
        "type",
        "ndim",
        "shape",
        "strides",
        "dtype",
        "byte_order",
        "encoding",
        "filter",
        "compression",
        "hash",
    ];
    let mut params = BTreeMap::new();
    let mut misplaced_metadata_keys: Vec<String> = Vec::new();
    for (k, v) in dict.iter() {
        let key: String = k.extract()?;
        if !reserved_keys.contains(&key.as_str()) {
            if is_metadata_like_key(&key) {
                misplaced_metadata_keys.push(key.clone());
            }
            let value = py_to_cbor(&v, &|| key.clone())?;
            params.insert(key, value);
        }
    }
    if !misplaced_metadata_keys.is_empty() {
        warn_misplaced_metadata(dict.py(), &misplaced_metadata_keys)?;
    }

    Ok(DataObjectDescriptor {
        obj_type,
        ndim,
        shape,
        strides,
        dtype,
        byte_order,
        encoding,
        filter,
        compression,
        params,
        masks: None,
    })
}

/// Keys that look like application metadata rather than encoding parameters.
///
/// When a user places one of these in the descriptor dict, it is still
/// captured into ``DataObjectDescriptor.params`` for wire compatibility,
/// but a ``UserWarning`` is emitted pointing at ``meta['base'][i]`` as
/// the correct location.  Keys fall into three groups:
///
/// * Consumed by zarr/xarray's naming chain (``resolve_variable_name``).
/// * Consumed by xarray's dimension logic (``base[i]["dim_names"]``).
/// * Obvious namespace roots from established vocabularies.
///
/// See issue #67 and ``python/tensogram-zarr/src/tensogram_zarr/mapping.py``
/// for the naming-chain key list.
const METADATA_LIKE_DESCRIPTOR_KEYS: &[&str] = &[
    "name",
    "param",
    "shortName",
    "long_name",
    "description",
    "units",
    "dim_names",
    "mars",
    "cf",
    "product",
    "instrument",
];

fn is_metadata_like_key(key: &str) -> bool {
    METADATA_LIKE_DESCRIPTOR_KEYS.contains(&key)
}

/// Emit a single aggregated ``UserWarning`` listing descriptor keys that
/// look like application metadata.  Multi-object messages thus warn at
/// most once per descriptor rather than once per key.
fn warn_misplaced_metadata(py: Python<'_>, keys: &[String]) -> PyResult<()> {
    let key_list = keys
        .iter()
        .map(|k| format!("'{k}'"))
        .collect::<Vec<_>>()
        .join(", ");
    let message = format!(
        "descriptor contains application-metadata-like keys ({key_list}) \
         that were captured into DataObjectDescriptor.params.  Application \
         metadata belongs in meta['base'][i] — placing it in the descriptor \
         dict works (xarray/zarr fall back to descriptor params) but is not \
         canonical and may produce unexpected results in downstream tools. \
         See examples/python/02b_generic_metadata.py for the recommended \
         pattern."
    );
    let c_message = CString::new(message)
        .map_err(|_| PyValueError::new_err("internal: warning message contained NUL"))?;
    let warning_type = py.get_type::<PyUserWarning>();
    PyErr::warn(py, &warning_type, &c_message, 1)?;
    Ok(())
}

fn parse_dtype(s: &str) -> PyResult<Dtype> {
    match s {
        "float16" => Ok(Dtype::Float16),
        "bfloat16" => Ok(Dtype::Bfloat16),
        "float32" => Ok(Dtype::Float32),
        "float64" => Ok(Dtype::Float64),
        "complex64" => Ok(Dtype::Complex64),
        "complex128" => Ok(Dtype::Complex128),
        "int8" => Ok(Dtype::Int8),
        "int16" => Ok(Dtype::Int16),
        "int32" => Ok(Dtype::Int32),
        "int64" => Ok(Dtype::Int64),
        "uint8" => Ok(Dtype::Uint8),
        "uint16" => Ok(Dtype::Uint16),
        "uint32" => Ok(Dtype::Uint32),
        "uint64" => Ok(Dtype::Uint64),
        "bitmask" => Ok(Dtype::Bitmask),
        _ => Err(PyValueError::new_err(format!("unknown dtype: {s}"))),
    }
}

fn compute_strides(shape: &[u64]) -> PyResult<Vec<u64>> {
    if shape.is_empty() {
        return Ok(vec![]);
    }
    let mut strides = vec![1u64; shape.len()];
    for i in (0..shape.len() - 1).rev() {
        strides[i] = strides[i + 1].checked_mul(shape[i + 1]).ok_or_else(|| {
            PyValueError::new_err(format!(
                "strides overflow: cannot compute strides for shape {:?}",
                shape
            ))
        })?;
    }
    Ok(strides)
}

// ---------------------------------------------------------------------------
// Numpy conversion — macro-driven to avoid repeating the same pattern
// for each numeric dtype.
//
// `chunks_exact(N)` guarantees each chunk is exactly N bytes, so
// `try_into()` on the chunk→fixed-array conversion cannot fail.
// We still propagate as `PyValueError` instead of panicking because
// this code sits behind the FFI boundary (`panic = "abort"`).
// ---------------------------------------------------------------------------

/// Decode raw bytes into a flat Vec<$T> by reinterpreting via from_ne_bytes.
/// Returns a `PyValueError` if `bytes.len()` is not an exact multiple of `$width`.
macro_rules! decode_ne_vec {
    ($bytes:expr, $T:ty, $width:expr) => {{
        if $bytes.len() % $width != 0 {
            return Err(PyValueError::new_err(format!(
                "byte length {} is not a multiple of element width {}",
                $bytes.len(),
                $width,
            )));
        }
        $bytes
            .chunks_exact($width)
            .map(|c| -> Result<$T, PyErr> {
                let arr: [u8; $width] = c
                    .try_into()
                    .map_err(|_| PyValueError::new_err("internal: chunk size mismatch"))?;
                Ok(<$T>::from_ne_bytes(arr))
            })
            .collect::<Result<Vec<$T>, PyErr>>()?
    }};
}

/// Build a shaped numpy array from raw bytes for a given dtype.
macro_rules! numpy_from_ne {
    ($py:expr, $bytes:expr, $shape:expr, $T:ty, $width:expr) => {{
        let values = decode_ne_vec!($bytes, $T, $width);
        let arr = numpy::PyArray::from_vec($py, values).reshape($shape)?;
        Ok(arr.into_any().unbind())
    }};
}

/// Build a flat (1-d) numpy array from raw bytes for a given dtype.
macro_rules! numpy_flat_from_ne {
    ($py:expr, $bytes:expr, $T:ty, $width:expr) => {{
        let values = decode_ne_vec!($bytes, $T, $width);
        let arr = numpy::PyArray::from_vec($py, values);
        Ok(arr.into_any().unbind())
    }};
}

/// Create a numpy array via ``numpy.frombuffer(...).reshape(shape).copy()``.
///
/// Works for any dtype string that numpy understands (``"float16"``,
/// ``"complex64"``, etc.).
fn numpy_via_frombuffer(
    py: Python<'_>,
    bytes: &[u8],
    dtype_str: &str,
    shape: &[usize],
) -> PyResult<PyObject> {
    let np = py.import("numpy")?;
    let py_bytes = PyBytes::new(py, bytes);
    let dtype = np.getattr("dtype")?.call1((dtype_str,))?;
    let arr = np.call_method1("frombuffer", (py_bytes, dtype))?;
    let py_shape = pyo3::types::PyTuple::new(py, shape.iter().map(|&s| s as isize))?;
    let reshaped = arr.call_method1("reshape", (py_shape,))?;
    let copied = reshaped.call_method0("copy")?;
    Ok(copied.unbind())
}

/// Create a numpy array with ``ml_dtypes.bfloat16`` dtype.
///
/// Falls back to ``uint16`` view if ``ml_dtypes`` is not installed.
fn numpy_via_frombuffer_bfloat16(
    py: Python<'_>,
    bytes: &[u8],
    shape: &[usize],
) -> PyResult<PyObject> {
    // Try ml_dtypes first.
    if let Ok(ml) = py.import("ml_dtypes") {
        let np = py.import("numpy")?;
        let py_bytes = PyBytes::new(py, bytes);
        let dtype = ml.getattr("bfloat16")?;
        let arr = np.call_method1("frombuffer", (py_bytes, dtype))?;
        let py_shape = pyo3::types::PyTuple::new(py, shape.iter().map(|&s| s as isize))?;
        let reshaped = arr.call_method1("reshape", (py_shape,))?;
        let copied = reshaped.call_method0("copy")?;
        return Ok(copied.unbind());
    }
    // Fallback: return as uint16.
    numpy_via_frombuffer(py, bytes, "uint16", shape)
}

/// Convert decoded object bytes to a shaped numpy array.
fn bytes_to_numpy(py: Python<'_>, desc: &DataObjectDescriptor, bytes: &[u8]) -> PyResult<PyObject> {
    let shape: Vec<usize> = desc.shape.iter().map(|&s| s as usize).collect();

    match desc.dtype {
        Dtype::Float32 => numpy_from_ne!(py, bytes, shape, f32, 4),
        Dtype::Float64 => numpy_from_ne!(py, bytes, shape, f64, 8),
        Dtype::Int8 => {
            // Safety: i8 and u8 have identical in-memory layout. Cast the slice
            // to &[i8] to avoid an intermediate Vec allocation; from_slice still
            // copies the data into the NumPy-owned buffer.
            let values: &[i8] =
                unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<i8>(), bytes.len()) };
            let arr = numpy::PyArray::from_slice(py, values).reshape(shape)?;
            Ok(arr.into_any().unbind())
        }
        Dtype::Int16 => numpy_from_ne!(py, bytes, shape, i16, 2),
        Dtype::Int32 => numpy_from_ne!(py, bytes, shape, i32, 4),
        Dtype::Int64 => numpy_from_ne!(py, bytes, shape, i64, 8),
        Dtype::Uint8 => {
            // Avoids intermediate Vec allocation; from_slice copies directly into
            // the NumPy-owned buffer.
            let arr = numpy::PyArray::from_slice(py, bytes).reshape(shape)?;
            Ok(arr.into_any().unbind())
        }
        Dtype::Uint16 => numpy_from_ne!(py, bytes, shape, u16, 2),
        Dtype::Uint32 => numpy_from_ne!(py, bytes, shape, u32, 4),
        Dtype::Uint64 => numpy_from_ne!(py, bytes, shape, u64, 8),
        Dtype::Float16 => {
            // numpy natively supports float16: reinterpret raw bytes.
            numpy_via_frombuffer(py, bytes, "float16", &shape)
        }
        Dtype::Bfloat16 => {
            // Try ml_dtypes.bfloat16 first, fall back to uint16.
            numpy_via_frombuffer_bfloat16(py, bytes, &shape)
        }
        Dtype::Complex64 => {
            // complex64 = two float32 per element.
            numpy_via_frombuffer(py, bytes, "complex64", &shape)
        }
        Dtype::Complex128 => {
            // complex128 = two float64 per element.
            numpy_via_frombuffer(py, bytes, "complex128", &shape)
        }
        _ => {
            // Bitmask has byte_width=0 (sub-byte); return raw bytes as uint8.
            let arr = numpy::PyArray::from_slice(py, bytes).reshape(vec![bytes.len()])?;
            Ok(arr.into_any().unbind())
        }
    }
}

/// Convert raw bytes to a flat 1-d numpy array of the correct dtype.
///
/// Used by `decode_range` where the result is always flat.
/// Validates that the byte count matches `expected_elements * byte_width`.
fn build_range_result(
    py: Python<'_>,
    dtype: Dtype,
    parts: Vec<Vec<u8>>,
    ranges: &[(u64, u64)],
    join: bool,
) -> PyResult<PyObject> {
    if join {
        let total_bytes: Vec<u8> = parts.into_iter().flatten().collect();
        let total_elements: u64 = ranges.iter().map(|(_, c)| c).sum();
        raw_bytes_to_numpy_flat(py, dtype, &total_bytes, total_elements as usize)
    } else {
        let mut arrays = Vec::with_capacity(parts.len());
        for (part, &(_, count)) in parts.iter().zip(ranges.iter()) {
            let arr = raw_bytes_to_numpy_flat(py, dtype, part, count as usize)?;
            arrays.push(arr);
        }
        let list = pyo3::types::PyList::new(py, arrays)?;
        Ok(list.into_any().unbind())
    }
}

fn raw_bytes_to_numpy_flat(
    py: Python<'_>,
    dtype: Dtype,
    bytes: &[u8],
    expected_elements: usize,
) -> PyResult<PyObject> {
    let bw = dtype.byte_width();
    // Bitmask (bw=0) skips the check — sub-byte packing, raw bytes returned.
    if bw > 0 {
        let expected_bytes = expected_elements
            .checked_mul(bw)
            .ok_or_else(|| PyValueError::new_err("element count overflows"))?;
        if bytes.len() != expected_bytes {
            return Err(PyValueError::new_err(format!(
                "decode_range returned {} bytes but expected {} elements * {} bytes = {}",
                bytes.len(),
                expected_elements,
                bw,
                expected_bytes,
            )));
        }
    }

    match dtype {
        Dtype::Float32 => numpy_flat_from_ne!(py, bytes, f32, 4),
        Dtype::Float64 => numpy_flat_from_ne!(py, bytes, f64, 8),
        Dtype::Int8 => {
            let values: &[i8] =
                unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<i8>(), bytes.len()) };
            Ok(numpy::PyArray::from_slice(py, values).into_any().unbind())
        }
        Dtype::Int16 => numpy_flat_from_ne!(py, bytes, i16, 2),
        Dtype::Int32 => numpy_flat_from_ne!(py, bytes, i32, 4),
        Dtype::Int64 => numpy_flat_from_ne!(py, bytes, i64, 8),
        Dtype::Uint8 => Ok(numpy::PyArray::from_slice(py, bytes).into_any().unbind()),
        Dtype::Uint16 => numpy_flat_from_ne!(py, bytes, u16, 2),
        Dtype::Uint32 => numpy_flat_from_ne!(py, bytes, u32, 4),
        Dtype::Uint64 => numpy_flat_from_ne!(py, bytes, u64, 8),
        Dtype::Float16 => numpy_via_frombuffer(py, bytes, "float16", &[expected_elements]),
        Dtype::Bfloat16 => numpy_via_frombuffer_bfloat16(py, bytes, &[expected_elements]),
        Dtype::Complex64 => numpy_via_frombuffer(py, bytes, "complex64", &[expected_elements]),
        Dtype::Complex128 => numpy_via_frombuffer(py, bytes, "complex128", &[expected_elements]),
        _ => {
            // Bitmask — raw bytes as uint8.
            Ok(numpy::PyArray::from_slice(py, bytes).into_any().unbind())
        }
    }
}
