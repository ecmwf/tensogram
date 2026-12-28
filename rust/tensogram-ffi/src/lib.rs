// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

// FFI functions accept raw pointers by design — callers are responsible for
// validity. Marking every extern "C" fn as `unsafe` would be correct but
// makes cbindgen emit ugly signatures with no benefit to C callers.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

//! Tensogram C FFI
//!
//! Exposes the tensogram library to C and C++ callers via opaque handles,
//! typed accessor functions, and a flat C ABI.
//!
//! Memory ownership rules:
//! - Handles returned by `tgm_*` functions are owned by the caller.
//!   Free them with the matching `tgm_*_free` function.
//! - Pointers returned by accessor functions (e.g. `tgm_object_shape`) are
//!   borrowed from the handle and valid until the handle is freed.
//! - `tgm_bytes_t` returned by encode functions must be freed with `tgm_bytes_free`.
//!
//! ## JSON schema for `tgm_encode`
//!
//! The `metadata_json` argument to `tgm_encode` is a JSON object with:
//! - `"descriptors"` (array, required): one entry per data object. Each entry
//!   merges tensor info and encoding pipeline info into a single object:
//!   `type`, `ndim`, `shape`, `strides`, `dtype`, `byte_order`, `encoding`,
//!   `filter`, `compression`. Additional keys are stored as params.
//!   `strides` are in elements, not bytes.
//! - The data of each object is one flat buffer, row-major (C order) for its
//!   `shape`, with its bytes already in `byte_order`: the library does not
//!   convert them.
//! - `"base"` (array, optional): per-object application metadata.
//! - Any other top-level keys (e.g. `"mars"`) are stored under the
//!   message-level `_extra_` map.  The CBOR metadata frame is free-form —
//!   the wire-format version lives exclusively in the preamble (see
//!   `plans/WIRE_FORMAT.md` §3) and must NOT be supplied by callers.  A
//!   legacy `"version"` top-level field is tolerated for pre-0.17 schema
//!   compatibility and silently discarded.

use std::collections::BTreeMap;
use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::path::Path;
use std::ptr;
use std::slice;

#[cfg(feature = "async")]
pub mod async_core;
#[cfg(feature = "async")]
pub mod async_streaming;

use tensogram::encode::MaskMethod;
use tensogram::validate::{
    ValidateOptions, ValidationLevel, validate_buffer, validate_file as core_validate_file,
    validate_message,
};
use tensogram::{
    DataObjectDescriptor, DecodeOptions, DecodedMaskSet, EncodeOptions, GlobalMetadata, MetaType,
    MetaValue, RESERVED_KEY, ScanOptions, StreamingEncoder, TensogramError, TensogramFile,
    compute_common, decode, decode_metadata, decode_object, decode_range, decode_with_masks,
    encode, encode_pre_encoded, message_header as core_message_header, parse_hash_name, scan,
    scan_file, scan_file_with_options, scan_with_options, verify_canonical_cbor,
};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Wire-format version emitted and required by this build of the
/// library.
///
/// Mirrors [`tensogram::WIRE_VERSION`].  The value lives in the
/// tensogram **preamble** (see `plans/WIRE_FORMAT.md` §3) — never in
/// the CBOR metadata frame.  Exposed here so C / C++ callers can
/// reference it without decoding a message first.  cbindgen emits
/// this as a `#define TGM_WIRE_VERSION 3` in the generated header.
///
/// The literal is mirrored from `tensogram::wire::WIRE_VERSION`
/// because cbindgen source-parses this crate and cannot resolve
/// cross-crate constant expressions; the [`const _: () = assert!`]
/// below keeps the two in lockstep at compile time.
pub const TGM_WIRE_VERSION: u16 = 3;
const _: () = assert!(
    TGM_WIRE_VERSION == tensogram::WIRE_VERSION,
    "TGM_WIRE_VERSION must equal tensogram::WIRE_VERSION"
);

/// Bit of the flags of a data object frame (`tgm_frame_t::flags`): the
/// `szip_block_offsets` of its descriptor are exactly where the reference
/// sample intervals of the stream start.  Partial reads of an object without it
/// find the positions in the stream instead (see `plans/WIRE_FORMAT.md`
/// §6.5.7).  cbindgen emits this as a `#define` in the generated header.
///
/// Mirrored from `tensogram::wire::DataObjectFlags::SZIP_OFFSETS_EXACT` for
/// the same reason as `TGM_WIRE_VERSION`.
pub const TGM_FRAME_FLAG_SZIP_OFFSETS_EXACT: u16 = 4;
const _: () = assert!(
    TGM_FRAME_FLAG_SZIP_OFFSETS_EXACT == tensogram::wire::DataObjectFlags::SZIP_OFFSETS_EXACT,
    "TGM_FRAME_FLAG_SZIP_OFFSETS_EXACT must equal DataObjectFlags::SZIP_OFFSETS_EXACT"
);

// ---------------------------------------------------------------------------
// Error codes
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TgmError {
    Ok = 0,
    Framing = 1,
    Metadata = 2,
    Encoding = 3,
    Compression = 4,
    Object = 5,
    Io = 6,
    HashMismatch = 7,
    InvalidArg = 8,
    /// Returned by `tgm_*_iter_next` when iteration is exhausted.
    EndOfIter = 9,
    Remote = 10,
    /// Decode-time hash verification was requested but the frame's
    /// `HASH_PRESENT` flag is clear (see `plans/WIRE_FORMAT.md` §2.5).
    /// Distinct from `HashMismatch` — the digest didn't disagree;
    /// there was no digest recorded to compare against.  The
    /// offending object index is available through
    /// `tgm_last_error_object_index()` for the duration of the
    /// thread-local error.
    MissingHash = 11,
    /// Async task exceeded its deadline; the underlying tokio future
    /// was dropped at the next yield point.
    Timeout = 12,
    /// Async task observed its cancellation token fire before the
    /// future resolved.
    Cancelled = 13,
}

fn to_error_code(e: &TensogramError) -> TgmError {
    // Record the offending object index (if any) alongside the code, so
    // `tgm_last_error_object_index` can report it for the current last error.
    LAST_ERROR_OBJECT_INDEX.with(|c| c.set(error_object_index(e)));
    match e {
        TensogramError::Framing(_) => TgmError::Framing,
        TensogramError::Metadata(_) => TgmError::Metadata,
        TensogramError::Encoding(_) => TgmError::Encoding,
        TensogramError::Compression(_) => TgmError::Compression,
        TensogramError::Object(_) => TgmError::Object,
        TensogramError::Io(_) => TgmError::Io,
        TensogramError::HashMismatch { .. } => TgmError::HashMismatch,
        TensogramError::MissingHash { .. } => TgmError::MissingHash,
        TensogramError::Remote(_) => TgmError::Remote,
        // `TensogramError` is `#[non_exhaustive]` so future variants
        // can land without breaking this mapping at compile time.
        // Until a more specific FFI code is needed, route unknown
        // variants to the catch-all `Encoding` bucket — every
        // existing variant maps cleanly today, and any new variant
        // surfaces as a stable error code that callers can still
        // handle generically through `tgm_last_error()`.
        _ => TgmError::Encoding,
    }
}

// Thread-local storage for the last error message and the object index it
// refers to (e.g. the object whose inline hash was missing or mismatched), or
// -1 when the last error carries no object index.
thread_local! {
    static LAST_ERROR: std::cell::RefCell<Option<CString>> = const { std::cell::RefCell::new(None) };
    static LAST_ERROR_OBJECT_INDEX: std::cell::Cell<i64> = const { std::cell::Cell::new(-1) };
}

/// The 0-based object index carried by an error, or -1 if the variant has none
/// (or the index is unknown / out of `i64` range).
fn error_object_index(e: &TensogramError) -> i64 {
    let idx: Option<usize> = match e {
        TensogramError::HashMismatch { object_index, .. } => *object_index,
        TensogramError::MissingHash { object_index, .. } => Some(*object_index),
        _ => None,
    };
    idx.and_then(|i| i64::try_from(i).ok()).unwrap_or(-1)
}

fn set_last_error(msg: &str) {
    LAST_ERROR.with(|cell| {
        *cell.borrow_mut() = CString::new(msg).ok();
    });
    // A plain-string error carries no object index; clear it. Typed-error sites
    // call `to_error_code` immediately after, which records the real index.
    LAST_ERROR_OBJECT_INDEX.with(|c| c.set(-1));
}

/// Discard the thread-local last error, so [`tgm_last_error`] reports NULL.
///
/// Needed wherever "nothing went wrong" has to be observable *through the
/// error channel* rather than the return value — e.g. [`tgm_frame_iter_next`]
/// returns `false` both at a clean end and on a malformed frame, and callers
/// tell the two apart by whether a last error is set.
fn clear_last_error() {
    LAST_ERROR.with(|cell| {
        *cell.borrow_mut() = None;
    });
    LAST_ERROR_OBJECT_INDEX.with(|c| c.set(-1));
}

/// Returns a pointer to the last error message, or NULL if no error.
/// The pointer is valid until the next FFI call on the same thread.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_last_error() -> *const c_char {
    LAST_ERROR.with(|cell| {
        cell.borrow()
            .as_ref()
            .map(|s| s.as_ptr())
            .unwrap_or(ptr::null())
    })
}

/// Returns the 0-based object index the last error refers to — e.g. the object
/// whose inline hash was missing (`TGM_ERROR_MISSING_HASH`) or mismatched
/// (`TGM_ERROR_HASH_MISMATCH`) — or `-1` if there is no last error or it carries
/// no object index. Valid until the next FFI call on the same thread.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_last_error_object_index() -> i64 {
    LAST_ERROR_OBJECT_INDEX.with(std::cell::Cell::get)
}

// ---------------------------------------------------------------------------
// Slices from C pointers
// ---------------------------------------------------------------------------

/// Borrow `len` values of `T` from the pointer that a C caller passed as
/// `argument`.
///
/// NULL is accepted with `len == 0` only.  A size over `isize::MAX` bytes and
/// a misaligned pointer are refused: `slice::from_raw_parts` must not be given
/// either.
///
/// # Safety
///
/// A non-NULL, aligned `ptr` must point to `len` readable values that live and
/// stay unchanged for `'a`.
pub(crate) unsafe fn c_slice<'a, T>(
    ptr: *const T,
    len: usize,
    argument: &str,
) -> Result<&'a [T], String> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err(format!("{argument} is NULL but its length is {len}"));
    }
    if len
        .checked_mul(std::mem::size_of::<T>())
        .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return Err(format!(
            "length {len} of {argument} is more than isize::MAX bytes"
        ));
    }
    if !ptr.is_aligned() {
        return Err(format!(
            "{argument} is not aligned to {} bytes",
            std::mem::align_of::<T>()
        ));
    }
    Ok(unsafe { slice::from_raw_parts(ptr, len) })
}

/// [`c_slice`] for an argument of an FFI call: a refused one becomes the last
/// error, and the returned code is the one to hand back.
///
/// # Safety
///
/// As for [`c_slice`].
pub(crate) unsafe fn c_arg_slice<'a, T>(
    ptr: *const T,
    len: usize,
    argument: &str,
) -> Result<&'a [T], TgmError> {
    unsafe { c_slice(ptr, len, argument) }.map_err(|msg| {
        set_last_error(&msg);
        TgmError::InvalidArg
    })
}

// ---------------------------------------------------------------------------
// Byte buffer
// ---------------------------------------------------------------------------

/// An owned byte buffer returned by encode functions.
#[repr(C)]
pub struct TgmBytes {
    pub data: *mut u8,
    pub len: usize,
}

/// Mask-companion options for encode entry points (see
/// `plans/WIRE_FORMAT.md` §6.5 and `docs/src/guide/nan-inf-handling.md`).
/// Pass a pointer to this struct to opt into NaN / ±Inf substitution
/// with bitmask companion frames.
///
/// Each `*_mask_method` string is one of `"none"`, `"rle"`,
/// `"roaring"`, `"lz4"`, `"zstd"`, or `"blosc2"`; pass `NULL` to use
/// the library default (`"roaring"`).  Unknown names cause the
/// owning `tgm_*_with_options` call to return
/// [`TgmError::InvalidArg`] with a clear message via
/// [`tgm_last_error`].
///
/// `small_mask_threshold_bytes` is the byte-count below which mask
/// blobs are written as `"none"` regardless of the requested method
/// (auto-fallback).  Pass `0` to disable the fallback.  Negative
/// values use the library default (128).
#[repr(C)]
pub struct TgmEncodeMaskOptions {
    pub allow_nan: bool,
    pub allow_inf: bool,
    pub nan_mask_method: *const c_char,
    pub pos_inf_mask_method: *const c_char,
    pub neg_inf_mask_method: *const c_char,
    pub small_mask_threshold_bytes: isize,
}

/// Parse one of the optional C-string mask-method fields into a Rust
/// [`MaskMethod`].  Returns the caller-supplied default on `NULL`,
/// an `Err` naming the offending value (and accepted alternatives)
/// for invalid UTF-8 or unknown names.
///
/// # Safety
///
/// `ptr` must either be `NULL` or point to a NUL-terminated UTF-8
/// string with a valid Rust-bound lifetime.
unsafe fn parse_mask_method_cstr(
    ptr: *const c_char,
    default: MaskMethod,
) -> Result<MaskMethod, String> {
    if ptr.is_null() {
        return Ok(default);
    }
    let s = unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map_err(|_| "mask method name is not valid UTF-8".to_string())?;
    MaskMethod::from_name(s).map_err(|e| e.to_string())
}

/// Apply the optional [`TgmEncodeMaskOptions`] pointer to an
/// [`EncodeOptions`].  `NULL` is a no-op.  Returns an error message
/// (routed to [`set_last_error`] by the caller) when a method name
/// is invalid UTF-8 or unknown.
///
/// # Safety
///
/// `opts` must either be `NULL` or point to a valid
/// `TgmEncodeMaskOptions` whose `*_mask_method` fields satisfy
/// [`parse_mask_method_cstr`]'s safety contract.
unsafe fn apply_mask_options(
    encode_opts: &mut EncodeOptions,
    opts: *const TgmEncodeMaskOptions,
) -> Result<(), String> {
    if opts.is_null() {
        return Ok(());
    }
    let opts = unsafe { &*opts };
    encode_opts.allow_nan = opts.allow_nan;
    encode_opts.allow_inf = opts.allow_inf;
    encode_opts.nan_mask_method =
        unsafe { parse_mask_method_cstr(opts.nan_mask_method, MaskMethod::default())? };
    encode_opts.pos_inf_mask_method =
        unsafe { parse_mask_method_cstr(opts.pos_inf_mask_method, MaskMethod::default())? };
    encode_opts.neg_inf_mask_method =
        unsafe { parse_mask_method_cstr(opts.neg_inf_mask_method, MaskMethod::default())? };
    if opts.small_mask_threshold_bytes >= 0 {
        encode_opts.small_mask_threshold_bytes = opts.small_mask_threshold_bytes as usize;
    }
    Ok(())
}

/// Where to place the aggregate hash frame (cbindgen:
/// `tgm_aggregate_hash_policy`, variants `TGM_AGGREGATE_HASH_POLICY_*`).
///
/// Mirrors [`tensogram::AggregateHashPolicy`].  `AUTO` is the zero value, so a
/// zero-initialised [`TgmEncodeOptions`] asks the encoder to choose
/// (`HEADER` when buffering, `FOOTER` when streaming) — the same default the
/// Rust API has.
///
/// `HEADER` and `BOTH` are **buffered-mode only**: a streaming encoder writes
/// its header before any data object exists, so the per-object hashes are not
/// yet known.  [`tgm_streaming_encoder_create_with_encode_options`] rejects
/// them with `TGM_ERROR_ENCODING` and an explanatory
/// [`tgm_last_error`] message.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TgmAggregateHashPolicy {
    /// Encoder picks: buffered → header, streaming → footer.
    Auto = 0,
    /// Emit no aggregate hash frame.  Per-frame inline hash slots are
    /// unaffected.
    None = 1,
    /// Emit a `TGM_FRAME_TYPE_HEADER_HASH` frame.  Buffered mode only.
    Header = 2,
    /// Emit a `TGM_FRAME_TYPE_FOOTER_HASH` frame.  Valid in both modes.
    Footer = 3,
    /// Emit both a header and a footer hash frame carrying identical hash
    /// lists.  Buffered mode only.
    Both = 4,
}

/// The error text for an integer that is none of the constants it should be.
fn unknown_constant(argument: &str, value: i32, constants: &str) -> String {
    format!("invalid value {value} for {argument}: expected one of the {constants}* constants")
}

impl TgmAggregateHashPolicy {
    fn from_c(value: i32) -> Option<Self> {
        [
            Self::Auto,
            Self::None,
            Self::Header,
            Self::Footer,
            Self::Both,
        ]
        .into_iter()
        .find(|&p| p as i32 == value)
    }
}

impl From<TgmAggregateHashPolicy> for tensogram::AggregateHashPolicy {
    fn from(p: TgmAggregateHashPolicy) -> Self {
        match p {
            TgmAggregateHashPolicy::Auto => tensogram::AggregateHashPolicy::Auto,
            TgmAggregateHashPolicy::None => tensogram::AggregateHashPolicy::None,
            TgmAggregateHashPolicy::Header => tensogram::AggregateHashPolicy::Header,
            TgmAggregateHashPolicy::Footer => tensogram::AggregateHashPolicy::Footer,
            TgmAggregateHashPolicy::Both => tensogram::AggregateHashPolicy::Both,
        }
    }
}

/// Which codec implementation to use where both are compiled in (cbindgen:
/// `tgm_compression_backend`, variants `TGM_COMPRESSION_BACKEND_*`).
///
/// Mirrors [`tensogram::CompressionBackend`].  `AUTO` is the zero value:
/// consult `TENSOGRAM_COMPRESSION_BACKEND`, else the platform default (FFI on
/// native, pure-Rust on wasm32).  `FFI` and `PURE` are explicit overrides that
/// always win over the environment.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TgmCompressionBackend {
    /// Consult the environment, then the platform default.
    Auto = 0,
    /// Use the C FFI codecs (libaec for szip, libzstd for zstd).
    Ffi = 1,
    /// Use the pure-Rust codecs (tensogram-szip, ruzstd).
    Pure = 2,
}

impl TgmCompressionBackend {
    fn from_c(value: i32) -> Option<Self> {
        [Self::Auto, Self::Ffi, Self::Pure]
            .into_iter()
            .find(|&b| b as i32 == value)
    }
}

impl From<TgmCompressionBackend> for tensogram::CompressionBackend {
    fn from(b: TgmCompressionBackend) -> Self {
        match b {
            TgmCompressionBackend::Auto => tensogram::CompressionBackend::Auto,
            TgmCompressionBackend::Ffi => tensogram::CompressionBackend::Ffi,
            TgmCompressionBackend::Pure => tensogram::CompressionBackend::Pure,
        }
    }
}

/// The full encode-side option set (cbindgen: `TgmEncodeOptions`).
///
/// Supersedes [`TgmEncodeMaskOptions`], which stays for source compatibility:
/// it carries the same six mask fields **plus** the hash algorithm, where the
/// aggregate hash frame goes, and which codec backend to use.
///
/// Pass `NULL` to any `*_with_encode_options` entry point for the library
/// defaults; a zero-initialised struct means the same thing, because every
/// field's zero value *is* the default:
///
/// | field | `NULL` / zero | meaning |
/// |---|---|---|
/// | `hash` | NULL | no hashing (the FFI convention: name it to get it) |
/// | `aggregate_hash` | `TGM_AGGREGATE_HASH_POLICY_AUTO` | encoder picks the placement |
/// | `compression_backend` | `TGM_COMPRESSION_BACKEND_AUTO` | env, then platform default |
/// | `allow_nan` / `allow_inf` | `false` | non-finite input is a hard error |
/// | `*_mask_method` | NULL | the library default (`"roaring"`) |
/// | `small_mask_threshold_bytes` | negative | the library default (128) |
///
/// `aggregate_hash` and `compression_backend` are plain integers that take the
/// named constants; any other value is [`TgmError::InvalidArg`].
///
/// `hash` is `"xxh3"` (v3's only algorithm), `"none"`, or NULL; anything else
/// is [`TgmError::InvalidArg`].  Each `*_mask_method` is one of `"none"`,
/// `"rle"`, `"roaring"`, `"lz4"`, `"zstd"`, `"blosc2"`.
/// `small_mask_threshold_bytes` is the byte count below which mask blobs are
/// stored raw regardless of the requested method; `0` disables that
/// auto-fallback, negative values select the library default.
#[repr(C)]
pub struct TgmEncodeOptions {
    /// Hash algorithm name (`"xxh3"`, `"none"`) or NULL for no hashing.
    pub hash: *const c_char,
    /// Where to write the aggregate hash frame: one of the
    /// `TGM_AGGREGATE_HASH_POLICY_*` constants ([`TgmAggregateHashPolicy`]).
    /// Ignored when `hash` is NULL or `"none"` — there is nothing to
    /// aggregate.
    pub aggregate_hash: i32,
    /// Which codec implementation to prefer for szip / zstd: one of the
    /// `TGM_COMPRESSION_BACKEND_*` constants ([`TgmCompressionBackend`]).
    pub compression_backend: i32,
    /// Substitute NaN with `0.0` and record a bitmask companion frame.
    pub allow_nan: bool,
    /// Substitute `±Inf` with `0.0` and record per-sign bitmask companions.
    pub allow_inf: bool,
    /// Compression method for the NaN mask, or NULL for the default.
    pub nan_mask_method: *const c_char,
    /// Compression method for the `+Inf` mask, or NULL for the default.
    pub pos_inf_mask_method: *const c_char,
    /// Compression method for the `-Inf` mask, or NULL for the default.
    pub neg_inf_mask_method: *const c_char,
    /// Raw-storage threshold for mask blobs; `0` disables, negative = default.
    pub small_mask_threshold_bytes: isize,
}

/// Apply the optional [`TgmEncodeOptions`] pointer to an [`EncodeOptions`].
/// `NULL` is a no-op, leaving the caller's defaults in place.  Returns an
/// error message (routed to [`set_last_error`] by the caller) when the hash
/// algorithm or a mask method name is invalid UTF-8 or unknown, or a field
/// that takes constants holds some other integer.
///
/// # Safety
///
/// `opts` must either be `NULL` or point to a valid `TgmEncodeOptions` whose
/// string fields are NULL or NUL-terminated.
unsafe fn apply_encode_options(
    encode_opts: &mut EncodeOptions,
    opts: *const TgmEncodeOptions,
) -> Result<(), String> {
    let Some(opts) = (unsafe { opts.as_ref() }) else {
        return Ok(());
    };
    encode_opts.hashing = parse_hash_algo(opts.hash).map_err(|(_code, msg)| msg)?;
    encode_opts.aggregate_hash = TgmAggregateHashPolicy::from_c(opts.aggregate_hash)
        .ok_or_else(|| {
            unknown_constant(
                "options->aggregate_hash",
                opts.aggregate_hash,
                "TGM_AGGREGATE_HASH_POLICY_",
            )
        })?
        .into();
    encode_opts.compression_backend = TgmCompressionBackend::from_c(opts.compression_backend)
        .ok_or_else(|| {
            unknown_constant(
                "options->compression_backend",
                opts.compression_backend,
                "TGM_COMPRESSION_BACKEND_",
            )
        })?
        .into();
    encode_opts.allow_nan = opts.allow_nan;
    encode_opts.allow_inf = opts.allow_inf;
    encode_opts.nan_mask_method =
        unsafe { parse_mask_method_cstr(opts.nan_mask_method, MaskMethod::default())? };
    encode_opts.pos_inf_mask_method =
        unsafe { parse_mask_method_cstr(opts.pos_inf_mask_method, MaskMethod::default())? };
    encode_opts.neg_inf_mask_method =
        unsafe { parse_mask_method_cstr(opts.neg_inf_mask_method, MaskMethod::default())? };
    if opts.small_mask_threshold_bytes >= 0 {
        encode_opts.small_mask_threshold_bytes = opts.small_mask_threshold_bytes as usize;
    }
    Ok(())
}

/// Decode-side companion to [`TgmEncodeMaskOptions`].  Pass a pointer
/// to opt out of canonical NaN / Inf restoration.  Pass `NULL` for
/// the default `restore_non_finite = true`.
#[repr(C)]
pub struct TgmDecodeMaskOptions {
    pub restore_non_finite: bool,
}

/// Apply the optional [`TgmDecodeMaskOptions`] pointer to a
/// [`DecodeOptions`].  `NULL` is a no-op.
///
/// # Safety
///
/// `opts` must either be `NULL` or point to a valid
/// `TgmDecodeMaskOptions`.
unsafe fn apply_decode_mask_options(
    decode_opts: &mut DecodeOptions,
    opts: *const TgmDecodeMaskOptions,
) {
    if opts.is_null() {
        return;
    }
    let opts = unsafe { &*opts };
    decode_opts.restore_non_finite = opts.restore_non_finite;
}

/// Free a byte buffer returned by `tgm_encode`.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_bytes_free(buf: TgmBytes) {
    if !buf.data.is_null() {
        unsafe {
            drop(Vec::from_raw_parts(buf.data, buf.len, buf.len));
        }
    }
}

// ---------------------------------------------------------------------------
// Opaque handles
// ---------------------------------------------------------------------------

/// Decoded message: global metadata + decoded (descriptor, payload) pairs.
pub struct TgmMessage {
    global_metadata: GlobalMetadata,
    /// Each entry pairs a per-object descriptor with its decoded payload bytes.
    objects: Vec<(DataObjectDescriptor, Vec<u8>)>,
    /// Cached CStrings for dtype accessor returns (parallel to `objects`).
    dtype_strings: Vec<CString>,
    /// Cached CStrings for object type accessor returns.
    type_strings: Vec<CString>,
    /// Cached CStrings for byte order accessor returns.
    byte_order_strings: Vec<CString>,
    /// Cached CStrings for filter accessor returns.
    filter_strings: Vec<CString>,
    /// Cached CStrings for compression accessor returns.
    compression_strings: Vec<CString>,
    /// Cached CStrings for encoding accessor returns.
    encoding_strings: Vec<CString>,
    /// Cached CStrings for hash type accessor returns (None when no hash).
    hash_type_strings: Vec<Option<CString>>,
    /// Cached CStrings for hash value accessor returns (None when no hash).
    hash_value_strings: Vec<Option<CString>>,
    /// Per-object NaN / ±Inf bitmasks, populated only by
    /// [`tgm_decode_with_masks`].  Empty (`Vec::new()`) for every other
    /// decode entry point — the ordinary decode paths apply
    /// restoration in-place and never surface the raw masks.  When
    /// present, parallel to `objects`; each entry's three kinds are
    /// exposed through [`tgm_object_mask`] / [`tgm_object_has_masks`].
    object_masks: Vec<DecodedMaskSet>,
}

/// Metadata-only handle (no decoded payloads).
pub struct TgmMetadata {
    global_metadata: GlobalMetadata,
    /// Cache for string accessors (key → null-terminated value).
    cache: std::cell::RefCell<BTreeMap<String, CString>>,
    /// Append-only arena backing every borrowed [`TgmValue`] cursor handed to
    /// C by the `tgm_metadata_*` / `tgm_value_*` accessors.
    ///
    /// Handles are **borrowed** views: the caller never frees them. Each stored
    /// [`TgmValue`] borrows into `global_metadata` (never mutated or moved after
    /// construction) and holds a back-pointer to this handle so nested
    /// navigators can allocate arena-backed children. The arena is dropped
    /// together with `global_metadata` at `tgm_metadata_free`, so no stored
    /// handle can outlive the data it points at. Append-only (never cleared
    /// mid-life) so previously returned pointers stay valid.
    ///
    /// The `Box` is **not** redundant with the `Vec`'s own heap storage: the C
    /// API hands out raw `*const TgmValue` into these entries, so each element
    /// must keep a stable address across `Vec` reallocations. A `Vec<TgmValue>`
    /// would move its elements on growth and dangle every outstanding handle;
    /// boxing pins each cursor. Hence the `clippy::vec_box` allow.
    #[allow(clippy::vec_box)]
    value_arena: std::cell::RefCell<Vec<Box<TgmValue>>>,
}

/// File handle.
pub struct TgmFile {
    file: TensogramFile,
    /// Cached path string for `tgm_file_path`.
    path_string: CString,
}

/// Scan result: array of (offset, length) pairs.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct TgmScanEntry {
    pub offset: usize,
    pub length: usize,
}

/// Opaque handle for scan results.
pub struct TgmScanResult {
    entries: Vec<TgmScanEntry>,
}

/// Options controlling [`tgm_scan_with_options`] and
/// [`tgm_scan_file_with_options`].  Mirrors [`tensogram::ScanOptions`]
/// as a flat, C-visible POD so callers can build it on the stack.
///
/// Pass a `NULL` `TgmScanOptions*` to any `*_with_options` scanner to
/// use the library defaults (`bidirectional = true`,
/// `max_message_size = 4 GiB`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct TgmScanOptions {
    /// Enable the meet-in-the-middle (bidirectional) walk.  `false`
    /// forces the pure forward scan (still correct, no hop halving).
    pub bidirectional: bool,
    /// Upper bound on the `total_length` a postamble may advertise;
    /// anything larger is treated as corruption and the backward
    /// walker yields to the forward walker.  `0` selects the library
    /// default (4 GiB).
    pub max_message_size: u64,
}

/// Which non-finite bitmask kind to fetch from a mask-aware decode.
///
/// The constants for the `kind` argument of [`tgm_object_mask`].  Mirrors the
/// three slots of [`tensogram::DecodedMaskSet`] (`nan` / `pos_inf` /
/// `neg_inf`).  The accessor takes a plain integer and refuses any other
/// value.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TgmMaskKind {
    /// Positions that held `NaN` at encode time.
    Nan = 0,
    /// Positions that held `+∞` at encode time.
    PosInf = 1,
    /// Positions that held `−∞` at encode time.
    NegInf = 2,
}

impl TgmMaskKind {
    fn from_c(value: i32) -> Option<Self> {
        [Self::Nan, Self::PosInf, Self::NegInf]
            .into_iter()
            .find(|&k| k as i32 == value)
    }
}

// ---------------------------------------------------------------------------
// JSON deserialization helpers for the encode API
// ---------------------------------------------------------------------------

/// Intermediate struct used to parse the flat JSON provided to `tgm_encode`.
///
/// The caller passes a single JSON object that contains both global metadata
/// fields (any application-specific namespaced keys such as `"mars"`) and a
/// `"descriptors"` array of per-object descriptor objects.
///
/// A legacy `"version"` field is tolerated (parsed and then discarded); the
/// wire-format version lives in the preamble (see
/// `plans/WIRE_FORMAT.md` §3) and is not settable by callers.
#[derive(serde::Deserialize)]
struct EncodeJson {
    /// Legacy field: pre-0.17 callers wrote `{"version": 3, …}`.  v3
    /// ignores the value — it's parsed solely so the JSON schema stays
    /// backwards-compatible for third-party tools.  `None` means the
    /// modern, free-form schema was used.
    #[serde(default)]
    version: Option<u16>,
    #[serde(default)]
    descriptors: Vec<DataObjectDescriptor>,
    /// Per-object metadata array (one entry per data object).
    #[serde(default)]
    base: Vec<BTreeMap<String, serde_json::Value>>,
    /// All remaining top-level keys become `GlobalMetadata::extra`.
    #[serde(flatten)]
    extra: BTreeMap<String, serde_json::Value>,
}

/// `serde_json::from_str` for metadata and descriptor JSON.
///
/// An integer literal that fits neither `i64` nor `u64` is refused: serde_json
/// would make a float of it, which no longer is the number that was given.  A
/// literal with a `.` or an exponent is a float and stays one.
pub(crate) fn from_json_str<'a, T: serde::Deserialize<'a>>(json: &'a str) -> serde_json::Result<T> {
    if let Some(literal) = integer_out_of_range(json) {
        return Err(serde::de::Error::custom(format!(
            "integer {literal} is outside the range from {} to {}",
            i64::MIN,
            u64::MAX
        )));
    }
    serde_json::from_str(json)
}

/// The first integer literal of `json`, outside its strings, that fits neither
/// `i64` nor `u64`.
fn integer_out_of_range(json: &str) -> Option<&str> {
    let bytes = json.as_bytes();
    let mut at = 0;
    let mut in_string = false;
    while at < bytes.len() {
        let byte = bytes[at];
        if in_string {
            match byte {
                b'\\' => at += 1,
                b'"' => in_string = false,
                _ => {}
            }
        } else if byte == b'"' {
            in_string = true;
        } else if byte == b'-' || byte.is_ascii_digit() {
            let length = bytes[at..]
                .iter()
                .take_while(|b| matches!(b, b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E'))
                .count();
            let number = &json[at..at + length];
            let digits = number.strip_prefix('-').unwrap_or(number);
            if !digits.is_empty()
                && digits.bytes().all(|b| b.is_ascii_digit())
                && number.parse::<i64>().is_err()
                && number.parse::<u64>().is_err()
            {
                return Some(number);
            }
            at += length;
            continue;
        }
        at += 1;
    }
    None
}

/// Convert a `serde_json::Value` to a `ciborium::Value` for storage in
/// `GlobalMetadata::extra`.
pub(crate) fn json_to_cbor(v: serde_json::Value) -> ciborium::Value {
    match v {
        serde_json::Value::Null => ciborium::Value::Null,
        serde_json::Value::Bool(b) => ciborium::Value::Bool(b),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                ciborium::Value::Integer(i.into())
            } else if let Some(u) = n.as_u64() {
                // Above i64::MAX: the f64 fallback would lose precision.
                ciborium::Value::Integer(u.into())
            } else if let Some(f) = n.as_f64() {
                ciborium::Value::Float(f)
            } else {
                ciborium::Value::Null
            }
        }
        serde_json::Value::String(s) => ciborium::Value::Text(s),
        serde_json::Value::Array(arr) => {
            ciborium::Value::Array(arr.into_iter().map(json_to_cbor).collect())
        }
        serde_json::Value::Object(map) => ciborium::Value::Map(
            map.into_iter()
                .map(|(k, v)| (ciborium::Value::Text(k), json_to_cbor(v)))
                .collect(),
        ),
    }
}

/// Parse the flat JSON blob into a `GlobalMetadata` and a list of
/// `DataObjectDescriptor`s.
///
/// The `"descriptors"` and `"base"` keys are consumed; all remaining
/// keys — including a legacy top-level `"version"` — are forwarded
/// into `GlobalMetadata::extra` as CBOR values.  The wire-format
/// version itself lives in the preamble (see `plans/WIRE_FORMAT.md`
/// §§3, 6.1); a caller-supplied `version` is treated as a free-form
/// annotation, matching the Python / TypeScript / Rust-core contract.
/// On key collision with an explicit `"_extra_"` / `"extra"` entry,
/// the explicit entry wins — "explicit beats implicit".
fn parse_encode_json(
    json_str: &str,
) -> Result<(GlobalMetadata, Vec<DataObjectDescriptor>), String> {
    let parsed: EncodeJson =
        from_json_str(json_str).map_err(|e| format!("failed to parse metadata JSON: {e}"))?;

    let cbor_base: Vec<BTreeMap<String, ciborium::Value>> = parsed
        .base
        .into_iter()
        .map(|entry| {
            entry
                .into_iter()
                .map(|(k, v)| (k, json_to_cbor(v)))
                .collect()
        })
        .collect();

    // Validate: no _reserved_ keys in base entries (library-managed namespace)
    for (i, entry) in cbor_base.iter().enumerate() {
        if entry.contains_key(RESERVED_KEY) {
            return Err(format!(
                "base[{i}] must not contain '{RESERVED_KEY}' key — the encoder populates it"
            ));
        }
    }

    let cbor_extra = merge_flattened_extras_with_version(parsed.extra, parsed.version)?;

    let global_metadata = GlobalMetadata {
        base: cbor_base,
        extra: cbor_extra,
        ..Default::default()
    };

    Ok((global_metadata, parsed.descriptors))
}

/// Merge a flattened-catch-all JSON map and an optional legacy
/// `version` integer into a single `_extra_` CBOR map under the
/// free-form contract.
///
/// The `#[serde(flatten)]` catch-all sees any explicit
/// `"_extra_"` / `"extra"` the caller supplied as just another
/// top-level key.  To match the Python / TypeScript / Rust-core
/// contract, we pull the explicit section out *first* and use it as
/// the authoritative source; every other flattened key becomes a
/// free-form entry that only fills slots the explicit section did
/// not already claim.  `version` is handled the same way —
/// `explicit beats implicit`.
///
/// The `"extra"` convenience alias (no underscores) is accepted for
/// parity with the Python binding, which has supported both
/// spellings since the 0.6 metadata refactor.  Using both is an
/// error (ambiguous).
fn merge_flattened_extras_with_version(
    mut flattened: BTreeMap<String, serde_json::Value>,
    legacy_version: Option<u16>,
) -> Result<BTreeMap<String, ciborium::Value>, String> {
    fn take_extra_map(
        flattened: &mut BTreeMap<String, serde_json::Value>,
        key: &str,
    ) -> Result<Option<BTreeMap<String, serde_json::Value>>, String> {
        match flattened.remove(key) {
            None => Ok(None),
            Some(serde_json::Value::Object(map)) => Ok(Some(map.into_iter().collect())),
            Some(_) => Err(format!(
                "'{key}' must be a JSON object when supplied at the top level"
            )),
        }
    }

    let under = take_extra_map(&mut flattened, "_extra_")?;
    let plain = take_extra_map(&mut flattened, "extra")?;
    let explicit_extra = match (under, plain) {
        (Some(_), Some(_)) => {
            return Err(
                "both '_extra_' and 'extra' supplied at the top level — choose one".to_string(),
            );
        }
        (Some(m), None) | (None, Some(m)) => m,
        (None, None) => BTreeMap::new(),
    };

    let mut cbor_extra: BTreeMap<String, ciborium::Value> = explicit_extra
        .into_iter()
        .map(|(k, v)| (k, json_to_cbor(v)))
        .collect();
    for (k, v) in flattened {
        // Explicit `_extra_` beats implicit free-form top-level keys
        // on collision (explicit beats implicit).
        cbor_extra.entry(k).or_insert_with(|| json_to_cbor(v));
    }
    if let Some(v) = legacy_version {
        cbor_extra
            .entry("version".to_string())
            .or_insert_with(|| ciborium::Value::Integer(u64::from(v).into()));
    }
    Ok(cbor_extra)
}

// ---------------------------------------------------------------------------
// Message cache builder
// ---------------------------------------------------------------------------

/// Pre-built CString caches for all descriptor string fields.
struct MessageCaches {
    dtype_strings: Vec<CString>,
    type_strings: Vec<CString>,
    byte_order_strings: Vec<CString>,
    filter_strings: Vec<CString>,
    compression_strings: Vec<CString>,
    encoding_strings: Vec<CString>,
    hash_type_strings: Vec<Option<CString>>,
    hash_value_strings: Vec<Option<CString>>,
}

/// Extract each data-object frame's inline hash slot from a
/// single-message wire buffer, via the cheap
/// [`tensogram::framing::data_object_inline_hashes`] walker.
///
/// Returns one entry per `NTensorFrame` in emission order:
/// `Some(digest)` when the slot is populated, `None` when it
/// is zero (message-level `HASHES_PRESENT = 0`, or the frame
/// wasn't hashed).  Returns an empty `Vec` if the buffer
/// doesn't contain a parseable message — the preceding
/// `decode()` in every FFI caller will already have surfaced
/// any structural error.
///
/// Cheaper than going through `decode_message` because it
/// parses only frame headers, not CBOR descriptors.  Matters
/// for messages with thousands of objects where we'd otherwise
/// pay a CBOR-parse hit just to locate each inline slot.
fn extract_inline_hashes(buf: &[u8]) -> Vec<Option<u64>> {
    use tensogram::framing::{data_object_inline_hashes, scan};

    let messages = scan(buf);
    let Some(&(msg_off, msg_len)) = messages.first() else {
        return Vec::new();
    };
    let msg = &buf[msg_off..msg_off + msg_len];
    data_object_inline_hashes(msg).unwrap_or_default()
}

/// Build all CString caches from the object descriptors and
/// inline hash slots.
///
/// `inline_hashes` is expected to be either empty (no hash data
/// available — every per-object entry becomes `None`) or the
/// same length as `objects`.  A longer or shorter slice is
/// silently truncated / padded with `None` to match `objects`.
fn build_message_caches(
    objects: &[(DataObjectDescriptor, Vec<u8>)],
    inline_hashes: &[Option<u64>],
) -> MessageCaches {
    let dtype_strings = objects
        .iter()
        .map(|(desc, _)| CString::new(desc.dtype.to_string()).unwrap_or_default())
        .collect();
    let type_strings = objects
        .iter()
        .map(|(desc, _)| CString::new(desc.obj_type.as_str()).unwrap_or_default())
        .collect();
    let byte_order_strings = objects
        .iter()
        .map(|(desc, _)| {
            let s = match desc.byte_order {
                tensogram::ByteOrder::Big => "big",
                tensogram::ByteOrder::Little => "little",
            };
            CString::new(s).unwrap_or_default()
        })
        .collect();
    let filter_strings = objects
        .iter()
        .map(|(desc, _)| CString::new(desc.filter.as_str()).unwrap_or_default())
        .collect();
    let compression_strings = objects
        .iter()
        .map(|(desc, _)| CString::new(desc.compression.as_str()).unwrap_or_default())
        .collect();
    let encoding_strings = objects
        .iter()
        .map(|(desc, _)| CString::new(desc.encoding.as_str()).unwrap_or_default())
        .collect();

    // v3: per-object hash lives in the frame footer's inline slot
    // (see `plans/WIRE_FORMAT.md` §2.4).  When the caller has
    // computed the inline slots, surface them through the two
    // existing accessors; otherwise keep the entries `None`.
    let hash_type_strings: Vec<Option<CString>> = (0..objects.len())
        .map(|i| {
            inline_hashes
                .get(i)
                .and_then(|h| h.as_ref())
                .map(|_| CString::new("xxh3").unwrap_or_default())
        })
        .collect();
    let hash_value_strings: Vec<Option<CString>> = (0..objects.len())
        .map(|i| {
            inline_hashes
                .get(i)
                .and_then(|h| h.as_ref())
                .map(|digest| CString::new(format!("{digest:016x}")).unwrap_or_default())
        })
        .collect();

    MessageCaches {
        dtype_strings,
        type_strings,
        byte_order_strings,
        filter_strings,
        compression_strings,
        encoding_strings,
        hash_type_strings,
        hash_value_strings,
    }
}

// ---------------------------------------------------------------------------
// Shared encode argument parsing
// ---------------------------------------------------------------------------

/// Parsed and validated arguments shared by `tgm_encode` and `tgm_file_append`.
struct ParsedEncode<'a> {
    global_metadata: GlobalMetadata,
    descriptors: Vec<DataObjectDescriptor>,
    data_slices: Vec<&'a [u8]>,
    options: EncodeOptions,
}

/// Parse the hash algorithm from a nullable C string pointer.
///
/// Returns `Ok(false)` when the pointer is null (the C-FFI
/// convention: `hash_algo = NULL` means "no hashing"), `Ok(true)`
/// when the caller named the canonical algorithm `"xxh3"`,
/// `Ok(false)` for the explicit `"none"`, and `Err((code, message))`
/// on parse failure.
///
/// **Important — diverges from the Rust API default.** The Rust
/// [`tensogram::parse_hash_name`] helper treats `None` as "use the
/// default = hashing on", which matches `EncodeOptions::default()`.
/// The FFI keeps the v2 convention `NULL → off` because the C-call
/// idiom is "if you want a feature, name it; if you don't, pass
/// NULL" and the FFI's `tgm_encode_*` functions always require an
/// explicit `hash_algo` argument anyway.
pub(crate) fn parse_hash_algo(hash_algo: *const c_char) -> Result<bool, (TgmError, String)> {
    if hash_algo.is_null() {
        return Ok(false);
    }
    let s = unsafe { CStr::from_ptr(hash_algo) }.to_str().map_err(|_| {
        (
            TgmError::InvalidArg,
            "invalid UTF-8 in hash_algo".to_string(),
        )
    })?;
    parse_hash_name(Some(s)).map_err(|e| (TgmError::InvalidArg, e.to_string()))
}

/// Collect data slices from parallel C arrays with null-pointer validation.
///
/// # Safety
///
/// `data_ptrs` and `data_lens` must point to valid arrays of at least
/// `num_objects` elements. Each `data_ptrs[i]` must be valid for
/// `data_lens[i]` bytes (or may be null only when `data_lens[i] == 0`).
unsafe fn collect_data_slices<'a>(
    data_ptrs: *const *const u8,
    data_lens: *const usize,
    num_objects: usize,
) -> Result<Vec<&'a [u8]>, (TgmError, String)> {
    let invalid = |msg| (TgmError::InvalidArg, msg);
    let ptrs = unsafe { c_slice(data_ptrs, num_objects, "data_ptrs") }.map_err(invalid)?;
    let lens = unsafe { c_slice(data_lens, num_objects, "data_lens") }.map_err(invalid)?;
    ptrs.iter()
        .zip(lens)
        .enumerate()
        .map(|(i, (&p, &l))| unsafe { c_slice(p, l, &format!("data_ptrs[{i}]")) }.map_err(invalid))
        .collect()
}

/// Parse and validate the common arguments for `tgm_encode` / `tgm_file_append`.
///
/// # Safety
///
/// All pointer arguments must satisfy the same contracts as the public FFI
/// functions that delegate to this helper.
unsafe fn parse_encode_args<'a>(
    json_str: &str,
    data_ptrs: *const *const u8,
    data_lens: *const usize,
    num_objects: usize,
    hash_algo: *const c_char,
    threads: u32,
) -> Result<ParsedEncode<'a>, (TgmError, String)> {
    let (global_metadata, descriptors) =
        parse_encode_json(json_str).map_err(|e| (TgmError::Metadata, e))?;

    if descriptors.len() != num_objects {
        return Err((
            TgmError::InvalidArg,
            format!(
                "descriptors array length {} does not match num_objects {}",
                descriptors.len(),
                num_objects
            ),
        ));
    }

    let data_slices = unsafe { collect_data_slices(data_ptrs, data_lens, num_objects) }?;
    let hashing = parse_hash_algo(hash_algo)?;
    let options = EncodeOptions {
        hashing,
        threads,
        ..Default::default()
    };

    Ok(ParsedEncode {
        global_metadata,
        descriptors,
        data_slices,
        options,
    })
}

// ---------------------------------------------------------------------------
// Encode
// ---------------------------------------------------------------------------

/// Encode a Tensogram message from JSON metadata and raw data slices.
///
/// `metadata_json`: null-terminated UTF-8 JSON string with:
///   - `"descriptors"` (array of per-object descriptor objects, required)
///   - `"base"` (array of per-object application metadata, optional)
///   - any other top-level keys (e.g. `"mars"`) flow into `_extra_`
///
/// A legacy `"version"` top-level field is tolerated and silently
/// discarded — the wire-format version lives in the preamble, not in
/// the CBOR metadata frame (see `plans/WIRE_FORMAT.md` §§3, 6.1).
///
/// `data_ptrs` / `data_lens`: arrays of length `num_objects`, raw bytes per object.
///
/// `hash_algo`: null-terminated string ("xxh3") or NULL for no hash.
///
/// On success returns `TgmError::Ok` and fills `out` with the encoded bytes.
/// The caller must free `out` with `tgm_bytes_free`.
///
/// 0.17+: encode rejects non-finite values (NaN / ±Inf) by default.
/// Use [`tgm_encode_with_options`] with a
/// [`TgmEncodeMaskOptions`] pointer (`allow_nan` / `allow_inf`) to
/// opt into NaN / Inf substitution with bitmask companion frames;
/// this entry point always uses the default reject policy.
///
/// Each data buffer is row-major (C order) for the `shape` of its descriptor,
/// with its bytes already in `byte_order`; `strides` are in elements.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_encode(
    metadata_json: *const c_char,
    data_ptrs: *const *const u8,
    data_lens: *const usize,
    num_objects: usize,
    hash_algo: *const c_char,
    threads: u32,
    out: *mut TgmBytes,
) -> TgmError {
    if metadata_json.is_null() || out.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }

    let json_str = match unsafe { CStr::from_ptr(metadata_json) }.to_str() {
        Ok(s) => s,
        Err(e) => {
            set_last_error(&format!("invalid UTF-8 in metadata_json: {e}"));
            return TgmError::InvalidArg;
        }
    };

    let parsed = match unsafe {
        parse_encode_args(
            json_str,
            data_ptrs,
            data_lens,
            num_objects,
            hash_algo,
            threads,
        )
    } {
        Ok(p) => p,
        Err((code, msg)) => {
            set_last_error(&msg);
            return code;
        }
    };

    // Build (descriptor, data) pairs for the encode API
    let pairs: Vec<(&DataObjectDescriptor, &[u8])> = parsed
        .descriptors
        .iter()
        .zip(parsed.data_slices.iter())
        .map(|(d, s)| (d, *s))
        .collect();

    match encode(&parsed.global_metadata, &pairs, &parsed.options) {
        Ok(bytes) => {
            // Rebuild via boxed slice to guarantee capacity == len for tgm_bytes_free.
            let mut bytes = bytes.into_boxed_slice().into_vec();
            let result = TgmBytes {
                data: bytes.as_mut_ptr(),
                len: bytes.len(),
            };
            std::mem::forget(bytes); // ownership transferred to C
            unsafe {
                *out = result;
            }
            TgmError::Ok
        }
        Err(e) => {
            set_last_error(&e.to_string());
            to_error_code(&e)
        }
    }
}

/// Encode with explicit NaN / Inf mask-companion options.
///
/// Like [`tgm_encode`] but takes a [`TgmEncodeMaskOptions`] pointer
/// (nullable — `NULL` behaves like [`tgm_encode`]'s default reject
/// policy).  All other arguments are identical.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn tgm_encode_with_options(
    metadata_json: *const c_char,
    data_ptrs: *const *const u8,
    data_lens: *const usize,
    num_objects: usize,
    hash_algo: *const c_char,
    threads: u32,
    mask_options: *const TgmEncodeMaskOptions,
    out: *mut TgmBytes,
) -> TgmError {
    if metadata_json.is_null() || out.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }

    let json_str = match unsafe { CStr::from_ptr(metadata_json) }.to_str() {
        Ok(s) => s,
        Err(e) => {
            set_last_error(&format!("invalid UTF-8 in metadata_json: {e}"));
            return TgmError::InvalidArg;
        }
    };

    let mut parsed = match unsafe {
        parse_encode_args(
            json_str,
            data_ptrs,
            data_lens,
            num_objects,
            hash_algo,
            threads,
        )
    } {
        Ok(p) => p,
        Err((code, msg)) => {
            set_last_error(&msg);
            return code;
        }
    };
    if let Err(msg) = unsafe { apply_mask_options(&mut parsed.options, mask_options) } {
        set_last_error(&msg);
        return TgmError::InvalidArg;
    }

    let pairs: Vec<(&DataObjectDescriptor, &[u8])> = parsed
        .descriptors
        .iter()
        .zip(parsed.data_slices.iter())
        .map(|(d, s)| (d, *s))
        .collect();

    match encode(&parsed.global_metadata, &pairs, &parsed.options) {
        Ok(bytes) => {
            let mut bytes = bytes.into_boxed_slice().into_vec();
            let result = TgmBytes {
                data: bytes.as_mut_ptr(),
                len: bytes.len(),
            };
            std::mem::forget(bytes);
            unsafe {
                *out = result;
            }
            TgmError::Ok
        }
        Err(e) => {
            set_last_error(&e.to_string());
            to_error_code(&e)
        }
    }
}

/// Encode with the full [`TgmEncodeOptions`] set.
///
/// Like [`tgm_encode_with_options`], but the option struct also carries the
/// hash algorithm, the aggregate-hash placement and the compression backend —
/// so there is no separate `hash_algo` argument here; put the algorithm name
/// in `options->hash`.  `NULL` options behave exactly like [`tgm_encode`] with
/// a NULL `hash_algo`: no hashing, `AUTO` placement, `AUTO` backend,
/// non-finite input rejected.
///
/// On success returns `TGM_ERROR_OK` and fills `out` with the encoded bytes,
/// which the caller frees with [`tgm_bytes_free`].
#[unsafe(no_mangle)]
pub extern "C" fn tgm_encode_with_encode_options(
    metadata_json: *const c_char,
    data_ptrs: *const *const u8,
    data_lens: *const usize,
    num_objects: usize,
    threads: u32,
    options: *const TgmEncodeOptions,
    out: *mut TgmBytes,
) -> TgmError {
    if metadata_json.is_null() || out.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }

    let json_str = match unsafe { CStr::from_ptr(metadata_json) }.to_str() {
        Ok(s) => s,
        Err(e) => {
            set_last_error(&format!("invalid UTF-8 in metadata_json: {e}"));
            return TgmError::InvalidArg;
        }
    };

    // The hash algorithm now travels inside `options`; pass NULL to the
    // shared parser and let `apply_encode_options` set `hashing`.
    let mut parsed = match unsafe {
        parse_encode_args(
            json_str,
            data_ptrs,
            data_lens,
            num_objects,
            ptr::null(),
            threads,
        )
    } {
        Ok(p) => p,
        Err((code, msg)) => {
            set_last_error(&msg);
            return code;
        }
    };
    if let Err(msg) = unsafe { apply_encode_options(&mut parsed.options, options) } {
        set_last_error(&msg);
        return TgmError::InvalidArg;
    }

    let pairs: Vec<(&DataObjectDescriptor, &[u8])> = parsed
        .descriptors
        .iter()
        .zip(parsed.data_slices.iter())
        .map(|(d, s)| (d, *s))
        .collect();

    match encode(&parsed.global_metadata, &pairs, &parsed.options) {
        Ok(bytes) => {
            let mut bytes = bytes.into_boxed_slice().into_vec();
            let result = TgmBytes {
                data: bytes.as_mut_ptr(),
                len: bytes.len(),
            };
            std::mem::forget(bytes);
            unsafe {
                *out = result;
            }
            TgmError::Ok
        }
        Err(e) => {
            set_last_error(&e.to_string());
            to_error_code(&e)
        }
    }
}

/// Decode with explicit NaN / Inf restoration options.
///
/// Like [`tgm_decode`] but takes a [`TgmDecodeMaskOptions`] pointer
/// (nullable — `NULL` behaves like [`tgm_decode`]'s default
/// `restore_non_finite = true`).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn tgm_decode_with_options(
    buf: *const u8,
    buf_len: usize,
    native_byte_order: i32,
    threads: u32,
    verify_hash: i32,
    mask_options: *const TgmDecodeMaskOptions,
    out: *mut *mut TgmMessage,
) -> TgmError {
    if buf.is_null() || out.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }

    let data = match unsafe { c_arg_slice(buf, buf_len, "buf") } {
        Ok(s) => s,
        Err(code) => return code,
    };
    let mut options = DecodeOptions {
        native_byte_order: native_byte_order != 0,
        threads,
        verify_hash: verify_hash != 0,
        ..Default::default()
    };
    unsafe { apply_decode_mask_options(&mut options, mask_options) };

    match decode(data, &options) {
        Ok((global_metadata, objects)) => {
            let inline_hashes = extract_inline_hashes(data);
            let caches = build_message_caches(&objects, &inline_hashes);
            let msg = Box::new(TgmMessage {
                global_metadata,
                objects,
                dtype_strings: caches.dtype_strings,
                type_strings: caches.type_strings,
                byte_order_strings: caches.byte_order_strings,
                filter_strings: caches.filter_strings,
                compression_strings: caches.compression_strings,
                encoding_strings: caches.encoding_strings,
                hash_type_strings: caches.hash_type_strings,
                hash_value_strings: caches.hash_value_strings,
                object_masks: Vec::new(),
            });
            unsafe {
                *out = Box::into_raw(msg);
            }
            TgmError::Ok
        }
        Err(e) => {
            set_last_error(&e.to_string());
            to_error_code(&e)
        }
    }
}

/// Streaming-encoder constructor with NaN / Inf mask-companion options.
///
/// Like [`tgm_streaming_encoder_create`] but takes a
/// [`TgmEncodeMaskOptions`] pointer.  `NULL` behaves like the default
/// reject policy.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn tgm_streaming_encoder_create_with_options(
    path: *const c_char,
    metadata_json: *const c_char,
    hash_algo: *const c_char,
    threads: u32,
    mask_options: *const TgmEncodeMaskOptions,
    out: *mut *mut TgmStreamingEncoder,
) -> TgmError {
    // Delegate to the existing tgm_streaming_encoder_create for the
    // validation + file-creation side-effects, then — if that
    // succeeded AND the caller passed a non-NULL mask_options — no
    // further adjustment is needed because the encoder has been
    // constructed with default options.  For an opt-in mask-aware
    // encoder we take a direct path through StreamingEncoder::new
    // with the full options set.
    //
    // Rationale for the direct path: the library-level EncodeOptions
    // is snapshotted at construction in StreamingEncoder, so we can't
    // retrofit mask options after the fact.  We therefore replicate
    // the existing validation + open logic here, pointer-for-pointer.
    if path.is_null() || metadata_json.is_null() || out.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }
    let path_str = match unsafe { CStr::from_ptr(path) }.to_str() {
        Ok(s) => s,
        Err(e) => {
            set_last_error(&format!("invalid UTF-8 in path: {e}"));
            return TgmError::InvalidArg;
        }
    };
    let json_str = match unsafe { CStr::from_ptr(metadata_json) }.to_str() {
        Ok(s) => s,
        Err(e) => {
            set_last_error(&format!("invalid UTF-8 in metadata_json: {e}"));
            return TgmError::InvalidArg;
        }
    };
    let global_metadata = match parse_streaming_metadata_json(json_str) {
        Ok(m) => m,
        Err(e) => {
            set_last_error(&e);
            return TgmError::Metadata;
        }
    };
    let hashing = match parse_hash_algo(hash_algo) {
        Ok(b) => b,
        Err((code, msg)) => {
            set_last_error(&msg);
            return code;
        }
    };
    let file = match std::fs::File::create(path_str) {
        Ok(f) => f,
        Err(e) => {
            set_last_error(&e.to_string());
            return TgmError::Io;
        }
    };
    let mut options = EncodeOptions {
        hashing,
        threads,
        ..Default::default()
    };
    if let Err(msg) = unsafe { apply_mask_options(&mut options, mask_options) } {
        set_last_error(&msg);
        return TgmError::InvalidArg;
    }
    let writer = std::io::BufWriter::new(file);
    match StreamingEncoder::new(writer, &global_metadata, &options) {
        Ok(enc) => {
            let handle = Box::new(TgmStreamingEncoder { inner: Some(enc) });
            unsafe {
                *out = Box::into_raw(handle);
            }
            TgmError::Ok
        }
        Err(e) => {
            set_last_error(&e.to_string());
            to_error_code(&e)
        }
    }
}

/// Streaming-encoder constructor taking the full [`TgmEncodeOptions`] set.
///
/// Like [`tgm_streaming_encoder_create_with_options`], but the option struct
/// also carries the hash algorithm, the aggregate-hash placement and the
/// compression backend, so there is no separate `hash_algo` argument.  `NULL`
/// options behave like [`tgm_streaming_encoder_create`] with a NULL
/// `hash_algo`.
///
/// `TGM_AGGREGATE_HASH_POLICY_HEADER` and `..._BOTH` are rejected here with
/// `TGM_ERROR_ENCODING`: a streaming writer emits its header before any data
/// object exists, so the per-object hashes are not yet known.  Use `AUTO`
/// (which resolves to the footer when streaming) or `FOOTER`.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_streaming_encoder_create_with_encode_options(
    path: *const c_char,
    metadata_json: *const c_char,
    threads: u32,
    options: *const TgmEncodeOptions,
    out: *mut *mut TgmStreamingEncoder,
) -> TgmError {
    if path.is_null() || metadata_json.is_null() || out.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }
    let path_str = match unsafe { CStr::from_ptr(path) }.to_str() {
        Ok(s) => s,
        Err(e) => {
            set_last_error(&format!("invalid UTF-8 in path: {e}"));
            return TgmError::InvalidArg;
        }
    };
    let json_str = match unsafe { CStr::from_ptr(metadata_json) }.to_str() {
        Ok(s) => s,
        Err(e) => {
            set_last_error(&format!("invalid UTF-8 in metadata_json: {e}"));
            return TgmError::InvalidArg;
        }
    };
    let global_metadata = match parse_streaming_metadata_json(json_str) {
        Ok(m) => m,
        Err(e) => {
            set_last_error(&e);
            return TgmError::Metadata;
        }
    };
    // Parse the option *names* before creating the file, so a typo'd hash
    // algorithm or mask method cannot truncate an existing one.  Whether the
    // aggregate-hash placement is legal in streaming mode stays core's call
    // (`StreamingEncoder::new`), so that rule has one home.
    let mut encode_options = EncodeOptions {
        threads,
        hashing: false,
        ..Default::default()
    };
    if let Err(msg) = unsafe { apply_encode_options(&mut encode_options, options) } {
        set_last_error(&msg);
        return TgmError::InvalidArg;
    }
    let file = match std::fs::File::create(path_str) {
        Ok(f) => f,
        Err(e) => {
            set_last_error(&e.to_string());
            return TgmError::Io;
        }
    };
    let writer = std::io::BufWriter::new(file);
    match StreamingEncoder::new(writer, &global_metadata, &encode_options) {
        Ok(enc) => {
            let handle = Box::new(TgmStreamingEncoder { inner: Some(enc) });
            unsafe {
                *out = Box::into_raw(handle);
            }
            TgmError::Ok
        }
        Err(e) => {
            set_last_error(&e.to_string());
            to_error_code(&e)
        }
    }
}

/// Append a message to a file with explicit NaN / Inf mask-companion options.
///
/// Like [`tgm_file_append`] but takes a [`TgmEncodeMaskOptions`]
/// pointer.  `NULL` behaves like the default reject policy.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn tgm_file_append_with_options(
    file: *mut TgmFile,
    metadata_json: *const c_char,
    data_ptrs: *const *const u8,
    data_lens: *const usize,
    num_objects: usize,
    hash_algo: *const c_char,
    threads: u32,
    mask_options: *const TgmEncodeMaskOptions,
) -> TgmError {
    if file.is_null() || metadata_json.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }
    let json_str = match unsafe { CStr::from_ptr(metadata_json) }.to_str() {
        Ok(s) => s,
        Err(e) => {
            set_last_error(&format!("invalid UTF-8 in metadata_json: {e}"));
            return TgmError::InvalidArg;
        }
    };
    let mut parsed = match unsafe {
        parse_encode_args(
            json_str,
            data_ptrs,
            data_lens,
            num_objects,
            hash_algo,
            threads,
        )
    } {
        Ok(p) => p,
        Err((code, msg)) => {
            set_last_error(&msg);
            return code;
        }
    };
    if let Err(msg) = unsafe { apply_mask_options(&mut parsed.options, mask_options) } {
        set_last_error(&msg);
        return TgmError::InvalidArg;
    }
    let pairs: Vec<(&DataObjectDescriptor, &[u8])> = parsed
        .descriptors
        .iter()
        .zip(parsed.data_slices.iter())
        .map(|(d, s)| (d, *s))
        .collect();
    let f = unsafe { &mut (*file).file };
    match f.append(&parsed.global_metadata, &pairs, &parsed.options) {
        Ok(()) => TgmError::Ok,
        Err(e) => {
            set_last_error(&e.to_string());
            to_error_code(&e)
        }
    }
}

/// Append a message to a file with the full [`TgmEncodeOptions`] set.
///
/// Like [`tgm_file_append_with_options`], but the option struct also carries
/// the hash algorithm, the aggregate-hash placement and the compression
/// backend, so there is no separate `hash_algo` argument.  `NULL` options
/// behave like [`tgm_file_append`] with a NULL `hash_algo`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn tgm_file_append_with_encode_options(
    file: *mut TgmFile,
    metadata_json: *const c_char,
    data_ptrs: *const *const u8,
    data_lens: *const usize,
    num_objects: usize,
    threads: u32,
    options: *const TgmEncodeOptions,
) -> TgmError {
    if file.is_null() || metadata_json.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }
    let json_str = match unsafe { CStr::from_ptr(metadata_json) }.to_str() {
        Ok(s) => s,
        Err(e) => {
            set_last_error(&format!("invalid UTF-8 in metadata_json: {e}"));
            return TgmError::InvalidArg;
        }
    };
    // The hash algorithm travels inside `options`; see
    // [`tgm_encode_with_encode_options`].
    let mut parsed = match unsafe {
        parse_encode_args(
            json_str,
            data_ptrs,
            data_lens,
            num_objects,
            ptr::null(),
            threads,
        )
    } {
        Ok(p) => p,
        Err((code, msg)) => {
            set_last_error(&msg);
            return code;
        }
    };
    if let Err(msg) = unsafe { apply_encode_options(&mut parsed.options, options) } {
        set_last_error(&msg);
        return TgmError::InvalidArg;
    }
    let pairs: Vec<(&DataObjectDescriptor, &[u8])> = parsed
        .descriptors
        .iter()
        .zip(parsed.data_slices.iter())
        .map(|(d, s)| (d, *s))
        .collect();
    let f = unsafe { &mut (*file).file };
    match f.append(&parsed.global_metadata, &pairs, &parsed.options) {
        Ok(()) => TgmError::Ok,
        Err(e) => {
            set_last_error(&e.to_string());
            to_error_code(&e)
        }
    }
}

/// Encode a Tensogram message from JSON metadata and pre-encoded payload bytes.
///
/// Like `tgm_encode`, but each `data_ptrs[i]` slice must already be encoded
/// according to the matching descriptor's `encoding` / `filter` / `compression`
/// pipeline. The library does not run the encoding pipeline again — it writes
/// the caller-provided bytes directly into the wire-format payload after
/// validating that the descriptor's pipeline configuration is well-formed.
///
/// `metadata_json`: same flat JSON schema as `tgm_encode` (`version`,
///   `descriptors`, optional `base`, plus arbitrary extra top-level keys).
///
/// `data_ptrs` / `data_lens`: arrays of length `num_objects` pointing at
///   already-encoded payload bytes (one entry per descriptor).
///
/// `hash_algo`: null-terminated string ("xxh3") or NULL for no hash. The
///   library always recomputes the hash over the caller's bytes; any
///   `hash` field embedded in the descriptor JSON is ignored and overwritten.
///
/// Notes for compression-aware decoding:
/// - For `szip` compression, callers SHOULD include `szip_block_offsets`
///   (a list of bit offsets into the compressed payload) inside the
///   matching descriptor's params so that `tgm_decode_range` can locate
///   szip block boundaries, with `"szip_block_offsets_exact": true` when
///   they are exact: without it they are found again in the compressed
///   stream.
/// - Other pipeline params (e.g. `simple_packing` reference value, scale
///   factors) must also be present in the descriptor — they are not
///   inferred from the bytes.
///
/// On success returns `TgmError::Ok` and fills `out` with the encoded message.
/// The caller must free `out` with `tgm_bytes_free`.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_encode_pre_encoded(
    metadata_json: *const c_char,
    data_ptrs: *const *const u8,
    data_lens: *const usize,
    num_objects: usize,
    hash_algo: *const c_char,
    threads: u32,
    out: *mut TgmBytes,
) -> TgmError {
    if metadata_json.is_null() || out.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }

    let json_str = match unsafe { CStr::from_ptr(metadata_json) }.to_str() {
        Ok(s) => s,
        Err(e) => {
            set_last_error(&format!("invalid UTF-8 in metadata_json: {e}"));
            return TgmError::InvalidArg;
        }
    };

    let parsed = match unsafe {
        parse_encode_args(
            json_str,
            data_ptrs,
            data_lens,
            num_objects,
            hash_algo,
            threads,
        )
    } {
        Ok(p) => p,
        Err((code, msg)) => {
            set_last_error(&msg);
            return code;
        }
    };

    // Build (descriptor, pre-encoded data) pairs for the pre-encoded API.
    let pairs: Vec<(&DataObjectDescriptor, &[u8])> = parsed
        .descriptors
        .iter()
        .zip(parsed.data_slices.iter())
        .map(|(d, s)| (d, *s))
        .collect();

    match encode_pre_encoded(&parsed.global_metadata, &pairs, &parsed.options) {
        Ok(bytes) => {
            // Rebuild via boxed slice to guarantee capacity == len for tgm_bytes_free.
            let mut bytes = bytes.into_boxed_slice().into_vec();
            let result = TgmBytes {
                data: bytes.as_mut_ptr(),
                len: bytes.len(),
            };
            std::mem::forget(bytes); // ownership transferred to C
            unsafe {
                *out = result;
            }
            TgmError::Ok
        }
        Err(e) => {
            set_last_error(&e.to_string());
            to_error_code(&e)
        }
    }
}

// ---------------------------------------------------------------------------
// Decode
// ---------------------------------------------------------------------------

/// Decode a complete message (global metadata + all object payloads).
///
/// `buf` / `buf_len`: the wire-format message bytes.
///
/// On success, fills `out` with a `TgmMessage` handle.
/// Free with `tgm_message_free`.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_decode(
    buf: *const u8,
    buf_len: usize,
    native_byte_order: i32,
    threads: u32,
    verify_hash: i32,
    out: *mut *mut TgmMessage,
) -> TgmError {
    if buf.is_null() || out.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }

    let data = match unsafe { c_arg_slice(buf, buf_len, "buf") } {
        Ok(s) => s,
        Err(code) => return code,
    };
    let options = DecodeOptions {
        native_byte_order: native_byte_order != 0,
        threads,
        verify_hash: verify_hash != 0,
        ..Default::default()
    };

    match decode(data, &options) {
        Ok((global_metadata, objects)) => {
            let inline_hashes = extract_inline_hashes(data);
            let caches = build_message_caches(&objects, &inline_hashes);
            let msg = Box::new(TgmMessage {
                global_metadata,
                objects,
                dtype_strings: caches.dtype_strings,
                type_strings: caches.type_strings,
                byte_order_strings: caches.byte_order_strings,
                filter_strings: caches.filter_strings,
                compression_strings: caches.compression_strings,
                encoding_strings: caches.encoding_strings,
                hash_type_strings: caches.hash_type_strings,
                hash_value_strings: caches.hash_value_strings,
                object_masks: Vec::new(),
            });
            unsafe {
                *out = Box::into_raw(msg);
            }
            TgmError::Ok
        }
        Err(e) => {
            set_last_error(&e.to_string());
            to_error_code(&e)
        }
    }
}

/// Decode a message AND retain the raw per-object NaN / ±Inf bitmasks.
///
/// Binds [`tensogram::decode_with_masks`].  Behaves like [`tgm_decode`]
/// for every existing accessor (`tgm_object_data`, `tgm_object_shape`,
/// metadata, …) with one deliberate difference: restoration is **not**
/// applied, so each object's payload holds the canonical `0.0` at every
/// position that was non-finite at encode time.  The original NaN /
/// `+∞` / `−∞` positions are recoverable through the companion
/// accessors:
///
/// - [`tgm_object_has_masks`] — `true` when the object carried at least
///   one mask kind.
/// - [`tgm_object_mask`] — fetch one kind's boolean mask as a
///   `tgm_bytes_t` (see that function for the byte layout).
///
/// This is the advanced entry point for callers that want to map
/// missing values to their own sentinel, aggregate missing-count
/// statistics, or apply the masks lazily.  Callers that just want the
/// canonical NaN / Inf bytes restored in place should use
/// [`tgm_decode`] (or [`tgm_decode_with_options`]).
///
/// On success, fills `out` with a `TgmMessage` handle — free it with
/// `tgm_message_free`.  See `docs/src/guide/nan-inf-handling.md` and
/// `plans/WIRE_FORMAT.md` §6.5.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_decode_with_masks(
    buf: *const u8,
    buf_len: usize,
    native_byte_order: i32,
    threads: u32,
    verify_hash: i32,
    out: *mut *mut TgmMessage,
) -> TgmError {
    if buf.is_null() || out.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }

    let data = match unsafe { c_arg_slice(buf, buf_len, "buf") } {
        Ok(s) => s,
        Err(code) => return code,
    };
    let options = DecodeOptions {
        native_byte_order: native_byte_order != 0,
        threads,
        verify_hash: verify_hash != 0,
        ..Default::default()
    };

    match decode_with_masks(data, &options) {
        Ok((global_metadata, decoded)) => {
            let mut objects = Vec::with_capacity(decoded.len());
            let mut object_masks = Vec::with_capacity(decoded.len());
            for obj in decoded {
                objects.push((obj.descriptor, obj.payload));
                object_masks.push(obj.masks);
            }
            let inline_hashes = extract_inline_hashes(data);
            let caches = build_message_caches(&objects, &inline_hashes);
            let msg = Box::new(TgmMessage {
                global_metadata,
                objects,
                dtype_strings: caches.dtype_strings,
                type_strings: caches.type_strings,
                byte_order_strings: caches.byte_order_strings,
                filter_strings: caches.filter_strings,
                compression_strings: caches.compression_strings,
                encoding_strings: caches.encoding_strings,
                hash_type_strings: caches.hash_type_strings,
                hash_value_strings: caches.hash_value_strings,
                object_masks,
            });
            unsafe {
                *out = Box::into_raw(msg);
            }
            TgmError::Ok
        }
        Err(e) => {
            set_last_error(&e.to_string());
            to_error_code(&e)
        }
    }
}

/// Decode only the global metadata (no payload bytes are read).
#[unsafe(no_mangle)]
pub extern "C" fn tgm_decode_metadata(
    buf: *const u8,
    buf_len: usize,
    out: *mut *mut TgmMetadata,
) -> TgmError {
    if buf.is_null() || out.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }

    let data = match unsafe { c_arg_slice(buf, buf_len, "buf") } {
        Ok(s) => s,
        Err(code) => return code,
    };

    match decode_metadata(data) {
        Ok(global_metadata) => {
            let m = Box::new(TgmMetadata {
                global_metadata,
                cache: std::cell::RefCell::new(BTreeMap::new()),
                value_arena: std::cell::RefCell::new(Vec::new()),
            });
            unsafe {
                *out = Box::into_raw(m);
            }
            TgmError::Ok
        }
        Err(e) => {
            set_last_error(&e.to_string());
            to_error_code(&e)
        }
    }
}

/// Decode a single object by index.
///
/// On success, fills `out` with a `TgmMessage` handle containing exactly
/// one object (at index 0). The global metadata covers the whole message.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_decode_object(
    buf: *const u8,
    buf_len: usize,
    index: usize,
    native_byte_order: i32,
    threads: u32,
    verify_hash: i32,
    out: *mut *mut TgmMessage,
) -> TgmError {
    tgm_decode_object_with_options(
        buf,
        buf_len,
        index,
        native_byte_order,
        threads,
        verify_hash,
        ptr::null(),
        out,
    )
}

/// Decode a single object by index, with decode mask options.
///
/// Like [`tgm_decode_object`] but takes a [`TgmDecodeMaskOptions`]
/// pointer, as [`tgm_decode_with_options`] does.  `NULL` restores NaN /
/// Inf, the default.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn tgm_decode_object_with_options(
    buf: *const u8,
    buf_len: usize,
    index: usize,
    native_byte_order: i32,
    threads: u32,
    verify_hash: i32,
    mask_options: *const TgmDecodeMaskOptions,
    out: *mut *mut TgmMessage,
) -> TgmError {
    if buf.is_null() || out.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }

    let data = match unsafe { c_arg_slice(buf, buf_len, "buf") } {
        Ok(s) => s,
        Err(code) => return code,
    };
    let mut options = DecodeOptions {
        native_byte_order: native_byte_order != 0,
        threads,
        verify_hash: verify_hash != 0,
        ..Default::default()
    };
    unsafe { apply_decode_mask_options(&mut options, mask_options) };

    match decode_object(data, index, &options) {
        Ok((global_metadata, descriptor, obj_bytes)) => {
            let objects = vec![(descriptor, obj_bytes)];
            let inline_hashes = extract_inline_hashes(data);
            let caches = build_message_caches(&objects, &inline_hashes);
            let msg = Box::new(TgmMessage {
                global_metadata,
                objects,
                dtype_strings: caches.dtype_strings,
                type_strings: caches.type_strings,
                byte_order_strings: caches.byte_order_strings,
                filter_strings: caches.filter_strings,
                compression_strings: caches.compression_strings,
                encoding_strings: caches.encoding_strings,
                hash_type_strings: caches.hash_type_strings,
                hash_value_strings: caches.hash_value_strings,
                object_masks: Vec::new(),
            });
            unsafe {
                *out = Box::into_raw(msg);
            }
            TgmError::Ok
        }
        Err(e) => {
            set_last_error(&e.to_string());
            to_error_code(&e)
        }
    }
}

/// Decode partial ranges from a data object.
///
/// `ranges_offsets` / `ranges_counts`: parallel arrays of (element_offset, element_count).
/// `num_ranges`: length of both arrays.
/// `join`: when non-zero, concatenate all ranges into a single buffer in `out[0]`
///         and set `*out_count = 1`.  When zero (split mode), write one `TgmBytes`
///         per range into `out[0..num_ranges]` and set `*out_count = num_ranges`.
///         The caller must pre-allocate `out` with at least `num_ranges` entries
///         when `join == 0`, or 1 entry when `join != 0`.
/// `out_count`: filled with the number of buffers written to `out`.
///
/// Free each returned buffer with `tgm_bytes_free`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn tgm_decode_range(
    buf: *const u8,
    buf_len: usize,
    object_index: usize,
    ranges_offsets: *const u64,
    ranges_counts: *const u64,
    num_ranges: usize,
    native_byte_order: i32,
    threads: u32,
    join: i32,
    out: *mut TgmBytes,
    out_count: *mut usize,
) -> TgmError {
    tgm_decode_range_with_options(
        buf,
        buf_len,
        object_index,
        ranges_offsets,
        ranges_counts,
        num_ranges,
        native_byte_order,
        threads,
        0,
        ptr::null(),
        join,
        out,
        out_count,
    )
}

/// Decode partial ranges, with hash verification and decode mask options.
///
/// Like [`tgm_decode_range`].  A non-zero `verify_hash` checks the hash of
/// the whole frame of the object first, with the errors of
/// [`tgm_decode_object`].  `mask_options` is as in
/// [`tgm_decode_with_options`]; `NULL` restores NaN / Inf, the default.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn tgm_decode_range_with_options(
    buf: *const u8,
    buf_len: usize,
    object_index: usize,
    ranges_offsets: *const u64,
    ranges_counts: *const u64,
    num_ranges: usize,
    native_byte_order: i32,
    threads: u32,
    verify_hash: i32,
    mask_options: *const TgmDecodeMaskOptions,
    join: i32,
    out: *mut TgmBytes,
    out_count: *mut usize,
) -> TgmError {
    if buf.is_null() || out.is_null() || out_count.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }
    if num_ranges > 0 && (ranges_offsets.is_null() || ranges_counts.is_null()) {
        set_last_error("null ranges_offsets or ranges_counts");
        return TgmError::InvalidArg;
    }

    let data = match unsafe { c_arg_slice(buf, buf_len, "buf") } {
        Ok(s) => s,
        Err(code) => return code,
    };
    let mut options = DecodeOptions {
        native_byte_order: native_byte_order != 0,
        threads,
        verify_hash: verify_hash != 0,
        ..Default::default()
    };
    unsafe { apply_decode_mask_options(&mut options, mask_options) };

    let offsets = match unsafe { c_arg_slice(ranges_offsets, num_ranges, "ranges_offsets") } {
        Ok(s) => s,
        Err(code) => return code,
    };
    let counts = match unsafe { c_arg_slice(ranges_counts, num_ranges, "ranges_counts") } {
        Ok(s) => s,
        Err(code) => return code,
    };
    let ranges: Vec<(u64, u64)> = offsets
        .iter()
        .copied()
        .zip(counts.iter().copied())
        .collect();

    match decode_range(data, object_index, &ranges, &options) {
        Ok((_, parts)) => {
            if join != 0 {
                // Concatenate all parts into a single buffer.
                let joined: Vec<u8> = parts.into_iter().flatten().collect();
                let mut joined = joined.into_boxed_slice().into_vec();
                let result = TgmBytes {
                    data: joined.as_mut_ptr(),
                    len: joined.len(),
                };
                std::mem::forget(joined);
                unsafe {
                    *out = result;
                    *out_count = 1;
                }
            } else {
                // Write one TgmBytes per range.
                let n = parts.len();
                for (i, part) in parts.into_iter().enumerate() {
                    let mut part = part.into_boxed_slice().into_vec();
                    let result = TgmBytes {
                        data: part.as_mut_ptr(),
                        len: part.len(),
                    };
                    std::mem::forget(part);
                    unsafe {
                        *out.add(i) = result;
                    }
                }
                unsafe {
                    *out_count = n;
                }
            }
            TgmError::Ok
        }
        Err(e) => {
            set_last_error(&e.to_string());
            to_error_code(&e)
        }
    }
}

// ---------------------------------------------------------------------------
// Scan
// ---------------------------------------------------------------------------

/// Scan a buffer for message boundaries.
///
/// Returns a `TgmScanResult` handle. Access entries with `tgm_scan_count`
/// and `tgm_scan_entry`. Free with `tgm_scan_free`.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_scan(
    buf: *const u8,
    buf_len: usize,
    out: *mut *mut TgmScanResult,
) -> TgmError {
    if buf.is_null() || out.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }

    let data = match unsafe { c_arg_slice(buf, buf_len, "buf") } {
        Ok(s) => s,
        Err(code) => return code,
    };
    let offsets = scan(data);
    let entries: Vec<TgmScanEntry> = offsets
        .into_iter()
        .map(|(offset, length)| TgmScanEntry { offset, length })
        .collect();
    let result = Box::new(TgmScanResult { entries });
    unsafe {
        *out = Box::into_raw(result);
    }
    TgmError::Ok
}

/// # Safety: caller must pass valid, non-null pointer from tgm_scan.
unsafe fn as_scan(result: *const TgmScanResult) -> Option<&'static TgmScanResult> {
    unsafe {
        if result.is_null() {
            None
        } else {
            Some(&*result)
        }
    }
}

/// # Safety: caller must pass valid, non-null pointer from tgm_decode*.
unsafe fn as_msg(msg: *const TgmMessage) -> Option<&'static TgmMessage> {
    unsafe { if msg.is_null() { None } else { Some(&*msg) } }
}

/// Returns the number of messages found by `tgm_scan`.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_scan_count(result: *const TgmScanResult) -> usize {
    unsafe { as_scan(result).map(|r| r.entries.len()).unwrap_or(0) }
}

#[unsafe(no_mangle)]
pub extern "C" fn tgm_scan_entry(result: *const TgmScanResult, index: usize) -> TgmScanEntry {
    let fallback = TgmScanEntry {
        offset: usize::MAX,
        length: 0,
    };
    unsafe {
        match as_scan(result) {
            Some(r) => match r.entries.get(index) {
                Some(entry) => *entry,
                None => {
                    set_last_error(&format!(
                        "scan entry index {} out of range (count={})",
                        index,
                        r.entries.len()
                    ));
                    fallback
                }
            },
            None => {
                set_last_error("null scan result handle");
                fallback
            }
        }
    }
}

/// Free a scan result handle.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_scan_free(result: *mut TgmScanResult) {
    if !result.is_null() {
        unsafe {
            drop(Box::from_raw(result));
        }
    }
}

/// Box a `TgmScanResult` from raw `(offset, length)` pairs and hand
/// ownership to `out`.  Shared by every buffer / file scanner.
///
/// # Safety
///
/// `out` must be a valid, non-null `*mut *mut TgmScanResult`.
unsafe fn emit_scan_result(offsets: Vec<(usize, usize)>, out: *mut *mut TgmScanResult) {
    let entries: Vec<TgmScanEntry> = offsets
        .into_iter()
        .map(|(offset, length)| TgmScanEntry { offset, length })
        .collect();
    let result = Box::new(TgmScanResult { entries });
    unsafe {
        *out = Box::into_raw(result);
    }
}

/// Resolve a nullable [`TgmScanOptions`] pointer into a core
/// [`ScanOptions`].  NULL selects the library defaults; a
/// `max_message_size` of 0 also falls back to the default cap (4 GiB).
///
/// # Safety
///
/// `opts` must be NULL or point to a valid `TgmScanOptions`.
unsafe fn scan_options_from_ptr(opts: *const TgmScanOptions) -> ScanOptions {
    let default = ScanOptions::default();
    if opts.is_null() {
        return default;
    }
    let opts = unsafe { &*opts };
    ScanOptions {
        bidirectional: opts.bidirectional,
        max_message_size: if opts.max_message_size == 0 {
            default.max_message_size
        } else {
            opts.max_message_size
        },
    }
}

/// Open a file path for the scanners, checking for null / non-UTF-8
/// and mapping I/O failure to the right FFI error + last-error string.
fn open_scan_file(path: *const c_char) -> Result<std::fs::File, TgmError> {
    if path.is_null() {
        set_last_error("null argument");
        return Err(TgmError::InvalidArg);
    }
    let path_str = match unsafe { CStr::from_ptr(path) }.to_str() {
        Ok(s) => s,
        Err(e) => {
            set_last_error(&format!("invalid UTF-8 in path: {e}"));
            return Err(TgmError::InvalidArg);
        }
    };
    std::fs::File::open(path_str).map_err(|e| {
        set_last_error(&format!("failed to open {path_str}: {e}"));
        TgmError::Io
    })
}

/// Scan a buffer for message boundaries with explicit options.
///
/// Like [`tgm_scan`] but takes a nullable [`TgmScanOptions`] pointer
/// (`NULL` = library defaults: bidirectional walk, 4 GiB cap).
/// Returns a `TgmScanResult` handle — free it with `tgm_scan_free`.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_scan_with_options(
    buf: *const u8,
    buf_len: usize,
    opts: *const TgmScanOptions,
    out: *mut *mut TgmScanResult,
) -> TgmError {
    if buf.is_null() || out.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }
    let data = match unsafe { c_arg_slice(buf, buf_len, "buf") } {
        Ok(s) => s,
        Err(code) => return code,
    };
    let options = unsafe { scan_options_from_ptr(opts) };
    unsafe { emit_scan_result(scan_with_options(data, &options), out) };
    TgmError::Ok
}

/// Scan a `.tgm` file for message boundaries using streaming
/// seek-and-read I/O — the whole file is never loaded into memory.
///
/// `path`: null-terminated UTF-8 path to the file.
/// `out`: receives a `TgmScanResult` handle; free with `tgm_scan_free`.
///
/// Returns `TGM_ERROR_IO` if the file cannot be opened, seeked, or
/// read; `TGM_ERROR_INVALID_ARG` for null pointers or a non-UTF-8 path;
/// or the mapped framing error on a structurally impossible file size.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_scan_file(path: *const c_char, out: *mut *mut TgmScanResult) -> TgmError {
    if out.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }
    let mut file = match open_scan_file(path) {
        Ok(f) => f,
        Err(code) => return code,
    };
    match scan_file(&mut file) {
        Ok(offsets) => {
            unsafe { emit_scan_result(offsets, out) };
            TgmError::Ok
        }
        Err(e) => {
            set_last_error(&e.to_string());
            to_error_code(&e)
        }
    }
}

/// Scan a `.tgm` file for message boundaries with explicit options.
///
/// Like [`tgm_scan_file`] but takes a nullable [`TgmScanOptions`]
/// pointer (`NULL` = library defaults).
#[unsafe(no_mangle)]
pub extern "C" fn tgm_scan_file_with_options(
    path: *const c_char,
    opts: *const TgmScanOptions,
    out: *mut *mut TgmScanResult,
) -> TgmError {
    if out.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }
    let mut file = match open_scan_file(path) {
        Ok(f) => f,
        Err(code) => return code,
    };
    let options = unsafe { scan_options_from_ptr(opts) };
    match scan_file_with_options(&mut file, &options) {
        Ok(offsets) => {
            unsafe { emit_scan_result(offsets, out) };
            TgmError::Ok
        }
        Err(e) => {
            set_last_error(&e.to_string());
            to_error_code(&e)
        }
    }
}

/// Extract every data-object frame's inline hash slot from a single
/// wire message, without a full CBOR decode.
///
/// Binds [`tensogram::data_object_inline_hashes`].  `buf` must hold a
/// **single** message; for a multi-message buffer, locate boundaries
/// with [`tgm_scan`] first and pass each message slice.
///
/// `out` receives UTF-8 **JSON array** bytes, one element per data
/// object in frame-emission order: a 16-char lowercase-hex string for
/// a populated slot (the xxh3-64 digest, big-endian), or JSON `null`
/// when the slot is zero (message-wide `HASHES_PRESENT = 0`, or the
/// frame was not hashed).  Example: `["1122334455667788",null]`.
/// Not NUL-terminated — use `out->len` for the byte count.  Free with
/// `tgm_bytes_free`.
///
/// Returns `TGM_ERROR_INVALID_ARG` for null pointers, the mapped
/// framing error if `buf` is not a parseable message, or
/// `TGM_ERROR_ENCODING` if JSON serialization fails.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_data_object_inline_hashes(
    buf: *const u8,
    buf_len: usize,
    out: *mut TgmBytes,
) -> TgmError {
    if buf.is_null() || out.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }
    let data = match unsafe { c_arg_slice(buf, buf_len, "buf") } {
        Ok(s) => s,
        Err(code) => return code,
    };
    let hashes = match tensogram::framing::data_object_inline_hashes(data) {
        Ok(h) => h,
        Err(e) => {
            set_last_error(&e.to_string());
            return to_error_code(&e);
        }
    };
    let json: Vec<serde_json::Value> = hashes
        .iter()
        .map(|slot| match slot {
            Some(digest) => serde_json::Value::String(format!("{digest:016x}")),
            None => serde_json::Value::Null,
        })
        .collect();

    match serde_json::to_vec(&json) {
        Ok(json_bytes) => {
            let mut json_bytes = json_bytes.into_boxed_slice().into_vec();
            let result = TgmBytes {
                data: json_bytes.as_mut_ptr(),
                len: json_bytes.len(),
            };
            std::mem::forget(json_bytes);
            unsafe {
                *out = result;
            }
            TgmError::Ok
        }
        Err(e) => {
            set_last_error(&format!("JSON serialization failed: {e}"));
            TgmError::Encoding
        }
    }
}

// ---------------------------------------------------------------------------
// Message accessors
// ---------------------------------------------------------------------------

/// Returns the wire format version the decoder read from the preamble.
///
/// v3 decoders reject any other version at preamble parse time, so
/// this always returns [`tensogram::WIRE_VERSION`] for any live
/// `TgmMessage` handle.  The CBOR metadata frame carries no
/// `version` key of its own (see `plans/WIRE_FORMAT.md` §6.1).
/// Returns `0` for a null handle.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_message_version(msg: *const TgmMessage) -> u64 {
    unsafe {
        as_msg(msg)
            .map(|_| tensogram::WIRE_VERSION as u64)
            .unwrap_or(0)
    }
}

/// Returns the number of decoded objects in this message handle.
/// For `tgm_decode` this equals the total object count; for
/// `tgm_decode_object` this is always 1.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_message_num_objects(msg: *const TgmMessage) -> usize {
    unsafe { as_msg(msg).map(|m| m.objects.len()).unwrap_or(0) }
}

/// Returns the number of decoded payload buffers.
/// Equivalent to `tgm_message_num_objects` — kept for ABI compatibility.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_message_num_decoded(msg: *const TgmMessage) -> usize {
    unsafe { as_msg(msg).map(|m| m.objects.len()).unwrap_or(0) }
}

/// Returns the number of dimensions for object at index.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_object_ndim(msg: *const TgmMessage, index: usize) -> u64 {
    unsafe {
        as_msg(msg)
            .and_then(|m| m.objects.get(index))
            .map(|(desc, _)| desc.ndim)
            .unwrap_or(0)
    }
}

/// Returns a pointer to the shape array. Length is `tgm_object_ndim()`.
/// The pointer is valid until the message is freed.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_object_shape(msg: *const TgmMessage, index: usize) -> *const u64 {
    unsafe {
        as_msg(msg)
            .and_then(|m| m.objects.get(index))
            .map(|(desc, _)| desc.shape.as_ptr())
            .unwrap_or(ptr::null())
    }
}

/// Returns a pointer to the strides array, in elements (not bytes). Length is
/// `tgm_object_ndim()`.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_object_strides(msg: *const TgmMessage, index: usize) -> *const u64 {
    unsafe {
        as_msg(msg)
            .and_then(|m| m.objects.get(index))
            .map(|(desc, _)| desc.strides.as_ptr())
            .unwrap_or(ptr::null())
    }
}

/// An element type (cbindgen: `tgm_dtype`, variants `TGM_DTYPE_*`).
///
/// Mirrors [`tensogram::Dtype`] one-for-one, numbered densely from `0` in core
/// declaration order.  The wire format stores the dtype as a **string** (see
/// `plans/WIRE_FORMAT.md` §6.1), so these codes are an FFI convenience, not a
/// wire value — but they are part of the C ABI and therefore frozen.
/// [`tgm_object_dtype`] returns the same information as a string; this enum is
/// what you want in a `switch`.
///
/// The `impl From<Dtype>` below is an exhaustive match, so a new core variant
/// fails the build here rather than silently mapping to something wrong.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TgmDtype {
    Float16 = 0,
    Bfloat16 = 1,
    Float32 = 2,
    Float64 = 3,
    Complex64 = 4,
    Complex128 = 5,
    Int8 = 6,
    Int16 = 7,
    Int32 = 8,
    Int64 = 9,
    Uint8 = 10,
    Uint16 = 11,
    Uint32 = 12,
    Uint64 = 13,
    /// Sub-byte packed bitmask; element width is 1 bit, so the byte width of
    /// [`tensogram::Dtype::Bitmask`] is reported as 0.
    Bitmask = 14,
}

impl From<tensogram::Dtype> for TgmDtype {
    fn from(d: tensogram::Dtype) -> Self {
        match d {
            tensogram::Dtype::Float16 => TgmDtype::Float16,
            tensogram::Dtype::Bfloat16 => TgmDtype::Bfloat16,
            tensogram::Dtype::Float32 => TgmDtype::Float32,
            tensogram::Dtype::Float64 => TgmDtype::Float64,
            tensogram::Dtype::Complex64 => TgmDtype::Complex64,
            tensogram::Dtype::Complex128 => TgmDtype::Complex128,
            tensogram::Dtype::Int8 => TgmDtype::Int8,
            tensogram::Dtype::Int16 => TgmDtype::Int16,
            tensogram::Dtype::Int32 => TgmDtype::Int32,
            tensogram::Dtype::Int64 => TgmDtype::Int64,
            tensogram::Dtype::Uint8 => TgmDtype::Uint8,
            tensogram::Dtype::Uint16 => TgmDtype::Uint16,
            tensogram::Dtype::Uint32 => TgmDtype::Uint32,
            tensogram::Dtype::Uint64 => TgmDtype::Uint64,
            tensogram::Dtype::Bitmask => TgmDtype::Bitmask,
        }
    }
}

/// A payload's byte order (cbindgen: `tgm_byte_order`, variants
/// `TGM_BYTE_ORDER_*`).
///
/// Mirrors [`tensogram::ByteOrder`].  Like [`TgmDtype`] these codes are an FFI
/// convenience — the wire stores `"little"` / `"big"` as text — and are frozen
/// as part of the C ABI.  [`tgm_object_byte_order`] returns the same
/// information as a string.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TgmByteOrder {
    Little = 0,
    Big = 1,
}

impl From<tensogram::ByteOrder> for TgmByteOrder {
    fn from(b: tensogram::ByteOrder) -> Self {
        match b {
            tensogram::ByteOrder::Little => TgmByteOrder::Little,
            tensogram::ByteOrder::Big => TgmByteOrder::Big,
        }
    }
}

/// Returns the dtype as a null-terminated string (e.g. "float32").
/// The pointer is valid until the message is freed.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_object_dtype(msg: *const TgmMessage, index: usize) -> *const c_char {
    unsafe {
        as_msg(msg)
            .and_then(|m| m.dtype_strings.get(index))
            .map(|s| s.as_ptr())
            .unwrap_or(ptr::null())
    }
}

/// Returns the object's dtype as a [`tgm_dtype`](TgmDtype) code — the typed
/// companion to [`tgm_object_dtype`], for callers that want to `switch`
/// instead of `strcmp`.
///
/// A NULL `msg` or an out-of-range `index` records the reason in
/// [`tgm_last_error`] and returns the zero-valued variant
/// (`TGM_DTYPE_FLOAT16`); an enum return has no spare code to signal
/// failure.  To bounds-check unambiguously, compare `index` against
/// [`tgm_message_num_objects`], or call [`tgm_object_dtype`], which returns
/// NULL for exactly the same inputs.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_object_dtype_enum(msg: *const TgmMessage, index: usize) -> TgmDtype {
    match unsafe { as_msg(msg) }.and_then(|m| m.objects.get(index)) {
        Some((desc, _)) => desc.dtype.into(),
        None => {
            set_last_error("null message handle or object index out of range");
            TgmDtype::Float16
        }
    }
}

/// Returns a pointer to the decoded payload bytes for a decoded object.
/// `decoded_index` is the index into the decoded objects array (0 for the
/// first decoded object, regardless of the original object index).
/// `out_len` receives the byte length.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_object_data(
    msg: *const TgmMessage,
    decoded_index: usize,
    out_len: *mut usize,
) -> *const u8 {
    unsafe {
        match as_msg(msg).and_then(|m| m.objects.get(decoded_index)) {
            Some((_, data)) => {
                if !out_len.is_null() {
                    *out_len = data.len();
                }
                data.as_ptr()
            }
            None => {
                if !out_len.is_null() {
                    *out_len = 0;
                }
                ptr::null()
            }
        }
    }
}

/// Returns the encoding string for a data object descriptor (e.g. "none", "simple_packing").
/// The pointer is valid until the message is freed.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_payload_encoding(msg: *const TgmMessage, index: usize) -> *const c_char {
    unsafe {
        as_msg(msg)
            .and_then(|m| m.encoding_strings.get(index))
            .map(|s| s.as_ptr())
            .unwrap_or(ptr::null())
    }
}

/// Returns 1 if the i-th data object has a populated inline hash
/// slot, 0 otherwise.
///
/// In v3 the per-object hash lives in the frame footer's inline
/// slot (see `plans/WIRE_FORMAT.md` §2.4) rather than the CBOR
/// descriptor.  v3 hashing is a message-wide toggle: either every
/// frame's slot is populated (preamble flag `HASHES_PRESENT = 1`)
/// or every slot is zero (`HASHES_PRESENT = 0`).  This accessor
/// returns 1 when the i-th slot holds a non-zero xxh3-64 digest,
/// and 0 when the slot is zero (most commonly the whole-message
/// `HASHES_PRESENT = 0` case) or when the index is out of range.
///
/// A zero slot on a message that advertises `HASHES_PRESENT = 1`
/// is a structural anomaly (tamper or writer bug) — surface via
/// `tgm_validate` at the `checksum` / `integrity` level, which
/// will report a HashMismatch against the body's recomputed digest.
///
/// The matching hex digest is available via
/// [`tgm_object_hash_value`]; the algorithm tag (always
/// `"xxh3"` in v3) via [`tgm_object_hash_type`].
#[unsafe(no_mangle)]
pub extern "C" fn tgm_payload_has_hash(msg: *const TgmMessage, index: usize) -> i32 {
    unsafe {
        as_msg(msg)
            .and_then(|m| m.hash_value_strings.get(index))
            .map(|opt| opt.is_some() as i32)
            .unwrap_or(0)
    }
}

/// Extract a metadata handle from a decoded message.
/// The metadata handle is independent — free it separately with `tgm_metadata_free`.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_message_metadata(
    msg: *const TgmMessage,
    out: *mut *mut TgmMetadata,
) -> TgmError {
    if msg.is_null() || out.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }
    let m = unsafe { &*msg };
    let meta = Box::new(TgmMetadata {
        global_metadata: m.global_metadata.clone(),
        cache: std::cell::RefCell::new(BTreeMap::new()),
        value_arena: std::cell::RefCell::new(Vec::new()),
    });
    unsafe {
        *out = Box::into_raw(meta);
    }
    TgmError::Ok
}

/// Returns the object type string (e.g. "ndarray"). Valid until message freed.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_object_type(msg: *const TgmMessage, index: usize) -> *const c_char {
    unsafe {
        as_msg(msg)
            .and_then(|m| m.type_strings.get(index))
            .map(|s| s.as_ptr())
            .unwrap_or(ptr::null())
    }
}

/// Returns the byte order string ("big" or "little"). Valid until message freed.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_object_byte_order(msg: *const TgmMessage, index: usize) -> *const c_char {
    unsafe {
        as_msg(msg)
            .and_then(|m| m.byte_order_strings.get(index))
            .map(|s| s.as_ptr())
            .unwrap_or(ptr::null())
    }
}

/// Returns the object's byte order as a [`tgm_byte_order`](TgmByteOrder) code
/// — the typed companion to [`tgm_object_byte_order`].
///
/// A NULL `msg` or an out-of-range `index` records the reason in
/// [`tgm_last_error`] and returns the zero-valued variant
/// (`TGM_BYTE_ORDER_LITTLE`); see [`tgm_object_dtype_enum`] for how to
/// bounds-check unambiguously.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_object_byte_order_enum(msg: *const TgmMessage, index: usize) -> TgmByteOrder {
    match unsafe { as_msg(msg) }.and_then(|m| m.objects.get(index)) {
        Some((desc, _)) => desc.byte_order.into(),
        None => {
            set_last_error("null message handle or object index out of range");
            TgmByteOrder::Little
        }
    }
}

/// Returns the filter string (e.g. "none", "shuffle"). Valid until message freed.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_object_filter(msg: *const TgmMessage, index: usize) -> *const c_char {
    unsafe {
        as_msg(msg)
            .and_then(|m| m.filter_strings.get(index))
            .map(|s| s.as_ptr())
            .unwrap_or(ptr::null())
    }
}

/// Returns the compression string (e.g. "none", "zstd"). Valid until message freed.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_object_compression(msg: *const TgmMessage, index: usize) -> *const c_char {
    unsafe {
        as_msg(msg)
            .and_then(|m| m.compression_strings.get(index))
            .map(|s| s.as_ptr())
            .unwrap_or(ptr::null())
    }
}

/// Returns the hash type string ("xxh3") or NULL if no hash. Valid until message freed.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_object_hash_type(msg: *const TgmMessage, index: usize) -> *const c_char {
    unsafe {
        as_msg(msg)
            .and_then(|m| m.hash_type_strings.get(index))
            .and_then(|opt| opt.as_ref())
            .map(|s| s.as_ptr())
            .unwrap_or(ptr::null())
    }
}

/// Returns the hash value hex string or NULL if no hash. Valid until message freed.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_object_hash_value(msg: *const TgmMessage, index: usize) -> *const c_char {
    unsafe {
        as_msg(msg)
            .and_then(|m| m.hash_value_strings.get(index))
            .and_then(|opt| opt.as_ref())
            .map(|s| s.as_ptr())
            .unwrap_or(ptr::null())
    }
}

/// Returns `true` when the object at `obj_index` carries at least one
/// non-finite bitmask (NaN, `+∞`, or `−∞`).
///
/// Only ever `true` for a handle produced by [`tgm_decode_with_masks`];
/// every other decode path applies restoration in place and retains no
/// masks, so this returns `false` for their handles.  Returns `false`
/// for a null handle or an out-of-range `obj_index`.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_object_has_masks(msg: *const TgmMessage, obj_index: usize) -> bool {
    unsafe {
        as_msg(msg)
            .and_then(|m| m.object_masks.get(obj_index))
            .is_some_and(|set| !set.is_empty())
    }
}

/// Fetch one non-finite bitmask kind for a mask-aware decoded object.
///
/// Returns the mask as an owned `tgm_bytes_t` with **one byte per
/// tensor element** in row-major (descriptor-shape) order: `0x01` where
/// the element held the requested non-finite kind at encode time,
/// `0x00` otherwise.  `out->len` equals the element count (the shape
/// product).  For complex dtypes a single byte covers BOTH the real and
/// imaginary components (see `plans/WIRE_FORMAT.md` §6.5.2).  Free the
/// returned buffer with `tgm_bytes_free`.
///
/// Returns an **empty** buffer (`{ data = NULL, len = 0 }`) — which
/// `tgm_bytes_free` accepts as a no-op — in two non-error situations:
/// the object carried no mask of that `kind`, or the handle was not
/// produced by [`tgm_decode_with_masks`].  Distinguish "absent" from an
/// argument error via [`tgm_last_error`]: a null handle, out-of-range
/// `obj_index`, or an unknown `kind` set the last error and also return
/// an empty buffer; a genuinely absent mask does not touch it.
///
/// `kind` is one of the `TGM_MASK_KIND_NAN` / `_POS_INF` / `_NEG_INF`
/// constants ([`TgmMaskKind`]).
#[unsafe(no_mangle)]
pub extern "C" fn tgm_object_mask(msg: *const TgmMessage, obj_index: usize, kind: i32) -> TgmBytes {
    let empty = TgmBytes {
        data: ptr::null_mut(),
        len: 0,
    };

    let Some(m) = (unsafe { as_msg(msg) }) else {
        set_last_error("null message handle");
        return empty;
    };
    if obj_index >= m.objects.len() {
        set_last_error(&format!(
            "object index {} out of range (num_objects={})",
            obj_index,
            m.objects.len()
        ));
        return empty;
    }
    let Some(kind) = TgmMaskKind::from_c(kind) else {
        set_last_error(&unknown_constant("kind", kind, "TGM_MASK_KIND_"));
        return empty;
    };
    // Only `tgm_decode_with_masks` keeps mask sets.
    let Some(set) = m.object_masks.get(obj_index) else {
        return empty;
    };

    let slot = match kind {
        TgmMaskKind::Nan => &set.nan,
        TgmMaskKind::PosInf => &set.pos_inf,
        TgmMaskKind::NegInf => &set.neg_inf,
    };

    // Absent kind → clean empty buffer (not an error; do not touch the
    // last-error slot so callers can tell it apart from a bad argument).
    let Some(bits) = slot else {
        return empty;
    };

    // `into_boxed_slice().into_vec()` guarantees capacity == len so the
    // matching `tgm_bytes_free` (`Vec::from_raw_parts(_, len, len)`) is
    // sound even if `collect` over-allocated.
    let mut bytes: Vec<u8> = bits
        .iter()
        .map(|&b| u8::from(b))
        .collect::<Vec<u8>>()
        .into_boxed_slice()
        .into_vec();
    let result = TgmBytes {
        data: bytes.as_mut_ptr(),
        len: bytes.len(),
    };
    std::mem::forget(bytes);
    result
}

/// Free a decoded message handle.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_message_free(msg: *mut TgmMessage) {
    if !msg.is_null() {
        unsafe {
            drop(Box::from_raw(msg));
        }
    }
}

// ---------------------------------------------------------------------------
// Metadata accessors
// ---------------------------------------------------------------------------

/// Returns the wire format version.
///
/// Sourced from [`tensogram::WIRE_VERSION`] since v3 decoders reject any
/// other version at preamble parse time.  The CBOR metadata frame
/// carries no `version` key of its own (see
/// `plans/WIRE_FORMAT.md` §6.1).  Returns `0` for a null handle.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_metadata_version(meta: *const TgmMetadata) -> u64 {
    if meta.is_null() {
        return 0;
    }
    tensogram::WIRE_VERSION as u64
}

/// Returns the number of objects described in the global metadata.
///
/// Returns the length of the `base` array, which has one entry per data object.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_metadata_num_objects(meta: *const TgmMetadata) -> usize {
    if meta.is_null() {
        return 0;
    }
    unsafe { (*meta).global_metadata.base.len() }
}

/// Look up a string value by dot-notation key (e.g. "mars.class").
///
/// Text is returned as-is; integer / float / bool leaves are coerced to their
/// string form.  Returns NULL if the key is not found, the value is a container
/// (map / array), null, or bytes, or the value contains an interior NUL byte
/// (not representable as a C string).
/// The pointer is valid until the metadata handle is freed.
///
/// The pseudo-key `"version"` is special-cased: it returns the wire-format
/// version from the message preamble (see [`tgm_metadata_version`]), not a
/// CBOR `version` field.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_metadata_get_string(
    meta: *const TgmMetadata,
    key: *const c_char,
) -> *const c_char {
    if meta.is_null() || key.is_null() {
        return ptr::null();
    }

    let key_str = match unsafe { CStr::from_ptr(key) }.to_str() {
        Ok(s) => s,
        Err(_) => return ptr::null(),
    };

    let m = unsafe { &(*meta) };
    match lookup_string_key(&m.global_metadata, key_str) {
        Some(s) => cache_cstr(m, key_str.to_string(), || s),
        None => ptr::null(),
    }
}

/// Look up an integer value by dot-notation key.
/// Returns `default_val` if the key is not found or is not an integer.
///
/// The pseudo-key `"version"` is special-cased: it returns the wire-format
/// version from the message preamble (see [`tgm_metadata_version`]), not a
/// CBOR `version` field.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_metadata_get_int(
    meta: *const TgmMetadata,
    key: *const c_char,
    default_val: i64,
) -> i64 {
    if meta.is_null() || key.is_null() {
        return default_val;
    }

    let key_str = match unsafe { CStr::from_ptr(key) }.to_str() {
        Ok(s) => s,
        Err(_) => return default_val,
    };

    let m = unsafe { &(*meta) };
    lookup_int_key(&m.global_metadata, key_str).unwrap_or(default_val)
}

/// Look up a float value by dot-notation key.  Integer leaves are widened to
/// `f64`.  Returns `default_val` if the key is not found or the value is not
/// numeric.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_metadata_get_float(
    meta: *const TgmMetadata,
    key: *const c_char,
    default_val: f64,
) -> f64 {
    if meta.is_null() || key.is_null() {
        return default_val;
    }

    let key_str = match unsafe { CStr::from_ptr(key) }.to_str() {
        Ok(s) => s,
        Err(_) => return default_val,
    };

    let m = unsafe { &(*meta) };
    lookup_float_key(&m.global_metadata, key_str).unwrap_or(default_val)
}

// ---------------------------------------------------------------------------
// Per-object metadata accessors
//
// The message-level getters above search `base` and return the first match,
// so `base[i]` for a multi-object message is unreachable through them.  These
// `_at` variants scope the lookup to a single object — the C equivalent of
// Rust's `meta.base[obj_index].get(key)` — so a caller can walk every object.
// ---------------------------------------------------------------------------

/// Look up a string value in object `obj_index`'s metadata by dot-notation key
/// (e.g. `"shortName"`, `"mars.class"`, `"geometry.gridType"`).
///
/// Scoped to `base[obj_index]` only — no cross-object first-match, no `extra`
/// fallback, and `_reserved_` is skipped at the first level (use the object
/// accessors for the tensor shape/dtype).  Integer / float / bool leaves are
/// coerced to their string form.
///
/// Returns NULL if the handle is null, `obj_index` is out of range, the key is
/// absent, the value is a container (map / array), null, or bytes, or the value
/// contains an interior NUL byte (not representable as a C string).  The pointer
/// is valid until the metadata handle is freed.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_metadata_get_string_at(
    meta: *const TgmMetadata,
    obj_index: usize,
    key: *const c_char,
) -> *const c_char {
    if meta.is_null() || key.is_null() {
        return ptr::null();
    }
    let key_str = match unsafe { CStr::from_ptr(key) }.to_str() {
        Ok(s) => s,
        Err(_) => return ptr::null(),
    };
    let m = unsafe { &(*meta) };
    match m
        .global_metadata
        .get_value_at(obj_index, key_str)
        .and_then(cbor_as_string)
    {
        Some(s) => cache_cstr(m, format!("{obj_index}\0{key_str}"), || s),
        None => ptr::null(),
    }
}

/// Look up an integer value in object `obj_index`'s metadata by dot-notation
/// key.  Returns `default_val` if the handle is null, `obj_index` is out of
/// range, the key is absent, or the value is not an integer.  See
/// [`tgm_metadata_get_string_at`] for scoping rules.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_metadata_get_int_at(
    meta: *const TgmMetadata,
    obj_index: usize,
    key: *const c_char,
    default_val: i64,
) -> i64 {
    if meta.is_null() || key.is_null() {
        return default_val;
    }
    let key_str = match unsafe { CStr::from_ptr(key) }.to_str() {
        Ok(s) => s,
        Err(_) => return default_val,
    };
    let m = unsafe { &(*meta) };
    m.global_metadata
        .get_value_at(obj_index, key_str)
        .and_then(cbor_as_i64)
        .unwrap_or(default_val)
}

/// Look up a float value in object `obj_index`'s metadata by dot-notation key.
/// Returns `default_val` if the handle is null, `obj_index` is out of range,
/// the key is absent, or the value is not numeric.  Integer leaves are widened
/// to `f64`.  See [`tgm_metadata_get_string_at`] for scoping rules.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_metadata_get_float_at(
    meta: *const TgmMetadata,
    obj_index: usize,
    key: *const c_char,
    default_val: f64,
) -> f64 {
    if meta.is_null() || key.is_null() {
        return default_val;
    }
    let key_str = match unsafe { CStr::from_ptr(key) }.to_str() {
        Ok(s) => s,
        Err(_) => return default_val,
    };
    let m = unsafe { &(*meta) };
    m.global_metadata
        .get_value_at(obj_index, key_str)
        .and_then(cbor_as_f64)
        .unwrap_or(default_val)
}

/// Serialise object `obj_index`'s full metadata (`base[obj_index]`) to a JSON
/// object string — including any `_reserved_.tensor` descriptor.
///
/// This is the enumerate-everything companion to the typed getters: a caller
/// that does not know the key set ahead of time (e.g. a metadata viewer) can
/// display or parse the whole object without walking CBOR itself.  Returns
/// NULL for a null handle or an out-of-range `obj_index`.  The pointer is valid
/// until the metadata handle is freed.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_metadata_object_to_json(
    meta: *const TgmMetadata,
    obj_index: usize,
) -> *const c_char {
    if meta.is_null() {
        return ptr::null();
    }
    let m = unsafe { &(*meta) };
    let Some(entry) = m.global_metadata.base.get(obj_index) else {
        return ptr::null();
    };
    cache_cstr(m, format!("\0json\0{obj_index}"), || {
        cbor_map_to_json(entry).to_string()
    })
}

/// Serialise the whole global metadata to a JSON object string, shaped
/// `{ "base": [...], "_reserved_": {...}, "_extra_": {...} }` (empty sections
/// omitted).  Returns NULL for a null handle; the pointer is valid until the
/// metadata handle is freed.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_metadata_to_json(meta: *const TgmMetadata) -> *const c_char {
    if meta.is_null() {
        return ptr::null();
    }
    let m = unsafe { &(*meta) };
    cache_cstr(m, "\0json".to_string(), || {
        let gm = &m.global_metadata;
        let mut root = serde_json::Map::new();
        if !gm.base.is_empty() {
            let base: Vec<serde_json::Value> = gm.base.iter().map(cbor_map_to_json).collect();
            root.insert("base".to_string(), serde_json::Value::Array(base));
        }
        if !gm.reserved.is_empty() {
            root.insert("_reserved_".to_string(), cbor_map_to_json(&gm.reserved));
        }
        if !gm.extra.is_empty() {
            root.insert("_extra_".to_string(), cbor_map_to_json(&gm.extra));
        }
        serde_json::Value::Object(root).to_string()
    })
}

// ---------------------------------------------------------------------------
// Value cursor (precise, zero-copy metadata access — plan §6.2)
//
// The value cursor is the single primitive for existence, typed extraction,
// enumeration and structural navigation, mirroring `tensogram::MetaValue`.
//
// **Scoping.** `tgm_metadata_get` / `tgm_metadata_has` are *message-level*:
// first match across `base[0..]` (skipping `_reserved_` at the first segment),
// then fall back to `_extra_` (an explicit `extra.` / `_extra_.` prefix targets
// `_extra_` directly). `tgm_metadata_get_at` / `tgm_metadata_has_at` are
// *per-object*: scoped to `base[obj]` only — no cross-object first-match, no
// `_extra_` fallback, `_reserved_` hidden at the first segment. `_reserved_` is
// therefore hidden from the path getters but *visible* when enumerating a
// section via `tgm_metadata_object`.
//
// **Lifetime.** Every `const tgm_value_t*` (and the `ptr+len` string/bytes it
// yields) is a **borrowed** view owned by the `tgm_metadata_t`; it is valid
// until `tgm_metadata_free` and must **never** be freed by the caller.
//
// **Coercion.** None. `tgm_value_as_string` is text-only, `tgm_value_as_i64` /
// `tgm_value_as_u64` are integer-only (each reporting range success), and
// `tgm_value_as_f64` accepts a float or an integer widened to `f64`. "Wrong
// type" is reported distinctly (false / NULL) from "absent" (a NULL handle from
// the lookup). A stored `0` / `""` / null is thus unambiguously present.
// ---------------------------------------------------------------------------

/// The kind of a metadata value (cbindgen: `tgm_value_type`, variants
/// `TGM_VALUE_TYPE_*`).
///
/// Mirrors [`tensogram::MetaType`]. CBOR integers are i128-backed and surface
/// as a single [`TgmValueType::Int`]; use [`tgm_value_as_i64`] /
/// [`tgm_value_as_u64`] to extract with range checking.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TgmValueType {
    Null,
    Bool,
    Int,
    Float,
    String,
    Bytes,
    Array,
    Map,
}

impl From<MetaType> for TgmValueType {
    fn from(t: MetaType) -> Self {
        match t {
            MetaType::Null => TgmValueType::Null,
            MetaType::Bool => TgmValueType::Bool,
            MetaType::Int => TgmValueType::Int,
            MetaType::Float => TgmValueType::Float,
            MetaType::String => TgmValueType::String,
            MetaType::Bytes => TgmValueType::Bytes,
            MetaType::Array => TgmValueType::Array,
            MetaType::Map => TgmValueType::Map,
        }
    }
}

/// Opaque borrowed value cursor (cbindgen: `tgm_value_t`).
///
/// A handle wraps a borrowing [`MetaValue`] cursor plus a back-pointer to the
/// owning [`TgmMetadata`] (so nested navigators can allocate arena-backed
/// children). It is **borrowed**: the caller never frees it; it is valid until
/// `tgm_metadata_free`. cbindgen emits it opaque (private fields, no `repr`),
/// exactly like `tgm_metadata_t`.
pub struct TgmValue {
    /// Borrowed cursor into the owning handle's parsed metadata. The `'static`
    /// lifetime is a controlled fiction — see [`store_value`]'s invariant.
    value: MetaValue<'static>,
    /// Back-pointer to the owning handle. Never dereferenced after
    /// `tgm_metadata_free` (the handle it points to owns this arena entry, so
    /// both die together).
    owner: *const TgmMetadata,
}

/// Store a borrowed [`MetaValue`] cursor in the metadata handle's append-only
/// arena and return a borrowed `*const TgmValue` for C.
///
/// # Soundness invariant
///
/// The returned handle borrows into `m.global_metadata`, which is owned by the
/// same `TgmMetadata` and is never mutated or moved after construction. The
/// arena (`m.value_arena`) is dropped together with `global_metadata` at
/// `tgm_metadata_free`, so every stored cursor is valid for exactly the
/// handle's lifetime — the borrowed-until-free contract the C API documents.
/// Widening the cursor's lifetime to `'static` is therefore sound: no stored
/// handle can outlive the data it points at.
///
/// Boxing keeps each cursor at a stable heap address; pushing the `Box` into
/// the arena `Vec` (which may reallocate) only moves the `Box` pointer, never
/// the pointed-to [`TgmValue`], so the returned pointer stays valid for the
/// handle's whole life (the arena is append-only — never cleared mid-life).
fn store_value(m: &TgmMetadata, v: MetaValue<'_>) -> *const TgmValue {
    // SAFETY: lifetime widening only — see the soundness invariant above. The
    // cursor borrows data owned by `m` that outlives the arena, so extending
    // its lifetime to `'static` is sound for as long as the handle (and thus
    // the arena) lives. `MetaValue` is `Copy` and holds only shared references,
    // so this transmute changes no bit pattern beyond the (erased) lifetime.
    let value: MetaValue<'static> =
        unsafe { std::mem::transmute::<MetaValue<'_>, MetaValue<'static>>(v) };
    let boxed = Box::new(TgmValue {
        value,
        owner: std::ptr::from_ref(m),
    });
    let handle_ptr: *const TgmValue = std::ptr::addr_of!(*boxed);
    m.value_arena.borrow_mut().push(boxed);
    handle_ptr
}

/// Reborrow a `const tgm_value_t*` as `&TgmValue`, treating NULL as `None`.
///
/// # Safety
///
/// `v` must be NULL or a still-live pointer returned by one of the
/// `tgm_metadata_*` / `tgm_value_*` accessors (i.e. arena-backed by a
/// `tgm_metadata_t` that has not been freed).
unsafe fn value_handle<'a>(v: *const TgmValue) -> Option<&'a TgmValue> {
    unsafe { v.as_ref() }
}

/// Look up a metadata value by dot-notation path (message-level).
///
/// Message-level scoping: first match across `base[0..]` (skipping `_reserved_`
/// at the first segment), then `_extra_` fallback; an explicit `extra.` /
/// `_extra_.` prefix targets `_extra_` directly. Presence ⇔ a non-NULL handle,
/// so a stored `0` / `""` / null is distinguishable from an absent key.
///
/// Returns a **borrowed** `tgm_value_t*` (valid until `tgm_metadata_free`,
/// never freed by the caller), or NULL if `meta` / `path` is NULL, `path` is
/// not valid UTF-8, or the path is absent. Inspect the value with
/// `tgm_value_get_type` and the precise (no-coercion) `tgm_value_as_*` /
/// navigation accessors. Unlike the legacy `tgm_metadata_get_string`, there is
/// no `version` pseudo-key here (the wire version lives in the preamble — use
/// `tgm_metadata_version`).
#[unsafe(no_mangle)]
pub extern "C" fn tgm_metadata_get(
    meta: *const TgmMetadata,
    path: *const c_char,
) -> *const TgmValue {
    if meta.is_null() || path.is_null() {
        return ptr::null();
    }
    let path_str = match unsafe { CStr::from_ptr(path) }.to_str() {
        Ok(s) => s,
        Err(_) => return ptr::null(),
    };
    let m = unsafe { &*meta };
    match m.global_metadata.get(path_str) {
        Some(v) => store_value(m, v),
        None => ptr::null(),
    }
}

/// Look up a metadata value by dot-notation path, scoped to object
/// `obj_index` (`base[obj_index]` only).
///
/// Per-object scoping: no cross-object first-match, no `_extra_` fallback, and
/// `_reserved_` hidden at the first segment (use `tgm_metadata_object` to
/// enumerate `_reserved_`). Returns a **borrowed** `tgm_value_t*` (valid until
/// `tgm_metadata_free`, never freed by the caller), or NULL if `meta` / `path`
/// is NULL, `path` is not valid UTF-8, `obj_index` is out of range, or the path
/// is absent.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_metadata_get_at(
    meta: *const TgmMetadata,
    obj_index: usize,
    path: *const c_char,
) -> *const TgmValue {
    if meta.is_null() || path.is_null() {
        return ptr::null();
    }
    let path_str = match unsafe { CStr::from_ptr(path) }.to_str() {
        Ok(s) => s,
        Err(_) => return ptr::null(),
    };
    let m = unsafe { &*meta };
    match m.global_metadata.get_at(obj_index, path_str) {
        Some(v) => store_value(m, v),
        None => ptr::null(),
    }
}

/// Existence check for a message-level dot-notation path.
///
/// Answers *presence* for any type (including CBOR null), the cheap companion
/// to `tgm_metadata_get` with the same scoping (first match across `base`, then
/// `_extra_`; `_reserved_` hidden at the first segment). Returns `false` for a
/// NULL handle, a NULL / non-UTF-8 `path`, or an absent path.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_metadata_has(meta: *const TgmMetadata, path: *const c_char) -> bool {
    if meta.is_null() || path.is_null() {
        return false;
    }
    let path_str = match unsafe { CStr::from_ptr(path) }.to_str() {
        Ok(s) => s,
        Err(_) => return false,
    };
    unsafe { &*meta }.global_metadata.contains(path_str)
}

/// Existence check for a per-object dot-notation path (`base[obj_index]` only).
///
/// Same per-object scoping as `tgm_metadata_get_at` (no cross-object match, no
/// `_extra_` fallback, `_reserved_` hidden at the first segment). Returns
/// `false` for a NULL handle, a NULL / non-UTF-8 `path`, an out-of-range
/// `obj_index`, or an absent path.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_metadata_has_at(
    meta: *const TgmMetadata,
    obj_index: usize,
    path: *const c_char,
) -> bool {
    if meta.is_null() || path.is_null() {
        return false;
    }
    let path_str = match unsafe { CStr::from_ptr(path) }.to_str() {
        Ok(s) => s,
        Err(_) => return false,
    };
    unsafe { &*meta }
        .global_metadata
        .contains_at(obj_index, path_str)
}

/// View object `obj_index`'s full metadata map (`base[obj_index]`) as a map
/// value for enumeration.
///
/// **Includes** `_reserved_` (parity with Python's `meta.base[i]` and the JSON
/// export), unlike the path getters which hide it. Enumerate with
/// `tgm_value_map_len` / `tgm_value_map_key_at` / `tgm_value_map_value_at`, or
/// look up a single key with `tgm_value_map_get`. Returns a **borrowed**
/// `tgm_value_t*` (valid until `tgm_metadata_free`, never freed by the caller),
/// or NULL for a NULL handle or an out-of-range `obj_index`.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_metadata_object(
    meta: *const TgmMetadata,
    obj_index: usize,
) -> *const TgmValue {
    if meta.is_null() {
        return ptr::null();
    }
    let m = unsafe { &*meta };
    match m.global_metadata.object(obj_index) {
        Some(v) => store_value(m, v),
        None => ptr::null(),
    }
}

/// View the message-level `_extra_` section as a map value for enumeration.
///
/// Returns a **borrowed** `tgm_value_t*` (valid until `tgm_metadata_free`,
/// never freed by the caller); NULL only for a NULL handle. When there is no
/// `_extra_` data the handle is an empty map (`tgm_value_map_len` == 0), which
/// is distinct from NULL.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_metadata_extra(meta: *const TgmMetadata) -> *const TgmValue {
    if meta.is_null() {
        return ptr::null();
    }
    let m = unsafe { &*meta };
    store_value(m, m.global_metadata.extra_view())
}

/// View the message-level `_reserved_` section as a map value for enumeration.
///
/// The library-managed namespace (e.g. tensor descriptors) that the path
/// getters hide. Returns a **borrowed** `tgm_value_t*` (valid until
/// `tgm_metadata_free`, never freed by the caller); NULL only for a NULL
/// handle. An empty section is an empty map, distinct from NULL.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_metadata_reserved(meta: *const TgmMetadata) -> *const TgmValue {
    if meta.is_null() {
        return ptr::null();
    }
    let m = unsafe { &*meta };
    store_value(m, m.global_metadata.reserved_view())
}

/// The kind of a value handle (`TGM_VALUE_TYPE_*`).
///
/// Returns `TGM_VALUE_TYPE_NULL` both for a NULL handle and for a present CBOR
/// null. To tell them apart, test the handle pointer itself: a NULL pointer is
/// an absent value, whereas a non-NULL handle of type `TGM_VALUE_TYPE_NULL` is
/// a present CBOR null (the typed extractors return `false` for both, so they
/// cannot make this distinction).
#[unsafe(no_mangle)]
pub extern "C" fn tgm_value_get_type(v: *const TgmValue) -> TgmValueType {
    match unsafe { value_handle(v) } {
        Some(h) => h.value.value_type().into(),
        None => TgmValueType::Null,
    }
}

/// Extract a boolean (no coercion).
///
/// Returns `true` and writes `*out` when the handle is a boolean; returns
/// `false` (leaving `*out` untouched) for a NULL handle, a NULL `out`, or any
/// non-boolean value. `*out` is thus written **only** on success.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_value_as_bool(v: *const TgmValue, out: *mut bool) -> bool {
    if out.is_null() {
        return false;
    }
    match unsafe { value_handle(v) }.and_then(|h| h.value.as_bool()) {
        Some(b) => {
            unsafe { *out = b };
            true
        }
        None => false,
    }
}

/// Extract a signed 64-bit integer (integer values only, no coercion).
///
/// Returns `true` and writes `*out` when the handle is an integer in `i64`
/// range; returns `false` (leaving `*out` untouched) for a NULL handle, a NULL
/// `out`, a non-integer value, or an integer outside `i64` range (try
/// `tgm_value_as_u64`). Floats are **not** truncated.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_value_as_i64(v: *const TgmValue, out: *mut i64) -> bool {
    if out.is_null() {
        return false;
    }
    match unsafe { value_handle(v) }.and_then(|h| h.value.as_i64()) {
        Some(i) => {
            unsafe { *out = i };
            true
        }
        None => false,
    }
}

/// Extract an unsigned 64-bit integer (integer values only, no coercion).
///
/// Returns `true` and writes `*out` when the handle is an integer in `u64`
/// range; returns `false` (leaving `*out` untouched) for a NULL handle, a NULL
/// `out`, a non-integer value, or a negative / out-of-range integer.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_value_as_u64(v: *const TgmValue, out: *mut u64) -> bool {
    if out.is_null() {
        return false;
    }
    match unsafe { value_handle(v) }.and_then(|h| h.value.as_u64()) {
        Some(u) => {
            unsafe { *out = u };
            true
        }
        None => false,
    }
}

/// Extract a double (float, or an integer widened to `f64`).
///
/// This is the one accessor that widens: a float extracts as-is and an integer
/// is widened to `f64` (which may lose precision for very large magnitudes).
/// Returns `true` and writes `*out` on success; returns `false` (leaving `*out`
/// untouched) for a NULL handle, a NULL `out`, or a non-numeric value.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_value_as_f64(v: *const TgmValue, out: *mut f64) -> bool {
    if out.is_null() {
        return false;
    }
    match unsafe { value_handle(v) }.and_then(|h| h.value.as_f64()) {
        Some(f) => {
            unsafe { *out = f };
            true
        }
        None => false,
    }
}

/// Borrow a string value as a UTF-8 `ptr + len` (text values only).
///
/// On success returns a **borrowed** pointer into the parsed metadata (valid
/// until `tgm_metadata_free`, never freed by the caller) and writes the byte
/// length to `*len_out`. The buffer is **not** guaranteed NUL-terminated and
/// may contain interior NUL bytes (use `*len_out`, not `strlen`). Returns NULL
/// (leaving `*len_out` untouched) for a NULL handle, a NULL `len_out`, or any
/// non-string value.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_value_as_string(v: *const TgmValue, len_out: *mut usize) -> *const c_char {
    if len_out.is_null() {
        return ptr::null();
    }
    match unsafe { value_handle(v) }.and_then(|h| h.value.as_str()) {
        Some(s) => {
            unsafe { *len_out = s.len() };
            s.as_ptr().cast::<c_char>()
        }
        None => ptr::null(),
    }
}

/// Borrow a byte-string value as a `ptr + len` (byte-string values only).
///
/// On success returns a **borrowed** pointer into the parsed metadata (valid
/// until `tgm_metadata_free`, never freed by the caller) and writes the length
/// to `*len_out`. Returns NULL (leaving `*len_out` untouched) for a NULL
/// handle, a NULL `len_out`, or any non-bytes value. A zero-length byte string
/// still returns a non-NULL pointer with `*len_out == 0`.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_value_as_bytes(v: *const TgmValue, len_out: *mut usize) -> *const u8 {
    if len_out.is_null() {
        return ptr::null();
    }
    match unsafe { value_handle(v) }.and_then(|h| h.value.as_bytes()) {
        Some(b) => {
            unsafe { *len_out = b.len() };
            b.as_ptr()
        }
        None => ptr::null(),
    }
}

/// Number of elements in an array value; `0` for a NULL handle or any
/// non-array value.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_value_array_len(v: *const TgmValue) -> usize {
    match unsafe { value_handle(v) } {
        Some(h) if h.value.value_type() == MetaType::Array => h.value.len(),
        _ => 0,
    }
}

/// Index into an array value.
///
/// Returns a **borrowed** `tgm_value_t*` (valid until `tgm_metadata_free`,
/// never freed by the caller) for the element at `index`, or NULL for a NULL
/// handle, a non-array value, or an out-of-range index.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_value_array_get(v: *const TgmValue, index: usize) -> *const TgmValue {
    let Some(h) = (unsafe { value_handle(v) }) else {
        return ptr::null();
    };
    match h.value.get_index(index) {
        // SAFETY: `h.owner` is the handle that owns this arena entry; it is
        // alive because the caller still holds `v` (borrowed until free).
        Some(child) => store_value(unsafe { &*h.owner }, child),
        None => ptr::null(),
    }
}

/// Number of entries in a map value (including a section map such as
/// `base[i]` / `_extra_` / `_reserved_`); `0` for a NULL handle or any
/// non-map value.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_value_map_len(v: *const TgmValue) -> usize {
    match unsafe { value_handle(v) } {
        Some(h) if h.value.value_type() == MetaType::Map => h.value.len(),
        _ => 0,
    }
}

/// Borrow the `index`-th key of a map value as a UTF-8 `ptr + len`.
///
/// Keys are yielded in iteration order (section maps and canonical CBOR maps
/// are key-sorted). On success returns a **borrowed** pointer (valid until
/// `tgm_metadata_free`, never freed by the caller) and writes the byte length
/// to `*len_out`; the buffer is not guaranteed NUL-terminated. Returns NULL
/// (leaving `*len_out` untouched) for a NULL handle, a NULL `len_out`, a
/// non-map value, an out-of-range index, or a non-text key.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_value_map_key_at(
    v: *const TgmValue,
    index: usize,
    len_out: *mut usize,
) -> *const c_char {
    if len_out.is_null() {
        return ptr::null();
    }
    match unsafe { value_handle(v) }.and_then(|h| h.value.key_at(index)) {
        Some(s) => {
            unsafe { *len_out = s.len() };
            s.as_ptr().cast::<c_char>()
        }
        None => ptr::null(),
    }
}

/// Borrow the `index`-th value of a map value (in the same order as
/// `tgm_value_map_key_at`).
///
/// Returns a **borrowed** `tgm_value_t*` (valid until `tgm_metadata_free`,
/// never freed by the caller), or NULL for a NULL handle, a non-map value, or
/// an out-of-range index.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_value_map_value_at(v: *const TgmValue, index: usize) -> *const TgmValue {
    let Some(h) = (unsafe { value_handle(v) }) else {
        return ptr::null();
    };
    match h.value.value_at(index) {
        // SAFETY: see `tgm_value_array_get`.
        Some(child) => store_value(unsafe { &*h.owner }, child),
        None => ptr::null(),
    }
}

/// Look up a single (non-dotted) key in a map value.
///
/// `key` is one map segment — this does **not** split on `.` (use the
/// dot-notation `tgm_metadata_get` for message-level paths). Returns a
/// **borrowed** `tgm_value_t*` (valid until `tgm_metadata_free`, never freed by
/// the caller), or NULL for a NULL handle, a NULL / non-UTF-8 `key`, a non-map
/// value, or an absent key. On a section map this can reach `_reserved_`
/// (enumeration parity).
#[unsafe(no_mangle)]
pub extern "C" fn tgm_value_map_get(v: *const TgmValue, key: *const c_char) -> *const TgmValue {
    if key.is_null() {
        return ptr::null();
    }
    let Some(h) = (unsafe { value_handle(v) }) else {
        return ptr::null();
    };
    let key_str = match unsafe { CStr::from_ptr(key) }.to_str() {
        Ok(s) => s,
        Err(_) => return ptr::null(),
    };
    match h.value.get_key(key_str) {
        // SAFETY: see `tgm_value_array_get`.
        Some(child) => store_value(unsafe { &*h.owner }, child),
        None => ptr::null(),
    }
}

/// Free a metadata handle.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_metadata_free(meta: *mut TgmMetadata) {
    if !meta.is_null() {
        unsafe {
            drop(Box::from_raw(meta));
        }
    }
}

// ---------------------------------------------------------------------------
// File API
// ---------------------------------------------------------------------------

/// Open an existing Tensogram file for reading.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_file_open(path: *const c_char, out: *mut *mut TgmFile) -> TgmError {
    if path.is_null() || out.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }

    let path_str = match unsafe { CStr::from_ptr(path) }.to_str() {
        Ok(s) => s,
        Err(e) => {
            set_last_error(&format!("invalid UTF-8 in path: {e}"));
            return TgmError::InvalidArg;
        }
    };

    match TensogramFile::open(path_str) {
        Ok(file) => {
            let path_string = CString::new(path_str).unwrap_or_default();
            let handle = Box::new(TgmFile { file, path_string });
            unsafe {
                *out = Box::into_raw(handle);
            }
            TgmError::Ok
        }
        Err(e) => {
            set_last_error(&e.to_string());
            to_error_code(&e)
        }
    }
}

/// Create a new Tensogram file for writing.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_file_create(path: *const c_char, out: *mut *mut TgmFile) -> TgmError {
    if path.is_null() || out.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }

    let path_str = match unsafe { CStr::from_ptr(path) }.to_str() {
        Ok(s) => s,
        Err(e) => {
            set_last_error(&format!("invalid UTF-8 in path: {e}"));
            return TgmError::InvalidArg;
        }
    };

    match TensogramFile::create(path_str) {
        Ok(file) => {
            let path_string = CString::new(path_str).unwrap_or_default();
            let handle = Box::new(TgmFile { file, path_string });
            unsafe {
                *out = Box::into_raw(handle);
            }
            TgmError::Ok
        }
        Err(e) => {
            set_last_error(&e.to_string());
            to_error_code(&e)
        }
    }
}

/// Count messages in the file (may trigger lazy scan).
#[unsafe(no_mangle)]
pub extern "C" fn tgm_file_message_count(file: *mut TgmFile, out_count: *mut usize) -> TgmError {
    if file.is_null() || out_count.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }

    let f = unsafe { &(*file).file };
    match f.message_count() {
        Ok(count) => {
            unsafe {
                *out_count = count;
            }
            TgmError::Ok
        }
        Err(e) => {
            set_last_error(&e.to_string());
            to_error_code(&e)
        }
    }
}

/// Decode message at `index` from the file.
/// On success fills `out` with a `TgmMessage` handle.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_file_decode_message(
    file: *mut TgmFile,
    index: usize,
    native_byte_order: i32,
    threads: u32,
    verify_hash: i32,
    out: *mut *mut TgmMessage,
) -> TgmError {
    tgm_file_decode_message_with_options(
        file,
        index,
        native_byte_order,
        threads,
        verify_hash,
        ptr::null(),
        out,
    )
}

/// Decode message at `index` from the file, with decode mask options.
///
/// Like [`tgm_file_decode_message`] but takes a [`TgmDecodeMaskOptions`]
/// pointer, as [`tgm_decode_with_options`] does.  `NULL` restores NaN /
/// Inf, the default.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_file_decode_message_with_options(
    file: *mut TgmFile,
    index: usize,
    native_byte_order: i32,
    threads: u32,
    verify_hash: i32,
    mask_options: *const TgmDecodeMaskOptions,
    out: *mut *mut TgmMessage,
) -> TgmError {
    if file.is_null() || out.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }

    let f = unsafe { &(*file).file };
    let mut options = DecodeOptions {
        native_byte_order: native_byte_order != 0,
        threads,
        verify_hash: verify_hash != 0,
        ..Default::default()
    };
    unsafe { apply_decode_mask_options(&mut options, mask_options) };

    match f.decode_message(index, &options) {
        Ok((global_metadata, objects)) => {
            // Inline hashes: re-read the raw message bytes and run
            // them through the cheap frame-header walker.  This
            // costs one extra message read (typically memory-
            // mapped) but gives FFI file-path callers parity with
            // the buffer path's hash accessors.  Silent fallback
            // to empty on read error — `decode_message` above
            // already succeeded so this branch is defensive.
            let inline_hashes = f
                .read_message(index)
                .ok()
                .and_then(|bytes| tensogram::framing::data_object_inline_hashes(&bytes).ok())
                .unwrap_or_default();
            let caches = build_message_caches(&objects, &inline_hashes);
            let msg = Box::new(TgmMessage {
                global_metadata,
                objects,
                dtype_strings: caches.dtype_strings,
                type_strings: caches.type_strings,
                byte_order_strings: caches.byte_order_strings,
                filter_strings: caches.filter_strings,
                compression_strings: caches.compression_strings,
                encoding_strings: caches.encoding_strings,
                hash_type_strings: caches.hash_type_strings,
                hash_value_strings: caches.hash_value_strings,
                object_masks: Vec::new(),
            });
            unsafe {
                *out = Box::into_raw(msg);
            }
            TgmError::Ok
        }
        Err(e) => {
            set_last_error(&e.to_string());
            to_error_code(&e)
        }
    }
}

/// Read raw message bytes at `index`.
/// On success fills `out` with a `TgmBytes` buffer.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_file_read_message(
    file: *mut TgmFile,
    index: usize,
    out: *mut TgmBytes,
) -> TgmError {
    if file.is_null() || out.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }

    let f = unsafe { &(*file).file };

    match f.read_message(index) {
        Ok(bytes) => {
            // Rebuild via boxed slice to guarantee capacity == len for tgm_bytes_free.
            let mut bytes = bytes.into_boxed_slice().into_vec();
            let result = TgmBytes {
                data: bytes.as_mut_ptr(),
                len: bytes.len(),
            };
            std::mem::forget(bytes);
            unsafe {
                *out = result;
            }
            TgmError::Ok
        }
        Err(e) => {
            set_last_error(&e.to_string());
            to_error_code(&e)
        }
    }
}

/// Append raw message bytes to the file.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_file_append_raw(
    file: *mut TgmFile,
    buf: *const u8,
    buf_len: usize,
) -> TgmError {
    if file.is_null() || buf.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }

    let data = match unsafe { c_arg_slice(buf, buf_len, "buf") } {
        Ok(s) => s,
        Err(code) => return code,
    };
    let f = unsafe { &mut (*file).file };

    // Write raw bytes using std::fs
    use std::io::Write;
    let path = match f.path() {
        Some(p) => p.to_path_buf(),
        None => {
            set_last_error("append_raw not supported on remote files");
            return TgmError::Remote;
        }
    };
    let result = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .and_then(|mut fh| fh.write_all(data));

    match result {
        Ok(()) => {
            f.invalidate_offsets();
            TgmError::Ok
        }
        Err(e) => {
            set_last_error(&e.to_string());
            TgmError::Io
        }
    }
}

/// Returns the file path as a null-terminated string.
/// The pointer is valid until the file handle is closed.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_file_path(file: *const TgmFile) -> *const c_char {
    if file.is_null() {
        return ptr::null();
    }
    unsafe { (*file).path_string.as_ptr() }
}

/// Encode and append a message to the file.
/// Same JSON schema as `tgm_encode` for `metadata_json`.
///
/// Non-finite-value rejection is on by default in 0.17+; see `tgm_encode`.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_file_append(
    file: *mut TgmFile,
    metadata_json: *const c_char,
    data_ptrs: *const *const u8,
    data_lens: *const usize,
    num_objects: usize,
    hash_algo: *const c_char,
    threads: u32,
) -> TgmError {
    if file.is_null() || metadata_json.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }

    let json_str = match unsafe { CStr::from_ptr(metadata_json) }.to_str() {
        Ok(s) => s,
        Err(e) => {
            set_last_error(&format!("invalid UTF-8 in metadata_json: {e}"));
            return TgmError::InvalidArg;
        }
    };

    let parsed = match unsafe {
        parse_encode_args(
            json_str,
            data_ptrs,
            data_lens,
            num_objects,
            hash_algo,
            threads,
        )
    } {
        Ok(p) => p,
        Err((code, msg)) => {
            set_last_error(&msg);
            return code;
        }
    };

    let pairs: Vec<(&DataObjectDescriptor, &[u8])> = parsed
        .descriptors
        .iter()
        .zip(parsed.data_slices.iter())
        .map(|(d, s)| (d, *s))
        .collect();

    let f = unsafe { &mut (*file).file };
    match f.append(&parsed.global_metadata, &pairs, &parsed.options) {
        Ok(()) => TgmError::Ok,
        Err(e) => {
            set_last_error(&e.to_string());
            to_error_code(&e)
        }
    }
}

/// Close a file handle and release resources.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_file_close(file: *mut TgmFile) {
    if !file.is_null() {
        unsafe {
            drop(Box::from_raw(file));
        }
    }
}

// ---------------------------------------------------------------------------
// Synchronous remote access (Cargo feature `remote`)
// ---------------------------------------------------------------------------
//
// A remote `.tgm` is opened into an ordinary `tgm_file_t`, so every existing
// reader entry point (`tgm_file_message_count`, `tgm_file_read_message`,
// `tgm_file_decode_message`, `tgm_file_iter_*`, …) works unchanged on an S3 /
// GCS / Azure / HTTP source.  This is the blocking counterpart to
// `tgm_async_file_open_remote`; a C caller no longer has to adopt the whole
// async ABI just to read a remote file.
//
// Both entry points are exported unconditionally so consumers linking the
// cdylib never see an undefined symbol.  Without the `remote` feature they
// report — through `tgm_last_error()` — that the build lacks the feature,
// exactly like the async surface does.

/// `true` when `source` is a URL this build can open remotely.
///
/// Mirrors [`tensogram::is_remote_url`]: the recognised schemes are `s3`,
/// `s3a`, `gs`, `az`, `azure`, `http` and `https`, compared
/// case-insensitively.  Plain paths and `file://` URLs are **not** remote —
/// they belong to the local backend ([`tgm_file_open`]).
///
/// Returns `false` — with the reason in [`tgm_last_error`] — for a NULL or
/// non-UTF-8 `source`, and for **every** input when this build was compiled
/// without the `remote` Cargo feature (such a build genuinely cannot open any
/// remote URL, so "not remote for me" is the honest answer; the error message
/// says how to fix it).
#[unsafe(no_mangle)]
pub extern "C" fn tgm_is_remote_url(source: *const c_char) -> bool {
    if source.is_null() {
        set_last_error("null argument");
        return false;
    }
    let source_str = match unsafe { CStr::from_ptr(source) }.to_str() {
        Ok(s) => s,
        Err(e) => {
            set_last_error(&format!("invalid UTF-8 in source: {e}"));
            return false;
        }
    };

    #[cfg(not(feature = "remote"))]
    {
        let _ = source_str;
        set_last_error(
            "tgm_is_remote_url: this build of tensogram-ffi was compiled without \
             the `remote` Cargo feature, so no URL can be opened remotely; \
             rebuild with --features=remote to enable S3/GCS/Azure/HTTP support",
        );
        false
    }

    #[cfg(feature = "remote")]
    {
        tensogram::is_remote_url(source_str)
    }
}

/// Reader-side scan-walker options for [`tgm_file_open_remote`].  Mirrors
/// [`tensogram::RemoteScanOptions`] as a flat, C-visible POD so callers can
/// build it on the stack.
///
/// Pass a `NULL` `TgmRemoteScanOptions*` to use the library defaults
/// (`bidirectional = true`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct TgmRemoteScanOptions {
    /// Enable the meet-in-the-middle (bidirectional) remote walk, which
    /// pairs forward preamble fetches with backward postamble fetches and
    /// roughly halves wall-clock layout discovery on real networks.  `false`
    /// forces a forward-only walk.
    pub bidirectional: bool,
}

/// Marshal the parallel `keys` / `values` C arrays into the `BTreeMap` the
/// core remote backend takes.  `n_options == 0` ignores both pointers (they
/// may be NULL); otherwise both arrays — and every entry in them — must be
/// non-NULL, valid UTF-8 strings.
///
/// # Safety
///
/// When `n_options > 0`, `keys` and `values` must each point to at least
/// `n_options` readable `*const c_char`, each of which is NULL or a
/// NUL-terminated string.
unsafe fn collect_storage_options(
    keys: *const *const c_char,
    values: *const *const c_char,
    n_options: usize,
) -> Result<BTreeMap<String, String>, String> {
    let mut storage = BTreeMap::new();
    if n_options == 0 {
        return Ok(storage);
    }
    if keys.is_null() || values.is_null() {
        return Err(format!(
            "storage option arrays must both be non-NULL when n_options ({n_options}) > 0"
        ));
    }
    let keys = unsafe { c_slice(keys, n_options, "keys") }?;
    let values = unsafe { c_slice(values, n_options, "values") }?;
    for (i, (&kp, &vp)) in keys.iter().zip(values).enumerate() {
        if kp.is_null() || vp.is_null() {
            return Err(format!("storage option {i} has a NULL key or value"));
        }
        let k = unsafe { CStr::from_ptr(kp) }
            .to_str()
            .map_err(|e| format!("invalid UTF-8 in storage key {i}: {e}"))?;
        let v = unsafe { CStr::from_ptr(vp) }
            .to_str()
            .map_err(|e| format!("invalid UTF-8 in storage value {i}: {e}"))?;
        storage.insert(k.to_string(), v.to_string());
    }
    Ok(storage)
}

/// Open a remote `.tgm` (S3 / GCS / Azure / HTTP) for **synchronous** reading.
///
/// The blocking counterpart to `tgm_async_file_open_remote`: on success `*out`
/// receives an ordinary [`tgm_file_t`](TgmFile), so the whole existing file
/// API — [`tgm_file_message_count`], [`tgm_file_read_message`],
/// [`tgm_file_decode_message`], [`tgm_file_iter_create`], … — works unchanged
/// against the remote source.  Close it with [`tgm_file_close`] as usual.
///
/// `keys` / `values` are parallel arrays of `n_options` backend storage
/// options (credentials, region, endpoint, …) forwarded verbatim to the
/// object-store backend; pass `0` / NULL for none.  `opts` configures the scan
/// walker; NULL selects the library defaults (`bidirectional = true`).
///
/// Argument validation (NULL `source` / `out`, malformed option arrays) runs
/// **before** the feature check, so every build answers
/// `TGM_ERROR_INVALID_ARG` to the same mistakes.  Remote failures — an
/// unparseable URL, a missing object, a rejected storage option, transport
/// errors — map to `TGM_ERROR_REMOTE` with the detail in [`tgm_last_error`].
///
/// Always exported so consumers linking the cdylib never see an undefined
/// symbol; a build without the `remote` Cargo feature returns
/// `TGM_ERROR_REMOTE` and explains how to enable it.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_file_open_remote(
    source: *const c_char,
    keys: *const *const c_char,
    values: *const *const c_char,
    n_options: usize,
    opts: *const TgmRemoteScanOptions,
    out: *mut *mut TgmFile,
) -> TgmError {
    if source.is_null() || out.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }
    let source_str = match unsafe { CStr::from_ptr(source) }.to_str() {
        Ok(s) => s,
        Err(e) => {
            set_last_error(&format!("invalid UTF-8 in source: {e}"));
            return TgmError::InvalidArg;
        }
    };
    let storage = match unsafe { collect_storage_options(keys, values, n_options) } {
        Ok(m) => m,
        Err(msg) => {
            set_last_error(&msg);
            return TgmError::InvalidArg;
        }
    };

    #[cfg(not(feature = "remote"))]
    {
        let _ = (source_str, storage, opts);
        set_last_error(
            "tgm_file_open_remote: this build of tensogram-ffi was compiled without \
             the `remote` Cargo feature; rebuild with --features=remote to enable \
             S3/GCS/Azure/HTTP support",
        );
        TgmError::Remote
    }

    #[cfg(feature = "remote")]
    {
        let scan_opts = unsafe { opts.as_ref() }.map(|o| tensogram::RemoteScanOptions {
            bidirectional: o.bidirectional,
        });
        match TensogramFile::open_remote(source_str, &storage, scan_opts) {
            Ok(file) => {
                let path_string = CString::new(source_str).unwrap_or_default();
                let handle = Box::new(TgmFile { file, path_string });
                unsafe {
                    *out = Box::into_raw(handle);
                }
                TgmError::Ok
            }
            Err(e) => {
                set_last_error(&e.to_string());
                to_error_code(&e)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Metadata key lookup helpers
// ---------------------------------------------------------------------------
//
// The dot-path walkers (first-match across `base[i]`, `_extra_` fallback,
// `_reserved_` hiding) now live in `tensogram`'s single source of truth
// (`tensogram::GlobalMetadata::get_value` / `get_value_at`). The legacy
// coercing getters below delegate to those core accessors and keep their own
// display-coercion (`cbor_as_*`) plus the `version` pseudo-key unchanged.

/// Coerce a CBOR value to a display string (text / number / bool).
fn cbor_as_string(v: &ciborium::Value) -> Option<String> {
    match v {
        ciborium::Value::Text(s) => Some(s.clone()),
        ciborium::Value::Integer(i) => {
            let n: i128 = (*i).into();
            Some(n.to_string())
        }
        ciborium::Value::Float(f) => Some(f.to_string()),
        ciborium::Value::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}

/// Coerce a CBOR value to `i64` (integers only).
fn cbor_as_i64(v: &ciborium::Value) -> Option<i64> {
    match v {
        ciborium::Value::Integer(i) => {
            let n: i128 = (*i).into();
            i64::try_from(n).ok()
        }
        _ => None,
    }
}

/// Coerce a CBOR value to `f64` (float, or integer widened).
fn cbor_as_f64(v: &ciborium::Value) -> Option<f64> {
    match v {
        ciborium::Value::Float(f) => Some(*f),
        ciborium::Value::Integer(i) => {
            let n: i128 = (*i).into();
            // i128 → f64 may lose precision for very large integers, but this
            // is the expected behavior for a float accessor on an integer value.
            Some(n as f64)
        }
        _ => None,
    }
}

fn lookup_string_key(global_metadata: &GlobalMetadata, key: &str) -> Option<String> {
    if key.is_empty() {
        return None;
    }
    // `version` is a pseudo-key — the wire-format version lives in the
    // preamble (see `plans/WIRE_FORMAT.md` §3), not in the CBOR metadata
    // frame.  Return the constant so FFI tooling that queries the key
    // keeps seeing `"3"`.
    if key == "version" {
        return Some(tensogram::WIRE_VERSION.to_string());
    }

    global_metadata.get_value(key).and_then(cbor_as_string)
}

fn lookup_int_key(global_metadata: &GlobalMetadata, key: &str) -> Option<i64> {
    // `version` pseudo-key — see `lookup_string_key` for rationale.
    if key == "version" {
        return Some(tensogram::WIRE_VERSION as i64);
    }

    global_metadata.get_value(key).and_then(cbor_as_i64)
}

fn lookup_float_key(global_metadata: &GlobalMetadata, key: &str) -> Option<f64> {
    global_metadata.get_value(key).and_then(cbor_as_f64)
}

/// Convert a CBOR value to a `serde_json::Value` for the metadata JSON export.
///
/// Faithful for the value kinds that appear in tensogram metadata; the
/// awkward cases are handled explicitly:
/// - integers outside `i64`/`u64` range become strings (JSON has no i128),
/// - non-finite floats become `null` (JSON has no NaN/Inf),
/// - byte strings become lowercase hex,
/// - non-text map keys become their debug form (metadata keys are text).
fn cbor_to_json(v: &ciborium::Value) -> serde_json::Value {
    use serde_json::Value as J;
    match v {
        ciborium::Value::Null => J::Null,
        ciborium::Value::Bool(b) => J::Bool(*b),
        ciborium::Value::Integer(i) => {
            let n: i128 = (*i).into();
            if let Ok(x) = i64::try_from(n) {
                J::from(x)
            } else if let Ok(x) = u64::try_from(n) {
                J::from(x)
            } else {
                J::String(n.to_string())
            }
        }
        ciborium::Value::Float(f) => serde_json::Number::from_f64(*f).map_or(J::Null, J::Number),
        ciborium::Value::Text(s) => J::String(s.clone()),
        ciborium::Value::Bytes(b) => {
            // Single allocation — `format!` per byte would allocate a String each.
            use std::fmt::Write as _;
            let mut hex = String::with_capacity(b.len() * 2);
            for byte in b {
                let _ = write!(hex, "{byte:02x}");
            }
            J::String(hex)
        }
        ciborium::Value::Array(a) => J::Array(a.iter().map(cbor_to_json).collect()),
        ciborium::Value::Map(m) => {
            let mut obj = serde_json::Map::with_capacity(m.len());
            for (k, val) in m {
                let key = match k {
                    ciborium::Value::Text(s) => s.clone(),
                    other => format!("{other:?}"),
                };
                obj.insert(key, cbor_to_json(val));
            }
            J::Object(obj)
        }
        // Tag / other exotic kinds are not produced by the metadata encoder.
        _ => J::Null,
    }
}

/// Convert a metadata sub-map (`base[i]`, `_reserved_`, `_extra_`) to a JSON
/// object.  Their keys are always text, unlike a nested `ciborium::Value::Map`,
/// so this is the simple companion to [`cbor_to_json`] used by the exporters.
fn cbor_map_to_json(map: &BTreeMap<String, ciborium::Value>) -> serde_json::Value {
    serde_json::Value::Object(
        map.iter()
            .map(|(k, v)| (k.clone(), cbor_to_json(v)))
            .collect(),
    )
}

/// Cache the string produced by `build` under `key` and return a borrowed
/// pointer valid until the handle is freed, or NULL if the string cannot be a
/// C string (it contains an interior NUL byte).
///
/// This is how every string-returning metadata accessor hands ownership to C
/// without a separate free: the `CString` lives in the handle, so the returned
/// pointer outlives the transient `RefMut`.  `build` runs **only on a cache
/// miss**, so a repeat call (e.g. re-fetching an object's JSON) returns the
/// cached pointer without re-serialising.
///
/// A value with an interior NUL is not representable as a C string, so it
/// yields NULL (the accessors' "no usable value" signal) rather than a
/// silently-truncated empty string.  (Serialised JSON never hits this: serde
/// escapes NUL as `\u0000`.)
///
/// Cache keys are namespaced to avoid collision between the accessors that
/// share the map: message-level `get_string` uses the raw (NUL-free) C key;
/// `get_string_at` uses `"{obj_index}\0{key}"`; the JSON exporters use
/// `"\0json"` / `"\0json\0{obj_index}"` — all disjoint because a C key can
/// neither contain nor start with a NUL.
fn cache_cstr(m: &TgmMetadata, key: String, build: impl FnOnce() -> String) -> *const c_char {
    use std::collections::btree_map::Entry;
    match m.cache.borrow_mut().entry(key) {
        Entry::Occupied(e) => e.into_mut().as_ptr(),
        Entry::Vacant(slot) => match CString::new(build()) {
            Ok(cs) => slot.insert(cs).as_ptr(),
            Err(_) => ptr::null(),
        },
    }
}

// ---------------------------------------------------------------------------
// simple_packing direct access
// ---------------------------------------------------------------------------

/// Compute simple_packing parameters for a set of f64 values.
///
/// Returns TgmError::Ok on success, filling the out-params.
/// Returns Encoding error if data contains NaN.
/// For f32 values use tgm_simple_packing_compute_params_f32.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_simple_packing_compute_params(
    values: *const f64,
    num_values: usize,
    bits_per_value: u32,
    decimal_scale_factor: i32,
    out_reference_value: *mut f64,
    out_binary_scale_factor: *mut i32,
) -> TgmError {
    if values.is_null() || out_reference_value.is_null() || out_binary_scale_factor.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }

    let vals = match unsafe { c_arg_slice(values, num_values, "values") } {
        Ok(s) => s,
        Err(code) => return code,
    };

    let params = tensogram_encodings::simple_packing::compute_params(
        vals,
        bits_per_value,
        decimal_scale_factor,
    );
    write_packing_params(params, out_reference_value, out_binary_scale_factor)
}

/// Compute simple_packing parameters for a set of f32 values.
///
/// The parameters are those that tgm_simple_packing_compute_params gives for
/// the same values as f64.  The out-params and errors are the same.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_simple_packing_compute_params_f32(
    values: *const f32,
    num_values: usize,
    bits_per_value: u32,
    decimal_scale_factor: i32,
    out_reference_value: *mut f64,
    out_binary_scale_factor: *mut i32,
) -> TgmError {
    if values.is_null() || out_reference_value.is_null() || out_binary_scale_factor.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }

    let vals = match unsafe { c_arg_slice(values, num_values, "values") } {
        Ok(s) => s,
        Err(code) => return code,
    };

    let params = tensogram_encodings::simple_packing::compute_params_f32(
        vals,
        bits_per_value,
        decimal_scale_factor,
    );
    write_packing_params(params, out_reference_value, out_binary_scale_factor)
}

/// Fill the out-params of the two parameter computations.  The caller has
/// checked that neither pointer is null.
fn write_packing_params(
    params: Result<
        tensogram_encodings::simple_packing::SimplePackingParams,
        tensogram_encodings::simple_packing::PackingError,
    >,
    out_reference_value: *mut f64,
    out_binary_scale_factor: *mut i32,
) -> TgmError {
    match params {
        Ok(params) => {
            unsafe {
                *out_reference_value = params.reference_value;
                *out_binary_scale_factor = params.binary_scale_factor;
            }
            TgmError::Ok
        }
        Err(e) => {
            set_last_error(&e.to_string());
            TgmError::Encoding
        }
    }
}

// ---------------------------------------------------------------------------
// Metadata utilities: common-key extraction + canonical CBOR check
// ---------------------------------------------------------------------------

/// Extract the metadata keys common to every object of a message.
///
/// Binds [`tensogram::compute_common`].  The input is a **metadata
/// handle** (`tgm_metadata_t*`, as returned by [`tgm_decode_metadata`]
/// or [`tgm_message_metadata`]) — chosen over a raw wire buffer because
/// `compute_common` operates purely on the already-parsed per-object
/// `base` metadata array, so a handle avoids a redundant re-decode and
/// lets callers reuse a metadata handle they already hold.
///
/// `out` receives UTF-8 **JSON object** bytes of the form:
///
/// ```json
/// { "common": { …keys identical across ALL objects… },
///   "remaining": [ { …object 0's varying keys… }, … ] }
/// ```
///
/// `common` holds every key present with an identical value in all
/// objects; `remaining[i]` holds object `i`'s keys that are not common.
/// The library-managed `_reserved_` key is excluded from both (it
/// varies per object).  With zero objects both are empty.  Not
/// NUL-terminated — use `out->len`.  Free with `tgm_bytes_free`.
///
/// Returns `TGM_ERROR_INVALID_ARG` for null pointers, or
/// `TGM_ERROR_ENCODING` if JSON serialization fails.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_compute_common(meta: *const TgmMetadata, out: *mut TgmBytes) -> TgmError {
    if meta.is_null() || out.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }

    let m = unsafe { &*meta };
    let (common, remaining) = compute_common(&m.global_metadata.base);

    let report = serde_json::json!({
        "common": cbor_map_to_json(&common),
        "remaining": remaining
            .iter()
            .map(cbor_map_to_json)
            .collect::<Vec<serde_json::Value>>(),
    });

    match serde_json::to_vec(&report) {
        Ok(json_bytes) => {
            let mut json_bytes = json_bytes.into_boxed_slice().into_vec();
            let result = TgmBytes {
                data: json_bytes.as_mut_ptr(),
                len: json_bytes.len(),
            };
            std::mem::forget(json_bytes);
            unsafe {
                *out = result;
            }
            TgmError::Ok
        }
        Err(e) => {
            set_last_error(&format!("JSON serialization failed: {e}"));
            TgmError::Encoding
        }
    }
}

/// Verify that a CBOR byte string is in RFC 8949 §4.2.1 canonical form
/// (all map keys sorted length-first, then lexicographically by their
/// encoded bytes).
///
/// Binds [`tensogram::verify_canonical_cbor`].  Returns `true` when the
/// bytes parse AND are canonical.  Returns `false` — and records the
/// reason in [`tgm_last_error`] — when the bytes are non-canonical,
/// fail to parse as CBOR, or when `cbor` is NULL with a non-zero
/// `cbor_len`.  An empty input (`cbor_len == 0`) is not valid CBOR and
/// therefore returns `false`.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_verify_canonical_cbor(cbor: *const u8, cbor_len: usize) -> bool {
    if cbor.is_null() && cbor_len > 0 {
        set_last_error("null cbor with non-zero cbor_len");
        return false;
    }
    let Ok(data) = (unsafe { c_arg_slice(cbor, cbor_len, "cbor") }) else {
        return false;
    };
    match verify_canonical_cbor(data) {
        Ok(()) => true,
        Err(e) => {
            set_last_error(&e.to_string());
            false
        }
    }
}

// ---------------------------------------------------------------------------
// Iterator API
// ---------------------------------------------------------------------------

/// Opaque handle for iterating over messages in a byte buffer.
///
/// The caller's buffer must remain valid for the lifetime of this iterator.
pub struct TgmBufferIter {
    offsets: Vec<(usize, usize)>,
    buf_ptr: *const u8,
    pos: usize,
}

/// Create a buffer message iterator.
///
/// Scans `buf` once and stores message boundaries. The buffer must remain
/// valid and unmodified until `tgm_buffer_iter_free` is called.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_buffer_iter_create(
    buf: *const u8,
    buf_len: usize,
    out: *mut *mut TgmBufferIter,
) -> TgmError {
    if buf.is_null() || out.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }
    let data = match unsafe { c_arg_slice(buf, buf_len, "buf") } {
        Ok(s) => s,
        Err(code) => return code,
    };
    let offsets = scan(data);
    let iter = Box::new(TgmBufferIter {
        offsets,
        buf_ptr: buf,
        pos: 0,
    });
    unsafe {
        *out = Box::into_raw(iter);
    }
    TgmError::Ok
}

/// Return the total number of messages in the buffer iterator.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_buffer_iter_count(iter: *const TgmBufferIter) -> usize {
    if iter.is_null() {
        return 0;
    }
    unsafe { (*iter).offsets.len() }
}

/// Advance the buffer iterator. On success, sets `out_buf` and `out_len` to
/// the next message slice (borrowed from the original buffer).
///
/// Returns `TgmError::Ok` if a message is available, `TgmError::EndOfIter`
/// when iteration is exhausted.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_buffer_iter_next(
    iter: *mut TgmBufferIter,
    out_buf: *mut *const u8,
    out_len: *mut usize,
) -> TgmError {
    if iter.is_null() || out_buf.is_null() || out_len.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }
    let it = unsafe { &mut *iter };
    if it.pos >= it.offsets.len() {
        return TgmError::EndOfIter;
    }
    let (offset, length) = it.offsets[it.pos];
    it.pos += 1;
    unsafe {
        *out_buf = it.buf_ptr.add(offset);
        *out_len = length;
    }
    TgmError::Ok
}

/// Free a buffer iterator handle.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_buffer_iter_free(iter: *mut TgmBufferIter) {
    if !iter.is_null() {
        unsafe {
            drop(Box::from_raw(iter));
        }
    }
}

/// Opaque handle for iterating over messages in a file.
pub struct TgmFileIter {
    inner: tensogram::FileMessageIter,
}

/// Create a file message iterator from an open TgmFile.
///
/// Scans the file to locate message boundaries. The file handle remains
/// usable after this call.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_file_iter_create(file: *mut TgmFile, out: *mut *mut TgmFileIter) -> TgmError {
    if file.is_null() || out.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }
    let f = unsafe { &(*file).file };
    match f.iter() {
        Ok(inner) => {
            let iter = Box::new(TgmFileIter { inner });
            unsafe {
                *out = Box::into_raw(iter);
            }
            TgmError::Ok
        }
        Err(e) => {
            set_last_error(&e.to_string());
            to_error_code(&e)
        }
    }
}

/// Advance the file iterator. On success, fills `out` with a `TgmBytes`
/// buffer containing the raw message bytes (caller owns, free with
/// `tgm_bytes_free`).
///
/// Returns `TgmError::Ok` when a message is available, `TgmError::EndOfIter`
/// when iteration is exhausted.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_file_iter_next(iter: *mut TgmFileIter, out: *mut TgmBytes) -> TgmError {
    if iter.is_null() || out.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }
    let it = unsafe { &mut (*iter).inner };
    match it.next() {
        None => TgmError::EndOfIter,
        Some(Err(e)) => {
            set_last_error(&e.to_string());
            to_error_code(&e)
        }
        Some(Ok(bytes)) => {
            // Rebuild via boxed slice to guarantee capacity == len for tgm_bytes_free.
            let mut bytes = bytes.into_boxed_slice().into_vec();
            let result = TgmBytes {
                data: bytes.as_mut_ptr(),
                len: bytes.len(),
            };
            std::mem::forget(bytes);
            unsafe {
                *out = result;
            }
            TgmError::Ok
        }
    }
}

/// Free a file iterator handle.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_file_iter_free(iter: *mut TgmFileIter) {
    if !iter.is_null() {
        unsafe {
            drop(Box::from_raw(iter));
        }
    }
}

/// Opaque handle for iterating over objects within a single message.
pub struct TgmObjectIter {
    inner: tensogram::ObjectIter,
    /// Global metadata parsed from the message header, cloned into each
    /// yielded `TgmMessage` to preserve the original version and extra fields.
    global_metadata: GlobalMetadata,
}

/// Create an object iterator from raw message bytes.
///
/// Parses metadata once, then decodes each object on demand when
/// `tgm_object_iter_next` is called. The global metadata from the
/// original message is preserved in each yielded `TgmMessage`.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_object_iter_create(
    buf: *const u8,
    buf_len: usize,
    native_byte_order: i32,
    verify_hash: i32,
    out: *mut *mut TgmObjectIter,
) -> TgmError {
    tgm_object_iter_create_with_options(
        buf,
        buf_len,
        native_byte_order,
        0,
        verify_hash,
        ptr::null(),
        out,
    )
}

/// Create an object iterator with a thread budget and decode mask options.
///
/// Like [`tgm_object_iter_create`].  `threads` is the budget for decoding
/// each object, as in [`tgm_decode_object`].  `mask_options` is as in
/// [`tgm_decode_with_options`]; `NULL` restores NaN / Inf, the default.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_object_iter_create_with_options(
    buf: *const u8,
    buf_len: usize,
    native_byte_order: i32,
    threads: u32,
    verify_hash: i32,
    mask_options: *const TgmDecodeMaskOptions,
    out: *mut *mut TgmObjectIter,
) -> TgmError {
    if buf.is_null() || out.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }
    let data = match unsafe { c_arg_slice(buf, buf_len, "buf") } {
        Ok(s) => s,
        Err(code) => return code,
    };
    let mut options = DecodeOptions {
        native_byte_order: native_byte_order != 0,
        threads,
        verify_hash: verify_hash != 0,
        ..Default::default()
    };
    unsafe { apply_decode_mask_options(&mut options, mask_options) };

    // Parse global metadata from the message header so we can attach it to
    // each yielded TgmMessage instead of fabricating a default.
    let global_metadata = decode_metadata(data).unwrap_or_default();

    match tensogram::objects(data, options) {
        Ok(inner) => {
            let iter = Box::new(TgmObjectIter {
                inner,
                global_metadata,
            });
            unsafe {
                *out = Box::into_raw(iter);
            }
            TgmError::Ok
        }
        Err(e) => {
            set_last_error(&e.to_string());
            to_error_code(&e)
        }
    }
}

/// Advance the object iterator. On success, fills `out` with a `TgmMessage`
/// handle containing exactly one decoded object (the next in sequence).
///
/// Returns `TgmError::Ok` when an object is available, `TgmError::EndOfIter`
/// when iteration is exhausted. Free each yielded `TgmMessage` with
/// `tgm_message_free`.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_object_iter_next(
    iter: *mut TgmObjectIter,
    out: *mut *mut TgmMessage,
) -> TgmError {
    if iter.is_null() || out.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }
    let it = unsafe { &mut *iter };
    match it.inner.next() {
        None => TgmError::EndOfIter,
        Some(Err(e)) => {
            set_last_error(&e.to_string());
            to_error_code(&e)
        }
        Some(Ok((descriptor, data))) => {
            let global_metadata = it.global_metadata.clone();
            let objects = vec![(descriptor, data)];
            // Iterator path: the object iterator's `data` is the
            // already-decoded payload; the original frame's inline
            // hash slot isn't accessible from this layer without
            // re-reading from the source and re-scanning.  Callers
            // that need per-object hashes should either use
            // `tgm_file_decode_message` (which surfaces the hash
            // via the file-re-read path), or the buffer-based
            // `tgm_decode` if the raw bytes are already in memory.
            let caches = build_message_caches(&objects, &[]);
            let msg = Box::new(TgmMessage {
                global_metadata,
                objects,
                dtype_strings: caches.dtype_strings,
                type_strings: caches.type_strings,
                byte_order_strings: caches.byte_order_strings,
                filter_strings: caches.filter_strings,
                compression_strings: caches.compression_strings,
                encoding_strings: caches.encoding_strings,
                hash_type_strings: caches.hash_type_strings,
                hash_value_strings: caches.hash_value_strings,
                object_masks: Vec::new(),
            });
            unsafe {
                *out = Box::into_raw(msg);
            }
            TgmError::Ok
        }
    }
}

/// Free an object iterator handle.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_object_iter_free(iter: *mut TgmObjectIter) {
    if !iter.is_null() {
        unsafe {
            drop(Box::from_raw(iter));
        }
    }
}

// ---------------------------------------------------------------------------
// Frame walker + message header
// ---------------------------------------------------------------------------

/// A frame's type identifier (cbindgen: `tgm_frame_type`, variants
/// `TGM_FRAME_TYPE_*`).
///
/// Mirrors [`tensogram::FrameType`] value-for-value — these numbers are the
/// wire's frame-type field (see `plans/WIRE_FORMAT.md` §2.2), not an FFI
/// invention. **Type 4 is reserved** (it held the obsolete v2 data-object
/// layout) and therefore has no variant, which is why the sequence skips from
/// 3 to 5. `fortran/test/check_frame_type_enum.sh` guards the generated header
/// against the core enum so the two can never drift.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TgmFrameType {
    /// CBOR global metadata, written in the header (random-access mode).
    HeaderMetadata = 1,
    /// Object index, written in the header (random-access mode).
    HeaderIndex = 2,
    /// Aggregate hash frame, written in the header.
    HeaderHash = 3,
    /// Aggregate hash frame, written in the footer.
    FooterHash = 5,
    /// Object index, written in the footer (streaming mode).
    FooterIndex = 6,
    /// CBOR global metadata, written in the footer (streaming mode).
    FooterMetadata = 7,
    /// Per-object metadata frame immediately preceding a data-object frame.
    PrecederMetadata = 8,
    /// N-dimensional tensor data-object frame — the only data-object type in
    /// v3, and the only frame type with a 20-byte footer.
    Ntensor = 9,
}

impl From<tensogram::FrameType> for TgmFrameType {
    fn from(t: tensogram::FrameType) -> Self {
        match t {
            tensogram::FrameType::HeaderMetadata => TgmFrameType::HeaderMetadata,
            tensogram::FrameType::HeaderIndex => TgmFrameType::HeaderIndex,
            tensogram::FrameType::HeaderHash => TgmFrameType::HeaderHash,
            tensogram::FrameType::FooterHash => TgmFrameType::FooterHash,
            tensogram::FrameType::FooterIndex => TgmFrameType::FooterIndex,
            tensogram::FrameType::FooterMetadata => TgmFrameType::FooterMetadata,
            tensogram::FrameType::PrecederMetadata => TgmFrameType::PrecederMetadata,
            tensogram::FrameType::NTensorFrame => TgmFrameType::Ntensor,
        }
    }
}

/// One frame's structural description plus a **borrowed** view of its content.
///
/// Filled by [`tgm_frame_iter_next`] into caller-provided storage.
///
/// # Lifetime — read this before storing a `TgmFrame`
///
/// `payload` points **into the `msg` buffer the caller passed to
/// [`tgm_frame_iter_create`]** — it is a view, never a copy, and there is
/// nothing to free. It stays valid for exactly as long as `msg` does,
/// independently of any later `tgm_frame_iter_next` call and of
/// `tgm_frame_iter_free`. Copy the bytes out if you need them to outlive the
/// message buffer.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct TgmFrame {
    /// Which kind of frame this is.
    pub frame_type: TgmFrameType,
    /// Frame-type-specific version field from the frame header.
    pub version: u16,
    /// Raw 16-bit frame flags.  Bit 1 is `HASH_PRESENT` (see
    /// [`tgm_frame_has_hash`]); bit 2 of a data object frame is
    /// `TGM_FRAME_FLAG_SZIP_OFFSETS_EXACT`.
    pub flags: u16,
    /// Byte offset of the frame header, relative to the start of `msg`.
    pub offset: usize,
    /// Whole-frame span in bytes: frame header through `ENDF`, excluding any
    /// alignment padding that follows.
    pub length: usize,
    /// Borrowed content bytes: everything between the 16-byte frame header and
    /// the type-specific footer (20 bytes for `TGM_FRAME_TYPE_NTENSOR`, 12 for
    /// every other type). Points into the caller's `msg` — never freed.
    pub payload: *const u8,
    /// Length of `payload` in bytes.
    pub payload_len: usize,
}

/// Opaque lazy cursor over one message's frames (cbindgen:
/// `tgm_frame_iter_t`). Created by [`tgm_frame_iter_create`], advanced with
/// [`tgm_frame_iter_next`], released with [`tgm_frame_iter_free`].
///
/// # Soundness invariant
///
/// The handle stores the caller's message slice with a `'static` lifetime,
/// which is a controlled fiction — exactly like the metadata value cursor's
/// arena (see [`store_value`]). The C contract that makes it sound is stated
/// on [`tgm_frame_iter_create`]: **`msg` must outlive the iterator**. Nothing
/// inside the handle owns or copies the message bytes, so freeing the handle
/// touches only the cursor; the caller's buffer is never read after
/// [`tgm_frame_iter_free`] returns.
pub struct TgmFrameIter {
    /// The borrowed core cursor. Reconstructing it per call is impossible
    /// (its position is private), so the borrow is carried in the handle.
    inner: tensogram::FrameIter<'static>,
}

/// Start a lazy walk over the frames of one message.
///
/// `msg` must point at the start of a message (the `TENSOGRM` preamble magic)
/// — typically a slice obtained from `tgm_scan`. Only the type 1–9 `FR` frames
/// are yielded; the preamble and postamble are not frames, use
/// [`tgm_message_header`] for the envelope.
///
/// Returns NULL — with the reason in `tgm_last_error` — if `msg` is NULL or
/// the preamble does not parse (truncated buffer, wrong magic, unsupported
/// version). Free the returned handle with [`tgm_frame_iter_free`].
///
/// # Lifetime contract
///
/// The iterator **borrows `msg`; `msg` must outlive the iterator** and must
/// not be moved, reallocated, or mutated while the iterator lives. Each frame
/// written by [`tgm_frame_iter_next`] carries a `payload` pointer **into
/// `msg`**, which remains valid for as long as `msg` lives — later `next`
/// calls and `tgm_frame_iter_free` do not invalidate it.
///
/// Binds [`tensogram::frames`].
#[unsafe(no_mangle)]
pub extern "C" fn tgm_frame_iter_create(msg: *const u8, msg_len: usize) -> *mut TgmFrameIter {
    if msg.is_null() {
        set_last_error("null argument");
        return ptr::null_mut();
    }
    // SAFETY: `msg` is non-null and the caller guarantees `msg_len` readable
    // bytes. Naming the borrow `'static` is the lifetime fiction documented on
    // `TgmFrameIter`: the C contract requires `msg` to outlive the handle, and
    // the handle never exposes the slice beyond the borrowed `payload`
    // pointers it hands back, which carry the same contract.
    let data: Result<&'static [u8], _> = unsafe { c_arg_slice(msg, msg_len, "msg") };
    let Ok(data) = data else {
        return ptr::null_mut();
    };
    match tensogram::frames(data) {
        Ok(inner) => Box::into_raw(Box::new(TgmFrameIter { inner })),
        Err(e) => {
            set_last_error(&e.to_string());
            ptr::null_mut()
        }
    }
}

/// Advance the frame cursor, filling `*out` with the next frame.
///
/// Returns `true` when a frame was written. Returns `false` in three cases,
/// which `tgm_last_error` tells apart:
///
/// - **clean end** — every frame has been yielded; the last error is
///   *cleared*, so `tgm_last_error()` returns NULL;
/// - **malformed frame** — the frame chain is truncated or inconsistent; the
///   reason is recorded in `tgm_last_error()` and iteration stops for good;
/// - **invalid argument** — `it` or `out` is NULL; nothing is written.
///
/// Calling this again after any `false` is safe and keeps returning `false`.
///
/// `out->payload` borrows the caller's message buffer — see the lifetime
/// contract on [`tgm_frame_iter_create`].
#[unsafe(no_mangle)]
pub extern "C" fn tgm_frame_iter_next(it: *mut TgmFrameIter, out: *mut TgmFrame) -> bool {
    if it.is_null() || out.is_null() {
        set_last_error("null argument");
        return false;
    }
    let iter = unsafe { &mut *it };
    match iter.inner.next() {
        Some(Ok(info)) => {
            let frame = TgmFrame {
                frame_type: info.frame_type.into(),
                version: info.version,
                flags: info.flags,
                offset: info.offset,
                length: info.length,
                payload: info.payload.as_ptr(),
                payload_len: info.payload.len(),
            };
            unsafe {
                *out = frame;
            }
            true
        }
        Some(Err(e)) => {
            set_last_error(&e.to_string());
            false
        }
        None => {
            // A clean end is not a failure: clear the thread-local error so
            // callers can use `tgm_last_error() != NULL` to detect the
            // malformed-frame case above.
            clear_last_error();
            false
        }
    }
}

/// Free a frame cursor. Releases only the cursor — the caller's message
/// buffer and every `payload` pointer handed out by [`tgm_frame_iter_next`]
/// are untouched and stay valid. NULL is a no-op.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_frame_iter_free(it: *mut TgmFrameIter) {
    if !it.is_null() {
        unsafe {
            drop(Box::from_raw(it));
        }
    }
}

/// `true` if this frame's `HASH_PRESENT` flag is set, i.e. its inline hash
/// slot holds a meaningful digest (see `plans/WIRE_FORMAT.md` §2.5).
///
/// Convenience over `frame->flags` bit 1, and the authoritative answer for a
/// single frame — `TgmMessageHeader::has_hashes_present` is only an advisory
/// message-wide summary. Returns `false` for a NULL `frame`.
///
/// Binds [`tensogram::FrameInfo::has_hash`].
#[unsafe(no_mangle)]
pub extern "C" fn tgm_frame_has_hash(frame: *const TgmFrame) -> bool {
    if frame.is_null() {
        set_last_error("null argument");
        return false;
    }
    // Read the one field needed: a reference to the whole struct would also
    // claim that `frame_type` holds a known constant, which C does not promise.
    let flags = unsafe { ptr::addr_of!((*frame).flags).read() };
    flags & tensogram::wire::FrameFlags::HASH_PRESENT != 0
}

/// A message's envelope (the 24-byte preamble) as a flat C POD.
///
/// Filled by [`tgm_message_header`].  The eight `has_*` members are the
/// preamble's structural flags decoded into named booleans, so callers never
/// touch a raw bitset.  Together they say whether a message is *random-access*
/// (metadata / index / hashes in the **header**) or *streaming* (in the
/// **footer**) without reading a single frame.
///
/// `total_length` is the whole-message byte count, preamble through
/// postamble.  It is `0` in a streaming message whose length was never
/// back-filled — not an error, just "unknown at write time".
#[repr(C)]
pub struct TgmMessageHeader {
    /// Wire-format version (`TGM_WIRE_VERSION` for messages this build writes).
    pub version: u16,
    /// Total message length in bytes, or `0` if a streaming writer never
    /// back-filled it.
    pub total_length: u64,
    /// A `HeaderMetadata` frame is present (random-access mode).
    pub has_header_metadata: bool,
    /// A `FooterMetadata` frame is present (streaming mode).
    pub has_footer_metadata: bool,
    /// A `HeaderIndex` frame is present.
    pub has_header_index: bool,
    /// A `FooterIndex` frame is present.
    pub has_footer_index: bool,
    /// A `HeaderHash` frame is present.
    pub has_header_hashes: bool,
    /// A `FooterHash` frame is present.
    pub has_footer_hashes: bool,
    /// Every data-object frame has a `PrecederMetadata` frame directly before
    /// it; when `false`, none has one.  Says nothing of a message without
    /// data objects.  `tgm_validate` reports a message that breaks this.
    pub has_preceder_metadata: bool,
    /// Advisory: every frame in this message has its per-frame `HASH_PRESENT`
    /// bit set.  For any single frame, `tgm_frame_has_hash` stays authoritative.
    pub has_hashes_present: bool,
}

/// Read a message's envelope without walking its frames.
///
/// `msg` must point at the start of a message (the `TENSOGRM` preamble magic)
/// — typically a slice obtained from `tgm_scan`.  On success writes the decoded
/// preamble to `*out` and returns `TGM_ERROR_OK`.
///
/// Returns `TGM_ERROR_INVALID_ARG` if `msg` or `out` is NULL, or the mapped
/// error code if the preamble does not parse (message truncated, wrong magic,
/// unsupported version); the reason is available from `tgm_last_error` and
/// `*out` is left untouched.
///
/// Binds [`tensogram::message_header`].
#[unsafe(no_mangle)]
pub extern "C" fn tgm_message_header(
    msg: *const u8,
    msg_len: usize,
    out: *mut TgmMessageHeader,
) -> TgmError {
    if msg.is_null() || out.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }
    let data = match unsafe { c_arg_slice(msg, msg_len, "msg") } {
        Ok(s) => s,
        Err(code) => return code,
    };
    match core_message_header(data) {
        Ok(h) => {
            let header = TgmMessageHeader {
                version: h.version,
                total_length: h.total_length,
                has_header_metadata: h.has_header_metadata(),
                has_footer_metadata: h.has_footer_metadata(),
                has_header_index: h.has_header_index(),
                has_footer_index: h.has_footer_index(),
                has_header_hashes: h.has_header_hashes(),
                has_footer_hashes: h.has_footer_hashes(),
                has_preceder_metadata: h.has_preceder_metadata(),
                has_hashes_present: h.has_hashes_present(),
            };
            unsafe {
                *out = header;
            }
            TgmError::Ok
        }
        Err(e) => {
            set_last_error(&e.to_string());
            to_error_code(&e)
        }
    }
}

// ---------------------------------------------------------------------------
// Error code to string
// ---------------------------------------------------------------------------

/// Convert an error code (a `TGM_ERROR_*` constant) to a human-readable
/// string.  Returns a static string (always valid, never NULL); any other
/// value gives `"unknown error"`.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_error_string(err: i32) -> *const c_char {
    let s: &[u8] = match err {
        0 => b"ok\0",
        1 => b"framing error\0",
        2 => b"metadata error\0",
        3 => b"encoding error\0",
        4 => b"compression error\0",
        5 => b"object error\0",
        6 => b"I/O error\0",
        7 => b"hash mismatch\0",
        8 => b"invalid argument\0",
        9 => b"end of iteration\0",
        10 => b"remote error\0",
        11 => b"missing hash\0",
        12 => b"async task timed out\0",
        13 => b"async task cancelled\0",
        _ => b"unknown error\0",
    };
    s.as_ptr() as *const c_char
}

// ---------------------------------------------------------------------------
// Hash utilities
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Unit tests for metadata lookup helpers and JSON parsing
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn make_meta(
        base: Vec<BTreeMap<String, ciborium::Value>>,
        extra: BTreeMap<String, ciborium::Value>,
    ) -> GlobalMetadata {
        GlobalMetadata {
            base,
            extra,
            ..Default::default()
        }
    }

    // ── message-level path walking (delegates to core get_value) ──────

    #[test]
    fn lookup_cbor_empty_key() {
        let meta = make_meta(vec![], BTreeMap::new());
        assert!(meta.get_value("").is_none());
    }

    #[test]
    fn lookup_cbor_dot_only() {
        let meta = make_meta(vec![], BTreeMap::new());
        assert!(meta.get_value(".").is_none());
    }

    #[test]
    fn lookup_cbor_version_returns_none() {
        // version is a preamble field, not a CBOR key (handled by
        // tgm_metadata_version), so the core path walker returns None.
        let meta = make_meta(vec![], BTreeMap::new());
        assert!(meta.get_value("version").is_none());
    }

    #[test]
    fn lookup_cbor_base_match() {
        let mut entry = BTreeMap::new();
        entry.insert("centre".into(), ciborium::Value::Text("ecmwf".into()));
        let meta = make_meta(vec![entry], BTreeMap::new());
        let val = meta.get_value("centre");
        assert!(matches!(val, Some(ciborium::Value::Text(s)) if s == "ecmwf"));
    }

    #[test]
    fn lookup_cbor_extra_fallback() {
        // Key not in base → found in extra
        let mut extra = BTreeMap::new();
        extra.insert("source".into(), ciborium::Value::Text("test".into()));
        let meta = make_meta(vec![], extra);
        let val = meta.get_value("source");
        assert!(matches!(val, Some(ciborium::Value::Text(s)) if s == "test"));
    }

    #[test]
    fn lookup_cbor_no_match() {
        let meta = make_meta(vec![], BTreeMap::new());
        assert!(meta.get_value("nonexistent").is_none());
    }

    #[test]
    fn lookup_cbor_reserved_skipped() {
        let mut entry = BTreeMap::new();
        entry.insert(
            "_reserved_".into(),
            ciborium::Value::Map(vec![(
                ciborium::Value::Text("tensor".into()),
                ciborium::Value::Text("internal".into()),
            )]),
        );
        entry.insert("param".into(), ciborium::Value::Text("2t".into()));
        let meta = make_meta(vec![entry], BTreeMap::new());
        // _reserved_ path should be skipped
        assert!(meta.get_value("_reserved_.tensor").is_none());
        // Regular key should still be found
        assert!(meta.get_value("param").is_some());
    }

    #[test]
    fn lookup_cbor_extra_prefix() {
        let mut extra = BTreeMap::new();
        extra.insert("custom".into(), ciborium::Value::Text("val".into()));
        let meta = make_meta(vec![], extra);
        // _extra_.custom should resolve directly in extra
        let val = meta.get_value("_extra_.custom");
        assert!(matches!(val, Some(ciborium::Value::Text(s)) if s == "val"));
    }

    #[test]
    fn lookup_cbor_extra_alias_prefix() {
        let mut extra = BTreeMap::new();
        extra.insert("custom".into(), ciborium::Value::Text("val".into()));
        let meta = make_meta(vec![], extra);
        // extra.custom should also resolve in extra
        let val = meta.get_value("extra.custom");
        assert!(matches!(val, Some(ciborium::Value::Text(s)) if s == "val"));
    }

    #[test]
    fn lookup_cbor_extra_prefix_alone_returns_none() {
        let meta = make_meta(vec![], BTreeMap::new());
        // Bare "_extra_" without subkey returns None
        assert!(meta.get_value("_extra_").is_none());
        assert!(meta.get_value("extra").is_none());
    }

    #[test]
    fn lookup_cbor_base_wins_over_extra() {
        let mut entry = BTreeMap::new();
        entry.insert("shared".into(), ciborium::Value::Text("from_base".into()));
        let mut extra = BTreeMap::new();
        extra.insert("shared".into(), ciborium::Value::Text("from_extra".into()));
        let meta = make_meta(vec![entry], extra);
        let val = meta.get_value("shared");
        assert!(matches!(val, Some(ciborium::Value::Text(s)) if s == "from_base"));
    }

    #[test]
    fn lookup_cbor_deeply_nested() {
        let e_val = ciborium::Value::Map(vec![(
            ciborium::Value::Text("e".into()),
            ciborium::Value::Text("deep".into()),
        )]);
        let d_val = ciborium::Value::Map(vec![(ciborium::Value::Text("d".into()), e_val)]);
        let c_val = ciborium::Value::Map(vec![(ciborium::Value::Text("c".into()), d_val)]);
        let b_val = ciborium::Value::Map(vec![(ciborium::Value::Text("b".into()), c_val)]);
        let mut entry = BTreeMap::new();
        entry.insert("a".into(), b_val);
        let meta = make_meta(vec![entry], BTreeMap::new());
        let val = meta.get_value("a.b.c.d.e");
        assert!(matches!(val, Some(ciborium::Value::Text(s)) if s == "deep"));
    }

    #[test]
    fn lookup_cbor_multi_base_first_match() {
        let mut entry0 = BTreeMap::new();
        entry0.insert("param".into(), ciborium::Value::Text("2t".into()));
        let mut entry1 = BTreeMap::new();
        entry1.insert("param".into(), ciborium::Value::Text("msl".into()));
        let meta = make_meta(vec![entry0, entry1], BTreeMap::new());
        let val = meta.get_value("param");
        assert!(matches!(val, Some(ciborium::Value::Text(s)) if s == "2t"));
    }

    // ── nested path resolution (delegates to core get_value) ──────────

    #[test]
    fn resolve_cbor_path_empty_remaining() {
        // A single-segment path with no remaining segments returns the value.
        let mut entry = BTreeMap::new();
        entry.insert("k".into(), ciborium::Value::Text("hello".into()));
        let meta = make_meta(vec![entry], BTreeMap::new());
        assert!(matches!(
            meta.get_value("k"),
            Some(ciborium::Value::Text(s)) if s == "hello"
        ));
    }

    #[test]
    fn resolve_cbor_path_non_map_with_remaining() {
        // Cannot descend into a scalar: a remaining segment yields None.
        let mut entry = BTreeMap::new();
        entry.insert("k".into(), ciborium::Value::Text("hello".into()));
        let meta = make_meta(vec![entry], BTreeMap::new());
        assert!(meta.get_value("k.key").is_none());
    }

    #[test]
    fn resolve_cbor_path_map_missing_key() {
        // Descending into a map with an absent next segment yields None.
        let mut entry = BTreeMap::new();
        entry.insert(
            "m".into(),
            ciborium::Value::Map(vec![(
                ciborium::Value::Text("a".into()),
                ciborium::Value::Text("b".into()),
            )]),
        );
        let meta = make_meta(vec![entry], BTreeMap::new());
        assert!(meta.get_value("m.missing").is_none());
    }

    // ── lookup_string_key ──

    #[test]
    fn lookup_string_key_version() {
        let meta = make_meta(vec![], BTreeMap::new());
        assert_eq!(lookup_string_key(&meta, "version"), Some("3".into()));
    }

    #[test]
    fn lookup_string_key_empty() {
        let meta = make_meta(vec![], BTreeMap::new());
        assert!(lookup_string_key(&meta, "").is_none());
    }

    #[test]
    fn lookup_string_key_integer_value() {
        let mut entry = BTreeMap::new();
        entry.insert("count".into(), ciborium::Value::Integer(42.into()));
        let meta = make_meta(vec![entry], BTreeMap::new());
        assert_eq!(lookup_string_key(&meta, "count"), Some("42".into()));
    }

    #[test]
    fn lookup_string_key_float_value() {
        let mut extra = BTreeMap::new();
        extra.insert("temperature".into(), ciborium::Value::Float(98.6));
        let meta = make_meta(vec![], extra);
        assert_eq!(lookup_string_key(&meta, "temperature"), Some("98.6".into()));
    }

    #[test]
    fn lookup_string_key_bool_value() {
        let mut extra = BTreeMap::new();
        extra.insert("flag".into(), ciborium::Value::Bool(true));
        let meta = make_meta(vec![], extra);
        assert_eq!(lookup_string_key(&meta, "flag"), Some("true".into()));
    }

    #[test]
    fn lookup_string_key_null_returns_none() {
        let mut extra = BTreeMap::new();
        extra.insert("nothing".into(), ciborium::Value::Null);
        let meta = make_meta(vec![], extra);
        // Null is not a string/int/float/bool, so returns None
        assert!(lookup_string_key(&meta, "nothing").is_none());
    }

    // ── lookup_int_key ──

    #[test]
    fn lookup_int_key_version() {
        let meta = make_meta(vec![], BTreeMap::new());
        assert_eq!(lookup_int_key(&meta, "version"), Some(3));
    }

    #[test]
    fn lookup_int_key_non_integer() {
        let mut extra = BTreeMap::new();
        extra.insert("str".into(), ciborium::Value::Text("not_int".into()));
        let meta = make_meta(vec![], extra);
        assert!(lookup_int_key(&meta, "str").is_none());
    }

    // ── lookup_float_key ──

    #[test]
    fn lookup_float_key_float() {
        let mut extra = BTreeMap::new();
        extra.insert("val".into(), ciborium::Value::Float(98.6));
        let meta = make_meta(vec![], extra);
        assert_eq!(lookup_float_key(&meta, "val"), Some(98.6));
    }

    #[test]
    fn lookup_float_key_integer_coercion() {
        let mut extra = BTreeMap::new();
        extra.insert("count".into(), ciborium::Value::Integer(42.into()));
        let meta = make_meta(vec![], extra);
        assert_eq!(lookup_float_key(&meta, "count"), Some(42.0));
    }

    #[test]
    fn lookup_float_key_non_numeric() {
        let mut extra = BTreeMap::new();
        extra.insert("str".into(), ciborium::Value::Text("hello".into()));
        let meta = make_meta(vec![], extra);
        assert!(lookup_float_key(&meta, "str").is_none());
    }

    // ── per-object accessors (core get_value_at + _at getters) ────────

    /// Two-object metadata: object 0 = 2t/sfc, object 1 = msl at 500 hPa with
    /// a nested geometry and a `_reserved_.tensor` descriptor.
    fn two_object_meta() -> GlobalMetadata {
        let mut e0 = BTreeMap::new();
        e0.insert("shortName".into(), ciborium::Value::Text("2t".into()));
        e0.insert("level".into(), ciborium::Value::Integer(0.into()));
        e0.insert(
            "_reserved_".into(),
            ciborium::Value::Map(vec![(
                ciborium::Value::Text("tensor".into()),
                ciborium::Value::Map(vec![(
                    ciborium::Value::Text("dtype".into()),
                    ciborium::Value::Text("float64".into()),
                )]),
            )]),
        );

        let mut e1 = BTreeMap::new();
        e1.insert("shortName".into(), ciborium::Value::Text("msl".into()));
        e1.insert("level".into(), ciborium::Value::Integer(500.into()));
        e1.insert("scale".into(), ciborium::Value::Float(0.01));
        e1.insert(
            "geometry".into(),
            ciborium::Value::Map(vec![(
                ciborium::Value::Text("gridType".into()),
                ciborium::Value::Text("regular_ll".into()),
            )]),
        );
        make_meta(vec![e0, e1], BTreeMap::new())
    }

    #[test]
    fn lookup_in_object_scopes_to_index() {
        let m = two_object_meta();
        assert!(matches!(
            m.get_value_at(0, "shortName"),
            Some(ciborium::Value::Text(s)) if s == "2t"
        ));
        assert!(matches!(
            m.get_value_at(1, "shortName"),
            Some(ciborium::Value::Text(s)) if s == "msl"
        ));
    }

    #[test]
    fn lookup_in_object_nested_dot_path() {
        let m = two_object_meta();
        assert!(matches!(
            m.get_value_at(1, "geometry.gridType"),
            Some(ciborium::Value::Text(s)) if s == "regular_ll"
        ));
        // object 0 has no geometry
        assert!(m.get_value_at(0, "geometry.gridType").is_none());
    }

    #[test]
    fn lookup_in_object_skips_reserved() {
        let m = two_object_meta();
        assert!(m.get_value_at(0, "_reserved_.tensor.dtype").is_none());
    }

    #[test]
    fn lookup_in_object_empty_key() {
        let m = two_object_meta();
        assert!(m.get_value_at(0, "").is_none());
    }

    /// Build a live handle and exercise the extern `_at` getters end-to-end.
    fn make_handle(gm: GlobalMetadata) -> TgmMetadata {
        TgmMetadata {
            global_metadata: gm,
            cache: std::cell::RefCell::new(BTreeMap::new()),
            value_arena: std::cell::RefCell::new(Vec::new()),
        }
    }

    #[test]
    fn get_string_at_reads_each_object() {
        let h = make_handle(two_object_meta());
        let hp = &h as *const TgmMetadata;
        let k = CString::new("shortName").unwrap();
        let s0 = tgm_metadata_get_string_at(hp, 0, k.as_ptr());
        let s1 = tgm_metadata_get_string_at(hp, 1, k.as_ptr());
        assert!(!s0.is_null() && !s1.is_null());
        let v0 = unsafe { CStr::from_ptr(s0) }.to_str().unwrap();
        let v1 = unsafe { CStr::from_ptr(s1) }.to_str().unwrap();
        assert_eq!((v0, v1), ("2t", "msl"));
    }

    #[test]
    fn get_int_and_float_at() {
        let h = make_handle(two_object_meta());
        let hp = &h as *const TgmMetadata;
        let level = CString::new("level").unwrap();
        assert_eq!(tgm_metadata_get_int_at(hp, 0, level.as_ptr(), -1), 0);
        assert_eq!(tgm_metadata_get_int_at(hp, 1, level.as_ptr(), -1), 500);
        let scale = CString::new("scale").unwrap();
        assert_eq!(tgm_metadata_get_float_at(hp, 1, scale.as_ptr(), 0.0), 0.01);
        // absent key → default; wrong type → default
        let missing = CString::new("nope").unwrap();
        assert_eq!(tgm_metadata_get_int_at(hp, 0, missing.as_ptr(), 42), 42);
        assert_eq!(tgm_metadata_get_int_at(hp, 1, scale.as_ptr(), 42), 42);
    }

    #[test]
    fn get_at_out_of_range_and_null() {
        let h = make_handle(two_object_meta());
        let hp = &h as *const TgmMetadata;
        let k = CString::new("shortName").unwrap();
        assert!(tgm_metadata_get_string_at(hp, 9, k.as_ptr()).is_null());
        assert_eq!(tgm_metadata_get_int_at(hp, 9, k.as_ptr(), 7), 7);
        assert!(tgm_metadata_get_string_at(ptr::null(), 0, k.as_ptr()).is_null());
    }

    #[test]
    fn object_to_json_roundtrips_via_serde() {
        let h = make_handle(two_object_meta());
        let hp = &h as *const TgmMetadata;
        let p = tgm_metadata_object_to_json(hp, 1);
        assert!(!p.is_null());
        let text = unsafe { CStr::from_ptr(p) }.to_str().unwrap();
        let v: serde_json::Value = serde_json::from_str(text).unwrap();
        assert_eq!(v["shortName"], "msl");
        assert_eq!(v["level"], 500);
        assert_eq!(v["geometry"]["gridType"], "regular_ll");
        // out of range → null
        assert!(tgm_metadata_object_to_json(hp, 9).is_null());
    }

    #[test]
    fn to_json_has_base_array() {
        let h = make_handle(two_object_meta());
        let p = tgm_metadata_to_json(&h as *const TgmMetadata);
        let text = unsafe { CStr::from_ptr(p) }.to_str().unwrap();
        let v: serde_json::Value = serde_json::from_str(text).unwrap();
        assert_eq!(v["base"].as_array().unwrap().len(), 2);
        assert_eq!(v["base"][0]["shortName"], "2t");
    }

    #[test]
    fn cbor_to_json_handles_awkward_kinds() {
        // bytes → hex, non-finite float → null, big int → string
        assert_eq!(
            cbor_to_json(&ciborium::Value::Bytes(vec![0xde, 0xad])),
            serde_json::Value::String("dead".into())
        );
        assert_eq!(
            cbor_to_json(&ciborium::Value::Float(f64::NAN)),
            serde_json::Value::Null
        );
        // u64::MAX exceeds i64 but is a valid CBOR integer → JSON number via u64.
        assert_eq!(
            cbor_to_json(&ciborium::Value::Integer(u64::MAX.into())),
            serde_json::Value::from(u64::MAX)
        );
    }

    #[test]
    fn get_string_at_container_value_is_null() {
        // The key resolves to a map, not a scalar → NULL (not a stringified map).
        let h = make_handle(two_object_meta());
        let k = CString::new("geometry").unwrap();
        assert!(tgm_metadata_get_string_at(&h as *const TgmMetadata, 1, k.as_ptr()).is_null());
    }

    #[test]
    fn get_at_exact_boundary_index() {
        // obj_index == num_objects (the classic off-by-one) must miss, not panic.
        let h = make_handle(two_object_meta());
        let hp = &h as *const TgmMetadata;
        let k = CString::new("shortName").unwrap();
        assert!(tgm_metadata_get_string_at(hp, 2, k.as_ptr()).is_null());
        assert_eq!(tgm_metadata_get_int_at(hp, 2, k.as_ptr(), -1), -1);
        assert!(tgm_metadata_object_to_json(hp, 2).is_null());
    }

    #[test]
    fn json_exporters_null_handle() {
        let k = CString::new("x").unwrap();
        assert!(tgm_metadata_object_to_json(ptr::null(), 0).is_null());
        assert!(tgm_metadata_to_json(ptr::null()).is_null());
        assert!(tgm_metadata_get_int_at(ptr::null(), 0, k.as_ptr(), 5) == 5);
        assert!(tgm_metadata_get_float_at(ptr::null(), 0, k.as_ptr(), 1.5) == 1.5);
    }

    #[test]
    fn to_json_on_empty_metadata_is_empty_object() {
        let h = make_handle(make_meta(vec![], BTreeMap::new()));
        let p = tgm_metadata_to_json(&h as *const TgmMetadata);
        let text = unsafe { CStr::from_ptr(p) }.to_str().unwrap();
        assert_eq!(text, "{}");
    }

    #[test]
    fn cache_cstr_interior_nul_returns_null() {
        // A value with an interior NUL is not representable as a C string, so
        // cache_cstr returns NULL (not a truncated empty string, not a panic).
        let h = make_handle(make_meta(vec![], BTreeMap::new()));
        assert!(cache_cstr(&h, "k".to_string(), || "a\0b".to_string()).is_null());
    }

    #[test]
    fn get_string_at_no_cross_object_bleed() {
        // Only object 1 carries `geometry`; object 0 must not first-match into it.
        let h = make_handle(two_object_meta());
        let hp = &h as *const TgmMetadata;
        let k = CString::new("geometry.gridType").unwrap();
        assert!(tgm_metadata_get_string_at(hp, 0, k.as_ptr()).is_null());
        let s1 = tgm_metadata_get_string_at(hp, 1, k.as_ptr());
        assert_eq!(
            unsafe { CStr::from_ptr(s1) }.to_str().unwrap(),
            "regular_ll"
        );
    }

    #[test]
    fn get_string_at_nul_value_returns_null() {
        // A stored value with an interior NUL is not representable as a C string,
        // so it surfaces as NULL end-to-end (not "", not a panic).
        let mut e = BTreeMap::new();
        e.insert("weird".into(), ciborium::Value::Text("a\0b".into()));
        let h = make_handle(make_meta(vec![e], BTreeMap::new()));
        let k = CString::new("weird").unwrap();
        assert!(tgm_metadata_get_string_at(&h as *const TgmMetadata, 0, k.as_ptr()).is_null());
    }

    #[test]
    fn get_float_at_wrong_type_returns_default() {
        // base[0].shortName is text → the float accessor yields the default.
        let h = make_handle(two_object_meta());
        let k = CString::new("shortName").unwrap();
        assert_eq!(
            tgm_metadata_get_float_at(&h as *const TgmMetadata, 0, k.as_ptr(), 9.5),
            9.5
        );
    }

    #[test]
    fn object_to_json_serialises_arrays() {
        let mut e = BTreeMap::new();
        e.insert(
            "pl".into(),
            ciborium::Value::Array(vec![
                ciborium::Value::Integer(1.into()),
                ciborium::Value::Integer(2.into()),
            ]),
        );
        let h = make_handle(make_meta(vec![e], BTreeMap::new()));
        let p = tgm_metadata_object_to_json(&h as *const TgmMetadata, 0);
        let text = unsafe { CStr::from_ptr(p) }.to_str().unwrap();
        let v: serde_json::Value = serde_json::from_str(text).unwrap();
        assert_eq!(v["pl"], serde_json::json!([1, 2]));
    }

    #[test]
    fn object_to_json_caches_pointer_across_calls() {
        // A repeat call returns the same cached CString — proving `build` runs
        // once (lazily) and is not re-serialised on a hit.
        let h = make_handle(two_object_meta());
        let hp = &h as *const TgmMetadata;
        let p1 = tgm_metadata_object_to_json(hp, 0);
        let p2 = tgm_metadata_object_to_json(hp, 0);
        assert!(!p1.is_null());
        assert_eq!(p1, p2);
    }

    // ── parse_encode_json ──

    #[test]
    fn parse_encode_json_with_base() {
        let json = r#"{"version":3,"base":[{"mars":{"param":"2t"}}],"descriptors":[]}"#;
        let (gm, descs) = parse_encode_json(json).unwrap();
        assert_eq!(gm.base.len(), 1);
        assert!(gm.base[0].contains_key("mars"));
        assert!(descs.is_empty());
    }

    #[test]
    fn parse_encode_json_legacy_version_routed_to_extra() {
        // A caller-supplied legacy top-level `"version"` lands in
        // `_extra_["version"]` on decode — matching the Python /
        // TypeScript / Rust-core contract.  See Copilot review on
        // PR #80.
        let json = r#"{"version":3,"descriptors":[]}"#;
        let (gm, _) = parse_encode_json(json).unwrap();
        assert_eq!(
            gm.extra.get("version"),
            Some(&ciborium::Value::Integer(3u64.into())),
            "legacy JSON `version` must round-trip via `_extra_`"
        );
    }

    #[test]
    fn parse_encode_json_free_form_top_level_routed_to_extra() {
        // Parity with the Rust core + Python: unknown JSON top-level
        // keys flow into `_extra_`.
        let json = r#"{"source":"test","count":42,"descriptors":[]}"#;
        let (gm, _) = parse_encode_json(json).unwrap();
        assert_eq!(
            gm.extra.get("source"),
            Some(&ciborium::Value::Text("test".to_string()))
        );
        assert_eq!(
            gm.extra.get("count"),
            Some(&ciborium::Value::Integer(42u64.into()))
        );
    }

    #[test]
    fn parse_encode_json_explicit_extra_unpacked() {
        // An explicit `"_extra_"` section at the top level of the FFI
        // JSON must be unpacked into `GlobalMetadata.extra` — matching
        // the Python / TypeScript / Rust-core contract.  If `_extra_`
        // were treated as just another free-form key, a caller doing
        // `{"_extra_": {"foo": "bar"}}` would end up with a nested
        // `_extra_._extra_.foo` on the wire — clearly wrong.
        let json = r#"{"_extra_":{"foo":"bar","count":7},"descriptors":[]}"#;
        let (gm, _) = parse_encode_json(json).unwrap();
        assert_eq!(
            gm.extra.get("foo"),
            Some(&ciborium::Value::Text("bar".to_string())),
            "explicit `_extra_.foo` must surface at the top level of `extra`"
        );
        assert_eq!(
            gm.extra.get("count"),
            Some(&ciborium::Value::Integer(7u64.into())),
            "explicit `_extra_.count` must surface at the top level of `extra`"
        );
        assert!(
            !gm.extra.contains_key("_extra_"),
            "there must be no nested `_extra_` key inside `extra`"
        );
    }

    #[test]
    fn parse_encode_json_explicit_extra_beats_free_form() {
        // `explicit beats implicit`: when both an explicit `_extra_.X`
        // and a free-form top-level `X` are supplied, the explicit
        // entry wins.  Matches the Rust core + Python / TS behaviour.
        let json = r#"{"version":99,"_extra_":{"version":1},"descriptors":[]}"#;
        let (gm, _) = parse_encode_json(json).unwrap();
        assert_eq!(
            gm.extra.get("version"),
            Some(&ciborium::Value::Integer(1u64.into())),
            "explicit _extra_.version must win over top-level version"
        );
    }

    #[test]
    fn parse_encode_json_without_base() {
        let json = r#"{"version":3,"descriptors":[]}"#;
        let (gm, _) = parse_encode_json(json).unwrap();
        assert!(gm.base.is_empty());
    }

    #[test]
    fn parse_encode_json_reserved_in_base_rejected() {
        let json = r#"{"version":3,"base":[{"_reserved_":{"tensor":{}}}],"descriptors":[]}"#;
        let result = parse_encode_json(json);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("_reserved_"));
    }

    #[test]
    fn parse_encode_json_extra_keys() {
        let json = r#"{"version":3,"descriptors":[],"source":"test","count":42}"#;
        let (gm, _) = parse_encode_json(json).unwrap();
        assert!(gm.extra.contains_key("source"));
        assert!(gm.extra.contains_key("count"));
    }

    // ── parse_streaming_metadata_json ──

    #[test]
    fn parse_streaming_json_with_base() {
        let json = r#"{"version":3,"base":[{"mars":{"param":"2t"}}]}"#;
        let gm = parse_streaming_metadata_json(json).unwrap();
        assert_eq!(gm.base.len(), 1);
    }

    #[test]
    fn parse_streaming_json_reserved_rejected() {
        let json = r#"{"version":3,"base":[{"_reserved_":{"tensor":{}}}]}"#;
        let result = parse_streaming_metadata_json(json);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("_reserved_"));
    }

    #[test]
    fn parse_streaming_json_no_base() {
        let json = r#"{"version":3,"source":"stream"}"#;
        let gm = parse_streaming_metadata_json(json).unwrap();
        assert!(gm.base.is_empty());
        assert!(gm.extra.contains_key("source"));
    }

    #[test]
    fn parse_streaming_json_explicit_extra_unpacked() {
        // Streaming path must honour the same `_extra_` unpacking as
        // `parse_encode_json`.
        let json = r#"{"_extra_":{"foo":"bar"}}"#;
        let gm = parse_streaming_metadata_json(json).unwrap();
        assert_eq!(
            gm.extra.get("foo"),
            Some(&ciborium::Value::Text("bar".to_string()))
        );
        assert!(!gm.extra.contains_key("_extra_"));
    }

    #[test]
    fn parse_streaming_json_explicit_extra_beats_free_form() {
        // `explicit beats implicit` on the streaming path too.
        let json = r#"{"version":99,"_extra_":{"version":1}}"#;
        let gm = parse_streaming_metadata_json(json).unwrap();
        assert_eq!(
            gm.extra.get("version"),
            Some(&ciborium::Value::Integer(1u64.into()))
        );
    }

    #[test]
    fn parse_streaming_json_invalid_json() {
        assert!(parse_streaming_metadata_json("not json").is_err());
    }

    #[test]
    fn parse_encode_json_rejects_both_extra_aliases() {
        // `_extra_` and `extra` are aliases for the same concept;
        // supplying both is ambiguous and rejected by the helper.
        let json = r#"{"_extra_":{"a":1},"extra":{"b":2},"descriptors":[]}"#;
        let err = parse_encode_json(json).unwrap_err();
        assert!(
            err.contains("both '_extra_' and 'extra'"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn parse_encode_json_rejects_non_object_extra() {
        // `_extra_` must be a JSON object.  A scalar is a caller
        // error and surfaces a clear message.
        let json = r#"{"_extra_":42,"descriptors":[]}"#;
        let err = parse_encode_json(json).unwrap_err();
        assert!(
            err.contains("'_extra_' must be a JSON object"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn parse_encode_json_invalid_json() {
        assert!(parse_encode_json("not json").is_err());
    }

    // ── json_to_cbor ──

    #[test]
    fn json_to_cbor_null() {
        assert_eq!(json_to_cbor(serde_json::Value::Null), ciborium::Value::Null);
    }

    #[test]
    fn json_to_cbor_bool() {
        assert_eq!(
            json_to_cbor(serde_json::Value::Bool(true)),
            ciborium::Value::Bool(true)
        );
    }

    #[test]
    fn json_to_cbor_integer() {
        let val = serde_json::json!(42);
        let cbor = json_to_cbor(val);
        assert!(matches!(cbor, ciborium::Value::Integer(_)));
    }

    #[test]
    fn json_to_cbor_float() {
        let val = serde_json::json!(98.6);
        let cbor = json_to_cbor(val);
        assert!(matches!(cbor, ciborium::Value::Float(_)));
    }

    #[test]
    fn json_to_cbor_string() {
        let val = serde_json::json!("hello");
        let cbor = json_to_cbor(val);
        assert!(matches!(cbor, ciborium::Value::Text(s) if s == "hello"));
    }

    #[test]
    fn json_to_cbor_array() {
        let val = serde_json::json!([1, 2, 3]);
        let cbor = json_to_cbor(val);
        assert!(matches!(cbor, ciborium::Value::Array(_)));
    }

    #[test]
    fn json_to_cbor_object() {
        let val = serde_json::json!({"key": "value"});
        let cbor = json_to_cbor(val);
        assert!(matches!(cbor, ciborium::Value::Map(_)));
    }

    #[test]
    fn integer_literals_outside_64_bits_are_refused() {
        for literal in [
            "18446744073709551616",
            "18446744073709551617",
            "-9223372036854775809",
        ] {
            for json in [
                format!(r#"{{"a":{literal}}}"#),
                format!(r#"{{"a":[1,{{"b":[{literal}]}}]}}"#),
            ] {
                let error = from_json_str::<serde_json::Value>(&json)
                    .unwrap_err()
                    .to_string();
                assert!(error.contains(literal), "{error}");
            }
        }
        for json in [
            r#"[18446744073709551615,-9223372036854775808,0,-0]"#,
            r#"[18446744073709551617.0,1e30,-2E+40,0.5]"#,
            r#"{"18446744073709551617":"\"18446744073709551617"}"#,
        ] {
            from_json_str::<serde_json::Value>(json).unwrap();
        }
    }

    /// Every synchronous call that takes metadata or descriptor JSON.
    #[test]
    fn ffi_calls_refuse_integer_literals_outside_64_bits() {
        let too_large = "18446744073709551617";
        let descriptor = |extra: &str| {
            format!(
                r#"{{"type":"ntensor","ndim":1,"shape":[1],"strides":[1],"dtype":"uint8","byte_order":"little","encoding":"none","filter":"none","compression":"none"{extra}}}"#
            )
        };
        let bad_descriptor = CString::new(descriptor(&format!(r#","x":{too_large}"#))).unwrap();
        let bad_metadata = CString::new(format!(r#"{{"x":{too_large}}}"#)).unwrap();
        let bad_message = CString::new(format!(
            r#"{{"x":{too_large},"descriptors":[{}]}}"#,
            descriptor("")
        ))
        .unwrap();
        let refused = |err: super::TgmError| {
            assert!(matches!(err, super::TgmError::Metadata), "{err:?}");
            let message = unsafe { CStr::from_ptr(super::tgm_last_error()) }
                .to_str()
                .unwrap();
            assert!(message.contains(too_large), "{message}");
        };

        let byte = 1u8;
        let data = [&byte as *const u8];
        let lens = [1usize];
        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        refused(super::tgm_encode(
            bad_message.as_ptr(),
            data.as_ptr(),
            lens.as_ptr(),
            1,
            ptr::null(),
            0,
            &mut out,
        ));
        refused(super::tgm_encode_pre_encoded(
            bad_message.as_ptr(),
            data.as_ptr(),
            lens.as_ptr(),
            1,
            ptr::null(),
            0,
            &mut out,
        ));

        let dir = tempfile::tempdir().unwrap();
        let path = CString::new(dir.path().join("big.tgm").to_str().unwrap()).unwrap();
        let mut file: *mut super::TgmFile = ptr::null_mut();
        assert!(matches!(
            super::tgm_file_create(path.as_ptr(), &mut file),
            super::TgmError::Ok
        ));
        refused(super::tgm_file_append(
            file,
            bad_message.as_ptr(),
            data.as_ptr(),
            lens.as_ptr(),
            1,
            ptr::null(),
            0,
        ));
        super::tgm_file_close(file);

        let mut enc: *mut super::TgmStreamingEncoder = ptr::null_mut();
        refused(super::tgm_streaming_encoder_create(
            path.as_ptr(),
            bad_metadata.as_ptr(),
            ptr::null(),
            0,
            &mut enc,
        ));
        let empty = CString::new("{}").unwrap();
        assert!(matches!(
            super::tgm_streaming_encoder_create(
                path.as_ptr(),
                empty.as_ptr(),
                ptr::null(),
                0,
                &mut enc
            ),
            super::TgmError::Ok
        ));
        refused(super::tgm_streaming_encoder_write_preceder(
            enc,
            bad_metadata.as_ptr(),
        ));
        refused(super::tgm_streaming_encoder_set_footer_metadata(
            enc,
            bad_metadata.as_ptr(),
        ));
        refused(super::tgm_streaming_encoder_write(
            enc,
            bad_descriptor.as_ptr(),
            &byte,
            1,
        ));
        refused(super::tgm_streaming_encoder_write_pre_encoded(
            enc,
            bad_descriptor.as_ptr(),
            &byte,
            1,
        ));
        super::tgm_streaming_encoder_free(enc);
    }

    #[test]
    fn json_to_cbor_keeps_integers_above_i64_exact() {
        let cbor = json_to_cbor(serde_json::json!(u64::MAX));
        assert_eq!(cbor, ciborium::Value::from(u64::MAX));
    }

    // ── path-walker edge cases (delegates to core get_value / get_value_at) ──

    #[test]
    fn resolve_in_btree_skip_reserved_blocks_reserved() {
        // `_reserved_` is hidden at the first segment of a per-object path.
        let mut entry = BTreeMap::new();
        entry.insert("_reserved_".into(), ciborium::Value::Text("secret".into()));
        let meta = make_meta(vec![entry], BTreeMap::new());
        assert!(meta.get_value_at(0, "_reserved_").is_none());
    }

    #[test]
    fn resolve_in_btree_empty_parts() {
        let meta = make_meta(vec![], BTreeMap::new());
        assert!(meta.get_value("").is_none());
    }

    #[test]
    fn resolve_in_btree_skip_reserved_empty_parts() {
        let meta = make_meta(vec![BTreeMap::new()], BTreeMap::new());
        assert!(meta.get_value_at(0, "").is_none());
    }

    // ── validate FFI ──

    #[test]
    fn parse_validate_options_default() {
        let opts = match super::parse_validate_options(ptr::null(), 0) {
            Ok(opts) => opts,
            Err((_code, msg)) => panic!("expected default options, got error: {msg}"),
        };
        assert_eq!(opts.max_level, ValidationLevel::Integrity);
        assert!(!opts.check_canonical);
        assert!(!opts.checksum_only);
    }

    #[test]
    fn parse_validate_options_quick() {
        let level = CString::new("quick").unwrap();
        let opts = match super::parse_validate_options(level.as_ptr(), 0) {
            Ok(opts) => opts,
            Err((_code, msg)) => panic!("expected quick options, got error: {msg}"),
        };
        assert_eq!(opts.max_level, ValidationLevel::Structure);
    }

    #[test]
    fn parse_validate_options_full_canonical() {
        let level = CString::new("full").unwrap();
        let opts = match super::parse_validate_options(level.as_ptr(), 1) {
            Ok(opts) => opts,
            Err((_code, msg)) => panic!("expected full options, got error: {msg}"),
        };
        assert_eq!(opts.max_level, ValidationLevel::Fidelity);
        assert!(opts.check_canonical);
    }

    #[test]
    fn parse_validate_options_unknown_level() {
        let level = CString::new("bogus").unwrap();
        let result = super::parse_validate_options(level.as_ptr(), 0);
        assert!(result.is_err());
    }

    #[test]
    fn parse_validate_options_checksum() {
        let level = CString::new("checksum").unwrap();
        let opts = match super::parse_validate_options(level.as_ptr(), 0) {
            Ok(opts) => opts,
            Err((_code, msg)) => panic!("expected checksum options, got error: {msg}"),
        };
        assert_eq!(opts.max_level, ValidationLevel::Integrity);
        assert!(opts.checksum_only);
    }

    // ── tgm_validate end-to-end ──

    fn encode_test_message() -> Vec<u8> {
        let meta = GlobalMetadata::default();
        let desc = DataObjectDescriptor {
            obj_type: "ntensor".to_string(),
            ndim: 1,
            shape: vec![4],
            strides: vec![1],
            dtype: tensogram::Dtype::Float32,
            byte_order: tensogram::ByteOrder::native(),
            encoding: "none".to_string(),
            filter: "none".to_string(),
            compression: "none".to_string(),
            params: BTreeMap::new(),
            masks: None,
        };
        let data: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect();
        tensogram::encode(&meta, &[(&desc, data.as_slice())], &Default::default()).unwrap()
    }

    #[test]
    fn tgm_validate_valid_message() {
        let msg = encode_test_message();
        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let err = super::tgm_validate(msg.as_ptr(), msg.len(), ptr::null(), 0, &mut out);
        assert!(matches!(err, super::TgmError::Ok));
        assert!(!out.data.is_null());
        assert!(out.len > 0);
        let json_str =
            unsafe { std::str::from_utf8(std::slice::from_raw_parts(out.data, out.len)).unwrap() };
        assert!(json_str.contains("\"issues\":[]"));
        assert!(json_str.contains("\"object_count\":1"));
        super::tgm_bytes_free(out);
    }

    #[test]
    fn tgm_validate_empty_buffer() {
        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let err = super::tgm_validate(ptr::null(), 0, ptr::null(), 0, &mut out);
        assert!(matches!(err, super::TgmError::Ok));
        let json_str =
            unsafe { std::str::from_utf8(std::slice::from_raw_parts(out.data, out.len)).unwrap() };
        assert!(json_str.contains("\"buffer_too_short\""));
        super::tgm_bytes_free(out);
    }

    #[test]
    fn tgm_validate_invalid_level() {
        let msg = encode_test_message();
        let level = CString::new("bogus").unwrap();
        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let err = super::tgm_validate(msg.as_ptr(), msg.len(), level.as_ptr(), 0, &mut out);
        assert!(matches!(err, super::TgmError::InvalidArg));
    }

    #[test]
    fn tgm_validate_null_out() {
        let msg = encode_test_message();
        let err = super::tgm_validate(msg.as_ptr(), msg.len(), ptr::null(), 0, ptr::null_mut());
        assert!(matches!(err, super::TgmError::InvalidArg));
    }

    #[test]
    fn tgm_validate_file_nonexistent() {
        let path = CString::new("/nonexistent/path/to/file.tgm").unwrap();
        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let err = super::tgm_validate_file(path.as_ptr(), ptr::null(), 0, &mut out);
        assert!(matches!(err, super::TgmError::Io));
    }

    #[test]
    fn tgm_validate_file_null_out() {
        let path = CString::new("/tmp/dummy.tgm").unwrap();
        let err = super::tgm_validate_file(path.as_ptr(), ptr::null(), 0, ptr::null_mut());
        assert!(matches!(err, super::TgmError::InvalidArg));
    }

    #[test]
    fn tgm_validate_file_invalid_level() {
        let path = CString::new("/tmp/dummy.tgm").unwrap();
        let level = CString::new("bogus").unwrap();
        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let err = super::tgm_validate_file(path.as_ptr(), level.as_ptr(), 0, &mut out);
        assert!(matches!(err, super::TgmError::InvalidArg));
    }

    // =====================================================================
    // validate_buffer, compute_common, verify_canonical_cbor, the scan family,
    // and decode_with_masks with its masks.
    // =====================================================================

    /// Read a `TgmBytes` produced by an FFI call into an owned `Vec<u8>`
    /// and free it.  Panics if the buffer is null / empty.
    fn take_bytes(out: super::TgmBytes) -> Vec<u8> {
        assert!(!out.data.is_null(), "expected non-null bytes");
        assert!(out.len > 0, "expected non-empty bytes");
        let v = unsafe { slice::from_raw_parts(out.data, out.len) }.to_vec();
        super::tgm_bytes_free(out);
        v
    }

    /// The thread's last error message; panics when there is none.
    fn last_error_text() -> String {
        let p = super::tgm_last_error();
        assert!(!p.is_null(), "expected a last error");
        unsafe { CStr::from_ptr(p) }.to_str().unwrap().to_string()
    }

    fn zeroed_bytes() -> super::TgmBytes {
        super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        }
    }

    // ── tgm_validate_buffer ──────────────────────────────────────────

    #[test]
    fn tgm_validate_buffer_single_message() {
        let msg = encode_test_message();
        let mut out = zeroed_bytes();
        let err = super::tgm_validate_buffer(msg.as_ptr(), msg.len(), ptr::null(), 0, &mut out);
        assert!(matches!(err, super::TgmError::Ok));
        let json: serde_json::Value = serde_json::from_slice(&take_bytes(out)).unwrap();
        assert_eq!(json["file_issues"].as_array().unwrap().len(), 0);
        assert_eq!(json["messages"].as_array().unwrap().len(), 1);
        assert_eq!(json["messages"][0]["object_count"], 1);
    }

    #[test]
    fn tgm_validate_buffer_multi_message() {
        let msg1 = encode_test_message();
        let msg2 = encode_test_message();
        let mut concat = msg1.clone();
        concat.extend_from_slice(&msg2);

        let mut out = zeroed_bytes();
        let err =
            super::tgm_validate_buffer(concat.as_ptr(), concat.len(), ptr::null(), 0, &mut out);
        assert!(matches!(err, super::TgmError::Ok));
        let json: serde_json::Value = serde_json::from_slice(&take_bytes(out)).unwrap();
        assert_eq!(json["file_issues"].as_array().unwrap().len(), 0);
        assert_eq!(json["messages"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn tgm_validate_buffer_trailing_junk_flagged() {
        let mut buf = encode_test_message();
        buf.extend_from_slice(b"trailing garbage bytes");
        let mut out = zeroed_bytes();
        let err = super::tgm_validate_buffer(buf.as_ptr(), buf.len(), ptr::null(), 0, &mut out);
        assert!(matches!(err, super::TgmError::Ok));
        let json: serde_json::Value = serde_json::from_slice(&take_bytes(out)).unwrap();
        // The message is still valid, but the trailing bytes are a
        // file-level issue.
        assert_eq!(json["messages"].as_array().unwrap().len(), 1);
        assert!(!json["file_issues"].as_array().unwrap().is_empty());
    }

    #[test]
    fn tgm_validate_buffer_empty() {
        let mut out = zeroed_bytes();
        let err = super::tgm_validate_buffer(ptr::null(), 0, ptr::null(), 0, &mut out);
        assert!(matches!(err, super::TgmError::Ok));
        let json: serde_json::Value = serde_json::from_slice(&take_bytes(out)).unwrap();
        assert_eq!(json["messages"].as_array().unwrap().len(), 0);
        assert_eq!(json["file_issues"].as_array().unwrap().len(), 0);
    }

    #[test]
    fn tgm_validate_buffer_null_out() {
        let msg = encode_test_message();
        let err =
            super::tgm_validate_buffer(msg.as_ptr(), msg.len(), ptr::null(), 0, ptr::null_mut());
        assert!(matches!(err, super::TgmError::InvalidArg));
    }

    #[test]
    fn tgm_validate_buffer_null_buf_nonzero_len() {
        let mut out = zeroed_bytes();
        let err = super::tgm_validate_buffer(ptr::null(), 42, ptr::null(), 0, &mut out);
        assert!(matches!(err, super::TgmError::InvalidArg));
    }

    #[test]
    fn tgm_validate_buffer_invalid_level() {
        let msg = encode_test_message();
        let level = CString::new("bogus").unwrap();
        let mut out = zeroed_bytes();
        let err = super::tgm_validate_buffer(msg.as_ptr(), msg.len(), level.as_ptr(), 0, &mut out);
        assert!(matches!(err, super::TgmError::InvalidArg));
    }

    // ── tgm_compute_common / tgm_verify_canonical_cbor ───────────────

    fn text_entry(pairs: &[(&str, &str)]) -> BTreeMap<String, ciborium::Value> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), ciborium::Value::Text((*v).to_string())))
            .collect()
    }

    fn meta_handle(base: Vec<BTreeMap<String, ciborium::Value>>) -> *mut super::TgmMetadata {
        Box::into_raw(Box::new(super::TgmMetadata {
            global_metadata: make_meta(base, BTreeMap::new()),
            cache: std::cell::RefCell::new(BTreeMap::new()),
            value_arena: std::cell::RefCell::new(Vec::new()),
        }))
    }

    #[test]
    fn tgm_compute_common_roundtrip() {
        // Two objects sharing "centre" but differing on "param".
        let base = vec![
            text_entry(&[("centre", "ecmwf"), ("param", "2t")]),
            text_entry(&[("centre", "ecmwf"), ("param", "10u")]),
        ];
        let handle = meta_handle(base);
        let mut out = zeroed_bytes();
        let err = super::tgm_compute_common(handle, &mut out);
        assert!(matches!(err, super::TgmError::Ok));
        let json: serde_json::Value = serde_json::from_slice(&take_bytes(out)).unwrap();

        assert_eq!(json["common"]["centre"], "ecmwf");
        assert!(json["common"].get("param").is_none());
        let remaining = json["remaining"].as_array().unwrap();
        assert_eq!(remaining.len(), 2);
        assert_eq!(remaining[0]["param"], "2t");
        assert_eq!(remaining[1]["param"], "10u");
        assert!(remaining[0].get("centre").is_none());

        super::tgm_metadata_free(handle);
    }

    #[test]
    fn tgm_compute_common_empty_base() {
        let handle = meta_handle(vec![]);
        let mut out = zeroed_bytes();
        let err = super::tgm_compute_common(handle, &mut out);
        assert!(matches!(err, super::TgmError::Ok));
        let json: serde_json::Value = serde_json::from_slice(&take_bytes(out)).unwrap();
        assert_eq!(json["common"].as_object().unwrap().len(), 0);
        assert_eq!(json["remaining"].as_array().unwrap().len(), 0);
        super::tgm_metadata_free(handle);
    }

    #[test]
    fn tgm_compute_common_null_args() {
        let mut out = zeroed_bytes();
        assert!(matches!(
            super::tgm_compute_common(ptr::null(), &mut out),
            super::TgmError::InvalidArg
        ));
        let handle = meta_handle(vec![]);
        assert!(matches!(
            super::tgm_compute_common(handle, ptr::null_mut()),
            super::TgmError::InvalidArg
        ));
        super::tgm_metadata_free(handle);
    }

    fn cbor_bytes(value: &ciborium::Value) -> Vec<u8> {
        let mut buf = Vec::new();
        ciborium::into_writer(value, &mut buf).unwrap();
        buf
    }

    #[test]
    fn tgm_verify_canonical_cbor_scalar_true() {
        let bytes = cbor_bytes(&ciborium::Value::Integer(42.into()));
        assert!(super::tgm_verify_canonical_cbor(
            bytes.as_ptr(),
            bytes.len()
        ));
    }

    #[test]
    fn tgm_verify_canonical_cbor_sorted_map_true() {
        // Keys "a" (len 1) then "bb" (len 2): canonical is length-first.
        let map = ciborium::Value::Map(vec![
            (
                ciborium::Value::Text("a".into()),
                ciborium::Value::Integer(1.into()),
            ),
            (
                ciborium::Value::Text("bb".into()),
                ciborium::Value::Integer(2.into()),
            ),
        ]);
        let bytes = cbor_bytes(&map);
        assert!(super::tgm_verify_canonical_cbor(
            bytes.as_ptr(),
            bytes.len()
        ));
    }

    #[test]
    fn tgm_verify_canonical_cbor_unsorted_map_false() {
        // Longer key first violates length-first canonical ordering.
        let map = ciborium::Value::Map(vec![
            (
                ciborium::Value::Text("bb".into()),
                ciborium::Value::Integer(2.into()),
            ),
            (
                ciborium::Value::Text("a".into()),
                ciborium::Value::Integer(1.into()),
            ),
        ]);
        let bytes = cbor_bytes(&map);
        assert!(!super::tgm_verify_canonical_cbor(
            bytes.as_ptr(),
            bytes.len()
        ));
        assert!(!super::tgm_last_error().is_null());
    }

    #[test]
    fn tgm_verify_canonical_cbor_garbage_false() {
        let garbage = [0xffu8, 0xfe, 0xfd, 0xfc];
        assert!(!super::tgm_verify_canonical_cbor(
            garbage.as_ptr(),
            garbage.len()
        ));
    }

    #[test]
    fn tgm_verify_canonical_cbor_null_and_empty_false() {
        // Null with non-zero len is an arg error → false.
        assert!(!super::tgm_verify_canonical_cbor(ptr::null(), 8));
        // Empty is not valid CBOR → false.
        assert!(!super::tgm_verify_canonical_cbor(ptr::null(), 0));
    }

    // ── tgm_scan_with_options / scan_file family ─────────────────────

    #[test]
    fn tgm_scan_with_options_null_opts_matches_scan() {
        let msg1 = ffi_encode_single_f32_tensor(&[1.0f32], "");
        let msg2 = ffi_encode_single_f32_tensor(&[2.0f32], "");
        let mut concat = msg1.clone();
        concat.extend_from_slice(&msg2);

        let mut result: *mut super::TgmScanResult = ptr::null_mut();
        let err =
            super::tgm_scan_with_options(concat.as_ptr(), concat.len(), ptr::null(), &mut result);
        assert!(matches!(err, super::TgmError::Ok));
        assert_eq!(super::tgm_scan_count(result), 2);
        assert_eq!(super::tgm_scan_entry(result, 0).offset, 0);
        assert_eq!(super::tgm_scan_entry(result, 1).offset, msg1.len());
        super::tgm_scan_free(result);
    }

    #[test]
    fn tgm_scan_with_options_forward_only() {
        let msg1 = ffi_encode_single_f32_tensor(&[1.0f32], "");
        let msg2 = ffi_encode_single_f32_tensor(&[2.0f32], "");
        let mut concat = msg1.clone();
        concat.extend_from_slice(&msg2);

        let opts = super::TgmScanOptions {
            bidirectional: false,
            max_message_size: 0, // 0 → library default cap
        };
        let mut result: *mut super::TgmScanResult = ptr::null_mut();
        let err = super::tgm_scan_with_options(concat.as_ptr(), concat.len(), &opts, &mut result);
        assert!(matches!(err, super::TgmError::Ok));
        assert_eq!(super::tgm_scan_count(result), 2);
        super::tgm_scan_free(result);
    }

    #[test]
    fn tgm_scan_with_options_null_args() {
        let mut result: *mut super::TgmScanResult = ptr::null_mut();
        assert!(matches!(
            super::tgm_scan_with_options(ptr::null(), 0, ptr::null(), &mut result),
            super::TgmError::InvalidArg
        ));
        let data = [0u8; 4];
        assert!(matches!(
            super::tgm_scan_with_options(data.as_ptr(), data.len(), ptr::null(), ptr::null_mut()),
            super::TgmError::InvalidArg
        ));
    }

    #[test]
    fn tgm_scan_file_roundtrip() {
        let msg1 = ffi_encode_single_f32_tensor(&[1.0f32], "");
        let msg2 = ffi_encode_single_f32_tensor(&[2.0f32], "");
        let mut concat = msg1.clone();
        concat.extend_from_slice(&msg2);

        let dir = std::env::temp_dir();
        let path = dir.join("ffi_scan_file_two_messages.tgm");
        let _ = std::fs::remove_file(&path);
        std::fs::write(&path, &concat).unwrap();
        let c_path = CString::new(path.to_str().unwrap()).unwrap();

        // scan_file
        let mut result: *mut super::TgmScanResult = ptr::null_mut();
        let err = super::tgm_scan_file(c_path.as_ptr(), &mut result);
        assert!(matches!(err, super::TgmError::Ok));
        assert_eq!(super::tgm_scan_count(result), 2);
        assert_eq!(super::tgm_scan_entry(result, 1).offset, msg1.len());
        super::tgm_scan_free(result);

        // scan_file_with_options (forward-only)
        let opts = super::TgmScanOptions {
            bidirectional: false,
            max_message_size: 1024 * 1024,
        };
        let mut result2: *mut super::TgmScanResult = ptr::null_mut();
        let err = super::tgm_scan_file_with_options(c_path.as_ptr(), &opts, &mut result2);
        assert!(matches!(err, super::TgmError::Ok));
        assert_eq!(super::tgm_scan_count(result2), 2);
        super::tgm_scan_free(result2);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn tgm_scan_file_nonexistent() {
        let path = CString::new("/nonexistent/path/missing.tgm").unwrap();
        let mut result: *mut super::TgmScanResult = ptr::null_mut();
        let err = super::tgm_scan_file(path.as_ptr(), &mut result);
        assert!(matches!(err, super::TgmError::Io));
        assert!(result.is_null());
    }

    #[test]
    fn tgm_scan_file_null_args() {
        let mut result: *mut super::TgmScanResult = ptr::null_mut();
        assert!(matches!(
            super::tgm_scan_file(ptr::null(), &mut result),
            super::TgmError::InvalidArg
        ));
        let path = CString::new("/tmp/whatever.tgm").unwrap();
        assert!(matches!(
            super::tgm_scan_file(path.as_ptr(), ptr::null_mut()),
            super::TgmError::InvalidArg
        ));
        assert!(matches!(
            super::tgm_scan_file_with_options(ptr::null(), ptr::null(), &mut result),
            super::TgmError::InvalidArg
        ));
    }

    // ── tgm_data_object_inline_hashes ────────────────────────────────

    #[test]
    fn tgm_data_object_inline_hashes_with_hash() {
        let msg = ffi_encode_with_hash(&[1.0f32, 2.0, 3.0]);
        let mut out = zeroed_bytes();
        let err = super::tgm_data_object_inline_hashes(msg.as_ptr(), msg.len(), &mut out);
        assert!(matches!(err, super::TgmError::Ok));
        let json: serde_json::Value = serde_json::from_slice(&take_bytes(out)).unwrap();
        let arr = json.as_array().unwrap();
        assert_eq!(arr.len(), 1);
        let hex = arr[0]
            .as_str()
            .expect("expected hex string for hashed object");
        assert_eq!(hex.len(), 16);
        assert!(hex.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn tgm_data_object_inline_hashes_no_hash() {
        let msg = ffi_encode_single_f32_tensor(&[1.0f32, 2.0], "");
        let mut out = zeroed_bytes();
        let err = super::tgm_data_object_inline_hashes(msg.as_ptr(), msg.len(), &mut out);
        assert!(matches!(err, super::TgmError::Ok));
        let json: serde_json::Value = serde_json::from_slice(&take_bytes(out)).unwrap();
        let arr = json.as_array().unwrap();
        assert_eq!(arr.len(), 1);
        assert!(arr[0].is_null());
    }

    #[test]
    fn tgm_data_object_inline_hashes_null_and_garbage() {
        let mut out = zeroed_bytes();
        assert!(matches!(
            super::tgm_data_object_inline_hashes(ptr::null(), 0, &mut out),
            super::TgmError::InvalidArg
        ));
        let msg = ffi_encode_single_f32_tensor(&[1.0f32], "");
        assert!(matches!(
            super::tgm_data_object_inline_hashes(msg.as_ptr(), msg.len(), ptr::null_mut()),
            super::TgmError::InvalidArg
        ));
        // Not a parseable message → framing error (non-Ok).
        let garbage = [0u8; 20];
        let err = super::tgm_data_object_inline_hashes(garbage.as_ptr(), garbage.len(), &mut out);
        assert!(!matches!(err, super::TgmError::Ok));
    }

    // ── tgm_decode_with_masks + tgm_object_mask / has_masks ──────────

    /// Encode one 1-D float32 tensor, opting into NaN / ±Inf masking.
    fn encode_masked_f32(values: &[f32], allow_nan: bool, allow_inf: bool) -> Vec<u8> {
        let meta = GlobalMetadata::default();
        let desc = DataObjectDescriptor {
            obj_type: "ntensor".to_string(),
            ndim: 1,
            shape: vec![values.len() as u64],
            strides: vec![1],
            dtype: tensogram::Dtype::Float32,
            byte_order: tensogram::ByteOrder::native(),
            encoding: "none".to_string(),
            filter: "none".to_string(),
            compression: "none".to_string(),
            params: BTreeMap::new(),
            masks: None,
        };
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let opts = EncodeOptions {
            allow_nan,
            allow_inf,
            ..Default::default()
        };
        tensogram::encode(&meta, &[(&desc, data.as_slice())], &opts).unwrap()
    }

    fn mask_bytes(msg: *const super::TgmMessage, idx: usize, kind: super::TgmMaskKind) -> Vec<u8> {
        let bytes = super::tgm_object_mask(msg, idx, kind as i32);
        if bytes.data.is_null() {
            return Vec::new();
        }
        let v = unsafe { slice::from_raw_parts(bytes.data, bytes.len) }.to_vec();
        super::tgm_bytes_free(bytes);
        v
    }

    #[test]
    fn tgm_decode_with_masks_roundtrip() {
        // [finite, NaN, +Inf, -Inf, finite]
        let msg = encode_masked_f32(
            &[1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 2.0],
            true,
            true,
        );
        let mut out: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_decode_with_masks(msg.as_ptr(), msg.len(), 0, 0, 0, &mut out);
        assert!(matches!(err, super::TgmError::Ok));
        assert!(!out.is_null());
        assert_eq!(super::tgm_message_num_objects(out), 1);
        assert!(super::tgm_object_has_masks(out, 0));

        assert_eq!(mask_bytes(out, 0, super::TgmMaskKind::Nan), [0, 1, 0, 0, 0]);
        assert_eq!(
            mask_bytes(out, 0, super::TgmMaskKind::PosInf),
            [0, 0, 1, 0, 0]
        );
        assert_eq!(
            mask_bytes(out, 0, super::TgmMaskKind::NegInf),
            [0, 0, 0, 1, 0]
        );

        super::tgm_message_free(out);
    }

    #[test]
    fn tgm_decode_with_masks_nan_only() {
        let msg = encode_masked_f32(&[1.0, f32::NAN, 2.0], true, false);
        let mut out: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_decode_with_masks(msg.as_ptr(), msg.len(), 0, 0, 0, &mut out);
        assert!(matches!(err, super::TgmError::Ok));
        assert!(super::tgm_object_has_masks(out, 0));
        assert_eq!(mask_bytes(out, 0, super::TgmMaskKind::Nan), [0, 1, 0]);
        // +Inf / -Inf kinds are absent → empty buffer, no error recorded.
        assert!(mask_bytes(out, 0, super::TgmMaskKind::PosInf).is_empty());
        assert!(mask_bytes(out, 0, super::TgmMaskKind::NegInf).is_empty());
        super::tgm_message_free(out);
    }

    #[test]
    fn tgm_decode_with_masks_no_masks() {
        // Plain finite data → decode_with_masks yields no mask sets.
        let msg = encode_masked_f32(&[1.0, 2.0, 3.0], false, false);
        let mut out: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_decode_with_masks(msg.as_ptr(), msg.len(), 0, 0, 0, &mut out);
        assert!(matches!(err, super::TgmError::Ok));
        assert!(!super::tgm_object_has_masks(out, 0));
        assert!(mask_bytes(out, 0, super::TgmMaskKind::Nan).is_empty());
        super::tgm_message_free(out);
    }

    #[test]
    fn tgm_decode_with_masks_null_args() {
        let mut out: *mut super::TgmMessage = ptr::null_mut();
        assert!(matches!(
            super::tgm_decode_with_masks(ptr::null(), 0, 0, 0, 0, &mut out),
            super::TgmError::InvalidArg
        ));
        let msg = encode_masked_f32(&[1.0, 2.0], false, false);
        assert!(matches!(
            super::tgm_decode_with_masks(msg.as_ptr(), msg.len(), 0, 0, 0, ptr::null_mut()),
            super::TgmError::InvalidArg
        ));
    }

    #[test]
    fn tgm_object_mask_null_and_oob() {
        // Null handle → empty + error recorded.
        let b = super::tgm_object_mask(ptr::null(), 0, super::TgmMaskKind::Nan as i32);
        assert!(b.data.is_null());
        assert!(!super::tgm_last_error().is_null());

        // Out-of-range index → empty + error recorded.
        let msg = encode_masked_f32(&[1.0, f32::NAN], true, false);
        let mut out: *mut super::TgmMessage = ptr::null_mut();
        super::tgm_decode_with_masks(msg.as_ptr(), msg.len(), 0, 0, 0, &mut out);
        let b = super::tgm_object_mask(out, 99, super::TgmMaskKind::Nan as i32);
        assert!(b.data.is_null());
        let err = unsafe { CStr::from_ptr(super::tgm_last_error()) }
            .to_str()
            .unwrap();
        assert!(err.contains("out of range"), "got: {err}");
        super::tgm_message_free(out);
    }

    /// A handle from a decode that keeps no masks answers like an object
    /// without a mask: an empty buffer and no error.  Only the object number
    /// can be wrong.
    #[test]
    fn tgm_object_mask_on_a_handle_without_masks_is_empty_not_an_error() {
        let msg = encode_test_message();
        let mut out: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_decode(msg.as_ptr(), msg.len(), 0, 0, 0, &mut out);
        assert!(matches!(err, super::TgmError::Ok));

        super::clear_last_error();
        assert!(mask_bytes(out, 0, super::TgmMaskKind::Nan).is_empty());
        assert!(
            super::tgm_last_error().is_null(),
            "asking for an absent mask is not an error"
        );

        let objects = super::tgm_message_num_objects(out);
        assert!(mask_bytes(out, objects, super::TgmMaskKind::Nan).is_empty());
        assert!(last_error_text().contains("out of range"));
        super::tgm_message_free(out);
    }

    #[test]
    fn tgm_object_has_masks_null_handle() {
        assert!(!super::tgm_object_has_masks(ptr::null(), 0));
    }

    #[test]
    fn tgm_decode_plain_handle_has_no_masks() {
        // A handle from the ordinary decode path reports no masks
        // (purely-additive invariant for the new accessors).
        let msg = encode_test_message();
        let mut out: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_decode(msg.as_ptr(), msg.len(), 0, 0, 0, &mut out);
        assert!(matches!(err, super::TgmError::Ok));
        assert!(!super::tgm_object_has_masks(out, 0));
        assert!(
            super::tgm_object_mask(out, 0, super::TgmMaskKind::Nan as i32)
                .data
                .is_null()
        );
        super::tgm_message_free(out);
    }

    // =====================================================================
    // FFI round-trip tests — exercise #[no_mangle] extern "C" functions
    // =====================================================================

    /// Helper: build a JSON metadata string and raw data for a single float32
    /// tensor, encode via `tgm_encode`, and return the encoded bytes.
    fn ffi_encode_single_f32_tensor(values: &[f32], extra_json: &str) -> Vec<u8> {
        let shape_str = format!("[{}]", values.len());
        let json = format!(
            r#"{{"version":3,"descriptors":[{{"type":"ntensor","ndim":1,"shape":{shape},"strides":[1],"dtype":"float32","byte_order":"{bo}","encoding":"none","filter":"none","compression":"none"}}]{extra}}}"#,
            shape = shape_str,
            bo = if cfg!(target_endian = "little") {
                "little"
            } else {
                "big"
            },
            extra = if extra_json.is_empty() {
                String::new()
            } else {
                format!(",{extra_json}")
            },
        );

        let data: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let c_json = CString::new(json).unwrap();
        let data_ptr: *const u8 = data.as_ptr();
        let data_len: usize = data.len();

        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };

        let err = super::tgm_encode(
            c_json.as_ptr(),
            &data_ptr as *const *const u8,
            &data_len as *const usize,
            1,
            ptr::null(), // no hash
            0,           // threads
            &mut out,
        );
        assert!(matches!(err, super::TgmError::Ok), "tgm_encode failed");
        assert!(!out.data.is_null());
        assert!(out.len > 0);

        let encoded = unsafe { slice::from_raw_parts(out.data, out.len) }.to_vec();
        super::tgm_bytes_free(out);
        encoded
    }

    /// Helper: encode with hash enabled.
    fn ffi_encode_with_hash(values: &[f32]) -> Vec<u8> {
        let shape_str = format!("[{}]", values.len());
        let json = format!(
            r#"{{"version":3,"descriptors":[{{"type":"ntensor","ndim":1,"shape":{shape},"strides":[1],"dtype":"float32","byte_order":"{bo}","encoding":"none","filter":"none","compression":"none"}}]}}"#,
            shape = shape_str,
            bo = if cfg!(target_endian = "little") {
                "little"
            } else {
                "big"
            },
        );

        let data: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let c_json = CString::new(json).unwrap();
        let hash_algo = CString::new("xxh3").unwrap();
        let data_ptr: *const u8 = data.as_ptr();
        let data_len: usize = data.len();

        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };

        let err = super::tgm_encode(
            c_json.as_ptr(),
            &data_ptr as *const *const u8,
            &data_len as *const usize,
            1,
            hash_algo.as_ptr(),
            0,
            &mut out,
        );
        assert!(
            matches!(err, super::TgmError::Ok),
            "tgm_encode with hash failed"
        );

        let encoded = unsafe { slice::from_raw_parts(out.data, out.len) }.to_vec();
        super::tgm_bytes_free(out);
        encoded
    }

    // ── tgm_encode / tgm_decode round-trip ──

    #[test]
    fn ffi_encode_decode_round_trip() {
        let values = [1.0f32, 2.0, 3.0, 4.0];
        let encoded = ffi_encode_single_f32_tensor(&values, "");

        // Decode
        let mut msg: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_decode(
            encoded.as_ptr(),
            encoded.len(),
            0, // no native byte order rewrite
            0, // threads
            0, // verify_hash
            &mut msg,
        );
        assert!(matches!(err, super::TgmError::Ok));
        assert!(!msg.is_null());

        // Message-level accessors
        assert_eq!(super::tgm_message_version(msg), 3);
        assert_eq!(super::tgm_message_num_objects(msg), 1);
        assert_eq!(super::tgm_message_num_decoded(msg), 1);

        // Object-level accessors
        assert_eq!(super::tgm_object_ndim(msg, 0), 1);

        let shape_ptr = super::tgm_object_shape(msg, 0);
        assert!(!shape_ptr.is_null());
        assert_eq!(unsafe { *shape_ptr }, 4);

        let strides_ptr = super::tgm_object_strides(msg, 0);
        assert!(!strides_ptr.is_null());
        assert_eq!(unsafe { *strides_ptr }, 1);

        // dtype string
        let dtype_ptr = super::tgm_object_dtype(msg, 0);
        assert!(!dtype_ptr.is_null());
        let dtype_str = unsafe { CStr::from_ptr(dtype_ptr) }.to_str().unwrap();
        assert_eq!(dtype_str, "float32");

        // type string
        let type_ptr = super::tgm_object_type(msg, 0);
        assert!(!type_ptr.is_null());
        let type_str = unsafe { CStr::from_ptr(type_ptr) }.to_str().unwrap();
        assert_eq!(type_str, "ntensor");

        // byte_order string
        let bo_ptr = super::tgm_object_byte_order(msg, 0);
        assert!(!bo_ptr.is_null());
        let bo_str = unsafe { CStr::from_ptr(bo_ptr) }.to_str().unwrap();
        assert!(bo_str == "little" || bo_str == "big");

        // filter string
        let filter_ptr = super::tgm_object_filter(msg, 0);
        assert!(!filter_ptr.is_null());
        let filter_str = unsafe { CStr::from_ptr(filter_ptr) }.to_str().unwrap();
        assert_eq!(filter_str, "none");

        // compression string
        let comp_ptr = super::tgm_object_compression(msg, 0);
        assert!(!comp_ptr.is_null());
        let comp_str = unsafe { CStr::from_ptr(comp_ptr) }.to_str().unwrap();
        assert_eq!(comp_str, "none");

        // encoding string
        let enc_ptr = super::tgm_payload_encoding(msg, 0);
        assert!(!enc_ptr.is_null());
        let enc_str = unsafe { CStr::from_ptr(enc_ptr) }.to_str().unwrap();
        assert_eq!(enc_str, "none");

        // decoded data
        let mut data_len: usize = 0;
        let data_ptr = super::tgm_object_data(msg, 0, &mut data_len);
        assert!(!data_ptr.is_null());
        assert_eq!(data_len, 16); // 4 × 4 bytes

        let decoded_bytes = unsafe { slice::from_raw_parts(data_ptr, data_len) };
        let decoded_values: Vec<f32> = decoded_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_ne_bytes(*c))
            .collect();
        assert_eq!(decoded_values, values);

        super::tgm_message_free(msg);
    }

    #[test]
    fn ffi_encode_decode_with_hash() {
        let values = [10.0f32, 20.0, 30.0];
        let encoded = ffi_encode_with_hash(&values);

        let mut msg: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_decode(
            encoded.as_ptr(),
            encoded.len(),
            0,
            0, // threads
            0, // verify_hash
            &mut msg,
        );
        assert!(matches!(err, super::TgmError::Ok));

        // Hash should be present
        assert_eq!(super::tgm_payload_has_hash(msg, 0), 1);

        let ht_ptr = super::tgm_object_hash_type(msg, 0);
        assert!(!ht_ptr.is_null());
        let ht_str = unsafe { CStr::from_ptr(ht_ptr) }.to_str().unwrap();
        assert_eq!(ht_str, "xxh3");

        let hv_ptr = super::tgm_object_hash_value(msg, 0);
        assert!(!hv_ptr.is_null());
        let hv_str = unsafe { CStr::from_ptr(hv_ptr) }.to_str().unwrap();
        assert!(!hv_str.is_empty());

        super::tgm_message_free(msg);
    }

    #[test]
    fn ffi_encode_decode_no_hash() {
        let values = [5.0f32];
        let encoded = ffi_encode_single_f32_tensor(&values, "");

        let mut msg: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_decode(encoded.as_ptr(), encoded.len(), 0, 0, 0, &mut msg);
        assert!(matches!(err, super::TgmError::Ok));

        assert_eq!(super::tgm_payload_has_hash(msg, 0), 0);
        assert!(super::tgm_object_hash_type(msg, 0).is_null());
        assert!(super::tgm_object_hash_value(msg, 0).is_null());

        super::tgm_message_free(msg);
    }

    // ── verify_hash on the FFI surface ───────────────────────────────

    #[test]
    fn ffi_decode_verify_hash_succeeds_on_hashed_message() {
        // Cell B: hashed message + verify_hash=1 → Ok.
        let encoded = ffi_encode_with_hash(&[1.0f32, 2.0]);
        let mut msg: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_decode(
            encoded.as_ptr(),
            encoded.len(),
            0,
            0,
            1, // verify_hash
            &mut msg,
        );
        assert!(matches!(err, super::TgmError::Ok));
        assert!(!msg.is_null());
        super::tgm_message_free(msg);
    }

    #[test]
    fn ffi_decode_verify_hash_returns_missing_hash_on_unhashed_message() {
        // Cell C: unhashed message + verify_hash=1 → MissingHash.
        let encoded = ffi_encode_single_f32_tensor(&[5.0f32], "");
        let mut msg: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_decode(
            encoded.as_ptr(),
            encoded.len(),
            0,
            0,
            1, // verify_hash
            &mut msg,
        );
        assert!(
            matches!(err, super::TgmError::MissingHash),
            "expected MissingHash, got error code {}",
            err as i32
        );
        let last = unsafe { CStr::from_ptr(super::tgm_last_error()) }
            .to_str()
            .unwrap();
        assert!(
            last.contains("object 0"),
            "last error should name the offending object: {last}"
        );
        // The offending object index is now reachable from C (was documented
        // but unimplemented before).
        assert_eq!(
            super::tgm_last_error_object_index(),
            0,
            "tgm_last_error_object_index should report the MissingHash object"
        );
        // A subsequent error without an object index clears it back to -1.
        let mut ignored: *mut super::TgmMessage = ptr::null_mut();
        let _ = super::tgm_decode(ptr::null(), 0, 0, 0, 0, &mut ignored);
        assert_eq!(
            super::tgm_last_error_object_index(),
            -1,
            "a non-object error should reset the index"
        );
        // No message handle was returned — nothing to free.
    }

    #[test]
    fn ffi_decode_verify_hash_returns_hash_mismatch_on_tampered_slot() {
        // Cell D: hashed message with a flipped inline-hash-slot
        // byte + verify_hash=1 → HashMismatch.  Tampering the
        // slot (rather than the body) keeps the rest of the frame
        // structurally valid so the CBOR descriptor parses
        // cleanly — only the inline-hash check fires.  See
        // `decode_verify_hash.rs` (Rust core) for the cell E
        // variant where the payload itself is tampered.
        let mut encoded = ffi_encode_with_hash(&[10.0f32, 20.0, 30.0]);
        // Locate the message footer's preceding object frame and
        // flip a byte of the 8-byte hash slot, which lives at
        // `frame_end - 12` for every frame.  Walking from the
        // preamble end (24) we find the first NTensorFrame.
        let frame_start = {
            let mut pos = 24usize;
            loop {
                assert!(pos + 16 <= encoded.len(), "frame not found");
                if &encoded[pos..pos + 2] == b"FR"
                    && tensogram::wire::FrameHeader::read_from(&encoded[pos..])
                        .map(|fh| fh.frame_type.is_data_object())
                        .unwrap_or(false)
                {
                    break pos;
                }
                pos += 1;
            }
        };
        let fh = tensogram::wire::FrameHeader::read_from(&encoded[frame_start..]).unwrap();
        let frame_end = frame_start + fh.total_length as usize;
        let slot_byte = frame_end - 12; // first byte of the 8-byte slot
        encoded[slot_byte] ^= 0xFF;

        let mut msg: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_decode(
            encoded.as_ptr(),
            encoded.len(),
            0,
            0,
            1, // verify_hash
            &mut msg,
        );
        assert!(
            matches!(err, super::TgmError::HashMismatch),
            "expected HashMismatch, got error code {}",
            err as i32
        );
        let last = unsafe { CStr::from_ptr(super::tgm_last_error()) }
            .to_str()
            .unwrap();
        assert!(
            last.contains("object 0"),
            "last error should name the offending object: {last}"
        );
        assert_eq!(super::tgm_last_error_object_index(), 0);
    }

    #[test]
    fn ffi_decode_verify_hash_off_silently_decodes_unhashed_message() {
        // Cell A complement — no verify, unhashed message decodes
        // cleanly (the existing `ffi_encode_decode_no_hash` test
        // covers this implicitly; here we add an explicit
        // verify_hash=0 assertion to pin the default).
        let encoded = ffi_encode_single_f32_tensor(&[5.0f32], "");
        let mut msg: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_decode(
            encoded.as_ptr(),
            encoded.len(),
            0,
            0,
            0, // verify_hash off
            &mut msg,
        );
        assert!(matches!(err, super::TgmError::Ok));
        super::tgm_message_free(msg);
    }

    #[test]
    fn ffi_decode_object_verify_hash_returns_missing_hash_on_unhashed() {
        // Cell C for tgm_decode_object.
        let encoded = ffi_encode_single_f32_tensor(&[5.0f32], "");
        let mut msg: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_decode_object(
            encoded.as_ptr(),
            encoded.len(),
            0,
            0,
            0,
            1, // verify_hash
            &mut msg,
        );
        assert!(
            matches!(err, super::TgmError::MissingHash),
            "expected MissingHash, got error code {}",
            err as i32
        );
    }

    #[test]
    fn ffi_encode_with_extra_metadata() {
        let values = [1.0f32, 2.0];
        let encoded = ffi_encode_single_f32_tensor(&values, r#""source":"test_source","count":42"#);

        let mut msg: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_decode(encoded.as_ptr(), encoded.len(), 0, 0, 0, &mut msg);
        assert!(matches!(err, super::TgmError::Ok));

        // Extract metadata from decoded message
        let mut meta: *mut super::TgmMetadata = ptr::null_mut();
        let err = super::tgm_message_metadata(msg, &mut meta);
        assert!(matches!(err, super::TgmError::Ok));

        let key = CString::new("source").unwrap();
        let val_ptr = super::tgm_metadata_get_string(meta, key.as_ptr());
        assert!(!val_ptr.is_null());
        let val_str = unsafe { CStr::from_ptr(val_ptr) }.to_str().unwrap();
        assert_eq!(val_str, "test_source");

        let key_count = CString::new("count").unwrap();
        let val_int = super::tgm_metadata_get_int(meta, key_count.as_ptr(), -1);
        assert_eq!(val_int, 42);

        super::tgm_metadata_free(meta);
        super::tgm_message_free(msg);
    }

    // ── tgm_encode null/error paths ──

    #[test]
    fn ffi_encode_null_json() {
        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let err = super::tgm_encode(
            ptr::null(),
            ptr::null(),
            ptr::null(),
            0,
            ptr::null(),
            0,
            &mut out,
        );
        assert!(matches!(err, super::TgmError::InvalidArg));
    }

    #[test]
    fn ffi_encode_null_out() {
        let json = CString::new(r#"{"version":3,"descriptors":[]}"#).unwrap();
        let err = super::tgm_encode(
            json.as_ptr(),
            ptr::null(),
            ptr::null(),
            0,
            ptr::null(),
            0,
            ptr::null_mut(),
        );
        assert!(matches!(err, super::TgmError::InvalidArg));
    }

    #[test]
    fn ffi_encode_descriptor_count_mismatch() {
        // JSON says 0 descriptors, but num_objects = 1
        let json = CString::new(r#"{"version":3,"descriptors":[]}"#).unwrap();
        let data: [u8; 4] = [0; 4];
        let data_ptr: *const u8 = data.as_ptr();
        let data_len: usize = 4;
        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let err = super::tgm_encode(
            json.as_ptr(),
            &data_ptr as *const *const u8,
            &data_len as *const usize,
            1, // mismatch!
            ptr::null(),
            0, // threads
            &mut out,
        );
        assert!(matches!(err, super::TgmError::InvalidArg));
    }

    #[test]
    fn ffi_encode_invalid_json() {
        let json = CString::new("not valid json").unwrap();
        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let err = super::tgm_encode(
            json.as_ptr(),
            ptr::null(),
            ptr::null(),
            0,
            ptr::null(),
            0,
            &mut out,
        );
        assert!(matches!(err, super::TgmError::Metadata));
    }

    // ── tgm_decode null/error paths ──

    #[test]
    fn ffi_decode_null_buf() {
        let mut msg: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_decode(ptr::null(), 0, 0, 0, 0, &mut msg);
        assert!(matches!(err, super::TgmError::InvalidArg));
    }

    #[test]
    fn ffi_decode_null_out() {
        let data = [0u8; 10];
        let err = super::tgm_decode(data.as_ptr(), data.len(), 0, 0, 0, ptr::null_mut());
        assert!(matches!(err, super::TgmError::InvalidArg));
    }

    #[test]
    fn ffi_decode_garbage_data() {
        let data = [0u8; 10];
        let mut msg: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_decode(data.as_ptr(), data.len(), 0, 0, 0, &mut msg);
        // Should fail with a framing or other error
        assert!(!matches!(err, super::TgmError::Ok));
    }

    // ── tgm_decode_metadata round-trip ──

    #[test]
    fn ffi_decode_metadata_round_trip() {
        let values = [1.0f32, 2.0];
        let encoded = ffi_encode_single_f32_tensor(&values, r#""source":"meta_test""#);

        let mut meta: *mut super::TgmMetadata = ptr::null_mut();
        let err = super::tgm_decode_metadata(encoded.as_ptr(), encoded.len(), &mut meta);
        assert!(matches!(err, super::TgmError::Ok));
        assert!(!meta.is_null());

        // Version
        assert_eq!(super::tgm_metadata_version(meta), 3);

        // num_objects
        assert_eq!(super::tgm_metadata_num_objects(meta), 1);

        // String lookup
        let key = CString::new("source").unwrap();
        let val_ptr = super::tgm_metadata_get_string(meta, key.as_ptr());
        assert!(!val_ptr.is_null());
        let val_str = unsafe { CStr::from_ptr(val_ptr) }.to_str().unwrap();
        assert_eq!(val_str, "meta_test");

        // Missing key returns null
        let bad_key = CString::new("nonexistent").unwrap();
        assert!(super::tgm_metadata_get_string(meta, bad_key.as_ptr()).is_null());

        // Int with default
        let bad_key2 = CString::new("missing_int").unwrap();
        assert_eq!(
            super::tgm_metadata_get_int(meta, bad_key2.as_ptr(), -999),
            -999
        );

        // Float with default
        let bad_key3 = CString::new("missing_float").unwrap();
        let fval = super::tgm_metadata_get_float(meta, bad_key3.as_ptr(), 3.25);
        assert!((fval - 3.25).abs() < f64::EPSILON);

        super::tgm_metadata_free(meta);
    }

    #[test]
    fn ffi_decode_metadata_null_args() {
        let mut meta: *mut super::TgmMetadata = ptr::null_mut();
        let err = super::tgm_decode_metadata(ptr::null(), 0, &mut meta);
        assert!(matches!(err, super::TgmError::InvalidArg));

        let data = [0u8; 10];
        let err = super::tgm_decode_metadata(data.as_ptr(), data.len(), ptr::null_mut());
        assert!(matches!(err, super::TgmError::InvalidArg));
    }

    // ── tgm_metadata null pointer safety ──

    #[test]
    fn ffi_metadata_accessors_null_handle() {
        assert_eq!(super::tgm_metadata_version(ptr::null()), 0);
        assert_eq!(super::tgm_metadata_num_objects(ptr::null()), 0);
        assert!(super::tgm_metadata_get_string(ptr::null(), ptr::null()).is_null());
        assert_eq!(
            super::tgm_metadata_get_int(ptr::null(), ptr::null(), -1),
            -1
        );
        assert_eq!(
            super::tgm_metadata_get_float(ptr::null(), ptr::null(), 1.5),
            1.5
        );
    }

    #[test]
    fn ffi_metadata_get_string_null_key() {
        let encoded = ffi_encode_single_f32_tensor(&[1.0f32], "");
        let mut meta: *mut super::TgmMetadata = ptr::null_mut();
        let err = super::tgm_decode_metadata(encoded.as_ptr(), encoded.len(), &mut meta);
        assert!(matches!(err, super::TgmError::Ok));

        assert!(super::tgm_metadata_get_string(meta, ptr::null()).is_null());
        assert_eq!(super::tgm_metadata_get_int(meta, ptr::null(), -1), -1);
        assert_eq!(super::tgm_metadata_get_float(meta, ptr::null(), 1.5), 1.5);

        super::tgm_metadata_free(meta);
    }

    #[test]
    fn ffi_metadata_get_version_via_string() {
        let encoded = ffi_encode_single_f32_tensor(&[1.0f32], "");
        let mut meta: *mut super::TgmMetadata = ptr::null_mut();
        let err = super::tgm_decode_metadata(encoded.as_ptr(), encoded.len(), &mut meta);
        assert!(matches!(err, super::TgmError::Ok));

        let key = CString::new("version").unwrap();
        let val_ptr = super::tgm_metadata_get_string(meta, key.as_ptr());
        assert!(!val_ptr.is_null());
        let val_str = unsafe { CStr::from_ptr(val_ptr) }.to_str().unwrap();
        assert_eq!(val_str, "3");

        let ival = super::tgm_metadata_get_int(meta, key.as_ptr(), -1);
        assert_eq!(ival, 3);

        super::tgm_metadata_free(meta);
    }

    #[test]
    fn ffi_metadata_get_float_value() {
        let values = [1.0f32];
        let encoded = ffi_encode_single_f32_tensor(&values, r#""temperature":98.6"#);

        let mut meta: *mut super::TgmMetadata = ptr::null_mut();
        let err = super::tgm_decode_metadata(encoded.as_ptr(), encoded.len(), &mut meta);
        assert!(matches!(err, super::TgmError::Ok));

        let key = CString::new("temperature").unwrap();
        let fval = super::tgm_metadata_get_float(meta, key.as_ptr(), 0.0);
        assert!((fval - 98.6).abs() < 0.01);

        super::tgm_metadata_free(meta);
    }

    // ── tgm_decode_object ──

    #[test]
    fn ffi_decode_object_round_trip() {
        let values = [10.0f32, 20.0, 30.0, 40.0];
        let encoded = ffi_encode_single_f32_tensor(&values, "");

        let mut msg: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_decode_object(
            encoded.as_ptr(),
            encoded.len(),
            0, // index
            0, // native byte order
            0, // threads
            0, // verify_hash
            &mut msg,
        );
        assert!(matches!(err, super::TgmError::Ok));
        assert!(!msg.is_null());

        // Single object in result
        assert_eq!(super::tgm_message_num_objects(msg), 1);
        assert_eq!(super::tgm_object_ndim(msg, 0), 1);

        let mut data_len: usize = 0;
        let data_ptr = super::tgm_object_data(msg, 0, &mut data_len);
        assert!(!data_ptr.is_null());
        let decoded_bytes = unsafe { slice::from_raw_parts(data_ptr, data_len) };
        let decoded_values: Vec<f32> = decoded_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_ne_bytes(*c))
            .collect();
        assert_eq!(decoded_values, values);

        super::tgm_message_free(msg);
    }

    #[test]
    fn ffi_decode_object_out_of_range() {
        let encoded = ffi_encode_single_f32_tensor(&[1.0f32], "");
        let mut msg: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_decode_object(
            encoded.as_ptr(),
            encoded.len(),
            999, // out of range
            0,
            0, // threads
            0, // verify_hash
            &mut msg,
        );
        assert!(!matches!(err, super::TgmError::Ok));
    }

    #[test]
    fn ffi_decode_object_null_args() {
        let mut msg: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_decode_object(ptr::null(), 0, 0, 0, 0, 0, &mut msg);
        assert!(matches!(err, super::TgmError::InvalidArg));

        let data = [0u8; 10];
        let err = super::tgm_decode_object(data.as_ptr(), data.len(), 0, 0, 0, 0, ptr::null_mut());
        assert!(matches!(err, super::TgmError::InvalidArg));
    }

    // ── tgm_message_metadata ──

    #[test]
    fn ffi_message_metadata_null_args() {
        let err = super::tgm_message_metadata(ptr::null(), ptr::null_mut());
        assert!(matches!(err, super::TgmError::InvalidArg));

        let encoded = ffi_encode_single_f32_tensor(&[1.0f32], "");
        let mut msg: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_decode(encoded.as_ptr(), encoded.len(), 0, 0, 0, &mut msg);
        assert!(matches!(err, super::TgmError::Ok));

        let err = super::tgm_message_metadata(msg, ptr::null_mut());
        assert!(matches!(err, super::TgmError::InvalidArg));

        super::tgm_message_free(msg);
    }

    // ── tgm_message accessors with null msg ──

    #[test]
    fn ffi_message_accessors_null_handle() {
        assert_eq!(super::tgm_message_version(ptr::null()), 0);
        assert_eq!(super::tgm_message_num_objects(ptr::null()), 0);
        assert_eq!(super::tgm_message_num_decoded(ptr::null()), 0);
        assert_eq!(super::tgm_object_ndim(ptr::null(), 0), 0);
        assert!(super::tgm_object_shape(ptr::null(), 0).is_null());
        assert!(super::tgm_object_strides(ptr::null(), 0).is_null());
        assert!(super::tgm_object_dtype(ptr::null(), 0).is_null());
        assert!(super::tgm_object_type(ptr::null(), 0).is_null());
        assert!(super::tgm_object_byte_order(ptr::null(), 0).is_null());
        assert!(super::tgm_object_filter(ptr::null(), 0).is_null());
        assert!(super::tgm_object_compression(ptr::null(), 0).is_null());
        assert!(super::tgm_payload_encoding(ptr::null(), 0).is_null());
        assert_eq!(super::tgm_payload_has_hash(ptr::null(), 0), 0);
        assert!(super::tgm_object_hash_type(ptr::null(), 0).is_null());
        assert!(super::tgm_object_hash_value(ptr::null(), 0).is_null());

        let mut data_len: usize = 99;
        let data_ptr = super::tgm_object_data(ptr::null(), 0, &mut data_len);
        assert!(data_ptr.is_null());
        assert_eq!(data_len, 0);
    }

    // ── tgm_message accessors out-of-bounds index ──

    #[test]
    fn ffi_message_accessors_out_of_bounds() {
        let encoded = ffi_encode_single_f32_tensor(&[1.0f32], "");
        let mut msg: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_decode(encoded.as_ptr(), encoded.len(), 0, 0, 0, &mut msg);
        assert!(matches!(err, super::TgmError::Ok));

        // Index 1 does not exist (only index 0)
        assert_eq!(super::tgm_object_ndim(msg, 1), 0);
        assert!(super::tgm_object_shape(msg, 1).is_null());
        assert!(super::tgm_object_strides(msg, 1).is_null());
        assert!(super::tgm_object_dtype(msg, 1).is_null());
        assert!(super::tgm_object_type(msg, 1).is_null());
        assert!(super::tgm_object_byte_order(msg, 1).is_null());
        assert!(super::tgm_object_filter(msg, 1).is_null());
        assert!(super::tgm_object_compression(msg, 1).is_null());
        assert!(super::tgm_payload_encoding(msg, 1).is_null());
        assert_eq!(super::tgm_payload_has_hash(msg, 1), 0);
        assert!(super::tgm_object_hash_type(msg, 1).is_null());
        assert!(super::tgm_object_hash_value(msg, 1).is_null());

        let mut data_len: usize = 99;
        let data_ptr = super::tgm_object_data(msg, 1, &mut data_len);
        assert!(data_ptr.is_null());
        assert_eq!(data_len, 0);

        super::tgm_message_free(msg);
    }

    // ── tgm_object_data with null out_len ──

    #[test]
    fn ffi_object_data_null_out_len() {
        let encoded = ffi_encode_single_f32_tensor(&[1.0f32], "");
        let mut msg: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_decode(encoded.as_ptr(), encoded.len(), 0, 0, 0, &mut msg);
        assert!(matches!(err, super::TgmError::Ok));

        // null out_len should not crash
        let data_ptr = super::tgm_object_data(msg, 0, ptr::null_mut());
        assert!(!data_ptr.is_null());

        super::tgm_message_free(msg);
    }

    // ── tgm_decode_range ──

    #[test]
    fn ffi_decode_range_round_trip() {
        let values = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let encoded = ffi_encode_single_f32_tensor(&values, "");

        // Request elements [2..5) (3 elements)
        let range_offset: u64 = 2;
        let range_count: u64 = 3;
        let mut out_buf = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let mut out_count: usize = 0;

        let err = super::tgm_decode_range(
            encoded.as_ptr(),
            encoded.len(),
            0,
            &range_offset as *const u64,
            &range_count as *const u64,
            1,
            0, // no native byte order
            0, // threads
            1, // join
            &mut out_buf,
            &mut out_count,
        );
        assert!(matches!(err, super::TgmError::Ok));
        assert_eq!(out_count, 1);
        assert!(!out_buf.data.is_null());

        let decoded_bytes = unsafe { slice::from_raw_parts(out_buf.data, out_buf.len) };
        let decoded_values: Vec<f32> = decoded_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_ne_bytes(*c))
            .collect();
        assert_eq!(decoded_values, [3.0, 4.0, 5.0]);

        super::tgm_bytes_free(out_buf);
    }

    #[test]
    fn ffi_decode_range_split_mode() {
        let values = [10.0f32, 20.0, 30.0, 40.0];
        let encoded = ffi_encode_single_f32_tensor(&values, "");

        // Two ranges: [0..2), [2..4)
        let range_offsets: [u64; 2] = [0, 2];
        let range_counts: [u64; 2] = [2, 2];
        let mut out_bufs = [
            super::TgmBytes {
                data: ptr::null_mut(),
                len: 0,
            },
            super::TgmBytes {
                data: ptr::null_mut(),
                len: 0,
            },
        ];
        let mut out_count: usize = 0;

        let err = super::tgm_decode_range(
            encoded.as_ptr(),
            encoded.len(),
            0,
            range_offsets.as_ptr(),
            range_counts.as_ptr(),
            2,
            0,
            0, // threads
            0, // split mode (join=0)
            out_bufs.as_mut_ptr(),
            &mut out_count,
        );
        assert!(matches!(err, super::TgmError::Ok));
        assert_eq!(out_count, 2);

        // First range: [10.0, 20.0]
        let bytes0 = unsafe { slice::from_raw_parts(out_bufs[0].data, out_bufs[0].len) };
        let vals0: Vec<f32> = bytes0
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_ne_bytes(*c))
            .collect();
        assert_eq!(vals0, [10.0, 20.0]);

        // Second range: [30.0, 40.0]
        let bytes1 = unsafe { slice::from_raw_parts(out_bufs[1].data, out_bufs[1].len) };
        let vals1: Vec<f32> = bytes1
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_ne_bytes(*c))
            .collect();
        assert_eq!(vals1, [30.0, 40.0]);

        // TgmBytes is not Copy, so manually construct values for free
        super::tgm_bytes_free(super::TgmBytes {
            data: out_bufs[0].data,
            len: out_bufs[0].len,
        });
        super::tgm_bytes_free(super::TgmBytes {
            data: out_bufs[1].data,
            len: out_bufs[1].len,
        });
    }

    #[test]
    fn ffi_decode_range_null_args() {
        let mut out_buf = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let mut out_count: usize = 0;

        // null buf
        let err = super::tgm_decode_range(
            ptr::null(),
            0,
            0,
            ptr::null(),
            ptr::null(),
            0,
            0,
            0,
            0,
            &mut out_buf,
            &mut out_count,
        );
        assert!(matches!(err, super::TgmError::InvalidArg));

        // null out
        let data = [0u8; 10];
        let err = super::tgm_decode_range(
            data.as_ptr(),
            data.len(),
            0,
            ptr::null(),
            ptr::null(),
            0,
            0,
            0,
            0,
            ptr::null_mut(),
            &mut out_count,
        );
        assert!(matches!(err, super::TgmError::InvalidArg));

        // null out_count
        let err = super::tgm_decode_range(
            data.as_ptr(),
            data.len(),
            0,
            ptr::null(),
            ptr::null(),
            0,
            0,
            0,
            0,
            &mut out_buf,
            ptr::null_mut(),
        );
        assert!(matches!(err, super::TgmError::InvalidArg));
    }

    #[test]
    fn ffi_decode_range_null_ranges_with_nonzero_count() {
        let encoded = ffi_encode_single_f32_tensor(&[1.0f32], "");
        let mut out_buf = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let mut out_count: usize = 0;

        let err = super::tgm_decode_range(
            encoded.as_ptr(),
            encoded.len(),
            0,
            ptr::null(), // null ranges_offsets
            ptr::null(), // null ranges_counts
            1,           // but num_ranges > 0
            0,
            0, // threads
            0,
            &mut out_buf,
            &mut out_count,
        );
        assert!(matches!(err, super::TgmError::InvalidArg));
    }

    // ── tgm_scan ──

    #[test]
    fn ffi_scan_single_message() {
        let encoded = ffi_encode_single_f32_tensor(&[1.0f32, 2.0], "");

        let mut result: *mut super::TgmScanResult = ptr::null_mut();
        let err = super::tgm_scan(encoded.as_ptr(), encoded.len(), &mut result);
        assert!(matches!(err, super::TgmError::Ok));
        assert!(!result.is_null());

        assert_eq!(super::tgm_scan_count(result), 1);

        let entry = super::tgm_scan_entry(result, 0);
        assert_eq!(entry.offset, 0);
        assert_eq!(entry.length, encoded.len());

        // Out of bounds entry returns sentinel (offset=usize::MAX, length=0)
        // and sets tgm_last_error
        let bad = super::tgm_scan_entry(result, 999);
        assert_eq!(bad.offset, usize::MAX);
        assert_eq!(bad.length, 0);
        let err_ptr = super::tgm_last_error();
        assert!(!err_ptr.is_null());
        let err_str = unsafe { CStr::from_ptr(err_ptr) }.to_str().unwrap();
        assert!(
            err_str.contains("out of range"),
            "expected OOB error, got: {err_str}"
        );

        super::tgm_scan_free(result);
    }

    #[test]
    fn ffi_scan_null_args() {
        let mut result: *mut super::TgmScanResult = ptr::null_mut();
        let err = super::tgm_scan(ptr::null(), 0, &mut result);
        assert!(matches!(err, super::TgmError::InvalidArg));

        let data = [0u8; 10];
        let err = super::tgm_scan(data.as_ptr(), data.len(), ptr::null_mut());
        assert!(matches!(err, super::TgmError::InvalidArg));
    }

    #[test]
    fn ffi_scan_null_handle_accessors() {
        assert_eq!(super::tgm_scan_count(ptr::null()), 0);
        let entry = super::tgm_scan_entry(ptr::null(), 0);
        assert_eq!(entry.offset, usize::MAX);
        assert_eq!(entry.length, 0);
    }

    #[test]
    fn ffi_scan_concatenated_messages() {
        let msg1 = ffi_encode_single_f32_tensor(&[1.0f32], "");
        let msg2 = ffi_encode_single_f32_tensor(&[2.0f32], "");
        let mut concat = msg1.clone();
        concat.extend_from_slice(&msg2);

        let mut result: *mut super::TgmScanResult = ptr::null_mut();
        let err = super::tgm_scan(concat.as_ptr(), concat.len(), &mut result);
        assert!(matches!(err, super::TgmError::Ok));

        assert_eq!(super::tgm_scan_count(result), 2);

        let e0 = super::tgm_scan_entry(result, 0);
        assert_eq!(e0.offset, 0);
        assert_eq!(e0.length, msg1.len());

        let e1 = super::tgm_scan_entry(result, 1);
        assert_eq!(e1.offset, msg1.len());
        assert_eq!(e1.length, msg2.len());

        super::tgm_scan_free(result);
    }

    // ── tgm_file_* functions ──

    #[test]
    fn ffi_file_create_append_count_decode_close() {
        let dir = std::env::temp_dir();
        let path = dir.join("ffi_test_file.tgm");
        let _ = std::fs::remove_file(&path);

        let c_path = CString::new(path.to_str().unwrap()).unwrap();

        // Create
        let mut file: *mut super::TgmFile = ptr::null_mut();
        let err = super::tgm_file_create(c_path.as_ptr(), &mut file);
        assert!(matches!(err, super::TgmError::Ok));
        assert!(!file.is_null());

        // Append a message
        let values = [10.0f32, 20.0, 30.0];
        let shape_str = format!("[{}]", values.len());
        let json = format!(
            r#"{{"version":3,"descriptors":[{{"type":"ntensor","ndim":1,"shape":{shape},"strides":[1],"dtype":"float32","byte_order":"{bo}","encoding":"none","filter":"none","compression":"none"}}]}}"#,
            shape = shape_str,
            bo = if cfg!(target_endian = "little") {
                "little"
            } else {
                "big"
            },
        );
        let c_json = CString::new(json).unwrap();
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let data_ptr: *const u8 = data.as_ptr();
        let data_len: usize = data.len();

        let err = super::tgm_file_append(
            file,
            c_json.as_ptr(),
            &data_ptr as *const *const u8,
            &data_len as *const usize,
            1,
            ptr::null(),
            0,
        );
        assert!(matches!(err, super::TgmError::Ok));

        // Check path accessor
        let path_ptr = super::tgm_file_path(file);
        assert!(!path_ptr.is_null());
        let path_str = unsafe { CStr::from_ptr(path_ptr) }.to_str().unwrap();
        assert!(path_str.contains("ffi_test_file.tgm"));

        super::tgm_file_close(file);

        // Re-open for reading
        let mut file2: *mut super::TgmFile = ptr::null_mut();
        let err = super::tgm_file_open(c_path.as_ptr(), &mut file2);
        assert!(matches!(err, super::TgmError::Ok));

        // Message count
        let mut count: usize = 0;
        let err = super::tgm_file_message_count(file2, &mut count);
        assert!(matches!(err, super::TgmError::Ok));
        assert_eq!(count, 1);

        // Decode message
        let mut msg: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_file_decode_message(file2, 0, 0, 0, 0, &mut msg);
        assert!(matches!(err, super::TgmError::Ok));

        assert_eq!(super::tgm_message_num_objects(msg), 1);
        let mut data_len2: usize = 0;
        let dp = super::tgm_object_data(msg, 0, &mut data_len2);
        assert!(!dp.is_null());
        let decoded_bytes = unsafe { slice::from_raw_parts(dp, data_len2) };
        let decoded_values: Vec<f32> = decoded_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_ne_bytes(*c))
            .collect();
        assert_eq!(decoded_values, values);

        super::tgm_message_free(msg);

        // Read raw message
        let mut raw = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let err = super::tgm_file_read_message(file2, 0, &mut raw);
        assert!(matches!(err, super::TgmError::Ok));
        assert!(!raw.data.is_null());
        assert!(raw.len > 0);
        super::tgm_bytes_free(raw);

        super::tgm_file_close(file2);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn ffi_file_open_nonexistent() {
        let c_path = CString::new("/nonexistent/file.tgm").unwrap();
        let mut file: *mut super::TgmFile = ptr::null_mut();
        let err = super::tgm_file_open(c_path.as_ptr(), &mut file);
        assert!(!matches!(err, super::TgmError::Ok));
    }

    #[test]
    fn ffi_file_null_args() {
        let mut file: *mut super::TgmFile = ptr::null_mut();

        // open null path
        let err = super::tgm_file_open(ptr::null(), &mut file);
        assert!(matches!(err, super::TgmError::InvalidArg));

        // open null out
        let c_path = CString::new("/tmp/test.tgm").unwrap();
        let err = super::tgm_file_open(c_path.as_ptr(), ptr::null_mut());
        assert!(matches!(err, super::TgmError::InvalidArg));

        // create null path
        let err = super::tgm_file_create(ptr::null(), &mut file);
        assert!(matches!(err, super::TgmError::InvalidArg));

        // create null out
        let err = super::tgm_file_create(c_path.as_ptr(), ptr::null_mut());
        assert!(matches!(err, super::TgmError::InvalidArg));

        // message_count null args
        let err = super::tgm_file_message_count(ptr::null_mut(), ptr::null_mut());
        assert!(matches!(err, super::TgmError::InvalidArg));

        // decode_message null args
        let err = super::tgm_file_decode_message(ptr::null_mut(), 0, 0, 0, 0, ptr::null_mut());
        assert!(matches!(err, super::TgmError::InvalidArg));

        // read_message null args
        let err = super::tgm_file_read_message(ptr::null_mut(), 0, ptr::null_mut());
        assert!(matches!(err, super::TgmError::InvalidArg));

        // append null args
        let err = super::tgm_file_append(
            ptr::null_mut(),
            ptr::null(),
            ptr::null(),
            ptr::null(),
            0,
            ptr::null(),
            0,
        );
        assert!(matches!(err, super::TgmError::InvalidArg));

        // append_raw null args
        let err = super::tgm_file_append_raw(ptr::null_mut(), ptr::null(), 0);
        assert!(matches!(err, super::TgmError::InvalidArg));

        // path null
        assert!(super::tgm_file_path(ptr::null()).is_null());
    }

    #[test]
    fn ffi_file_append_raw_round_trip() {
        let dir = std::env::temp_dir();
        let path = dir.join("ffi_test_append_raw.tgm");
        let _ = std::fs::remove_file(&path);

        let c_path = CString::new(path.to_str().unwrap()).unwrap();

        // Create
        let mut file: *mut super::TgmFile = ptr::null_mut();
        let err = super::tgm_file_create(c_path.as_ptr(), &mut file);
        assert!(matches!(err, super::TgmError::Ok));

        // Encode a message in memory, then append raw bytes
        let encoded = ffi_encode_single_f32_tensor(&[1.0f32, 2.0], "");
        let err = super::tgm_file_append_raw(file, encoded.as_ptr(), encoded.len());
        assert!(matches!(err, super::TgmError::Ok));

        // Count
        let mut count: usize = 0;
        let err = super::tgm_file_message_count(file, &mut count);
        assert!(matches!(err, super::TgmError::Ok));
        assert_eq!(count, 1);

        super::tgm_file_close(file);
        let _ = std::fs::remove_file(&path);
    }

    // ── tgm_streaming_encoder_* ──

    #[test]
    fn ffi_streaming_encoder_round_trip() {
        let dir = std::env::temp_dir();
        let path = dir.join("ffi_streaming_test.tgm");
        let _ = std::fs::remove_file(&path);

        let c_path = CString::new(path.to_str().unwrap()).unwrap();
        let meta_json = CString::new(r#"{"version":3}"#).unwrap();

        // Create
        let mut enc: *mut super::TgmStreamingEncoder = ptr::null_mut();
        let err = super::tgm_streaming_encoder_create(
            c_path.as_ptr(),
            meta_json.as_ptr(),
            ptr::null(), // no hash
            0,           // threads
            &mut enc,
        );
        assert!(matches!(err, super::TgmError::Ok));
        assert!(!enc.is_null());

        // Write an object
        let values = [100.0f32, 200.0, 300.0];
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let desc_json = CString::new(format!(
            r#"{{"type":"ntensor","ndim":1,"shape":[{len}],"strides":[1],"dtype":"float32","byte_order":"{bo}","encoding":"none","filter":"none","compression":"none"}}"#,
            len = values.len(),
            bo = if cfg!(target_endian = "little") { "little" } else { "big" },
        )).unwrap();

        let err =
            super::tgm_streaming_encoder_write(enc, desc_json.as_ptr(), data.as_ptr(), data.len());
        assert!(matches!(err, super::TgmError::Ok));

        // Count
        assert_eq!(super::tgm_streaming_encoder_count(enc), 1);

        // Finish
        let err = super::tgm_streaming_encoder_finish(enc);
        assert!(matches!(err, super::TgmError::Ok));

        // Double finish should fail
        let err = super::tgm_streaming_encoder_finish(enc);
        assert!(matches!(err, super::TgmError::InvalidArg));

        // Count after finish
        assert_eq!(super::tgm_streaming_encoder_count(enc), 0);

        // Free
        super::tgm_streaming_encoder_free(enc);

        // Read back and verify
        let mut file: *mut super::TgmFile = ptr::null_mut();
        let err = super::tgm_file_open(c_path.as_ptr(), &mut file);
        assert!(matches!(err, super::TgmError::Ok));

        let mut count: usize = 0;
        let err = super::tgm_file_message_count(file, &mut count);
        assert!(matches!(err, super::TgmError::Ok));
        assert_eq!(count, 1);

        let mut msg: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_file_decode_message(file, 0, 0, 0, 0, &mut msg);
        assert!(matches!(err, super::TgmError::Ok));

        let mut data_len: usize = 0;
        let dp = super::tgm_object_data(msg, 0, &mut data_len);
        let decoded_bytes = unsafe { slice::from_raw_parts(dp, data_len) };
        let decoded_values: Vec<f32> = decoded_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_ne_bytes(*c))
            .collect();
        assert_eq!(decoded_values, values);

        super::tgm_message_free(msg);
        super::tgm_file_close(file);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn ffi_streaming_encoder_null_args() {
        let mut enc: *mut super::TgmStreamingEncoder = ptr::null_mut();

        // create with null path
        let meta = CString::new(r#"{"version":3}"#).unwrap();
        let err = super::tgm_streaming_encoder_create(
            ptr::null(),
            meta.as_ptr(),
            ptr::null(),
            0,
            &mut enc,
        );
        assert!(matches!(err, super::TgmError::InvalidArg));

        // create with null metadata
        let p = CString::new("/tmp/dummy.tgm").unwrap();
        let err =
            super::tgm_streaming_encoder_create(p.as_ptr(), ptr::null(), ptr::null(), 0, &mut enc);
        assert!(matches!(err, super::TgmError::InvalidArg));

        // create with null out
        let err = super::tgm_streaming_encoder_create(
            p.as_ptr(),
            meta.as_ptr(),
            ptr::null(),
            0,
            ptr::null_mut(),
        );
        assert!(matches!(err, super::TgmError::InvalidArg));

        // write null enc
        let desc = CString::new(r#"{}"#).unwrap();
        let data = [0u8; 4];
        let err = super::tgm_streaming_encoder_write(
            ptr::null_mut(),
            desc.as_ptr(),
            data.as_ptr(),
            data.len(),
        );
        assert!(matches!(err, super::TgmError::InvalidArg));

        // write null descriptor
        // Need a valid encoder for this — skip as it requires file creation

        // finish null
        let err = super::tgm_streaming_encoder_finish(ptr::null_mut());
        assert!(matches!(err, super::TgmError::InvalidArg));

        // count null
        assert_eq!(super::tgm_streaming_encoder_count(ptr::null()), 0);

        // free null — should not crash
        super::tgm_streaming_encoder_free(ptr::null_mut());
    }

    #[test]
    fn ffi_streaming_encoder_write_null_data() {
        let dir = std::env::temp_dir();
        let path = dir.join("ffi_streaming_null_data.tgm");
        let _ = std::fs::remove_file(&path);

        let c_path = CString::new(path.to_str().unwrap()).unwrap();
        let meta_json = CString::new(r#"{"version":3}"#).unwrap();

        let mut enc: *mut super::TgmStreamingEncoder = ptr::null_mut();
        let err = super::tgm_streaming_encoder_create(
            c_path.as_ptr(),
            meta_json.as_ptr(),
            ptr::null(),
            0,
            &mut enc,
        );
        assert!(matches!(err, super::TgmError::Ok));

        let desc = CString::new(r#"{"type":"ntensor","ndim":1,"shape":[1],"strides":[1],"dtype":"float32","byte_order":"little","encoding":"none","filter":"none","compression":"none"}"#).unwrap();
        let err = super::tgm_streaming_encoder_write(enc, desc.as_ptr(), ptr::null(), 4);
        assert!(matches!(err, super::TgmError::InvalidArg));

        // Write with null descriptor json
        let data = [0u8; 4];
        let err = super::tgm_streaming_encoder_write(enc, ptr::null(), data.as_ptr(), data.len());
        assert!(matches!(err, super::TgmError::InvalidArg));

        super::tgm_streaming_encoder_free(enc);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn ffi_streaming_encoder_with_preceder() {
        let dir = std::env::temp_dir();
        let path = dir.join("ffi_streaming_preceder.tgm");
        let _ = std::fs::remove_file(&path);

        let c_path = CString::new(path.to_str().unwrap()).unwrap();
        let meta_json = CString::new(r#"{"version":3}"#).unwrap();

        let mut enc: *mut super::TgmStreamingEncoder = ptr::null_mut();
        let err = super::tgm_streaming_encoder_create(
            c_path.as_ptr(),
            meta_json.as_ptr(),
            ptr::null(),
            0,
            &mut enc,
        );
        assert!(matches!(err, super::TgmError::Ok));

        // Write preceder
        let preceder_json = CString::new(r#"{"param":"2t","source":"test"}"#).unwrap();
        let err = super::tgm_streaming_encoder_write_preceder(enc, preceder_json.as_ptr());
        assert!(matches!(err, super::TgmError::Ok));

        // Write object after preceder
        let values = [42.0f32];
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let desc_json = CString::new(format!(
            r#"{{"type":"ntensor","ndim":1,"shape":[1],"strides":[1],"dtype":"float32","byte_order":"{bo}","encoding":"none","filter":"none","compression":"none"}}"#,
            bo = if cfg!(target_endian = "little") { "little" } else { "big" },
        )).unwrap();

        let err =
            super::tgm_streaming_encoder_write(enc, desc_json.as_ptr(), data.as_ptr(), data.len());
        assert!(matches!(err, super::TgmError::Ok));

        let err = super::tgm_streaming_encoder_finish(enc);
        assert!(matches!(err, super::TgmError::Ok));
        super::tgm_streaming_encoder_free(enc);

        // Re-open and verify the metadata contains the preceder keys
        let mut file: *mut super::TgmFile = ptr::null_mut();
        let err = super::tgm_file_open(c_path.as_ptr(), &mut file);
        assert!(matches!(err, super::TgmError::Ok));

        let mut msg: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_file_decode_message(file, 0, 0, 0, 0, &mut msg);
        assert!(matches!(err, super::TgmError::Ok));

        let mut meta: *mut super::TgmMetadata = ptr::null_mut();
        let err = super::tgm_message_metadata(msg, &mut meta);
        assert!(matches!(err, super::TgmError::Ok));

        let key = CString::new("param").unwrap();
        let val_ptr = super::tgm_metadata_get_string(meta, key.as_ptr());
        assert!(!val_ptr.is_null());
        let val_str = unsafe { CStr::from_ptr(val_ptr) }.to_str().unwrap();
        assert_eq!(val_str, "2t");

        super::tgm_metadata_free(meta);
        super::tgm_message_free(msg);
        super::tgm_file_close(file);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn ffi_streaming_encoder_write_preceder_null_args() {
        let err = super::tgm_streaming_encoder_write_preceder(ptr::null_mut(), ptr::null());
        assert!(matches!(err, super::TgmError::InvalidArg));
    }

    #[test]
    fn ffi_streaming_encoder_set_footer_metadata() {
        // Footer annotations override the header value for the same key and
        // are readable from `_extra_` once the message is decoded.
        let dir = std::env::temp_dir();
        let path = dir.join("ffi_streaming_footer_metadata.tgm");
        let _ = std::fs::remove_file(&path);

        let c_path = CString::new(path.to_str().unwrap()).unwrap();
        let meta_json = CString::new(r#"{"_extra_":{"status":"provisional"}}"#).unwrap();

        let mut enc: *mut super::TgmStreamingEncoder = ptr::null_mut();
        let err = super::tgm_streaming_encoder_create(
            c_path.as_ptr(),
            meta_json.as_ptr(),
            ptr::null(),
            0,
            &mut enc,
        );
        assert!(matches!(err, super::TgmError::Ok));

        let values = [42.0f32];
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let desc_json = CString::new(format!(
            r#"{{"type":"ntensor","ndim":1,"shape":[1],"strides":[1],"dtype":"float32","byte_order":"{bo}","encoding":"none","filter":"none","compression":"none"}}"#,
            bo = if cfg!(target_endian = "little") { "little" } else { "big" },
        )).unwrap();
        let err =
            super::tgm_streaming_encoder_write(enc, desc_json.as_ptr(), data.as_ptr(), data.len());
        assert!(matches!(err, super::TgmError::Ok));

        let footer_json = CString::new(r#"{"status":"complete","written":1}"#).unwrap();
        let err = super::tgm_streaming_encoder_set_footer_metadata(enc, footer_json.as_ptr());
        assert!(matches!(err, super::TgmError::Ok));

        let err = super::tgm_streaming_encoder_finish(enc);
        assert!(matches!(err, super::TgmError::Ok));

        // Once finished the encoder rejects further annotations.
        let err = super::tgm_streaming_encoder_set_footer_metadata(enc, footer_json.as_ptr());
        assert!(matches!(err, super::TgmError::InvalidArg));
        super::tgm_streaming_encoder_free(enc);

        let mut file: *mut super::TgmFile = ptr::null_mut();
        let err = super::tgm_file_open(c_path.as_ptr(), &mut file);
        assert!(matches!(err, super::TgmError::Ok));
        let mut msg: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_file_decode_message(file, 0, 0, 0, 0, &mut msg);
        assert!(matches!(err, super::TgmError::Ok));
        let mut meta: *mut super::TgmMetadata = ptr::null_mut();
        let err = super::tgm_message_metadata(msg, &mut meta);
        assert!(matches!(err, super::TgmError::Ok));

        let key = CString::new("status").unwrap();
        let val_ptr = super::tgm_metadata_get_string(meta, key.as_ptr());
        assert!(!val_ptr.is_null());
        let val_str = unsafe { CStr::from_ptr(val_ptr) }.to_str().unwrap();
        assert_eq!(val_str, "complete", "footer annotation must win");

        super::tgm_metadata_free(meta);
        super::tgm_message_free(msg);
        super::tgm_file_close(file);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn ffi_streaming_metadata_keeps_large_integers_and_refuses_section_names() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("large_integers.tgm");
        let c_path = CString::new(path.to_str().unwrap()).unwrap();
        let meta_json = CString::new(
            r#"{"header_big":18446744073709551615,"base":[{"base_big":18446744073709551614}]}"#,
        )
        .unwrap();
        let mut enc: *mut super::TgmStreamingEncoder = ptr::null_mut();
        let err = super::tgm_streaming_encoder_create(
            c_path.as_ptr(),
            meta_json.as_ptr(),
            ptr::null(),
            0,
            &mut enc,
        );
        assert!(matches!(err, super::TgmError::Ok));

        let preceder = CString::new(r#"{"preceder_big":18446744073709551613}"#).unwrap();
        let err = super::tgm_streaming_encoder_write_preceder(enc, preceder.as_ptr());
        assert!(matches!(err, super::TgmError::Ok));
        let desc_json = CString::new(format!(
            r#"{{"type":"ntensor","ndim":1,"shape":[1],"strides":[1],"dtype":"float32","byte_order":"{bo}","encoding":"none","filter":"none","compression":"none"}}"#,
            bo = if cfg!(target_endian = "little") { "little" } else { "big" },
        ))
        .unwrap();
        let data = 1.0f32.to_ne_bytes();
        let err =
            super::tgm_streaming_encoder_write(enc, desc_json.as_ptr(), data.as_ptr(), data.len());
        assert!(matches!(err, super::TgmError::Ok));

        for key in ["_reserved_", "base", "_extra_", "extra"] {
            let json = CString::new(format!(r#"{{"kept_out":1,"{key}":{{}}}}"#)).unwrap();
            let err = super::tgm_streaming_encoder_set_footer_metadata(enc, json.as_ptr());
            assert!(matches!(err, super::TgmError::Metadata), "{key}");
            let message = unsafe { CStr::from_ptr(super::tgm_last_error()) }
                .to_str()
                .unwrap();
            assert!(message.contains(&format!("'{key}'")), "{message}");
        }
        let footer = CString::new(r#"{"footer_big":18446744073709551612}"#).unwrap();
        let err = super::tgm_streaming_encoder_set_footer_metadata(enc, footer.as_ptr());
        assert!(matches!(err, super::TgmError::Ok));
        let err = super::tgm_streaming_encoder_finish(enc);
        assert!(matches!(err, super::TgmError::Ok));
        super::tgm_streaming_encoder_free(enc);

        let meta = tensogram::decode_metadata(&std::fs::read(&path).unwrap()).unwrap();
        let exact = |v: u64| ciborium::Value::from(v);
        assert_eq!(meta.extra["header_big"], exact(u64::MAX));
        assert_eq!(meta.base[0]["base_big"], exact(u64::MAX - 1));
        assert_eq!(meta.base[0]["preceder_big"], exact(u64::MAX - 2));
        assert_eq!(meta.extra["footer_big"], exact(u64::MAX - 3));
        assert!(!meta.extra.contains_key("kept_out"));
    }

    #[test]
    fn ffi_streaming_encoder_set_footer_metadata_bad_args() {
        let err = super::tgm_streaming_encoder_set_footer_metadata(ptr::null_mut(), ptr::null());
        assert!(matches!(err, super::TgmError::InvalidArg));

        let dir = std::env::temp_dir();
        let path = dir.join("ffi_streaming_footer_metadata_bad.tgm");
        let _ = std::fs::remove_file(&path);
        let c_path = CString::new(path.to_str().unwrap()).unwrap();
        let meta_json = CString::new("{}").unwrap();
        let mut enc: *mut super::TgmStreamingEncoder = ptr::null_mut();
        let err = super::tgm_streaming_encoder_create(
            c_path.as_ptr(),
            meta_json.as_ptr(),
            ptr::null(),
            0,
            &mut enc,
        );
        assert!(matches!(err, super::TgmError::Ok));

        // A JSON array is not a metadata object.
        let not_an_object = CString::new("[1,2,3]").unwrap();
        let err = super::tgm_streaming_encoder_set_footer_metadata(enc, not_an_object.as_ptr());
        assert!(matches!(err, super::TgmError::Metadata));

        let malformed = CString::new("{not json").unwrap();
        let err = super::tgm_streaming_encoder_set_footer_metadata(enc, malformed.as_ptr());
        assert!(matches!(err, super::TgmError::Metadata));

        super::tgm_streaming_encoder_free(enc);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn ffi_streaming_encoder_write_pre_encoded_null_args() {
        let err = super::tgm_streaming_encoder_write_pre_encoded(
            ptr::null_mut(),
            ptr::null(),
            ptr::null(),
            0,
        );
        assert!(matches!(err, super::TgmError::InvalidArg));
    }

    // ── tgm_compute_hash ──

    #[test]
    fn ffi_compute_hash_xxh3() {
        let data = b"hello world";
        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let err = super::tgm_compute_hash(
            data.as_ptr(),
            data.len(),
            ptr::null(), // default = xxh3
            &mut out,
        );
        assert!(matches!(err, super::TgmError::Ok));
        assert!(!out.data.is_null());
        assert!(out.len > 0);

        let hex = unsafe { std::str::from_utf8(slice::from_raw_parts(out.data, out.len)).unwrap() };
        // xxh3 produces a hex string
        assert!(!hex.is_empty());
        assert!(hex.chars().all(|c| c.is_ascii_hexdigit()));

        super::tgm_bytes_free(out);
    }

    #[test]
    fn ffi_compute_hash_explicit_xxh3() {
        let data = b"test data";
        let algo = CString::new("xxh3").unwrap();
        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let err = super::tgm_compute_hash(data.as_ptr(), data.len(), algo.as_ptr(), &mut out);
        assert!(matches!(err, super::TgmError::Ok));
        assert!(out.len > 0);
        super::tgm_bytes_free(out);
    }

    #[test]
    fn ffi_compute_hash_null_data() {
        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let err = super::tgm_compute_hash(ptr::null(), 0, ptr::null(), &mut out);
        assert!(matches!(err, super::TgmError::InvalidArg));
    }

    #[test]
    fn ffi_compute_hash_null_out() {
        let data = b"hello";
        let err = super::tgm_compute_hash(data.as_ptr(), data.len(), ptr::null(), ptr::null_mut());
        assert!(matches!(err, super::TgmError::InvalidArg));
    }

    #[test]
    fn ffi_compute_hash_invalid_algo() {
        let data = b"hello";
        let algo = CString::new("bogus_algo").unwrap();
        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let err = super::tgm_compute_hash(data.as_ptr(), data.len(), algo.as_ptr(), &mut out);
        assert!(matches!(err, super::TgmError::InvalidArg));
    }

    // ── tgm_simple_packing_compute_params ──

    #[test]
    fn ffi_simple_packing_compute_params() {
        let values = [100.0f64, 200.0, 300.0, 400.0];
        let mut ref_val: f64 = 0.0;
        let mut bin_scale: i32 = 0;
        let err = super::tgm_simple_packing_compute_params(
            values.as_ptr(),
            values.len(),
            16,
            0,
            &mut ref_val,
            &mut bin_scale,
        );
        assert!(matches!(err, super::TgmError::Ok));
        // Reference value should be <= min(values)
        assert!(ref_val <= 100.0);
    }

    #[test]
    fn ffi_simple_packing_compute_params_null_args() {
        let mut ref_val: f64 = 0.0;
        let mut bin_scale: i32 = 0;

        // null values
        let err = super::tgm_simple_packing_compute_params(
            ptr::null(),
            0,
            16,
            0,
            &mut ref_val,
            &mut bin_scale,
        );
        assert!(matches!(err, super::TgmError::InvalidArg));

        // null out_reference_value
        let values = [1.0f64];
        let err = super::tgm_simple_packing_compute_params(
            values.as_ptr(),
            values.len(),
            16,
            0,
            ptr::null_mut(),
            &mut bin_scale,
        );
        assert!(matches!(err, super::TgmError::InvalidArg));

        // null out_binary_scale_factor
        let err = super::tgm_simple_packing_compute_params(
            values.as_ptr(),
            values.len(),
            16,
            0,
            &mut ref_val,
            ptr::null_mut(),
        );
        assert!(matches!(err, super::TgmError::InvalidArg));
    }

    // ── tgm_last_error ──

    #[test]
    fn ffi_last_error_after_success() {
        // After a successful encode, last_error should remain from whatever was
        // set before (or NULL). We don't clear on success.
        let values = [1.0f32];
        let _ = ffi_encode_single_f32_tensor(&values, "");
        // No crash, test passes
    }

    #[test]
    fn ffi_last_error_after_failure() {
        // Trigger an error
        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let _ = super::tgm_encode(
            ptr::null(),
            ptr::null(),
            ptr::null(),
            0,
            ptr::null(),
            0,
            &mut out,
        );

        let err_ptr = super::tgm_last_error();
        assert!(!err_ptr.is_null());
        let err_str = unsafe { CStr::from_ptr(err_ptr) }.to_str().unwrap();
        assert!(err_str.contains("null"));
    }

    // ── tgm_error_string ──

    #[test]
    fn ffi_error_string_all_variants() {
        let check = |err: super::TgmError, expected: &str| {
            let ptr = super::tgm_error_string(err as i32);
            assert!(!ptr.is_null());
            let s = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap();
            assert_eq!(s, expected);
        };

        check(super::TgmError::Ok, "ok");
        check(super::TgmError::Framing, "framing error");
        check(super::TgmError::Metadata, "metadata error");
        check(super::TgmError::Encoding, "encoding error");
        check(super::TgmError::Compression, "compression error");
        check(super::TgmError::Object, "object error");
        check(super::TgmError::Io, "I/O error");
        check(super::TgmError::HashMismatch, "hash mismatch");
        check(super::TgmError::InvalidArg, "invalid argument");
        check(super::TgmError::EndOfIter, "end of iteration");
        check(super::TgmError::Remote, "remote error");
        check(super::TgmError::MissingHash, "missing hash");
        check(super::TgmError::Timeout, "async task timed out");
        check(super::TgmError::Cancelled, "async task cancelled");
    }

    #[test]
    fn ffi_error_string_accepts_any_integer() {
        for code in [-1, 14, i32::MIN, i32::MAX] {
            let ptr = super::tgm_error_string(code);
            let s = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap();
            assert_eq!(s, "unknown error", "{code}");
        }
    }

    // ── tgm_bytes_free safety ──

    #[test]
    fn ffi_bytes_free_null_data() {
        let buf = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        super::tgm_bytes_free(buf); // should not crash
    }

    // ── tgm_message_free / tgm_metadata_free / tgm_scan_free null safety ──

    #[test]
    fn ffi_free_null_handles() {
        super::tgm_message_free(ptr::null_mut());
        super::tgm_metadata_free(ptr::null_mut());
        super::tgm_scan_free(ptr::null_mut());
        super::tgm_file_close(ptr::null_mut());
        super::tgm_streaming_encoder_free(ptr::null_mut());
        // Should all be no-ops, no crash
    }

    // ── tgm_encode_pre_encoded ──

    #[test]
    fn ffi_encode_pre_encoded_null_args() {
        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let err = super::tgm_encode_pre_encoded(
            ptr::null(),
            ptr::null(),
            ptr::null(),
            0,
            ptr::null(),
            0,
            &mut out,
        );
        assert!(matches!(err, super::TgmError::InvalidArg));

        let json = CString::new(r#"{"version":3,"descriptors":[]}"#).unwrap();
        let err = super::tgm_encode_pre_encoded(
            json.as_ptr(),
            ptr::null(),
            ptr::null(),
            0,
            ptr::null(),
            0,
            ptr::null_mut(),
        );
        assert!(matches!(err, super::TgmError::InvalidArg));
    }

    #[test]
    fn ffi_encode_pre_encoded_round_trip() {
        // Encode with pre_encoded: for "none" encoding, the raw bytes are the payload
        let values = [5.0f32, 6.0, 7.0];
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();

        let json = format!(
            r#"{{"version":3,"descriptors":[{{"type":"ntensor","ndim":1,"shape":[{len}],"strides":[1],"dtype":"float32","byte_order":"{bo}","encoding":"none","filter":"none","compression":"none"}}]}}"#,
            len = values.len(),
            bo = if cfg!(target_endian = "little") {
                "little"
            } else {
                "big"
            },
        );
        let c_json = CString::new(json).unwrap();
        let data_ptr: *const u8 = data.as_ptr();
        let data_len: usize = data.len();

        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let err = super::tgm_encode_pre_encoded(
            c_json.as_ptr(),
            &data_ptr as *const *const u8,
            &data_len as *const usize,
            1,
            ptr::null(),
            0,
            &mut out,
        );
        assert!(matches!(err, super::TgmError::Ok));

        let encoded = unsafe { slice::from_raw_parts(out.data, out.len) }.to_vec();
        super::tgm_bytes_free(out);

        // Decode
        let mut msg: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_decode(encoded.as_ptr(), encoded.len(), 0, 0, 0, &mut msg);
        assert!(matches!(err, super::TgmError::Ok));

        let mut dl: usize = 0;
        let dp = super::tgm_object_data(msg, 0, &mut dl);
        let decoded_bytes = unsafe { slice::from_raw_parts(dp, dl) };
        let decoded_values: Vec<f32> = decoded_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_ne_bytes(*c))
            .collect();
        assert_eq!(decoded_values, values);

        super::tgm_message_free(msg);
    }

    // ── tgm_buffer_iter_* ──

    #[test]
    fn ffi_buffer_iter_round_trip() {
        let msg1 = ffi_encode_single_f32_tensor(&[1.0f32], "");
        let msg2 = ffi_encode_single_f32_tensor(&[2.0f32], "");
        let mut concat = msg1.clone();
        concat.extend_from_slice(&msg2);

        let mut iter: *mut super::TgmBufferIter = ptr::null_mut();
        let err = super::tgm_buffer_iter_create(concat.as_ptr(), concat.len(), &mut iter);
        assert!(matches!(err, super::TgmError::Ok));
        assert!(!iter.is_null());

        assert_eq!(super::tgm_buffer_iter_count(iter), 2);

        // First message
        let mut out_buf: *const u8 = ptr::null();
        let mut out_len: usize = 0;
        let err = super::tgm_buffer_iter_next(iter, &mut out_buf, &mut out_len);
        assert!(matches!(err, super::TgmError::Ok));
        assert!(!out_buf.is_null());
        assert_eq!(out_len, msg1.len());

        // Second message
        let err = super::tgm_buffer_iter_next(iter, &mut out_buf, &mut out_len);
        assert!(matches!(err, super::TgmError::Ok));
        assert_eq!(out_len, msg2.len());

        // End of iteration
        let err = super::tgm_buffer_iter_next(iter, &mut out_buf, &mut out_len);
        assert!(matches!(err, super::TgmError::EndOfIter));

        super::tgm_buffer_iter_free(iter);
    }

    #[test]
    fn ffi_buffer_iter_null_args() {
        let mut iter: *mut super::TgmBufferIter = ptr::null_mut();
        let err = super::tgm_buffer_iter_create(ptr::null(), 0, &mut iter);
        assert!(matches!(err, super::TgmError::InvalidArg));

        let data = [0u8; 10];
        let err = super::tgm_buffer_iter_create(data.as_ptr(), data.len(), ptr::null_mut());
        assert!(matches!(err, super::TgmError::InvalidArg));

        // next with null iter
        let mut out_buf: *const u8 = ptr::null();
        let mut out_len: usize = 0;
        let err = super::tgm_buffer_iter_next(ptr::null_mut(), &mut out_buf, &mut out_len);
        assert!(matches!(err, super::TgmError::InvalidArg));

        // next with null out_buf
        // We need a valid iter for this, but let's test the easy null cases
        let err = super::tgm_buffer_iter_next(ptr::null_mut(), ptr::null_mut(), &mut out_len);
        assert!(matches!(err, super::TgmError::InvalidArg));

        // count null
        assert_eq!(super::tgm_buffer_iter_count(ptr::null()), 0);

        // free null — no crash
        super::tgm_buffer_iter_free(ptr::null_mut());
    }

    // ── tgm_object_iter_* ──

    #[test]
    fn ffi_object_iter_round_trip() {
        let encoded = ffi_encode_single_f32_tensor(&[10.0f32, 20.0], "");

        let mut iter: *mut super::TgmObjectIter = ptr::null_mut();
        let err = super::tgm_object_iter_create(
            encoded.as_ptr(),
            encoded.len(),
            0, // no native byte order
            0, // verify_hash
            &mut iter,
        );
        assert!(matches!(err, super::TgmError::Ok));
        assert!(!iter.is_null());

        // Get the single object
        let mut msg: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_object_iter_next(iter, &mut msg);
        assert!(matches!(err, super::TgmError::Ok));
        assert!(!msg.is_null());

        assert_eq!(super::tgm_message_num_objects(msg), 1);
        assert_eq!(super::tgm_message_version(msg), 3);

        let mut data_len: usize = 0;
        let dp = super::tgm_object_data(msg, 0, &mut data_len);
        assert!(!dp.is_null());
        assert_eq!(data_len, 8); // 2 × f32

        super::tgm_message_free(msg);

        // Iteration should be exhausted
        let mut msg2: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_object_iter_next(iter, &mut msg2);
        assert!(matches!(err, super::TgmError::EndOfIter));

        super::tgm_object_iter_free(iter);
    }

    #[test]
    fn ffi_object_iter_null_args() {
        let mut iter: *mut super::TgmObjectIter = ptr::null_mut();
        let err = super::tgm_object_iter_create(ptr::null(), 0, 0, 0, &mut iter);
        assert!(matches!(err, super::TgmError::InvalidArg));

        let data = [0u8; 10];
        let err = super::tgm_object_iter_create(data.as_ptr(), data.len(), 0, 0, ptr::null_mut());
        assert!(matches!(err, super::TgmError::InvalidArg));

        // next null iter
        let mut msg: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_object_iter_next(ptr::null_mut(), &mut msg);
        assert!(matches!(err, super::TgmError::InvalidArg));

        // next null out
        let err = super::tgm_object_iter_next(ptr::null_mut(), ptr::null_mut());
        assert!(matches!(err, super::TgmError::InvalidArg));

        // free null — no crash
        super::tgm_object_iter_free(ptr::null_mut());
    }

    // ── tgm_file_iter_* ──

    #[test]
    fn ffi_file_iter_round_trip() {
        let dir = std::env::temp_dir();
        let path = dir.join("ffi_file_iter_test.tgm");
        let _ = std::fs::remove_file(&path);

        let c_path = CString::new(path.to_str().unwrap()).unwrap();

        // Create file with 2 messages
        let mut file: *mut super::TgmFile = ptr::null_mut();
        let err = super::tgm_file_create(c_path.as_ptr(), &mut file);
        assert!(matches!(err, super::TgmError::Ok));

        let msg1 = ffi_encode_single_f32_tensor(&[1.0f32], "");
        let msg2 = ffi_encode_single_f32_tensor(&[2.0f32], "");
        let err = super::tgm_file_append_raw(file, msg1.as_ptr(), msg1.len());
        assert!(matches!(err, super::TgmError::Ok));
        let err = super::tgm_file_append_raw(file, msg2.as_ptr(), msg2.len());
        assert!(matches!(err, super::TgmError::Ok));

        // Create iterator
        let mut iter: *mut super::TgmFileIter = ptr::null_mut();
        let err = super::tgm_file_iter_create(file, &mut iter);
        assert!(matches!(err, super::TgmError::Ok));
        assert!(!iter.is_null());

        // First message
        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let err = super::tgm_file_iter_next(iter, &mut out);
        assert!(matches!(err, super::TgmError::Ok));
        assert!(!out.data.is_null());
        assert_eq!(out.len, msg1.len());
        super::tgm_bytes_free(out);

        // Second message
        let mut out2 = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let err = super::tgm_file_iter_next(iter, &mut out2);
        assert!(matches!(err, super::TgmError::Ok));
        super::tgm_bytes_free(out2);

        // End
        let mut out3 = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let err = super::tgm_file_iter_next(iter, &mut out3);
        assert!(matches!(err, super::TgmError::EndOfIter));

        super::tgm_file_iter_free(iter);
        super::tgm_file_close(file);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn ffi_file_iter_null_args() {
        let mut iter: *mut super::TgmFileIter = ptr::null_mut();
        let err = super::tgm_file_iter_create(ptr::null_mut(), &mut iter);
        assert!(matches!(err, super::TgmError::InvalidArg));

        let err = super::tgm_file_iter_create(ptr::null_mut(), ptr::null_mut());
        assert!(matches!(err, super::TgmError::InvalidArg));

        // next null
        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let err = super::tgm_file_iter_next(ptr::null_mut(), &mut out);
        assert!(matches!(err, super::TgmError::InvalidArg));

        let err = super::tgm_file_iter_next(ptr::null_mut(), ptr::null_mut());
        assert!(matches!(err, super::TgmError::InvalidArg));

        // free null — no crash
        super::tgm_file_iter_free(ptr::null_mut());
    }

    // ── tgm_encode zero objects (metadata-only message) ──

    #[test]
    fn ffi_encode_decode_zero_objects() {
        let json = CString::new(r#"{"version":3,"descriptors":[],"source":"empty"}"#).unwrap();
        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let err = super::tgm_encode(
            json.as_ptr(),
            ptr::null(),
            ptr::null(),
            0,
            ptr::null(),
            0,
            &mut out,
        );
        assert!(matches!(err, super::TgmError::Ok));

        let encoded = unsafe { slice::from_raw_parts(out.data, out.len) }.to_vec();
        super::tgm_bytes_free(out);

        let mut msg: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_decode(encoded.as_ptr(), encoded.len(), 0, 0, 0, &mut msg);
        assert!(matches!(err, super::TgmError::Ok));

        assert_eq!(super::tgm_message_version(msg), 3);
        assert_eq!(super::tgm_message_num_objects(msg), 0);

        super::tgm_message_free(msg);
    }

    // ── tgm_streaming_encoder with hash ──

    /// End-to-end: streaming-encode a hashed message, read the file
    /// back as bytes, decode via the buffer-based `tgm_decode`, and
    /// confirm the inline-hash slot is surfaced through the
    /// `tgm_payload_has_hash` / `tgm_object_hash_*` accessors.
    ///
    /// As of pass 5 the file-based decode path
    /// (`tgm_file_decode_message`) also surfaces inline hashes
    /// via a re-read of the raw message bytes — see
    /// `ffi_file_decode_surfaces_inline_hash`.
    #[test]
    fn ffi_streaming_encoder_with_hash() {
        let dir = std::env::temp_dir();
        let path = dir.join("ffi_streaming_hash.tgm");
        let _ = std::fs::remove_file(&path);

        let c_path = CString::new(path.to_str().unwrap()).unwrap();
        let meta_json = CString::new(r#"{"version":3}"#).unwrap();
        let hash_algo = CString::new("xxh3").unwrap();

        let mut enc: *mut super::TgmStreamingEncoder = ptr::null_mut();
        let err = super::tgm_streaming_encoder_create(
            c_path.as_ptr(),
            meta_json.as_ptr(),
            hash_algo.as_ptr(),
            0,
            &mut enc,
        );
        assert!(matches!(err, super::TgmError::Ok));

        let values = [1.0f32, 2.0];
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let desc_json = CString::new(format!(
            r#"{{"type":"ntensor","ndim":1,"shape":[{len}],"strides":[1],"dtype":"float32","byte_order":"{bo}","encoding":"none","filter":"none","compression":"none"}}"#,
            len = values.len(),
            bo = if cfg!(target_endian = "little") { "little" } else { "big" },
        )).unwrap();

        let err =
            super::tgm_streaming_encoder_write(enc, desc_json.as_ptr(), data.as_ptr(), data.len());
        assert!(matches!(err, super::TgmError::Ok));

        let err = super::tgm_streaming_encoder_finish(enc);
        assert!(matches!(err, super::TgmError::Ok));
        super::tgm_streaming_encoder_free(enc);

        // Read back via the buffer-based decode path so inline
        // hashes are extracted.
        let bytes = std::fs::read(&path).expect("read file");
        let mut msg: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_decode(bytes.as_ptr(), bytes.len(), 0, 0, 0, &mut msg);
        assert!(matches!(err, super::TgmError::Ok));

        assert_eq!(super::tgm_payload_has_hash(msg, 0), 1);
        let ht = unsafe { CStr::from_ptr(super::tgm_object_hash_type(msg, 0)) }
            .to_str()
            .unwrap();
        assert_eq!(ht, "xxh3");
        let hv = unsafe { CStr::from_ptr(super::tgm_object_hash_value(msg, 0)) }
            .to_str()
            .unwrap();
        assert_eq!(hv.len(), 16, "xxh3 digest is 16 hex chars");

        super::tgm_message_free(msg);
        let _ = std::fs::remove_file(&path);
    }

    /// Pass-5 cross-language parity: the file-based decode path
    /// (`tgm_file_decode_message`) surfaces the same inline hash
    /// as the buffer-based path (`tgm_decode`) for the same
    /// underlying bytes.  Pins the symmetry added by the
    /// `read_message` + `data_object_inline_hashes` two-step
    /// inside the FFI file decoder.
    #[test]
    fn ffi_file_decode_surfaces_inline_hash() {
        // Encode a hashed message into a temp file via the streaming
        // encoder, then open it with tgm_file_open + decode via
        // tgm_file_decode_message and confirm the hash accessors
        // report the same digest that tgm_decode surfaces.
        let dir = std::env::temp_dir();
        let path = dir.join("ffi_file_hash.tgm");
        let _ = std::fs::remove_file(&path);

        let c_path = CString::new(path.to_str().unwrap()).unwrap();
        let meta_json = CString::new(r#"{"version":3}"#).unwrap();
        let hash_algo = CString::new("xxh3").unwrap();
        let mut enc: *mut super::TgmStreamingEncoder = ptr::null_mut();
        assert!(matches!(
            super::tgm_streaming_encoder_create(
                c_path.as_ptr(),
                meta_json.as_ptr(),
                hash_algo.as_ptr(),
                0,
                &mut enc,
            ),
            super::TgmError::Ok
        ));
        let values = [1.0f32, 2.0, 3.0];
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let desc_json = CString::new(format!(
            r#"{{"type":"ntensor","ndim":1,"shape":[{}],"strides":[1],"dtype":"float32","byte_order":"{}","encoding":"none","filter":"none","compression":"none"}}"#,
            values.len(),
            if cfg!(target_endian = "little") { "little" } else { "big" },
        )).unwrap();
        assert!(matches!(
            super::tgm_streaming_encoder_write(enc, desc_json.as_ptr(), data.as_ptr(), data.len(),),
            super::TgmError::Ok
        ));
        assert!(matches!(
            super::tgm_streaming_encoder_finish(enc),
            super::TgmError::Ok
        ));
        super::tgm_streaming_encoder_free(enc);

        // File path: tgm_file_open + tgm_file_decode_message.
        let mut file: *mut super::TgmFile = ptr::null_mut();
        assert!(matches!(
            super::tgm_file_open(c_path.as_ptr(), &mut file),
            super::TgmError::Ok
        ));
        let mut file_msg: *mut super::TgmMessage = ptr::null_mut();
        assert!(matches!(
            super::tgm_file_decode_message(file, 0, 0, 0, 0, &mut file_msg),
            super::TgmError::Ok
        ));
        let file_has = super::tgm_payload_has_hash(file_msg, 0);
        let file_hv_ptr = super::tgm_object_hash_value(file_msg, 0);
        assert_eq!(file_has, 1);
        assert!(!file_hv_ptr.is_null());
        let file_hv = unsafe { CStr::from_ptr(file_hv_ptr) }
            .to_str()
            .unwrap()
            .to_string();

        // Buffer path: same file, read into memory, tgm_decode.
        let bytes = std::fs::read(&path).unwrap();
        let mut buf_msg: *mut super::TgmMessage = ptr::null_mut();
        assert!(matches!(
            super::tgm_decode(bytes.as_ptr(), bytes.len(), 0, 0, 0, &mut buf_msg),
            super::TgmError::Ok
        ));
        let buf_hv_ptr = super::tgm_object_hash_value(buf_msg, 0);
        let buf_hv = unsafe { CStr::from_ptr(buf_hv_ptr) }
            .to_str()
            .unwrap()
            .to_string();

        assert_eq!(
            file_hv, buf_hv,
            "file-path and buffer-path hash values must agree"
        );
        assert_eq!(file_hv.len(), 16, "xxh3 digest is 16 hex chars");

        super::tgm_message_free(file_msg);
        super::tgm_message_free(buf_msg);
        super::tgm_file_close(file);
        let _ = std::fs::remove_file(&path);
    }

    // ── tgm_streaming_encoder_create with invalid hash algo ──

    #[test]
    fn ffi_streaming_encoder_invalid_hash_algo() {
        let dir = std::env::temp_dir();
        let path = dir.join("ffi_streaming_bad_hash.tgm");
        let c_path = CString::new(path.to_str().unwrap()).unwrap();
        let meta_json = CString::new(r#"{"version":3}"#).unwrap();
        let bad_algo = CString::new("bogus_hash").unwrap();

        let mut enc: *mut super::TgmStreamingEncoder = ptr::null_mut();
        let err = super::tgm_streaming_encoder_create(
            c_path.as_ptr(),
            meta_json.as_ptr(),
            bad_algo.as_ptr(),
            0,
            &mut enc,
        );
        assert!(matches!(err, super::TgmError::InvalidArg));
        let _ = std::fs::remove_file(&path);
    }

    // ── tgm_streaming_encoder_create with invalid metadata JSON ──

    #[test]
    fn ffi_streaming_encoder_invalid_metadata() {
        let dir = std::env::temp_dir();
        let path = dir.join("ffi_streaming_bad_meta.tgm");
        let c_path = CString::new(path.to_str().unwrap()).unwrap();
        let bad_meta = CString::new("not json").unwrap();

        let mut enc: *mut super::TgmStreamingEncoder = ptr::null_mut();
        let err = super::tgm_streaming_encoder_create(
            c_path.as_ptr(),
            bad_meta.as_ptr(),
            ptr::null(),
            0,
            &mut enc,
        );
        assert!(matches!(err, super::TgmError::Metadata));
        let _ = std::fs::remove_file(&path);
    }

    // ── Multiple objects encode/decode ──

    #[test]
    fn ffi_encode_decode_multiple_objects() {
        let vals1 = [1.0f32, 2.0];
        let vals2 = [10.0f32, 20.0, 30.0];
        let bo = if cfg!(target_endian = "little") {
            "little"
        } else {
            "big"
        };

        let json = format!(
            r#"{{"version":3,"descriptors":[{{"type":"ntensor","ndim":1,"shape":[{len1}],"strides":[1],"dtype":"float32","byte_order":"{bo}","encoding":"none","filter":"none","compression":"none"}},{{"type":"ntensor","ndim":1,"shape":[{len2}],"strides":[1],"dtype":"float32","byte_order":"{bo}","encoding":"none","filter":"none","compression":"none"}}]}}"#,
            len1 = vals1.len(),
            len2 = vals2.len(),
            bo = bo,
        );

        let data1: Vec<u8> = vals1.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let data2: Vec<u8> = vals2.iter().flat_map(|v| v.to_ne_bytes()).collect();

        let c_json = CString::new(json).unwrap();
        let data_ptrs: [*const u8; 2] = [data1.as_ptr(), data2.as_ptr()];
        let data_lens: [usize; 2] = [data1.len(), data2.len()];

        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let err = super::tgm_encode(
            c_json.as_ptr(),
            data_ptrs.as_ptr(),
            data_lens.as_ptr(),
            2,
            ptr::null(),
            0,
            &mut out,
        );
        assert!(matches!(err, super::TgmError::Ok));

        let encoded = unsafe { slice::from_raw_parts(out.data, out.len) }.to_vec();
        super::tgm_bytes_free(out);

        // Decode all
        let mut msg: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_decode(encoded.as_ptr(), encoded.len(), 0, 0, 0, &mut msg);
        assert!(matches!(err, super::TgmError::Ok));
        assert_eq!(super::tgm_message_num_objects(msg), 2);

        // Object 0
        let mut dl: usize = 0;
        let dp = super::tgm_object_data(msg, 0, &mut dl);
        let decoded0: Vec<f32> = unsafe { slice::from_raw_parts(dp, dl) }
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_ne_bytes(*c))
            .collect();
        assert_eq!(decoded0, vals1);

        // Object 1
        let dp1 = super::tgm_object_data(msg, 1, &mut dl);
        let decoded1: Vec<f32> = unsafe { slice::from_raw_parts(dp1, dl) }
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_ne_bytes(*c))
            .collect();
        assert_eq!(decoded1, vals2);

        // Shape check
        let shape0 = super::tgm_object_shape(msg, 0);
        assert_eq!(unsafe { *shape0 }, vals1.len() as u64);
        let shape1 = super::tgm_object_shape(msg, 1);
        assert_eq!(unsafe { *shape1 }, vals2.len() as u64);

        super::tgm_message_free(msg);
    }

    // ── tgm_encode with base metadata ──

    #[test]
    fn ffi_encode_decode_with_base_metadata() {
        let bo = if cfg!(target_endian = "little") {
            "little"
        } else {
            "big"
        };
        let json = format!(
            r#"{{"version":3,"base":[{{"param":"2t","level":"surface"}}],"descriptors":[{{"type":"ntensor","ndim":1,"shape":[2],"strides":[1],"dtype":"float32","byte_order":"{bo}","encoding":"none","filter":"none","compression":"none"}}]}}"#,
            bo = bo,
        );

        let data: Vec<u8> = [1.0f32, 2.0].iter().flat_map(|v| v.to_ne_bytes()).collect();
        let c_json = CString::new(json).unwrap();
        let data_ptr: *const u8 = data.as_ptr();
        let data_len: usize = data.len();

        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let err = super::tgm_encode(
            c_json.as_ptr(),
            &data_ptr as *const *const u8,
            &data_len as *const usize,
            1,
            ptr::null(),
            0,
            &mut out,
        );
        assert!(matches!(err, super::TgmError::Ok));

        let encoded = unsafe { slice::from_raw_parts(out.data, out.len) }.to_vec();
        super::tgm_bytes_free(out);

        // Decode metadata and check base keys
        let mut meta: *mut super::TgmMetadata = ptr::null_mut();
        let err = super::tgm_decode_metadata(encoded.as_ptr(), encoded.len(), &mut meta);
        assert!(matches!(err, super::TgmError::Ok));

        let key = CString::new("param").unwrap();
        let val_ptr = super::tgm_metadata_get_string(meta, key.as_ptr());
        assert!(!val_ptr.is_null());
        let val_str = unsafe { CStr::from_ptr(val_ptr) }.to_str().unwrap();
        assert_eq!(val_str, "2t");

        let key2 = CString::new("level").unwrap();
        let val_ptr2 = super::tgm_metadata_get_string(meta, key2.as_ptr());
        assert!(!val_ptr2.is_null());
        let val_str2 = unsafe { CStr::from_ptr(val_ptr2) }.to_str().unwrap();
        assert_eq!(val_str2, "surface");

        super::tgm_metadata_free(meta);
    }

    // ── tgm_compute_hash deterministic ──

    #[test]
    fn ffi_compute_hash_deterministic() {
        let data = b"deterministic hash test";
        let mut out1 = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let mut out2 = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };

        let err = super::tgm_compute_hash(data.as_ptr(), data.len(), ptr::null(), &mut out1);
        assert!(matches!(err, super::TgmError::Ok));

        let err = super::tgm_compute_hash(data.as_ptr(), data.len(), ptr::null(), &mut out2);
        assert!(matches!(err, super::TgmError::Ok));

        let hex1 = unsafe { slice::from_raw_parts(out1.data, out1.len) };
        let hex2 = unsafe { slice::from_raw_parts(out2.data, out2.len) };
        assert_eq!(hex1, hex2);

        super::tgm_bytes_free(out1);
        super::tgm_bytes_free(out2);
    }

    // ── tgm_streaming_encoder_write_pre_encoded round-trip ──

    #[test]
    fn ffi_streaming_encoder_write_pre_encoded_round_trip() {
        let dir = std::env::temp_dir();
        let path = dir.join("ffi_streaming_pre_encoded.tgm");
        let _ = std::fs::remove_file(&path);

        let c_path = CString::new(path.to_str().unwrap()).unwrap();
        let meta_json = CString::new(r#"{"version":3}"#).unwrap();

        let mut enc: *mut super::TgmStreamingEncoder = ptr::null_mut();
        let err = super::tgm_streaming_encoder_create(
            c_path.as_ptr(),
            meta_json.as_ptr(),
            ptr::null(),
            0,
            &mut enc,
        );
        assert!(matches!(err, super::TgmError::Ok));

        let values = [7.0f32, 8.0];
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let desc_json = CString::new(format!(
            r#"{{"type":"ntensor","ndim":1,"shape":[{len}],"strides":[1],"dtype":"float32","byte_order":"{bo}","encoding":"none","filter":"none","compression":"none"}}"#,
            len = values.len(),
            bo = if cfg!(target_endian = "little") { "little" } else { "big" },
        )).unwrap();

        let err = super::tgm_streaming_encoder_write_pre_encoded(
            enc,
            desc_json.as_ptr(),
            data.as_ptr(),
            data.len(),
        );
        assert!(matches!(err, super::TgmError::Ok));

        let err = super::tgm_streaming_encoder_finish(enc);
        assert!(matches!(err, super::TgmError::Ok));
        super::tgm_streaming_encoder_free(enc);

        // Read back and verify
        let mut file: *mut super::TgmFile = ptr::null_mut();
        let err = super::tgm_file_open(c_path.as_ptr(), &mut file);
        assert!(matches!(err, super::TgmError::Ok));

        let mut msg: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_file_decode_message(file, 0, 0, 0, 0, &mut msg);
        assert!(matches!(err, super::TgmError::Ok));

        let mut dl: usize = 0;
        let dp = super::tgm_object_data(msg, 0, &mut dl);
        let decoded: Vec<f32> = unsafe { slice::from_raw_parts(dp, dl) }
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_ne_bytes(*c))
            .collect();
        assert_eq!(decoded, values);

        super::tgm_message_free(msg);
        super::tgm_file_close(file);
        let _ = std::fs::remove_file(&path);
    }

    // ── tgm_encode with invalid hash algo ──

    #[test]
    fn ffi_encode_invalid_hash_algo() {
        let json = CString::new(r#"{"version":3,"descriptors":[]}"#).unwrap();
        let bad_algo = CString::new("bogus").unwrap();
        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };

        let err = super::tgm_encode(
            json.as_ptr(),
            ptr::null(),
            ptr::null(),
            0,
            bad_algo.as_ptr(),
            0,
            &mut out,
        );
        assert!(matches!(err, super::TgmError::InvalidArg));
    }

    // ── tgm_scan_entry OOB returns sentinel and sets error ──

    #[test]
    fn ffi_scan_entry_oob_returns_sentinel() {
        let encoded = ffi_encode_single_f32_tensor(&[1.0f32], "");

        let mut result: *mut super::TgmScanResult = ptr::null_mut();
        let err = super::tgm_scan(encoded.as_ptr(), encoded.len(), &mut result);
        assert!(matches!(err, super::TgmError::Ok));

        assert_eq!(super::tgm_scan_count(result), 1);

        // Valid index works
        let good = super::tgm_scan_entry(result, 0);
        assert_eq!(good.offset, 0);
        assert!(good.length > 0);

        // OOB index returns sentinel
        let bad = super::tgm_scan_entry(result, 1);
        assert_eq!(bad.offset, usize::MAX);
        assert_eq!(bad.length, 0);

        // Error message is set
        let err_ptr = super::tgm_last_error();
        assert!(!err_ptr.is_null());
        let err_str = unsafe { CStr::from_ptr(err_ptr) }.to_str().unwrap();
        assert!(
            err_str.contains("out of range"),
            "expected OOB error, got: {err_str}"
        );

        super::tgm_scan_free(result);
    }

    // ── collect_data_slices null ptr + len=0 safety ──

    #[test]
    fn ffi_encode_zero_length_null_data_accepted() {
        // Encode with a zero-element tensor where the data pointer could be null
        // but length is 0 — should succeed without UB.
        let json = CString::new(
            r#"{"version":3,"descriptors":[{"type":"ntensor","ndim":1,"shape":[0],"strides":[1],"dtype":"float32","byte_order":"little","encoding":"none","filter":"none","compression":"none"}]}"#,
        )
        .unwrap();
        let data_ptrs: [*const u8; 1] = [ptr::null()];
        let data_lens: [usize; 1] = [0];
        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };

        let err = super::tgm_encode(
            json.as_ptr(),
            data_ptrs.as_ptr(),
            data_lens.as_ptr(),
            1,
            ptr::null(), // no hash
            0,           // threads
            &mut out,
        );
        assert!(
            matches!(err, super::TgmError::Ok),
            "encoding zero-length data with null pointer should succeed"
        );
        if !out.data.is_null() {
            super::tgm_bytes_free(out);
        }
    }

    // ═══ Coverage-closer tests ═════════════════════════════════════════

    // ── tgm_validate (previously zero tests) ───────────────────────────

    #[test]
    fn ffi_validate_null_out() {
        let err = super::tgm_validate(ptr::null(), 0, ptr::null(), 0, ptr::null_mut());
        assert!(matches!(err, super::TgmError::InvalidArg));
    }

    #[test]
    fn ffi_validate_null_buf_with_nonzero_len() {
        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let err = super::tgm_validate(ptr::null(), 42, ptr::null(), 0, &mut out);
        assert!(matches!(err, super::TgmError::InvalidArg));
    }

    #[test]
    fn ffi_validate_empty_buffer_ok() {
        // buf=null, len=0 → valid empty-buffer validation
        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let err = super::tgm_validate(ptr::null(), 0, ptr::null(), 0, &mut out);
        assert!(matches!(err, super::TgmError::Ok));
        assert!(!out.data.is_null());
        assert!(out.len > 0);
        super::tgm_bytes_free(out);
    }

    #[test]
    fn ffi_validate_valid_message_all_levels() {
        let encoded = ffi_encode_single_f32_tensor(&[1.0f32, 2.0, 3.0, 4.0], "");
        for level_str in &["quick", "checksum", "default", "full"] {
            let level = CString::new(*level_str).unwrap();
            let mut out = super::TgmBytes {
                data: ptr::null_mut(),
                len: 0,
            };
            let err =
                super::tgm_validate(encoded.as_ptr(), encoded.len(), level.as_ptr(), 0, &mut out);
            assert!(matches!(err, super::TgmError::Ok), "level {level_str}");
            super::tgm_bytes_free(out);
        }
    }

    #[test]
    fn ffi_validate_canonical_flag() {
        let encoded = ffi_encode_single_f32_tensor(&[1.0f32], "");
        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let err = super::tgm_validate(
            encoded.as_ptr(),
            encoded.len(),
            ptr::null(),
            1, // check_canonical
            &mut out,
        );
        assert!(matches!(err, super::TgmError::Ok));
        super::tgm_bytes_free(out);
    }

    #[test]
    fn ffi_validate_invalid_level_string() {
        let encoded = ffi_encode_single_f32_tensor(&[1.0f32], "");
        let bogus = CString::new("bogus-level-name").unwrap();
        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let err = super::tgm_validate(encoded.as_ptr(), encoded.len(), bogus.as_ptr(), 0, &mut out);
        assert!(matches!(err, super::TgmError::InvalidArg));
    }

    #[test]
    fn ffi_validate_garbage_reports_issues() {
        let garbage = [0xDEu8; 100];
        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let err = super::tgm_validate(garbage.as_ptr(), garbage.len(), ptr::null(), 0, &mut out);
        assert!(matches!(err, super::TgmError::Ok));
        let json = unsafe { slice::from_raw_parts(out.data, out.len) };
        let s = std::str::from_utf8(json).unwrap();
        assert!(s.contains("issues"));
        super::tgm_bytes_free(out);
    }

    // ── tgm_validate_file (previously zero tests) ──────────────────────

    #[test]
    fn ffi_validate_file_null_args() {
        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let err = super::tgm_validate_file(ptr::null(), ptr::null(), 0, &mut out);
        assert!(matches!(err, super::TgmError::InvalidArg));
        let path = CString::new("/tmp/x.tgm").unwrap();
        let err = super::tgm_validate_file(path.as_ptr(), ptr::null(), 0, ptr::null_mut());
        assert!(matches!(err, super::TgmError::InvalidArg));
    }

    #[test]
    fn ffi_validate_file_nonexistent() {
        let path = CString::new("/nonexistent/path/to/missing-file.tgm").unwrap();
        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let err = super::tgm_validate_file(path.as_ptr(), ptr::null(), 0, &mut out);
        assert!(matches!(err, super::TgmError::Io));
    }

    #[test]
    fn ffi_validate_file_valid_round_trip() {
        use std::io::Write;
        let encoded = ffi_encode_single_f32_tensor(&[1.0f32, 2.0, 3.0], "");
        let tmp = std::env::temp_dir().join(format!(
            "tensogram-ffi-validate-file-{}.tgm",
            std::process::id(),
        ));
        std::fs::File::create(&tmp)
            .unwrap()
            .write_all(&encoded)
            .unwrap();
        let path = CString::new(tmp.to_str().unwrap()).unwrap();
        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let err = super::tgm_validate_file(path.as_ptr(), ptr::null(), 0, &mut out);
        assert!(matches!(err, super::TgmError::Ok));
        super::tgm_bytes_free(out);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn ffi_validate_file_invalid_level() {
        let path = CString::new("/tmp/dummy.tgm").unwrap();
        let level = CString::new("bogus").unwrap();
        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let err = super::tgm_validate_file(path.as_ptr(), level.as_ptr(), 0, &mut out);
        assert!(matches!(err, super::TgmError::InvalidArg));
    }

    // ── Inline-hash integrity via tgm_validate on tampered payload ──

    /// Flipping a byte inside the payload region of a hashed
    /// message must surface a hash mismatch through
    /// `tgm_validate` at the `integrity` / `checksum` level (the
    /// v3 integrity channel — see `plans/WIRE_FORMAT.md` §11).
    ///
    /// Validation finds this without decoding.  A decode with
    /// `verify_hash != 0` checks the same frame hashes and fails with
    /// `TGM_ERROR_HASH_MISMATCH`, or `TGM_ERROR_MISSING_HASH` when a frame
    /// records none.
    #[test]
    fn ffi_validate_detects_tampered_payload() {
        let values = vec![1.0f32; 256];
        let encoded = ffi_encode_with_hash(&values);
        let mut tampered = encoded.clone();
        // Tamper ~75% into the message so we're in the payload
        // region, not the frame header / CBOR descriptor.
        let pos = (tampered.len() * 75) / 100;
        tampered[pos] ^= 0xFF;
        tampered[pos + 1] ^= 0xFF;

        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let level = CString::new("checksum").unwrap();
        let err = super::tgm_validate(
            tampered.as_ptr(),
            tampered.len(),
            level.as_ptr(),
            /* pretty */ 0,
            &mut out,
        );
        // Validation itself runs fine; the report JSON flags the
        // mismatch.  `tgm_validate` returns Ok on any parseable
        // message and communicates findings via the JSON report.
        assert!(matches!(err, super::TgmError::Ok));
        assert!(!out.data.is_null());
        let json_bytes = unsafe { slice::from_raw_parts(out.data, out.len) };
        let json = std::str::from_utf8(json_bytes).unwrap();
        assert!(
            json.contains("HashMismatch") || json.contains("hash mismatch"),
            "expected HashMismatch in validate report, got: {json}"
        );
        super::tgm_bytes_free(out);
    }

    // ── tgm_object_data with null out_len pointer ─────────────────────

    #[test]
    fn ffi_object_data_null_out_len_no_crash() {
        let encoded = ffi_encode_single_f32_tensor(&[1.0f32], "");
        let mut msg: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_decode(
            encoded.as_ptr(),
            encoded.len(),
            /* native_byte_order */ 0,
            /* threads */ 0,
            0, // verify_hash
            &mut msg,
        );
        assert!(matches!(err, super::TgmError::Ok));
        // Calling with null out_len must not crash
        let data = super::tgm_object_data(msg, 0, ptr::null_mut());
        assert!(!data.is_null());
        super::tgm_message_free(msg);
    }

    // ── tgm_decode_range on a compression that lacks a block index ────

    #[test]
    fn ffi_decode_range_on_compressed_without_offsets() {
        // Encode with zstd compression which doesn't support range decode
        // without block offsets.
        let json = CString::new(
            r#"{"version":3,"descriptors":[{"type":"ntensor","ndim":1,"shape":[100],"strides":[1],"dtype":"float32","byte_order":"little","encoding":"none","filter":"none","compression":"zstd"}]}"#,
        )
        .unwrap();
        let data: Vec<u8> = vec![0u8; 400];
        let data_ptr: *const u8 = data.as_ptr();
        let data_len = data.len();
        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let err = super::tgm_encode(
            json.as_ptr(),
            &data_ptr as *const *const u8,
            &data_len as *const usize,
            1,
            ptr::null(),
            /* threads */ 0,
            &mut out,
        );
        assert!(matches!(err, super::TgmError::Ok));
        let encoded = unsafe { slice::from_raw_parts(out.data, out.len) }.to_vec();
        super::tgm_bytes_free(out);

        // Attempt to range-decode: should fail because zstd has no block index.
        let range_offset: u64 = 10;
        let range_count: u64 = 20;
        let mut out_buf = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let mut out_count: usize = 0;
        let err = super::tgm_decode_range(
            encoded.as_ptr(),
            encoded.len(),
            0,
            &range_offset as *const u64,
            &range_count as *const u64,
            1,
            /* native_byte_order */ 0,
            /* threads */ 0,
            /* join */ 1,
            &mut out_buf,
            &mut out_count,
        );
        assert!(!matches!(err, super::TgmError::Ok));
    }

    // ── tgm_simple_packing_compute_params edge cases ──

    #[test]
    fn ffi_simple_packing_null_values() {
        let mut ref_val: f64 = 0.0;
        let mut bsf: i32 = 0;
        let err =
            super::tgm_simple_packing_compute_params(ptr::null(), 0, 16, 0, &mut ref_val, &mut bsf);
        assert!(matches!(err, super::TgmError::InvalidArg));
    }

    #[test]
    fn ffi_simple_packing_null_out_ref() {
        let values: [f64; 3] = [1.0, 2.0, 3.0];
        let mut bsf: i32 = 0;
        let err = super::tgm_simple_packing_compute_params(
            values.as_ptr(),
            3,
            16,
            0,
            ptr::null_mut(),
            &mut bsf,
        );
        assert!(matches!(err, super::TgmError::InvalidArg));
    }

    #[test]
    fn ffi_simple_packing_null_out_bsf() {
        let values: [f64; 3] = [1.0, 2.0, 3.0];
        let mut ref_val: f64 = 0.0;
        let err = super::tgm_simple_packing_compute_params(
            values.as_ptr(),
            3,
            16,
            0,
            &mut ref_val,
            ptr::null_mut(),
        );
        assert!(matches!(err, super::TgmError::InvalidArg));
    }

    // ── _with_options FFI coverage ─────────────────────────────────────

    /// `tgm_encode_with_options(NULL mask_options)` behaves identically
    /// to `tgm_encode` — exercises the mask-options NULL-pointer path.
    #[test]
    fn ffi_encode_with_options_null_mask_ptr() {
        let values = [1.0f32, 2.0, 3.0, 4.0];
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let json = format!(
            r#"{{"version":3,"descriptors":[{{"type":"ntensor","ndim":1,"shape":[{}],"strides":[1],"dtype":"float32","byte_order":"{}","encoding":"none","filter":"none","compression":"none"}}]}}"#,
            values.len(),
            if cfg!(target_endian = "little") {
                "little"
            } else {
                "big"
            },
        );
        let c_json = CString::new(json).unwrap();
        let hash_algo = CString::new("xxh3").unwrap();
        let data_ptr: *const u8 = data.as_ptr();
        let data_len: usize = data.len();

        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let err = super::tgm_encode_with_options(
            c_json.as_ptr(),
            &data_ptr as *const *const u8,
            &data_len as *const usize,
            1,
            hash_algo.as_ptr(),
            0,           // threads
            ptr::null(), // mask_options = NULL → defaults
            &mut out,
        );
        assert!(matches!(err, super::TgmError::Ok));
        assert!(!out.data.is_null() && out.len > 0);
        super::tgm_bytes_free(out);
    }

    /// `tgm_decode_with_options(NULL mask_options)` behaves identically
    /// to `tgm_decode` — exercises the NULL-pointer branch of
    /// `apply_decode_mask_options`.
    #[test]
    fn ffi_decode_with_options_null_mask_ptr() {
        let values = [1.0f32, 2.0];
        let encoded = ffi_encode_single_f32_tensor(&values, "");

        let mut msg: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_decode_with_options(
            encoded.as_ptr(),
            encoded.len(),
            0,
            0,
            0,           // verify_hash
            ptr::null(), // mask_options = NULL → default restore_non_finite=true
            &mut msg,
        );
        assert!(matches!(err, super::TgmError::Ok));
        assert!(!msg.is_null());
        super::tgm_message_free(msg);
    }

    /// Non-NULL `TgmDecodeMaskOptions` with `restore_non_finite = false`
    /// threads through to `DecodeOptions` — pins the
    /// `apply_decode_mask_options` mutation path.
    #[test]
    fn ffi_decode_with_options_explicit_restore_false() {
        let values = [1.0f32, 2.0];
        let encoded = ffi_encode_single_f32_tensor(&values, "");

        let mask_opts = super::TgmDecodeMaskOptions {
            restore_non_finite: false,
        };
        let mut msg: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_decode_with_options(
            encoded.as_ptr(),
            encoded.len(),
            0,
            0,
            0, // verify_hash
            &mask_opts,
            &mut msg,
        );
        assert!(matches!(err, super::TgmError::Ok));
        super::tgm_message_free(msg);
    }

    /// `tgm_decode_with_options` with NULL output pointer must
    /// return InvalidArg and set `tgm_last_error`.
    #[test]
    fn ffi_decode_with_options_null_out() {
        let err =
            super::tgm_decode_with_options(b"x".as_ptr(), 1, 0, 0, 0, ptr::null(), ptr::null_mut());
        assert!(matches!(err, super::TgmError::InvalidArg));
        let msg = unsafe { CStr::from_ptr(super::tgm_last_error()) }
            .to_str()
            .unwrap();
        assert!(msg.contains("null"), "expected null-arg msg, got: {msg}");
    }

    // ── tgm_doctor_to_json ──

    #[test]
    fn ffi_doctor_to_json_returns_parseable_json() {
        let mut out = super::TgmBytes {
            data: ptr::null_mut(),
            len: 0,
        };
        let err = super::tgm_doctor_to_json(&mut out);
        assert!(matches!(err, super::TgmError::Ok));
        assert!(!out.data.is_null());
        assert!(out.len > 0);

        let json_bytes = unsafe { slice::from_raw_parts(out.data, out.len) };
        let json_str = std::str::from_utf8(json_bytes).expect("doctor JSON is UTF-8");
        let parsed: serde_json::Value = serde_json::from_str(json_str).expect("doctor JSON parses");

        // Schema parity with Python / WASM / Rust core: same three top-level keys.
        let obj = parsed.as_object().expect("top-level object");
        for key in ["build", "features", "self_test"] {
            assert!(obj.contains_key(key), "missing key '{key}' in: {obj:?}");
        }

        super::tgm_bytes_free(out);
    }

    #[test]
    fn ffi_doctor_to_json_null_out() {
        let err = super::tgm_doctor_to_json(ptr::null_mut());
        assert!(matches!(err, super::TgmError::InvalidArg));
        let msg = unsafe { CStr::from_ptr(super::tgm_last_error()) }
            .to_str()
            .unwrap();
        assert!(msg.contains("null"), "expected null-arg msg, got: {msg}");
    }

    // ── value cursor (tgm_value_t) — plan §6.2 ────────────────────────

    /// Map helper (nested `ciborium::Value::Map`).
    fn cbor_map(pairs: &[(&str, ciborium::Value)]) -> ciborium::Value {
        ciborium::Value::Map(
            pairs
                .iter()
                .map(|(k, v)| (ciborium::Value::Text((*k).to_string()), v.clone()))
                .collect(),
        )
    }

    /// Rich two-object fixture exercising every value kind plus the tricky
    /// cases the plan calls out: a stored `0`, an empty string, a huge `u64`
    /// out of `i64` range, a negative int, bytes, an array, a nested map, a
    /// per-object `_reserved_`, `_extra_` and a message-level `_reserved_`.
    fn cursor_meta() -> GlobalMetadata {
        let e0: BTreeMap<String, ciborium::Value> = [
            ("name".to_string(), ciborium::Value::Text("2t".into())),
            ("count".to_string(), ciborium::Value::Integer(0.into())),
            ("empty".to_string(), ciborium::Value::Text(String::new())),
            ("flag".to_string(), ciborium::Value::Bool(true)),
            ("ratio".to_string(), ciborium::Value::Float(2.5)),
            ("neg".to_string(), ciborium::Value::Integer((-5i64).into())),
            (
                "huge".to_string(),
                ciborium::Value::Integer(u64::MAX.into()),
            ),
            (
                "blob".to_string(),
                ciborium::Value::Bytes(vec![1, 2, 3, 0, 4]),
            ),
            (
                "shape".to_string(),
                ciborium::Value::Array(vec![
                    ciborium::Value::Integer(1.into()),
                    ciborium::Value::Integer(2.into()),
                    ciborium::Value::Integer(3.into()),
                ]),
            ),
            (
                "mars".to_string(),
                cbor_map(&[
                    ("class", ciborium::Value::Text("od".into())),
                    ("stream", ciborium::Value::Text("oper".into())),
                ]),
            ),
            (
                RESERVED_KEY.to_string(),
                cbor_map(&[(
                    "tensor",
                    cbor_map(&[("dtype", ciborium::Value::Text("float64".into()))]),
                )]),
            ),
        ]
        .into_iter()
        .collect();

        let e1: BTreeMap<String, ciborium::Value> =
            [("name".to_string(), ciborium::Value::Text("msl".into()))]
                .into_iter()
                .collect();

        let extra: BTreeMap<String, ciborium::Value> =
            [("src".to_string(), ciborium::Value::Text("x".into()))]
                .into_iter()
                .collect();

        let reserved: BTreeMap<String, ciborium::Value> = [(
            "global_tensor".to_string(),
            ciborium::Value::Text("g".into()),
        )]
        .into_iter()
        .collect();

        GlobalMetadata {
            base: vec![e0, e1],
            extra,
            reserved,
        }
    }

    /// Read a cursor string as an owned `String`, or `None` if not a string.
    fn cursor_str(v: *const TgmValue) -> Option<String> {
        let mut len: usize = 0;
        let p = tgm_value_as_string(v, &mut len);
        if p.is_null() {
            return None;
        }
        let bytes = unsafe { slice::from_raw_parts(p.cast::<u8>(), len) };
        Some(std::str::from_utf8(bytes).unwrap().to_string())
    }

    /// Read a cursor byte string as an owned `Vec<u8>`, or `None` if not bytes.
    fn cursor_bytes(v: *const TgmValue) -> Option<Vec<u8>> {
        let mut len: usize = 0;
        let p = tgm_value_as_bytes(v, &mut len);
        if p.is_null() {
            return None;
        }
        Some(unsafe { slice::from_raw_parts(p, len) }.to_vec())
    }

    #[test]
    fn value_has_vs_absent_incl_zero_and_empty() {
        let h = make_handle(cursor_meta());
        let hp = &h as *const TgmMetadata;
        let key = |s: &str| CString::new(s).unwrap();

        // A stored 0 and an empty string are PRESENT (default-hiding is gone).
        assert!(tgm_metadata_has(hp, key("count").as_ptr()));
        assert!(tgm_metadata_has(hp, key("empty").as_ptr()));
        assert!(!tgm_metadata_has(hp, key("missing").as_ptr()));

        // ...and get() yields a real handle for each, distinct from absent NULL.
        let count = tgm_metadata_get(hp, key("count").as_ptr());
        let mut i: i64 = -1;
        assert!(tgm_value_as_i64(count, &mut i) && i == 0);

        let empty = tgm_metadata_get(hp, key("empty").as_ptr());
        assert_eq!(cursor_str(empty).as_deref(), Some(""));

        assert!(tgm_metadata_get(hp, key("missing").as_ptr()).is_null());
    }

    #[test]
    fn value_typed_extractors_precise_no_coercion() {
        let h = make_handle(cursor_meta());
        let hp = &h as *const TgmMetadata;
        let get = |s: &str| tgm_metadata_get(hp, CString::new(s).unwrap().as_ptr());

        // bool: right type true, wrong type false.
        let flag = get("flag");
        let mut b = false;
        assert!(tgm_value_as_bool(flag, &mut b) && b);
        let mut i = 0i64;
        assert!(!tgm_value_as_i64(flag, &mut i)); // no coercion bool→int

        // i64: right type, and NOT extracted from float / string / bool.
        let count = get("count");
        let mut ci = -1i64;
        assert!(tgm_value_as_i64(count, &mut ci) && ci == 0);
        assert!(!tgm_value_as_i64(get("ratio"), &mut i));
        assert!(!tgm_value_as_i64(get("name"), &mut i));

        // f64: float as-is, integer widened, but string not coerced.
        let mut f = 0.0f64;
        assert!(tgm_value_as_f64(get("ratio"), &mut f) && (f - 2.5).abs() < 1e-12);
        assert!(tgm_value_as_f64(count, &mut f) && f == 0.0); // int widened
        assert!(!tgm_value_as_f64(get("name"), &mut f));

        // u64 vs i64 range: huge fits u64 not i64; neg fits i64 not u64.
        let mut u = 0u64;
        assert!(tgm_value_as_u64(get("huge"), &mut u) && u == u64::MAX);
        assert!(!tgm_value_as_i64(get("huge"), &mut i));
        assert!(tgm_value_as_i64(get("neg"), &mut i) && i == -5);
        assert!(!tgm_value_as_u64(get("neg"), &mut u));

        // string: text only.
        assert_eq!(cursor_str(get("name")).as_deref(), Some("2t"));
        assert!(cursor_str(count).is_none());

        // bytes: byte string only (interior NUL preserved via ptr+len).
        assert_eq!(cursor_bytes(get("blob")), Some(vec![1, 2, 3, 0, 4]));
        assert!(cursor_bytes(get("name")).is_none());
    }

    #[test]
    fn value_get_type_covers_every_kind() {
        let h = make_handle(cursor_meta());
        let hp = &h as *const TgmMetadata;
        let ty =
            |s: &str| tgm_value_get_type(tgm_metadata_get(hp, CString::new(s).unwrap().as_ptr()));
        assert_eq!(ty("name"), TgmValueType::String);
        assert_eq!(ty("count"), TgmValueType::Int);
        assert_eq!(ty("ratio"), TgmValueType::Float);
        assert_eq!(ty("flag"), TgmValueType::Bool);
        assert_eq!(ty("blob"), TgmValueType::Bytes);
        assert_eq!(ty("shape"), TgmValueType::Array);
        assert_eq!(ty("mars"), TgmValueType::Map);
        // NULL handle reports NULL type.
        assert_eq!(tgm_value_get_type(ptr::null()), TgmValueType::Null);
    }

    #[test]
    fn value_array_navigation() {
        let h = make_handle(cursor_meta());
        let hp = &h as *const TgmMetadata;
        let shape = tgm_metadata_get(hp, CString::new("shape").unwrap().as_ptr());
        assert_eq!(tgm_value_array_len(shape), 3);
        // map_len on an array is 0 (kind-precise).
        assert_eq!(tgm_value_map_len(shape), 0);

        let mut got = Vec::new();
        for idx in 0..tgm_value_array_len(shape) {
            let elem = tgm_value_array_get(shape, idx);
            let mut n = 0i64;
            assert!(tgm_value_as_i64(elem, &mut n));
            got.push(n);
        }
        assert_eq!(got, vec![1, 2, 3]);
        // out of range → NULL.
        assert!(tgm_value_array_get(shape, 3).is_null());
    }

    #[test]
    fn value_nested_map_navigation() {
        let h = make_handle(cursor_meta());
        let hp = &h as *const TgmMetadata;
        // Dot-path reaches the nested leaf directly (maps only).
        let via_path = tgm_metadata_get(hp, CString::new("mars.class").unwrap().as_ptr());
        assert_eq!(cursor_str(via_path).as_deref(), Some("od"));

        // ...and cursor navigation agrees.
        let mars = tgm_metadata_get(hp, CString::new("mars").unwrap().as_ptr());
        assert_eq!(tgm_value_map_len(mars), 2);
        let class = tgm_value_map_get(mars, CString::new("class").unwrap().as_ptr());
        assert_eq!(cursor_str(class).as_deref(), Some("od"));
        // map_get is single-segment: a dotted key does not split.
        assert!(tgm_value_map_get(mars, CString::new("class.x").unwrap().as_ptr()).is_null());
        assert!(tgm_value_map_get(mars, CString::new("nope").unwrap().as_ptr()).is_null());
        // array_len on a map is 0.
        assert_eq!(tgm_value_array_len(mars), 0);
    }

    #[test]
    fn value_map_enumeration_is_key_sorted() {
        let h = make_handle(cursor_meta());
        let hp = &h as *const TgmMetadata;
        let mars = tgm_metadata_get(hp, CString::new("mars").unwrap().as_ptr());

        let key_at = |i: usize| -> Option<String> {
            let mut len: usize = 0;
            let p = tgm_value_map_key_at(mars, i, &mut len);
            if p.is_null() {
                return None;
            }
            let bytes = unsafe { slice::from_raw_parts(p.cast::<u8>(), len) };
            Some(std::str::from_utf8(bytes).unwrap().to_string())
        };
        // Canonical CBOR maps are key-sorted: class < stream.
        assert_eq!(key_at(0).as_deref(), Some("class"));
        assert_eq!(key_at(1).as_deref(), Some("stream"));
        assert!(key_at(2).is_none()); // out of range

        assert_eq!(
            cursor_str(tgm_value_map_value_at(mars, 0)).as_deref(),
            Some("od")
        );
        assert_eq!(
            cursor_str(tgm_value_map_value_at(mars, 1)).as_deref(),
            Some("oper")
        );
        assert!(tgm_value_map_value_at(mars, 2).is_null());
    }

    #[test]
    fn value_section_views_object_extra_reserved() {
        let h = make_handle(cursor_meta());
        let hp = &h as *const TgmMetadata;

        // object(0) enumerates the whole base[0] map INCLUDING _reserved_.
        let obj0 = tgm_metadata_object(hp, 0);
        assert_eq!(tgm_value_get_type(obj0), TgmValueType::Map);
        assert!(!tgm_value_map_get(obj0, CString::new("name").unwrap().as_ptr()).is_null());
        let reserved_in_obj = tgm_value_map_get(obj0, CString::new(RESERVED_KEY).unwrap().as_ptr());
        assert!(!reserved_in_obj.is_null());
        // ...and can descend into it.
        let tensor = tgm_value_map_get(reserved_in_obj, CString::new("tensor").unwrap().as_ptr());
        let dtype = tgm_value_map_get(tensor, CString::new("dtype").unwrap().as_ptr());
        assert_eq!(cursor_str(dtype).as_deref(), Some("float64"));
        // OOB object → NULL.
        assert!(tgm_metadata_object(hp, 9).is_null());

        // _extra_ view.
        let extra = tgm_metadata_extra(hp);
        assert_eq!(tgm_value_get_type(extra), TgmValueType::Map);
        assert_eq!(
            cursor_str(tgm_value_map_get(
                extra,
                CString::new("src").unwrap().as_ptr()
            ))
            .as_deref(),
            Some("x")
        );

        // message-level _reserved_ view.
        let reserved = tgm_metadata_reserved(hp);
        assert_eq!(tgm_value_get_type(reserved), TgmValueType::Map);
        assert_eq!(
            cursor_str(tgm_value_map_get(
                reserved,
                CString::new("global_tensor").unwrap().as_ptr()
            ))
            .as_deref(),
            Some("g")
        );
    }

    #[test]
    fn value_per_object_scoping_and_reserved_hiding() {
        let h = make_handle(cursor_meta());
        let hp = &h as *const TgmMetadata;
        let name = CString::new("name").unwrap();

        // Per-object scoping — no cross-object first-match.
        assert_eq!(
            cursor_str(tgm_metadata_get_at(hp, 0, name.as_ptr())).as_deref(),
            Some("2t")
        );
        assert_eq!(
            cursor_str(tgm_metadata_get_at(hp, 1, name.as_ptr())).as_deref(),
            Some("msl")
        );
        assert!(tgm_metadata_has_at(hp, 0, name.as_ptr()));
        assert!(tgm_metadata_has_at(hp, 1, name.as_ptr()));

        // Out of range → NULL / false.
        assert!(tgm_metadata_get_at(hp, 2, name.as_ptr()).is_null());
        assert!(!tgm_metadata_has_at(hp, 2, name.as_ptr()));

        // `_reserved_` is hidden from path getters at the first segment...
        let res_path = CString::new("_reserved_.tensor").unwrap();
        assert!(!tgm_metadata_has_at(hp, 0, res_path.as_ptr()));
        assert!(tgm_metadata_get_at(hp, 0, res_path.as_ptr()).is_null());
        // ...but object(0) enumeration still exposes it (asserted above).

        // Message-level first-match: base[0].name wins over base[1].name.
        assert_eq!(
            cursor_str(tgm_metadata_get(hp, name.as_ptr())).as_deref(),
            Some("2t")
        );
    }

    #[test]
    fn value_null_handle_safety() {
        let h = make_handle(cursor_meta());
        let hp = &h as *const TgmMetadata;
        let key = CString::new("name").unwrap();

        // NULL metadata / NULL path on the lookups.
        assert!(tgm_metadata_get(ptr::null(), key.as_ptr()).is_null());
        assert!(tgm_metadata_get(hp, ptr::null()).is_null());
        assert!(!tgm_metadata_has(ptr::null(), key.as_ptr()));
        assert!(!tgm_metadata_has(hp, ptr::null()));
        assert!(tgm_metadata_get_at(ptr::null(), 0, key.as_ptr()).is_null());
        assert!(tgm_metadata_object(ptr::null(), 0).is_null());
        assert!(tgm_metadata_extra(ptr::null()).is_null());
        assert!(tgm_metadata_reserved(ptr::null()).is_null());

        // NULL value handle on every value accessor.
        let mut b = false;
        let mut i = 0i64;
        let mut u = 0u64;
        let mut f = 0.0f64;
        let mut len: usize = 0;
        assert!(!tgm_value_as_bool(ptr::null(), &mut b));
        assert!(!tgm_value_as_i64(ptr::null(), &mut i));
        assert!(!tgm_value_as_u64(ptr::null(), &mut u));
        assert!(!tgm_value_as_f64(ptr::null(), &mut f));
        assert!(tgm_value_as_string(ptr::null(), &mut len).is_null());
        assert!(tgm_value_as_bytes(ptr::null(), &mut len).is_null());
        assert_eq!(tgm_value_array_len(ptr::null()), 0);
        assert!(tgm_value_array_get(ptr::null(), 0).is_null());
        assert_eq!(tgm_value_map_len(ptr::null()), 0);
        assert!(tgm_value_map_key_at(ptr::null(), 0, &mut len).is_null());
        assert!(tgm_value_map_value_at(ptr::null(), 0).is_null());
        assert!(tgm_value_map_get(ptr::null(), key.as_ptr()).is_null());

        // NULL out-params leave nothing written and report failure.
        let good = tgm_metadata_get(hp, key.as_ptr());
        assert!(!tgm_value_as_bool(good, ptr::null_mut()));
        assert!(!tgm_value_as_i64(good, ptr::null_mut()));
        assert!(tgm_value_as_string(good, ptr::null_mut()).is_null());
        assert!(tgm_value_as_bytes(good, ptr::null_mut()).is_null());
        // NULL key on map_get.
        let mars = tgm_metadata_get(hp, CString::new("mars").unwrap().as_ptr());
        assert!(tgm_value_map_get(mars, ptr::null()).is_null());
    }

    // =====================================================================
    // Frame walker + message header (tgm_frame_iter_* / tgm_message_header)
    // =====================================================================

    /// One trivial float32 tensor: descriptor plus its raw little-endian bytes.
    fn frame_walk_object() -> (DataObjectDescriptor, Vec<u8>) {
        let desc = DataObjectDescriptor {
            obj_type: "ntensor".to_string(),
            ndim: 1,
            shape: vec![4],
            strides: vec![1],
            dtype: tensogram::Dtype::Float32,
            byte_order: tensogram::ByteOrder::native(),
            encoding: "none".to_string(),
            filter: "none".to_string(),
            compression: "none".to_string(),
            params: BTreeMap::new(),
            masks: None,
        };
        let data: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect();
        (desc, data)
    }

    /// A buffered (random-access) message: metadata / index / hashes all live
    /// in the header, so every preamble flag is an exact statement about the
    /// frames that follow.
    fn frame_walk_buffered_message(n_objects: usize) -> Vec<u8> {
        let (desc, data) = frame_walk_object();
        let objects: Vec<(&DataObjectDescriptor, &[u8])> =
            (0..n_objects).map(|_| (&desc, data.as_slice())).collect();
        encode(
            &GlobalMetadata::default(),
            &objects,
            &EncodeOptions::default(),
        )
        .expect("buffered encode")
    }

    /// A streaming message: index / hashes land in the footer, `total_length`
    /// stays 0 (never back-filled by the non-seeking `finish`), and every
    /// data object has a preceder.
    fn frame_walk_streamed_message() -> Vec<u8> {
        let (desc, data) = frame_walk_object();
        let mut enc = StreamingEncoder::new(
            std::io::Cursor::new(Vec::new()),
            &GlobalMetadata::default(),
            &EncodeOptions::default(),
        )
        .expect("streaming encoder");
        enc.write_object(&desc, &data).expect("write object");
        enc.finish().expect("finish").into_inner()
    }

    /// A `TgmMessageHeader` with every field cleared, so a test can tell an
    /// untouched out-param from one the callee filled in.
    fn blank_message_header() -> super::TgmMessageHeader {
        super::TgmMessageHeader {
            version: 0,
            total_length: 0,
            has_header_metadata: false,
            has_footer_metadata: false,
            has_header_index: false,
            has_footer_index: false,
            has_header_hashes: false,
            has_footer_hashes: false,
            has_preceder_metadata: false,
            has_hashes_present: false,
        }
    }

    #[test]
    fn ffi_message_header_reads_a_buffered_preamble() {
        let msg = frame_walk_buffered_message(2);
        let mut h = blank_message_header();
        let err = super::tgm_message_header(msg.as_ptr(), msg.len(), &mut h);
        assert!(matches!(err, super::TgmError::Ok));
        assert_eq!(h.version, super::TGM_WIRE_VERSION);
        assert_eq!(h.total_length, msg.len() as u64);
        // Random-access layout: metadata + index in the header, nothing in the
        // footer, and no preceder frames were written.
        assert!(h.has_header_metadata);
        assert!(h.has_header_index);
        assert!(!h.has_footer_metadata);
        assert!(!h.has_footer_index);
        assert!(!h.has_preceder_metadata);
        assert!(h.has_hashes_present, "default encode hashes every frame");
    }

    #[test]
    fn ffi_message_header_reads_a_streaming_preamble() {
        let msg = frame_walk_streamed_message();
        let mut h = blank_message_header();
        let err = super::tgm_message_header(msg.as_ptr(), msg.len(), &mut h);
        assert!(matches!(err, super::TgmError::Ok));
        assert_eq!(h.version, super::TGM_WIRE_VERSION);
        // Streaming mode cannot know the length up front and never seeks back.
        assert_eq!(h.total_length, 0);
        assert!(h.has_header_metadata);
        assert!(h.has_footer_metadata);
        assert!(h.has_footer_index);
    }

    #[test]
    fn ffi_message_header_null_safety() {
        let msg = frame_walk_buffered_message(1);
        let mut h = blank_message_header();
        assert!(matches!(
            super::tgm_message_header(ptr::null(), 0, &mut h),
            super::TgmError::InvalidArg
        ));
        assert!(matches!(
            super::tgm_message_header(msg.as_ptr(), msg.len(), ptr::null_mut()),
            super::TgmError::InvalidArg
        ));
        // A rejected call must not have written anything.
        assert_eq!(h.version, 0);
    }

    #[test]
    fn ffi_message_header_rejects_a_buffer_that_is_not_a_message() {
        let junk = b"not a tensogram message at all!!!!!!!!!!";
        let mut h = blank_message_header();
        let err = super::tgm_message_header(junk.as_ptr(), junk.len(), &mut h);
        assert!(!matches!(err, super::TgmError::Ok));
        assert!(!super::tgm_last_error().is_null(), "reason is reported");
        assert_eq!(h.version, 0, "a failed parse leaves the out-param alone");

        // A truncated preamble is rejected the same way.
        let msg = frame_walk_buffered_message(1);
        let err = super::tgm_message_header(msg.as_ptr(), 8, &mut h);
        assert!(!matches!(err, super::TgmError::Ok));
    }

    /// A `TgmFrame` with every field cleared, so a test can tell an untouched
    /// out-param from one the callee filled in (`payload` stays NULL).
    fn blank_frame() -> super::TgmFrame {
        super::TgmFrame {
            frame_type: super::TgmFrameType::HeaderMetadata,
            version: 0,
            flags: 0,
            offset: 0,
            length: 0,
            payload: ptr::null(),
            payload_len: 0,
        }
    }

    /// Walk `msg` to exhaustion through the C API and collect every frame.
    /// Asserts the clean-end contract: an exhausted walk records no error.
    fn ffi_collect_frames(msg: &[u8]) -> Vec<super::TgmFrame> {
        let it = super::tgm_frame_iter_create(msg.as_ptr(), msg.len());
        assert!(!it.is_null(), "iterator create failed");
        let mut frames = Vec::new();
        let mut f = blank_frame();
        while super::tgm_frame_iter_next(it, &mut f) {
            frames.push(f);
        }
        assert!(
            super::tgm_last_error().is_null(),
            "a clean end must not look like a malformed frame"
        );
        super::tgm_frame_iter_free(it);
        frames
    }

    #[test]
    fn ffi_frame_type_discriminants_match_the_core_wire_types() {
        // The C enum carries the wire's frame-type value; drift would silently
        // mislabel frames. `fortran/test/check_frame_type_enum.sh` guards the
        // generated header against the same source of truth.
        for (c, core) in [
            (
                super::TgmFrameType::HeaderMetadata,
                tensogram::FrameType::HeaderMetadata,
            ),
            (
                super::TgmFrameType::HeaderIndex,
                tensogram::FrameType::HeaderIndex,
            ),
            (
                super::TgmFrameType::HeaderHash,
                tensogram::FrameType::HeaderHash,
            ),
            (
                super::TgmFrameType::FooterHash,
                tensogram::FrameType::FooterHash,
            ),
            (
                super::TgmFrameType::FooterIndex,
                tensogram::FrameType::FooterIndex,
            ),
            (
                super::TgmFrameType::FooterMetadata,
                tensogram::FrameType::FooterMetadata,
            ),
            (
                super::TgmFrameType::PrecederMetadata,
                tensogram::FrameType::PrecederMetadata,
            ),
            (
                super::TgmFrameType::Ntensor,
                tensogram::FrameType::NTensorFrame,
            ),
        ] {
            assert_eq!(c as u16, core as u16, "{c:?} must mirror {core:?}");
        }
        assert_eq!(super::TgmFrameType::HeaderMetadata as u16, 1);
        assert_eq!(super::TgmFrameType::Ntensor as u16, 9);
        // 4 is reserved (the obsolete v2 data-object frame) — no variant here.
        assert!(tensogram::FrameType::from_u16(4).is_err());
    }

    #[test]
    fn ffi_frame_iter_mirrors_the_core_walk_exactly() {
        let msg = frame_walk_buffered_message(2);
        let ffi = ffi_collect_frames(&msg);
        let core: Vec<_> = tensogram::frames(&msg)
            .expect("core frames")
            .map(|r| r.expect("core frame"))
            .collect();
        assert_eq!(ffi.len(), core.len(), "same number of frames");
        for (f, c) in ffi.iter().zip(&core) {
            assert_eq!(f.frame_type as u16, c.frame_type as u16);
            assert_eq!(f.version, c.version);
            assert_eq!(f.flags, c.flags);
            assert_eq!(f.offset, c.offset);
            assert_eq!(f.length, c.length);
            assert_eq!(f.payload_len, c.payload.len());
            assert_eq!(f.payload, c.payload.as_ptr(), "payload borrows the caller");
        }
    }

    #[test]
    fn ffi_frame_iter_yields_the_expected_frame_sequence() {
        let msg = frame_walk_buffered_message(3);
        let fs = ffi_collect_frames(&msg);
        assert!(!fs.is_empty(), "expected frames");
        assert_eq!(
            fs[0].frame_type,
            super::TgmFrameType::HeaderMetadata,
            "a random-access message opens with its metadata frame"
        );
        let data_objects = fs
            .iter()
            .filter(|f| f.frame_type == super::TgmFrameType::Ntensor)
            .count();
        assert_eq!(data_objects, 3, "one data-object frame per encoded object");
        // The preamble and the postamble are NOT frames.
        assert!(fs[0].offset >= tensogram::wire::PREAMBLE_SIZE);
        let last = fs.last().expect("at least one frame");
        assert!(last.offset + last.length <= msg.len() - tensogram::wire::POSTAMBLE_SIZE);
    }

    #[test]
    fn ffi_frame_offsets_and_lengths_tile_the_message_in_bounds() {
        let msg = frame_walk_buffered_message(2);
        let mut prev_end = tensogram::wire::PREAMBLE_SIZE;
        for f in ffi_collect_frames(&msg) {
            assert!(f.offset >= prev_end, "frames must not overlap");
            assert!(f.offset + f.length <= msg.len(), "frame stays in bounds");
            assert!(f.length >= tensogram::wire::FRAME_HEADER_SIZE);
            // The whole-frame span always ends on the ENDF sentinel.
            let end = f.offset + f.length;
            assert_eq!(&msg[end - 4..end], b"ENDF", "length spans the footer");
            prev_end = end;
        }
        assert!(
            prev_end > tensogram::wire::PREAMBLE_SIZE,
            "walked at least one frame"
        );
    }

    #[test]
    fn ffi_frame_payload_excludes_the_frame_header_and_footer() {
        let msg = frame_walk_buffered_message(1);
        let fs = ffi_collect_frames(&msg);
        assert!(!fs.is_empty());
        for f in fs {
            let core_type =
                tensogram::FrameType::from_u16(f.frame_type as u16).expect("known frame type");
            // 20 bytes for a data-object frame, 12 for every other type.
            let footer = tensogram::wire::footer_size_for(core_type);
            assert_eq!(
                f.payload_len,
                f.length - tensogram::wire::FRAME_HEADER_SIZE - footer,
                "payload_len excludes the 16-byte header and the footer"
            );
            let content_start = f.offset + tensogram::wire::FRAME_HEADER_SIZE;
            assert_eq!(f.payload, unsafe { msg.as_ptr().add(content_start) });
            let payload = unsafe { slice::from_raw_parts(f.payload, f.payload_len) };
            assert_eq!(payload, &msg[content_start..f.offset + f.length - footer]);
        }
    }

    #[test]
    fn ffi_frame_payload_stays_valid_after_the_iterator_is_freed() {
        // Documented contract: `out->payload` points INTO the caller's `msg`
        // and lives as long as `msg` does — freeing the cursor does not
        // invalidate it.
        let msg = frame_walk_buffered_message(1);
        let fs = ffi_collect_frames(&msg); // frees the iterator before returning
        let f = fs[0];
        assert!(f.payload_len > 0);
        let payload = unsafe { slice::from_raw_parts(f.payload, f.payload_len) };
        let content_start = f.offset + tensogram::wire::FRAME_HEADER_SIZE;
        assert_eq!(payload, &msg[content_start..content_start + f.payload_len]);
    }

    #[test]
    fn ffi_buffered_frame_set_matches_the_message_header_exactly() {
        // Buffered mode: the encoder knows the whole message up front, so every
        // preamble flag is an exact statement about the frames present.
        let msg = frame_walk_buffered_message(2);
        let mut h = blank_message_header();
        assert!(matches!(
            super::tgm_message_header(msg.as_ptr(), msg.len(), &mut h),
            super::TgmError::Ok
        ));
        let types: Vec<super::TgmFrameType> = ffi_collect_frames(&msg)
            .iter()
            .map(|f| f.frame_type)
            .collect();
        let has = |t: super::TgmFrameType| types.contains(&t);
        assert_eq!(
            h.has_header_metadata,
            has(super::TgmFrameType::HeaderMetadata)
        );
        assert_eq!(
            h.has_footer_metadata,
            has(super::TgmFrameType::FooterMetadata)
        );
        assert_eq!(h.has_header_index, has(super::TgmFrameType::HeaderIndex));
        assert_eq!(h.has_footer_index, has(super::TgmFrameType::FooterIndex));
        assert_eq!(h.has_header_hashes, has(super::TgmFrameType::HeaderHash));
        assert_eq!(h.has_footer_hashes, has(super::TgmFrameType::FooterHash));
        assert_eq!(
            h.has_preceder_metadata,
            has(super::TgmFrameType::PrecederMetadata)
        );
    }

    #[test]
    fn ffi_streaming_message_header_never_understates_its_frames() {
        // Streaming mode writes the preamble before any object, so in general
        // only "frame present => flag set" holds. PRECEDER_METADATA is exact:
        // a preceder is written before every object.
        let msg = frame_walk_streamed_message();
        let mut h = blank_message_header();
        assert!(matches!(
            super::tgm_message_header(msg.as_ptr(), msg.len(), &mut h),
            super::TgmError::Ok
        ));
        let types: Vec<super::TgmFrameType> = ffi_collect_frames(&msg)
            .iter()
            .map(|f| f.frame_type)
            .collect();
        let has = |t: super::TgmFrameType| types.contains(&t);
        let implies = |present: bool, flag: bool| !present || flag;
        assert!(implies(
            has(super::TgmFrameType::HeaderMetadata),
            h.has_header_metadata
        ));
        assert!(implies(
            has(super::TgmFrameType::FooterMetadata),
            h.has_footer_metadata
        ));
        assert!(implies(
            has(super::TgmFrameType::HeaderIndex),
            h.has_header_index
        ));
        assert!(implies(
            has(super::TgmFrameType::FooterIndex),
            h.has_footer_index
        ));
        assert!(implies(
            has(super::TgmFrameType::HeaderHash),
            h.has_header_hashes
        ));
        assert!(implies(
            has(super::TgmFrameType::FooterHash),
            h.has_footer_hashes
        ));
        assert!(h.has_preceder_metadata);
        assert!(has(super::TgmFrameType::PrecederMetadata));
        // The walk still stops cleanly at the postamble even though
        // `total_length` was never back-filled.
        assert!(
            has(super::TgmFrameType::FooterIndex),
            "footer frames are reachable"
        );
    }

    #[test]
    fn ffi_frame_iter_is_safe_past_exhaustion() {
        let msg = frame_walk_buffered_message(1);
        let it = super::tgm_frame_iter_create(msg.as_ptr(), msg.len());
        assert!(!it.is_null());
        let mut f = blank_frame();
        let mut n = 0usize;
        while super::tgm_frame_iter_next(it, &mut f) {
            n += 1;
        }
        assert!(n > 0, "walked at least one frame");
        // Calling next past the end is safe, stays false, and records no error.
        assert!(!super::tgm_frame_iter_next(it, &mut f));
        assert!(!super::tgm_frame_iter_next(it, &mut f));
        assert!(super::tgm_last_error().is_null());
        super::tgm_frame_iter_free(it);
    }

    #[test]
    fn ffi_frame_iter_reports_a_malformed_frame_chain() {
        let msg = frame_walk_buffered_message(2);
        let last = *ffi_collect_frames(&msg).last().expect("at least one frame");
        // Cut *inside* the last frame: the preamble still parses, the chain does not.
        let truncated = &msg[..last.offset + 8];
        let it = super::tgm_frame_iter_create(truncated.as_ptr(), truncated.len());
        assert!(!it.is_null(), "the preamble still parses");
        let mut f = blank_frame();
        let mut n = 0usize;
        while super::tgm_frame_iter_next(it, &mut f) {
            n += 1;
        }
        assert!(n > 0, "the frames before the cut are still yielded");
        // Stopping on a malformed frame is distinguishable from a clean end.
        assert!(
            !super::tgm_last_error().is_null(),
            "a malformed frame must record why"
        );
        // The cursor stays safe afterwards.
        assert!(!super::tgm_frame_iter_next(it, &mut f));
        super::tgm_frame_iter_free(it);
    }

    #[test]
    fn ffi_frame_iter_rejects_a_buffer_that_is_not_a_message() {
        let junk = b"not a tensogram message at all!!!!!!!!!!";
        let it = super::tgm_frame_iter_create(junk.as_ptr(), junk.len());
        assert!(it.is_null(), "a bad preamble yields no iterator");
        assert!(!super::tgm_last_error().is_null());

        // A message truncated inside its preamble is rejected the same way.
        let msg = frame_walk_buffered_message(1);
        assert!(super::tgm_frame_iter_create(msg.as_ptr(), 8).is_null());
    }

    #[test]
    fn ffi_frame_iter_null_safety() {
        assert!(super::tgm_frame_iter_create(ptr::null(), 0).is_null());
        assert!(!super::tgm_last_error().is_null());

        let mut f = blank_frame();
        assert!(!super::tgm_frame_iter_next(ptr::null_mut(), &mut f));
        assert!(f.payload.is_null(), "a rejected call writes nothing");

        let msg = frame_walk_buffered_message(1);
        let it = super::tgm_frame_iter_create(msg.as_ptr(), msg.len());
        assert!(!it.is_null());
        assert!(!super::tgm_frame_iter_next(it, ptr::null_mut()));
        // The rejected call did not consume a frame.
        assert!(super::tgm_frame_iter_next(it, &mut f));
        assert!(!f.payload.is_null());
        super::tgm_frame_iter_free(it);

        // free(NULL) is a no-op.
        super::tgm_frame_iter_free(ptr::null_mut());
    }

    #[test]
    fn ffi_frame_has_hash_mirrors_the_per_frame_flag() {
        let msg = frame_walk_buffered_message(1);
        let fs = ffi_collect_frames(&msg);
        assert!(
            fs.iter().any(|f| super::tgm_frame_has_hash(f)),
            "default encode hashes every frame"
        );
        for f in &fs {
            // HASH_PRESENT is bit 1 of the raw frame flags.
            assert_eq!(super::tgm_frame_has_hash(f), f.flags & (1 << 1) != 0);
        }
    }

    #[test]
    fn ffi_frame_has_hash_null_safety() {
        assert!(!super::tgm_frame_has_hash(ptr::null()));
    }

    // =====================================================================
    // Synchronous remote access (tgm_is_remote_url / tgm_file_open_remote)
    //
    // Every test here runs in both builds.  The ones whose *answer* depends
    // on the `remote` Cargo feature say so with `cfg!(feature = "remote")`
    // rather than being compiled out, so the feature-off stub path is
    // covered by the default `cargo test -p tensogram-ffi --lib` run.
    // =====================================================================

    #[test]
    fn ffi_is_remote_url_recognises_every_object_store_scheme() {
        for url in [
            "s3://bucket/key.tgm",
            "s3a://bucket/key.tgm",
            "gs://bucket/key.tgm",
            "az://container/blob.tgm",
            "azure://container/blob.tgm",
            "http://host/file.tgm",
            "https://host/file.tgm",
            // Scheme matching is case-insensitive in the core predicate.
            "S3://BUCKET/KEY.TGM",
            "HTTPS://HOST/FILE.TGM",
        ] {
            let c = CString::new(url).unwrap();
            assert_eq!(
                super::tgm_is_remote_url(c.as_ptr()),
                cfg!(feature = "remote"),
                "{url}: a remote-capable build recognises it, a stub build cannot"
            );
        }
    }

    #[test]
    fn ffi_is_remote_url_rejects_local_paths_in_every_build() {
        for source in [
            "/tmp/local.tgm",
            "relative/path.tgm",
            "local.tgm",
            // `file://` is a URL but not one of the remote schemes: the
            // local backend already handles it.
            "file:///tmp/local.tgm",
            "s3:/one-slash-is-not-a-url",
            "",
            "not a url at all",
        ] {
            let c = CString::new(source).unwrap();
            assert!(
                !super::tgm_is_remote_url(c.as_ptr()),
                "{source} must not be treated as remote"
            );
        }
    }

    #[test]
    fn ffi_is_remote_url_null_and_non_utf8_are_false_with_a_reason() {
        assert!(!super::tgm_is_remote_url(ptr::null()));
        let msg = unsafe { CStr::from_ptr(super::tgm_last_error()) }
            .to_str()
            .unwrap();
        assert!(!msg.is_empty(), "a NULL source is reported");

        // Invalid UTF-8 cannot be a URL either — reported, never a panic.
        let bad = [0xffu8, 0xfe, 0x00];
        assert!(!super::tgm_is_remote_url(bad.as_ptr() as *const c_char));
        assert!(!super::tgm_last_error().is_null());
    }

    #[cfg(not(feature = "remote"))]
    #[test]
    fn ffi_is_remote_url_without_the_feature_explains_itself() {
        let c = CString::new("s3://bucket/key.tgm").unwrap();
        assert!(!super::tgm_is_remote_url(c.as_ptr()));
        let msg = unsafe { CStr::from_ptr(super::tgm_last_error()) }
            .to_str()
            .unwrap();
        assert!(msg.contains("remote"), "{msg}");
        assert!(msg.contains("--features"), "names the fix: {msg}");
    }

    /// Two encoded messages on disk plus the `file://` URL that addresses
    /// them.  The `TempDir` is returned so the caller keeps it alive — it
    /// deletes the directory on drop.  `file://` goes through the same
    /// object-store code path as `s3://` & friends, so it exercises the real
    /// remote backend without a network.
    #[cfg(feature = "remote")]
    fn remote_fixture_file(values: &[f32]) -> (tempfile::TempDir, String) {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("remote_fixture.tgm");
        let mut bytes = ffi_encode_single_f32_tensor(values, "");
        bytes.extend_from_slice(&ffi_encode_single_f32_tensor(values, ""));
        std::fs::write(&path, &bytes).expect("write fixture");
        let url = format!("file://{}", path.display());
        (dir, url)
    }

    #[test]
    fn ffi_file_open_remote_rejects_null_source_and_out() {
        // Argument validation runs before the feature check, so a C caller
        // (and the C++ / Fortran wrappers) get the same answer from every
        // build of the library.
        let mut file: *mut super::TgmFile = ptr::null_mut();
        let err = super::tgm_file_open_remote(
            ptr::null(),
            ptr::null(),
            ptr::null(),
            0,
            ptr::null(),
            &mut file,
        );
        assert!(matches!(err, super::TgmError::InvalidArg));
        assert!(file.is_null(), "the out-param is left alone");

        let src = CString::new("s3://bucket/key.tgm").unwrap();
        let err = super::tgm_file_open_remote(
            src.as_ptr(),
            ptr::null(),
            ptr::null(),
            0,
            ptr::null(),
            ptr::null_mut(),
        );
        assert!(matches!(err, super::TgmError::InvalidArg));
    }

    #[test]
    fn ffi_file_open_remote_rejects_mismatched_option_arrays() {
        let src = CString::new("s3://bucket/key.tgm").unwrap();
        let key = CString::new("aws_region").unwrap();
        let value = CString::new("eu-west-1").unwrap();
        let keys = [key.as_ptr()];
        let values = [value.as_ptr()];
        let mut file: *mut super::TgmFile = ptr::null_mut();

        // n_options > 0 but the key array is missing.
        let err = super::tgm_file_open_remote(
            src.as_ptr(),
            ptr::null(),
            values.as_ptr(),
            1,
            ptr::null(),
            &mut file,
        );
        assert!(matches!(err, super::TgmError::InvalidArg));

        // …or the value array is missing.
        let err = super::tgm_file_open_remote(
            src.as_ptr(),
            keys.as_ptr(),
            ptr::null(),
            1,
            ptr::null(),
            &mut file,
        );
        assert!(matches!(err, super::TgmError::InvalidArg));

        // …or an individual entry is NULL.
        let null_entry: [*const c_char; 1] = [ptr::null()];
        let err = super::tgm_file_open_remote(
            src.as_ptr(),
            null_entry.as_ptr(),
            values.as_ptr(),
            1,
            ptr::null(),
            &mut file,
        );
        assert!(matches!(err, super::TgmError::InvalidArg));
        let err = super::tgm_file_open_remote(
            src.as_ptr(),
            keys.as_ptr(),
            null_entry.as_ptr(),
            1,
            ptr::null(),
            &mut file,
        );
        assert!(matches!(err, super::TgmError::InvalidArg));

        // …or `n_options` overruns the arrays the caller actually built:
        // entry 1 of a 1-element array is out of bounds, which the caller
        // must not do — but a *shorter* declared count is always safe.
        let err = super::tgm_file_open_remote(
            src.as_ptr(),
            keys.as_ptr(),
            values.as_ptr(),
            0,
            ptr::null(),
            &mut file,
        );
        assert!(
            !matches!(err, super::TgmError::InvalidArg),
            "n_options = 0 ignores the arrays entirely"
        );
        assert!(file.is_null(), "no handle is produced by a failed open");
    }

    #[cfg(not(feature = "remote"))]
    #[test]
    fn ffi_file_open_remote_without_the_feature_is_a_clear_remote_error() {
        let src = CString::new("s3://bucket/key.tgm").unwrap();
        let mut file: *mut super::TgmFile = ptr::null_mut();
        let err = super::tgm_file_open_remote(
            src.as_ptr(),
            ptr::null(),
            ptr::null(),
            0,
            ptr::null(),
            &mut file,
        );
        assert!(matches!(err, super::TgmError::Remote));
        assert!(file.is_null());
        let msg = unsafe { CStr::from_ptr(super::tgm_last_error()) }
            .to_str()
            .unwrap();
        assert!(msg.contains("tgm_file_open_remote"), "{msg}");
        assert!(msg.contains("remote"), "{msg}");
        assert!(msg.contains("--features"), "names the fix: {msg}");
    }

    #[cfg(feature = "remote")]
    #[test]
    fn ffi_file_open_remote_round_trips_through_the_ordinary_file_api() {
        let values = [1.5f32, 2.5, 3.5];
        let (_dir, url) = remote_fixture_file(&values);
        let c_url = CString::new(url.clone()).unwrap();

        // NULL options => library defaults.
        let mut file: *mut super::TgmFile = ptr::null_mut();
        let err = super::tgm_file_open_remote(
            c_url.as_ptr(),
            ptr::null(),
            ptr::null(),
            0,
            ptr::null(),
            &mut file,
        );
        assert!(matches!(err, super::TgmError::Ok), "open {url} failed");
        assert!(!file.is_null());

        // The handle is a plain `tgm_file_t`: the whole sync reader API works.
        let mut count: usize = 0;
        assert!(matches!(
            super::tgm_file_message_count(file, &mut count),
            super::TgmError::Ok
        ));
        assert_eq!(count, 2);

        let mut raw = zeroed_bytes();
        assert!(matches!(
            super::tgm_file_read_message(file, 1, &mut raw),
            super::TgmError::Ok
        ));
        assert!(take_bytes(raw).len() > tensogram::wire::PREAMBLE_SIZE);

        let mut msg: *mut super::TgmMessage = ptr::null_mut();
        assert!(matches!(
            super::tgm_file_decode_message(file, 0, 0, 0, 0, &mut msg),
            super::TgmError::Ok
        ));
        assert_eq!(super::tgm_message_num_objects(msg), 1);
        let mut len = 0usize;
        let data = super::tgm_object_data(msg, 0, &mut len);
        let decoded: Vec<f32> = unsafe { slice::from_raw_parts(data, len) }
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_ne_bytes(*c))
            .collect();
        assert_eq!(decoded, values);
        super::tgm_message_free(msg);

        assert_eq!(
            unsafe { CStr::from_ptr(super::tgm_file_path(file)) }
                .to_str()
                .unwrap(),
            url,
            "the handle remembers the source it was opened from"
        );
        super::tgm_file_close(file);
    }

    #[cfg(feature = "remote")]
    #[test]
    fn ffi_file_open_remote_accepts_scan_options_and_storage_options() {
        let values = [7.0f32, 8.0];
        let (_dir, url) = remote_fixture_file(&values);
        let c_url = CString::new(url).unwrap();
        let key = CString::new("some_storage_key").unwrap();
        let value = CString::new("some_value").unwrap();
        let keys = [key.as_ptr()];
        let vals = [value.as_ptr()];

        for bidirectional in [true, false] {
            let opts = super::TgmRemoteScanOptions { bidirectional };
            let mut file: *mut super::TgmFile = ptr::null_mut();
            let err = super::tgm_file_open_remote(
                c_url.as_ptr(),
                keys.as_ptr(),
                vals.as_ptr(),
                1,
                &opts,
                &mut file,
            );
            assert!(
                matches!(err, super::TgmError::Ok),
                "bidirectional = {bidirectional}"
            );
            let mut count: usize = 0;
            assert!(matches!(
                super::tgm_file_message_count(file, &mut count),
                super::TgmError::Ok
            ));
            assert_eq!(count, 2, "both walkers discover the same messages");
            super::tgm_file_close(file);
        }
    }

    #[cfg(feature = "remote")]
    #[test]
    fn ffi_file_open_remote_maps_failures_to_remote_error() {
        let mut file: *mut super::TgmFile = ptr::null_mut();

        // A URL that parses but addresses nothing.
        let missing = CString::new("file:///nonexistent/definitely/not/here.tgm").unwrap();
        let err = super::tgm_file_open_remote(
            missing.as_ptr(),
            ptr::null(),
            ptr::null(),
            0,
            ptr::null(),
            &mut file,
        );
        assert!(matches!(err, super::TgmError::Remote), "{err:?}");
        assert!(file.is_null(), "no handle on failure");
        assert!(!super::tgm_last_error().is_null());

        // A source that is not a URL at all.
        let not_a_url = CString::new("/tmp/plain/path.tgm").unwrap();
        let err = super::tgm_file_open_remote(
            not_a_url.as_ptr(),
            ptr::null(),
            ptr::null(),
            0,
            ptr::null(),
            &mut file,
        );
        assert!(matches!(err, super::TgmError::Remote), "{err:?}");

        // The storage options really do reach the backend: a known key with
        // an unparseable value is rejected before any network I/O happens.
        let s3 = CString::new("s3://bucket/key.tgm").unwrap();
        let key = CString::new("aws_virtual_hosted_style_request").unwrap();
        let value = CString::new("not-a-bool").unwrap();
        let keys = [key.as_ptr()];
        let vals = [value.as_ptr()];
        let err = super::tgm_file_open_remote(
            s3.as_ptr(),
            keys.as_ptr(),
            vals.as_ptr(),
            1,
            ptr::null(),
            &mut file,
        );
        assert!(matches!(err, super::TgmError::Remote), "{err:?}");
        let msg = unsafe { CStr::from_ptr(super::tgm_last_error()) }
            .to_str()
            .unwrap();
        assert!(
            msg.contains("not-a-bool"),
            "the option was forwarded: {msg}"
        );
    }

    // =====================================================================
    // Typed enums: tgm_dtype, tgm_byte_order, tgm_aggregate_hash_policy,
    // tgm_compression_backend.
    //
    // Every mirror test maps its core enum through an *exhaustive* `match`
    // with no wildcard arm, so adding a variant to the core type stops this
    // crate compiling until the C enum, its conversion and the mirror all
    // learn about it.  That is a stronger drift guard than grepping the
    // generated header: it fails at build time, on the commit that
    // introduces the variant.
    // =====================================================================

    #[test]
    fn ffi_dtype_enum_mirrors_every_core_dtype_variant() {
        use tensogram::Dtype;
        const ALL: [Dtype; 15] = [
            Dtype::Float16,
            Dtype::Bfloat16,
            Dtype::Float32,
            Dtype::Float64,
            Dtype::Complex64,
            Dtype::Complex128,
            Dtype::Int8,
            Dtype::Int16,
            Dtype::Int32,
            Dtype::Int64,
            Dtype::Uint8,
            Dtype::Uint16,
            Dtype::Uint32,
            Dtype::Uint64,
            Dtype::Bitmask,
        ];
        for core in ALL {
            let expected = match core {
                Dtype::Float16 => super::TgmDtype::Float16,
                Dtype::Bfloat16 => super::TgmDtype::Bfloat16,
                Dtype::Float32 => super::TgmDtype::Float32,
                Dtype::Float64 => super::TgmDtype::Float64,
                Dtype::Complex64 => super::TgmDtype::Complex64,
                Dtype::Complex128 => super::TgmDtype::Complex128,
                Dtype::Int8 => super::TgmDtype::Int8,
                Dtype::Int16 => super::TgmDtype::Int16,
                Dtype::Int32 => super::TgmDtype::Int32,
                Dtype::Int64 => super::TgmDtype::Int64,
                Dtype::Uint8 => super::TgmDtype::Uint8,
                Dtype::Uint16 => super::TgmDtype::Uint16,
                Dtype::Uint32 => super::TgmDtype::Uint32,
                Dtype::Uint64 => super::TgmDtype::Uint64,
                Dtype::Bitmask => super::TgmDtype::Bitmask,
            };
            assert_eq!(super::TgmDtype::from(core), expected, "{core}");
        }

        // The mapping is injective: 15 core variants, 15 distinct C codes,
        // densely numbered from 0 in core declaration order.
        let codes: Vec<i32> = ALL
            .iter()
            .map(|d| super::TgmDtype::from(*d) as i32)
            .collect();
        assert_eq!(codes, (0..15).collect::<Vec<i32>>());
        // Frozen ABI values — the C++ / Fortran mirrors hard-code them.
        assert_eq!(super::TgmDtype::Float16 as i32, 0);
        assert_eq!(super::TgmDtype::Bitmask as i32, 14);
    }

    #[test]
    fn ffi_byte_order_enum_mirrors_every_core_variant() {
        use tensogram::ByteOrder;
        for core in [ByteOrder::Little, ByteOrder::Big] {
            let expected = match core {
                ByteOrder::Little => super::TgmByteOrder::Little,
                ByteOrder::Big => super::TgmByteOrder::Big,
            };
            assert_eq!(super::TgmByteOrder::from(core), expected, "{core:?}");
        }
        assert_eq!(super::TgmByteOrder::Little as i32, 0);
        assert_eq!(super::TgmByteOrder::Big as i32, 1);
    }

    #[test]
    fn ffi_aggregate_hash_policy_enum_mirrors_every_core_variant() {
        use tensogram::AggregateHashPolicy as Core;
        for core in [
            Core::Auto,
            Core::None,
            Core::Header,
            Core::Footer,
            Core::Both,
        ] {
            let c = match core {
                Core::Auto => super::TgmAggregateHashPolicy::Auto,
                Core::None => super::TgmAggregateHashPolicy::None,
                Core::Header => super::TgmAggregateHashPolicy::Header,
                Core::Footer => super::TgmAggregateHashPolicy::Footer,
                Core::Both => super::TgmAggregateHashPolicy::Both,
            };
            assert_eq!(Core::from(c), core, "{core:?} must round-trip");
        }
        assert_eq!(super::TgmAggregateHashPolicy::Auto as i32, 0);
        assert_eq!(super::TgmAggregateHashPolicy::Both as i32, 4);
        // `Auto` is the zero value, so a zero-initialised C struct means
        // "let the encoder decide" — the same default the Rust API has.
        assert_eq!(
            Core::from(super::TgmAggregateHashPolicy::Auto),
            Core::default()
        );
    }

    #[test]
    fn ffi_compression_backend_enum_mirrors_every_core_variant() {
        use tensogram::CompressionBackend as Core;
        for core in [Core::Auto, Core::Ffi, Core::Pure] {
            let c = match core {
                Core::Auto => super::TgmCompressionBackend::Auto,
                Core::Ffi => super::TgmCompressionBackend::Ffi,
                Core::Pure => super::TgmCompressionBackend::Pure,
            };
            assert_eq!(Core::from(c), core, "{core:?} must round-trip");
        }
        assert_eq!(super::TgmCompressionBackend::Auto as i32, 0);
        assert_eq!(super::TgmCompressionBackend::Pure as i32, 2);
        assert_eq!(
            Core::from(super::TgmCompressionBackend::Auto),
            Core::default(),
            "zero-initialised C structs get the library default"
        );
    }

    // ── typed accessors: tgm_object_dtype_enum / tgm_object_byte_order_enum ──

    /// Encode one 8-element object per supplied descriptor spec and decode
    /// the message back through the C API, so the typed accessors are
    /// exercised against a real decoded message.
    fn decode_objects_via_ffi(
        specs: &[(tensogram::Dtype, tensogram::ByteOrder)],
    ) -> *mut super::TgmMessage {
        const N: usize = 8;
        let descs: Vec<DataObjectDescriptor> = specs
            .iter()
            .map(|(dtype, byte_order)| DataObjectDescriptor {
                obj_type: "ntensor".to_string(),
                ndim: 1,
                shape: vec![N as u64],
                strides: vec![1],
                dtype: *dtype,
                byte_order: *byte_order,
                encoding: "none".to_string(),
                filter: "none".to_string(),
                compression: "none".to_string(),
                params: BTreeMap::new(),
                masks: None,
            })
            .collect();
        // A bitmask packs one bit per element; everything else is dense.
        let datas: Vec<Vec<u8>> = specs
            .iter()
            .map(|(dtype, _)| match dtype {
                tensogram::Dtype::Bitmask => vec![0u8; N.div_ceil(8)],
                other => vec![0u8; N * other.byte_width()],
            })
            .collect();
        let pairs: Vec<(&DataObjectDescriptor, &[u8])> = descs
            .iter()
            .zip(datas.iter())
            .map(|(d, v)| (d, v.as_slice()))
            .collect();
        let msg = encode(
            &GlobalMetadata::default(),
            &pairs,
            &EncodeOptions::default(),
        )
        .expect("encode fixture");

        let mut out: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_decode(msg.as_ptr(), msg.len(), 0, 0, 0, &mut out);
        assert!(matches!(err, super::TgmError::Ok), "decode fixture");
        out
    }

    /// The string a getter returned, or `None` for the NULL that marks an
    /// invalid handle / index.
    fn cstr_opt(p: *const c_char) -> Option<String> {
        if p.is_null() {
            None
        } else {
            Some(
                unsafe { CStr::from_ptr(p) }
                    .to_str()
                    .expect("valid UTF-8")
                    .to_string(),
            )
        }
    }

    #[test]
    fn ffi_object_dtype_enum_agrees_with_the_string_getter_for_every_dtype() {
        use tensogram::Dtype;
        let all = [
            Dtype::Float16,
            Dtype::Bfloat16,
            Dtype::Float32,
            Dtype::Float64,
            Dtype::Complex64,
            Dtype::Complex128,
            Dtype::Int8,
            Dtype::Int16,
            Dtype::Int32,
            Dtype::Int64,
            Dtype::Uint8,
            Dtype::Uint16,
            Dtype::Uint32,
            Dtype::Uint64,
            Dtype::Bitmask,
        ];
        let specs: Vec<_> = all
            .iter()
            .map(|d| (*d, tensogram::ByteOrder::native()))
            .collect();
        let msg = decode_objects_via_ffi(&specs);
        assert_eq!(super::tgm_message_num_objects(msg), all.len());

        for (i, dtype) in all.iter().enumerate() {
            let via_enum = super::tgm_object_dtype_enum(msg, i);
            let via_string = cstr_opt(super::tgm_object_dtype(msg, i)).expect("string getter");
            assert_eq!(
                via_enum,
                super::TgmDtype::from(*dtype),
                "object {i}: {dtype} decoded to the wrong code"
            );
            // The two getters describe the same object: the string getter
            // is `Dtype::to_string()`, so it must name the enum's variant.
            assert_eq!(
                via_string,
                dtype.to_string(),
                "object {i}: string getter drifted"
            );
        }
        super::tgm_message_free(msg);
    }

    #[test]
    fn ffi_object_byte_order_enum_agrees_with_the_string_getter() {
        use tensogram::{ByteOrder, Dtype};
        let specs = [
            (Dtype::Uint8, ByteOrder::Little),
            (Dtype::Uint8, ByteOrder::Big),
        ];
        let msg = decode_objects_via_ffi(&specs);
        for (i, (_, order)) in specs.iter().enumerate() {
            let via_enum = super::tgm_object_byte_order_enum(msg, i);
            let via_string = cstr_opt(super::tgm_object_byte_order(msg, i)).expect("string getter");
            assert_eq!(via_enum, super::TgmByteOrder::from(*order), "object {i}");
            let expected_string = match order {
                ByteOrder::Little => "little",
                ByteOrder::Big => "big",
            };
            assert_eq!(via_string, expected_string, "object {i}");
        }
        super::tgm_message_free(msg);
    }

    #[test]
    fn ffi_object_enum_accessors_are_null_and_out_of_bounds_safe() {
        let specs = [(tensogram::Dtype::Float32, tensogram::ByteOrder::native())];
        let msg = decode_objects_via_ffi(&specs);
        let n = super::tgm_message_num_objects(msg);
        assert_eq!(n, 1);

        let msg_const: *const super::TgmMessage = msg;
        for (handle, index) in [
            (msg_const, n),          // first out-of-range index
            (msg_const, usize::MAX), // wildly out of range
            (ptr::null(), 0),        // NULL handle
            (ptr::null(), 4_096),    // both wrong
        ] {
            // The documented fallback is the zero-valued variant …
            assert_eq!(
                super::tgm_object_dtype_enum(handle, index),
                super::TgmDtype::Float16
            );
            assert_eq!(
                super::tgm_object_byte_order_enum(handle, index),
                super::TgmByteOrder::Little
            );
            // … and the reason is always reported, while the paired string
            // getter returns NULL — the unambiguous way to bounds-check.
            assert!(!super::tgm_last_error().is_null());
            assert!(cstr_opt(super::tgm_object_dtype(handle, index)).is_none());
            assert!(cstr_opt(super::tgm_object_byte_order(handle, index)).is_none());
        }
        super::tgm_message_free(msg);
    }

    // =====================================================================
    // TgmEncodeOptions and the entry points that take it.
    //
    // Encoded messages embed a fresh UUID and timestamp in their reserved
    // provenance metadata, so "same options ⇒ same output" is asserted
    // structurally — identical frame sequences and identical decoded
    // payloads — never by byte equality.
    // =====================================================================

    /// A `TgmEncodeOptions` holding nothing but defaults: no hash, `AUTO`
    /// placement, `AUTO` backend, non-finite values rejected, every method
    /// string NULL and the negative "use the library default" threshold.
    fn blank_encode_options() -> super::TgmEncodeOptions {
        super::TgmEncodeOptions {
            hash: ptr::null(),
            aggregate_hash: super::TgmAggregateHashPolicy::Auto as i32,
            compression_backend: super::TgmCompressionBackend::Auto as i32,
            allow_nan: false,
            allow_inf: false,
            nan_mask_method: ptr::null(),
            pos_inf_mask_method: ptr::null(),
            neg_inf_mask_method: ptr::null(),
            small_mask_threshold_bytes: -1,
        }
    }

    /// One-object encode JSON with a caller-chosen compression stage.
    fn encode_json_with_compression(n: usize, compression: &str) -> CString {
        CString::new(format!(
            r#"{{"descriptors":[{{"type":"ntensor","ndim":1,"shape":[{n}],"strides":[1],"dtype":"float32","byte_order":"{bo}","encoding":"none","filter":"none","compression":"{compression}"}}]}}"#,
            bo = if cfg!(target_endian = "little") {
                "little"
            } else {
                "big"
            },
        ))
        .unwrap()
    }

    /// Encode `values` through `tgm_encode_with_encode_options`, returning
    /// the raw error code and (on success) the message bytes.
    fn encode_with_encode_options(
        values: &[f32],
        compression: &str,
        opts: *const super::TgmEncodeOptions,
    ) -> (super::TgmError, Vec<u8>) {
        let json = encode_json_with_compression(values.len(), compression);
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let data_ptr: *const u8 = data.as_ptr();
        let data_len: usize = data.len();
        let mut out = zeroed_bytes();
        let err = super::tgm_encode_with_encode_options(
            json.as_ptr(),
            &data_ptr as *const *const u8,
            &data_len as *const usize,
            1,
            0,
            opts,
            &mut out,
        );
        if matches!(err, super::TgmError::Ok) {
            (err, take_bytes(out))
        } else {
            (err, Vec::new())
        }
    }

    /// The frame types of `msg`, in order, via the C frame walker.
    fn ffi_frame_type_sequence(msg: &[u8]) -> Vec<super::TgmFrameType> {
        ffi_collect_frames(msg)
            .iter()
            .map(|f| f.frame_type)
            .collect()
    }

    /// The single object's decoded f32 payload, via the C decode API.
    fn ffi_decode_f32s(msg: &[u8]) -> Vec<f32> {
        let mut handle: *mut super::TgmMessage = ptr::null_mut();
        let err = super::tgm_decode(msg.as_ptr(), msg.len(), 1, 0, 0, &mut handle);
        assert!(matches!(err, super::TgmError::Ok), "decode failed: {err:?}");
        let mut len = 0usize;
        let data = super::tgm_object_data(handle, 0, &mut len);
        let out: Vec<f32> = unsafe { slice::from_raw_parts(data, len) }
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_ne_bytes(*c))
            .collect();
        super::tgm_message_free(handle);
        out
    }

    #[test]
    fn ffi_encode_with_encode_options_null_matches_the_existing_default_encode() {
        let values = [1.0f32, 2.0, 3.0, 4.0];
        let baseline = ffi_encode_single_f32_tensor(&values, "");
        let (err, with_opts) = encode_with_encode_options(&values, "none", ptr::null());
        assert!(matches!(err, super::TgmError::Ok));

        assert_eq!(
            ffi_frame_type_sequence(&with_opts),
            ffi_frame_type_sequence(&baseline),
            "NULL options must reproduce tgm_encode's default frame layout"
        );
        assert_eq!(ffi_decode_f32s(&with_opts), values.to_vec());

        // An all-defaults struct is the same thing as NULL.
        let blank = blank_encode_options();
        let (err, explicit) = encode_with_encode_options(&values, "none", &blank);
        assert!(matches!(err, super::TgmError::Ok));
        assert_eq!(
            ffi_frame_type_sequence(&explicit),
            ffi_frame_type_sequence(&baseline)
        );
    }

    #[test]
    fn ffi_encode_with_encode_options_hash_field_turns_hashing_on() {
        let values = [1.0f32, 2.0];
        let mut opts = blank_encode_options();
        let (err, unhashed) = encode_with_encode_options(&values, "none", &opts);
        assert!(matches!(err, super::TgmError::Ok));

        let algo = CString::new("xxh3").unwrap();
        opts.hash = algo.as_ptr();
        let (err, hashed) = encode_with_encode_options(&values, "none", &opts);
        assert!(matches!(err, super::TgmError::Ok));

        let header_of = |msg: &[u8]| {
            let mut h = blank_message_header();
            assert!(matches!(
                super::tgm_message_header(msg.as_ptr(), msg.len(), &mut h),
                super::TgmError::Ok
            ));
            h
        };
        assert!(!header_of(&unhashed).has_hashes_present, "NULL hash is off");
        assert!(
            header_of(&hashed).has_hashes_present,
            "\"xxh3\" turns it on"
        );
        assert_eq!(ffi_decode_f32s(&hashed), values.to_vec());
    }

    #[test]
    fn ffi_encode_with_encode_options_aggregate_policy_places_the_hash_frames() {
        use super::TgmAggregateHashPolicy as Policy;
        use super::TgmFrameType::{FooterHash, HeaderHash};
        let values = [1.0f32, 2.0, 3.0];
        let algo = CString::new("xxh3").unwrap();

        // (policy, expects a header hash frame, expects a footer hash frame)
        for (policy, want_header, want_footer) in [
            (Policy::Auto, true, false),
            (Policy::None, false, false),
            (Policy::Header, true, false),
            (Policy::Footer, false, true),
            (Policy::Both, true, true),
        ] {
            let mut opts = blank_encode_options();
            opts.hash = algo.as_ptr();
            opts.aggregate_hash = policy as i32;
            let (err, msg) = encode_with_encode_options(&values, "none", &opts);
            assert!(matches!(err, super::TgmError::Ok), "{policy:?}");

            // Verified with the frame walker: the aggregate hash frames are
            // exactly where the policy says they should be.
            let frames = ffi_frame_type_sequence(&msg);
            assert_eq!(
                frames.contains(&HeaderHash),
                want_header,
                "{policy:?}: header hash frame, got {frames:?}"
            );
            assert_eq!(
                frames.contains(&FooterHash),
                want_footer,
                "{policy:?}: footer hash frame, got {frames:?}"
            );
            assert_eq!(ffi_decode_f32s(&msg), values.to_vec(), "{policy:?}");
        }
    }

    #[test]
    fn ffi_encode_with_encode_options_carries_the_mask_fields() {
        let values = [1.0f32, f32::NAN, 3.0];

        // The default reject policy is unchanged.
        let (err, _) = encode_with_encode_options(&values, "none", ptr::null());
        assert!(
            matches!(err, super::TgmError::Encoding),
            "NaN is rejected by default, got {err:?}"
        );

        // allow_nan + an explicit mask method get through to the encoder.
        let method = CString::new("rle").unwrap();
        let mut opts = blank_encode_options();
        opts.allow_nan = true;
        opts.nan_mask_method = method.as_ptr();
        opts.small_mask_threshold_bytes = 0; // disable the small-mask fallback
        let (err, msg) = encode_with_encode_options(&values, "none", &opts);
        assert!(matches!(err, super::TgmError::Ok), "{err:?}");
        let decoded = ffi_decode_f32s(&msg);
        assert!(decoded[1].is_nan(), "the NaN came back: {decoded:?}");
        assert_eq!([decoded[0], decoded[2]], [1.0, 3.0]);
    }

    #[test]
    fn ffi_encode_with_encode_options_selects_the_compression_backend() {
        use super::TgmCompressionBackend as Backend;
        let values = [1.0f32, 2.0, 3.0, 4.0];
        for backend in [Backend::Auto, Backend::Ffi, Backend::Pure] {
            let mut opts = blank_encode_options();
            opts.compression_backend = backend as i32;
            let (err, msg) = encode_with_encode_options(&values, "zstd", &opts);
            assert!(matches!(err, super::TgmError::Ok), "{backend:?}: {err:?}");
            assert_eq!(
                ffi_decode_f32s(&msg),
                values.to_vec(),
                "{backend:?} must produce a decodable message"
            );
        }
    }

    #[test]
    fn ffi_encode_with_encode_options_rejects_bad_names_and_null_args() {
        let values = [1.0f32];

        let bad_hash = CString::new("md5").unwrap();
        let mut opts = blank_encode_options();
        opts.hash = bad_hash.as_ptr();
        let (err, _) = encode_with_encode_options(&values, "none", &opts);
        assert!(matches!(err, super::TgmError::InvalidArg), "{err:?}");

        let bad_method = CString::new("definitely-not-a-method").unwrap();
        let mut opts = blank_encode_options();
        opts.nan_mask_method = bad_method.as_ptr();
        let (err, _) = encode_with_encode_options(&values, "none", &opts);
        assert!(matches!(err, super::TgmError::InvalidArg), "{err:?}");
        assert!(!super::tgm_last_error().is_null());

        // NULL metadata / out are rejected exactly like tgm_encode's.
        let mut out = zeroed_bytes();
        let err = super::tgm_encode_with_encode_options(
            ptr::null(),
            ptr::null(),
            ptr::null(),
            0,
            0,
            ptr::null(),
            &mut out,
        );
        assert!(matches!(err, super::TgmError::InvalidArg));
        let json = encode_json_with_compression(1, "none");
        let err = super::tgm_encode_with_encode_options(
            json.as_ptr(),
            ptr::null(),
            ptr::null(),
            0,
            0,
            ptr::null(),
            ptr::null_mut(),
        );
        assert!(matches!(err, super::TgmError::InvalidArg));
    }

    /// Read message `index` out of an open file and return its raw bytes.
    fn ffi_read_message(file: *mut super::TgmFile, index: usize) -> Vec<u8> {
        let mut raw = zeroed_bytes();
        let err = super::tgm_file_read_message(file, index, &mut raw);
        assert!(matches!(err, super::TgmError::Ok), "read {index}: {err:?}");
        take_bytes(raw)
    }

    #[test]
    fn ffi_file_append_with_encode_options_round_trips_and_places_frames() {
        use super::TgmFrameType::{FooterHash, HeaderHash};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("append_encode_options.tgm");
        let c_path = CString::new(path.to_str().unwrap()).unwrap();

        let mut file: *mut super::TgmFile = ptr::null_mut();
        assert!(matches!(
            super::tgm_file_create(c_path.as_ptr(), &mut file),
            super::TgmError::Ok
        ));

        let values = [5.0f32, 6.0, 7.0];
        let json = encode_json_with_compression(values.len(), "none");
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let data_ptr: *const u8 = data.as_ptr();
        let data_len: usize = data.len();

        // Message 0: NULL options => the current defaults (no hashing).
        let err = super::tgm_file_append_with_encode_options(
            file,
            json.as_ptr(),
            &data_ptr as *const *const u8,
            &data_len as *const usize,
            1,
            0,
            ptr::null(),
        );
        assert!(matches!(err, super::TgmError::Ok), "{err:?}");

        // Message 1: hashed, with the aggregate frame written at both ends.
        let algo = CString::new("xxh3").unwrap();
        let mut opts = blank_encode_options();
        opts.hash = algo.as_ptr();
        opts.aggregate_hash = super::TgmAggregateHashPolicy::Both as i32;
        let err = super::tgm_file_append_with_encode_options(
            file,
            json.as_ptr(),
            &data_ptr as *const *const u8,
            &data_len as *const usize,
            1,
            0,
            &opts,
        );
        assert!(matches!(err, super::TgmError::Ok), "{err:?}");
        super::tgm_file_close(file);

        let mut file: *mut super::TgmFile = ptr::null_mut();
        assert!(matches!(
            super::tgm_file_open(c_path.as_ptr(), &mut file),
            super::TgmError::Ok
        ));
        let mut count = 0usize;
        assert!(matches!(
            super::tgm_file_message_count(file, &mut count),
            super::TgmError::Ok
        ));
        assert_eq!(count, 2);

        let defaults = ffi_frame_type_sequence(&ffi_read_message(file, 0));
        assert!(!defaults.contains(&HeaderHash), "{defaults:?}");
        assert!(!defaults.contains(&FooterHash), "{defaults:?}");

        let both = ffi_frame_type_sequence(&ffi_read_message(file, 1));
        assert!(both.contains(&HeaderHash), "{both:?}");
        assert!(both.contains(&FooterHash), "{both:?}");

        for index in 0..2 {
            assert_eq!(
                ffi_decode_f32s(&ffi_read_message(file, index)),
                values.to_vec(),
                "message {index}"
            );
        }
        super::tgm_file_close(file);
    }

    #[test]
    fn ffi_file_append_with_encode_options_rejects_null_args() {
        let err = super::tgm_file_append_with_encode_options(
            ptr::null_mut(),
            ptr::null(),
            ptr::null(),
            ptr::null(),
            0,
            0,
            ptr::null(),
        );
        assert!(matches!(err, super::TgmError::InvalidArg));

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("append_null_json.tgm");
        let c_path = CString::new(path.to_str().unwrap()).unwrap();
        let mut file: *mut super::TgmFile = ptr::null_mut();
        assert!(matches!(
            super::tgm_file_create(c_path.as_ptr(), &mut file),
            super::TgmError::Ok
        ));
        let err = super::tgm_file_append_with_encode_options(
            file,
            ptr::null(),
            ptr::null(),
            ptr::null(),
            0,
            0,
            ptr::null(),
        );
        assert!(matches!(err, super::TgmError::InvalidArg));
        super::tgm_file_close(file);
    }

    /// Stream `values` as one object into `path` with the given options.
    fn stream_one_object(
        path: &std::path::Path,
        values: &[f32],
        opts: *const super::TgmEncodeOptions,
    ) -> super::TgmError {
        let c_path = CString::new(path.to_str().unwrap()).unwrap();
        let meta = CString::new(r#"{"descriptors":[]}"#).unwrap();
        let mut enc: *mut super::TgmStreamingEncoder = ptr::null_mut();
        let err = super::tgm_streaming_encoder_create_with_encode_options(
            c_path.as_ptr(),
            meta.as_ptr(),
            0,
            opts,
            &mut enc,
        );
        if !matches!(err, super::TgmError::Ok) {
            assert!(enc.is_null(), "no handle on failure");
            return err;
        }
        let desc = CString::new(format!(
            r#"{{"type":"ntensor","ndim":1,"shape":[{n}],"strides":[1],"dtype":"float32","byte_order":"{bo}","encoding":"none","filter":"none","compression":"none"}}"#,
            n = values.len(),
            bo = if cfg!(target_endian = "little") { "little" } else { "big" },
        ))
        .unwrap();
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        assert!(matches!(
            super::tgm_streaming_encoder_write(enc, desc.as_ptr(), data.as_ptr(), data.len()),
            super::TgmError::Ok
        ));
        assert!(matches!(
            super::tgm_streaming_encoder_finish(enc),
            super::TgmError::Ok
        ));
        super::tgm_streaming_encoder_free(enc);
        super::TgmError::Ok
    }

    #[test]
    fn ffi_streaming_encoder_create_with_encode_options_round_trips() {
        use super::TgmFrameType::{FooterHash, HeaderHash};
        let dir = tempfile::tempdir().unwrap();
        let values = [11.0f32, 22.0];

        // NULL options => today's defaults.
        let defaults_path = dir.path().join("stream_defaults.tgm");
        assert!(matches!(
            stream_one_object(&defaults_path, &values, ptr::null()),
            super::TgmError::Ok
        ));
        let raw = std::fs::read(&defaults_path).unwrap();
        let frames = ffi_frame_type_sequence(&raw);
        assert!(!frames.contains(&HeaderHash), "{frames:?}");
        assert!(!frames.contains(&FooterHash), "{frames:?}");
        assert_eq!(ffi_decode_f32s(&raw), values.to_vec());

        // Explicit footer placement is what streaming supports.
        let algo = CString::new("xxh3").unwrap();
        let mut opts = blank_encode_options();
        opts.hash = algo.as_ptr();
        opts.aggregate_hash = super::TgmAggregateHashPolicy::Footer as i32;
        let footer_path = dir.path().join("stream_footer.tgm");
        assert!(matches!(
            stream_one_object(&footer_path, &values, &opts),
            super::TgmError::Ok
        ));
        let raw = std::fs::read(&footer_path).unwrap();
        let frames = ffi_frame_type_sequence(&raw);
        assert!(frames.contains(&FooterHash), "{frames:?}");
        assert!(
            !frames.contains(&HeaderHash),
            "streaming never writes a header hash: {frames:?}"
        );
        assert_eq!(ffi_decode_f32s(&raw), values.to_vec());
    }

    #[test]
    fn ffi_streaming_encoder_create_with_encode_options_rejects_header_placements() {
        let dir = tempfile::tempdir().unwrap();
        let algo = CString::new("xxh3").unwrap();
        for policy in [
            super::TgmAggregateHashPolicy::Header,
            super::TgmAggregateHashPolicy::Both,
        ] {
            let mut opts = blank_encode_options();
            opts.hash = algo.as_ptr();
            opts.aggregate_hash = policy as i32;
            let path = dir.path().join(format!("stream_reject_{policy:?}.tgm"));
            let err = stream_one_object(&path, &[1.0f32], &opts);
            assert!(
                matches!(err, super::TgmError::Encoding),
                "{policy:?} must be rejected, got {err:?}"
            );
            let msg = unsafe { CStr::from_ptr(super::tgm_last_error()) }
                .to_str()
                .unwrap();
            assert!(msg.contains("streaming"), "{policy:?}: {msg}");
        }
    }

    #[test]
    fn ffi_streaming_encoder_create_with_encode_options_rejects_null_args() {
        let mut enc: *mut super::TgmStreamingEncoder = ptr::null_mut();
        let meta = CString::new(r#"{"descriptors":[]}"#).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = CString::new(dir.path().join("nope.tgm").to_str().unwrap()).unwrap();

        assert!(matches!(
            super::tgm_streaming_encoder_create_with_encode_options(
                ptr::null(),
                meta.as_ptr(),
                0,
                ptr::null(),
                &mut enc
            ),
            super::TgmError::InvalidArg
        ));
        assert!(matches!(
            super::tgm_streaming_encoder_create_with_encode_options(
                path.as_ptr(),
                ptr::null(),
                0,
                ptr::null(),
                &mut enc
            ),
            super::TgmError::InvalidArg
        ));
        assert!(matches!(
            super::tgm_streaming_encoder_create_with_encode_options(
                path.as_ptr(),
                meta.as_ptr(),
                0,
                ptr::null(),
                ptr::null_mut()
            ),
            super::TgmError::InvalidArg
        ));
        assert!(enc.is_null());
    }

    // ── values that C passes in ──────────────────────────────────────

    #[test]
    fn ffi_unknown_mask_kind_is_an_invalid_argument() {
        let msg = encode_masked_f32(&[1.0, f32::NAN], true, false);
        type Decode = extern "C" fn(
            *const u8,
            usize,
            i32,
            u32,
            i32,
            *mut *mut super::TgmMessage,
        ) -> super::TgmError;
        // With masks retained and without.
        for decode in [super::tgm_decode_with_masks as Decode, super::tgm_decode] {
            let mut out: *mut super::TgmMessage = ptr::null_mut();
            let err = decode(msg.as_ptr(), msg.len(), 0, 0, 0, &mut out);
            assert!(matches!(err, super::TgmError::Ok));
            for kind in [-1, 3, i32::MAX] {
                super::clear_last_error();
                let mask = super::tgm_object_mask(out, 0, kind);
                assert!(mask.data.is_null() && mask.len == 0);
                let text = last_error_text();
                assert!(
                    text.contains("kind") && text.contains(&kind.to_string()),
                    "{text:?} should name the argument and the value"
                );
            }
            super::tgm_message_free(out);
        }
    }

    #[test]
    fn ffi_unknown_encode_option_values_are_invalid_arguments() {
        type Spoil = fn(&mut super::TgmEncodeOptions, i32);
        let cases: [(&str, Spoil, [i32; 2]); 2] = [
            (
                "options->aggregate_hash",
                |o, v| o.aggregate_hash = v,
                [-1, 5],
            ),
            (
                "options->compression_backend",
                |o, v| o.compression_backend = v,
                [-1, 3],
            ),
        ];
        let dir = tempfile::tempdir().unwrap();
        let path = CString::new(dir.path().join("never.tgm").to_str().unwrap()).unwrap();
        let existing = CString::new(dir.path().join("file.tgm").to_str().unwrap()).unwrap();
        let mut file: *mut super::TgmFile = ptr::null_mut();
        assert!(matches!(
            super::tgm_file_create(existing.as_ptr(), &mut file),
            super::TgmError::Ok
        ));
        let data = [0u8; 8];
        let data_ptr = data.as_ptr();
        let data_len = data.len();
        let json = encode_json_with_compression(2, "none");
        let meta = CString::new("{}").unwrap();

        for (name, spoil, values) in cases {
            for value in values {
                let mut opts = blank_encode_options();
                spoil(&mut opts, value);
                let check = |err: super::TgmError| {
                    assert_rejected(err, name);
                    assert!(last_error_text().contains(&value.to_string()));
                };

                check(encode_with_encode_options(&[1.0, 2.0], "none", &opts).0);

                let mut enc: *mut super::TgmStreamingEncoder = ptr::null_mut();
                check(super::tgm_streaming_encoder_create_with_encode_options(
                    path.as_ptr(),
                    meta.as_ptr(),
                    0,
                    &opts,
                    &mut enc,
                ));
                assert!(enc.is_null());
                assert!(!dir.path().join("never.tgm").exists());

                check(super::tgm_file_append_with_encode_options(
                    file,
                    json.as_ptr(),
                    &data_ptr,
                    &data_len,
                    1,
                    0,
                    &opts,
                ));
            }
        }
        super::tgm_file_close(file);
    }

    #[test]
    fn ffi_frame_has_hash_needs_only_the_flags() {
        // C may hand in a struct it filled itself, whatever its frame type.
        let mut frame = std::mem::MaybeUninit::<super::TgmFrame>::zeroed();
        let p = frame.as_mut_ptr();
        unsafe {
            ptr::addr_of_mut!((*p).flags).write(tensogram::wire::FrameFlags::HASH_PRESENT);
        }
        assert!(super::tgm_frame_has_hash(p));
    }

    // ── slices built from C pointers ─────────────────────────────────

    fn assert_rejected(err: super::TgmError, needle: &str) {
        assert!(matches!(err, super::TgmError::InvalidArg), "got {err:?}");
        let msg = last_error_text();
        assert!(msg.contains(needle), "{msg:?} should name {needle:?}");
    }

    #[test]
    fn ffi_byte_lengths_over_isize_max_are_rejected() {
        let buf = [0u8; 8];
        let p = buf.as_ptr();
        let huge = isize::MAX as usize + 1;
        let mut bytes = zeroed_bytes();
        let mut msg: *mut super::TgmMessage = ptr::null_mut();
        let mut meta: *mut super::TgmMetadata = ptr::null_mut();
        let mut scan: *mut super::TgmScanResult = ptr::null_mut();
        let mut buffers: *mut super::TgmBufferIter = ptr::null_mut();
        let mut objects: *mut super::TgmObjectIter = ptr::null_mut();
        let mut header = blank_message_header();
        let mut count = 0usize;

        assert_rejected(super::tgm_decode(p, huge, 0, 0, 0, &mut msg), "buf");
        assert_rejected(
            super::tgm_decode_with_options(p, huge, 0, 0, 0, ptr::null(), &mut msg),
            "buf",
        );
        assert_rejected(
            super::tgm_decode_with_masks(p, huge, 0, 0, 0, &mut msg),
            "buf",
        );
        assert_rejected(super::tgm_decode_metadata(p, huge, &mut meta), "buf");
        assert_rejected(
            super::tgm_decode_object(p, huge, 0, 0, 0, 0, &mut msg),
            "buf",
        );
        assert_rejected(
            super::tgm_decode_range(
                p,
                huge,
                0,
                ptr::null(),
                ptr::null(),
                0,
                0,
                0,
                1,
                &mut bytes,
                &mut count,
            ),
            "buf",
        );
        assert_rejected(super::tgm_scan(p, huge, &mut scan), "buf");
        assert_rejected(
            super::tgm_scan_with_options(p, huge, ptr::null(), &mut scan),
            "buf",
        );
        assert_rejected(
            super::tgm_data_object_inline_hashes(p, huge, &mut bytes),
            "buf",
        );
        assert_rejected(super::tgm_buffer_iter_create(p, huge, &mut buffers), "buf");
        assert_rejected(
            super::tgm_object_iter_create(p, huge, 0, 0, &mut objects),
            "buf",
        );
        assert_rejected(super::tgm_message_header(p, huge, &mut header), "msg");
        assert_rejected(
            super::tgm_compute_hash(p, huge, ptr::null(), &mut bytes),
            "data",
        );
        assert_rejected(
            super::tgm_validate(p, huge, ptr::null(), 0, &mut bytes),
            "buf",
        );
        assert_rejected(
            super::tgm_validate_buffer(p, huge, ptr::null(), 0, &mut bytes),
            "buf",
        );

        super::clear_last_error();
        assert!(super::tgm_frame_iter_create(p, huge).is_null());
        assert!(last_error_text().contains("msg"));
        super::clear_last_error();
        assert!(!super::tgm_verify_canonical_cbor(p, huge));
        assert!(last_error_text().contains("cbor"));

        let dir = tempfile::tempdir().unwrap();
        let path = CString::new(dir.path().join("big.tgm").to_str().unwrap()).unwrap();
        let mut file: *mut super::TgmFile = ptr::null_mut();
        assert!(matches!(
            super::tgm_file_create(path.as_ptr(), &mut file),
            super::TgmError::Ok
        ));
        assert_rejected(super::tgm_file_append_raw(file, p, huge), "buf");
        super::tgm_file_close(file);

        let meta_json = CString::new("{}").unwrap();
        let mut enc: *mut super::TgmStreamingEncoder = ptr::null_mut();
        assert!(matches!(
            super::tgm_streaming_encoder_create(
                path.as_ptr(),
                meta_json.as_ptr(),
                ptr::null(),
                0,
                &mut enc
            ),
            super::TgmError::Ok
        ));
        let desc = CString::new(
            r#"{"type":"ntensor","ndim":1,"shape":[2],"strides":[1],"dtype":"float32","byte_order":"little","encoding":"none","filter":"none","compression":"none"}"#,
        )
        .unwrap();
        assert_rejected(
            super::tgm_streaming_encoder_write(enc, desc.as_ptr(), p, huge),
            "data",
        );
        assert_rejected(
            super::tgm_streaming_encoder_write_pre_encoded(enc, desc.as_ptr(), p, huge),
            "data",
        );
        super::tgm_streaming_encoder_free(enc);

        let data_ptr = p;
        let data_len = huge;
        let json = encode_json_with_compression(2, "none");
        assert_rejected(
            super::tgm_encode(
                json.as_ptr(),
                &data_ptr,
                &data_len,
                1,
                ptr::null(),
                0,
                &mut bytes,
            ),
            "data_ptrs[0]",
        );
    }

    #[test]
    fn ffi_misaligned_typed_pointers_are_rejected() {
        // Eight-byte aligned storage, so that one byte in is misaligned for
        // every type wider than a byte.
        let storage = [0u64; 4];
        let off_by_one = unsafe { storage.as_ptr().cast::<u8>().add(1) };
        let numbers = off_by_one.cast::<u64>();
        let aligned = storage.as_ptr();
        let mut bytes = zeroed_bytes();
        let mut count = 0usize;

        let msg = encode_test_message();
        for (offsets, counts, name) in [
            (numbers, aligned, "ranges_offsets"),
            (aligned, numbers, "ranges_counts"),
        ] {
            assert_rejected(
                super::tgm_decode_range(
                    msg.as_ptr(),
                    msg.len(),
                    0,
                    offsets,
                    counts,
                    1,
                    0,
                    0,
                    1,
                    &mut bytes,
                    &mut count,
                ),
                name,
            );
        }

        let mut reference = 0.0f64;
        let mut scale = 0i32;
        assert_rejected(
            super::tgm_simple_packing_compute_params(
                off_by_one.cast::<f64>(),
                2,
                16,
                0,
                &mut reference,
                &mut scale,
            ),
            "values",
        );

        let json = encode_json_with_compression(2, "none");
        let data_ptr = aligned.cast::<u8>();
        let data_len = 8usize;
        assert_rejected(
            super::tgm_encode(
                json.as_ptr(),
                off_by_one.cast::<*const u8>(),
                &data_len,
                1,
                ptr::null(),
                0,
                &mut bytes,
            ),
            "data_ptrs",
        );
        assert_rejected(
            super::tgm_encode(
                json.as_ptr(),
                &data_ptr,
                off_by_one.cast::<usize>(),
                1,
                ptr::null(),
                0,
                &mut bytes,
            ),
            "data_lens",
        );

        let url = CString::new("http://localhost/x.tgm").unwrap();
        let mut file: *mut super::TgmFile = ptr::null_mut();
        assert_rejected(
            super::tgm_file_open_remote(
                url.as_ptr(),
                off_by_one.cast::<*const c_char>(),
                aligned.cast::<*const c_char>(),
                1,
                ptr::null(),
                &mut file,
            ),
            "keys",
        );
        assert!(file.is_null());
    }
}

/// Compute a hash of the given data.
/// Returns `TGM_ERROR_OK` on success, fills `out` with a `tgm_bytes_t`
/// containing the hex-encoded hash string (NOT null-terminated).
/// Free with `tgm_bytes_free`.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_compute_hash(
    data: *const u8,
    data_len: usize,
    algo: *const c_char,
    out: *mut TgmBytes,
) -> TgmError {
    if data.is_null() || out.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }

    // v3 has exactly one algorithm; the FFI accepts NULL, "xxh3" or
    // "none" through `parse_hash_algo`.  When the caller passes
    // "none" we still compute and return the xxh3 digest because
    // `tgm_compute_hash` is the standalone "compute a digest" entry
    // point — there is no "no hash" output for it; the only thing
    // strict-input gets us is rejecting bogus algorithm names like
    // "sha256" with a clear error.
    if !algo.is_null() {
        let s = match unsafe { CStr::from_ptr(algo) }.to_str() {
            Ok(s) => s,
            Err(_) => {
                set_last_error("invalid UTF-8 in algo");
                return TgmError::InvalidArg;
            }
        };
        if let Err(e) = parse_hash_name(Some(s)) {
            set_last_error(&e.to_string());
            return TgmError::InvalidArg;
        }
    }

    let input = match unsafe { c_arg_slice(data, data_len, "data") } {
        Ok(s) => s,
        Err(code) => return code,
    };
    let hex = tensogram::hash::compute_hash(input);
    // Rebuild via boxed slice to guarantee capacity == len for tgm_bytes_free.
    let mut bytes = hex.into_bytes().into_boxed_slice().into_vec();
    let result = TgmBytes {
        data: bytes.as_mut_ptr(),
        len: bytes.len(),
    };
    std::mem::forget(bytes);
    unsafe {
        *out = result;
    }
    TgmError::Ok
}

// ---------------------------------------------------------------------------
// Doctor: environment diagnostics
// ---------------------------------------------------------------------------

/// Run environment diagnostics and serialise the report as a JSON byte buffer.
///
/// The report mirrors `tensogram::doctor::run_diagnostics()` and the
/// `tensogram doctor` CLI subcommand.  Cross-language parity: the same
/// JSON shape is produced by the Python `tensogram.doctor()` and the
/// WASM `doctor()` exports — see `docs/src/cli/doctor.md` for the
/// schema.  The C FFI build does **not** run the GRIB or NetCDF
/// converter self-tests (those features are CLI-only), so the
/// `self_test` array covers only the core encode/decode pipeline plus
/// the codecs compiled into the dylib.
///
/// On success returns `TgmError::Ok` and fills `out` with a JSON
/// payload (UTF-8, NOT null-terminated).  Use `tgm_bytes_free` to
/// release it.  Callers can safely treat `out.data` as a `char*` of
/// length `out.len` and pass it to `json_loads` / `nlohmann::json::parse`
/// / equivalent.
///
/// On serialisation failure returns `TgmError::Encoding` and writes a
/// human-readable description retrievable via `tgm_last_error()`.
///
/// # Example
///
/// ```c
/// tgm_bytes_t report = {0};
/// if (tgm_doctor_to_json(&report) == TGM_ERROR_OK) {
///     fwrite(report.data, 1, report.len, stdout);
///     tgm_bytes_free(report);
/// }
/// ```
#[unsafe(no_mangle)]
pub extern "C" fn tgm_doctor_to_json(out: *mut TgmBytes) -> TgmError {
    if out.is_null() {
        set_last_error("null out pointer");
        return TgmError::InvalidArg;
    }

    let report = tensogram::doctor::run_diagnostics();
    let json = match serde_json::to_string(&report) {
        Ok(s) => s,
        Err(e) => {
            set_last_error(&format!("failed to serialise doctor report: {e}"));
            return TgmError::Encoding;
        }
    };

    // Rebuild via boxed slice to guarantee capacity == len for tgm_bytes_free.
    let mut bytes = json.into_bytes().into_boxed_slice().into_vec();
    let result = TgmBytes {
        data: bytes.as_mut_ptr(),
        len: bytes.len(),
    };
    std::mem::forget(bytes); // ownership transferred to C
    unsafe {
        *out = result;
    }
    TgmError::Ok
}

// ---------------------------------------------------------------------------
// Streaming encoder
// ---------------------------------------------------------------------------

/// Opaque handle for a streaming encoder that writes data objects progressively.
pub struct TgmStreamingEncoder {
    inner: Option<StreamingEncoder<std::io::BufWriter<std::fs::File>>>,
}

/// JSON used for streaming encoder creation — optional extra/base keys.
///
/// A legacy top-level `"version"` field is tolerated for pre-0.17
/// schema compatibility and routed into `_extra_` on encode, matching
/// the free-form contract of every other binding.  The wire-format
/// version itself lives in the preamble (see
/// `plans/WIRE_FORMAT.md` §3).
#[derive(serde::Deserialize)]
struct StreamingEncodeJson {
    #[serde(default)]
    version: Option<u16>,
    #[serde(default)]
    base: Vec<BTreeMap<String, serde_json::Value>>,
    #[serde(flatten)]
    extra: BTreeMap<String, serde_json::Value>,
}

/// Parse metadata JSON for the streaming encoder (no "descriptors" key).
pub(crate) fn parse_streaming_metadata_json(json_str: &str) -> Result<GlobalMetadata, String> {
    let parsed: StreamingEncodeJson =
        from_json_str(json_str).map_err(|e| format!("failed to parse metadata JSON: {e}"))?;

    let cbor_base: Vec<BTreeMap<String, ciborium::Value>> = parsed
        .base
        .into_iter()
        .map(|entry| {
            entry
                .into_iter()
                .map(|(k, v)| (k, json_to_cbor(v)))
                .collect()
        })
        .collect();

    // Validate: no _reserved_ keys in base entries (library-managed namespace)
    for (i, entry) in cbor_base.iter().enumerate() {
        if entry.contains_key(RESERVED_KEY) {
            return Err(format!(
                "base[{i}] must not contain '{RESERVED_KEY}' key — the encoder populates it"
            ));
        }
    }

    // Route explicit `_extra_` / legacy `version` under the shared
    // free-form merge rule.  Matches the `parse_encode_json` path and
    // the Python / TypeScript / Rust-core contract.
    let cbor_extra = merge_flattened_extras_with_version(parsed.extra, parsed.version)?;
    Ok(GlobalMetadata {
        base: cbor_base,
        extra: cbor_extra,
        ..Default::default()
    })
}

/// Create a streaming encoder writing to a file.
///
/// `metadata_json` is a free-form JSON object.  The `"descriptors"`
/// key is NOT permitted here (objects are supplied one at a time
/// via `tgm_streaming_encoder_write`).  A legacy top-level
/// `"version"` is tolerated and routed into `_extra_` on encode
/// (see `parse_streaming_metadata_json`).
///
/// `hash_algo`: null-terminated string ("xxh3") or NULL for no hash.
///
/// On success fills `out` with a `TgmStreamingEncoder` handle.
/// Free with `tgm_streaming_encoder_free` or finalize with
/// `tgm_streaming_encoder_finish`.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_streaming_encoder_create(
    path: *const c_char,
    metadata_json: *const c_char,
    hash_algo: *const c_char,
    threads: u32,
    out: *mut *mut TgmStreamingEncoder,
) -> TgmError {
    if path.is_null() || metadata_json.is_null() || out.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }

    let path_str = match unsafe { CStr::from_ptr(path) }.to_str() {
        Ok(s) => s,
        Err(e) => {
            set_last_error(&format!("invalid UTF-8 in path: {e}"));
            return TgmError::InvalidArg;
        }
    };

    let json_str = match unsafe { CStr::from_ptr(metadata_json) }.to_str() {
        Ok(s) => s,
        Err(e) => {
            set_last_error(&format!("invalid UTF-8 in metadata_json: {e}"));
            return TgmError::InvalidArg;
        }
    };

    let global_metadata = match parse_streaming_metadata_json(json_str) {
        Ok(m) => m,
        Err(e) => {
            set_last_error(&e);
            return TgmError::Metadata;
        }
    };

    let hashing = match parse_hash_algo(hash_algo) {
        Ok(b) => b,
        Err((code, msg)) => {
            set_last_error(&msg);
            return code;
        }
    };

    let file = match std::fs::File::create(path_str) {
        Ok(f) => f,
        Err(e) => {
            set_last_error(&e.to_string());
            return TgmError::Io;
        }
    };

    let options = EncodeOptions {
        hashing,
        threads,
        ..Default::default()
    };
    let writer = std::io::BufWriter::new(file);

    match StreamingEncoder::new(writer, &global_metadata, &options) {
        Ok(enc) => {
            let handle = Box::new(TgmStreamingEncoder { inner: Some(enc) });
            unsafe {
                *out = Box::into_raw(handle);
            }
            TgmError::Ok
        }
        Err(e) => {
            set_last_error(&e.to_string());
            to_error_code(&e)
        }
    }
}

/// Add metadata to the preceder of the next data object.
///
/// The encoder writes a PrecederMetadata frame before every data object.
/// `metadata_json` is a JSON object with per-object metadata keys
/// (e.g. `{"mars": {"param": "2t"}, "units": "K"}`) that go into the
/// `base` entry of that frame, beside the `_reserved_.tensor` the library
/// fills in.
///
/// The keys are only held here: nothing is written until the object is, so
/// an error of the output shows in the object write.  An object that is
/// refused leaves them held.
///
/// Must be followed by exactly one `tgm_streaming_encoder_write` or
/// `tgm_streaming_encoder_write_pre_encoded` call before another preceder
/// or `tgm_streaming_encoder_finish`.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_streaming_encoder_write_preceder(
    enc: *mut TgmStreamingEncoder,
    metadata_json: *const c_char,
) -> TgmError {
    if enc.is_null() || metadata_json.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }

    let json_str = match unsafe { CStr::from_ptr(metadata_json) }.to_str() {
        Ok(s) => s,
        Err(e) => {
            set_last_error(&format!("invalid UTF-8 in metadata_json: {e}"));
            return TgmError::InvalidArg;
        }
    };

    let map: BTreeMap<String, ciborium::Value> = match from_json_str::<serde_json::Value>(json_str)
    {
        Ok(serde_json::Value::Object(obj)) => {
            obj.into_iter().map(|(k, v)| (k, json_to_cbor(v))).collect()
        }
        Ok(_) => {
            set_last_error("metadata_json must be a JSON object");
            return TgmError::Metadata;
        }
        Err(e) => {
            set_last_error(&format!("failed to parse metadata JSON: {e}"));
            return TgmError::Metadata;
        }
    };

    let encoder = unsafe { &mut *enc };
    match encoder.inner.as_mut() {
        Some(inner) => match inner.write_preceder(map) {
            Ok(()) => TgmError::Ok,
            Err(e) => {
                set_last_error(&e.to_string());
                to_error_code(&e)
            }
        },
        None => {
            set_last_error("streaming encoder already finished");
            TgmError::InvalidArg
        }
    }
}

/// Add message-level annotations to the footer metadata frame.
///
/// `metadata_json` is a JSON object whose keys are merged into the
/// footer metadata frame's `_extra_` map (e.g.
/// `{"status":"complete","written_params":["2t"]}`).  Use it for facts
/// the producer only learns once the objects are written.
///
/// Keys override same-named keys from the metadata passed to
/// `tgm_streaming_encoder_create`, so the header frame can carry a
/// provisional value and the footer the final one.  Repeated calls
/// accumulate; a repeated key takes the value from the later call.
///
/// The keys `_reserved_`, `base`, `_extra_` and `extra` name sections of
/// the message metadata: they are refused with `TGM_ERROR_METADATA`, and
/// the refused call adds nothing.
///
/// Callable at any point before `tgm_streaming_encoder_finish`; after it,
/// the call returns `TGM_ERROR_INVALID_ARG`.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_streaming_encoder_set_footer_metadata(
    enc: *mut TgmStreamingEncoder,
    metadata_json: *const c_char,
) -> TgmError {
    if enc.is_null() || metadata_json.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }

    let json_str = match unsafe { CStr::from_ptr(metadata_json) }.to_str() {
        Ok(s) => s,
        Err(e) => {
            set_last_error(&format!("invalid UTF-8 in metadata_json: {e}"));
            return TgmError::InvalidArg;
        }
    };

    let map: BTreeMap<String, ciborium::Value> = match from_json_str::<serde_json::Value>(json_str)
    {
        Ok(serde_json::Value::Object(obj)) => {
            obj.into_iter().map(|(k, v)| (k, json_to_cbor(v))).collect()
        }
        Ok(_) => {
            set_last_error("metadata_json must be a JSON object");
            return TgmError::Metadata;
        }
        Err(e) => {
            set_last_error(&format!("failed to parse metadata JSON: {e}"));
            return TgmError::Metadata;
        }
    };

    let encoder = unsafe { &mut *enc };
    match encoder.inner.as_mut() {
        Some(inner) => match inner.set_footer_metadata(map) {
            Ok(()) => TgmError::Ok,
            Err(e) => {
                set_last_error(&e.to_string());
                to_error_code(&e)
            }
        },
        None => {
            set_last_error("streaming encoder already finished");
            TgmError::InvalidArg
        }
    }
}

/// Write a single data object to the streaming encoder.
///
/// `descriptor_json` is a JSON object with the descriptor fields
/// (type, ndim, shape, strides, dtype, byte_order, encoding, filter,
/// compression, etc.).
///
/// If the output fails part-way (`TGM_ERROR_IO`), the file ends inside the
/// object: every later write and `tgm_streaming_encoder_finish` returns
/// `TGM_ERROR_FRAMING`.  An object that is refused before anything is
/// written leaves the encoder usable.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_streaming_encoder_write(
    enc: *mut TgmStreamingEncoder,
    descriptor_json: *const c_char,
    data: *const u8,
    data_len: usize,
) -> TgmError {
    if enc.is_null() || descriptor_json.is_null() || data.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }

    let json_str = match unsafe { CStr::from_ptr(descriptor_json) }.to_str() {
        Ok(s) => s,
        Err(e) => {
            set_last_error(&format!("invalid UTF-8 in descriptor_json: {e}"));
            return TgmError::InvalidArg;
        }
    };

    let descriptor: DataObjectDescriptor = match from_json_str(json_str) {
        Ok(d) => d,
        Err(e) => {
            set_last_error(&format!("failed to parse descriptor JSON: {e}"));
            return TgmError::Metadata;
        }
    };

    let data_slice = match unsafe { c_arg_slice(data, data_len, "data") } {
        Ok(s) => s,
        Err(code) => return code,
    };
    let encoder = unsafe { &mut *enc };

    match encoder.inner.as_mut() {
        Some(inner) => match inner.write_object(&descriptor, data_slice) {
            Ok(()) => TgmError::Ok,
            Err(e) => {
                set_last_error(&e.to_string());
                to_error_code(&e)
            }
        },
        None => {
            set_last_error("streaming encoder already finished");
            TgmError::InvalidArg
        }
    }
}

/// Write a single pre-encoded data object to the streaming encoder.
///
/// Like `tgm_streaming_encoder_write`, but `data` must already be encoded
/// according to the descriptor's pipeline (`encoding` / `filter` /
/// `compression`). The library does not run the encoding pipeline — it
/// validates the descriptor's pipeline configuration and writes the bytes
/// as-is into a data object frame. The hash (if configured on the encoder)
/// is recomputed over the caller's bytes.
///
/// `descriptor_json`: same JSON schema as `tgm_streaming_encoder_write`.
///
/// For `szip` compression, callers SHOULD include `szip_block_offsets`
/// (bit offsets, not byte offsets) in the descriptor's params so that
/// `tgm_decode_range` can locate compressed block boundaries later, with
/// `"szip_block_offsets_exact": true` when they are exact.
/// Other pipeline params (e.g. `simple_packing` reference value, scale
/// factors) must also be present in the descriptor.
///
/// Any `hash` field embedded in the descriptor JSON is ignored — the
/// library always recomputes the hash from the caller's bytes.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_streaming_encoder_write_pre_encoded(
    enc: *mut TgmStreamingEncoder,
    descriptor_json: *const c_char,
    data: *const u8,
    data_len: usize,
) -> TgmError {
    if enc.is_null() || descriptor_json.is_null() || data.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }

    let json_str = match unsafe { CStr::from_ptr(descriptor_json) }.to_str() {
        Ok(s) => s,
        Err(e) => {
            set_last_error(&format!("invalid UTF-8 in descriptor_json: {e}"));
            return TgmError::InvalidArg;
        }
    };

    let descriptor: DataObjectDescriptor = match from_json_str(json_str) {
        Ok(d) => d,
        Err(e) => {
            set_last_error(&format!("failed to parse descriptor JSON: {e}"));
            return TgmError::Metadata;
        }
    };

    let data_slice = match unsafe { c_arg_slice(data, data_len, "data") } {
        Ok(s) => s,
        Err(code) => return code,
    };
    let encoder = unsafe { &mut *enc };

    match encoder.inner.as_mut() {
        Some(inner) => match inner.write_object_pre_encoded(&descriptor, data_slice) {
            Ok(()) => TgmError::Ok,
            Err(e) => {
                set_last_error(&e.to_string());
                to_error_code(&e)
            }
        },
        None => {
            set_last_error("streaming encoder already finished");
            TgmError::InvalidArg
        }
    }
}

/// Return the number of objects written so far.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_streaming_encoder_count(enc: *const TgmStreamingEncoder) -> usize {
    if enc.is_null() {
        return 0;
    }
    unsafe { (*enc).inner.as_ref().map(|e| e.object_count()).unwrap_or(0) }
}

/// Finalize the streaming encoder, writing footer and closing the file.
///
/// After calling this, the handle is still valid but empty — the caller
/// must still call `tgm_streaming_encoder_free` to release it.  This holds
/// when the call is refused too: a preceder without its object, or more
/// `base` entries in the metadata than objects were written
/// (`TGM_ERROR_METADATA`), leave no footer in the file.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_streaming_encoder_finish(enc: *mut TgmStreamingEncoder) -> TgmError {
    if enc.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }

    let encoder = unsafe { &mut *enc };
    match encoder.inner.take() {
        Some(inner) => match inner.finish() {
            Ok(_writer) => {
                // Writer is dropped, file is closed.
                // Do NOT free enc — caller must call tgm_streaming_encoder_free.
                TgmError::Ok
            }
            Err(e) => {
                set_last_error(&e.to_string());
                to_error_code(&e)
            }
        },
        None => {
            set_last_error("streaming encoder already finished");
            TgmError::InvalidArg
        }
    }
}

/// Free a streaming encoder without finalizing (abandons the output).
#[unsafe(no_mangle)]
pub extern "C" fn tgm_streaming_encoder_free(enc: *mut TgmStreamingEncoder) {
    if !enc.is_null() {
        unsafe {
            drop(Box::from_raw(enc));
        }
    }
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

/// Parse a C-string validation level into `ValidateOptions`.
fn parse_validate_options(
    level: *const c_char,
    check_canonical: i32,
) -> Result<ValidateOptions, (TgmError, String)> {
    let level_str = if level.is_null() {
        "default"
    } else {
        unsafe { CStr::from_ptr(level) }
            .to_str()
            .map_err(|_| (TgmError::InvalidArg, "invalid UTF-8 in level".to_string()))?
    };

    let (max_level, checksum_only) = match level_str {
        "quick" => (ValidationLevel::Structure, false),
        "default" => (ValidationLevel::Integrity, false),
        "checksum" => (ValidationLevel::Integrity, true),
        "full" => (ValidationLevel::Fidelity, false),
        other => {
            return Err((
                TgmError::InvalidArg,
                format!(
                    "unknown validation level: '{}', expected one of: quick, default, checksum, full",
                    other
                ),
            ));
        }
    };

    Ok(ValidateOptions {
        max_level,
        check_canonical: check_canonical != 0,
        checksum_only,
    })
}

/// Validate a single Tensogram message buffer.
///
/// `buf` / `buf_len`: the wire-format message bytes (single message).
///   `buf` may be NULL when `buf_len` is 0 (empty-buffer validation).
/// `level`: validation depth — null-terminated C string:
///   `"quick"` (structure only), `"default"` (up to hash check),
///   `"checksum"` (hash check, suppress structural warnings),
///   `"full"` (full decode + NaN/Inf scan). NULL defaults to `"default"`.
/// `check_canonical`: non-zero to check RFC 8949 CBOR key ordering.
/// `out`: receives UTF-8 JSON bytes describing the validation report.
///   Not NUL-terminated — use `out->len` for the byte count.
///   Free with `tgm_bytes_free`.
///
/// Returns `TGM_ERROR_OK` on success (even if the message has issues —
/// the issues are in the JSON report). Returns `TGM_ERROR_INVALID_ARG`
/// for argument validation failures (null pointers, invalid level string),
/// or `TGM_ERROR_ENCODING` if JSON serialization of the report fails.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_validate(
    buf: *const u8,
    buf_len: usize,
    level: *const c_char,
    check_canonical: i32,
    out: *mut TgmBytes,
) -> TgmError {
    if out.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }
    // Allow buf=NULL when buf_len=0 (empty-buffer validation).
    if buf.is_null() && buf_len > 0 {
        set_last_error("null buf with non-zero buf_len");
        return TgmError::InvalidArg;
    }

    let options = match parse_validate_options(level, check_canonical) {
        Ok(o) => o,
        Err((code, msg)) => {
            set_last_error(&msg);
            return code;
        }
    };

    let data = match unsafe { c_arg_slice(buf, buf_len, "buf") } {
        Ok(s) => s,
        Err(code) => return code,
    };
    let report = validate_message(data, &options);

    match serde_json::to_vec(&report) {
        Ok(json_bytes) => {
            let mut json_bytes = json_bytes.into_boxed_slice().into_vec();
            let result = TgmBytes {
                data: json_bytes.as_mut_ptr(),
                len: json_bytes.len(),
            };
            std::mem::forget(json_bytes);
            unsafe {
                *out = result;
            }
            TgmError::Ok
        }
        Err(e) => {
            set_last_error(&format!("JSON serialization failed: {e}"));
            TgmError::Encoding
        }
    }
}

/// Validate every message in a multi-message wire buffer.
///
/// The in-memory companion to [`tgm_validate_file`]: where
/// [`tgm_validate`] validates a *single* message, this scans `buf`
/// for message boundaries (via the core [`scan`]) and validates each
/// message, additionally reporting file-level anomalies — gaps
/// between messages, trailing junk, or a buffer with no parseable
/// messages.
///
/// `buf` / `buf_len`: the wire-format bytes, which may hold zero or
///   more concatenated messages.  `buf` may be NULL when `buf_len` is
///   0 (empty-buffer validation).
/// `level`: validation depth — same string vocabulary as
///   [`tgm_validate`] (`"quick"` / `"default"` / `"checksum"` /
///   `"full"`).  NULL defaults to `"default"`.
/// `check_canonical`: non-zero to check RFC 8949 CBOR key ordering.
/// `out`: receives UTF-8 JSON bytes for a `FileValidationReport`
///   (`{"file_issues":[…],"messages":[…]}`).  Not NUL-terminated —
///   use `out->len` for the byte count.  Free with `tgm_bytes_free`.
///
/// Returns `TGM_ERROR_OK` on success (issues — including file-level
/// ones — are carried in the JSON report). Returns
/// `TGM_ERROR_INVALID_ARG` for argument validation failures (null
/// `out`, null `buf` with non-zero `buf_len`, invalid level string),
/// or `TGM_ERROR_ENCODING` if JSON serialization of the report fails.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_validate_buffer(
    buf: *const u8,
    buf_len: usize,
    level: *const c_char,
    check_canonical: i32,
    out: *mut TgmBytes,
) -> TgmError {
    if out.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }
    // Allow buf=NULL when buf_len=0 (empty-buffer validation).
    if buf.is_null() && buf_len > 0 {
        set_last_error("null buf with non-zero buf_len");
        return TgmError::InvalidArg;
    }

    let options = match parse_validate_options(level, check_canonical) {
        Ok(o) => o,
        Err((code, msg)) => {
            set_last_error(&msg);
            return code;
        }
    };

    let data = match unsafe { c_arg_slice(buf, buf_len, "buf") } {
        Ok(s) => s,
        Err(code) => return code,
    };
    let report = validate_buffer(data, &options);

    match serde_json::to_vec(&report) {
        Ok(json_bytes) => {
            let mut json_bytes = json_bytes.into_boxed_slice().into_vec();
            let result = TgmBytes {
                data: json_bytes.as_mut_ptr(),
                len: json_bytes.len(),
            };
            std::mem::forget(json_bytes);
            unsafe {
                *out = result;
            }
            TgmError::Ok
        }
        Err(e) => {
            set_last_error(&format!("JSON serialization failed: {e}"));
            TgmError::Encoding
        }
    }
}

/// Validate all messages in a `.tgm` file.
///
/// `path`: null-terminated UTF-8 path to the file.
/// `level`: validation depth (same as `tgm_validate`). NULL = `"default"`.
/// `check_canonical`: non-zero to check CBOR key ordering.
/// `out`: receives UTF-8 JSON bytes describing the file validation report.
///   Not NUL-terminated — use `out->len` for the byte count.
///   Free with `tgm_bytes_free`.
///
/// Returns `TGM_ERROR_OK` on success (issues are in the JSON).
/// Returns `TGM_ERROR_IO` if the file cannot be opened or read.
/// Returns `TGM_ERROR_INVALID_ARG` for null pointers or invalid level.
/// Returns `TGM_ERROR_ENCODING` if JSON serialization of the report fails.
#[unsafe(no_mangle)]
pub extern "C" fn tgm_validate_file(
    path: *const c_char,
    level: *const c_char,
    check_canonical: i32,
    out: *mut TgmBytes,
) -> TgmError {
    if path.is_null() || out.is_null() {
        set_last_error("null argument");
        return TgmError::InvalidArg;
    }

    let path_str = match unsafe { CStr::from_ptr(path) }.to_str() {
        Ok(s) => s,
        Err(e) => {
            set_last_error(&format!("invalid UTF-8 in path: {e}"));
            return TgmError::InvalidArg;
        }
    };

    let options = match parse_validate_options(level, check_canonical) {
        Ok(o) => o,
        Err((code, msg)) => {
            set_last_error(&msg);
            return code;
        }
    };

    let report = match core_validate_file(Path::new(path_str), &options) {
        Ok(r) => r,
        Err(e) => {
            set_last_error(&e.to_string());
            return TgmError::Io;
        }
    };

    match serde_json::to_vec(&report) {
        Ok(json_bytes) => {
            let mut json_bytes = json_bytes.into_boxed_slice().into_vec();
            let result = TgmBytes {
                data: json_bytes.as_mut_ptr(),
                len: json_bytes.len(),
            };
            std::mem::forget(json_bytes);
            unsafe {
                *out = result;
            }
            TgmError::Ok
        }
        Err(e) => {
            set_last_error(&format!("JSON serialization failed: {e}"));
            TgmError::Encoding
        }
    }
}
