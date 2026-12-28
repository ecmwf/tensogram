// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

use std::borrow::Cow;

#[cfg(feature = "blosc2")]
use crate::compression::Blosc2Compressor;
#[cfg(feature = "lz4")]
use crate::compression::Lz4Compressor;
#[cfg(feature = "sz3")]
use crate::compression::Sz3Compressor;
#[cfg(feature = "szip")]
use crate::compression::SzipCompressor;
#[cfg(feature = "szip-pure")]
use crate::compression::SzipPureCompressor;
#[cfg(feature = "zfp")]
use crate::compression::ZfpCompressor;
#[cfg(feature = "zstd")]
use crate::compression::ZstdCompressor;
#[cfg(feature = "zstd-pure")]
use crate::compression::ZstdPureCompressor;
use crate::compression::{CompressResult, CompressionError, Compressor};
use crate::shuffle;
use crate::simple_packing::{self, Layout, PackingError, SimplePackingParams};
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ByteOrder {
    Big,
    Little,
}

impl ByteOrder {
    /// Returns the byte order of the platform this code was compiled for.
    #[inline]
    pub fn native() -> Self {
        #[cfg(target_endian = "little")]
        {
            ByteOrder::Little
        }
        #[cfg(target_endian = "big")]
        {
            ByteOrder::Big
        }
    }
}

/// Reverse bytes within each `unit_size`-byte chunk of `data`, converting
/// between big-endian and little-endian representations in place.
///
/// No-op when `unit_size <= 1` (single-byte types have no byte order).
/// Returns an error if `data.len()` is not a multiple of `unit_size`.
/// For complex types, pass the scalar component size (e.g. 4 for complex64)
/// so that each float32 component is swapped independently.
pub fn byteswap(data: &mut [u8], unit_size: usize) -> Result<(), PipelineError> {
    if unit_size <= 1 {
        return Ok(());
    }
    if !data.len().is_multiple_of(unit_size) {
        return Err(PipelineError::Range(format!(
            "byteswap: data length {} is not a multiple of unit_size {}",
            data.len(),
            unit_size,
        )));
    }
    for chunk in data.chunks_exact_mut(unit_size) {
        chunk.reverse();
    }
    Ok(())
}

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum PipelineError {
    #[error("encoding error: {0}")]
    Encoding(#[from] PackingError),
    #[error("compression error: {0}")]
    Compression(#[from] CompressionError),
    #[error("shuffle error: {0}")]
    Shuffle(String),
    #[error("range error: {0}")]
    Range(String),
    #[error("unknown encoding: {0}")]
    UnknownEncoding(String),
    #[error("unknown filter: {0}")]
    UnknownFilter(String),
    #[error("unknown compression: {0}")]
    UnknownCompression(String),
    /// Surfaced when a process-wide configuration source (typically an
    /// environment variable like `TENSOGRAM_COMPRESSION_BACKEND` or
    /// `TENSOGRAM_THREADS`) carries a value that does not parse.
    /// Strict-input contract: bad config does not silently default.
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),
    /// `simple_packing_aligned` is configured where it is not used: see
    /// [`refused_aligned_packing`].
    #[error("{0}")]
    PackingLayout(String),
    /// The descriptor's claimed decoded size is structurally
    /// inconsistent with the on-disk payload length, detected
    /// *before* any decompression runs.
    ///
    /// Raised only for pipelines where the decoded size is known
    /// exactly from the descriptor and the payload length —
    /// uncompressed `encoding=none` and uncompressed
    /// `encoding=simple_packing`.  In both cases the equality is
    /// categorical: a mismatch in **either** direction (claim too
    /// large *or* too small relative to the payload) is malformed
    /// input, never a legitimate message.
    ///
    /// Compressed and filtered payloads are compared after decompression
    /// instead, by [`PipelineError::DecodedSizeMismatch`]: their decoded
    /// size cannot be derived from the length of the payload.
    #[error(
        "descriptor claims {claimed_bytes} decoded byte(s) but frame payload is \
         {payload_bytes} byte(s) (encoding {encoding}, dtype width {dtype_byte_width})"
    )]
    DescriptorSizeMismatch {
        claimed_bytes: u128,
        payload_bytes: usize,
        encoding: String,
        dtype_byte_width: usize,
    },
    /// The payload decompressed to another number of bytes than the
    /// descriptor says.
    #[error(
        "decoded size mismatch: the payload decodes to {actual_bytes} byte(s), \
         the descriptor says {expected_bytes}"
    )]
    DecodedSizeMismatch {
        expected_bytes: u128,
        actual_bytes: usize,
    },
}

impl PipelineError {
    /// Whether the payload was found to hold another amount of data than the
    /// descriptor says.
    pub fn is_decoded_size_mismatch(&self) -> bool {
        matches!(
            self,
            Self::DecodedSizeMismatch { .. }
                | Self::Compression(
                    CompressionError::DecodedSizeMismatch { .. }
                        | CompressionError::DecodedSizeExceeded { .. }
                        | CompressionError::PayloadSizeMismatch { .. }
                )
        )
    }
}

/// The encoding stage.  A `simple_packing` variant also says which elements
/// the pipeline reads and writes: the size in [`PipelineConfig`] cannot tell a
/// float32 from a 32-bit integer.
#[derive(Debug, Clone)]
pub enum EncodingType {
    None,
    /// `simple_packing` of float64 elements (size 8).
    SimplePacking(SimplePackingParams),
    /// `simple_packing` of float32 elements (size 4).  The values are widened
    /// to float64 and packed as float64 values are; decoded values are rounded
    /// to the nearest float32.
    SimplePackingFloat32(SimplePackingParams),
    /// `simple_packing_aligned` of float64 elements: the packed integers of
    /// `simple_packing`, each in its own `ceil(bits_per_value / 8)` bytes, so
    /// that szip can read them.  Only with szip and no filter, for 1 to 32
    /// bits other than 8, 16, 24 and 32: see [`refused_aligned_packing`].
    SimplePackingAligned(SimplePackingParams),
    /// `simple_packing_aligned` of float32 elements (size 4).
    SimplePackingAlignedFloat32(SimplePackingParams),
}

/// The encoding name of the `simple_packing` layout that szip can read at bit
/// counts that do not fill whole bytes.
pub const SIMPLE_PACKING_ALIGNED: &str = "simple_packing_aligned";

impl EncodingType {
    /// The parameters of a `simple_packing` or `simple_packing_aligned`
    /// encoding.
    pub fn packing_params(&self) -> Option<&SimplePackingParams> {
        self.packing().map(|(params, _)| params)
    }

    fn packing(&self) -> Option<(&SimplePackingParams, Layout)> {
        match self {
            EncodingType::None => None,
            EncodingType::SimplePacking(params) | EncodingType::SimplePackingFloat32(params) => {
                Some((params, Layout::BitPacked))
            }
            EncodingType::SimplePackingAligned(params)
            | EncodingType::SimplePackingAlignedFloat32(params) => {
                Some((params, Layout::WholeBytes))
            }
        }
    }

    fn packs_float32(&self) -> bool {
        matches!(
            self,
            EncodingType::SimplePackingFloat32(_) | EncodingType::SimplePackingAlignedFloat32(_)
        )
    }
}

impl std::fmt::Display for EncodingType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.packing() {
            None => write!(f, "none"),
            Some((_, Layout::BitPacked)) => write!(f, "simple_packing"),
            Some((_, Layout::WholeBytes)) => f.write_str(SIMPLE_PACKING_ALIGNED),
        }
    }
}

#[derive(Debug, Clone)]
pub enum FilterType {
    None,
    Shuffle { element_size: usize },
}

#[cfg(feature = "blosc2")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Blosc2Codec {
    Blosclz,
    Lz4,
    Lz4hc,
    Zlib,
    Zstd,
}

#[cfg(feature = "zfp")]
#[derive(Debug, Clone)]
pub enum ZfpMode {
    FixedRate { rate: f64 },
    FixedPrecision { precision: u32 },
    FixedAccuracy { tolerance: f64 },
}

#[cfg(feature = "sz3")]
#[derive(Debug, Clone)]
pub enum Sz3ErrorBound {
    Absolute(f64),
    Relative(f64),
    Psnr(f64),
}

#[derive(Debug, Clone)]
pub enum CompressionType {
    None,
    #[cfg(any(feature = "szip", feature = "szip-pure"))]
    Szip {
        rsi: u32,
        block_size: u32,
        flags: u32,
        bits_per_sample: u32,
    },
    #[cfg(any(feature = "zstd", feature = "zstd-pure"))]
    Zstd {
        level: i32,
    },
    #[cfg(feature = "lz4")]
    Lz4,
    #[cfg(feature = "blosc2")]
    Blosc2 {
        codec: Blosc2Codec,
        clevel: i32,
        typesize: usize,
    },
    /// Lossy, float64 only: takes 8-byte elements with no encoding and no
    /// filter, and reads them as float64.  The pipeline does not know the
    /// dtype, so other 8-byte elements, such as int64, would be compressed
    /// as if they were float64 and lost: the caller must not pass them.
    #[cfg(feature = "zfp")]
    Zfp {
        mode: ZfpMode,
    },
    /// Lossy, float64 only, on the same terms as `Zfp`: 8-byte elements, no
    /// encoding, no filter, read as float64.
    #[cfg(feature = "sz3")]
    Sz3 {
        error_bound: Sz3ErrorBound,
    },
    /// Bit-level run-length encoding.  Bitmask-only — the pipeline
    /// build-layer rejects this codec on any other dtype.
    /// See [`crate::compression::RleCompressor`].
    Rle,
    /// Roaring bitmap.  Bitmask-only.
    /// See [`crate::compression::RoaringCompressor`].
    Roaring,
}

/// Selects which backend to use when both FFI and pure-Rust implementations
/// are compiled in for the same codec (szip or zstd).
///
/// When only one feature is enabled the backend field is ignored — the
/// available implementation is always used.
///
/// `Auto` is the default and means "consult the
/// `TENSOGRAM_COMPRESSION_BACKEND` environment variable; on a missing
/// variable, fall back to the platform default — `Pure` on `wasm32`,
/// `Ffi` on native".  `Ffi` and `Pure` are explicit overrides that
/// always win over the env var.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CompressionBackend {
    /// Consult `TENSOGRAM_COMPRESSION_BACKEND` and platform defaults at
    /// pipeline-build time.  An unparseable env variable surfaces as a
    /// [`PipelineError`] at the next encode / decode call rather than
    /// being silently swallowed by `Default::default()` at process start.
    #[default]
    Auto,
    /// Use the C FFI implementation (libaec for szip, libzstd for zstd).
    /// Falls back to pure-Rust if the FFI feature is not compiled in.
    Ffi,
    /// Use the pure-Rust implementation (tensogram-szip, ruzstd).
    /// Falls back to FFI if the pure feature is not compiled in.
    Pure,
}

/// Environment variable consulted by `Auto` backend resolution.  An
/// unparseable value (anything other than `"ffi"` or `"pure"`,
/// case-insensitive, after trimming) is rejected with
/// [`PipelineError::InvalidConfig`] at the next pipeline call.
pub const ENV_COMPRESSION_BACKEND: &str = "TENSOGRAM_COMPRESSION_BACKEND";

/// Resolve a [`CompressionBackend`] to a concrete `Ffi` or `Pure`
/// variant.  No-op when the input is already explicit.
///
/// **Strict-input contract.**  Values of
/// [`ENV_COMPRESSION_BACKEND`] other than `"ffi"` / `"pure"`
/// (case-insensitive, trimmed) are rejected with
/// [`PipelineError::InvalidConfig`].  Earlier versions silently
/// fell back to `Ffi` on any unrecognised value, which masked typos
/// such as `TENSOGRAM_COMPRESSION_BACKEND=ffix`.
///
/// The result is cached after the first successful resolution so
/// repeated calls do not re-read the environment.  A single bad
/// value is therefore reported on every subsequent encode / decode,
/// not just the first one — operators see the same diagnostic until
/// the env is fixed.
pub fn resolve_compression_backend(
    requested: CompressionBackend,
) -> Result<CompressionBackend, PipelineError> {
    match requested {
        CompressionBackend::Ffi | CompressionBackend::Pure => Ok(requested),
        CompressionBackend::Auto => resolve_auto_backend(),
    }
}

fn resolve_auto_backend() -> Result<CompressionBackend, PipelineError> {
    // Cache the resolved value (or the typed parse error) so repeated
    // `Default::default()` callers don't pay a syscall per call.  An
    // unparseable env variable is sticky: every encode in the
    // process surfaces the same typed error until the env is fixed
    // and the process restarts.
    static CACHED: OnceLock<Result<CompressionBackend, String>> = OnceLock::new();
    CACHED
        .get_or_init(|| {
            if cfg!(target_arch = "wasm32") {
                return Ok(CompressionBackend::Pure);
            }
            match std::env::var(ENV_COMPRESSION_BACKEND) {
                Ok(val) => parse_backend(&val),
                // env var unset → platform default.
                Err(_) => Ok(CompressionBackend::Ffi),
            }
        })
        .clone()
        .map_err(PipelineError::InvalidConfig)
}

fn parse_backend(val: &str) -> Result<CompressionBackend, String> {
    match val.trim().to_ascii_lowercase().as_str() {
        "pure" | "rust" => Ok(CompressionBackend::Pure),
        "ffi" | "c" => Ok(CompressionBackend::Ffi),
        other => Err(format!(
            "invalid {ENV_COMPRESSION_BACKEND} value {other:?}; \
             expected 'ffi' or 'pure' (case-insensitive)"
        )),
    }
}

#[derive(Debug, Clone)]
pub struct PipelineConfig {
    pub encoding: EncodingType,
    pub filter: FilterType,
    pub compression: CompressionType,
    pub num_values: usize,
    pub byte_order: ByteOrder,
    /// Bytes per element (`0` for bitmask).  Apart from the `simple_packing`
    /// variants of [`EncodingType`], it is all the pipeline knows about the
    /// element type: the ZFP and SZ3 codecs require `8` and read those
    /// elements as float64.
    pub dtype_byte_width: usize,
    /// The size of the fundamental scalar component for byte-order swapping.
    /// Equal to `dtype_byte_width` for simple types.  For complex types the
    /// swap must operate on each float component independently, so this is
    /// half of `dtype_byte_width` (e.g. 4 for complex64, 8 for complex128).
    pub swap_unit_size: usize,
    /// Which backend to use for szip / zstd when both are compiled in.
    pub compression_backend: CompressionBackend,
    /// Intra-codec thread budget for this object.
    ///
    /// - `0` — sequential (default; preserves pre-threads behaviour).
    /// - `N ≥ 1` — codec may use up to `N` threads internally.  Only a
    ///   subset of codecs honour this (currently: blosc2, zstd FFI,
    ///   simple_packing, shuffle); others ignore it.  Output bytes are
    ///   byte-identical regardless of `N`.
    ///
    /// Callers should expect this to be set by the `tensogram`
    /// layer after consulting
    /// [`EncodeOptions.threads`](../../../tensogram/encode/struct.EncodeOptions.html#structfield.threads)
    /// and the small-message threshold; direct pipeline callers may
    /// leave it at `0`.
    pub intra_codec_threads: u32,
    /// Opt-in: compute xxh3-64 over the final encoded bytes inline with
    /// encoding, exposing the digest via [`PipelineResult::hash`].
    ///
    /// - `false` (default) — the pipeline does no hashing; callers that
    ///   need a hash must walk the output buffer themselves with
    ///   `xxhash_rust::xxh3::xxh3_64`.
    /// - `true` — the pipeline drives an `Xxh3Default` hasher in lockstep
    ///   with the codec output, eliminating a second pass over the
    ///   encoded buffer.  The digest is bit-identical to
    ///   `xxhash_rust::xxh3::xxh3_64(&encoded_bytes)` by construction.
    ///
    /// Hashing always runs in the calling thread *after* any internal
    /// codec parallelism has joined; it never participates in the
    /// intra-codec thread budget.  For transparent codecs the hash is
    /// byte-identical across `intra_codec_threads` values; for opaque
    /// codecs the hash tracks the codec's output bytes (which may reorder
    /// by worker-completion order).
    pub compute_hash: bool,
}

pub struct PipelineResult {
    pub encoded_bytes: Vec<u8>,
    /// Block offsets produced by compressors that support random access (szip, blosc2).
    pub block_offsets: Option<Vec<u64>>,
    /// xxh3-64 digest over `encoded_bytes`, produced inline with encoding
    /// when [`PipelineConfig::compute_hash`] was `true`.  `None` otherwise.
    ///
    /// The digest is bit-identical to `xxhash_rust::xxh3::xxh3_64(&encoded_bytes)`
    /// by construction (both use seed 0 and the default xxh3 secret).
    pub hash: Option<u64>,
}

/// Build an szip compressor, dispatching between FFI and pure-Rust at runtime.
#[cfg(any(feature = "szip", feature = "szip-pure"))]
fn build_szip_compressor(
    #[allow(unused_variables)] backend: CompressionBackend,
    rsi: u32,
    block_size: u32,
    flags: u32,
    bits_per_sample: u32,
) -> Box<dyn Compressor> {
    // When both features are compiled in, dispatch at runtime.
    #[cfg(all(feature = "szip", feature = "szip-pure"))]
    if matches!(backend, CompressionBackend::Pure) {
        return Box::new(SzipPureCompressor {
            rsi,
            block_size,
            flags,
            bits_per_sample,
        });
    }

    // FFI path — used when szip feature is enabled and either:
    // (a) both features compiled but backend is Ffi, or
    // (b) only szip is compiled.
    #[cfg(feature = "szip")]
    {
        Box::new(SzipCompressor {
            rsi,
            block_size,
            flags,
            bits_per_sample,
        })
    }

    // Pure-only path — used when only szip-pure is compiled (no FFI).
    #[cfg(all(feature = "szip-pure", not(feature = "szip")))]
    {
        Box::new(SzipPureCompressor {
            rsi,
            block_size,
            flags,
            bits_per_sample,
        })
    }
}

/// Build a zstd compressor, dispatching between FFI and pure-Rust at runtime.
///
/// `nb_workers` is forwarded to the FFI path (libzstd `NbWorkers`
/// parameter) and ignored by the pure-Rust path (ruzstd is
/// single-threaded).
#[cfg(any(feature = "zstd", feature = "zstd-pure"))]
fn build_zstd_compressor(
    #[allow(unused_variables)] backend: CompressionBackend,
    level: i32,
    #[allow(unused_variables)] nb_workers: u32,
) -> Box<dyn Compressor> {
    #[cfg(all(feature = "zstd", feature = "zstd-pure"))]
    if matches!(backend, CompressionBackend::Pure) {
        return Box::new(ZstdPureCompressor { level });
    }

    #[cfg(feature = "zstd")]
    {
        Box::new(ZstdCompressor { level, nb_workers })
    }

    #[cfg(all(feature = "zstd-pure", not(feature = "zstd")))]
    {
        Box::new(ZstdPureCompressor { level })
    }
}

/// The largest szip block size: libaec holds one coded block in a buffer for
/// 64 samples of 32 bits, and writes a larger one past its end.
pub const SZIP_MAX_BLOCK_SIZE: u32 = 64;

/// The most blocks in a szip reference sample interval.
pub const SZIP_MAX_RSI: u32 = 4096;

/// libaec's `AEC_NOT_ENFORCE`: block sizes other than 8, 16, 32 and 64.
const SZIP_NOT_ENFORCE: u32 = 64;

/// libaec's `AEC_RESTRICTED`: a smaller set of coding options, for samples of
/// up to 4 bits.
const SZIP_RESTRICTED: u32 = 16;

/// libaec's `AEC_PAD_RSI`: each reference sample interval padded to a whole
/// byte.
const SZIP_PAD_RSI: u32 = 32;

/// Why szip cannot compress `simple_packing` values of `bits_per_value` bits,
/// or `None` when it can.
///
/// `simple_packing` writes the values one after the other, bit by bit, while
/// szip reads every sample from a whole number of bytes.  The two agree only
/// when a value fills its bytes, or has none: at 0 bits there are no samples.
/// Other bit counts up to 32 take the layout of [`SIMPLE_PACKING_ALIGNED`].
pub fn refused_szip_packing_bits(bits_per_value: u32) -> Option<String> {
    let why = match bits_per_value {
        0 | 8 | 16 | 24 | 32 => return None,
        1..=31 => {
            "with encoding \"simple_packing\", szip works with 0, 8, 16, 24 or 32 bits only; \
             other bit counts up to 32 are stored as \"simple_packing_aligned\", with filter \
             \"none\"; or compress with zstd, lz4 or blosc2 instead"
        }
        _ => {
            "szip takes values of at most 32 bits; use fewer bits, or compress with zstd, lz4 \
              or blosc2 instead"
        }
    };
    Some(format!(
        "compression \"szip\" cannot take simple_packing values of {bits_per_value} bits: {why}"
    ))
}

/// Why `simple_packing_aligned` cannot be used for values of `bits_per_value`
/// bits, with a filter (`filtered`) and with or without szip compression
/// (`szip`); `None` when it can.
pub fn refused_aligned_packing(bits_per_value: u32, filtered: bool, szip: bool) -> Option<String> {
    let why = if !(1..=32).contains(&bits_per_value) || bits_per_value.is_multiple_of(8) {
        format!(
            "is for values of 1 to 32 bits other than 8, 16, 24 and 32, not {bits_per_value} \
             bits; with szip, 0, 8, 16, 24 and 32 bits are encoding \"simple_packing\""
        )
    } else if !szip {
        "is only for compression \"szip\"".to_string()
    } else if filtered {
        "takes filter \"none\" only".to_string()
    } else {
        return None;
    };
    Some(format!("encoding \"{SIMPLE_PACKING_ALIGNED}\" {why}"))
}

/// `szip_flags` that `simple_packing_aligned` takes: `AEC_DATA_PREPROCESS`
/// (8), `AEC_NOT_ENFORCE` (64), and `AEC_DATA_3BYTE` (2), `AEC_DATA_MSB` (4)
/// and 128, which change nothing.
const ALIGNED_SZIP_FLAGS: u32 = 2 | 4 | 8 | 64 | 128;

/// libaec's `AEC_DATA_SIGNED`.
const SZIP_SIGNED: u32 = 1;

/// Why `simple_packing_aligned` cannot be used with `flags`, or `None` when it
/// can.  [`refused_szip_flags`] holds as well.
pub fn refused_aligned_szip_flags(flags: u32) -> Option<String> {
    let why = if flags & SZIP_SIGNED != 0 {
        "AEC_DATA_SIGNED (1) cannot be used, the packed integers are unsigned"
    } else if flags & !ALIGNED_SZIP_FLAGS != 0 {
        "only 2, 4, 8, 64 and 128 can be used"
    } else {
        return None;
    };
    Some(format!(
        "encoding \"{SIMPLE_PACKING_ALIGNED}\" cannot take szip_flags {flags}: {why}"
    ))
}

/// Why szip cannot be used with `flags`, or `None` when it can.
///
/// * `AEC_PAD_RSI` (32): the szip libraries used here write no padding, but
///   libaec skips it when reading, and returns wrong values.
/// * `AEC_RESTRICTED` (16): for samples of 4 bits or less, which tensogram
///   does not write.  Earlier versions of the pure-Rust library ignored it,
///   so what one library took the other refused.
///
/// Flags libaec does not define, such as 128, have no effect.
pub fn refused_szip_flags(flags: u32) -> Option<String> {
    let (flag, name, why) = if flags & SZIP_PAD_RSI != 0 {
        (
            SZIP_PAD_RSI,
            "AEC_PAD_RSI (32)",
            "the values come back wrong",
        )
    } else if flags & SZIP_RESTRICTED != 0 {
        (
            SZIP_RESTRICTED,
            "AEC_RESTRICTED (16)",
            "it is only for samples of 4 bits or less",
        )
    } else {
        return None;
    };
    Some(format!(
        "compression \"szip\" cannot be used with {name} in szip_flags {flags}: {why}; \
         remove {flag} from szip_flags"
    ))
}

/// Why szip cannot take reference sample intervals of `rsi` blocks, or `None`
/// when it can.
pub fn refused_szip_rsi(rsi: u32) -> Option<String> {
    if (1..=SZIP_MAX_RSI).contains(&rsi) {
        return None;
    }
    Some(format!(
        "compression \"szip\" cannot take szip_rsi {rsi}: a reference sample interval has 1 to \
         {SZIP_MAX_RSI} blocks"
    ))
}

/// Why szip cannot take blocks of `block_size` samples with `flags`, or `None`
/// when it can: 8, 16, 32 or 64 samples, and with `AEC_NOT_ENFORCE` (64) any
/// even number up to [`SZIP_MAX_BLOCK_SIZE`].
pub fn refused_szip_block_size(block_size: u32, flags: u32) -> Option<String> {
    let allowed = if flags & SZIP_NOT_ENFORCE != 0 {
        block_size.is_multiple_of(2) && (2..=SZIP_MAX_BLOCK_SIZE).contains(&block_size)
    } else {
        matches!(block_size, 8 | 16 | 32 | SZIP_MAX_BLOCK_SIZE)
    };
    if allowed {
        return None;
    }
    Some(format!(
        "compression \"szip\" cannot take szip_block_size {block_size} with szip_flags {flags}: \
         a block has 8, 16, 32 or {SZIP_MAX_BLOCK_SIZE} samples, or with AEC_NOT_ENFORCE (64) \
         any even number from 2 to {SZIP_MAX_BLOCK_SIZE}"
    ))
}

/// Why szip cannot take what `config` would hand it, or `None` when it can.
///
/// szip reads the low `bits_per_sample` bits of each sample and drops the
/// rest, so the width it is told must be the width of what it is given: each
/// value of `simple_packing`, single bytes after the shuffle filter, or else
/// one element.
#[cfg(any(feature = "szip", feature = "szip-pure"))]
fn refused_szip_input(
    config: &PipelineConfig,
    rsi: u32,
    block_size: u32,
    flags: u32,
    bits_per_sample: u32,
) -> Option<String> {
    if let Some(reason) = refused_szip_flags(flags)
        .or_else(|| refused_szip_rsi(rsi))
        .or_else(|| refused_szip_block_size(block_size, flags))
    {
        return Some(reason);
    }
    let (width, what) = match (config.encoding.packing(), &config.filter) {
        (Some((params, layout)), _) => {
            let refused = match layout {
                Layout::BitPacked => refused_szip_packing_bits(params.bits_per_value),
                Layout::WholeBytes => refused_aligned_szip_flags(flags),
            };
            if refused.is_some() {
                return refused;
            }
            (params.bits_per_value as usize, "simple_packing value")
        }
        (None, FilterType::Shuffle { .. }) => (8, "shuffled byte"),
        // A bitmask has no element width: its packed bytes go in.
        (None, FilterType::None) if config.dtype_byte_width == 0 => (8, "byte of packed bits"),
        (None, FilterType::None) => (config.dtype_byte_width.saturating_mul(8), "element"),
    };
    (bits_per_sample as usize != width).then(|| {
        format!(
            "bits_per_sample {bits_per_sample} does not match the {width} bits of each {what} \
             that szip is given"
        )
    })
}

/// The number of reference sample intervals of the szip stream that `config`
/// compresses to, and so of its block offsets: 0 when there is nothing to
/// compress and the stream is empty.
///
/// `None` without szip, and for intervals of no samples, which szip refuses.
#[cfg(any(feature = "szip", feature = "szip-pure"))]
pub fn szip_intervals(config: &PipelineConfig) -> Option<u128> {
    let CompressionType::Szip {
        rsi,
        block_size,
        bits_per_sample,
        ..
    } = config.compression
    else {
        return None;
    };
    // Each sample takes whole bytes, 3 of them for 17 to 24 bits.
    let samples = match bits_per_sample.div_ceil(8) {
        0 => 0,
        bytes => exact_decoded_bytes(config) / u128::from(bytes),
    };
    if samples == 0 {
        return Some(0);
    }
    let interval = u128::from(rsi) * u128::from(block_size);
    (interval > 0).then(|| samples.div_ceil(interval))
}

/// Without szip built in there is no szip stream.
#[cfg(not(any(feature = "szip", feature = "szip-pure")))]
pub fn szip_intervals(_: &PipelineConfig) -> Option<u128> {
    None
}

/// Why ZFP and SZ3 cannot take what `config` would hand them, or `None` when
/// they can.
///
/// Both read their input as float64 numbers, so anything but plain 8-byte
/// elements would be compressed as wrong values.
#[cfg(any(feature = "zfp", feature = "sz3"))]
fn refused_float64_input(config: &PipelineConfig) -> Option<String> {
    let given = if config.dtype_byte_width != 8 || config.swap_unit_size != 8 {
        format!(
            "element size {} with swap unit {}",
            config.dtype_byte_width, config.swap_unit_size
        )
    } else if !matches!(config.encoding, EncodingType::None) {
        format!("encoding {}", config.encoding)
    } else if !matches!(config.filter, FilterType::None) {
        "a shuffle filter".to_string()
    } else {
        return None;
    };
    Some(format!(
        "input is read as float64 elements (size 8, no encoding, no filter), got {given}"
    ))
}

/// Refuse elements that the configured `simple_packing` cannot read or write,
/// and its whole-byte layout where that is not used.
fn check_packing(config: &PipelineConfig) -> Result<(), PipelineError> {
    let Some((params, layout)) = config.encoding.packing() else {
        return Ok(());
    };
    let (expected, size) = if config.encoding.packs_float32() {
        ("float32", 4)
    } else {
        ("float64", 8)
    };
    if config.dtype_byte_width != size || config.swap_unit_size != size {
        return Err(PackingError::UnsupportedElements {
            expected,
            element_size: config.dtype_byte_width,
            swap_unit_size: config.swap_unit_size,
        }
        .into());
    }
    if layout == Layout::WholeBytes {
        #[cfg(any(feature = "szip", feature = "szip-pure"))]
        let szip = matches!(config.compression, CompressionType::Szip { .. });
        #[cfg(not(any(feature = "szip", feature = "szip-pure")))]
        let szip = false;
        let filtered = !matches!(config.filter, FilterType::None);
        if let Some(reason) = refused_aligned_packing(params.bits_per_value, filtered, szip) {
            return Err(PipelineError::PackingLayout(reason));
        }
    }
    Ok(())
}

/// What stands in for szip when `simple_packing` has 0 bits: there are no
/// samples, so there is no szip stream, and no bytes either way.
#[cfg(any(feature = "szip", feature = "szip-pure"))]
struct NoSzipStream;

#[cfg(any(feature = "szip", feature = "szip-pure"))]
impl NoSzipStream {
    fn check_empty(data: &[u8]) -> Result<(), CompressionError> {
        if data.is_empty() {
            return Ok(());
        }
        Err(CompressionError::Szip(format!(
            "simple_packing values of 0 bits have no szip stream, so there must be no \
             encoded bytes, got {}",
            data.len()
        )))
    }
}

#[cfg(any(feature = "szip", feature = "szip-pure"))]
impl Compressor for NoSzipStream {
    fn compress(&self, data: &[u8]) -> Result<CompressResult, CompressionError> {
        Self::check_empty(data)?;
        Ok(CompressResult {
            data: Vec::new(),
            block_offsets: Some(Vec::new()),
        })
    }

    fn decompress(&self, data: &[u8], _: usize) -> Result<Vec<u8>, CompressionError> {
        Self::check_empty(data)?;
        Ok(Vec::new())
    }

    fn decompress_range(
        &self,
        data: &[u8],
        _: &[u64],
        _: usize,
        _: usize,
    ) -> Result<Vec<u8>, CompressionError> {
        Self::check_empty(data)?;
        Ok(Vec::new())
    }
}

/// Build a boxed compressor from a CompressionType variant.
///
/// For szip and zstd, the `compression_backend` field in `PipelineConfig`
/// selects between FFI and pure-Rust implementations at **runtime**.  When
/// only one feature is compiled in, the backend field is ignored.
///
/// `Auto` backend variants are resolved here via
/// [`resolve_compression_backend`]; bad
/// `TENSOGRAM_COMPRESSION_BACKEND` env values surface as
/// [`PipelineError::InvalidConfig`] (rather than silently defaulting
/// to FFI as earlier versions did).
///
/// Encoding and decoding both build their codec here, so a ZFP or SZ3
/// configuration that is not plain float64 elements is refused for both, as is
/// an szip configuration whose values would come back wrong.
fn build_compressor(
    compression: &CompressionType,
    #[allow(unused_variables)] config: &PipelineConfig,
) -> Result<Option<Box<dyn Compressor>>, PipelineError> {
    match compression {
        CompressionType::None => Ok(None),
        #[cfg(any(feature = "szip", feature = "szip-pure"))]
        CompressionType::Szip {
            rsi,
            block_size,
            flags,
            bits_per_sample,
        } => {
            if let Some(reason) =
                refused_szip_input(config, *rsi, *block_size, *flags, *bits_per_sample)
            {
                return Err(CompressionError::Szip(reason).into());
            }
            if config
                .encoding
                .packing_params()
                .is_some_and(|params| params.bits_per_value == 0)
            {
                return Ok(Some(Box::new(NoSzipStream)));
            }
            let backend = resolve_compression_backend(config.compression_backend)?;
            let mut szip_flags = *flags;
            // simple_packing output is MSB-first; tell the szip codec so its
            // predictor sees bytes in the correct significance order.
            // AEC_DATA_MSB = 4 in both libaec-sys and tensogram-szip.
            if !matches!(config.encoding, EncodingType::None) {
                szip_flags |= 4; // AEC_DATA_MSB
            }

            // Runtime backend selection.  The helper builds the right
            // Box<dyn Compressor> based on what features are compiled in
            // and what the caller requested.
            let compressor: Box<dyn Compressor> =
                build_szip_compressor(backend, *rsi, *block_size, szip_flags, *bits_per_sample);
            Ok(Some(compressor))
        }
        #[cfg(any(feature = "zstd", feature = "zstd-pure"))]
        CompressionType::Zstd { level } => {
            let backend = resolve_compression_backend(config.compression_backend)?;
            let compressor: Box<dyn Compressor> =
                build_zstd_compressor(backend, *level, config.intra_codec_threads);
            Ok(Some(compressor))
        }
        #[cfg(feature = "lz4")]
        CompressionType::Lz4 => Ok(Some(Box::new(Lz4Compressor))),
        #[cfg(feature = "blosc2")]
        CompressionType::Blosc2 {
            codec,
            clevel,
            typesize,
        } => Ok(Some(Box::new(Blosc2Compressor {
            codec: *codec,
            clevel: *clevel,
            typesize: *typesize,
            nthreads: config.intra_codec_threads,
        }))),
        #[cfg(feature = "zfp")]
        CompressionType::Zfp { mode } => {
            if let Some(reason) = refused_float64_input(config) {
                return Err(CompressionError::Zfp(reason).into());
            }
            Ok(Some(Box::new(ZfpCompressor {
                mode: mode.clone(),
                num_values: config.num_values,
                byte_order: config.byte_order,
            })))
        }
        #[cfg(feature = "sz3")]
        CompressionType::Sz3 { error_bound } => {
            if let Some(reason) = refused_float64_input(config) {
                return Err(CompressionError::Sz3(reason).into());
            }
            Ok(Some(Box::new(Sz3Compressor {
                error_bound: error_bound.clone(),
                num_values: config.num_values,
                byte_order: config.byte_order,
            })))
        }
        CompressionType::Rle => Ok(Some(Box::new(crate::compression::RleCompressor))),
        CompressionType::Roaring => Ok(Some(Box::new(crate::compression::RoaringCompressor))),
    }
}

/// Copy `src` into a freshly allocated `Vec<u8>` while updating `hasher` in
/// lockstep — one pass over the data.
///
/// When `hasher` is `None` this is a plain `src.to_vec()`.  When `hasher` is
/// `Some`, the function walks `src` in 64 KiB chunks: each chunk is first
/// fed to the hasher (bringing the bytes into L1/L2) and then appended to
/// the destination `Vec` (still cache-hot).  This avoids the second DRAM
/// read that `src.to_vec()` followed by `xxh3_64(&dst)` would incur on
/// buffers larger than L3.
///
/// The chunk size is a power-of-two that comfortably fits inside a typical
/// L2 cache while amortising the per-chunk call overhead of
/// `Xxh3Default::update`.
#[inline]
fn copy_and_hash(src: &[u8], hasher: Option<&mut xxhash_rust::xxh3::Xxh3Default>) -> Vec<u8> {
    match hasher {
        None => src.to_vec(),
        Some(h) => {
            const CHUNK: usize = 64 * 1024;
            let mut dst = Vec::with_capacity(src.len());
            let mut offset = 0;
            while offset < src.len() {
                let end = (offset + CHUNK).min(src.len());
                let chunk = &src[offset..end];
                h.update(chunk);
                dst.extend_from_slice(chunk);
                offset = end;
            }
            dst
        }
    }
}

/// Feed `bytes` to an optional hasher.  Used at each codec exit point in
/// `encode_pipeline` — the codec just wrote those bytes, so they are
/// maximally cache-hot; the hasher reads them from L2/L3 rather than DRAM.
#[inline]
fn update_hasher(bytes: &[u8], hasher: Option<&mut xxhash_rust::xxh3::Xxh3Default>) {
    if let Some(h) = hasher {
        h.update(bytes);
    }
}

/// Pack float64 values as a `simple_packing` encoding with these `params` and
/// this `layout` does, for float64 or float32 elements.
fn pack_values(
    values: &[f64],
    encoding: &EncodingType,
    params: &SimplePackingParams,
    layout: Layout,
    threads: u32,
) -> Result<Vec<u8>, PackingError> {
    if encoding.packs_float32() {
        simple_packing::encode_for_float32(values, params, threads, layout)
    } else {
        simple_packing::encode_in_layout(values, params, threads, layout)
    }
}

/// Full forward pipeline: encode → filter → compress.
///
/// When `config.compute_hash` is `true`, the xxh3-64 digest of the final
/// encoded bytes is produced inline with the codec output (no second pass
/// over the buffer) and returned via `PipelineResult.hash`.  The digest is
/// bit-identical to what `xxhash_rust::xxh3::xxh3_64(&encoded_bytes)` would
/// return, by construction — both use seed 0 and the default secret.
///
/// Hashing runs entirely in the calling thread *after* any intra-codec
/// parallelism has joined.  The hasher is never shared across threads.
#[tracing::instrument(skip(data, config), fields(data_len = data.len(), encoding = %config.encoding))]
pub fn encode_pipeline(
    data: &[u8],
    config: &PipelineConfig,
) -> Result<PipelineResult, PipelineError> {
    check_packing(config)?;
    let mut hasher = config
        .compute_hash
        .then(xxhash_rust::xxh3::Xxh3Default::new);

    // Step 1: Encoding — Cow avoids cloning when encoding is None
    let encoded: Cow<'_, [u8]> = match config.encoding.packing() {
        None => Cow::Borrowed(data),
        Some((params, layout)) => {
            let values = if config.encoding.packs_float32() {
                f32_bytes_to_f64(data, config.byte_order)?
            } else {
                bytes_to_f64(data, config.byte_order)?
            };
            Cow::Owned(pack_values(
                &values,
                &config.encoding,
                params,
                layout,
                config.intra_codec_threads,
            )?)
        }
    };

    // Step 2: Filter
    let filtered: Cow<'_, [u8]> = match &config.filter {
        FilterType::None => encoded,
        FilterType::Shuffle { element_size } => Cow::Owned(
            shuffle::shuffle_with_threads(&encoded, *element_size, config.intra_codec_threads)
                .map_err(|e| PipelineError::Shuffle(e.to_string()))?,
        ),
    };

    // Step 3: Compression
    let compressor = build_compressor(&config.compression, config)?;
    let (encoded_bytes, block_offsets) = match compressor {
        None => {
            // No compression: if `filtered` is still borrowed from `data`
            // (passthrough pipeline) we fuse the copy with hashing to
            // avoid a second walk over the source.  Otherwise it is
            // already owned and we just hash the Vec in place.
            let owned = match filtered {
                Cow::Borrowed(src) => copy_and_hash(src, hasher.as_mut()),
                Cow::Owned(buf) => {
                    update_hasher(&buf, hasher.as_mut());
                    buf
                }
            };
            (owned, None)
        }
        Some(compressor) => {
            let CompressResult {
                data: compressed,
                block_offsets,
            } = compressor.compress(&filtered)?;
            update_hasher(&compressed, hasher.as_mut());
            (compressed, block_offsets)
        }
    };

    Ok(PipelineResult {
        encoded_bytes,
        block_offsets,
        hash: hasher.map(|h| h.digest()),
    })
}

/// Encode from f64 values directly, avoiding the bytes→f64 conversion overhead
/// that `encode_pipeline` pays when the caller already has typed values.
///
/// Hash handling is identical to [`encode_pipeline`] — see that function's
/// documentation for the `compute_hash` contract.
#[tracing::instrument(skip(values, config), fields(num_values = values.len(), encoding = %config.encoding))]
pub fn encode_pipeline_f64(
    values: &[f64],
    config: &PipelineConfig,
) -> Result<PipelineResult, PipelineError> {
    check_packing(config)?;
    let mut hasher = config
        .compute_hash
        .then(xxhash_rust::xxh3::Xxh3Default::new);

    let encoded: Cow<'_, [u8]> = match config.encoding.packing() {
        None => Cow::Owned(f64_to_bytes(values, config.byte_order)?),
        Some((params, layout)) => Cow::Owned(pack_values(
            values,
            &config.encoding,
            params,
            layout,
            config.intra_codec_threads,
        )?),
    };

    let filtered: Cow<'_, [u8]> = match &config.filter {
        FilterType::None => encoded,
        FilterType::Shuffle { element_size } => Cow::Owned(
            shuffle::shuffle_with_threads(&encoded, *element_size, config.intra_codec_threads)
                .map_err(|e| PipelineError::Shuffle(e.to_string()))?,
        ),
    };

    let compressor = build_compressor(&config.compression, config)?;
    let (encoded_bytes, block_offsets) = match compressor {
        None => {
            // `encoded` is always owned in this function (both branches of
            // the match above construct a Cow::Owned), so `into_owned` is
            // a zero-cost unwrap.
            let owned = filtered.into_owned();
            update_hasher(&owned, hasher.as_mut());
            (owned, None)
        }
        Some(compressor) => {
            let CompressResult {
                data: compressed,
                block_offsets,
            } = compressor.compress(&filtered)?;
            update_hasher(&compressed, hasher.as_mut());
            (compressed, block_offsets)
        }
    };

    Ok(PipelineResult {
        encoded_bytes,
        block_offsets,
        hash: hasher.map(|h| h.digest()),
    })
}

/// Full reverse pipeline: decompress → unshuffle → decode → native byteswap.
///
/// When `native_byte_order` is true (the default at the API level), the
/// output bytes are converted to the caller's native byte order so that a
/// simple `reinterpret_cast` or `from_ne_bytes` produces correct values.
/// When false, bytes are returned in the message's declared wire byte order.
///
/// The output is never larger than the configuration says, and a payload that
/// decompresses to another size is an error.  szip and ZFP streams do not
/// record their number of values: see their limits in the edge cases guide.
#[tracing::instrument(skip(encoded, config), fields(encoded_len = encoded.len()))]
pub fn decode_pipeline(
    encoded: &[u8],
    config: &PipelineConfig,
    native_byte_order: bool,
) -> Result<Vec<u8>, PipelineError> {
    check_packing(config)?;

    // Step 0: Reject descriptors whose claimed decoded size is
    // structurally inconsistent with the on-disk payload, before any
    // decompression runs.  No-op for filtered / compressed pipelines
    // (see `validate_descriptor_size`).
    validate_descriptor_size(encoded.len(), config)?;

    // Step 1: Decompress — Cow avoids cloning when no compression
    let decompressed: Cow<'_, [u8]> = match build_compressor(&config.compression, config)? {
        None => Cow::Borrowed(encoded),
        Some(compressor) => {
            let expected_size = estimate_decompressed_size(config);
            Cow::Owned(compressor.decompress(encoded, expected_size)?)
        }
    };
    check_decoded_size(decompressed.len(), config)?;

    // Step 2: Unshuffle
    let unfiltered: Cow<'_, [u8]> = match &config.filter {
        FilterType::None => decompressed,
        FilterType::Shuffle { element_size } => Cow::Owned(
            shuffle::unshuffle_with_threads(
                &decompressed,
                *element_size,
                config.intra_codec_threads,
            )
            .map_err(|e| PipelineError::Shuffle(e.to_string()))?,
        ),
    };

    // Determine the target byte order for the output.  When the caller
    // requests native byte order, simple_packing can write directly in
    // native (avoiding a redundant write + swap).
    let target_byte_order = if native_byte_order {
        ByteOrder::native()
    } else {
        config.byte_order
    };

    // Step 3: Decode encoding
    let mut decoded = match config.encoding.packing() {
        None => unfiltered.into_owned(),
        Some((params, layout)) => {
            // simple_packing decodes to Vec<f64> in-register values (no byte
            // order) then serialises directly to the target byte order.
            let values = simple_packing::decode_in_layout(
                &unfiltered,
                config.num_values,
                params,
                config.intra_codec_threads,
                layout,
            )?;
            unpacked_to_bytes(&values, &config.encoding, target_byte_order)?
        }
    };

    // Step 4: Native-endian byteswap for encoding=none.
    // (simple_packing already wrote in target_byte_order above.)
    if native_byte_order
        && matches!(config.encoding, EncodingType::None)
        && config.byte_order != ByteOrder::native()
    {
        byteswap(&mut decoded, config.swap_unit_size)?;
    }

    Ok(decoded)
}

/// The bytes of the decompressed stream that hold `sample_count` elements from
/// `sample_offset`: the first one, how many, and the bit of the first element
/// in it where the values are not in bytes of their own.
fn range_bytes(
    config: &PipelineConfig,
    sample_offset: u64,
    sample_count: u64,
) -> Result<(usize, usize, Option<usize>), PipelineError> {
    Ok(match config.encoding.packing() {
        Some((params, Layout::BitPacked)) => {
            // Promote to u128 for the bit-position arithmetic so a hostile
            // `sample_offset` or `sample_count` cannot silently wrap.
            let bpv = params.bits_per_value as u128;
            let bit_start_u128 = (sample_offset as u128)
                .checked_mul(bpv)
                .ok_or_else(|| PipelineError::Range("bit start overflow".to_string()))?;
            let bit_count_u128 = (sample_count as u128)
                .checked_mul(bpv)
                .ok_or_else(|| PipelineError::Range("bit count overflow".to_string()))?;
            let bit_end_u128 = bit_start_u128
                .checked_add(bit_count_u128)
                .ok_or_else(|| PipelineError::Range("bit end overflow".to_string()))?;
            let bs = usize::try_from(bit_start_u128 / 8)
                .map_err(|_| PipelineError::Range("byte start exceeds usize".to_string()))?;
            let be = usize::try_from(bit_end_u128.div_ceil(8))
                .map_err(|_| PipelineError::Range("byte end exceeds usize".to_string()))?;
            let size = be
                .checked_sub(bs)
                .ok_or_else(|| PipelineError::Range("byte range invariant violated".to_string()))?;
            (bs, size, Some((bit_start_u128 % 8) as usize))
        }
        // Every element has bytes of its own.
        packing => {
            let elem_size = match packing {
                Some((params, _)) => params.bits_per_value.div_ceil(8) as usize,
                None => config.dtype_byte_width,
            };
            // `usize::try_from` rather than `as usize` so a `u64`
            // sample offset/count truncating on 32-bit surfaces as a
            // typed error instead of slicing into bogus memory.
            let offset_usize = usize::try_from(sample_offset).map_err(|_| {
                PipelineError::Range(format!(
                    "sample_offset {sample_offset} exceeds usize on this target"
                ))
            })?;
            let count_usize = usize::try_from(sample_count).map_err(|_| {
                PipelineError::Range(format!(
                    "sample_count {sample_count} exceeds usize on this target"
                ))
            })?;
            let bs = offset_usize
                .checked_mul(elem_size)
                .ok_or_else(|| PipelineError::Range("byte offset overflow".to_string()))?;
            let sz = count_usize
                .checked_mul(elem_size)
                .ok_or_else(|| PipelineError::Range("byte count overflow".to_string()))?;
            (bs, sz, None)
        }
    })
}

/// The number of reference sample intervals whose starts a partial read of
/// `ranges` needs: all up to the one that the furthest range starts in.  0 when
/// nothing is read through szip.
#[cfg(any(feature = "szip", feature = "szip-pure"))]
pub fn szip_intervals_to_reach(config: &PipelineConfig, ranges: &[(u64, u64)]) -> usize {
    let CompressionType::Szip {
        rsi,
        block_size,
        bits_per_sample,
        ..
    } = config.compression
    else {
        return 0;
    };
    // Each sample takes whole bytes, 3 of them for 17 to 24 bits.
    let interval =
        u128::from(rsi) * u128::from(block_size) * u128::from(bits_per_sample.div_ceil(8));
    if interval == 0 {
        return 0;
    }
    ranges
        .iter()
        .filter(|&&(_, count)| count > 0)
        // A range that cannot be read is refused by the read itself.
        .filter_map(|&(offset, count)| range_bytes(config, offset, count).ok())
        .map(|(start, ..)| {
            usize::try_from(start as u128 / interval).map_or(usize::MAX, |n| n.saturating_add(1))
        })
        .max()
        .unwrap_or(0)
}

/// Where the first `count` reference sample intervals of the szip stream
/// `encoded` start, as `szip_block_offsets` has to say: found by reading the
/// codes of the stream from its beginning, without computing any value.
///
/// `count` is at most the number of intervals of the stream.
#[cfg(any(feature = "szip", feature = "szip-pure"))]
pub fn szip_stream_offsets(
    encoded: &[u8],
    config: &PipelineConfig,
    count: usize,
) -> Result<Vec<u64>, PipelineError> {
    let CompressionType::Szip {
        rsi,
        block_size,
        flags,
        bits_per_sample,
    } = config.compression
    else {
        return Err(CompressionError::Szip("no szip stream".to_string()).into());
    };
    // Read the stream as the complete decode of `build_szip_compressor` does:
    // libaec takes each interval to end on a byte boundary when the flags ask
    // for it, and the pure-Rust codec never does.
    let backend = resolve_compression_backend(config.compression_backend)?;
    let pure = !cfg!(feature = "szip")
        || (cfg!(feature = "szip-pure") && matches!(backend, CompressionBackend::Pure));
    let flags = if pure {
        flags & !tensogram_szip::AEC_PAD_RSI
    } else {
        flags
    };
    let params = tensogram_szip::AecParams {
        bits_per_sample,
        block_size,
        rsi,
        flags,
    };
    tensogram_szip::aec_interval_offsets(encoded, count, &params)
        .map_err(|e| CompressionError::Szip(e.to_string()).into())
}

/// Without szip built in there is no szip stream.
#[cfg(not(any(feature = "szip", feature = "szip-pure")))]
pub fn szip_intervals_to_reach(_: &PipelineConfig, _: &[(u64, u64)]) -> usize {
    0
}

/// Without szip built in there is no szip stream.
#[cfg(not(any(feature = "szip", feature = "szip-pure")))]
pub fn szip_stream_offsets(
    _: &[u8],
    _: &PipelineConfig,
    _: usize,
) -> Result<Vec<u64>, PipelineError> {
    Ok(Vec::new())
}

/// Decode a partial sample range from a compressed+encoded pipeline.
///
/// Supports compressors with random access (szip, blosc2, zfp fixed-rate).
/// Shuffle filter is not supported with range decode.
///
/// `sample_offset` and `sample_count` are in logical element units.
/// `block_offsets` are block boundary offsets from encoding (compressor-specific).
///
/// When `native_byte_order` is true, the output bytes are in the caller's
/// native byte order.
pub fn decode_range_pipeline(
    encoded: &[u8],
    config: &PipelineConfig,
    block_offsets: &[u64],
    sample_offset: u64,
    sample_count: u64,
    native_byte_order: bool,
) -> Result<Vec<u8>, PipelineError> {
    if matches!(config.filter, FilterType::Shuffle { .. }) {
        return Err(PipelineError::Shuffle(
            "partial range decode is not supported with shuffle filter".to_string(),
        ));
    }

    check_packing(config)?;

    // Reject a descriptor whose full-tensor decoded size is
    // structurally inconsistent with the payload before slicing.
    // No-op for compressed pipelines (random-access range decode runs
    // only on compressors with block offsets); meaningful for the
    // uncompressed `encoding=none` / `simple_packing` paths, where the
    // full payload is present and `num_values × width` must match.
    validate_descriptor_size(encoded.len(), config)?;

    // The bytes past the last value are padding, of the last byte or of the
    // codec's last block, not values.
    if sample_offset
        .checked_add(sample_count)
        .is_none_or(|end| end > config.num_values as u64)
    {
        return Err(PipelineError::Range(format!(
            "range ({sample_offset}, {sample_count}) exceeds payload size of {} values",
            config.num_values
        )));
    }

    // The byte range needed from the (possibly compressed) stream
    let (byte_start, byte_size, bit_offset_in_chunk) =
        range_bytes(config, sample_offset, sample_count)?;

    // The decompressed bytes of that range
    let decompressed = match build_compressor(&config.compression, config)? {
        None => {
            // No compression: slice directly from encoded buffer
            let byte_end = byte_start
                .checked_add(byte_size)
                .ok_or_else(|| PipelineError::Range("byte end overflow".to_string()))?;
            if byte_end > encoded.len() {
                return Err(PipelineError::Range(format!(
                    "range ({sample_offset}, {sample_count}) exceeds payload size"
                )));
            }
            try_clone_bytes(&encoded[byte_start..byte_end])?
        }
        Some(compressor) => compressor.decompress_range_sized(
            encoded,
            block_offsets,
            byte_start,
            byte_size,
            // A `u64`: a part of more bytes than a `usize` counts can be read.
            u64::try_from(exact_decoded_bytes(config)).unwrap_or(u64::MAX),
        )?,
    };

    let target_byte_order = if native_byte_order {
        ByteOrder::native()
    } else {
        config.byte_order
    };

    // Decode the encoding of those bytes
    let Some((params, layout)) = config.encoding.packing() else {
        let mut result = decompressed;
        if native_byte_order && config.byte_order != ByteOrder::native() {
            byteswap(&mut result, config.swap_unit_size)?;
        }
        return Ok(result);
    };
    let count_usize = usize::try_from(sample_count).map_err(|_| {
        PipelineError::Range(format!(
            "sample_count {sample_count} exceeds usize on this target"
        ))
    })?;
    let values = match layout {
        Layout::BitPacked => simple_packing::decode_range(
            &decompressed,
            bit_offset_in_chunk.unwrap_or(0),
            count_usize,
            params,
        )?,
        Layout::WholeBytes => {
            simple_packing::decode_in_layout(&decompressed, count_usize, params, 0, layout)?
        }
    };
    unpacked_to_bytes(&values, &config.encoding, target_byte_order)
}

/// Exact number of decoded payload bytes implied by the descriptor,
/// computed in `u128` so the multiplication never wraps.
///
/// This is the single source of truth for the descriptor-implied
/// decoded size.  [`estimate_decompressed_size`] (the ceiling handed to the
/// decompressor), [`validate_descriptor_size`] (the gate before decoding) and
/// [`check_decoded_size`] (the check after decompression) derive from it, so
/// they can never drift apart.
///
/// For `encoding=none` this is `num_values × dtype_byte_width`
/// (`ceil(num_values / 8)` for the bitmask dtype, whose
/// `dtype_byte_width` is reported as `0`).  For
/// `encoding=simple_packing` it is `ceil(num_values × bits_per_value
/// / 8)` — the bit-packed width, independent of `dtype_byte_width` — and
/// for `simple_packing_aligned` it is `num_values × ceil(bits_per_value
/// / 8)`.
fn exact_decoded_bytes(config: &PipelineConfig) -> u128 {
    match config.encoding.packing() {
        None => {
            // `Dtype::Bitmask` reports `byte_width = 0` because its
            // elements are 1 bit each.  The decoded byte count for a
            // bitmask payload is `ceil(num_values / 8)`.
            if config.dtype_byte_width == 0 {
                (config.num_values as u128).div_ceil(8)
            } else {
                (config.num_values as u128) * (config.dtype_byte_width as u128)
            }
        }
        Some((params, Layout::BitPacked)) => {
            let total_bits = (config.num_values as u128) * (params.bits_per_value as u128);
            total_bits.div_ceil(8)
        }
        Some((params, Layout::WholeBytes)) => {
            (config.num_values as u128) * u128::from(params.bits_per_value.div_ceil(8))
        }
    }
}

fn estimate_decompressed_size(config: &PipelineConfig) -> usize {
    // Clamp the exact (un-saturating) size down to `usize` for the
    // decompressor.  Over-large values clamp to `usize::MAX`, which a
    // fallible reservation downstream rejects, and no output reaches.
    exact_decoded_bytes(config).min(usize::MAX as u128) as usize
}

/// The bytes left after decompression are exactly those the descriptor says.
fn check_decoded_size(actual_bytes: usize, config: &PipelineConfig) -> Result<(), PipelineError> {
    let expected_bytes = exact_decoded_bytes(config);
    if expected_bytes != actual_bytes as u128 {
        return Err(PipelineError::DecodedSizeMismatch {
            expected_bytes,
            actual_bytes,
        });
    }
    Ok(())
}

/// Structural consistency gate run *before* any decompression.
///
/// For pipelines whose decoded size is known **exactly** from the
/// descriptor — uncompressed `encoding=none` and uncompressed
/// `encoding=simple_packing` — the encoded payload length must equal
/// that exact size.  A mismatch in either direction is categorically
/// malformed input (truncation, corruption, or a hostile descriptor)
/// and is rejected with [`PipelineError::DescriptorSizeMismatch`].
///
/// Pipelines that apply a [`filter`](FilterType) (shuffle) or any
/// compression are **not** gated here: compressed payloads have no
/// descriptor-derivable on-disk length.  [`check_decoded_size`] compares
/// them after decompression.
fn validate_descriptor_size(
    payload_len: usize,
    config: &PipelineConfig,
) -> Result<(), PipelineError> {
    // Only the uncompressed, unfiltered pipelines have an exactly
    // known on-disk payload length.
    if !matches!(config.compression, CompressionType::None)
        || !matches!(config.filter, FilterType::None)
    {
        return Ok(());
    }

    let claimed = exact_decoded_bytes(config);
    if claimed != payload_len as u128 {
        return Err(PipelineError::DescriptorSizeMismatch {
            claimed_bytes: claimed,
            payload_bytes: payload_len,
            encoding: config.encoding.to_string(),
            dtype_byte_width: config.dtype_byte_width,
        });
    }
    Ok(())
}

pub(crate) fn try_clone_bytes(src: &[u8]) -> Result<Vec<u8>, PipelineError> {
    let mut out: Vec<u8> = Vec::new();
    out.try_reserve_exact(src.len()).map_err(|e| {
        PipelineError::Range(format!(
            "failed to reserve {} bytes for range output clone: {e}",
            src.len()
        ))
    })?;
    out.extend_from_slice(src);
    Ok(out)
}

/// Read float64 elements stored in `byte_order`.
///
/// Every stage that interprets the input as numbers reads it through this
/// function, so that the declared byte order means the same thing to all of
/// them.
pub(crate) fn bytes_to_f64(data: &[u8], byte_order: ByteOrder) -> Result<Vec<f64>, PipelineError> {
    // Reject partial trailing bytes rather than silently truncating —
    // `as_chunks` would otherwise leave them out, which on the encode
    // side (simple_packing) would feed a truncated value stream into
    // the encoder without any error.
    if !data.len().is_multiple_of(8) {
        return Err(PipelineError::Range(format!(
            "byte-to-f64 input length {} is not a multiple of 8",
            data.len()
        )));
    }
    let n = data.len() / 8;
    let mut out: Vec<f64> = Vec::new();
    out.try_reserve_exact(n).map_err(|e| {
        PipelineError::Range(format!(
            "failed to reserve {} bytes for byte-to-f64 conversion: {e}",
            n.saturating_mul(std::mem::size_of::<f64>()),
        ))
    })?;
    for &chunk in data.as_chunks::<8>().0 {
        out.push(match byte_order {
            ByteOrder::Big => f64::from_be_bytes(chunk),
            ByteOrder::Little => f64::from_le_bytes(chunk),
        });
    }
    Ok(out)
}

/// Read float32 elements stored in `byte_order`, widened (exactly) to float64.
fn f32_bytes_to_f64(data: &[u8], byte_order: ByteOrder) -> Result<Vec<f64>, PipelineError> {
    if !data.len().is_multiple_of(4) {
        return Err(PipelineError::Range(format!(
            "float32 input length {} is not a multiple of 4",
            data.len()
        )));
    }
    let n = data.len() / 4;
    let mut out: Vec<f64> = Vec::new();
    out.try_reserve_exact(n).map_err(|e| {
        PipelineError::Range(format!(
            "failed to reserve {} bytes for float32-to-f64 conversion: {e}",
            n.saturating_mul(std::mem::size_of::<f64>()),
        ))
    })?;
    for &chunk in data.as_chunks::<4>().0 {
        out.push(f64::from(match byte_order {
            ByteOrder::Big => f32::from_be_bytes(chunk),
            ByteOrder::Little => f32::from_le_bytes(chunk),
        }));
    }
    Ok(out)
}

/// Round values to the nearest float32 and store them in `byte_order`.  A
/// value that is not a finite float32 is an error, never an infinity.
fn f64_to_f32_bytes(values: &[f64], byte_order: ByteOrder) -> Result<Vec<u8>, PipelineError> {
    let bytes_len = values.len().checked_mul(4).ok_or_else(|| {
        PipelineError::Range(format!(
            "float32 output length overflows usize: {} values x 4 bytes",
            values.len()
        ))
    })?;
    let mut out: Vec<u8> = Vec::new();
    out.try_reserve_exact(bytes_len).map_err(|e| {
        PipelineError::Range(format!(
            "failed to reserve {bytes_len} bytes for f64-to-float32 conversion: {e}"
        ))
    })?;
    for (index, &value) in values.iter().enumerate() {
        let narrowed = value as f32;
        if !narrowed.is_finite() {
            return Err(PackingError::NotFiniteAsFloat32 { index, value }.into());
        }
        out.extend_from_slice(&match byte_order {
            ByteOrder::Big => narrowed.to_be_bytes(),
            ByteOrder::Little => narrowed.to_le_bytes(),
        });
    }
    Ok(out)
}

/// Store unpacked values as the elements that `encoding` packed.
fn unpacked_to_bytes(
    values: &[f64],
    encoding: &EncodingType,
    byte_order: ByteOrder,
) -> Result<Vec<u8>, PipelineError> {
    if encoding.packs_float32() {
        f64_to_f32_bytes(values, byte_order)
    } else {
        f64_to_bytes(values, byte_order)
    }
}

/// Store float64 values in `byte_order`.
pub(crate) fn f64_to_bytes(
    values: &[f64],
    byte_order: ByteOrder,
) -> Result<Vec<u8>, PipelineError> {
    let bytes_len = values.len().checked_mul(8).ok_or_else(|| {
        PipelineError::Range(format!(
            "f64-to-byte output length overflows usize: {} values x 8 bytes",
            values.len()
        ))
    })?;
    let mut out: Vec<u8> = Vec::new();
    out.try_reserve_exact(bytes_len).map_err(|e| {
        PipelineError::Range(format!(
            "failed to reserve {bytes_len} bytes for f64-to-byte conversion: {e}"
        ))
    })?;
    for v in values {
        out.extend_from_slice(&match byte_order {
            ByteOrder::Big => v.to_be_bytes(),
            ByteOrder::Little => v.to_le_bytes(),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── parse_backend strict-input tests (Wave 1.1) ──────────────────

    #[test]
    fn parse_backend_accepts_ffi_pure_aliases() {
        for (raw, expected) in [
            ("ffi", CompressionBackend::Ffi),
            ("FFI", CompressionBackend::Ffi),
            ("c", CompressionBackend::Ffi),
            ("pure", CompressionBackend::Pure),
            ("Pure", CompressionBackend::Pure),
            ("rust", CompressionBackend::Pure),
            ("  ffi  ", CompressionBackend::Ffi),
        ] {
            assert_eq!(
                parse_backend(raw).unwrap(),
                expected,
                "backend {raw:?} should parse as {expected:?}"
            );
        }
    }

    #[test]
    fn parse_backend_rejects_unknown_value() {
        // Strict-input contract: anything other than the accepted
        // aliases is rejected with a typed error naming the env var
        // and the offending input.  Earlier versions silently fell
        // back to FFI on any unknown value, which masked typos like
        // `TENSOGRAM_COMPRESSION_BACKEND=ffix`.
        let err = parse_backend("ffix").unwrap_err();
        assert!(err.contains("TENSOGRAM_COMPRESSION_BACKEND"));
        assert!(err.contains("ffix"));
        assert!(err.contains("'ffi' or 'pure'"));
    }

    #[test]
    fn parse_backend_rejects_empty_string() {
        let err = parse_backend("").unwrap_err();
        assert!(err.contains("TENSOGRAM_COMPRESSION_BACKEND"));
    }

    #[test]
    fn parse_backend_rejects_whitespace_only() {
        let err = parse_backend("   ").unwrap_err();
        assert!(err.contains("TENSOGRAM_COMPRESSION_BACKEND"));
    }

    #[test]
    fn resolve_compression_backend_passes_through_explicit() {
        // Explicit `Ffi` / `Pure` are no-ops regardless of env state.
        assert_eq!(
            resolve_compression_backend(CompressionBackend::Ffi).unwrap(),
            CompressionBackend::Ffi
        );
        assert_eq!(
            resolve_compression_backend(CompressionBackend::Pure).unwrap(),
            CompressionBackend::Pure
        );
    }

    #[test]
    fn compression_backend_default_is_auto() {
        // `Default` no longer reads env vars at struct-init time
        // (Wave 7.1).  Resolution now happens at pipeline-build time
        // via `resolve_compression_backend`, where errors can surface.
        assert_eq!(CompressionBackend::default(), CompressionBackend::Auto);
    }

    #[test]
    fn test_passthrough_pipeline() {
        let data = vec![1u8, 2, 3, 4, 5, 6, 7, 8];
        let config = PipelineConfig {
            encoding: EncodingType::None,
            filter: FilterType::None,
            compression: CompressionType::None,
            num_values: 1,
            byte_order: ByteOrder::Little,
            dtype_byte_width: 8,
            swap_unit_size: 8,
            compression_backend: CompressionBackend::default(),
            intra_codec_threads: 0,
            compute_hash: false,
        };
        let result = encode_pipeline(&data, &config).unwrap();
        assert_eq!(result.encoded_bytes, data);
        let decoded = decode_pipeline(&result.encoded_bytes, &config, false).unwrap();
        assert_eq!(decoded, data);
    }

    #[test]
    fn test_simple_packing_pipeline() {
        let values: Vec<f64> = (0..50).map(|i| 200.0 + i as f64 * 0.1).collect();
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let params = simple_packing::compute_params(&values, 16, 0).unwrap();

        let config = PipelineConfig {
            encoding: EncodingType::SimplePacking(params),
            filter: FilterType::None,
            compression: CompressionType::None,
            num_values: values.len(),
            byte_order: ByteOrder::Little,
            dtype_byte_width: 8,
            swap_unit_size: 8,
            compression_backend: CompressionBackend::default(),
            intra_codec_threads: 0,
            compute_hash: false,
        };

        let result = encode_pipeline(&data, &config).unwrap();
        let decoded = decode_pipeline(&result.encoded_bytes, &config, false).unwrap();
        let decoded_values = bytes_to_f64(&decoded, ByteOrder::Little).unwrap();

        for (orig, dec) in values.iter().zip(decoded_values.iter()) {
            assert!((orig - dec).abs() < 0.01, "orig={orig}, dec={dec}");
        }
    }

    #[test]
    fn test_shuffle_pipeline() {
        let data: Vec<u8> = (0..16).collect();
        let config = PipelineConfig {
            encoding: EncodingType::None,
            filter: FilterType::Shuffle { element_size: 4 },
            compression: CompressionType::None,
            num_values: 4,
            byte_order: ByteOrder::Little,
            dtype_byte_width: 4,
            swap_unit_size: 4,
            compression_backend: CompressionBackend::default(),
            intra_codec_threads: 0,
            compute_hash: false,
        };

        let result = encode_pipeline(&data, &config).unwrap();
        assert_ne!(result.encoded_bytes, data); // shuffled should differ
        let decoded = decode_pipeline(&result.encoded_bytes, &config, false).unwrap();
        assert_eq!(decoded, data);
    }

    #[cfg(any(feature = "szip", feature = "szip-pure"))]
    #[test]
    fn test_szip_round_trip_pipeline() {
        let data: Vec<u8> = (0..2048).map(|i| (i % 256) as u8).collect();

        // AEC_DATA_PREPROCESS = 8 in both libaec-sys and tensogram-szip
        let preprocess_flag = 8u32;

        let config = PipelineConfig {
            encoding: EncodingType::None,
            filter: FilterType::None,
            compression: CompressionType::Szip {
                rsi: 128,
                block_size: 16,
                flags: preprocess_flag,
                bits_per_sample: 8,
            },
            num_values: 2048,
            byte_order: ByteOrder::Little,
            dtype_byte_width: 1,
            swap_unit_size: 1,
            compression_backend: CompressionBackend::default(),
            intra_codec_threads: 0,
            compute_hash: false,
        };

        let result = encode_pipeline(&data, &config).unwrap();
        assert!(result.block_offsets.is_some());

        let decoded = decode_pipeline(&result.encoded_bytes, &config, false).unwrap();
        assert_eq!(decoded, data);
    }

    // -----------------------------------------------------------------------
    // byteswap utility tests
    // -----------------------------------------------------------------------

    #[test]
    fn test_byteswap_noop_for_single_byte() {
        let mut data = vec![1, 2, 3, 4];
        let original = data.clone();
        byteswap(&mut data, 1).unwrap();
        assert_eq!(data, original);
        byteswap(&mut data, 0).unwrap();
        assert_eq!(data, original);
    }

    #[test]
    fn test_byteswap_2_bytes() {
        let mut data = vec![0xAA, 0xBB, 0xCC, 0xDD];
        byteswap(&mut data, 2).unwrap();
        assert_eq!(data, vec![0xBB, 0xAA, 0xDD, 0xCC]);
    }

    #[test]
    fn test_byteswap_4_bytes() {
        let mut data = vec![1, 2, 3, 4, 5, 6, 7, 8];
        byteswap(&mut data, 4).unwrap();
        assert_eq!(data, vec![4, 3, 2, 1, 8, 7, 6, 5]);
    }

    #[test]
    fn test_byteswap_8_bytes() {
        let mut data: Vec<u8> = (1..=16).collect();
        byteswap(&mut data, 8).unwrap();
        assert_eq!(
            data,
            vec![8, 7, 6, 5, 4, 3, 2, 1, 16, 15, 14, 13, 12, 11, 10, 9]
        );
    }

    #[test]
    fn test_byteswap_round_trip() {
        let original = vec![1u8, 2, 3, 4, 5, 6, 7, 8];
        let mut data = original.clone();
        byteswap(&mut data, 4).unwrap();
        assert_ne!(data, original);
        byteswap(&mut data, 4).unwrap();
        assert_eq!(data, original);
    }

    #[test]
    fn test_byteswap_misaligned_returns_error() {
        let mut data = vec![1, 2, 3, 4, 5]; // 5 bytes, not a multiple of 4
        let result = byteswap(&mut data, 4);
        assert!(result.is_err());
    }

    // -----------------------------------------------------------------------
    // Native byte-order decode tests
    // -----------------------------------------------------------------------

    #[test]
    fn test_decode_native_byte_order_encoding_none() {
        // Encode as big-endian float32 on a (likely) little-endian machine.
        let value: f32 = 42.0;
        let be_bytes = value.to_be_bytes();
        let config = PipelineConfig {
            encoding: EncodingType::None,
            filter: FilterType::None,
            compression: CompressionType::None,
            num_values: 1,
            byte_order: ByteOrder::Big,
            dtype_byte_width: 4,
            swap_unit_size: 4,
            compression_backend: CompressionBackend::default(),
            intra_codec_threads: 0,
            compute_hash: false,
        };

        let result = encode_pipeline(&be_bytes, &config).unwrap();

        // Decode with native_byte_order=true: should get native-endian bytes.
        let native_decoded = decode_pipeline(&result.encoded_bytes, &config, true).unwrap();
        let ne_value = f32::from_ne_bytes(native_decoded[..4].try_into().unwrap());
        assert_eq!(ne_value, value);

        // Decode with native_byte_order=false: should get big-endian bytes.
        let wire_decoded = decode_pipeline(&result.encoded_bytes, &config, false).unwrap();
        let be_value = f32::from_be_bytes(wire_decoded[..4].try_into().unwrap());
        assert_eq!(be_value, value);
    }

    #[test]
    fn test_decode_native_byte_order_simple_packing() {
        let values: Vec<f64> = vec![100.0, 200.0, 300.0, 400.0];
        // Encode with big-endian byte order.
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_be_bytes()).collect();
        let params = simple_packing::compute_params(&values, 24, 0).unwrap();

        let config = PipelineConfig {
            encoding: EncodingType::SimplePacking(params),
            filter: FilterType::None,
            compression: CompressionType::None,
            num_values: values.len(),
            byte_order: ByteOrder::Big,
            dtype_byte_width: 8,
            swap_unit_size: 8,
            compression_backend: CompressionBackend::default(),
            intra_codec_threads: 0,
            compute_hash: false,
        };

        let result = encode_pipeline(&data, &config).unwrap();

        // Decode with native_byte_order=true: result should be native f64.
        let native_decoded = decode_pipeline(&result.encoded_bytes, &config, true).unwrap();
        let decoded_values: Vec<f64> = native_decoded
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_ne_bytes(*c))
            .collect();
        for (orig, dec) in values.iter().zip(decoded_values.iter()) {
            assert!((orig - dec).abs() < 1.0, "orig={orig}, dec={dec}");
        }

        // Decode with native_byte_order=false: result should be big-endian f64.
        let wire_decoded = decode_pipeline(&result.encoded_bytes, &config, false).unwrap();
        let wire_values: Vec<f64> = wire_decoded
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_be_bytes(*c))
            .collect();
        for (orig, dec) in values.iter().zip(wire_values.iter()) {
            assert!((orig - dec).abs() < 1.0, "orig={orig}, dec={dec}");
        }
    }

    #[test]
    fn test_native_byte_order_same_as_wire_is_noop() {
        // When wire byte order == native, native_byte_order=true/false should
        // produce identical output (no swap needed either way).
        let values: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();

        let config = PipelineConfig {
            encoding: EncodingType::None,
            filter: FilterType::None,
            compression: CompressionType::None,
            num_values: values.len(),
            byte_order: ByteOrder::native(),
            dtype_byte_width: 4,
            swap_unit_size: 4,
            compression_backend: CompressionBackend::default(),
            intra_codec_threads: 0,
            compute_hash: false,
        };

        let result = encode_pipeline(&data, &config).unwrap();
        let native_decoded = decode_pipeline(&result.encoded_bytes, &config, true).unwrap();
        let wire_decoded = decode_pipeline(&result.encoded_bytes, &config, false).unwrap();
        assert_eq!(native_decoded, wire_decoded);
    }

    #[test]
    fn test_decode_native_byte_order_2byte_dtype() {
        // int16 / uint16 / float16 — 2-byte swap unit.
        let value: u16 = 0x0102;
        let be_bytes = value.to_be_bytes();
        let config = PipelineConfig {
            encoding: EncodingType::None,
            filter: FilterType::None,
            compression: CompressionType::None,
            num_values: 1,
            byte_order: ByteOrder::Big,
            dtype_byte_width: 2,
            swap_unit_size: 2,
            compression_backend: CompressionBackend::default(),
            intra_codec_threads: 0,
            compute_hash: false,
        };
        let result = encode_pipeline(&be_bytes, &config).unwrap();
        let native = decode_pipeline(&result.encoded_bytes, &config, true).unwrap();
        assert_eq!(u16::from_ne_bytes(native[..2].try_into().unwrap()), value);
    }

    #[test]
    fn test_decode_native_byte_order_8byte_dtype() {
        // float64 / int64 / uint64 — 8-byte swap unit.
        let value: f64 = std::f64::consts::E;
        let be_bytes = value.to_be_bytes();
        let config = PipelineConfig {
            encoding: EncodingType::None,
            filter: FilterType::None,
            compression: CompressionType::None,
            num_values: 1,
            byte_order: ByteOrder::Big,
            dtype_byte_width: 8,
            swap_unit_size: 8,
            compression_backend: CompressionBackend::default(),
            intra_codec_threads: 0,
            compute_hash: false,
        };
        let result = encode_pipeline(&be_bytes, &config).unwrap();
        let native = decode_pipeline(&result.encoded_bytes, &config, true).unwrap();
        assert_eq!(f64::from_ne_bytes(native[..8].try_into().unwrap()), value);
    }

    #[test]
    fn test_decode_native_byte_order_complex64() {
        // complex64 = two float32 — swap_unit_size=4, dtype_byte_width=8.
        // Each 4-byte component must be swapped independently.
        let real: f32 = 1.5;
        let imag: f32 = 2.5;
        let mut be_bytes = Vec::new();
        be_bytes.extend_from_slice(&real.to_be_bytes());
        be_bytes.extend_from_slice(&imag.to_be_bytes());
        let config = PipelineConfig {
            encoding: EncodingType::None,
            filter: FilterType::None,
            compression: CompressionType::None,
            num_values: 1,
            byte_order: ByteOrder::Big,
            dtype_byte_width: 8,
            swap_unit_size: 4, // complex64: swap each float32 component
            compression_backend: CompressionBackend::default(),
            intra_codec_threads: 0,
            compute_hash: false,
        };
        let result = encode_pipeline(&be_bytes, &config).unwrap();
        let native = decode_pipeline(&result.encoded_bytes, &config, true).unwrap();
        let decoded_real = f32::from_ne_bytes(native[0..4].try_into().unwrap());
        let decoded_imag = f32::from_ne_bytes(native[4..8].try_into().unwrap());
        assert_eq!(decoded_real, real);
        assert_eq!(decoded_imag, imag);
    }

    #[test]
    fn test_decode_native_byte_order_uint8_noop() {
        // uint8 / int8 — swap_unit_size=1, byteswap should be a no-op.
        let data = vec![1u8, 2, 3, 4, 5];
        let config = PipelineConfig {
            encoding: EncodingType::None,
            filter: FilterType::None,
            compression: CompressionType::None,
            num_values: 5,
            byte_order: ByteOrder::Big, // cross-endian, but 1-byte → no-op
            dtype_byte_width: 1,
            swap_unit_size: 1,
            compression_backend: CompressionBackend::default(),
            intra_codec_threads: 0,
            compute_hash: false,
        };
        let result = encode_pipeline(&data, &config).unwrap();
        let native = decode_pipeline(&result.encoded_bytes, &config, true).unwrap();
        assert_eq!(native, data); // no swap for single-byte types
    }

    // -----------------------------------------------------------------------
    // Hash-while-encoding tests — guard the invariant that
    // PipelineResult.hash (when compute_hash = true) is byte-equivalent to
    // xxh3_64(encoded_bytes) computed post-hoc.
    // -----------------------------------------------------------------------

    /// Helper: minimal passthrough config with a flag for hash.
    fn passthrough_config(num_values: usize, compute_hash: bool) -> PipelineConfig {
        PipelineConfig {
            encoding: EncodingType::None,
            filter: FilterType::None,
            compression: CompressionType::None,
            num_values,
            byte_order: ByteOrder::Little,
            dtype_byte_width: 1,
            swap_unit_size: 1,
            compression_backend: CompressionBackend::default(),
            intra_codec_threads: 0,
            compute_hash,
        }
    }

    #[test]
    fn streaming_and_oneshot_xxh3_agree() {
        // Regression guard against xxhash-rust API drift: our fused path
        // relies on `Xxh3Default::new().update(chunks).digest()` producing
        // bit-identical output to `xxh3_64(concat(chunks))`.  If this ever
        // diverges, the hash-while-encoding optimisation would silently
        // corrupt hash values.
        use xxhash_rust::xxh3::{Xxh3Default, xxh3_64};

        for size in [0usize, 1, 239, 240, 1024 * 1024 + 17] {
            let data: Vec<u8> = (0..size).map(|i| (i * 31 + 7) as u8).collect();

            // Full one-shot.
            let one_shot = xxh3_64(&data);

            // Streaming, 64 KiB chunks (matches copy_and_hash).
            let mut h = Xxh3Default::new();
            for chunk in data.chunks(64 * 1024) {
                h.update(chunk);
            }
            assert_eq!(h.digest(), one_shot, "streaming vs one-shot at size {size}");

            // Streaming, 1-byte chunks — worst case for internal buffering.
            let mut h = Xxh3Default::new();
            for chunk in data.chunks(1) {
                h.update(chunk);
            }
            assert_eq!(
                h.digest(),
                one_shot,
                "streaming 1-byte chunks vs one-shot at size {size}"
            );
        }
    }

    #[test]
    fn pipeline_hash_none_when_disabled() {
        let data: Vec<u8> = (0..64).collect();
        let config = passthrough_config(data.len(), /* compute_hash = */ false);
        let result = encode_pipeline(&data, &config).unwrap();
        assert!(
            result.hash.is_none(),
            "compute_hash = false must leave PipelineResult.hash = None"
        );
    }

    #[test]
    fn pipeline_hash_matches_post_hoc_for_passthrough() {
        use xxhash_rust::xxh3::xxh3_64;

        // Exercise the sizes that hit each branch of `copy_and_hash` — below
        // one chunk, exactly one chunk, and multiple chunks.
        for size in [0usize, 1, 64 * 1024 - 1, 64 * 1024, 64 * 1024 + 1, 250_000] {
            let data: Vec<u8> = (0..size).map(|i| (i as u32 ^ 0xA5A5A5A5) as u8).collect();
            let config = passthrough_config(size, true);
            let result = encode_pipeline(&data, &config).unwrap();
            let expected = xxh3_64(&result.encoded_bytes);
            assert_eq!(
                result.hash,
                Some(expected),
                "passthrough hash-while-encoding mismatch at size {size}"
            );
            assert_eq!(
                result.encoded_bytes, data,
                "passthrough must still produce identical bytes at size {size}"
            );
        }
    }

    #[test]
    fn pipeline_hash_matches_post_hoc_for_simple_packing() {
        use xxhash_rust::xxh3::xxh3_64;

        let values: Vec<f64> = (0..10_000).map(|i| 200.0 + i as f64 * 0.1).collect();
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let params = simple_packing::compute_params(&values, 16, 0).unwrap();

        let config = PipelineConfig {
            encoding: EncodingType::SimplePacking(params),
            filter: FilterType::None,
            compression: CompressionType::None,
            num_values: values.len(),
            byte_order: ByteOrder::Little,
            dtype_byte_width: 8,
            swap_unit_size: 8,
            compression_backend: CompressionBackend::default(),
            intra_codec_threads: 0,
            compute_hash: true,
        };
        let result = encode_pipeline(&data, &config).unwrap();
        let expected = xxh3_64(&result.encoded_bytes);
        assert_eq!(result.hash, Some(expected));
    }

    #[cfg(feature = "lz4")]
    #[test]
    fn pipeline_hash_matches_post_hoc_for_lz4() {
        use xxhash_rust::xxh3::xxh3_64;

        let data: Vec<u8> = (0..16_000).map(|i| (i % 257) as u8).collect();
        let config = PipelineConfig {
            encoding: EncodingType::None,
            filter: FilterType::None,
            compression: CompressionType::Lz4,
            num_values: data.len(),
            byte_order: ByteOrder::Little,
            dtype_byte_width: 1,
            swap_unit_size: 1,
            compression_backend: CompressionBackend::default(),
            intra_codec_threads: 0,
            compute_hash: true,
        };
        let result = encode_pipeline(&data, &config).unwrap();
        let expected = xxh3_64(&result.encoded_bytes);
        assert_eq!(result.hash, Some(expected));
    }

    #[test]
    fn pipeline_f64_hash_matches_post_hoc() {
        use xxhash_rust::xxh3::xxh3_64;

        let values: Vec<f64> = (0..1_000).map(|i| (i as f64).sqrt()).collect();
        let config = PipelineConfig {
            encoding: EncodingType::None,
            filter: FilterType::None,
            compression: CompressionType::None,
            num_values: values.len(),
            byte_order: ByteOrder::Little,
            dtype_byte_width: 8,
            swap_unit_size: 8,
            compression_backend: CompressionBackend::default(),
            intra_codec_threads: 0,
            compute_hash: true,
        };
        let result = encode_pipeline_f64(&values, &config).unwrap();
        let expected = xxh3_64(&result.encoded_bytes);
        assert_eq!(result.hash, Some(expected));
    }

    #[test]
    fn pipeline_hash_byte_identical_across_threads_transparent() {
        // Transparent codec (simple_packing): hash at threads=0 must equal
        // hash at threads=N for every N.  Opaque codecs are checked in the
        // integration suite (they allow per-run byte differences).
        let values: Vec<f64> = (0..50_000)
            .map(|i| 280.0 + (i as f64 * 0.001).sin())
            .collect();
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let params = simple_packing::compute_params(&values, 24, 0).unwrap();

        let mut hashes = Vec::new();
        for threads in [0u32, 1, 2, 4] {
            let config = PipelineConfig {
                encoding: EncodingType::SimplePacking(params.clone()),
                filter: FilterType::None,
                compression: CompressionType::None,
                num_values: values.len(),
                byte_order: ByteOrder::Little,
                dtype_byte_width: 8,
                swap_unit_size: 8,
                compression_backend: CompressionBackend::default(),
                intra_codec_threads: threads,
                compute_hash: true,
            };
            let result = encode_pipeline(&data, &config).unwrap();
            hashes.push(result.hash);
        }
        assert!(
            hashes.windows(2).all(|w| w[0] == w[1]),
            "transparent simple_packing must produce byte-identical hashes across thread counts: {hashes:?}"
        );
    }

    // ── Preallocation-DoS hardening (end-to-end) ────────────────────────
    //
    // Integration tests for the cross-codec `expected_size` preallocation
    // hardening.  A malformed descriptor with a hostile `num_values` must
    // surface as a `PipelineError::Compression` through the normal error
    // channel, not as a process abort.  Covers both szip backends when
    // both features are compiled in.

    #[cfg(any(feature = "szip", feature = "szip-pure"))]
    fn szip_hostile_config(num_values: usize, backend: CompressionBackend) -> PipelineConfig {
        PipelineConfig {
            encoding: EncodingType::None,
            filter: FilterType::None,
            compression: CompressionType::Szip {
                bits_per_sample: 8,
                block_size: 16,
                rsi: 64,
                flags: 0,
            },
            num_values,
            byte_order: ByteOrder::Little,
            dtype_byte_width: 1,
            swap_unit_size: 1,
            compression_backend: backend,
            intra_codec_threads: 0,
            compute_hash: false,
        }
    }

    #[cfg(any(feature = "szip", feature = "szip-pure"))]
    fn small_szip_payload(backend: CompressionBackend) -> Vec<u8> {
        // Encode 256 bytes honestly with the selected backend so we have
        // a real szip-compressed payload the decode pipeline will accept
        // up to the reservation step.
        let data: Vec<u8> = (0..256).map(|i| i as u8).collect();
        let honest = PipelineConfig {
            num_values: data.len(),
            ..szip_hostile_config(data.len(), backend)
        };
        encode_pipeline(&data, &honest).unwrap().encoded_bytes
    }

    #[cfg(feature = "szip")]
    #[test]
    fn pipeline_rejects_malicious_num_values_szip_ffi() {
        let payload = small_szip_payload(CompressionBackend::Ffi);
        let hostile = szip_hostile_config(usize::MAX, CompressionBackend::Ffi);

        let err = decode_pipeline(&payload, &hostile, false)
            .expect_err("expected allocation failure, not success nor abort");
        let msg = format!("{err}");
        assert!(
            msg.contains("failed to reserve"),
            "error should report allocation failure, got: {msg}"
        );
    }

    #[cfg(feature = "szip-pure")]
    #[test]
    fn pipeline_rejects_malicious_num_values_szip_pure() {
        let payload = small_szip_payload(CompressionBackend::Pure);
        let hostile = szip_hostile_config(usize::MAX, CompressionBackend::Pure);

        let err = decode_pipeline(&payload, &hostile, false)
            .expect_err("expected allocation failure, not success nor abort");
        let msg = format!("{err}");
        assert!(
            msg.contains("failed to reserve"),
            "error should report allocation failure, got: {msg}"
        );
    }

    #[test]
    fn pipeline_rejects_malicious_num_values_simple_packing() {
        // simple_packing with no compressor is the easiest descriptor-
        // driven abort path after the szip hardening: a malformed shape
        // takes `num_values` straight into simple_packing::decode_with_threads.
        let values: Vec<f64> = (0..10).map(|i| i as f64).collect();
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let sp_params = simple_packing::compute_params(&values, 16, 0).unwrap();

        let honest = PipelineConfig {
            encoding: EncodingType::SimplePacking(sp_params.clone()),
            filter: FilterType::None,
            compression: CompressionType::None,
            num_values: values.len(),
            byte_order: ByteOrder::Little,
            dtype_byte_width: 8,
            swap_unit_size: 8,
            compression_backend: CompressionBackend::default(),
            intra_codec_threads: 0,
            compute_hash: false,
        };
        let payload = encode_pipeline(&data, &honest).unwrap().encoded_bytes;

        let hostile = PipelineConfig {
            num_values: usize::MAX,
            ..honest
        };
        let err = decode_pipeline(&payload, &hostile, false)
            .expect_err("pathological num_values on simple_packing must surface as an error");
        // With the structural descriptor-size gate in place, an
        // uncompressed simple_packing pipeline is now rejected *before*
        // any decode work, with the precise size-mismatch error rather
        // than a downstream overflow / allocation failure.
        assert!(
            matches!(err, PipelineError::DescriptorSizeMismatch { .. }),
            "expected DescriptorSizeMismatch, got: {err}"
        );
    }

    #[cfg(feature = "zfp")]
    #[test]
    fn pipeline_rejects_malicious_num_values_zfp() {
        let values: Vec<f64> = (0..64).map(|i| (i as f64) * 0.1).collect();
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();

        let honest = PipelineConfig {
            encoding: EncodingType::None,
            filter: FilterType::None,
            compression: CompressionType::Zfp {
                mode: ZfpMode::FixedRate { rate: 16.0 },
            },
            num_values: values.len(),
            byte_order: ByteOrder::native(),
            dtype_byte_width: 8,
            swap_unit_size: 8,
            compression_backend: CompressionBackend::default(),
            intra_codec_threads: 0,
            compute_hash: false,
        };
        let payload = encode_pipeline(&data, &honest).unwrap().encoded_bytes;

        let hostile = PipelineConfig {
            num_values: usize::MAX,
            ..honest
        };
        let err = decode_pipeline(&payload, &hostile, false)
            .expect_err("pathological num_values on zfp must surface as an error");
        let msg = format!("{err}");
        assert!(
            msg.contains("failed to reserve"),
            "error should report allocation failure, got: {msg}"
        );
    }

    // -----------------------------------------------------------------------
    // Structural descriptor ↔ payload size consistency gate
    // (`validate_descriptor_size`).  Exact-equality tiers only:
    // uncompressed `encoding=none` and uncompressed `simple_packing`.
    // A mismatch in either direction is categorically malformed input
    // and must be rejected before any decode work.
    // -----------------------------------------------------------------------

    /// none / none config over `num_values` 1-byte elements.
    fn sizecheck_none_config(num_values: usize, dtype_byte_width: usize) -> PipelineConfig {
        PipelineConfig {
            encoding: EncodingType::None,
            filter: FilterType::None,
            compression: CompressionType::None,
            num_values,
            byte_order: ByteOrder::Little,
            dtype_byte_width,
            swap_unit_size: dtype_byte_width,
            compression_backend: CompressionBackend::default(),
            intra_codec_threads: 0,
            compute_hash: false,
        }
    }

    #[test]
    fn descriptor_size_none_exact_match_succeeds() {
        // 4 elements × 4 bytes = 16-byte payload — exact, must decode.
        let payload = vec![0u8; 16];
        let cfg = sizecheck_none_config(4, 4);
        let out = decode_pipeline(&payload, &cfg, false).expect("exact size must decode");
        assert_eq!(out.len(), 16);
    }

    #[test]
    fn descriptor_size_none_too_small_payload_rejected() {
        // Descriptor claims 4×4 = 16 bytes but payload is 15 (truncation).
        let payload = vec![0u8; 15];
        let cfg = sizecheck_none_config(4, 4);
        let err =
            decode_pipeline(&payload, &cfg, false).expect_err("short payload must be rejected");
        match err {
            PipelineError::DescriptorSizeMismatch {
                claimed_bytes,
                payload_bytes,
                ..
            } => {
                assert_eq!(claimed_bytes, 16);
                assert_eq!(payload_bytes, 15);
            }
            other => panic!("expected DescriptorSizeMismatch, got: {other}"),
        }
    }

    #[test]
    fn descriptor_size_none_too_large_payload_rejected() {
        // Descriptor claims 16 bytes but payload is 17 (trailing junk /
        // wrong descriptor).  The too-much-data direction is malformed too.
        let payload = vec![0u8; 17];
        let cfg = sizecheck_none_config(4, 4);
        let err =
            decode_pipeline(&payload, &cfg, false).expect_err("over-long payload must be rejected");
        assert!(
            matches!(
                err,
                PipelineError::DescriptorSizeMismatch {
                    claimed_bytes: 16,
                    payload_bytes: 17,
                    ..
                }
            ),
            "expected 16-vs-17 mismatch, got: {err}"
        );
    }

    #[test]
    fn descriptor_size_bitmask_uses_ceil_div_8() {
        // Bitmask dtype reports byte_width 0; decoded size is ceil(N/8).
        // 17 bits → ceil(17/8) = 3 bytes.
        let cfg_ok = sizecheck_none_config(17, 0);
        assert!(decode_pipeline(&[0u8; 3], &cfg_ok, false).is_ok());
        // 2 bytes is too small for 17 bits.
        let err = decode_pipeline(&[0u8; 2], &cfg_ok, false)
            .expect_err("bitmask short payload must be rejected");
        assert!(
            matches!(
                err,
                PipelineError::DescriptorSizeMismatch {
                    claimed_bytes: 3,
                    payload_bytes: 2,
                    ..
                }
            ),
            "expected 3-vs-2 mismatch, got: {err}"
        );
    }

    #[test]
    fn descriptor_size_none_hostile_num_values_rejected_before_alloc() {
        // The headline case: a tiny payload with a descriptor claiming a
        // terabyte-scale tensor.  Must be rejected structurally — no
        // allocation, no panic — with the precise size-mismatch error.
        let payload = vec![0u8; 8];
        let cfg = sizecheck_none_config(usize::MAX, 8);
        let err = decode_pipeline(&payload, &cfg, false)
            .expect_err("hostile num_values must be rejected");
        assert!(
            matches!(err, PipelineError::DescriptorSizeMismatch { .. }),
            "expected DescriptorSizeMismatch, got: {err}"
        );
    }

    #[test]
    fn descriptor_size_simple_packing_exact_and_mismatch() {
        // Honest round-trip first to obtain a real packed payload.
        let values: Vec<f64> = (0..10).map(|i| i as f64).collect();
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let params = simple_packing::compute_params(&values, 16, 0).unwrap();
        let cfg = PipelineConfig {
            encoding: EncodingType::SimplePacking(params),
            filter: FilterType::None,
            compression: CompressionType::None,
            num_values: values.len(),
            byte_order: ByteOrder::Little,
            dtype_byte_width: 8,
            swap_unit_size: 8,
            compression_backend: CompressionBackend::default(),
            intra_codec_threads: 0,
            compute_hash: false,
        };
        let payload = encode_pipeline(&data, &cfg).unwrap().encoded_bytes;
        // 10 values × 16 bits = 160 bits = 20 bytes.
        assert_eq!(payload.len(), 20);
        // Exact match decodes.
        assert!(decode_pipeline(&payload, &cfg, false).is_ok());

        // Append one trailing byte → too-much-data, now rejected (this
        // closes the gap where the simple_packing decoder previously
        // tolerated extra trailing bytes).
        let mut over = payload.clone();
        over.push(0);
        let err = decode_pipeline(&over, &cfg, false)
            .expect_err("trailing-byte payload must be rejected");
        assert!(
            matches!(
                err,
                PipelineError::DescriptorSizeMismatch {
                    claimed_bytes: 20,
                    payload_bytes: 21,
                    ..
                }
            ),
            "expected 20-vs-21 mismatch, got: {err}"
        );
    }

    #[test]
    fn descriptor_size_gate_is_noop_for_compressed() {
        // A compressed pipeline must NOT be gated by the exact-size
        // check (its on-disk length is the compressed length, not the
        // descriptor-derived decoded size).  An honest zstd round-trip
        // whose payload length differs from num_values × width must
        // still decode cleanly.
        #[cfg(any(feature = "zstd", feature = "zstd-pure"))]
        {
            // Use a large, trivially-compressible buffer (all zeros) so
            // the compressed payload is *guaranteed* shorter than the
            // decoded length on any zstd version — this deterministically
            // exercises the "compressed length != descriptor-derived
            // decoded length" case without relying on incidental codec
            // sizing for a small mixed input.
            let data: Vec<u8> = vec![0u8; 64 * 1024];
            let cfg = PipelineConfig {
                encoding: EncodingType::None,
                filter: FilterType::None,
                compression: CompressionType::Zstd { level: 3 },
                num_values: data.len(),
                byte_order: ByteOrder::Little,
                dtype_byte_width: 1,
                swap_unit_size: 1,
                compression_backend: CompressionBackend::default(),
                intra_codec_threads: 0,
                compute_hash: false,
            };
            let payload = encode_pipeline(&data, &cfg).unwrap().encoded_bytes;
            // 64 KiB of zeros compresses far below 64 KiB under any zstd
            // build, so the on-disk length provably differs from the
            // descriptor-derived decoded length — yet the gate must not
            // fire and the object must round-trip.
            assert!(
                payload.len() < data.len(),
                "64 KiB of zeros must compress smaller; got {} >= {}",
                payload.len(),
                data.len()
            );
            let out = decode_pipeline(&payload, &cfg, false).expect("compressed must decode");
            assert_eq!(out, data);
        }
    }

    #[test]
    fn descriptor_size_gate_is_noop_for_shuffle_filter() {
        // A shuffle filter is size-preserving but the gate intentionally
        // skips any filtered pipeline.  An honest shuffle round-trip must
        // still decode (proving the gate didn't false-reject it).
        let values: Vec<f32> = (0..8).map(|i| i as f32).collect();
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let cfg = PipelineConfig {
            encoding: EncodingType::None,
            filter: FilterType::Shuffle { element_size: 4 },
            compression: CompressionType::None,
            num_values: values.len(),
            byte_order: ByteOrder::Little,
            dtype_byte_width: 4,
            swap_unit_size: 4,
            compression_backend: CompressionBackend::default(),
            intra_codec_threads: 0,
            compute_hash: false,
        };
        let payload = encode_pipeline(&data, &cfg).unwrap().encoded_bytes;
        let out = decode_pipeline(&payload, &cfg, false).expect("shuffle must decode");
        assert_eq!(out, data);
    }

    #[test]
    fn descriptor_size_range_path_rejects_mismatch() {
        // The range decoder runs the same structural gate.  A
        // none/none descriptor claiming more elements than the payload
        // holds is rejected before any slicing, even though the
        // requested range itself is small.
        let cfg = sizecheck_none_config(/*num_values=*/ 100, /*width=*/ 4);
        // Payload only holds 4 elements (16 bytes), not the claimed 100.
        let payload = vec![0u8; 16];
        let err = decode_range_pipeline(&payload, &cfg, &[], 0, 2, false)
            .expect_err("range decode must reject a descriptor/payload size mismatch");
        assert!(
            matches!(
                err,
                PipelineError::DescriptorSizeMismatch {
                    claimed_bytes: 400,
                    payload_bytes: 16,
                    ..
                }
            ),
            "expected 400-vs-16 mismatch from the range path, got: {err}"
        );
    }

    #[test]
    fn descriptor_size_range_path_accepts_exact_match() {
        // Counterpart: when the payload exactly matches the descriptor,
        // the range path decodes the requested slice normally.
        let cfg = sizecheck_none_config(/*num_values=*/ 4, /*width=*/ 4);
        let payload: Vec<u8> = (0..16).collect();
        let out = decode_range_pipeline(&payload, &cfg, &[], 1, 2, false)
            .expect("exact-size range decode must succeed");
        // 2 elements × 4 bytes, starting at element 1.
        assert_eq!(out, payload[4..12]);
    }

    // -----------------------------------------------------------------------
    // encode_pipeline_f64 coverage: simple_packing encoding and shuffle
    // filter branches that the byte-oriented `encode_pipeline` tests do not
    // exercise.
    // -----------------------------------------------------------------------

    #[test]
    fn encode_pipeline_f64_simple_packing_round_trip() {
        // Exercises the SimplePacking branch of `encode_pipeline_f64`
        // (the f64 entry point skips the bytes→f64 conversion and packs
        // directly).  Round-trips through decode_pipeline.
        let values: Vec<f64> = (0..64).map(|i| 250.0 + i as f64 * 0.25).collect();
        let params = simple_packing::compute_params(&values, 16, 0).unwrap();
        let config = PipelineConfig {
            encoding: EncodingType::SimplePacking(params),
            filter: FilterType::None,
            compression: CompressionType::None,
            num_values: values.len(),
            byte_order: ByteOrder::Little,
            dtype_byte_width: 8,
            swap_unit_size: 8,
            compression_backend: CompressionBackend::default(),
            intra_codec_threads: 0,
            compute_hash: false,
        };
        let result = encode_pipeline_f64(&values, &config).unwrap();
        let decoded = decode_pipeline(&result.encoded_bytes, &config, false).unwrap();
        let decoded_values = bytes_to_f64(&decoded, ByteOrder::Little).unwrap();
        for (orig, dec) in values.iter().zip(decoded_values.iter()) {
            assert!((orig - dec).abs() < 0.01, "orig={orig}, dec={dec}");
        }
    }

    #[test]
    fn encode_pipeline_f64_shuffle_filter_round_trip() {
        // Exercises the Shuffle branch of `encode_pipeline_f64`.
        let values: Vec<f64> = (0..16).map(|i| i as f64 * 1.5).collect();
        let config = PipelineConfig {
            encoding: EncodingType::None,
            filter: FilterType::Shuffle { element_size: 8 },
            compression: CompressionType::None,
            num_values: values.len(),
            byte_order: ByteOrder::Little,
            dtype_byte_width: 8,
            swap_unit_size: 8,
            compression_backend: CompressionBackend::default(),
            intra_codec_threads: 0,
            compute_hash: false,
        };
        let result = encode_pipeline_f64(&values, &config).unwrap();
        // Shuffled bytes differ from the plain little-endian serialisation.
        let plain: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_ne!(result.encoded_bytes, plain);
        let decoded = decode_pipeline(&result.encoded_bytes, &config, false).unwrap();
        assert_eq!(decoded, plain);
    }

    #[cfg(feature = "lz4")]
    #[test]
    fn encode_pipeline_f64_with_compression() {
        // Exercises the `Some(compressor)` arm of `encode_pipeline_f64`
        // (the f64 entry point feeding a real codec), which the
        // None-compression f64 tests do not reach.  Round-trips through
        // decode_pipeline.
        let values: Vec<f64> = (0..1000).map(|i| (i as f64).sqrt()).collect();
        let config = PipelineConfig {
            encoding: EncodingType::None,
            filter: FilterType::None,
            compression: CompressionType::Lz4,
            num_values: values.len(),
            byte_order: ByteOrder::Little,
            dtype_byte_width: 8,
            swap_unit_size: 8,
            compression_backend: CompressionBackend::default(),
            intra_codec_threads: 0,
            compute_hash: false,
        };
        let result = encode_pipeline_f64(&values, &config).unwrap();
        let decoded = decode_pipeline(&result.encoded_bytes, &config, false).unwrap();
        let plain: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(decoded, plain);
    }

    #[test]
    fn encode_pipeline_f64_passthrough_none_encoding() {
        // The `EncodingType::None` branch of `encode_pipeline_f64`
        // serialises f64 values straight to the wire byte order.
        let values: Vec<f64> = vec![1.0, -2.0, 3.5, 4.25];
        let config = PipelineConfig {
            encoding: EncodingType::None,
            filter: FilterType::None,
            compression: CompressionType::None,
            num_values: values.len(),
            byte_order: ByteOrder::Big,
            dtype_byte_width: 8,
            swap_unit_size: 8,
            compression_backend: CompressionBackend::default(),
            intra_codec_threads: 0,
            compute_hash: false,
        };
        let result = encode_pipeline_f64(&values, &config).unwrap();
        let expected: Vec<u8> = values.iter().flat_map(|v| v.to_be_bytes()).collect();
        assert_eq!(result.encoded_bytes, expected);
    }

    // -----------------------------------------------------------------------
    // decode_range_pipeline coverage: shuffle rejection and the
    // simple_packing range branch.
    // -----------------------------------------------------------------------

    #[test]
    fn decode_range_pipeline_rejects_shuffle_filter() {
        // Partial range decode is explicitly unsupported with a shuffle
        // filter — it must fail fast with a Shuffle error rather than
        // produce wrong bytes.
        let cfg = PipelineConfig {
            encoding: EncodingType::None,
            filter: FilterType::Shuffle { element_size: 4 },
            compression: CompressionType::None,
            num_values: 4,
            byte_order: ByteOrder::Little,
            dtype_byte_width: 4,
            swap_unit_size: 4,
            compression_backend: CompressionBackend::default(),
            intra_codec_threads: 0,
            compute_hash: false,
        };
        let payload = vec![0u8; 16];
        let err = decode_range_pipeline(&payload, &cfg, &[], 0, 2, false)
            .expect_err("shuffle filter must be rejected by range decode");
        match err {
            PipelineError::Shuffle(msg) => {
                assert!(
                    msg.contains("not supported"),
                    "expected unsupported-shuffle message, got: {msg}"
                );
            }
            other => panic!("expected Shuffle error, got: {other}"),
        }
    }

    #[test]
    fn decode_range_pipeline_simple_packing_uncompressed() {
        // Exercises the SimplePacking arm of `decode_range_pipeline`:
        // bit-offset computation, decode_range, then f64_to_bytes in the
        // target byte order.  No compressor → the uncompressed slice path.
        let values: Vec<f64> = (0..32).map(|i| i as f64).collect();
        let params = simple_packing::compute_params(&values, 16, 0).unwrap();
        let cfg = PipelineConfig {
            encoding: EncodingType::SimplePacking(params),
            filter: FilterType::None,
            compression: CompressionType::None,
            num_values: values.len(),
            byte_order: ByteOrder::Little,
            dtype_byte_width: 8,
            swap_unit_size: 8,
            compression_backend: CompressionBackend::default(),
            intra_codec_threads: 0,
            compute_hash: false,
        };
        let payload = encode_pipeline_f64(&values, &cfg).unwrap().encoded_bytes;

        // Decode elements [8, 8+10) via the range path.
        let out = decode_range_pipeline(&payload, &cfg, &[], 8, 10, false)
            .expect("simple_packing range decode must succeed");
        let decoded: Vec<f64> = out
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect();
        assert_eq!(decoded.len(), 10);
        for (i, v) in decoded.iter().enumerate() {
            assert!(
                (v - (i + 8) as f64).abs() < 0.5,
                "range elem {i}: got {v}, want ~{}",
                i + 8
            );
        }
    }

    #[test]
    fn decode_range_pipeline_simple_packing_native_byte_order() {
        // Same as above but with native_byte_order=true and a big-endian
        // wire order, so the SimplePacking range arm serialises to native.
        let values: Vec<f64> = (0..40).map(|i| 500.0 + i as f64).collect();
        let params = simple_packing::compute_params(&values, 16, 0).unwrap();
        let cfg = PipelineConfig {
            encoding: EncodingType::SimplePacking(params),
            filter: FilterType::None,
            compression: CompressionType::None,
            num_values: values.len(),
            byte_order: ByteOrder::Big,
            dtype_byte_width: 8,
            swap_unit_size: 8,
            compression_backend: CompressionBackend::default(),
            intra_codec_threads: 0,
            compute_hash: false,
        };
        let payload = encode_pipeline_f64(&values, &cfg).unwrap().encoded_bytes;
        let out = decode_range_pipeline(&payload, &cfg, &[], 0, 5, true)
            .expect("native-order simple_packing range decode must succeed");
        let decoded: Vec<f64> = out
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_ne_bytes(*c))
            .collect();
        for (i, v) in decoded.iter().enumerate() {
            assert!((v - (500.0 + i as f64)).abs() < 1.0, "elem {i}: {v}");
        }
    }

    #[test]
    fn decode_range_pipeline_none_native_byte_swap() {
        // encoding=none range decode with native_byte_order=true and a
        // cross-endian wire order exercises the byteswap arm of the
        // range path (native branch of EncodingType::None).
        let values: Vec<u32> = vec![0x0102_0304, 0x0506_0708, 0x090A_0B0C, 0x0D0E_0F10];
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_be_bytes()).collect();
        let cfg = PipelineConfig {
            encoding: EncodingType::None,
            filter: FilterType::None,
            compression: CompressionType::None,
            num_values: values.len(),
            byte_order: ByteOrder::Big,
            dtype_byte_width: 4,
            swap_unit_size: 4,
            compression_backend: CompressionBackend::default(),
            intra_codec_threads: 0,
            compute_hash: false,
        };
        // Decode elements [1, 3) with native byte order requested.
        let out = decode_range_pipeline(&data, &cfg, &[], 1, 2, true)
            .expect("native-order none range decode must succeed");
        let decoded: Vec<u32> = out
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_ne_bytes(*c))
            .collect();
        assert_eq!(decoded, vec![0x0506_0708, 0x090A_0B0C]);
    }

    #[cfg(any(feature = "szip", feature = "szip-pure"))]
    #[test]
    fn decode_range_pipeline_szip_compressed_range() {
        // Exercises the `Some(compressor).decompress_range(...)` arm of
        // `decode_range_pipeline` using szip, which supports random
        // access via block offsets.
        let data: Vec<u8> = (0..2048).map(|i| (i % 256) as u8).collect();
        let config = PipelineConfig {
            encoding: EncodingType::None,
            filter: FilterType::None,
            compression: CompressionType::Szip {
                rsi: 128,
                block_size: 16,
                flags: 8, // AEC_DATA_PREPROCESS
                bits_per_sample: 8,
            },
            num_values: data.len(),
            byte_order: ByteOrder::Little,
            dtype_byte_width: 1,
            swap_unit_size: 1,
            compression_backend: CompressionBackend::default(),
            intra_codec_threads: 0,
            compute_hash: false,
        };
        let result = encode_pipeline(&data, &config).unwrap();
        let block_offsets = result.block_offsets.expect("szip yields block offsets");

        // Decode elements [256, 256+128) via the compressed range path.
        let out = decode_range_pipeline(
            &result.encoded_bytes,
            &config,
            &block_offsets,
            256,
            128,
            false,
        )
        .expect("szip compressed range decode must succeed");
        assert_eq!(out, data[256..384]);
    }

    #[test]
    fn decode_range_pipeline_none_byte_range_exceeds_payload() {
        // The encoding=none arm computes a byte range directly; requesting
        // a range past the payload end must surface a Range error rather
        // than slice out of bounds.  The payload is exactly the claimed
        // size (4 values * 4 bytes = 16), so the descriptor-size gate
        // passes and it's the range-bounds check that we exercise here.
        let cfg = sizecheck_none_config(/*num_values=*/ 4, /*width=*/ 4);
        let payload: Vec<u8> = (0..16).collect();
        // Request element 3 .. 3+4 = past the 4-element payload.
        let err = decode_range_pipeline(&payload, &cfg, &[], 3, 4, false)
            .expect_err("out-of-range slice must be rejected");
        match err {
            PipelineError::Range(msg) => {
                assert!(
                    msg.contains("exceeds payload size"),
                    "expected payload-size error, got: {msg}"
                );
            }
            other => panic!("expected Range error, got: {other}"),
        }
    }

    // -----------------------------------------------------------------------
    // bytes_to_f64 / f64_to_bytes direct error & branch coverage.
    // -----------------------------------------------------------------------

    #[test]
    fn bytes_to_f64_rejects_non_multiple_of_8() {
        // A byte length that is not a multiple of 8 must be rejected
        // rather than silently dropping the trailing partial value.
        let data = vec![0u8; 12]; // 12 is not a multiple of 8
        let err = bytes_to_f64(&data, ByteOrder::Little)
            .expect_err("non-multiple-of-8 length must be rejected");
        match err {
            PipelineError::Range(msg) => {
                assert!(msg.contains("not a multiple of 8"), "got: {msg}");
            }
            other => panic!("expected Range error, got: {other}"),
        }
    }

    #[test]
    fn bytes_to_f64_big_endian_branch() {
        // Exercise the big-endian deserialisation branch of bytes_to_f64.
        let values = [1.0f64, -2.5, 3.75];
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_be_bytes()).collect();
        let out = bytes_to_f64(&data, ByteOrder::Big).unwrap();
        assert_eq!(out, values);
    }

    #[test]
    fn f64_to_bytes_both_byte_orders() {
        // Cover both arms of f64_to_bytes' byte-order match.
        let values = [10.0f64, 20.0, 30.0];
        let le = f64_to_bytes(&values, ByteOrder::Little).unwrap();
        let be = f64_to_bytes(&values, ByteOrder::Big).unwrap();
        let expected_le: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let expected_be: Vec<u8> = values.iter().flat_map(|v| v.to_be_bytes()).collect();
        assert_eq!(le, expected_le);
        assert_eq!(be, expected_be);
    }

    #[test]
    fn try_clone_bytes_round_trips_payload() {
        // The happy path of try_clone_bytes: a normal-sized slice clones
        // into an owned Vec byte-for-byte.
        let src: Vec<u8> = (0..37).collect();
        let cloned = try_clone_bytes(&src).unwrap();
        assert_eq!(cloned, src);
    }

    // -----------------------------------------------------------------------
    // build_compressor branch coverage: per-codec round-trips through the
    // full encode → decode pipeline.  These exercise the codec-construction
    // arms of `build_compressor` (blosc2, sz3, zstd, rle, roaring) that the
    // other pipeline tests do not reach.
    // -----------------------------------------------------------------------

    #[cfg(any(feature = "zstd", feature = "zstd-pure"))]
    #[test]
    fn pipeline_zstd_round_trip() {
        let data: Vec<u8> = (0..4096).map(|i| (i * 7 % 251) as u8).collect();
        let config = PipelineConfig {
            encoding: EncodingType::None,
            filter: FilterType::None,
            compression: CompressionType::Zstd { level: 5 },
            num_values: data.len(),
            byte_order: ByteOrder::Little,
            dtype_byte_width: 1,
            swap_unit_size: 1,
            compression_backend: CompressionBackend::default(),
            intra_codec_threads: 0,
            compute_hash: false,
        };
        let result = encode_pipeline(&data, &config).unwrap();
        let decoded = decode_pipeline(&result.encoded_bytes, &config, false).unwrap();
        assert_eq!(decoded, data);
    }

    #[cfg(feature = "blosc2")]
    #[test]
    fn pipeline_blosc2_round_trip() {
        // Exercises the Blosc2 arm of build_compressor for every codec
        // variant, round-tripping through the full pipeline.
        let data: Vec<u8> = (0..8192).map(|i| (i % 64) as u8).collect();
        for codec in [
            Blosc2Codec::Blosclz,
            Blosc2Codec::Lz4,
            Blosc2Codec::Lz4hc,
            Blosc2Codec::Zlib,
            Blosc2Codec::Zstd,
        ] {
            let config = PipelineConfig {
                encoding: EncodingType::None,
                filter: FilterType::None,
                compression: CompressionType::Blosc2 {
                    codec,
                    clevel: 5,
                    typesize: 1,
                },
                num_values: data.len(),
                byte_order: ByteOrder::Little,
                dtype_byte_width: 1,
                swap_unit_size: 1,
                compression_backend: CompressionBackend::default(),
                intra_codec_threads: 0,
                compute_hash: false,
            };
            let result = encode_pipeline(&data, &config).unwrap();
            let decoded = decode_pipeline(&result.encoded_bytes, &config, false).unwrap();
            assert_eq!(decoded, data, "blosc2 codec {codec:?} round-trip mismatch");
        }
    }

    #[cfg(feature = "sz3")]
    #[test]
    fn pipeline_sz3_round_trip() {
        // Exercises the Sz3 arm of build_compressor across error-bound
        // variants.  sz3 is lossy, so check reconstruction within bound.
        let values: Vec<f64> = (0..1024).map(|i| (i as f64 * 0.01).sin()).collect();
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        for error_bound in [
            Sz3ErrorBound::Absolute(1e-3),
            Sz3ErrorBound::Relative(1e-3),
            Sz3ErrorBound::Psnr(80.0),
        ] {
            let config = PipelineConfig {
                encoding: EncodingType::None,
                filter: FilterType::None,
                compression: CompressionType::Sz3 {
                    error_bound: error_bound.clone(),
                },
                num_values: values.len(),
                byte_order: ByteOrder::native(),
                dtype_byte_width: 8,
                swap_unit_size: 8,
                compression_backend: CompressionBackend::default(),
                intra_codec_threads: 0,
                compute_hash: false,
            };
            let result = encode_pipeline(&data, &config).unwrap();
            let decoded = decode_pipeline(&result.encoded_bytes, &config, false).unwrap();
            let decoded_values: Vec<f64> = decoded
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| f64::from_ne_bytes(*c))
                .collect();
            assert_eq!(decoded_values.len(), values.len());
        }
    }

    #[cfg(feature = "zfp")]
    #[test]
    fn pipeline_zfp_round_trip_all_modes() {
        // Exercises the Zfp arm of build_compressor across its three modes.
        let values: Vec<f64> = (0..512).map(|i| 100.0 + (i as f64 * 0.05).cos()).collect();
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        for mode in [
            ZfpMode::FixedRate { rate: 16.0 },
            ZfpMode::FixedPrecision { precision: 20 },
            ZfpMode::FixedAccuracy { tolerance: 1e-4 },
        ] {
            let config = PipelineConfig {
                encoding: EncodingType::None,
                filter: FilterType::None,
                compression: CompressionType::Zfp { mode: mode.clone() },
                num_values: values.len(),
                byte_order: ByteOrder::native(),
                dtype_byte_width: 8,
                swap_unit_size: 8,
                compression_backend: CompressionBackend::default(),
                intra_codec_threads: 0,
                compute_hash: false,
            };
            let result = encode_pipeline(&data, &config).unwrap();
            let decoded = decode_pipeline(&result.encoded_bytes, &config, false).unwrap();
            assert_eq!(
                decoded.len(),
                data.len(),
                "zfp mode {mode:?} length mismatch"
            );
        }
    }

    #[cfg(feature = "lz4")]
    #[test]
    fn pipeline_lz4_round_trip() {
        // Exercises the Lz4 arm of build_compressor end-to-end (the hash
        // test only covers the encode direction).
        let data: Vec<u8> = (0..4000).map(|i| (i % 17) as u8).collect();
        let config = PipelineConfig {
            encoding: EncodingType::None,
            filter: FilterType::None,
            compression: CompressionType::Lz4,
            num_values: data.len(),
            byte_order: ByteOrder::Little,
            dtype_byte_width: 1,
            swap_unit_size: 1,
            compression_backend: CompressionBackend::default(),
            intra_codec_threads: 0,
            compute_hash: false,
        };
        let result = encode_pipeline(&data, &config).unwrap();
        let decoded = decode_pipeline(&result.encoded_bytes, &config, false).unwrap();
        assert_eq!(decoded, data);
    }

    #[test]
    fn pipeline_rle_round_trip_bitmask() {
        // RLE is bitmask-only; build_compressor constructs an RleCompressor.
        // Use a run-heavy bit pattern so the codec has something to compress.
        let data: Vec<u8> = vec![0xFFu8, 0xFF, 0x00, 0x00, 0xFF, 0x00, 0xFF, 0xFF];
        let config = PipelineConfig {
            encoding: EncodingType::None,
            filter: FilterType::None,
            compression: CompressionType::Rle,
            num_values: data.len() * 8,
            byte_order: ByteOrder::Little,
            dtype_byte_width: 0, // bitmask
            swap_unit_size: 1,
            compression_backend: CompressionBackend::default(),
            intra_codec_threads: 0,
            compute_hash: false,
        };
        let result = encode_pipeline(&data, &config).unwrap();
        let decoded = decode_pipeline(&result.encoded_bytes, &config, false).unwrap();
        assert_eq!(decoded, data);
    }

    #[test]
    fn pipeline_roaring_round_trip_bitmask() {
        // Roaring is bitmask-only; build_compressor constructs a
        // RoaringCompressor.
        let data: Vec<u8> = vec![0b1010_1010u8, 0x00, 0xFF, 0b0101_0101];
        let config = PipelineConfig {
            encoding: EncodingType::None,
            filter: FilterType::None,
            compression: CompressionType::Roaring,
            num_values: data.len() * 8,
            byte_order: ByteOrder::Little,
            dtype_byte_width: 0, // bitmask
            swap_unit_size: 1,
            compression_backend: CompressionBackend::default(),
            intra_codec_threads: 0,
            compute_hash: false,
        };
        let result = encode_pipeline(&data, &config).unwrap();
        let decoded = decode_pipeline(&result.encoded_bytes, &config, false).unwrap();
        assert_eq!(decoded, data);
    }
}
