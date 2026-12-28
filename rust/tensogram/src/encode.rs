// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

use std::collections::BTreeMap;

use crate::dtype::Dtype;
use crate::error::{Result, TensogramError};
use crate::framing::{self, EncodedObject};
use crate::metadata::RESERVED_KEY;
use crate::substitute_and_mask::{self, MaskSet};
use crate::types::{DataObjectDescriptor, GlobalMetadata, MaskDescriptor, MasksMetadata};
pub use tensogram_encodings::bitmask::MaskMethod;
#[cfg(feature = "blosc2")]
use tensogram_encodings::pipeline::Blosc2Codec;
#[cfg(feature = "sz3")]
use tensogram_encodings::pipeline::Sz3ErrorBound;
#[cfg(feature = "zfp")]
use tensogram_encodings::pipeline::ZfpMode;
use tensogram_encodings::pipeline::{
    self, ByteOrder, CompressionType, EncodingType, FilterType, PipelineConfig,
    SIMPLE_PACKING_ALIGNED,
};
use tensogram_encodings::simple_packing::{self, SimplePackingParams};

/// Options for encoding.
#[derive(Debug, Clone)]
pub struct EncodeOptions {
    /// Whether to compute frame-body integrity hashes (xxh3-64).
    ///
    /// `true` (the default) populates the inline hash slot of every
    /// frame and sets the message-wide `HASHES_PRESENT` preamble flag.
    /// `false` writes zero into every slot and leaves `HASHES_PRESENT`
    /// clear; readers skip integrity verification.
    ///
    /// v3 has exactly one hash algorithm — xxh3-64 — so this is a
    /// `bool` rather than an `Option<HashAlgorithm>` (Wave 2.1
    /// collapse).  When a second algorithm is added the field will
    /// become an enum again as a deliberate signal at every call site.
    /// The wire-format string identifier is
    /// [`crate::hash::HASH_ALGORITHM_NAME`].
    pub hashing: bool,
    /// Which backend to use for szip / zstd when both FFI and pure-Rust
    /// implementations are compiled in.
    ///
    /// Defaults to `Ffi` on native (faster, battle-tested) and `Pure` on
    /// `wasm32` (FFI cannot exist).  Override with
    /// `TENSOGRAM_COMPRESSION_BACKEND=pure` env variable, or set this
    /// field explicitly.
    pub compression_backend: pipeline::CompressionBackend,
    /// Thread budget for the multi-threaded coding pipeline.
    ///
    /// - `0` (default) — sequential (current behaviour).  Can be
    ///   overridden at runtime via `TENSOGRAM_THREADS=N`.
    /// - `1` — explicit single-threaded execution (bypasses env).
    /// - `N ≥ 2` — scoped pool of `N` workers.  Output bytes are
    ///   byte-identical to the sequential path regardless of `N`.
    ///
    /// When more than one data object is being encoded the budget is
    /// spent axis-B-first (intra-codec parallelism) — this codebase
    /// tends to have a small number of very large messages.  See the
    /// [multi-threaded pipeline guide](../../docs/src/guide/multi-threaded-pipeline.md)
    /// for the full policy.
    ///
    /// Ignored with a one-time `tracing::warn!` when the `threads`
    /// cargo feature is disabled.
    pub threads: u32,
    /// Minimum total payload bytes below which the parallel path is
    /// skipped even when `threads > 0`.
    ///
    /// `None` uses [`crate::DEFAULT_PARALLEL_THRESHOLD_BYTES`] (64 KiB).
    /// Set to `Some(0)` to force the parallel path for testing; set to
    /// `Some(usize::MAX)` to force sequential.
    pub parallel_threshold_bytes: Option<usize>,
    /// When `true`, NaN values in float / complex payloads are
    /// substituted with `0.0` and recorded in a bitmask companion
    /// section of the data-object frame (wire type 9
    /// `NTensorFrame`, see `plans/WIRE_FORMAT.md` §6.5).  When
    /// `false` (the default) any NaN in the input is a hard encode
    /// error.  `simple_packing` parameters that the encoder computes are
    /// those of the other values (this and `allow_inf`).
    pub allow_nan: bool,
    /// When `true`, `+Inf` AND `-Inf` values are substituted with
    /// `0.0` and recorded in per-sign bitmasks (see `allow_nan`).
    /// The flag is a single switch for both signs on purpose — callers
    /// who want only one sign must pre-process their data.  When
    /// `false` (the default), any `±Inf` in the input is a hard encode
    /// error.
    pub allow_inf: bool,
    /// Compression method for the NaN mask (see
    /// [`tensogram_encodings::bitmask::MaskMethod`]).  Default
    /// [`MaskMethod::Roaring`].  Only consulted when `allow_nan` is
    /// `true` AND the input actually contained at least one NaN
    /// element.
    pub nan_mask_method: MaskMethod,
    /// Compression method for the `+Inf` mask.  Default
    /// [`MaskMethod::Roaring`].
    pub pos_inf_mask_method: MaskMethod,
    /// Compression method for the `-Inf` mask.  Default
    /// [`MaskMethod::Roaring`].
    pub neg_inf_mask_method: MaskMethod,
    /// Uncompressed byte-count threshold below which mask blobs are
    /// written with [`MaskMethod::None`] (raw packed bytes) regardless
    /// of the requested method.  Default `128`.  Single threshold
    /// across all three masks.  Set to `0` to disable the auto-fallback
    /// and always use the requested method.
    pub small_mask_threshold_bytes: usize,
    /// Where (if anywhere) to emit the aggregate xxh3 hash frame.
    ///
    /// The aggregate is a CBOR-rendered list of every per-object inline
    /// hash slot, useful for tools that want to read all hashes at once
    /// without walking every frame.  See [`AggregateHashPolicy`] for
    /// the variant semantics — `Auto` is the right choice for almost
    /// every caller and adapts to buffered vs streaming mode.
    ///
    /// Ignored when `hash_algorithm` is `None`: if hashing is disabled
    /// there is nothing to aggregate.
    pub aggregate_hash: AggregateHashPolicy,
}

/// Where to place the aggregate hash frame inside a message.
///
/// The frame holds every per-object xxh3 digest as hex-encoded text;
/// it is a redundant copy of the per-frame inline hash slots that
/// makes integrity checks possible without walking the body.  The
/// per-frame inline slots are always authoritative — the aggregate
/// frame is a convenience for legacy tooling.
///
/// # Mode constraints
///
/// - **Buffered encode** ([`encode`]) accepts every variant.
/// - **Streaming encode** ([`crate::streaming::StreamingEncoder`])
///   accepts `Auto`, `None`, `Footer`.  `Header` and `Both` are
///   rejected at construction time with a clear error: header
///   frames are written before any data object, so the hashes are
///   not yet known.
///
/// `Auto` is the right choice for almost every caller — the encoder
/// picks the mode-appropriate placement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AggregateHashPolicy {
    /// Encoder picks: buffered → `Header`, streaming → `Footer`.
    /// This is the default and is valid in every mode.
    #[default]
    Auto,
    /// No aggregate hash frame is emitted.  Per-frame inline hash
    /// slots are unaffected.
    None,
    /// Emit a `HeaderHash` frame.  **Buffered mode only**; rejected
    /// at construction in streaming mode.
    Header,
    /// Emit a `FooterHash` frame.  Valid in both modes.
    Footer,
    /// Emit BOTH a `HeaderHash` and a `FooterHash` frame, carrying
    /// identical hash lists.  **Buffered mode only**; rejected at
    /// construction in streaming mode.
    Both,
}

impl AggregateHashPolicy {
    /// Resolve `Auto` against a buffered-mode default of `Header`.
    /// Internal helper for the buffered encoder.
    pub(crate) fn resolved_buffered(self) -> Self {
        match self {
            AggregateHashPolicy::Auto => AggregateHashPolicy::Header,
            other => other,
        }
    }

    /// Resolve `Auto` against the streaming-mode default of `Footer`,
    /// rejecting variants that streaming cannot satisfy.  Used by
    /// [`crate::streaming::StreamingEncoder::new`].
    pub(crate) fn resolved_streaming(self) -> Result<Self> {
        match self {
            AggregateHashPolicy::Auto => Ok(AggregateHashPolicy::Footer),
            AggregateHashPolicy::None => Ok(AggregateHashPolicy::None),
            AggregateHashPolicy::Footer => Ok(AggregateHashPolicy::Footer),
            AggregateHashPolicy::Header => Err(TensogramError::Encoding(
                "AggregateHashPolicy::Header is not supported in streaming mode \
                 — the header is written before any data object, so per-object \
                 hashes are not yet known.  Use Auto (defaults to Footer in \
                 streaming) or Footer explicitly."
                    .to_string(),
            )),
            AggregateHashPolicy::Both => Err(TensogramError::Encoding(
                "AggregateHashPolicy::Both is not supported in streaming mode \
                 — the header is written before any data object, so per-object \
                 hashes are not yet known.  Use Auto (defaults to Footer in \
                 streaming) or Footer explicitly."
                    .to_string(),
            )),
        }
    }

    /// Whether this policy requests a HeaderHash frame in the output.
    /// Only meaningful after a [`Self::resolved_buffered`] /
    /// [`Self::resolved_streaming`] call has eliminated `Auto`.
    pub(crate) fn emits_header(self) -> bool {
        matches!(
            self,
            AggregateHashPolicy::Header | AggregateHashPolicy::Both
        )
    }

    /// Whether this policy requests a FooterHash frame in the output.
    /// Only meaningful after a [`Self::resolved_buffered`] /
    /// [`Self::resolved_streaming`] call has eliminated `Auto`.
    pub(crate) fn emits_footer(self) -> bool {
        matches!(
            self,
            AggregateHashPolicy::Footer | AggregateHashPolicy::Both
        )
    }
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            hashing: true,
            compression_backend: pipeline::CompressionBackend::default(),
            threads: 0,
            parallel_threshold_bytes: None,
            allow_nan: false,
            allow_inf: false,
            nan_mask_method: MaskMethod::default(),
            pos_inf_mask_method: MaskMethod::default(),
            neg_inf_mask_method: MaskMethod::default(),
            small_mask_threshold_bytes: 128,
            aggregate_hash: AggregateHashPolicy::Auto,
        }
    }
}

pub(crate) fn validate_object(desc: &DataObjectDescriptor, data_len: usize) -> Result<()> {
    if desc.obj_type.is_empty() {
        return Err(TensogramError::Metadata(
            "obj_type must not be empty".to_string(),
        ));
    }
    // Compared as u64: a usize of 32 bits would drop the upper bits of `ndim`.
    if desc.ndim != desc.shape.len() as u64 {
        return Err(TensogramError::Metadata(format!(
            "ndim {} does not match shape.len() {}",
            desc.ndim,
            desc.shape.len()
        )));
    }
    if desc.strides.len() != desc.shape.len() {
        return Err(TensogramError::Metadata(format!(
            "strides.len() {} does not match shape.len() {}",
            desc.strides.len(),
            desc.shape.len()
        )));
    }
    if desc.encoding == "none" {
        let product = desc
            .shape
            .iter()
            .try_fold(1u64, |acc, &x| acc.checked_mul(x))
            .ok_or_else(|| TensogramError::Metadata("shape product overflow".to_string()))?;
        if desc.dtype.byte_width() > 0 {
            let expected_bytes = product
                .checked_mul(desc.dtype.byte_width() as u64)
                .ok_or_else(|| TensogramError::Metadata("shape product overflow".to_string()))?;
            if expected_bytes != data_len as u64 {
                return Err(TensogramError::Metadata(format!(
                    "data_len {data_len} does not match expected {expected_bytes} bytes from shape and dtype"
                )));
            }
        } else if desc.dtype == crate::Dtype::Bitmask {
            // Bitmask: expected data length is ceil(shape_product / 8)
            let expected_bytes = product.div_ceil(8);
            if expected_bytes != data_len as u64 {
                return Err(TensogramError::Metadata(format!(
                    "data_len {data_len} does not match expected {expected_bytes} bytes for bitmask (ceil({product}/8))"
                )));
            }
        }
    }
    // Strict-input contract on mask descriptor sub-maps: when the
    // caller supplies a `masks` block, every present `MaskDescriptor`
    // must be internally consistent (`method` recognised, `params`
    // map populated only with keys the method actually understands).
    if let Some(masks) = &desc.masks {
        validate_mask_params(masks)?;
    }
    Ok(())
}

/// Per-method allow-list of legitimate `params` keys for a
/// [`MaskDescriptor`].  See `plans/WIRE_FORMAT.md` §6.5.1 for the
/// canonical schema.
///
/// Strict-input contract: a key not in the allow-list (typically a
/// typo or a stale param from a previous codec choice) is rejected
/// with a `MetadataError`.  Earlier versions silently round-tripped
/// the unknown key, which would surface later as a decode failure on
/// downstream consumers.
fn mask_method_allowed_params(method: &str) -> Option<&'static [&'static str]> {
    match method {
        "none" | "rle" | "roaring" | "lz4" => Some(&[]),
        "zstd" => Some(&["level"]),
        "blosc2" => Some(&["codec", "level"]),
        _ => None,
    }
}

fn validate_mask_descriptor(kind: &str, md: &MaskDescriptor) -> Result<()> {
    let allowed = mask_method_allowed_params(&md.method).ok_or_else(|| {
        TensogramError::Metadata(format!(
            "mask {kind} has unknown method {method:?}; \
             expected one of: none, rle, roaring, lz4, zstd, blosc2",
            kind = kind,
            method = md.method,
        ))
    })?;
    for k in md.params.keys() {
        if !allowed.contains(&k.as_str()) {
            return Err(TensogramError::Metadata(format!(
                "mask {kind} (method {method:?}) has unknown param {key:?}; \
                 allowed for this method: {allowed:?}",
                kind = kind,
                method = md.method,
                key = k,
                allowed = allowed,
            )));
        }
    }
    Ok(())
}

fn validate_mask_params(masks: &MasksMetadata) -> Result<()> {
    if let Some(md) = &masks.nan {
        validate_mask_descriptor("nan", md)?;
    }
    if let Some(md) = &masks.pos_inf {
        validate_mask_descriptor("inf+", md)?;
    }
    if let Some(md) = &masks.neg_inf {
        validate_mask_descriptor("inf-", md)?;
    }
    Ok(())
}

#[derive(Debug, Clone, Copy)]
enum EncodeMode {
    Raw,
    PreEncoded,
}

/// Encode a single object: run the pipeline (or validate pre-encoded
/// bytes), compute its hash, and return the `EncodedObject`.
///
/// `intra_codec_threads` is passed through to [`PipelineConfig`] and
/// honoured by axis-B-capable codecs (blosc2, zstd, simple_packing,
/// shuffle).  Pure functional — no shared state, safe to call from
/// multiple rayon workers in parallel.
fn encode_one_object(
    desc: &DataObjectDescriptor,
    data: &[u8],
    mode: EncodeMode,
    options: &EncodeOptions,
    intra_codec_threads: u32,
) -> Result<EncodedObject> {
    validate_object(desc, data.len())?;

    // Pre-pipeline substitute-and-mask stage (Raw mode only).  Two
    // flavours gated by the same call:
    //
    // - `allow_nan == false && allow_inf == false` — behaves like the
    //   0.17 default finite check: first NaN / Inf errors out.
    // - Either flag true — substitute non-finite values with the
    //   dtype-specific zero and collect per-kind bitmasks for the
    //   frame-writing stage.  See `plans/WIRE_FORMAT.md` §6.5 and
    //   `docs/src/guide/nan-inf-handling.md` for the user-facing
    //   semantics.
    //
    // Pre-encoded bytes are opaque: skip the stage.
    let (pipeline_input, mask_set) = if matches!(mode, EncodeMode::Raw) {
        let parallel = crate::parallel::should_parallelise(
            intra_codec_threads,
            data.len(),
            options.parallel_threshold_bytes,
        );
        let (cow, masks) = substitute_and_mask::substitute_and_mask(
            data,
            desc.dtype,
            desc.byte_order,
            options.allow_nan,
            options.allow_inf,
            parallel,
        )?;
        (cow, masks)
    } else {
        (std::borrow::Cow::Borrowed(data), MaskSet::empty(0))
    };

    let num_elements = desc.num_elements()?;
    let dtype = desc.dtype;

    // Build the descriptor we will emit on the wire.  For Raw mode this
    // completes the params the user left out: the szip settings, and for
    // `encoding=simple_packing` the `sp_reference_value` /
    // `sp_binary_scale_factor` derived from the data, so that the final
    // descriptor carries every param a reader needs.  `PreEncoded` skips
    // this — the bytes are opaque, the user must have supplied complete
    // params.
    //
    // The params are computed from the ORIGINAL `data`, not from
    // `pipeline_input`: the `0.0` that stands for a masked value there
    // would widen the range of the values, and so cost precision.  The
    // mask set says that `data` has values to leave out.
    let mut final_desc = desc.clone();
    if matches!(mode, EncodeMode::Raw) {
        complete_params(&mut final_desc, data, &mask_set)?;
    }

    let mut config = build_pipeline_config_with_backend(
        &final_desc,
        num_elements,
        dtype,
        options.compression_backend,
        intra_codec_threads,
    )?;

    // When xxh3 hashing is requested and we are running the pipeline
    // (Raw mode), ask the pipeline to compute it inline — this avoids
    // a second walk over the encoded payload.  The pipeline's inline
    // path is xxh3-specific; other `HashAlgorithm` variants and
    // `PreEncoded` mode fall back to `compute_hash` further down.
    //
    // v3 has a single hash algorithm (xxh3-64); the boolean
    // `options.hashing` selects between "hash" and "no hash".  When
    // a second algorithm is added this collapses back to a match on
    // an enum so that adding a variant forces a compile error at
    // every call site.
    let inline_hash_requested = matches!(mode, EncodeMode::Raw) && options.hashing;
    config.compute_hash = inline_hash_requested;

    let (encoded_payload, inline_hash) = match mode {
        EncodeMode::Raw => {
            // Run the full encoding pipeline on the (possibly
            // substituted) payload.  When substitution occurred the
            // `pipeline_input` is `Cow::Owned`; otherwise it's the
            // caller's bytes borrowed zero-cost.
            let result = pipeline::encode_pipeline(pipeline_input.as_ref(), &config)
                .map_err(|e| TensogramError::Encoding(e.to_string()))?;

            // Store szip block offsets if produced
            crate::szip_offsets::record(&mut final_desc, result.block_offsets.as_deref());

            (result.encoded_bytes, result.hash)
        }
        EncodeMode::PreEncoded => {
            // Caller's bytes are already encoded — use them directly.
            // `build_pipeline_config_with_backend` was called above purely
            // for defence-in-depth validation of the declared
            // encoding/compression params.
            validate_no_szip_offsets_for_non_szip(desc)?;
            check_szip_stream(desc, &config, encoded_values_len(desc, data.len()))?;
            crate::szip_offsets::take_given_mark(&mut final_desc)?;
            (data.to_vec(), None)
        }
    };

    // ── Compose the payload region: [encoded_payload][mask_nan][mask_inf+][mask_inf-] ──
    //
    // When no masks were collected (the common case), the region is
    // just `encoded_payload` and the descriptor gets `masks = None`,
    // making the frame byte-identical to the legacy `NTensorFrame`
    // payload layout except for the frame-type number.
    //
    // When masks ARE present, each kind is compressed via the
    // user-specified `MaskMethod` (with auto-fallback to `None` for
    // tiny masks), appended to the payload region in the canonical
    // order `nan`, `inf+`, `inf-` (matching the CBOR key sort order),
    // and each kind's CBOR descriptor records its byte offset and
    // length relative to the region start.  See
    // `plans/WIRE_FORMAT.md` §6.5.
    let (payload_region, masks_metadata) = compose_payload_region(
        encoded_payload,
        mask_set,
        &options.nan_mask_method,
        &options.pos_inf_mask_method,
        &options.neg_inf_mask_method,
        options.small_mask_threshold_bytes,
    )?;
    if let Some(m) = masks_metadata {
        final_desc.masks = Some(m);
    }
    let encoded_payload = payload_region;

    // v3: the per-object hash is no longer written into the CBOR
    // descriptor.  It lives in the inline hash slot of the frame's
    // footer (see `plans/WIRE_FORMAT.md` §2.4), populated by
    // `encode_data_object_frame` at frame-build time.  The
    // aggregate HashFrame reads those slots back in
    // `framing::build_hash_frame_cbor` — no second pass here.
    //
    // `inline_hash` from the pipeline is redundant with the
    // inline slot (same digest, different storage) and is
    // intentionally unused on this path; keeping it in the return
    // tuple preserves the pipeline's hash-while-encoding
    // invariant for callers that want a digest without going
    // through the frame layer.
    let _ = (inline_hash, options);

    Ok(EncodedObject {
        descriptor: final_desc,
        encoded_payload,
    })
}

fn encode_inner(
    global_metadata: &GlobalMetadata,
    descriptors: &[(&DataObjectDescriptor, &[u8])],
    options: &EncodeOptions,
    mode: EncodeMode,
) -> Result<Vec<u8>> {
    // ── Thread-budget dispatch (axis-B-first policy) ────────────────────
    //
    // Resolve the effective thread budget (explicit option > env var),
    // decide if the workload is large enough to parallelise, and pick
    // axis A (par_iter across objects) vs axis B (sequential, codec
    // uses the budget internally).
    //
    // `resolve_budget` surfaces an unparseable `TENSOGRAM_THREADS`
    // value as a typed error — Wave 1.1 strict-input contract.
    let budget = crate::parallel::resolve_budget(options.threads)?;
    let total_bytes: usize = descriptors.iter().map(|(_, d)| d.len()).sum();
    let parallel =
        crate::parallel::should_parallelise(budget, total_bytes, options.parallel_threshold_bytes);

    let any_axis_b = descriptors
        .iter()
        .any(|(d, _)| crate::parallel::is_axis_b_friendly(&d.encoding, &d.filter, &d.compression));
    let use_axis_a = parallel && crate::parallel::use_axis_a(descriptors.len(), budget, any_axis_b);

    // Axis B gets the full budget; axis A keeps codecs sequential so
    // that the product of axis A and axis B threads never exceeds the
    // caller's ask.
    let intra_codec_threads = if parallel && !use_axis_a { budget } else { 0 };

    let encode_one = |(desc, data): &(&DataObjectDescriptor, &[u8])| {
        encode_one_object(desc, data, mode, options, intra_codec_threads)
    };

    let encoded_objects: Vec<EncodedObject> = if use_axis_a {
        // Axis A: par_iter across objects.  Requires the `threads`
        // feature; when it's off, the caller's budget silently falls
        // back to sequential (with a one-time warning from `with_pool`).
        #[cfg(feature = "threads")]
        {
            use rayon::prelude::*;
            crate::parallel::with_pool(budget, || {
                descriptors
                    .par_iter()
                    .map(&encode_one)
                    .collect::<Result<Vec<_>>>()
            })?
        }
        #[cfg(not(feature = "threads"))]
        {
            descriptors.iter().map(encode_one).collect::<Result<_>>()?
        }
    } else {
        // Axis B (or purely sequential): iterate objects in order.
        // Install the pool when there's an intra-codec budget so that
        // parallel primitives inside codec implementations (e.g.
        // `simple_packing` chunked par_iter) actually use it.
        crate::parallel::run_maybe_pooled(budget, parallel, intra_codec_threads, || {
            descriptors.iter().map(encode_one).collect::<Result<_>>()
        })?
    };

    // Validate that the caller hasn't written to _reserved_ at any level.
    validate_no_client_reserved(global_metadata)?;

    // Validate base/descriptor count: base may be shorter (auto-extended) or
    // equal, but having MORE base entries than descriptors is an error —
    // the extra entries would be silently discarded.
    if global_metadata.base.len() > descriptors.len() {
        return Err(TensogramError::Metadata(format!(
            "metadata base has {} entries but only {} descriptors provided; \
             extra base entries would be discarded",
            global_metadata.base.len(),
            descriptors.len()
        )));
    }

    // Populate per-object base entries with _reserved_.tensor (ndim/shape/strides/dtype).
    // Pre-existing application keys (e.g. "mars") are preserved.
    let mut enriched_meta = global_metadata.clone();
    populate_base_entries(&mut enriched_meta.base, &encoded_objects);
    populate_reserved_provenance(&mut enriched_meta.reserved);

    // Resolve the aggregate-hash policy for buffered mode.  `Auto`
    // expands to `Header` (the canonical buffered placement); the
    // explicit variants pass through unchanged.  Streaming uses a
    // separate resolver that rejects `Header` / `Both`.
    let resolved = options.aggregate_hash.resolved_buffered();
    let hash_policy = framing::HashFramePolicy {
        header: resolved.emits_header(),
        footer: resolved.emits_footer(),
    };
    framing::encode_message(
        &enriched_meta,
        &encoded_objects,
        options.hashing,
        hash_policy,
    )
}

/// Encode a complete Tensogram message.
///
/// `global_metadata` is the message-level metadata (version, MARS keys, etc.).
/// `descriptors` is a list of (DataObjectDescriptor, raw_data) pairs.
/// Returns the complete wire-format message.
#[tracing::instrument(skip(global_metadata, descriptors, options), fields(objects = descriptors.len()))]
pub fn encode(
    global_metadata: &GlobalMetadata,
    descriptors: &[(&DataObjectDescriptor, &[u8])],
    options: &EncodeOptions,
) -> Result<Vec<u8>> {
    encode_inner(global_metadata, descriptors, options, EncodeMode::Raw)
}

/// Encode a pre-encoded Tensogram message where callers supply already-encoded bytes.
///
/// Use this when the payload bytes have already been encoded/compressed by an external
/// pipeline. The library will:
/// - Validate object descriptors (shape, dtype, etc.)
/// - Validate encoding/compression params via `build_pipeline_config()` (defense-in-depth)
/// - Use the caller's bytes directly as the encoded payload (no pipeline call)
/// - Compute a fresh xxh3 hash over the caller's bytes (overwrites any caller-supplied hash)
/// - Preserve caller-supplied `szip_block_offsets` in descriptor params
///
/// Per-object preceder metadata is a streaming-mode concept
/// (`StreamingEncoder::write_preceder()`); the buffered
/// `encode_pre_encoded` path does not emit preceders.
///
/// Unlike `encode()`, this path does NOT run the finite-value check — the caller's
/// bytes are assumed to be already well-formed for the declared encoding and are
/// written as-is.  If the pre-encoded bytes decode to NaN / Inf, that round-trips
/// through the wire unchanged.
#[tracing::instrument(name = "encode_pre_encoded", skip_all, fields(num_objects = descriptors.len()))]
pub fn encode_pre_encoded(
    global_metadata: &GlobalMetadata,
    descriptors: &[(&DataObjectDescriptor, &[u8])],
    options: &EncodeOptions,
) -> Result<Vec<u8>> {
    encode_inner(
        global_metadata,
        descriptors,
        options,
        EncodeMode::PreEncoded,
    )
}

/// Validate that the caller hasn't written to `_reserved_` at any level.
///
/// The `_reserved_` namespace is library-managed.  Client code must not
/// set it in the message-level metadata or in any `base[i]` entry.
fn validate_no_client_reserved(meta: &GlobalMetadata) -> Result<()> {
    if !meta.reserved.is_empty() {
        return Err(TensogramError::Metadata(format!(
            "client code must not write to '{RESERVED_KEY}' at message level; \
             this field is populated by the library"
        )));
    }
    for (i, entry) in meta.base.iter().enumerate() {
        if entry.contains_key(RESERVED_KEY) {
            return Err(TensogramError::Metadata(format!(
                "client code must not write to '{RESERVED_KEY}' in base[{i}]; \
                 this field is populated by the library"
            )));
        }
    }
    Ok(())
}

/// Populate per-object base entries with tensor metadata under `_reserved_.tensor`.
///
/// Resizes `base` to match the object count, then inserts a `_reserved_`
/// map containing `tensor: {ndim, shape, strides, dtype}` into each entry.
/// Pre-existing application keys (e.g. `"mars"`) are preserved.
pub(crate) fn populate_base_entries(
    base: &mut Vec<BTreeMap<String, ciborium::Value>>,
    encoded_objects: &[crate::framing::EncodedObject],
) {
    use ciborium::Value;

    // Ensure base has exactly one entry per object.
    base.resize_with(encoded_objects.len(), BTreeMap::new);

    for (entry, obj) in base.iter_mut().zip(encoded_objects.iter()) {
        let desc = &obj.descriptor;

        let tensor_map = Value::Map(vec![
            (
                Value::Text("ndim".to_string()),
                Value::Integer(desc.ndim.into()),
            ),
            (
                Value::Text("shape".to_string()),
                Value::Array(
                    desc.shape
                        .iter()
                        .map(|&d| Value::Integer(d.into()))
                        .collect(),
                ),
            ),
            (
                Value::Text("strides".to_string()),
                Value::Array(
                    desc.strides
                        .iter()
                        .map(|&s| Value::Integer(s.into()))
                        .collect(),
                ),
            ),
            (
                Value::Text("dtype".to_string()),
                Value::Text(desc.dtype.to_string()),
            ),
        ]);

        let reserved_map = Value::Map(vec![(Value::Text("tensor".to_string()), tensor_map)]);

        entry.insert(RESERVED_KEY.to_string(), reserved_map);
    }
}

/// Populate the `reserved` section with provenance fields as specified in
/// `WIRE_FORMAT.md`:
///
/// - `encoder.name` — `"tensogram"`
/// - `encoder.version` — library version at encode time
/// - `time` — UTC ISO 8601 timestamp
/// - `uuid` — RFC 4122 v4 UUID
///
/// Pre-existing keys in `reserved` are preserved; only these four are
/// set (or overwritten).
pub(crate) fn populate_reserved_provenance(reserved: &mut BTreeMap<String, ciborium::Value>) {
    use ciborium::Value;
    #[cfg(not(target_arch = "wasm32"))]
    use std::time::SystemTime;

    // encoder.name + encoder.version
    let version_str = env!("CARGO_PKG_VERSION");
    let encoder_map = Value::Map(vec![
        (
            Value::Text("name".to_string()),
            Value::Text("tensogram".to_string()),
        ),
        (
            Value::Text("version".to_string()),
            Value::Text(version_str.to_string()),
        ),
    ]);
    reserved.insert("encoder".to_string(), encoder_map);

    // time — ISO 8601 UTC
    // On wasm32-unknown-unknown, SystemTime::now() panics. Skip the `time`
    // field entirely rather than encoding a misleading epoch-0 timestamp.
    // Callers can set a timestamp via `_extra_` if needed.
    #[cfg(not(target_arch = "wasm32"))]
    {
        let secs = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();

        // Simple UTC format: YYYY-MM-DDThh:mm:ssZ
        // We compute from epoch seconds to avoid adding a datetime crate.
        let days = secs / 86400;
        let day_secs = secs % 86400;
        let hours = day_secs / 3600;
        let minutes = (day_secs % 3600) / 60;
        let seconds = day_secs % 60;
        // Civil date from days since 1970-01-01 (Howard Hinnant algorithm)
        let (y, m, d) = civil_from_days(days as i64);
        let timestamp = format!("{y:04}-{m:02}-{d:02}T{hours:02}:{minutes:02}:{seconds:02}Z");
        reserved.insert("time".to_string(), Value::Text(timestamp));
    }

    // uuid — RFC 4122 v4
    let id = uuid::Uuid::new_v4();
    reserved.insert("uuid".to_string(), Value::Text(id.to_string()));
}

/// Convert days since 1970-01-01 to (year, month, day).
/// Howard Hinnant's algorithm (public domain).
#[cfg(not(target_arch = "wasm32"))]
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    // doe (day of era) is guaranteed in [0, 146096] by the era computation,
    // so the u32 cast cannot truncate.
    let doe = (z - era * 146097) as u32;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y, m, d)
}

pub(crate) fn build_pipeline_config(
    desc: &DataObjectDescriptor,
    num_values: usize,
    dtype: Dtype,
) -> Result<PipelineConfig> {
    build_pipeline_config_with_backend(
        desc,
        num_values,
        dtype,
        pipeline::CompressionBackend::default(),
        0,
    )
}

/// `simple_packing` reads its input as floating-point numbers: refuse every
/// dtype but the two it supports.
///
/// The dtype itself is tested, not its size: `Int64`, `Uint64`, `Complex64`,
/// `Int32` and others would pass a size test and be packed as wrong values.
fn check_simple_packing_dtype(dtype: Dtype) -> Result<()> {
    if matches!(dtype, Dtype::Float32 | Dtype::Float64) {
        return Ok(());
    }
    Err(TensogramError::Encoding(format!(
        "simple_packing supports only float32 and float64 dtypes, got {dtype}"
    )))
}

/// Refuse `simple_packing` parameters under which an object of `dtype` could
/// not be read, whatever its payload.
///
/// The pipeline configuration is built from the descriptor for encoding,
/// pre-encoded objects, decoding and validation alike, so this keeps a writer
/// from storing what readers refuse.
fn check_readable(params: &SimplePackingParams, dtype: Dtype) -> Result<()> {
    simple_packing::validate_params(params).map_err(|e| TensogramError::Encoding(e.to_string()))?;
    // Packed integers are not negative, so no value lies below the reference
    // value; without packed bits every value is the reference value.
    let reference = params.reference_value as f32;
    let unreadable = reference == f32::INFINITY
        || (params.bits_per_value == 0 && reference == f32::NEG_INFINITY);
    if dtype == Dtype::Float32 && unreadable {
        return Err(TensogramError::Encoding(format!(
            "sp_reference_value {:e} is outside the float32 range: no value of this float32 \
             object could be read back; use float64 or another reference value",
            params.reference_value
        )));
    }
    Ok(())
}

/// Resolve the encoding type from a descriptor.
fn resolve_encoding(desc: &DataObjectDescriptor, dtype: Dtype) -> Result<EncodingType> {
    match desc.encoding.as_str() {
        "none" => Ok(EncodingType::None),
        name @ ("simple_packing" | SIMPLE_PACKING_ALIGNED) => {
            check_simple_packing_dtype(dtype)?;
            let params = extract_simple_packing_params(&desc.params)?;
            check_readable(&params, dtype)?;
            let float32 = dtype == Dtype::Float32;
            Ok(match (name == SIMPLE_PACKING_ALIGNED, float32) {
                (false, false) => EncodingType::SimplePacking(params),
                (false, true) => EncodingType::SimplePackingFloat32(params),
                (true, false) => EncodingType::SimplePackingAligned(params),
                (true, true) => EncodingType::SimplePackingAlignedFloat32(params),
            })
        }
        other => Err(TensogramError::Encoding(format!(
            "unknown encoding: {other}"
        ))),
    }
}

/// Resolve the filter type from a descriptor.
fn resolve_filter(desc: &DataObjectDescriptor) -> Result<FilterType> {
    match desc.filter.as_str() {
        "none" => Ok(FilterType::None),
        "shuffle" => {
            let element_size = usize::try_from(get_u64_param(
                &desc.params,
                "shuffle_element_size",
            )?)
            .map_err(|_| {
                TensogramError::Metadata("shuffle_element_size out of usize range".to_string())
            })?;
            Ok(FilterType::Shuffle { element_size })
        }
        other => Err(TensogramError::Encoding(format!("unknown filter: {other}"))),
    }
}

/// Resolve the compression type from a descriptor, using the resolved
/// encoding and filter for any codec that depends on them (szip bits_per_sample,
/// blosc2 typesize).
///
/// `encoding` and `filter` are consumed only by the feature-gated `szip` and
/// `blosc2` arms below.  With every codec that needs them disabled (e.g. a
/// `--no-default-features` build) they are genuinely unused, so the `allow`
/// is scoped precisely to that build configuration rather than applied
/// unconditionally.
#[cfg_attr(
    not(any(feature = "szip", feature = "szip-pure", feature = "blosc2")),
    allow(unused_variables)
)]
fn resolve_compression(
    desc: &DataObjectDescriptor,
    dtype: Dtype,
    encoding: &EncodingType,
    filter: &FilterType,
) -> Result<CompressionType> {
    match desc.compression.as_str() {
        "none" => Ok(CompressionType::None),
        #[cfg(any(feature = "szip", feature = "szip-pure"))]
        "szip" => {
            let rsi = u32::try_from(get_u64_param(&desc.params, "szip_rsi")?)
                .map_err(|_| TensogramError::Metadata("szip_rsi out of u32 range".to_string()))?;
            let block_size = u32::try_from(get_u64_param(&desc.params, "szip_block_size")?)
                .map_err(|_| {
                    TensogramError::Metadata("szip_block_size out of u32 range".to_string())
                })?;
            let flags = u32::try_from(get_u64_param(&desc.params, "szip_flags")?)
                .map_err(|_| TensogramError::Metadata("szip_flags out of u32 range".to_string()))?;
            let bits_per_sample = match (encoding.packing_params(), filter) {
                (Some(params), _) => params.bits_per_value,
                (None, FilterType::Shuffle { .. }) => 8,
                (None, FilterType::None) => (dtype.byte_width() * 8) as u32,
            };
            Ok(CompressionType::Szip {
                rsi,
                block_size,
                flags,
                bits_per_sample,
            })
        }
        #[cfg(any(feature = "zstd", feature = "zstd-pure"))]
        "zstd" => {
            // Strict-input contract: a present-but-wrong-type
            // `zstd_level` errors instead of silently defaulting to 3.
            // The `_or_default` accessor distinguishes "absent" (use
            // the default) from "wrong type" (reject).
            let level_i64 = get_i64_param_or_default(&desc.params, "zstd_level", 3)?;
            let level = i32::try_from(level_i64).map_err(|_| {
                TensogramError::Metadata(format!("zstd_level value {level_i64} out of i32 range"))
            })?;
            Ok(CompressionType::Zstd { level })
        }
        #[cfg(feature = "lz4")]
        "lz4" => Ok(CompressionType::Lz4),
        #[cfg(feature = "blosc2")]
        "blosc2" => {
            // Strict-input: present-but-non-text `blosc2_codec`
            // rejects (vs. previously silently falling back to
            // "lz4").
            let codec_str = get_text_param_or_default(&desc.params, "blosc2_codec", "lz4")?;
            let codec = match codec_str {
                "blosclz" => Blosc2Codec::Blosclz,
                "lz4" => Blosc2Codec::Lz4,
                "lz4hc" => Blosc2Codec::Lz4hc,
                "zlib" => Blosc2Codec::Zlib,
                "zstd" => Blosc2Codec::Zstd,
                other => {
                    return Err(TensogramError::Encoding(format!(
                        "unknown blosc2 codec: {other}"
                    )));
                }
            };
            // Strict-input: present-but-wrong-type `blosc2_clevel`
            // rejects instead of defaulting to 5.
            let clevel_i64 = get_i64_param_or_default(&desc.params, "blosc2_clevel", 5)?;
            let clevel = i32::try_from(clevel_i64).map_err(|_| {
                TensogramError::Metadata(format!(
                    "blosc2_clevel value {clevel_i64} out of i32 range"
                ))
            })?;
            let typesize = match (encoding.packing_params(), filter) {
                // A constant field packs to 0 bits and an empty payload;
                // blosc2 takes no element size below one byte.
                (Some(params), _) => (params.bits_per_value as usize).div_ceil(8).max(1),
                (None, FilterType::Shuffle { .. }) => 1,
                (None, FilterType::None) => dtype.byte_width(),
            };
            Ok(CompressionType::Blosc2 {
                codec,
                clevel,
                typesize,
            })
        }
        #[cfg(feature = "zfp")]
        "zfp" => {
            let mode_str = match desc.params.get("zfp_mode") {
                Some(ciborium::Value::Text(s)) => s.clone(),
                _ => {
                    return Err(TensogramError::Metadata(
                        "missing required parameter: zfp_mode".to_string(),
                    ));
                }
            };
            let mode = match mode_str.as_str() {
                "fixed_rate" => {
                    let rate = get_f64_param(&desc.params, "zfp_rate")?;
                    ZfpMode::FixedRate { rate }
                }
                "fixed_precision" => {
                    let precision = u32::try_from(get_u64_param(&desc.params, "zfp_precision")?)
                        .map_err(|_| {
                            TensogramError::Metadata("zfp_precision out of u32 range".to_string())
                        })?;
                    ZfpMode::FixedPrecision { precision }
                }
                "fixed_accuracy" => {
                    let tolerance = get_f64_param(&desc.params, "zfp_tolerance")?;
                    ZfpMode::FixedAccuracy { tolerance }
                }
                other => {
                    return Err(TensogramError::Encoding(format!(
                        "unknown zfp_mode: {other}"
                    )));
                }
            };
            Ok(CompressionType::Zfp { mode })
        }
        #[cfg(feature = "sz3")]
        "sz3" => {
            let mode_str = match desc.params.get("sz3_error_bound_mode") {
                Some(ciborium::Value::Text(s)) => s.clone(),
                _ => {
                    return Err(TensogramError::Metadata(
                        "missing required parameter: sz3_error_bound_mode".to_string(),
                    ));
                }
            };
            let bound_val = get_f64_param(&desc.params, "sz3_error_bound")?;
            let error_bound = match mode_str.as_str() {
                "abs" => Sz3ErrorBound::Absolute(bound_val),
                "rel" => Sz3ErrorBound::Relative(bound_val),
                "psnr" => Sz3ErrorBound::Psnr(bound_val),
                other => {
                    return Err(TensogramError::Encoding(format!(
                        "unknown sz3_error_bound_mode: {other}"
                    )));
                }
            };
            Ok(CompressionType::Sz3 { error_bound })
        }
        "rle" => {
            // Bitmask-only codec — see `plans/WIRE_FORMAT.md` §8.
            if dtype != Dtype::Bitmask {
                return Err(TensogramError::Encoding(format!(
                    "compression \"rle\" only supports dtype=bitmask, got dtype={:?}",
                    dtype
                )));
            }
            Ok(CompressionType::Rle)
        }
        "roaring" => {
            // Bitmask-only codec — see `plans/WIRE_FORMAT.md` §8.
            if dtype != Dtype::Bitmask {
                return Err(TensogramError::Encoding(format!(
                    "compression \"roaring\" only supports dtype=bitmask, got dtype={:?}",
                    dtype
                )));
            }
            Ok(CompressionType::Roaring)
        }
        other => Err(TensogramError::Encoding(format!(
            "unknown compression: {other}"
        ))),
    }
}

/// Why the descriptor's compression cannot take the object it describes, or
/// `None` when it can.
///
/// ZFP and SZ3 read their input as float64 numbers.  Any other dtype, and any
/// encoding or filter that runs before them, would be stored as wrong values.
/// For szip see [`unsupported_szip_input`].  `simple_packing_aligned` is
/// refused wherever it is not used.
///
/// Encoding (through [`build_pipeline_config_with_backend`]), decoding and
/// validation (both through [`unreadable_codec_input`]) share this rule.
pub(crate) fn unsupported_codec_input(desc: &DataObjectDescriptor, dtype: Dtype) -> Option<String> {
    let codec = desc.compression.as_str();
    if desc.encoding == SIMPLE_PACKING_ALIGNED
        && let Some(reason) = u32_param(desc, "sp_bits_per_value").and_then(|bits| {
            pipeline::refused_aligned_packing(bits, desc.filter != "none", codec == "szip")
        })
    {
        return Some(reason);
    }
    if codec == "szip" {
        return unsupported_szip_input(desc, dtype);
    }
    if !matches!(codec, "zfp" | "sz3") {
        return None;
    }
    let given = if dtype != Dtype::Float64 {
        format!("dtype {dtype}")
    } else if desc.encoding != "none" {
        format!("encoding \"{}\"", desc.encoding)
    } else if desc.filter != "none" {
        format!("filter \"{}\"", desc.filter)
    } else {
        return None;
    };
    Some(format!(
        "compression \"{codec}\" supports only float64 values, with encoding \"none\" and \
         filter \"none\", got {given}: data stored this way cannot be read back correctly; \
         use zstd, lz4, blosc2, or szip after the shuffle filter instead"
    ))
}

/// A parameter that is a `u32`.  One that is missing or of another type is
/// left to the stage that reads it.
fn u32_param(desc: &DataObjectDescriptor, key: &str) -> Option<u32> {
    get_u64_param(&desc.params, key)
        .ok()
        .and_then(|value| u32::try_from(value).ok())
}

/// Why szip cannot take the object `desc` describes, or `None` when it can.
///
/// szip reads every sample from a whole number of bytes, at most four.  A
/// parameter that is missing or of the wrong type is left to the stage that
/// reads it.
fn unsupported_szip_input(desc: &DataObjectDescriptor, dtype: Dtype) -> Option<String> {
    let flags = u32_param(desc, "szip_flags");
    if let Some(reason) = flags
        .and_then(pipeline::refused_szip_flags)
        .or_else(|| u32_param(desc, "szip_rsi").and_then(pipeline::refused_szip_rsi))
        .or_else(|| {
            u32_param(desc, "szip_block_size")
                .zip(flags)
                .and_then(|(size, flags)| pipeline::refused_szip_block_size(size, flags))
        })
    {
        return Some(reason);
    }
    match (desc.encoding.as_str(), desc.filter.as_str()) {
        ("simple_packing", _) => {
            u32_param(desc, "sp_bits_per_value").and_then(pipeline::refused_szip_packing_bits)
        }
        (SIMPLE_PACKING_ALIGNED, _) => flags.and_then(pipeline::refused_aligned_szip_flags),
        ("none", "none") => {
            let bits = match dtype {
                Dtype::Bitmask => 1,
                _ => dtype.byte_width() * 8,
            };
            (!matches!(bits, 8 | 16 | 32)).then(|| {
                format!(
                    "compression \"szip\" cannot take {dtype} values of {bits} bits: it works \
                     with samples of 8, 16, 24 or 32 bits only; use the shuffle filter before \
                     szip, or compress with zstd, lz4 or blosc2 instead"
                )
            })
        }
        // The shuffle filter hands szip single bytes.
        _ => None,
    }
}

/// [`unsupported_codec_input`] for an object that already exists, saying what
/// became of its values when an earlier version wrote it.
pub(crate) fn unreadable_codec_input(desc: &DataObjectDescriptor, dtype: Dtype) -> Option<String> {
    let reason = unsupported_codec_input(desc, dtype)?;
    // Versions up to 0.24.0 wrote these bit counts without complaint.  They
    // packed float64 only, so no float32 object comes from them.
    let damaged = dtype == Dtype::Float64
        && desc.compression == "szip"
        && desc.encoding == "simple_packing"
        && u32_param(desc, "sp_bits_per_value")
            .is_some_and(|bits| (1..32).contains(&bits) && !bits.is_multiple_of(8));
    if !damaged {
        return Some(reason);
    }
    Some(format!(
        "{reason}. The values of this object were damaged when it was written, in versions \
         up to 0.24.0: they cannot be read back, and must be encoded again from the source"
    ))
}

/// Check what can be checked of an szip object without decompressing it: used
/// by every read, complete or partial, by validation, and by the writers of
/// bytes that are already encoded.  `encoded_len` is the number of bytes of
/// the encoded values, without masks.
///
/// `szip_block_offsets`, when present, holds one bit position for each
/// reference sample interval: the first 0, each further than the one before,
/// all inside the encoded bytes.  Only partial reads need them.  An object with
/// nothing to compress has no stream: no bytes, and no offsets.
///
/// That an offset is exactly where its interval starts takes reading the stream
/// to tell, and is not checked here: `validate` checks it, and partial reads
/// trust only offsets that are known to be exact (see [`crate::szip_offsets`]).
pub(crate) fn check_szip_stream(
    desc: &DataObjectDescriptor,
    config: &PipelineConfig,
    encoded_len: usize,
) -> Result<()> {
    let Some(intervals) = pipeline::szip_intervals(config) else {
        return Ok(());
    };
    let offsets = desc.params.get("szip_block_offsets");
    if intervals == 0 {
        if encoded_len != 0 {
            return Err(TensogramError::Encoding(format!(
                "there is nothing to compress and so no szip stream: there must be no encoded \
                 bytes, got {encoded_len}"
            )));
        }
        return match offsets {
            None => Ok(()),
            Some(ciborium::Value::Array(offsets)) if offsets.is_empty() => Ok(()),
            Some(_) => Err(TensogramError::Metadata(
                "szip_block_offsets must be empty or absent: there is nothing to compress \
                 and so no szip stream"
                    .to_string(),
            )),
        };
    }
    if offsets.is_none() {
        return Ok(());
    }
    let offsets = validate_szip_block_offsets(&desc.params, encoded_len)?;
    if offsets.len() as u128 != intervals {
        return Err(TensogramError::Metadata(format!(
            "szip_block_offsets holds {} offsets, but the data has {intervals} reference sample \
             intervals",
            offsets.len()
        )));
    }
    Ok(())
}

/// The number of bytes of the encoded values in a payload that the caller gives
/// already encoded: masks, where `desc` has them, follow the values.
pub(crate) fn encoded_values_len(desc: &DataObjectDescriptor, payload_len: usize) -> usize {
    desc.masks
        .iter()
        .flat_map(|masks| [&masks.nan, &masks.pos_inf, &masks.neg_inf])
        .flatten()
        .map(|mask| usize::try_from(mask.offset).unwrap_or(usize::MAX))
        .fold(payload_len, usize::min)
}

/// [`build_pipeline_config_with_backend`] for decoding an existing object whose
/// encoded values take `encoded_len` bytes.
pub(crate) fn build_decode_pipeline_config(
    desc: &DataObjectDescriptor,
    num_values: usize,
    dtype: Dtype,
    compression_backend: pipeline::CompressionBackend,
    intra_codec_threads: u32,
    encoded_len: usize,
) -> Result<PipelineConfig> {
    if let Some(reason) = unreadable_codec_input(desc, dtype) {
        return Err(TensogramError::Encoding(reason));
    }
    let config = build_pipeline_config_with_backend(
        desc,
        num_values,
        dtype,
        compression_backend,
        intra_codec_threads,
    )?;
    check_szip_stream(desc, &config, encoded_len)?;
    Ok(config)
}

/// With szip and no filter, values whose bit count does not fill whole bytes
/// are stored as `simple_packing_aligned`: write that name into a
/// `simple_packing` descriptor it applies to.
pub(crate) fn name_packing_for_compression(desc: &mut DataObjectDescriptor) {
    let aligned = desc.encoding == "simple_packing"
        && u32_param(desc, "sp_bits_per_value").is_some_and(|bits| {
            pipeline::refused_aligned_packing(
                bits,
                desc.filter != "none",
                desc.compression == "szip",
            )
            .is_none()
        });
    if aligned {
        desc.encoding = SIMPLE_PACKING_ALIGNED.to_string();
    }
}

/// Build a pipeline config with an explicit compression backend override
/// and an intra-codec thread budget.
///
/// `intra_codec_threads == 0` preserves the pre-threads behaviour and is
/// what direct pipeline callers (benchmarks, external code) should use.
pub(crate) fn build_pipeline_config_with_backend(
    desc: &DataObjectDescriptor,
    num_values: usize,
    dtype: Dtype,
    compression_backend: pipeline::CompressionBackend,
    intra_codec_threads: u32,
) -> Result<PipelineConfig> {
    // Checked before the stages are resolved, so that a refused combination
    // is reported as such rather than as a missing parameter.
    if let Some(reason) = unsupported_codec_input(desc, dtype) {
        return Err(TensogramError::Encoding(reason));
    }
    let encoding = resolve_encoding(desc, dtype)?;
    let filter = resolve_filter(desc)?;
    let compression = resolve_compression(desc, dtype, &encoding, &filter)?;

    Ok(PipelineConfig {
        encoding,
        filter,
        compression,
        num_values,
        byte_order: desc.byte_order,
        dtype_byte_width: dtype.byte_width(),
        swap_unit_size: dtype.swap_unit_size(),
        compression_backend,
        intra_codec_threads,
        // `compute_hash` is not carried in the descriptor — the caller
        // (encode_one_object / streaming) flips it on when a hash is
        // requested.  Default off so direct pipeline callers pay nothing
        // for hashing unless they opt in.
        compute_hash: false,
    })
}

fn extract_simple_packing_params(
    params: &BTreeMap<String, ciborium::Value>,
) -> Result<SimplePackingParams> {
    let reference_value = get_f64_param(params, "sp_reference_value")?;
    if reference_value.is_nan() || reference_value.is_infinite() {
        return Err(TensogramError::Metadata(format!(
            "sp_reference_value must be finite, got {reference_value}"
        )));
    }
    Ok(SimplePackingParams {
        reference_value,
        binary_scale_factor: i32::try_from(get_i64_param(params, "sp_binary_scale_factor")?)
            .map_err(|_| {
                TensogramError::Metadata("sp_binary_scale_factor out of i32 range".to_string())
            })?,
        decimal_scale_factor: i32::try_from(get_i64_param(params, "sp_decimal_scale_factor")?)
            .map_err(|_| {
                TensogramError::Metadata("sp_decimal_scale_factor out of i32 range".to_string())
            })?,
        bits_per_value: u32::try_from(get_u64_param(params, "sp_bits_per_value")?).map_err(
            |_| TensogramError::Metadata("sp_bits_per_value out of u32 range".to_string()),
        )?,
    })
}

/// Complete the params of a descriptor whose values are about to be encoded
/// with those that it may leave out: the szip settings (see
/// [`crate::pipeline::fill_szip_defaults`]) and the params that
/// `simple_packing` computes from the values.
///
/// The `masks` that the given descriptor carries are dropped: they describe
/// the message that it was read from.  The encoder sets those of
/// `data_bytes` once the pipeline has run.
///
/// Every encoder of values calls this before it builds the pipeline.  The
/// writers of bytes that are already encoded do not.  `masks` is what
/// [`substitute_and_mask::substitute_and_mask`] found in `data_bytes`.
pub(crate) fn complete_params(
    desc: &mut DataObjectDescriptor,
    data_bytes: &[u8],
    masks: &MaskSet,
) -> Result<()> {
    // A `masks` key that reached the params, as from a binding that does not
    // read the field, would be written as the field.
    desc.masks = None;
    desc.params.remove("masks");
    crate::pipeline::fill_szip_defaults(desc);
    resolve_simple_packing_params(desc, data_bytes, masks)
}

/// Auto-compute the reference / binary-scale params for a
/// `simple_packing` descriptor when they are absent.
///
/// When a caller writes (in any language):
///
/// ```text
/// desc = { encoding: "simple_packing", sp_bits_per_value: 16, ... }
/// ```
///
/// the four-key explicit form
/// (`sp_reference_value` + `sp_binary_scale_factor` + the two knob
/// keys) is derived from the input data on the fly.  The descriptor
/// is then stamped with all four so that the wire-format representation
/// stays self-describing.
///
/// Contract:
/// * No-op when `encoding` is neither `"simple_packing"` nor
///   `"simple_packing_aligned"`.
/// * Writes the name that fits the compression into a `simple_packing`
///   descriptor: see [`name_packing_for_compression`].
/// * No-op when both `sp_reference_value` and `sp_binary_scale_factor`
///   are already present — explicit user values win and are not
///   recomputed.  This supports advanced workflows that pin the
///   reference value across many objects (e.g. for time-series delta
///   encoding downstream).
/// * `sp_bits_per_value` is required on both the auto-compute and
///   explicit-params paths — error otherwise.
/// * `sp_decimal_scale_factor` defaults to `0` when absent.
/// * The data bytes are interpreted as the descriptor's dtype in its
///   declared byte order.  Only `Dtype::Float32` and `Dtype::Float64` are
///   accepted; float32 values are widened, which is exact, so they give the
///   parameters of the same values as float64.  The pipeline builder
///   re-checks the dtype for callers that bypass this resolver.
/// * The data must hold exactly the elements of the descriptor's shape.
///   Data of the other float width would otherwise be packed into a message
///   that cannot be read back.
/// * NaN and ±Inf that `masks` records are left out: the params are those of
///   the other values, as if the data held no others.  Without any other
///   value the reference value and the binary scale factor are 0.  The
///   masked positions are packed as `0.0` is, limited to the packed range.
///   Data without masks must be finite.
pub(crate) fn resolve_simple_packing_params(
    desc: &mut DataObjectDescriptor,
    data_bytes: &[u8],
    masks: &MaskSet,
) -> Result<()> {
    if !matches!(
        desc.encoding.as_str(),
        "simple_packing" | SIMPLE_PACKING_ALIGNED
    ) {
        return Ok(());
    }

    check_simple_packing_dtype(desc.dtype)?;
    name_packing_for_compression(desc);

    let expected_bytes = desc
        .num_elements()?
        .checked_mul(desc.dtype.byte_width())
        .ok_or_else(|| TensogramError::Metadata("shape product overflow".to_string()))?;
    if data_bytes.len() != expected_bytes {
        return Err(TensogramError::Metadata(format!(
            "data_len {} does not match expected {expected_bytes} bytes from shape and dtype",
            data_bytes.len()
        )));
    }

    // sp_bits_per_value is required regardless of which path we take —
    // the explicit 4-key form needs it for the bit-packing layout, and
    // the auto-compute form needs it for `compute_params`.  Check it
    // here so the error is consistent and points at the canonical
    // missing key, rather than failing later in the pipeline-config
    // builder with a less specific message.
    if !desc.params.contains_key("sp_bits_per_value") {
        return Err(TensogramError::Metadata(
            "simple_packing requires sp_bits_per_value, the number of bits of each packed \
             value: add sp_bits_per_value to the descriptor, for example 16. \
             The encoder can auto-compute sp_reference_value and sp_binary_scale_factor \
             from the data when both are left out."
                .to_string(),
        ));
    }

    // The two derived keys are an all-or-nothing pair.  Providing only
    // one would either silently get overwritten by auto-compute (if we
    // ran it) or produce a meaningless mix of user-supplied + derived
    // values.  Detecting this here gives the user a clear error
    // before any encoding work happens.
    let has_ref = desc.params.contains_key("sp_reference_value");
    let has_bsf = desc.params.contains_key("sp_binary_scale_factor");
    if has_ref ^ has_bsf {
        let (set, missing) = if has_ref {
            ("sp_reference_value", "sp_binary_scale_factor")
        } else {
            ("sp_binary_scale_factor", "sp_reference_value")
        };
        return Err(TensogramError::Metadata(format!(
            "simple_packing: descriptor sets {set} but not {missing}.  \
             Provide both for explicit-params encoding, or neither to \
             let the encoder auto-compute them from the data."
        )));
    }

    // Explicit computed params present — trust them, skip the
    // auto-compute work entirely.  We still default the
    // sp_decimal_scale_factor knob when absent so the pipeline's
    // extract_simple_packing_params doesn't fault on a missing key.
    if has_ref && has_bsf {
        desc.params
            .entry("sp_decimal_scale_factor".to_string())
            .or_insert(ciborium::Value::Integer(0i64.into()));
        return Ok(());
    }

    let bits_per_value = u32::try_from(get_u64_param(&desc.params, "sp_bits_per_value")?)
        .map_err(|_| TensogramError::Metadata("sp_bits_per_value out of u32 range".to_string()))?;
    // Strict-input: a present-but-non-integer `sp_decimal_scale_factor`
    // is rejected.  Absence falls back to `0` (the standard default
    // documented at the field level — use a non-zero value only when
    // your data needs decimal-tier scaling).
    let decimal_scale_factor = i32::try_from(get_i64_param_or_default(
        &desc.params,
        "sp_decimal_scale_factor",
        0,
    )?)
    .map_err(|_| {
        TensogramError::Metadata("sp_decimal_scale_factor out of i32 range".to_string())
    })?;

    let mut values = bytes_as_f64_vec(data_bytes, desc.dtype, desc.byte_order)?;
    // With masks, the values that are not finite are the masked ones: any
    // other was refused when the masks were made.
    if !masks.is_empty() {
        values.retain(|v| v.is_finite());
    }
    let params = simple_packing::compute_params(&values, bits_per_value, decimal_scale_factor)
        .map_err(|e| TensogramError::Encoding(e.to_string()))?;

    desc.params.insert(
        "sp_reference_value".to_string(),
        ciborium::Value::Float(params.reference_value),
    );
    desc.params.insert(
        "sp_binary_scale_factor".to_string(),
        ciborium::Value::Integer(i64::from(params.binary_scale_factor).into()),
    );
    desc.params.insert(
        "sp_decimal_scale_factor".to_string(),
        ciborium::Value::Integer(i64::from(params.decimal_scale_factor).into()),
    );
    desc.params.insert(
        "sp_bits_per_value".to_string(),
        ciborium::Value::Integer(i64::from(params.bits_per_value).into()),
    );
    Ok(())
}

/// Read float32 or float64 elements as float64 numbers, honouring the
/// descriptor's byte order.  Used by the simple_packing auto-compute path.
///
/// `dtype` must be one of the two.  Uses fallible
/// `try_reserve_exact` rather than `collect()` so that allocation failure on
/// very large inputs surfaces as a structured `TensogramError` instead of
/// aborting the process — matching the pattern in
/// `tensogram_encodings::pipeline`.
fn bytes_as_f64_vec(bytes: &[u8], dtype: Dtype, byte_order: ByteOrder) -> Result<Vec<f64>> {
    let width = dtype.byte_width();
    if !bytes.len().is_multiple_of(width) {
        return Err(TensogramError::Metadata(format!(
            "simple_packing: input byte length {} is not a multiple of {width} ({dtype})",
            bytes.len()
        )));
    }
    let n = bytes.len() / width;
    let mut out: Vec<f64> = Vec::new();
    out.try_reserve_exact(n).map_err(|e| {
        TensogramError::Encoding(format!(
            "simple_packing: failed to reserve {} bytes for byte-to-f64 \
             conversion: {e}",
            n.saturating_mul(std::mem::size_of::<f64>()),
        ))
    })?;
    if dtype == Dtype::Float32 {
        for chunk in bytes.chunks_exact(width) {
            let mut buf = [0u8; 4];
            buf.copy_from_slice(chunk);
            out.push(f64::from(match byte_order {
                ByteOrder::Big => f32::from_be_bytes(buf),
                ByteOrder::Little => f32::from_le_bytes(buf),
            }));
        }
    } else {
        for chunk in bytes.chunks_exact(width) {
            let mut buf = [0u8; 8];
            buf.copy_from_slice(chunk);
            out.push(match byte_order {
                ByteOrder::Big => f64::from_be_bytes(buf),
                ByteOrder::Little => f64::from_le_bytes(buf),
            });
        }
    }
    Ok(out)
}

/// Maximum integer absolutely representable in `f64` without loss of
/// precision (`2^53`).  Beyond this magnitude, the conversion `i64 as
/// f64` rounds to the nearest even — silent precision loss.
const F64_EXACT_INT_BOUND: i128 = 1 << 53;

pub(crate) fn get_f64_param(params: &BTreeMap<String, ciborium::Value>, key: &str) -> Result<f64> {
    match params.get(key) {
        Some(ciborium::Value::Float(f)) => Ok(*f),
        Some(ciborium::Value::Integer(i)) => {
            // Strict-input contract: integers outside `[-2^53, 2^53]`
            // cannot be represented exactly in f64; converting them
            // would silently round.  Reject so the caller is forced
            // to either supply a float literal or pick a different
            // codec parameter.
            let n: i128 = (*i).into();
            if n.abs() > F64_EXACT_INT_BOUND {
                return Err(TensogramError::Metadata(format!(
                    "{key}: integer value {n} is outside the f64 \
                     exact-representable range [-2^53, 2^53]; \
                     converting to f64 would silently lose precision. \
                     Supply a float literal or pick a parameter that \
                     accepts integers up to i64::MAX."
                )));
            }
            // Within the exact-representable range, `as f64` is
            // lossless on every supported target.
            Ok(n as f64)
        }
        Some(other) => Err(TensogramError::Metadata(format!(
            "expected number for {key}, got {kind}",
            kind = crate::metadata::cbor_value_kind(other),
        ))),
        None => Err(TensogramError::Metadata(format!(
            "missing required parameter: {key}"
        ))),
    }
}

pub(crate) fn get_i64_param(params: &BTreeMap<String, ciborium::Value>, key: &str) -> Result<i64> {
    match params.get(key) {
        Some(ciborium::Value::Integer(i)) => {
            let n: i128 = (*i).into();
            i64::try_from(n).map_err(|_| {
                TensogramError::Metadata(format!("integer value {n} out of i64 range for {key}"))
            })
        }
        Some(other) => Err(TensogramError::Metadata(format!(
            "expected integer for {key}, got {kind}",
            kind = crate::metadata::cbor_value_kind(other),
        ))),
        None => Err(TensogramError::Metadata(format!(
            "missing required parameter: {key}"
        ))),
    }
}

/// Optional integer parameter accessor.
///
/// Distinguishes "key absent" (returns `default`) from "key present
/// but wrong CBOR type" (returns `Err`).  Earlier code used
/// `get_i64_param(...).unwrap_or(default)` which collapsed both into
/// the default — a strict-input violation: a typo such as
/// `zstd_level: "high"` (string) silently fell back to the default
/// level instead of erroring.
///
/// Use this whenever a numeric codec parameter has a sensible default
/// for the absent case but should reject other CBOR shapes.
pub(crate) fn get_i64_param_or_default(
    params: &BTreeMap<String, ciborium::Value>,
    key: &str,
    default: i64,
) -> Result<i64> {
    match params.get(key) {
        Some(ciborium::Value::Integer(i)) => {
            let n: i128 = (*i).into();
            i64::try_from(n).map_err(|_| {
                TensogramError::Metadata(format!("integer value {n} out of i64 range for {key}"))
            })
        }
        Some(other) => Err(TensogramError::Metadata(format!(
            "expected integer for {key}, got {kind}; \
             if you meant to use the default ({default}), omit the key",
            kind = crate::metadata::cbor_value_kind(other),
        ))),
        None => Ok(default),
    }
}

pub(crate) fn get_u64_param(params: &BTreeMap<String, ciborium::Value>, key: &str) -> Result<u64> {
    match params.get(key) {
        Some(ciborium::Value::Integer(i)) => {
            let n: i128 = (*i).into();
            u64::try_from(n).map_err(|_| {
                TensogramError::Metadata(format!("integer value {n} out of u64 range for {key}"))
            })
        }
        Some(other) => Err(TensogramError::Metadata(format!(
            "expected integer for {key}, got {kind}",
            kind = crate::metadata::cbor_value_kind(other),
        ))),
        None => Err(TensogramError::Metadata(format!(
            "missing required parameter: {key}"
        ))),
    }
}

/// Optional text parameter accessor with strict type-checking.
///
/// Same shape as [`get_i64_param_or_default`]: returns `default` when
/// the key is absent, but rejects non-text CBOR values.  Used for
/// codec sub-codec selectors (e.g. `blosc2_codec`).
//
// Currently the only call site lives behind `#[cfg(feature = "blosc2")]`,
// so the function would be flagged as dead code in feature combinations
// that exclude blosc2 (notably the WASM build).  The helper is also
// exercised by unit tests, so we permit `test` builds too.
#[cfg(any(feature = "blosc2", test))]
pub(crate) fn get_text_param_or_default<'a>(
    params: &'a BTreeMap<String, ciborium::Value>,
    key: &str,
    default: &'a str,
) -> Result<&'a str> {
    match params.get(key) {
        Some(ciborium::Value::Text(s)) => Ok(s.as_str()),
        Some(other) => Err(TensogramError::Metadata(format!(
            "expected text for {key}, got {kind}; \
             if you meant to use the default ({default:?}), omit the key",
            kind = crate::metadata::cbor_value_kind(other),
        ))),
        None => Ok(default),
    }
}

pub(crate) fn validate_szip_block_offsets(
    params: &BTreeMap<String, ciborium::Value>,
    encoded_bytes_len: usize,
) -> Result<Vec<u64>> {
    let value = params.get("szip_block_offsets").ok_or_else(|| {
        TensogramError::Metadata(
            "missing required parameter: szip_block_offsets for szip compression".to_string(),
        )
    })?;

    let offsets = match value {
        ciborium::Value::Array(arr) => arr,
        other => {
            return Err(TensogramError::Metadata(format!(
                "szip_block_offsets must be an array, got {other:?}"
            )));
        }
    };

    if offsets.is_empty() {
        return Err(TensogramError::Metadata(
            "szip_block_offsets must not be empty; first offset must be 0".to_string(),
        ));
    }

    // In `u128`: `usize` cannot count the bits of 512 MiB on 32-bit targets.
    let bit_bound = encoded_bytes_len as u128 * 8;

    let mut parsed_offsets = Vec::with_capacity(offsets.len());
    for (idx, item) in offsets.iter().enumerate() {
        let offset = match item {
            ciborium::Value::Integer(i) => {
                let n: i128 = (*i).into();
                u64::try_from(n).map_err(|_| {
                    TensogramError::Metadata(format!(
                        "szip_block_offsets[{idx}] = {n} out of u64 range"
                    ))
                })?
            }
            other => {
                return Err(TensogramError::Metadata(format!(
                    "szip_block_offsets[{idx}] must be an integer, got {other:?}"
                )));
            }
        };

        // An interval starts inside the encoded bytes, never at their end.
        if u128::from(offset) >= bit_bound {
            return Err(TensogramError::Metadata(format!(
                "szip_block_offsets[{idx}] = {offset} exceeds bit bound {bit_bound} (encoded_bytes_len = {encoded_bytes_len} bytes, {bit_bound} bits)"
            )));
        }

        if idx == 0 {
            if offset != 0 {
                return Err(TensogramError::Metadata(format!(
                    "szip_block_offsets[0] must be 0, got {offset}"
                )));
            }
        } else {
            let prev = parsed_offsets[idx - 1];
            if offset <= prev {
                return Err(TensogramError::Metadata(format!(
                    "szip_block_offsets must be strictly increasing: szip_block_offsets[{}] = {}, szip_block_offsets[{idx}] = {offset}",
                    idx - 1,
                    prev
                )));
            }
        }

        parsed_offsets.push(offset);
    }

    Ok(parsed_offsets)
}

pub(crate) fn validate_no_szip_offsets_for_non_szip(desc: &DataObjectDescriptor) -> Result<()> {
    if desc.compression != "szip" && desc.params.contains_key("szip_block_offsets") {
        return Err(TensogramError::Metadata(format!(
            "szip_block_offsets provided but compression is '{}', not 'szip'",
            desc.compression
        )));
    }
    Ok(())
}

/// Compose the payload region for a data-object frame.
///
/// The layout emitted is
/// `[encoded_payload][mask_nan][mask_inf+][mask_inf-]`
/// where each mask section is present iff the corresponding
/// [`MaskSet`] field is `Some`.  The returned [`MasksMetadata`]
/// records each section's byte offset (relative to the start of the
/// region) and length.
///
/// When [`MaskSet::is_empty`], the returned region is the caller's
/// `encoded_payload` unchanged and the metadata is `None` — the
/// resulting frame is byte-identical to the legacy `NTensorFrame`
/// payload layout except for the frame-type number.
///
/// # Small-mask fallback
///
/// When a mask's uncompressed bit-packed byte count is
/// `≤ small_threshold` (default 128, configurable and set to `0` to
/// disable), the method is forced to [`MaskMethod::None`] regardless
/// of the caller's requested method.  The resulting
/// [`MaskDescriptor::method`] reflects what was actually written,
/// not the caller's request.
///
/// Takes the per-kind methods + threshold directly rather than an
/// [`EncodeOptions`] reference so `StreamingEncoder` can call it
/// from its field snapshot without borrowing a synthesised options
/// struct.
pub(crate) fn compose_payload_region(
    mut encoded_payload: Vec<u8>,
    masks: MaskSet,
    nan_method: &MaskMethod,
    pos_inf_method: &MaskMethod,
    neg_inf_method: &MaskMethod,
    small_threshold: usize,
) -> Result<(Vec<u8>, Option<MasksMetadata>)> {
    if masks.is_empty() {
        return Ok((encoded_payload, None));
    }

    let mut metadata = MasksMetadata::default();
    let mut region_cursor = encoded_payload.len() as u64;

    // Append each present mask to the payload region and record its
    // descriptor.  Canonical order matches the CBOR key sort —
    // nan < inf+ < inf- — so the mask region stays byte-stable
    // across identical inputs.
    let mut append_one =
        |bits_opt: Option<&Vec<bool>>, method: &MaskMethod| -> Result<Option<MaskDescriptor>> {
            let Some(bits) = bits_opt else {
                return Ok(None);
            };
            let (blob, used_method) = encode_one_mask(bits, method.clone(), small_threshold)?;
            let desc = MaskDescriptor {
                method: used_method.name().to_string(),
                offset: region_cursor,
                length: blob.len() as u64,
                params: mask_params_cbor(&used_method),
            };
            region_cursor += blob.len() as u64;
            encoded_payload.extend_from_slice(&blob);
            Ok(Some(desc))
        };
    metadata.nan = append_one(masks.nan.as_ref(), nan_method)?;
    metadata.pos_inf = append_one(masks.pos_inf.as_ref(), pos_inf_method)?;
    metadata.neg_inf = append_one(masks.neg_inf.as_ref(), neg_inf_method)?;

    Ok((encoded_payload, Some(metadata)))
}

/// Compress one mask using the caller's chosen method, with auto-
/// fallback to [`MaskMethod::None`] for small masks.  Returns the
/// serialised blob AND the method actually used (may differ from the
/// requested method due to the small-mask fallback — see
/// [`compose_payload_region`]).
fn encode_one_mask(
    bits: &[bool],
    requested: MaskMethod,
    small_threshold: usize,
) -> Result<(Vec<u8>, MaskMethod)> {
    use tensogram_encodings::bitmask;

    // Small-mask fallback: compare the raw bit-packed byte count
    // against the threshold.  When `small_threshold == 0` the
    // fallback is disabled and we always honour the requested method.
    let uncompressed_bytes = bits.len().div_ceil(8);
    let method = if small_threshold > 0 && uncompressed_bytes <= small_threshold {
        MaskMethod::None
    } else {
        requested
    };

    let blob = match &method {
        MaskMethod::None => bitmask::codecs::encode_none(bits)
            .map_err(|e| TensogramError::Encoding(format!("bitmask pack: {e}")))?,
        MaskMethod::Rle => bitmask::rle::encode(bits),
        MaskMethod::Roaring => bitmask::roaring::encode(bits)
            .map_err(|e| TensogramError::Encoding(format!("roaring mask encode: {e}")))?,
        MaskMethod::Lz4 => bitmask::codecs::encode_lz4(bits)
            .map_err(|e| TensogramError::Encoding(format!("lz4 mask encode: {e}")))?,
        MaskMethod::Zstd { level } => bitmask::codecs::encode_zstd(bits, *level)
            .map_err(|e| TensogramError::Encoding(format!("zstd mask encode: {e}")))?,
        #[cfg(feature = "blosc2")]
        MaskMethod::Blosc2 { codec, level } => bitmask::codecs::encode_blosc2(bits, *codec, *level)
            .map_err(|e| TensogramError::Encoding(format!("blosc2 mask encode: {e}")))?,
    };

    Ok((blob, method))
}

/// Build the `params` sub-map for a [`MaskDescriptor`] per
/// `plans/WIRE_FORMAT.md` §6.5.1.  Empty for the parameter-less
/// methods; populated for `zstd` / `blosc2`.
fn mask_params_cbor(method: &MaskMethod) -> BTreeMap<String, ciborium::Value> {
    let mut params = BTreeMap::new();
    match method {
        MaskMethod::None | MaskMethod::Rle | MaskMethod::Roaring | MaskMethod::Lz4 => {}
        MaskMethod::Zstd { level } => {
            if let Some(l) = level {
                params.insert(
                    "level".to_string(),
                    ciborium::Value::Integer((*l as i64).into()),
                );
            }
        }
        #[cfg(feature = "blosc2")]
        MaskMethod::Blosc2 { codec, level } => {
            let codec_str = match codec {
                Blosc2Codec::Blosclz => "blosclz",
                Blosc2Codec::Lz4 => "lz4",
                Blosc2Codec::Lz4hc => "lz4hc",
                Blosc2Codec::Zlib => "zlib",
                Blosc2Codec::Zstd => "zstd",
            };
            params.insert(
                "codec".to_string(),
                ciborium::Value::Text(codec_str.to_string()),
            );
            params.insert(
                "level".to_string(),
                ciborium::Value::Integer((*level as i64).into()),
            );
        }
    }
    params
}

// ── Edge case tests ─────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::{DecodeOptions, decode};
    use crate::types::{ByteOrder, GlobalMetadata};
    use std::collections::BTreeMap;

    fn make_descriptor(shape: Vec<u64>) -> DataObjectDescriptor {
        let strides = {
            let mut s = vec![1u64; shape.len()];
            for i in (0..shape.len().saturating_sub(1)).rev() {
                s[i] = s[i + 1] * shape[i + 1];
            }
            s
        };
        DataObjectDescriptor {
            obj_type: "ntensor".to_string(),
            ndim: shape.len() as u64,
            shape,
            strides,
            dtype: Dtype::Float32,
            byte_order: ByteOrder::native(),
            encoding: "none".to_string(),
            filter: "none".to_string(),
            compression: "none".to_string(),
            params: BTreeMap::new(),
            masks: None,
        }
    }

    // ── Category 1: base array mismatches ────────────────────────────────

    #[test]
    fn test_base_more_entries_than_descriptors_rejected() {
        // base has 5 entries but only 2 descriptors — should error.
        let meta = GlobalMetadata {
            base: vec![
                BTreeMap::new(),
                BTreeMap::new(),
                BTreeMap::new(),
                BTreeMap::new(),
                BTreeMap::new(),
            ],
            ..Default::default()
        };
        let desc = make_descriptor(vec![4]);
        let data = vec![0u8; 16];
        let options = EncodeOptions {
            hashing: false,
            ..Default::default()
        };
        let result = encode(
            &meta,
            &[(&desc, data.as_slice()), (&desc, data.as_slice())],
            &options,
        );
        assert!(
            result.is_err(),
            "5 base entries with 2 descriptors should fail"
        );
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("5") && err.contains("2"),
            "error should mention counts: {err}"
        );
    }

    #[test]
    fn test_base_fewer_entries_than_descriptors_auto_extended() {
        // base has 0 entries but 3 descriptors — auto-extends, _reserved_ inserted.
        let meta = GlobalMetadata {
            base: vec![],
            ..Default::default()
        };
        let desc = make_descriptor(vec![2]);
        let data = vec![0u8; 8];
        let options = EncodeOptions {
            hashing: false,
            ..Default::default()
        };
        let msg = encode(
            &meta,
            &[
                (&desc, data.as_slice()),
                (&desc, data.as_slice()),
                (&desc, data.as_slice()),
            ],
            &options,
        )
        .unwrap();

        let (decoded, _) = decode(&msg, &DecodeOptions::default()).unwrap();
        assert_eq!(decoded.base.len(), 3);
        // Each entry should have _reserved_ with tensor info
        for entry in &decoded.base {
            assert!(
                entry.contains_key("_reserved_"),
                "auto-extended base entry should have _reserved_"
            );
        }
    }

    #[test]
    fn test_base_entry_with_top_level_key_names_no_collision() {
        // base[0] contains a key named "version" — no collision with top-level version.
        let mut entry = BTreeMap::new();
        entry.insert(
            "version".to_string(),
            ciborium::Value::Text("my-version".to_string()),
        );
        entry.insert(
            "base".to_string(),
            ciborium::Value::Text("not-the-real-base".to_string()),
        );
        let meta = GlobalMetadata {
            base: vec![entry],
            ..Default::default()
        };
        let desc = make_descriptor(vec![2]);
        let data = vec![0u8; 8];
        let options = EncodeOptions {
            hashing: false,
            ..Default::default()
        };
        let msg = encode(&meta, &[(&desc, data.as_slice())], &options).unwrap();
        let (decoded, _) = decode(&msg, &DecodeOptions::default()).unwrap();

        // `version` and `base` are just free-form keys inside a
        // per-object `base[0]` entry — they have no special meaning
        // there.  The wire-format version lives in the preamble
        // (see `plans/WIRE_FORMAT.md` §3), not in CBOR metadata.
        assert_eq!(
            decoded.base[0].get("version"),
            Some(&ciborium::Value::Text("my-version".to_string()))
        );
        assert_eq!(
            decoded.base[0].get("base"),
            Some(&ciborium::Value::Text("not-the-real-base".to_string()))
        );
    }

    #[test]
    fn test_base_entry_with_deeply_nested_reserved_allowed() {
        // Only top-level _reserved_ in base[i] should be rejected.
        // Deeply nested _reserved_ (like {"foo": {"_reserved_": ...}}) is fine.
        let nested = ciborium::Value::Map(vec![(
            ciborium::Value::Text("_reserved_".to_string()),
            ciborium::Value::Text("nested-is-ok".to_string()),
        )]);
        let mut entry = BTreeMap::new();
        entry.insert("foo".to_string(), nested);
        let meta = GlobalMetadata {
            base: vec![entry],
            ..Default::default()
        };
        let desc = make_descriptor(vec![2]);
        let data = vec![0u8; 8];
        let options = EncodeOptions {
            hashing: false,
            ..Default::default()
        };
        // Should succeed — only top-level _reserved_ is rejected
        let msg = encode(&meta, &[(&desc, data.as_slice())], &options).unwrap();
        let (decoded, _) = decode(&msg, &DecodeOptions::default()).unwrap();
        // The nested _reserved_ should survive
        let foo = decoded.base[0].get("foo").unwrap();
        if let ciborium::Value::Map(pairs) = foo {
            assert_eq!(pairs.len(), 1);
        } else {
            panic!("expected map for foo");
        }
    }

    // ── Category 2: _reserved_ edge cases ────────────────────────────────

    #[test]
    fn test_reserved_rejected_at_message_level() {
        let mut reserved = BTreeMap::new();
        reserved.insert(
            "rogue".to_string(),
            ciborium::Value::Text("bad".to_string()),
        );
        let meta = GlobalMetadata {
            reserved,
            ..Default::default()
        };
        let desc = make_descriptor(vec![2]);
        let data = vec![0u8; 8];
        let result = encode(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        );
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("_reserved_") && err.contains("message level"),
            "error: {err}"
        );
    }

    #[test]
    fn test_reserved_rejected_in_base_entry() {
        let mut entry = BTreeMap::new();
        entry.insert("_reserved_".to_string(), ciborium::Value::Map(vec![]));
        let meta = GlobalMetadata {
            base: vec![entry],
            ..Default::default()
        };
        let desc = make_descriptor(vec![2]);
        let data = vec![0u8; 8];
        let result = encode(
            &meta,
            &[(&desc, data.as_slice())],
            &EncodeOptions::default(),
        );
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("_reserved_") && err.contains("base[0]"),
            "error: {err}"
        );
    }

    #[test]
    fn test_reserved_tensor_has_four_keys_after_encode() {
        let meta = GlobalMetadata::default();
        let desc = make_descriptor(vec![3, 4]);
        let data = vec![0u8; 3 * 4 * 4]; // 3*4 float32
        let options = EncodeOptions {
            hashing: false,
            ..Default::default()
        };
        let msg = encode(&meta, &[(&desc, data.as_slice())], &options).unwrap();
        let (decoded, _) = decode(&msg, &DecodeOptions::default()).unwrap();

        let reserved = decoded.base[0]
            .get("_reserved_")
            .expect("_reserved_ missing");
        if let ciborium::Value::Map(pairs) = reserved {
            // Should have "tensor" key
            let tensor_entry = pairs
                .iter()
                .find(|(k, _)| *k == ciborium::Value::Text("tensor".to_string()));
            assert!(tensor_entry.is_some(), "missing tensor key in _reserved_");
            if let Some((_, ciborium::Value::Map(tensor_pairs))) = tensor_entry {
                let keys: Vec<String> = tensor_pairs
                    .iter()
                    .filter_map(|(k, _)| {
                        if let ciborium::Value::Text(s) = k {
                            Some(s.clone())
                        } else {
                            None
                        }
                    })
                    .collect();
                assert_eq!(keys.len(), 4, "tensor should have 4 keys, got: {keys:?}");
                assert!(keys.contains(&"ndim".to_string()));
                assert!(keys.contains(&"shape".to_string()));
                assert!(keys.contains(&"strides".to_string()));
                assert!(keys.contains(&"dtype".to_string()));
            } else {
                panic!("tensor is not a map");
            }
        } else {
            panic!("_reserved_ is not a map");
        }
    }

    #[test]
    fn test_reserved_tensor_scalar_ndim_zero() {
        // Scalar: ndim=0, shape=[], strides=[]
        let desc = DataObjectDescriptor {
            obj_type: "ntensor".to_string(),
            ndim: 0,
            shape: vec![],
            strides: vec![],
            dtype: Dtype::Float32,
            byte_order: ByteOrder::native(),
            encoding: "none".to_string(),
            filter: "none".to_string(),
            compression: "none".to_string(),
            params: BTreeMap::new(),
            masks: None,
        };
        let data = vec![0u8; 4]; // 1 float32
        let meta = GlobalMetadata::default();
        let options = EncodeOptions {
            hashing: false,
            ..Default::default()
        };
        let msg = encode(&meta, &[(&desc, data.as_slice())], &options).unwrap();
        let (decoded, _) = decode(&msg, &DecodeOptions::default()).unwrap();

        let reserved = decoded.base[0]
            .get("_reserved_")
            .expect("_reserved_ missing");
        if let ciborium::Value::Map(pairs) = reserved {
            let tensor_entry = pairs
                .iter()
                .find(|(k, _)| *k == ciborium::Value::Text("tensor".to_string()));
            if let Some((_, ciborium::Value::Map(tensor_pairs))) = tensor_entry {
                // ndim should be 0
                let ndim = tensor_pairs
                    .iter()
                    .find(|(k, _)| *k == ciborium::Value::Text("ndim".to_string()));
                assert!(
                    matches!(ndim, Some((_, ciborium::Value::Integer(i))) if i128::from(*i) == 0),
                    "ndim should be 0 for scalar"
                );
                // shape should be empty array
                let shape = tensor_pairs
                    .iter()
                    .find(|(k, _)| *k == ciborium::Value::Text("shape".to_string()));
                assert!(
                    matches!(shape, Some((_, ciborium::Value::Array(a))) if a.is_empty()),
                    "shape should be [] for scalar"
                );
            } else {
                panic!("tensor missing or not a map");
            }
        } else {
            panic!("_reserved_ is not a map");
        }
    }

    // ── Category 3: _extra_ edge cases ───────────────────────────────────

    #[test]
    fn test_extra_with_keys_colliding_with_base_entry_keys() {
        // _extra_ has key "mars", base[0] also has key "mars" — different scopes, both survive
        let mut entry = BTreeMap::new();
        entry.insert(
            "mars".to_string(),
            ciborium::Value::Text("base-mars".to_string()),
        );
        let mut extra = BTreeMap::new();
        extra.insert(
            "mars".to_string(),
            ciborium::Value::Text("extra-mars".to_string()),
        );
        let meta = GlobalMetadata {
            base: vec![entry],
            extra,
            ..Default::default()
        };
        let desc = make_descriptor(vec![2]);
        let data = vec![0u8; 8];
        let options = EncodeOptions {
            hashing: false,
            ..Default::default()
        };
        let msg = encode(&meta, &[(&desc, data.as_slice())], &options).unwrap();
        let (decoded, _) = decode(&msg, &DecodeOptions::default()).unwrap();

        assert_eq!(
            decoded.base[0].get("mars"),
            Some(&ciborium::Value::Text("base-mars".to_string()))
        );
        assert_eq!(
            decoded.extra.get("mars"),
            Some(&ciborium::Value::Text("extra-mars".to_string()))
        );
    }

    #[test]
    fn test_empty_extra_omitted_from_cbor() {
        let meta = GlobalMetadata {
            extra: BTreeMap::new(),
            ..Default::default()
        };
        let desc = make_descriptor(vec![2]);
        let data = vec![0u8; 8];
        let options = EncodeOptions {
            hashing: false,
            ..Default::default()
        };
        let msg = encode(&meta, &[(&desc, data.as_slice())], &options).unwrap();
        let (decoded, _) = decode(&msg, &DecodeOptions::default()).unwrap();
        assert!(decoded.extra.is_empty());
    }

    #[test]
    fn test_extra_with_nested_maps_round_trips() {
        let nested = ciborium::Value::Map(vec![
            (
                ciborium::Value::Text("key1".to_string()),
                ciborium::Value::Integer(42.into()),
            ),
            (
                ciborium::Value::Text("key2".to_string()),
                ciborium::Value::Map(vec![(
                    ciborium::Value::Text("deep".to_string()),
                    ciborium::Value::Bool(true),
                )]),
            ),
        ]);
        let mut extra = BTreeMap::new();
        extra.insert("nested".to_string(), nested.clone());
        let meta = GlobalMetadata {
            extra,
            ..Default::default()
        };
        let desc = make_descriptor(vec![2]);
        let data = vec![0u8; 8];
        let options = EncodeOptions {
            hashing: false,
            ..Default::default()
        };
        let msg = encode(&meta, &[(&desc, data.as_slice())], &options).unwrap();
        let (decoded, _) = decode(&msg, &DecodeOptions::default()).unwrap();
        // Nested maps should round-trip
        assert!(decoded.extra.contains_key("nested"));
    }

    // ── Category 4: Serde deserialization ────────────────────────────────

    #[test]
    fn test_legacy_top_level_keys_routed_to_extra() {
        // Simulate a legacy v2-style message carrying `common` / `payload`
        // and a stray `version` top-level key.  Under the free-form rule
        // (see `plans/WIRE_FORMAT.md` §6.1), these unknown keys must flow
        // into `_extra_` rather than being silently dropped — the wire
        // version lives exclusively in the preamble (see [`crate::wire`]).
        use ciborium::Value;
        let cbor = Value::Map(vec![
            (Value::Text("common".to_string()), Value::Map(vec![])),
            (Value::Text("payload".to_string()), Value::Array(vec![])),
            (Value::Text("version".to_string()), Value::Integer(3.into())),
        ]);
        let mut bytes = Vec::new();
        ciborium::into_writer(&cbor, &mut bytes).unwrap();

        let decoded: GlobalMetadata = crate::metadata::cbor_to_global_metadata(&bytes).unwrap();
        assert!(decoded.base.is_empty());
        assert!(decoded.reserved.is_empty());
        assert!(decoded.extra.contains_key("common"));
        assert!(decoded.extra.contains_key("payload"));
        assert_eq!(
            decoded.extra.get("version"),
            Some(&Value::Integer(3.into()))
        );
    }

    #[test]
    fn test_old_reserved_key_name_routed_to_extra() {
        // "reserved" (unescaped, old v1 name) is NOT the library-managed
        // namespace — only the exact key `_reserved_` is.  Under the
        // free-form rule, `reserved` is just another top-level key and
        // flows into `_extra_` on decode.
        use ciborium::Value;
        let cbor = Value::Map(vec![(
            Value::Text("reserved".to_string()),
            Value::Map(vec![(
                Value::Text("rogue".to_string()),
                Value::Text("value".to_string()),
            )]),
        )]);
        let mut bytes = Vec::new();
        ciborium::into_writer(&cbor, &mut bytes).unwrap();

        let decoded: GlobalMetadata = crate::metadata::cbor_to_global_metadata(&bytes).unwrap();
        assert!(
            decoded.reserved.is_empty(),
            "legacy 'reserved' must NOT bleed into library-managed `_reserved_`"
        );
        assert!(
            decoded.extra.contains_key("reserved"),
            "legacy 'reserved' key must land in `_extra_`"
        );
    }

    // ── Category 4b: validate_no_client_reserved — multi-entry base ────

    #[test]
    fn test_reserved_rejected_in_second_base_entry_only() {
        // base[0] is clean, base[1] has _reserved_ → should fail, mentioning base[1]
        let mut entry0 = BTreeMap::new();
        entry0.insert("clean".to_string(), ciborium::Value::Text("ok".to_string()));
        let mut entry1 = BTreeMap::new();
        entry1.insert("_reserved_".to_string(), ciborium::Value::Map(vec![]));
        let meta = GlobalMetadata {
            base: vec![entry0, entry1],
            ..Default::default()
        };
        let desc = make_descriptor(vec![2]);
        let data = vec![0u8; 8];
        let result = encode(
            &meta,
            &[(&desc, data.as_slice()), (&desc, data.as_slice())],
            &EncodeOptions::default(),
        );
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("base[1]"),
            "error should mention base[1]: {err}"
        );
    }

    #[test]
    fn test_reserved_accepted_when_all_base_entries_clean() {
        // Multiple base entries, none have _reserved_ → should succeed
        let mut e0 = BTreeMap::new();
        e0.insert(
            "key0".to_string(),
            ciborium::Value::Text("val0".to_string()),
        );
        let mut e1 = BTreeMap::new();
        e1.insert(
            "key1".to_string(),
            ciborium::Value::Text("val1".to_string()),
        );
        let meta = GlobalMetadata {
            base: vec![e0, e1],
            ..Default::default()
        };
        let desc = make_descriptor(vec![2]);
        let data = vec![0u8; 8];
        let options = EncodeOptions {
            hashing: false,
            ..Default::default()
        };
        let msg = encode(
            &meta,
            &[(&desc, data.as_slice()), (&desc, data.as_slice())],
            &options,
        )
        .unwrap();
        let (decoded, _) = decode(&msg, &DecodeOptions::default()).unwrap();
        assert_eq!(decoded.base.len(), 2);
        assert!(decoded.base[0].contains_key("key0"));
        assert!(decoded.base[1].contains_key("key1"));
    }

    // ── Category 5: populate_base_entries — all dtypes ───────────────────

    #[test]
    fn test_reserved_tensor_dtype_strings_for_all_dtypes() {
        // Verify that _reserved_.tensor.dtype string is correct for every Dtype variant
        let dtypes_and_expected = [
            (Dtype::Float16, "float16"),
            (Dtype::Bfloat16, "bfloat16"),
            (Dtype::Float32, "float32"),
            (Dtype::Float64, "float64"),
            (Dtype::Complex64, "complex64"),
            (Dtype::Complex128, "complex128"),
            (Dtype::Int8, "int8"),
            (Dtype::Int16, "int16"),
            (Dtype::Int32, "int32"),
            (Dtype::Int64, "int64"),
            (Dtype::Uint8, "uint8"),
            (Dtype::Uint16, "uint16"),
            (Dtype::Uint32, "uint32"),
            (Dtype::Uint64, "uint64"),
        ];

        for (dtype, expected_str) in dtypes_and_expected {
            let byte_width = dtype.byte_width();
            let num_elements: u64 = 4;
            let data_len = num_elements as usize * byte_width;

            let desc = DataObjectDescriptor {
                obj_type: "ntensor".to_string(),
                ndim: 1,
                shape: vec![num_elements],
                strides: vec![1],
                dtype,
                byte_order: ByteOrder::native(),
                encoding: "none".to_string(),
                filter: "none".to_string(),
                compression: "none".to_string(),
                params: BTreeMap::new(),
                masks: None,
            };
            let data = vec![0u8; data_len];
            let meta = GlobalMetadata::default();
            let options = EncodeOptions {
                hashing: false,
                ..Default::default()
            };
            let msg = encode(&meta, &[(&desc, data.as_slice())], &options).unwrap();
            let (decoded, _) = decode(&msg, &DecodeOptions::default()).unwrap();

            let reserved = decoded.base[0]
                .get("_reserved_")
                .unwrap_or_else(|| panic!("_reserved_ missing for dtype {dtype}"));
            if let ciborium::Value::Map(pairs) = reserved {
                let tensor_entry = pairs
                    .iter()
                    .find(|(k, _)| *k == ciborium::Value::Text("tensor".to_string()));
                if let Some((_, ciborium::Value::Map(tensor_pairs))) = tensor_entry {
                    let dtype_val = tensor_pairs
                        .iter()
                        .find(|(k, _)| *k == ciborium::Value::Text("dtype".to_string()));
                    assert!(
                        matches!(
                            dtype_val,
                            Some((_, ciborium::Value::Text(s))) if s == expected_str
                        ),
                        "dtype for {dtype} should be '{expected_str}', got: {dtype_val:?}"
                    );
                } else {
                    panic!("tensor missing or not a map for dtype {dtype}");
                }
            } else {
                panic!("_reserved_ is not a map for dtype {dtype}");
            }
        }
    }

    // ── Category 6: GlobalMetadata serde with all fields ─────────────────

    #[test]
    fn test_global_metadata_serde_all_fields_populated() {
        // base + reserved + extra all populated — verify CBOR round-trip
        use ciborium::Value;

        let mut base_entry = BTreeMap::new();
        base_entry.insert("key".to_string(), Value::Text("base_val".to_string()));
        let mut reserved = BTreeMap::new();
        reserved.insert("encoder".to_string(), Value::Text("test".to_string()));
        let mut extra = BTreeMap::new();
        extra.insert("custom".to_string(), Value::Integer(42.into()));

        let meta = GlobalMetadata {
            base: vec![base_entry],
            reserved,
            extra,
        };

        // Serialize to CBOR and back
        let cbor_bytes = crate::metadata::global_metadata_to_cbor(&meta).unwrap();
        let decoded: GlobalMetadata =
            crate::metadata::cbor_to_global_metadata(&cbor_bytes).unwrap();
        assert_eq!(decoded.base.len(), 1);
        assert_eq!(
            decoded.base[0].get("key"),
            Some(&Value::Text("base_val".to_string()))
        );
        assert!(decoded.reserved.contains_key("encoder"));
        assert_eq!(
            decoded.extra.get("custom"),
            Some(&Value::Integer(42.into()))
        );
    }

    // ── Category 7: populate_reserved_provenance ─────────────────────────

    #[test]
    fn test_provenance_fields_present_after_encode() {
        let meta = GlobalMetadata::default();
        let desc = make_descriptor(vec![2]);
        let data = vec![0u8; 8];
        let options = EncodeOptions {
            hashing: false,
            ..Default::default()
        };
        let msg = encode(&meta, &[(&desc, data.as_slice())], &options).unwrap();
        let (decoded, _) = decode(&msg, &DecodeOptions::default()).unwrap();

        // Message-level reserved should have encoder, time, uuid
        assert!(decoded.reserved.contains_key("encoder"));
        assert!(decoded.reserved.contains_key("time"));
        assert!(decoded.reserved.contains_key("uuid"));

        // encoder should contain name and version
        if let ciborium::Value::Map(pairs) = decoded.reserved.get("encoder").unwrap() {
            let has_name = pairs
                .iter()
                .any(|(k, _)| *k == ciborium::Value::Text("name".to_string()));
            let has_version = pairs
                .iter()
                .any(|(k, _)| *k == ciborium::Value::Text("version".to_string()));
            assert!(has_name, "encoder map should have 'name' key");
            assert!(has_version, "encoder map should have 'version' key");
        } else {
            panic!("encoder should be a map");
        }

        // uuid should be a valid UUID string (36 chars with hyphens)
        if let ciborium::Value::Text(uuid_str) = decoded.reserved.get("uuid").unwrap() {
            assert_eq!(uuid_str.len(), 36, "UUID should be 36 chars: {uuid_str}");
            assert_eq!(
                uuid_str.chars().filter(|c| *c == '-').count(),
                4,
                "UUID should have 4 hyphens: {uuid_str}"
            );
        } else {
            panic!("uuid should be a text");
        }

        // time should be an ISO 8601 timestamp ending with Z
        if let ciborium::Value::Text(time_str) = decoded.reserved.get("time").unwrap() {
            assert!(
                time_str.ends_with('Z'),
                "time should end with Z: {time_str}"
            );
            assert!(
                time_str.contains('T'),
                "time should contain T separator: {time_str}"
            );
        } else {
            panic!("time should be a text");
        }
    }

    #[test]
    fn test_both_reserved_and_reserved_underscore_only_new_captured() {
        // Both "reserved" and "_reserved_" present — only "_reserved_" should be captured.
        use ciborium::Value;
        let cbor = Value::Map(vec![
            (
                Value::Text("_reserved_".to_string()),
                Value::Map(vec![(
                    Value::Text("encoder".to_string()),
                    Value::Text("tensogram".to_string()),
                )]),
            ),
            (
                Value::Text("reserved".to_string()),
                Value::Map(vec![(
                    Value::Text("old".to_string()),
                    Value::Text("ignored".to_string()),
                )]),
            ),
            (Value::Text("version".to_string()), Value::Integer(3.into())),
        ]);
        let mut bytes = Vec::new();
        ciborium::into_writer(&cbor, &mut bytes).unwrap();

        let decoded: GlobalMetadata = crate::metadata::cbor_to_global_metadata(&bytes).unwrap();
        assert!(decoded.reserved.contains_key("encoder"));
        assert!(!decoded.reserved.contains_key("old"));
    }

    // ── Category 8: encode_pre_encoded smoke tests ───────────────────────

    /// Roundtrip: encode raw bytes via encode(), then re-encode the exact same
    /// payload bytes via encode_pre_encoded(). Both decoded payloads must be
    /// byte-identical. We compare payload bytes, NOT raw wire messages (provenance
    /// UUIDs make raw message equality impossible).
    #[test]
    fn test_encode_pre_encoded_roundtrip_simple_packing() {
        // Use encoding="none" (raw float32) for maximum portability — no feature flags needed.
        let desc = make_descriptor(vec![4]);
        let raw_data: Vec<u8> = vec![0u8; 4 * 4]; // 4 float32 values, all-zero

        let meta = GlobalMetadata::default();
        let options = EncodeOptions::default();

        // Step 1: encode normally
        let msg1 = encode(&meta, &[(&desc, raw_data.as_slice())], &options).unwrap();

        // Step 2: decode to get the encoded payload bytes + descriptor
        let (_, objects1) = decode(&msg1, &DecodeOptions::default()).unwrap();
        let (decoded_desc1, decoded_payload1) = &objects1[0];

        // Step 3: re-encode the same bytes via encode_pre_encoded
        let msg2 = encode_pre_encoded(
            &meta,
            &[(&decoded_desc1.clone(), decoded_payload1.as_slice())],
            &options,
        )
        .unwrap();

        // Step 4: decode the second message
        let (_, objects2) = decode(&msg2, &DecodeOptions::default()).unwrap();
        let (_, decoded_payload2) = &objects2[0];

        // Payloads must be identical — same bytes, same encoding
        // (raw wire messages differ due to non-deterministic provenance UUIDs)
        assert_eq!(
            decoded_payload1, decoded_payload2,
            "decoded payloads should be equal after encode/re-encode roundtrip"
        );
    }

    // (Wave 2.4 removed the dead `EncodeOptions.emit_preceders` field.
    // Per-object preceder metadata in streaming mode flows through
    // `StreamingEncoder::write_preceder()` instead.)

    /// `encode_pre_encoded` populates each data-object frame's
    /// inline hash slot with the xxh3-64 of the frame body when
    /// `EncodeOptions.hash_algorithm` is `Some(Xxh3)` — same
    /// contract as `encode`.  v3 equivalent of the pre-v3
    /// "library overwrites caller-supplied descriptor hash" test
    /// (caller-supplied hashes are structurally impossible in v3
    /// because `DataObjectDescriptor.hash` is gone).
    #[test]
    fn test_encode_pre_encoded_populates_inline_hash_slot() {
        use crate::framing::{decode_message, scan};
        use crate::hash::verify_frame_hash;
        use crate::wire::{FrameHeader, MessageFlags, Preamble};

        let desc = make_descriptor(vec![2]);
        let data = vec![0xABu8; 8];
        let meta = GlobalMetadata::default();
        let options = EncodeOptions::default();

        let msg = encode_pre_encoded(&meta, &[(&desc, data.as_slice())], &options).unwrap();

        // Preamble HASHES_PRESENT must be set.
        let preamble = Preamble::read_from(&msg).unwrap();
        assert!(preamble.flags.has(MessageFlags::HASHES_PRESENT));

        // Every data-object frame's inline slot verifies.
        let messages = scan(&msg);
        assert_eq!(messages.len(), 1);
        let (offset, len) = messages[0];
        let only_msg = &msg[offset..offset + len];
        let decoded = decode_message(only_msg).unwrap();
        for (_, _, _, frame_offset) in &decoded.objects {
            let frame = &only_msg[*frame_offset..];
            let fh = FrameHeader::read_from(frame).unwrap();
            let frame_bytes = &frame[..fh.total_length as usize];
            verify_frame_hash(frame_bytes, fh.frame_type, None)
                .expect("inline hash slot must verify against body");
        }
    }

    #[test]
    fn test_validate_szip_block_offsets_happy_path() {
        let mut params = BTreeMap::new();
        params.insert(
            "szip_block_offsets".to_string(),
            ciborium::Value::Array(vec![0u64, 100, 200].into_iter().map(|n| n.into()).collect()),
        );

        assert!(validate_szip_block_offsets(&params, 100).is_ok());
    }

    #[test]
    fn test_validate_szip_block_offsets_missing_key() {
        let params = BTreeMap::new();

        let err = validate_szip_block_offsets(&params, 100)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("missing") && err.contains("szip_block_offsets"),
            "error: {err}"
        );
    }

    #[test]
    fn test_validate_szip_block_offsets_not_array() {
        let mut params = BTreeMap::new();
        params.insert(
            "szip_block_offsets".to_string(),
            ciborium::Value::Integer(0.into()),
        );

        let err = validate_szip_block_offsets(&params, 100)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("array") && err.contains("szip_block_offsets"),
            "error: {err}"
        );
    }

    #[test]
    fn test_validate_szip_block_offsets_non_integer_element() {
        let mut params = BTreeMap::new();
        params.insert(
            "szip_block_offsets".to_string(),
            ciborium::Value::Array(vec![
                ciborium::Value::Integer(0.into()),
                ciborium::Value::Text("x".to_string()),
            ]),
        );

        let err = validate_szip_block_offsets(&params, 100)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("integer") && err.contains("szip_block_offsets"),
            "error: {err}"
        );
    }

    #[test]
    fn test_validate_szip_block_offsets_nonzero_first() {
        let mut params = BTreeMap::new();
        params.insert(
            "szip_block_offsets".to_string(),
            ciborium::Value::Array(vec![5u64, 100, 200].into_iter().map(|n| n.into()).collect()),
        );

        let err = validate_szip_block_offsets(&params, 100)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("must be 0") && err.contains("got 5"),
            "error: {err}"
        );
    }

    #[test]
    fn test_validate_szip_block_offsets_non_monotonic() {
        let mut params = BTreeMap::new();
        params.insert(
            "szip_block_offsets".to_string(),
            ciborium::Value::Array(vec![0u64, 100, 50].into_iter().map(|n| n.into()).collect()),
        );

        let err = validate_szip_block_offsets(&params, 100)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("increasing") || err.contains("monotonic"),
            "error: {err}"
        );
    }

    #[test]
    fn test_validate_szip_block_offsets_offset_beyond_bound() {
        let mut params = BTreeMap::new();
        params.insert(
            "szip_block_offsets".to_string(),
            ciborium::Value::Array(vec![0u64, 100, 801].into_iter().map(|n| n.into()).collect()),
        );

        let err = validate_szip_block_offsets(&params, 100)
            .unwrap_err()
            .to_string();
        assert!(err.contains("800") && err.contains("801"), "error: {err}");
    }

    /// `usize` counts the bits of at most 512 MiB on 32-bit targets, so the
    /// bit bound of a payload is not one.
    #[test]
    fn test_validate_szip_block_offsets_of_more_bits_than_usize_holds() {
        let mut params = BTreeMap::new();
        params.insert(
            "szip_block_offsets".to_string(),
            ciborium::Value::Array(vec![0u64, 100].into_iter().map(|n| n.into()).collect()),
        );

        assert!(validate_szip_block_offsets(&params, usize::MAX).is_ok());
    }

    #[test]
    fn test_validate_no_szip_offsets_for_non_szip_rejects() {
        let mut params = BTreeMap::new();
        params.insert(
            "szip_block_offsets".to_string(),
            ciborium::Value::Array(vec![0u64, 1].into_iter().map(|n| n.into()).collect()),
        );
        let desc = DataObjectDescriptor {
            obj_type: "ntensor".to_string(),
            ndim: 1,
            shape: vec![2],
            strides: vec![1],
            dtype: Dtype::Float32,
            byte_order: ByteOrder::native(),
            encoding: "none".to_string(),
            filter: "none".to_string(),
            compression: "zstd".to_string(),
            params,
            masks: None,
        };

        let err = validate_no_szip_offsets_for_non_szip(&desc)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("szip_block_offsets") && err.contains("zstd"),
            "error: {err}"
        );
    }

    #[test]
    fn test_validate_no_szip_offsets_for_non_szip_allows_szip() {
        let mut params = BTreeMap::new();
        params.insert(
            "szip_block_offsets".to_string(),
            ciborium::Value::Array(vec![0u64, 1].into_iter().map(|n| n.into()).collect()),
        );
        let desc = DataObjectDescriptor {
            obj_type: "ntensor".to_string(),
            ndim: 1,
            shape: vec![2],
            strides: vec![1],
            dtype: Dtype::Float32,
            byte_order: ByteOrder::native(),
            encoding: "none".to_string(),
            filter: "none".to_string(),
            compression: "szip".to_string(),
            params,
            masks: None,
        };

        assert!(validate_no_szip_offsets_for_non_szip(&desc).is_ok());
    }

    // ── AggregateHashPolicy resolver tests ──────────────────────────

    #[test]
    fn aggregate_hash_policy_default_is_auto() {
        assert_eq!(AggregateHashPolicy::default(), AggregateHashPolicy::Auto);
    }

    #[test]
    fn aggregate_hash_policy_buffered_resolves_auto_to_header() {
        assert_eq!(
            AggregateHashPolicy::Auto.resolved_buffered(),
            AggregateHashPolicy::Header
        );
        // Other variants pass through unchanged.
        assert_eq!(
            AggregateHashPolicy::None.resolved_buffered(),
            AggregateHashPolicy::None
        );
        assert_eq!(
            AggregateHashPolicy::Footer.resolved_buffered(),
            AggregateHashPolicy::Footer
        );
        assert_eq!(
            AggregateHashPolicy::Both.resolved_buffered(),
            AggregateHashPolicy::Both
        );
    }

    #[test]
    fn aggregate_hash_policy_streaming_rejects_header() {
        let err = AggregateHashPolicy::Header
            .resolved_streaming()
            .unwrap_err();
        assert!(matches!(err, TensogramError::Encoding(_)));
    }

    #[test]
    fn aggregate_hash_policy_streaming_rejects_both() {
        let err = AggregateHashPolicy::Both.resolved_streaming().unwrap_err();
        assert!(matches!(err, TensogramError::Encoding(_)));
    }

    #[test]
    fn aggregate_hash_policy_streaming_resolves_auto_to_footer() {
        assert_eq!(
            AggregateHashPolicy::Auto.resolved_streaming().unwrap(),
            AggregateHashPolicy::Footer
        );
    }

    #[test]
    fn aggregate_hash_policy_streaming_accepts_explicit_footer_and_none() {
        assert_eq!(
            AggregateHashPolicy::Footer.resolved_streaming().unwrap(),
            AggregateHashPolicy::Footer
        );
        assert_eq!(
            AggregateHashPolicy::None.resolved_streaming().unwrap(),
            AggregateHashPolicy::None
        );
    }

    #[test]
    fn aggregate_hash_policy_emits_flags() {
        // emits_header / emits_footer reflect what the resolver produced.
        assert!(AggregateHashPolicy::Header.emits_header());
        assert!(!AggregateHashPolicy::Header.emits_footer());
        assert!(!AggregateHashPolicy::Footer.emits_header());
        assert!(AggregateHashPolicy::Footer.emits_footer());
        assert!(AggregateHashPolicy::Both.emits_header());
        assert!(AggregateHashPolicy::Both.emits_footer());
        assert!(!AggregateHashPolicy::None.emits_header());
        assert!(!AggregateHashPolicy::None.emits_footer());
    }

    // ── Strict optional-param accessor tests (Wave 1.7) ───────────────

    #[test]
    fn get_i64_param_or_default_returns_default_on_absent() {
        let params = BTreeMap::new();
        assert_eq!(
            get_i64_param_or_default(&params, "zstd_level", 3).unwrap(),
            3
        );
    }

    #[test]
    fn get_i64_param_or_default_returns_present_value() {
        let mut params = BTreeMap::new();
        params.insert(
            "zstd_level".to_string(),
            ciborium::Value::Integer(7i64.into()),
        );
        assert_eq!(
            get_i64_param_or_default(&params, "zstd_level", 3).unwrap(),
            7
        );
    }

    #[test]
    fn get_i64_param_or_default_rejects_wrong_type() {
        // Strict-input contract: a present-but-non-integer value is
        // rejected, NOT silently replaced by the default.  This is
        // the bug class the helper exists to prevent: a typo such
        // as `zstd_level: "high"` previously fell back to the default
        // level.
        let mut params = BTreeMap::new();
        params.insert(
            "zstd_level".to_string(),
            ciborium::Value::Text("high".to_string()),
        );
        let err = get_i64_param_or_default(&params, "zstd_level", 3).unwrap_err();
        match err {
            TensogramError::Metadata(msg) => {
                assert!(msg.contains("expected integer"), "msg: {msg}");
                assert!(msg.contains("zstd_level"), "msg: {msg}");
                assert!(msg.contains("default"), "msg: {msg}");
            }
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    #[test]
    fn get_text_param_or_default_returns_default_on_absent() {
        let params = BTreeMap::new();
        assert_eq!(
            get_text_param_or_default(&params, "blosc2_codec", "lz4").unwrap(),
            "lz4"
        );
    }

    #[test]
    fn get_text_param_or_default_returns_present_value() {
        let mut params = BTreeMap::new();
        params.insert(
            "blosc2_codec".to_string(),
            ciborium::Value::Text("zstd".to_string()),
        );
        assert_eq!(
            get_text_param_or_default(&params, "blosc2_codec", "lz4").unwrap(),
            "zstd"
        );
    }

    #[test]
    fn get_text_param_or_default_rejects_wrong_type() {
        let mut params = BTreeMap::new();
        params.insert(
            "blosc2_codec".to_string(),
            ciborium::Value::Integer(5i64.into()),
        );
        let err = get_text_param_or_default(&params, "blosc2_codec", "lz4").unwrap_err();
        match err {
            TensogramError::Metadata(msg) => {
                assert!(msg.contains("expected text"), "msg: {msg}");
                assert!(msg.contains("blosc2_codec"), "msg: {msg}");
            }
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    // ── Mask params strict validation (Wave 1.14) ────────────────────

    fn make_mask_desc(method: &str, params: BTreeMap<String, ciborium::Value>) -> MaskDescriptor {
        MaskDescriptor {
            method: method.to_string(),
            offset: 0,
            length: 1,
            params,
        }
    }

    #[test]
    fn validate_mask_params_accepts_empty_for_paramless_methods() {
        for m in ["none", "rle", "roaring", "lz4"] {
            let masks = MasksMetadata {
                nan: Some(make_mask_desc(m, BTreeMap::new())),
                ..Default::default()
            };
            assert!(
                validate_mask_params(&masks).is_ok(),
                "method {m} must accept empty params"
            );
        }
    }

    #[test]
    fn validate_mask_params_accepts_zstd_level() {
        let mut params = BTreeMap::new();
        params.insert("level".to_string(), ciborium::Value::Integer(3i64.into()));
        let masks = MasksMetadata {
            nan: Some(make_mask_desc("zstd", params)),
            ..Default::default()
        };
        assert!(validate_mask_params(&masks).is_ok());
    }

    #[test]
    fn validate_mask_params_rejects_unknown_method() {
        let masks = MasksMetadata {
            nan: Some(make_mask_desc("snappy", BTreeMap::new())),
            ..Default::default()
        };
        let err = validate_mask_params(&masks).unwrap_err();
        match err {
            TensogramError::Metadata(msg) => {
                assert!(msg.contains("unknown method"), "msg: {msg}");
                assert!(msg.contains("snappy"), "msg: {msg}");
                assert!(msg.contains("expected one of"), "msg: {msg}");
            }
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    #[test]
    fn validate_mask_params_rejects_unknown_param_for_paramless_method() {
        // RLE has no params; a `level` here is a stale leftover from
        // a different codec choice, almost certainly user error.
        let mut params = BTreeMap::new();
        params.insert("level".to_string(), ciborium::Value::Integer(5i64.into()));
        let masks = MasksMetadata {
            pos_inf: Some(make_mask_desc("rle", params)),
            ..Default::default()
        };
        let err = validate_mask_params(&masks).unwrap_err();
        match err {
            TensogramError::Metadata(msg) => {
                assert!(msg.contains("unknown param"), "msg: {msg}");
                assert!(msg.contains("level"), "msg: {msg}");
                assert!(msg.contains("rle"), "msg: {msg}");
                assert!(msg.contains("inf+"), "kind tag missing: {msg}");
            }
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    // ── Strict integer→float bound (Wave 1.6) ────────────────────────

    #[test]
    fn get_f64_param_accepts_integer_within_exact_range() {
        let mut params = BTreeMap::new();
        // 2^53 is the boundary — must succeed (exact f64).
        params.insert(
            "tol".to_string(),
            ciborium::Value::Integer((1i64 << 53).into()),
        );
        assert_eq!(get_f64_param(&params, "tol").unwrap(), (1u64 << 53) as f64);
    }

    #[test]
    fn get_f64_param_rejects_integer_beyond_exact_range() {
        // 2^53 + 1 cannot be represented exactly in f64; reject.
        let mut params = BTreeMap::new();
        let too_big = i64::from((1u32 << 30) - 1) << 24; // safely beyond 2^53
        params.insert("tol".to_string(), ciborium::Value::Integer(too_big.into()));
        let err = get_f64_param(&params, "tol").unwrap_err();
        match err {
            TensogramError::Metadata(msg) => {
                assert!(msg.contains("exact-representable"), "msg: {msg}");
                assert!(msg.contains("tol"), "msg: {msg}");
            }
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    #[test]
    fn get_f64_param_accepts_negative_integer_within_range() {
        let mut params = BTreeMap::new();
        params.insert(
            "tol".to_string(),
            ciborium::Value::Integer((-(1i64 << 53)).into()),
        );
        assert_eq!(
            get_f64_param(&params, "tol").unwrap(),
            -((1u64 << 53) as f64)
        );
    }

    #[test]
    fn get_f64_param_rejects_large_negative_integer() {
        let mut params = BTreeMap::new();
        let too_neg = -(i64::from((1u32 << 30) - 1) << 24);
        params.insert("tol".to_string(), ciborium::Value::Integer(too_neg.into()));
        let err = get_f64_param(&params, "tol").unwrap_err();
        assert!(matches!(err, TensogramError::Metadata(_)));
    }

    #[test]
    fn validate_mask_params_rejects_typo_param() {
        // A typo on a known method (`levle` instead of `level` for
        // zstd) is rejected.
        let mut params = BTreeMap::new();
        params.insert("levle".to_string(), ciborium::Value::Integer(3i64.into()));
        let masks = MasksMetadata {
            neg_inf: Some(make_mask_desc("zstd", params)),
            ..Default::default()
        };
        let err = validate_mask_params(&masks).unwrap_err();
        match err {
            TensogramError::Metadata(msg) => {
                assert!(msg.contains("unknown param"), "msg: {msg}");
                assert!(msg.contains("levle"), "msg: {msg}");
                assert!(msg.contains("zstd"), "msg: {msg}");
            }
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    // ── validate_object: bitmask data-length mismatch ─────────────────

    #[test]
    fn validate_object_bitmask_data_len_mismatch_rejected() {
        // Bitmask dtype: expected bytes = ceil(product / 8).  shape [20]
        // => ceil(20/8) = 3 bytes.  Supplying 2 bytes must error.
        let desc = DataObjectDescriptor {
            obj_type: "ntensor".to_string(),
            ndim: 1,
            shape: vec![20],
            strides: vec![1],
            dtype: Dtype::Bitmask,
            byte_order: ByteOrder::native(),
            encoding: "none".to_string(),
            filter: "none".to_string(),
            compression: "none".to_string(),
            params: BTreeMap::new(),
            masks: None,
        };
        let err = validate_object(&desc, 2).unwrap_err();
        match err {
            TensogramError::Metadata(msg) => {
                assert!(msg.contains("bitmask"), "msg: {msg}");
                assert!(msg.contains('3'), "expected ceil(20/8)=3: {msg}");
            }
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    #[test]
    fn validate_object_bitmask_data_len_match_ok() {
        let desc = DataObjectDescriptor {
            obj_type: "ntensor".to_string(),
            ndim: 1,
            shape: vec![20],
            strides: vec![1],
            dtype: Dtype::Bitmask,
            byte_order: ByteOrder::native(),
            encoding: "none".to_string(),
            filter: "none".to_string(),
            compression: "none".to_string(),
            params: BTreeMap::new(),
            masks: None,
        };
        assert!(validate_object(&desc, 3).is_ok());
    }

    // ── validate_object: routes through validate_mask_params ─────────────

    #[test]
    fn validate_object_rejects_invalid_mask_descriptor() {
        // A `masks` block with an unknown method must be rejected by
        // validate_object via validate_mask_params.
        let masks = MasksMetadata {
            nan: Some(make_mask_desc("bogus", BTreeMap::new())),
            ..Default::default()
        };
        let desc = DataObjectDescriptor {
            obj_type: "ntensor".to_string(),
            ndim: 1,
            shape: vec![2],
            strides: vec![1],
            dtype: Dtype::Float32,
            byte_order: ByteOrder::native(),
            encoding: "none".to_string(),
            filter: "none".to_string(),
            compression: "none".to_string(),
            params: BTreeMap::new(),
            masks: Some(masks),
        };
        let err = validate_object(&desc, 8).unwrap_err();
        match err {
            TensogramError::Metadata(msg) => {
                assert!(msg.contains("unknown method"), "msg: {msg}");
            }
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    // ── resolve_encoding error paths ─────────────────────────────────

    fn float64_desc(
        encoding: &str,
        params: BTreeMap<String, ciborium::Value>,
    ) -> DataObjectDescriptor {
        DataObjectDescriptor {
            obj_type: "ntensor".to_string(),
            ndim: 1,
            shape: vec![1],
            strides: vec![1],
            dtype: Dtype::Float64,
            byte_order: ByteOrder::native(),
            encoding: encoding.to_string(),
            filter: "none".to_string(),
            compression: "none".to_string(),
            params,
            masks: None,
        }
    }

    #[test]
    fn resolve_encoding_simple_packing_rejects_non_float() {
        // simple_packing takes float32 and float64; int32 must error.
        let mut desc = float64_desc("simple_packing", BTreeMap::new());
        desc.dtype = Dtype::Int32;
        let err = resolve_encoding(&desc, Dtype::Int32).unwrap_err();
        match err {
            TensogramError::Encoding(msg) => {
                assert!(msg.contains("simple_packing"), "msg: {msg}");
                assert!(msg.contains("float32"), "msg: {msg}");
                assert!(msg.contains("float64"), "msg: {msg}");
                assert!(msg.contains("int32"), "msg: {msg}");
            }
            other => panic!("expected Encoding error, got: {other:?}"),
        }
    }

    #[test]
    fn resolve_encoding_rejects_unknown_encoding() {
        let desc = float64_desc("totally_unknown", BTreeMap::new());
        let err = resolve_encoding(&desc, Dtype::Float64).unwrap_err();
        match err {
            TensogramError::Encoding(msg) => {
                assert!(msg.contains("unknown encoding"), "msg: {msg}");
                assert!(msg.contains("totally_unknown"), "msg: {msg}");
            }
            other => panic!("expected Encoding error, got: {other:?}"),
        }
    }

    // ── resolve_filter error paths ───────────────────────────────────

    #[test]
    fn resolve_filter_rejects_unknown_filter() {
        let mut desc = float64_desc("none", BTreeMap::new());
        desc.filter = "rot13".to_string();
        let err = resolve_filter(&desc).unwrap_err();
        match err {
            TensogramError::Encoding(msg) => {
                assert!(msg.contains("unknown filter"), "msg: {msg}");
                assert!(msg.contains("rot13"), "msg: {msg}");
            }
            other => panic!("expected Encoding error, got: {other:?}"),
        }
    }

    #[test]
    fn resolve_filter_shuffle_missing_element_size_rejected() {
        // shuffle requires shuffle_element_size; absence errors.
        let mut desc = float64_desc("none", BTreeMap::new());
        desc.filter = "shuffle".to_string();
        let err = resolve_filter(&desc).unwrap_err();
        assert!(matches!(err, TensogramError::Metadata(_)));
    }

    #[test]
    fn resolve_filter_shuffle_happy_path() {
        let mut params = BTreeMap::new();
        params.insert(
            "shuffle_element_size".to_string(),
            ciborium::Value::Integer(4i64.into()),
        );
        let mut desc = float64_desc("none", params);
        desc.filter = "shuffle".to_string();
        let f = resolve_filter(&desc).unwrap();
        assert!(matches!(f, FilterType::Shuffle { element_size: 4 }));
    }

    // ── resolve_compression error paths ──────────────────────────────

    #[test]
    fn resolve_compression_rejects_unknown_compression() {
        let mut desc = float64_desc("none", BTreeMap::new());
        desc.compression = "magic".to_string();
        let enc = EncodingType::None;
        let filt = FilterType::None;
        let err = resolve_compression(&desc, Dtype::Float64, &enc, &filt).unwrap_err();
        match err {
            TensogramError::Encoding(msg) => {
                assert!(msg.contains("unknown compression"), "msg: {msg}");
                assert!(msg.contains("magic"), "msg: {msg}");
            }
            other => panic!("expected Encoding error, got: {other:?}"),
        }
    }

    #[test]
    fn resolve_compression_rle_rejects_non_bitmask() {
        let mut desc = float64_desc("none", BTreeMap::new());
        desc.compression = "rle".to_string();
        let err = resolve_compression(
            &desc,
            Dtype::Float64,
            &EncodingType::None,
            &FilterType::None,
        )
        .unwrap_err();
        match err {
            TensogramError::Encoding(msg) => {
                assert!(msg.contains("rle"), "msg: {msg}");
                assert!(msg.contains("bitmask"), "msg: {msg}");
            }
            other => panic!("expected Encoding error, got: {other:?}"),
        }
    }

    #[test]
    fn resolve_compression_roaring_rejects_non_bitmask() {
        let mut desc = float64_desc("none", BTreeMap::new());
        desc.compression = "roaring".to_string();
        let err = resolve_compression(
            &desc,
            Dtype::Float64,
            &EncodingType::None,
            &FilterType::None,
        )
        .unwrap_err();
        match err {
            TensogramError::Encoding(msg) => {
                assert!(msg.contains("roaring"), "msg: {msg}");
                assert!(msg.contains("bitmask"), "msg: {msg}");
            }
            other => panic!("expected Encoding error, got: {other:?}"),
        }
    }

    #[cfg(any(feature = "szip", feature = "szip-pure"))]
    #[test]
    fn resolve_compression_szip_rsi_out_of_u32_range() {
        // szip_rsi beyond u32::MAX must error.
        let mut params = BTreeMap::new();
        params.insert(
            "szip_rsi".to_string(),
            ciborium::Value::Integer((u64::from(u32::MAX) + 1).into()),
        );
        params.insert(
            "szip_block_size".to_string(),
            ciborium::Value::Integer(32i64.into()),
        );
        params.insert(
            "szip_flags".to_string(),
            ciborium::Value::Integer(0i64.into()),
        );
        let mut desc = float64_desc("none", params);
        desc.compression = "szip".to_string();
        let err = resolve_compression(
            &desc,
            Dtype::Float64,
            &EncodingType::None,
            &FilterType::None,
        )
        .unwrap_err();
        match err {
            TensogramError::Metadata(msg) => assert!(msg.contains("szip_rsi"), "msg: {msg}"),
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    #[cfg(any(feature = "szip", feature = "szip-pure"))]
    #[test]
    fn resolve_compression_szip_block_size_out_of_u32_range() {
        let mut params = BTreeMap::new();
        params.insert(
            "szip_rsi".to_string(),
            ciborium::Value::Integer(128i64.into()),
        );
        params.insert(
            "szip_block_size".to_string(),
            ciborium::Value::Integer((u64::from(u32::MAX) + 1).into()),
        );
        params.insert(
            "szip_flags".to_string(),
            ciborium::Value::Integer(0i64.into()),
        );
        let mut desc = float64_desc("none", params);
        desc.compression = "szip".to_string();
        let err = resolve_compression(
            &desc,
            Dtype::Float64,
            &EncodingType::None,
            &FilterType::None,
        )
        .unwrap_err();
        match err {
            TensogramError::Metadata(msg) => assert!(msg.contains("szip_block_size"), "msg: {msg}"),
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    #[cfg(any(feature = "szip", feature = "szip-pure"))]
    #[test]
    fn resolve_compression_szip_flags_out_of_u32_range() {
        let mut params = BTreeMap::new();
        params.insert(
            "szip_rsi".to_string(),
            ciborium::Value::Integer(128i64.into()),
        );
        params.insert(
            "szip_block_size".to_string(),
            ciborium::Value::Integer(32i64.into()),
        );
        params.insert(
            "szip_flags".to_string(),
            ciborium::Value::Integer((u64::from(u32::MAX) + 1).into()),
        );
        let mut desc = float64_desc("none", params);
        desc.compression = "szip".to_string();
        let err = resolve_compression(
            &desc,
            Dtype::Float64,
            &EncodingType::None,
            &FilterType::None,
        )
        .unwrap_err();
        match err {
            TensogramError::Metadata(msg) => assert!(msg.contains("szip_flags"), "msg: {msg}"),
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    #[cfg(any(feature = "zstd", feature = "zstd-pure"))]
    #[test]
    fn resolve_compression_zstd_level_out_of_i32_range() {
        let mut params = BTreeMap::new();
        params.insert(
            "zstd_level".to_string(),
            ciborium::Value::Integer((i64::from(i32::MAX) + 1).into()),
        );
        let mut desc = float64_desc("none", params);
        desc.compression = "zstd".to_string();
        let err = resolve_compression(
            &desc,
            Dtype::Float64,
            &EncodingType::None,
            &FilterType::None,
        )
        .unwrap_err();
        match err {
            TensogramError::Metadata(msg) => {
                assert!(msg.contains("zstd_level"), "msg: {msg}");
                assert!(msg.contains("i32"), "msg: {msg}");
            }
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    #[cfg(feature = "blosc2")]
    #[test]
    fn resolve_compression_blosc2_clevel_out_of_i32_range() {
        let mut params = BTreeMap::new();
        params.insert(
            "blosc2_codec".to_string(),
            ciborium::Value::Text("lz4".to_string()),
        );
        params.insert(
            "blosc2_clevel".to_string(),
            ciborium::Value::Integer((i64::from(i32::MAX) + 1).into()),
        );
        let mut desc = float64_desc("none", params);
        desc.compression = "blosc2".to_string();
        let err = resolve_compression(
            &desc,
            Dtype::Float64,
            &EncodingType::None,
            &FilterType::None,
        )
        .unwrap_err();
        match err {
            TensogramError::Metadata(msg) => assert!(msg.contains("blosc2_clevel"), "msg: {msg}"),
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    #[cfg(feature = "blosc2")]
    #[test]
    fn resolve_compression_blosc2_unknown_codec_rejected() {
        let mut params = BTreeMap::new();
        params.insert(
            "blosc2_codec".to_string(),
            ciborium::Value::Text("snappy".to_string()),
        );
        let mut desc = float64_desc("none", params);
        desc.compression = "blosc2".to_string();
        let err = resolve_compression(
            &desc,
            Dtype::Float64,
            &EncodingType::None,
            &FilterType::None,
        )
        .unwrap_err();
        match err {
            TensogramError::Encoding(msg) => {
                assert!(msg.contains("unknown blosc2 codec"), "msg: {msg}");
                assert!(msg.contains("snappy"), "msg: {msg}");
            }
            other => panic!("expected Encoding error, got: {other:?}"),
        }
    }

    #[cfg(feature = "zfp")]
    #[test]
    fn resolve_compression_zfp_missing_mode_rejected() {
        let mut desc = float64_desc("none", BTreeMap::new());
        desc.compression = "zfp".to_string();
        let err = resolve_compression(
            &desc,
            Dtype::Float64,
            &EncodingType::None,
            &FilterType::None,
        )
        .unwrap_err();
        match err {
            TensogramError::Metadata(msg) => assert!(msg.contains("zfp_mode"), "msg: {msg}"),
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    #[cfg(feature = "zfp")]
    #[test]
    fn resolve_compression_zfp_precision_out_of_u32_range() {
        let mut params = BTreeMap::new();
        params.insert(
            "zfp_mode".to_string(),
            ciborium::Value::Text("fixed_precision".to_string()),
        );
        params.insert(
            "zfp_precision".to_string(),
            ciborium::Value::Integer((u64::from(u32::MAX) + 1).into()),
        );
        let mut desc = float64_desc("none", params);
        desc.compression = "zfp".to_string();
        let err = resolve_compression(
            &desc,
            Dtype::Float64,
            &EncodingType::None,
            &FilterType::None,
        )
        .unwrap_err();
        match err {
            TensogramError::Metadata(msg) => assert!(msg.contains("zfp_precision"), "msg: {msg}"),
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    #[cfg(feature = "zfp")]
    #[test]
    fn resolve_compression_zfp_unknown_mode_rejected() {
        let mut params = BTreeMap::new();
        params.insert(
            "zfp_mode".to_string(),
            ciborium::Value::Text("wobble".to_string()),
        );
        let mut desc = float64_desc("none", params);
        desc.compression = "zfp".to_string();
        let err = resolve_compression(
            &desc,
            Dtype::Float64,
            &EncodingType::None,
            &FilterType::None,
        )
        .unwrap_err();
        match err {
            TensogramError::Encoding(msg) => {
                assert!(msg.contains("unknown zfp_mode"), "msg: {msg}")
            }
            other => panic!("expected Encoding error, got: {other:?}"),
        }
    }

    #[cfg(feature = "sz3")]
    #[test]
    fn resolve_compression_sz3_missing_mode_rejected() {
        let mut desc = float64_desc("none", BTreeMap::new());
        desc.compression = "sz3".to_string();
        let err = resolve_compression(
            &desc,
            Dtype::Float64,
            &EncodingType::None,
            &FilterType::None,
        )
        .unwrap_err();
        match err {
            TensogramError::Metadata(msg) => {
                assert!(msg.contains("sz3_error_bound_mode"), "msg: {msg}")
            }
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    #[cfg(feature = "sz3")]
    #[test]
    fn resolve_compression_sz3_unknown_mode_rejected() {
        let mut params = BTreeMap::new();
        params.insert(
            "sz3_error_bound_mode".to_string(),
            ciborium::Value::Text("bogus".to_string()),
        );
        params.insert("sz3_error_bound".to_string(), ciborium::Value::Float(1e-3));
        let mut desc = float64_desc("none", params);
        desc.compression = "sz3".to_string();
        let err = resolve_compression(
            &desc,
            Dtype::Float64,
            &EncodingType::None,
            &FilterType::None,
        )
        .unwrap_err();
        match err {
            TensogramError::Encoding(msg) => {
                assert!(msg.contains("unknown sz3_error_bound_mode"), "msg: {msg}")
            }
            other => panic!("expected Encoding error, got: {other:?}"),
        }
    }

    // ── extract_simple_packing_params error paths ────────────────────

    #[test]
    fn extract_simple_packing_params_rejects_nan_reference() {
        let mut params = BTreeMap::new();
        params.insert(
            "sp_reference_value".to_string(),
            ciborium::Value::Float(f64::NAN),
        );
        params.insert(
            "sp_binary_scale_factor".to_string(),
            ciborium::Value::Integer(0i64.into()),
        );
        params.insert(
            "sp_decimal_scale_factor".to_string(),
            ciborium::Value::Integer(0i64.into()),
        );
        params.insert(
            "sp_bits_per_value".to_string(),
            ciborium::Value::Integer(16i64.into()),
        );
        let err = extract_simple_packing_params(&params).unwrap_err();
        match err {
            TensogramError::Metadata(msg) => assert!(msg.contains("finite"), "msg: {msg}"),
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    #[test]
    fn extract_simple_packing_params_rejects_decimal_scale_out_of_i32() {
        let mut params = BTreeMap::new();
        params.insert(
            "sp_reference_value".to_string(),
            ciborium::Value::Float(0.0),
        );
        params.insert(
            "sp_binary_scale_factor".to_string(),
            ciborium::Value::Integer(0i64.into()),
        );
        params.insert(
            "sp_decimal_scale_factor".to_string(),
            ciborium::Value::Integer((i64::from(i32::MAX) + 1).into()),
        );
        params.insert(
            "sp_bits_per_value".to_string(),
            ciborium::Value::Integer(16i64.into()),
        );
        let err = extract_simple_packing_params(&params).unwrap_err();
        match err {
            TensogramError::Metadata(msg) => {
                assert!(msg.contains("sp_decimal_scale_factor"), "msg: {msg}")
            }
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    #[test]
    fn extract_simple_packing_params_rejects_binary_scale_out_of_i32() {
        let mut params = BTreeMap::new();
        params.insert(
            "sp_reference_value".to_string(),
            ciborium::Value::Float(0.0),
        );
        params.insert(
            "sp_binary_scale_factor".to_string(),
            ciborium::Value::Integer((i64::from(i32::MAX) + 1).into()),
        );
        params.insert(
            "sp_decimal_scale_factor".to_string(),
            ciborium::Value::Integer(0i64.into()),
        );
        params.insert(
            "sp_bits_per_value".to_string(),
            ciborium::Value::Integer(16i64.into()),
        );
        let err = extract_simple_packing_params(&params).unwrap_err();
        match err {
            TensogramError::Metadata(msg) => {
                assert!(msg.contains("sp_binary_scale_factor"), "msg: {msg}")
            }
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    #[test]
    fn extract_simple_packing_params_rejects_bits_per_value_out_of_u32() {
        let mut params = BTreeMap::new();
        params.insert(
            "sp_reference_value".to_string(),
            ciborium::Value::Float(0.0),
        );
        params.insert(
            "sp_binary_scale_factor".to_string(),
            ciborium::Value::Integer(0i64.into()),
        );
        params.insert(
            "sp_decimal_scale_factor".to_string(),
            ciborium::Value::Integer(0i64.into()),
        );
        params.insert(
            "sp_bits_per_value".to_string(),
            ciborium::Value::Integer((u64::from(u32::MAX) + 1).into()),
        );
        let err = extract_simple_packing_params(&params).unwrap_err();
        match err {
            TensogramError::Metadata(msg) => {
                assert!(msg.contains("sp_bits_per_value"), "msg: {msg}")
            }
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    // ── resolve_simple_packing_params: auto-compute paths (1217-1267) ──

    #[test]
    fn resolve_simple_packing_params_noop_for_non_simple_packing() {
        let mut desc = float64_desc("none", BTreeMap::new());
        resolve_simple_packing_params(&mut desc, &[0u8; 8], &MaskSet::empty(0)).unwrap();
        // No params added for encoding=none.
        assert!(desc.params.is_empty());
    }

    #[test]
    fn resolve_simple_packing_params_rejects_decimal_scale_out_of_i32() {
        // Only sp_bits_per_value set (no ref/bsf), forcing the
        // auto-compute path; bad decimal scale triggers i32 error.
        let mut params = BTreeMap::new();
        params.insert(
            "sp_bits_per_value".to_string(),
            ciborium::Value::Integer(16i64.into()),
        );
        params.insert(
            "sp_decimal_scale_factor".to_string(),
            ciborium::Value::Integer((i64::from(i32::MAX) + 1).into()),
        );
        let mut desc = float64_desc("simple_packing", params);
        desc.shape = vec![4];
        let data: Vec<u8> = (0..4).flat_map(|i| (i as f64).to_le_bytes()).collect();
        let err = resolve_simple_packing_params(&mut desc, &data, &MaskSet::empty(0)).unwrap_err();
        match err {
            TensogramError::Metadata(msg) => {
                assert!(msg.contains("sp_decimal_scale_factor"), "msg: {msg}")
            }
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    #[test]
    fn resolve_simple_packing_params_auto_computes_and_stamps_four_keys() {
        let mut params = BTreeMap::new();
        params.insert(
            "sp_bits_per_value".to_string(),
            ciborium::Value::Integer(16i64.into()),
        );
        let mut desc = float64_desc("simple_packing", params);
        desc.shape = vec![8];
        let data: Vec<u8> = (0..8).flat_map(|i| (i as f64).to_le_bytes()).collect();
        resolve_simple_packing_params(&mut desc, &data, &MaskSet::empty(0)).unwrap();
        assert!(desc.params.contains_key("sp_reference_value"));
        assert!(desc.params.contains_key("sp_binary_scale_factor"));
        assert!(desc.params.contains_key("sp_decimal_scale_factor"));
        assert!(desc.params.contains_key("sp_bits_per_value"));
    }

    #[test]
    fn resolve_simple_packing_params_explicit_pair_defaults_decimal() {
        // Both ref + bsf present: skip auto-compute, default decimal.
        let mut params = BTreeMap::new();
        params.insert(
            "sp_reference_value".to_string(),
            ciborium::Value::Float(0.0),
        );
        params.insert(
            "sp_binary_scale_factor".to_string(),
            ciborium::Value::Integer(0i64.into()),
        );
        params.insert(
            "sp_bits_per_value".to_string(),
            ciborium::Value::Integer(16i64.into()),
        );
        let mut desc = float64_desc("simple_packing", params);
        resolve_simple_packing_params(&mut desc, &[0u8; 8], &MaskSet::empty(0)).unwrap();
        assert_eq!(
            desc.params.get("sp_decimal_scale_factor"),
            Some(&ciborium::Value::Integer(0i64.into()))
        );
    }

    #[test]
    fn resolve_simple_packing_params_partial_pair_rejected() {
        // Only ref set, bsf missing — must error (provide both or neither).
        let mut params = BTreeMap::new();
        params.insert(
            "sp_reference_value".to_string(),
            ciborium::Value::Float(0.0),
        );
        params.insert(
            "sp_bits_per_value".to_string(),
            ciborium::Value::Integer(16i64.into()),
        );
        let mut desc = float64_desc("simple_packing", params);
        let err =
            resolve_simple_packing_params(&mut desc, &[0u8; 8], &MaskSet::empty(0)).unwrap_err();
        match err {
            TensogramError::Metadata(msg) => {
                assert!(msg.contains("simple_packing"), "msg: {msg}")
            }
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    // ── bytes_as_f64_vec error path ──────────────────────────────────

    #[test]
    fn bytes_as_f64_vec_rejects_non_multiple_of_8() {
        let err = bytes_as_f64_vec(&[0u8; 7], Dtype::Float64, ByteOrder::Little).unwrap_err();
        match err {
            TensogramError::Metadata(msg) => {
                assert!(msg.contains("multiple of 8"), "msg: {msg}")
            }
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    #[test]
    fn bytes_as_f64_vec_big_endian_roundtrip() {
        let v = bytes_as_f64_vec(&1.5f64.to_be_bytes(), Dtype::Float64, ByteOrder::Big).unwrap();
        assert_eq!(v, vec![1.5]);
    }

    // ── get_*_param error branches (1311-1313, 1322-1331, 1355-1356) ──

    #[test]
    fn get_f64_param_rejects_wrong_type() {
        let mut params = BTreeMap::new();
        params.insert("tol".to_string(), ciborium::Value::Text("x".to_string()));
        let err = get_f64_param(&params, "tol").unwrap_err();
        match err {
            TensogramError::Metadata(msg) => assert!(msg.contains("expected number"), "msg: {msg}"),
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    #[test]
    fn get_f64_param_missing_key_rejected() {
        let params = BTreeMap::new();
        let err = get_f64_param(&params, "tol").unwrap_err();
        match err {
            TensogramError::Metadata(msg) => {
                assert!(msg.contains("missing required parameter"), "msg: {msg}")
            }
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    #[test]
    fn get_i64_param_rejects_wrong_type() {
        let mut params = BTreeMap::new();
        params.insert("n".to_string(), ciborium::Value::Float(1.5));
        let err = get_i64_param(&params, "n").unwrap_err();
        match err {
            TensogramError::Metadata(msg) => {
                assert!(msg.contains("expected integer"), "msg: {msg}")
            }
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    #[test]
    fn get_i64_param_missing_key_rejected() {
        let params = BTreeMap::new();
        let err = get_i64_param(&params, "n").unwrap_err();
        match err {
            TensogramError::Metadata(msg) => {
                assert!(msg.contains("missing required parameter"), "msg: {msg}")
            }
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    #[test]
    fn get_i64_param_or_default_rejects_out_of_i64_range() {
        // An integer beyond i64::MAX (representable in CBOR as a large
        // unsigned) must error in the present-Integer branch.
        let mut params = BTreeMap::new();
        params.insert("n".to_string(), ciborium::Value::Integer((u64::MAX).into()));
        let err = get_i64_param_or_default(&params, "n", 0).unwrap_err();
        match err {
            TensogramError::Metadata(msg) => {
                assert!(msg.contains("out of i64 range"), "msg: {msg}")
            }
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    #[test]
    fn get_i64_param_rejects_out_of_i64_range() {
        let mut params = BTreeMap::new();
        params.insert("n".to_string(), ciborium::Value::Integer((u64::MAX).into()));
        let err = get_i64_param(&params, "n").unwrap_err();
        match err {
            TensogramError::Metadata(msg) => {
                assert!(msg.contains("out of i64 range"), "msg: {msg}")
            }
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    #[test]
    fn get_u64_param_rejects_negative() {
        let mut params = BTreeMap::new();
        params.insert("n".to_string(), ciborium::Value::Integer((-1i64).into()));
        let err = get_u64_param(&params, "n").unwrap_err();
        match err {
            TensogramError::Metadata(msg) => {
                assert!(msg.contains("out of u64 range"), "msg: {msg}")
            }
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    #[test]
    fn get_u64_param_rejects_wrong_type() {
        let mut params = BTreeMap::new();
        params.insert("n".to_string(), ciborium::Value::Float(1.0));
        let err = get_u64_param(&params, "n").unwrap_err();
        match err {
            TensogramError::Metadata(msg) => {
                assert!(msg.contains("expected integer"), "msg: {msg}")
            }
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    #[test]
    fn get_u64_param_missing_key_rejected() {
        let params = BTreeMap::new();
        let err = get_u64_param(&params, "n").unwrap_err();
        match err {
            TensogramError::Metadata(msg) => {
                assert!(msg.contains("missing required parameter"), "msg: {msg}")
            }
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    // ── validate_szip_block_offsets: empty + range errors (1431-1457) ──

    #[test]
    fn validate_szip_block_offsets_empty_rejected() {
        let mut params = BTreeMap::new();
        params.insert(
            "szip_block_offsets".to_string(),
            ciborium::Value::Array(vec![]),
        );
        let err = validate_szip_block_offsets(&params, 100).unwrap_err();
        match err {
            TensogramError::Metadata(msg) => {
                assert!(msg.contains("must not be empty"), "msg: {msg}")
            }
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    #[test]
    fn validate_szip_block_offsets_negative_element_rejected() {
        let mut params = BTreeMap::new();
        params.insert(
            "szip_block_offsets".to_string(),
            ciborium::Value::Array(vec![ciborium::Value::Integer((-1i64).into())]),
        );
        let err = validate_szip_block_offsets(&params, 100).unwrap_err();
        match err {
            TensogramError::Metadata(msg) => {
                assert!(msg.contains("out of u64 range"), "msg: {msg}")
            }
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    // ── compose_payload_region: mask composition ─────────────────────

    #[test]
    fn compose_payload_region_empty_masks_is_passthrough() {
        let payload = vec![1u8, 2, 3, 4];
        let (region, meta) = compose_payload_region(
            payload.clone(),
            MaskSet::empty(0),
            &MaskMethod::Roaring,
            &MaskMethod::Roaring,
            &MaskMethod::Roaring,
            128,
        )
        .unwrap();
        assert_eq!(region, payload);
        assert!(meta.is_none());
    }

    #[test]
    fn encode_nan_without_allow_nan_is_hard_error() {
        // A NaN float32 input without allow_nan must be a hard error
        // (covers the substitute-and-mask reject path).
        let desc = make_descriptor(vec![2]);
        let mut data = Vec::new();
        data.extend_from_slice(&f32::NAN.to_le_bytes());
        data.extend_from_slice(&1.0f32.to_le_bytes());
        let options = EncodeOptions {
            hashing: false,
            allow_nan: false,
            allow_inf: false,
            ..Default::default()
        };
        let err = encode(&meta_default(), &[(&desc, data.as_slice())], &options);
        assert!(err.is_err(), "NaN without allow_nan must error");
    }

    #[test]
    fn encode_inf_without_allow_inf_is_hard_error() {
        let desc = make_descriptor(vec![2]);
        let mut data = Vec::new();
        data.extend_from_slice(&f32::INFINITY.to_le_bytes());
        data.extend_from_slice(&1.0f32.to_le_bytes());
        let options = EncodeOptions {
            hashing: false,
            ..Default::default()
        };
        let err = encode(&meta_default(), &[(&desc, data.as_slice())], &options);
        assert!(err.is_err(), "Inf without allow_inf must error");
    }

    #[test]
    fn encode_nan_with_allow_nan_produces_mask_and_roundtrips() {
        // allow_nan substitutes NaN with 0.0 and records a mask; the
        // composed payload region must round-trip through decode.
        // Use a large array so the mask exceeds the small-mask
        // threshold and the requested method is honoured.
        let desc = make_descriptor(vec![2048]);
        let mut data = Vec::with_capacity(2048 * 4);
        for i in 0..2048u32 {
            if i % 3 == 0 {
                data.extend_from_slice(&f32::NAN.to_le_bytes());
            } else {
                data.extend_from_slice(&(i as f32).to_le_bytes());
            }
        }
        let options = EncodeOptions {
            hashing: false,
            allow_nan: true,
            small_mask_threshold_bytes: 0,
            ..Default::default()
        };
        let msg = encode(&meta_default(), &[(&desc, data.as_slice())], &options).unwrap();
        let (_, objects) = decode(&msg, &DecodeOptions::default()).unwrap();
        assert_eq!(objects.len(), 1);
        let (decoded_desc, _) = &objects[0];
        assert!(
            decoded_desc.masks.is_some(),
            "decoded descriptor should carry a NaN mask"
        );
    }

    fn meta_default() -> GlobalMetadata {
        GlobalMetadata::default()
    }

    // ── encode_one_mask: per-method coverage ─────────────────────────

    #[test]
    fn encode_one_mask_none_method_packs_raw() {
        // A small mask with threshold > size falls back to None.
        let bits = vec![true, false, true, false];
        let (blob, used) = encode_one_mask(&bits, MaskMethod::Roaring, 128).unwrap();
        assert!(matches!(used, MaskMethod::None));
        assert!(!blob.is_empty());
    }

    #[test]
    fn encode_one_mask_rle_method() {
        // Large mask, threshold 0 disables fallback — RLE honoured.
        let bits = vec![true; 2048];
        let (blob, used) = encode_one_mask(&bits, MaskMethod::Rle, 0).unwrap();
        assert!(matches!(used, MaskMethod::Rle));
        assert!(!blob.is_empty());
    }

    #[test]
    fn encode_one_mask_roaring_method() {
        let mut bits = vec![false; 2048];
        bits[5] = true;
        bits[1000] = true;
        let (blob, used) = encode_one_mask(&bits, MaskMethod::Roaring, 0).unwrap();
        assert!(matches!(used, MaskMethod::Roaring));
        assert!(!blob.is_empty());
    }

    #[cfg(feature = "lz4")]
    #[test]
    fn encode_one_mask_lz4_method() {
        let bits = vec![true; 2048];
        let (blob, used) = encode_one_mask(&bits, MaskMethod::Lz4, 0).unwrap();
        assert!(matches!(used, MaskMethod::Lz4));
        assert!(!blob.is_empty());
    }

    #[test]
    fn encode_one_mask_zstd_method() {
        let bits = vec![true; 2048];
        let (blob, used) = encode_one_mask(&bits, MaskMethod::Zstd { level: Some(3) }, 0).unwrap();
        assert!(matches!(used, MaskMethod::Zstd { .. }));
        assert!(!blob.is_empty());
    }

    #[cfg(feature = "blosc2")]
    #[test]
    fn encode_one_mask_blosc2_method() {
        use tensogram_encodings::pipeline::Blosc2Codec;
        let bits = vec![true; 2048];
        let (blob, used) = encode_one_mask(
            &bits,
            MaskMethod::Blosc2 {
                codec: Blosc2Codec::Lz4,
                level: 5,
            },
            0,
        )
        .unwrap();
        assert!(matches!(used, MaskMethod::Blosc2 { .. }));
        assert!(!blob.is_empty());
    }

    // ── mask_params_cbor: all method shapes ──────────────────────────

    #[test]
    fn mask_params_cbor_paramless_methods_empty() {
        for m in [
            MaskMethod::None,
            MaskMethod::Rle,
            MaskMethod::Roaring,
            MaskMethod::Lz4,
        ] {
            assert!(
                mask_params_cbor(&m).is_empty(),
                "method {m:?} must be paramless"
            );
        }
    }

    #[test]
    fn mask_params_cbor_zstd_with_level() {
        let params = mask_params_cbor(&MaskMethod::Zstd { level: Some(7) });
        assert_eq!(
            params.get("level"),
            Some(&ciborium::Value::Integer(7i64.into()))
        );
    }

    #[test]
    fn mask_params_cbor_zstd_without_level_empty() {
        let params = mask_params_cbor(&MaskMethod::Zstd { level: None });
        assert!(params.is_empty());
    }

    #[cfg(feature = "blosc2")]
    #[test]
    fn mask_params_cbor_blosc2_all_codecs() {
        use tensogram_encodings::pipeline::Blosc2Codec;
        let codecs = [
            (Blosc2Codec::Blosclz, "blosclz"),
            (Blosc2Codec::Lz4, "lz4"),
            (Blosc2Codec::Lz4hc, "lz4hc"),
            (Blosc2Codec::Zlib, "zlib"),
            (Blosc2Codec::Zstd, "zstd"),
        ];
        for (codec, name) in codecs {
            let params = mask_params_cbor(&MaskMethod::Blosc2 { codec, level: 4 });
            assert_eq!(
                params.get("codec"),
                Some(&ciborium::Value::Text(name.to_string()))
            );
            assert_eq!(
                params.get("level"),
                Some(&ciborium::Value::Integer(4i64.into()))
            );
        }
    }

    // ── compose_payload_region with explicit non-default methods ─────

    #[test]
    fn compose_payload_region_all_three_masks_with_distinct_methods() {
        // Exercises append_one across nan/pos_inf/neg_inf and records
        // distinct descriptors at increasing offsets.
        let mk = |seed: usize| -> Vec<bool> {
            (0..2048).map(|i| (i + seed).is_multiple_of(7)).collect()
        };
        let masks = MaskSet {
            nan: Some(mk(0)),
            pos_inf: Some(mk(1)),
            neg_inf: Some(mk(2)),
            n_elements: 2048,
        };
        let payload = vec![0xAAu8; 64];
        let (region, meta) = compose_payload_region(
            payload.clone(),
            masks,
            &MaskMethod::Roaring,
            &MaskMethod::Rle,
            &MaskMethod::Zstd { level: Some(1) },
            0,
        )
        .unwrap();
        let meta = meta.expect("masks present");
        assert!(region.len() > payload.len());
        let nan = meta.nan.expect("nan");
        let pos = meta.pos_inf.expect("pos_inf");
        let neg = meta.neg_inf.expect("neg_inf");
        assert_eq!(nan.method, "roaring");
        assert_eq!(pos.method, "rle");
        assert_eq!(neg.method, "zstd");
        // Offsets strictly increase, starting at the payload end.
        assert_eq!(nan.offset, payload.len() as u64);
        assert!(pos.offset > nan.offset);
        assert!(neg.offset > pos.offset);
    }

    // ── validate_object basic error branches (238-267) ───────────────

    #[test]
    fn validate_object_rejects_empty_obj_type() {
        let mut desc = make_descriptor(vec![2]);
        desc.obj_type = String::new();
        let err = validate_object(&desc, 8).unwrap_err();
        match err {
            TensogramError::Metadata(msg) => assert!(msg.contains("obj_type"), "msg: {msg}"),
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    #[test]
    fn validate_object_rejects_ndim_shape_mismatch() {
        let mut desc = make_descriptor(vec![2, 3]);
        desc.ndim = 3; // shape.len() is 2
        let err = validate_object(&desc, 24).unwrap_err();
        match err {
            TensogramError::Metadata(msg) => assert!(msg.contains("ndim"), "msg: {msg}"),
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    #[test]
    fn validate_object_rejects_strides_shape_mismatch() {
        let mut desc = make_descriptor(vec![2, 3]);
        desc.strides = vec![1]; // wrong length
        let err = validate_object(&desc, 24).unwrap_err();
        match err {
            TensogramError::Metadata(msg) => assert!(msg.contains("strides.len()"), "msg: {msg}"),
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    #[test]
    fn validate_object_rejects_data_len_mismatch() {
        // float32 shape [4] => 16 bytes expected; supply 8.
        let desc = make_descriptor(vec![4]);
        let err = validate_object(&desc, 8).unwrap_err();
        match err {
            TensogramError::Metadata(msg) => {
                assert!(msg.contains("does not match expected"), "msg: {msg}")
            }
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    // ── resolve_simple_packing_params: dtype + missing-bits (1153/1166) ──

    #[test]
    fn resolve_simple_packing_params_rejects_non_float_dtype() {
        let mut params = BTreeMap::new();
        params.insert(
            "sp_bits_per_value".to_string(),
            ciborium::Value::Integer(16i64.into()),
        );
        let mut desc = float64_desc("simple_packing", params);
        desc.dtype = Dtype::Int32;
        let err =
            resolve_simple_packing_params(&mut desc, &[0u8; 4], &MaskSet::empty(0)).unwrap_err();
        match err {
            TensogramError::Encoding(msg) => {
                assert!(
                    msg.contains("simple_packing supports only float32 and float64"),
                    "msg: {msg}"
                )
            }
            other => panic!("expected Encoding error, got: {other:?}"),
        }
    }

    #[test]
    fn resolve_simple_packing_params_rejects_missing_bits_per_value() {
        // simple_packing with no sp_bits_per_value at all must error.
        let desc_params = BTreeMap::new();
        let mut desc = float64_desc("simple_packing", desc_params);
        let err =
            resolve_simple_packing_params(&mut desc, &[0u8; 8], &MaskSet::empty(0)).unwrap_err();
        match err {
            TensogramError::Metadata(msg) => {
                assert!(msg.contains("sp_bits_per_value"), "msg: {msg}")
            }
            other => panic!("expected Metadata error, got: {other:?}"),
        }
    }

    #[test]
    fn resolve_simple_packing_params_rejects_non_finite_data() {
        // Auto-compute path with a NaN in the data: compute_params
        // surfaces a PackingError.
        let mut params = BTreeMap::new();
        params.insert(
            "sp_bits_per_value".to_string(),
            ciborium::Value::Integer(16i64.into()),
        );
        let mut desc = float64_desc("simple_packing", params);
        desc.shape = vec![2];
        let mut data = Vec::new();
        data.extend_from_slice(&f64::NAN.to_le_bytes());
        data.extend_from_slice(&1.0f64.to_le_bytes());
        let err = resolve_simple_packing_params(&mut desc, &data, &MaskSet::empty(0)).unwrap_err();
        assert!(matches!(err, TensogramError::Encoding(_)));
    }

    // ── End-to-end rle / roaring on bitmask dtype (1031-1042) ────────

    fn bitmask_desc(compression: &str, n_bits: u64) -> DataObjectDescriptor {
        DataObjectDescriptor {
            obj_type: "ntensor".to_string(),
            ndim: 1,
            shape: vec![n_bits],
            strides: vec![1],
            dtype: Dtype::Bitmask,
            byte_order: ByteOrder::native(),
            encoding: "none".to_string(),
            filter: "none".to_string(),
            compression: compression.to_string(),
            params: BTreeMap::new(),
            masks: None,
        }
    }

    #[test]
    fn encode_bitmask_rle_round_trips() {
        let desc = bitmask_desc("rle", 64);
        // 64 bits => 8 bytes, all set.
        let data = vec![0xFFu8; 8];
        let options = EncodeOptions {
            hashing: false,
            ..Default::default()
        };
        let msg = encode(&meta_default(), &[(&desc, data.as_slice())], &options).unwrap();
        let (_, objects) = decode(&msg, &DecodeOptions::default()).unwrap();
        assert_eq!(objects[0].1, data);
    }

    #[test]
    fn encode_bitmask_roaring_round_trips() {
        let desc = bitmask_desc("roaring", 64);
        let mut data = vec![0u8; 8];
        data[0] = 0b1010_1010;
        let options = EncodeOptions {
            hashing: false,
            ..Default::default()
        };
        let msg = encode(&meta_default(), &[(&desc, data.as_slice())], &options).unwrap();
        let (_, objects) = decode(&msg, &DecodeOptions::default()).unwrap();
        assert_eq!(objects[0].1, data);
    }

    // ── Codec bits_per_sample / typesize combos via end-to-end ───────

    #[cfg(any(feature = "szip", feature = "szip-pure"))]
    #[test]
    fn encode_szip_with_shuffle_filter_round_trips() {
        // Exercises the (None, Shuffle) bits_per_sample = 8 branch (904).
        let mut params = BTreeMap::new();
        params.insert(
            "shuffle_element_size".to_string(),
            ciborium::Value::Integer(4i64.into()),
        );
        params.insert(
            "szip_rsi".to_string(),
            ciborium::Value::Integer(128i64.into()),
        );
        params.insert(
            "szip_block_size".to_string(),
            ciborium::Value::Integer(32i64.into()),
        );
        params.insert(
            "szip_flags".to_string(),
            ciborium::Value::Integer(0i64.into()),
        );
        let desc = DataObjectDescriptor {
            obj_type: "ntensor".to_string(),
            ndim: 1,
            shape: vec![256],
            strides: vec![1],
            dtype: Dtype::Float32,
            byte_order: ByteOrder::native(),
            encoding: "none".to_string(),
            filter: "shuffle".to_string(),
            compression: "szip".to_string(),
            params,
            masks: None,
        };
        let data: Vec<u8> = (0..256u32).flat_map(|i| (i as f32).to_le_bytes()).collect();
        let options = EncodeOptions {
            hashing: false,
            ..Default::default()
        };
        let msg = encode(&meta_default(), &[(&desc, data.as_slice())], &options).unwrap();
        let (_, objects) = decode(&msg, &DecodeOptions::default()).unwrap();
        assert_eq!(objects[0].1, data);
    }

    #[cfg(feature = "blosc2")]
    #[test]
    fn encode_blosc2_with_shuffle_filter_round_trips() {
        // Exercises the blosc2 (None, Shuffle) typesize = 1 branch (958).
        let mut params = BTreeMap::new();
        params.insert(
            "shuffle_element_size".to_string(),
            ciborium::Value::Integer(4i64.into()),
        );
        params.insert(
            "blosc2_codec".to_string(),
            ciborium::Value::Text("lz4".to_string()),
        );
        let desc = DataObjectDescriptor {
            obj_type: "ntensor".to_string(),
            ndim: 1,
            shape: vec![256],
            strides: vec![1],
            dtype: Dtype::Float32,
            byte_order: ByteOrder::native(),
            encoding: "none".to_string(),
            filter: "shuffle".to_string(),
            compression: "blosc2".to_string(),
            params,
            masks: None,
        };
        let data: Vec<u8> = (0..256u32).flat_map(|i| (i as f32).to_le_bytes()).collect();
        let options = EncodeOptions {
            hashing: false,
            ..Default::default()
        };
        let msg = encode(&meta_default(), &[(&desc, data.as_slice())], &options).unwrap();
        let (_, objects) = decode(&msg, &DecodeOptions::default()).unwrap();
        assert_eq!(objects[0].1, data);
    }

    // ── resolve_compression: bits_per_sample / typesize match arms ───

    #[cfg(any(feature = "szip", feature = "szip-pure"))]
    #[test]
    fn resolve_compression_szip_none_none_uses_dtype_bit_width() {
        // (EncodingType::None, FilterType::None) bits_per_sample arm (905).
        let mut params = BTreeMap::new();
        params.insert(
            "szip_rsi".to_string(),
            ciborium::Value::Integer(128i64.into()),
        );
        params.insert(
            "szip_block_size".to_string(),
            ciborium::Value::Integer(32i64.into()),
        );
        params.insert(
            "szip_flags".to_string(),
            ciborium::Value::Integer(0i64.into()),
        );
        let mut desc = float64_desc("none", params);
        desc.compression = "szip".to_string();
        let c = resolve_compression(
            &desc,
            Dtype::Float64,
            &EncodingType::None,
            &FilterType::None,
        )
        .unwrap();
        match c {
            CompressionType::Szip {
                bits_per_sample, ..
            } => {
                assert_eq!(bits_per_sample, 64); // float64 = 8 bytes * 8
            }
            other => panic!("expected Szip, got: {other:?}"),
        }
    }

    #[cfg(any(feature = "szip", feature = "szip-pure"))]
    #[test]
    fn resolve_compression_szip_simple_packing_uses_pack_bits() {
        // (EncodingType::SimplePacking, _) bits_per_sample arm (903).
        use tensogram_encodings::simple_packing::SimplePackingParams;
        let mut params = BTreeMap::new();
        params.insert(
            "szip_rsi".to_string(),
            ciborium::Value::Integer(128i64.into()),
        );
        params.insert(
            "szip_block_size".to_string(),
            ciborium::Value::Integer(32i64.into()),
        );
        params.insert(
            "szip_flags".to_string(),
            ciborium::Value::Integer(0i64.into()),
        );
        let mut desc = float64_desc("none", params);
        desc.compression = "szip".to_string();
        let enc = EncodingType::SimplePacking(SimplePackingParams {
            reference_value: 0.0,
            binary_scale_factor: 0,
            decimal_scale_factor: 0,
            bits_per_value: 12,
        });
        let c = resolve_compression(&desc, Dtype::Float64, &enc, &FilterType::None).unwrap();
        match c {
            CompressionType::Szip {
                bits_per_sample, ..
            } => assert_eq!(bits_per_sample, 12),
            other => panic!("expected Szip, got: {other:?}"),
        }
    }

    #[cfg(feature = "blosc2")]
    #[test]
    fn resolve_compression_blosc2_simple_packing_typesize_rounds_up() {
        // (EncodingType::SimplePacking, _) typesize arm (955-956): 12 bits => 2 bytes.
        use tensogram_encodings::simple_packing::SimplePackingParams;
        let mut params = BTreeMap::new();
        params.insert(
            "blosc2_codec".to_string(),
            ciborium::Value::Text("lz4".to_string()),
        );
        let mut desc = float64_desc("none", params);
        desc.compression = "blosc2".to_string();
        let enc = EncodingType::SimplePacking(SimplePackingParams {
            reference_value: 0.0,
            binary_scale_factor: 0,
            decimal_scale_factor: 0,
            bits_per_value: 12,
        });
        let c = resolve_compression(&desc, Dtype::Float64, &enc, &FilterType::None).unwrap();
        match c {
            CompressionType::Blosc2 { typesize, .. } => assert_eq!(typesize, 2),
            other => panic!("expected Blosc2, got: {other:?}"),
        }
    }

    #[cfg(feature = "zfp")]
    #[test]
    fn resolve_compression_zfp_fixed_rate_and_accuracy() {
        // fixed_rate (979) and fixed_accuracy (990-991) arms.
        for (mode, key) in [
            ("fixed_rate", "zfp_rate"),
            ("fixed_accuracy", "zfp_tolerance"),
        ] {
            let mut params = BTreeMap::new();
            params.insert(
                "zfp_mode".to_string(),
                ciborium::Value::Text(mode.to_string()),
            );
            params.insert(key.to_string(), ciborium::Value::Float(8.0));
            let mut desc = float64_desc("none", params);
            desc.compression = "zfp".to_string();
            let c = resolve_compression(
                &desc,
                Dtype::Float64,
                &EncodingType::None,
                &FilterType::None,
            )
            .unwrap();
            assert!(matches!(c, CompressionType::Zfp { .. }), "mode {mode}");
        }
    }

    // ── encode_pre_encoded szip block-offset validation ──────────────

    #[cfg(any(feature = "szip", feature = "szip-pure"))]
    #[test]
    fn encode_pre_encoded_szip_validates_block_offsets() {
        // PreEncoded mode with szip compression + szip_block_offsets
        // exercises the validate_szip_block_offsets call.
        let mut params = BTreeMap::new();
        params.insert(
            "szip_rsi".to_string(),
            ciborium::Value::Integer(128i64.into()),
        );
        params.insert(
            "szip_block_size".to_string(),
            ciborium::Value::Integer(32i64.into()),
        );
        params.insert(
            "szip_flags".to_string(),
            ciborium::Value::Integer(0i64.into()),
        );
        params.insert(
            "szip_block_offsets".to_string(),
            ciborium::Value::Array(vec![ciborium::Value::Integer(0i64.into())]),
        );
        let desc = DataObjectDescriptor {
            obj_type: "ntensor".to_string(),
            ndim: 1,
            shape: vec![4],
            strides: vec![1],
            dtype: Dtype::Float32,
            byte_order: ByteOrder::native(),
            encoding: "none".to_string(),
            filter: "none".to_string(),
            compression: "szip".to_string(),
            params,
            masks: None,
        };
        let data = vec![0u8; 16];
        let options = EncodeOptions {
            hashing: false,
            ..Default::default()
        };
        // The opaque pre-encoded bytes are passed through; offset 0 is
        // valid against the 16-byte (128-bit) bound.
        let msg =
            encode_pre_encoded(&meta_default(), &[(&desc, data.as_slice())], &options).unwrap();
        assert!(!msg.is_empty());
    }

    #[cfg(any(feature = "szip", feature = "szip-pure"))]
    #[test]
    fn encode_pre_encoded_szip_rejects_offset_beyond_bound() {
        let mut params = BTreeMap::new();
        params.insert(
            "szip_rsi".to_string(),
            ciborium::Value::Integer(128i64.into()),
        );
        params.insert(
            "szip_block_size".to_string(),
            ciborium::Value::Integer(32i64.into()),
        );
        params.insert(
            "szip_flags".to_string(),
            ciborium::Value::Integer(0i64.into()),
        );
        // bit-bound for 16 bytes is 128; an offset of 9999 is out of range.
        params.insert(
            "szip_block_offsets".to_string(),
            ciborium::Value::Array(vec![
                ciborium::Value::Integer(0i64.into()),
                ciborium::Value::Integer(9999i64.into()),
            ]),
        );
        let desc = DataObjectDescriptor {
            obj_type: "ntensor".to_string(),
            ndim: 1,
            shape: vec![4],
            strides: vec![1],
            dtype: Dtype::Float32,
            byte_order: ByteOrder::native(),
            encoding: "none".to_string(),
            filter: "none".to_string(),
            compression: "szip".to_string(),
            params,
            masks: None,
        };
        let data = vec![0u8; 16];
        let options = EncodeOptions {
            hashing: false,
            ..Default::default()
        };
        let err =
            encode_pre_encoded(&meta_default(), &[(&desc, data.as_slice())], &options).unwrap_err();
        assert!(matches!(err, TensogramError::Metadata(_)));
    }
}
