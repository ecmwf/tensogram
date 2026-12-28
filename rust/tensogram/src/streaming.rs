// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

use std::collections::BTreeMap;
use std::io::Write;

use crate::encode::{
    EncodeOptions, MaskMethod, build_pipeline_config, check_szip_stream, encoded_values_len,
    populate_base_entries, populate_reserved_provenance, validate_no_szip_offsets_for_non_szip,
    validate_object,
};
use crate::error::{Result, TensogramError};
use crate::framing::EncodedObject;

use crate::metadata::{self, RESERVED_KEY};
use crate::substitute_and_mask;
use crate::types::{DataObjectDescriptor, GlobalMetadata, HashFrame, IndexFrame};
use crate::wire::{
    FRAME_COMMON_FOOTER_SIZE, FRAME_END, FRAME_HEADER_SIZE, FrameFlags, FrameHeader, FrameType,
    MessageFlags, POSTAMBLE_SIZE, PREAMBLE_SIZE, Postamble, Preamble,
};
use tensogram_encodings::pipeline;

/// A streaming encoder that writes Tensogram frames progressively to a sink.
///
/// Unlike [`crate::encode::encode`], which builds the entire message in memory,
/// `StreamingEncoder` writes each data object frame immediately. This allows
/// encoding to a socket or pipe without buffering the full message.
///
/// The trade-off is that header-based index and hash frames are not possible;
/// instead, these are written as footer frames when [`finish`](StreamingEncoder::finish)
/// is called.
///
/// Every data object frame has a PrecederMetadata frame directly before it,
/// which describes the object's tensor and carries the keys given to
/// [`write_preceder`](StreamingEncoder::write_preceder).  The preamble flag
/// `PRECEDER_METADATA` says so.
///
/// If writing an object to the sink fails, the message ends inside it, and
/// every later call returns an error.
///
/// # Example
/// ```no_run
/// use std::io::BufWriter;
/// use std::fs::File;
/// use tensogram::streaming::StreamingEncoder;
/// use tensogram::{GlobalMetadata, EncodeOptions};
///
/// let file = BufWriter::new(File::create("output.tgm").unwrap());
/// let meta = GlobalMetadata::default();
/// let mut enc = StreamingEncoder::new(file, &meta, &EncodeOptions::default()).unwrap();
/// // enc.write_object(&desc, &data).unwrap();
/// // enc.finish().unwrap();
/// ```
pub struct StreamingEncoder<W: Write> {
    writer: W,
    /// Byte offsets of each data object frame from message start.
    object_offsets: Vec<u64>,
    /// Total byte length of each data object frame, excluding alignment padding.
    object_lengths: Vec<u64>,
    /// Per-object hash entries: (hash_type, hash_value).
    hash_entries: Vec<Option<(String, String)>>,
    /// Descriptors of completed objects (payloads not retained) — used to
    /// populate per-object payload entries in the footer metadata frame.
    completed_objects: Vec<EncodedObject>,
    /// Total bytes written so far.
    bytes_written: u64,
    /// Whether to compute frame-body integrity hashes (xxh3-64).
    /// True when [`EncodeOptions.hashing`] was true at construction.
    hashing: bool,
    /// Whether to emit an aggregate `FooterHash` frame at finish-time
    /// (v3).  The header-hash aggregate is unavailable in streaming
    /// mode — if the caller's [`AggregateHashPolicy`] resolves to
    /// `Header` or `Both`, [`StreamingEncoder::new`] errors at
    /// construction time.
    ///
    /// [`AggregateHashPolicy`]: crate::encode::AggregateHashPolicy
    emit_footer_hash_frame: bool,
    /// Original global metadata — re-used to build the footer metadata frame.
    global_meta: GlobalMetadata,
    /// The caller's preceder keys for the next data object, held until the
    /// object, and so its shape and data type, is there.
    held_preceder: Option<BTreeMap<String, ciborium::Value>>,
    /// The caller's preceder keys of each written object — stored so the
    /// footer metadata can include all per-object metadata (for decoders
    /// that skip preceders).
    preceder_payloads: Vec<Option<BTreeMap<String, ciborium::Value>>>,
    /// Set while a data object is going out, and left set if that fails: the
    /// sink then ends inside the object's frames, and nothing may follow.
    output_incomplete: bool,
    /// Intra-codec thread budget resolved from `EncodeOptions.threads`
    /// at construction time.  Passed through to every `write_object`
    /// pipeline call; axis A is not applicable in streaming mode
    /// because each `write_object` is a separate caller-paced event.
    intra_codec_threads: u32,
    /// Snapshot of the parallel-threshold option for the same reason.
    parallel_threshold_bytes: Option<usize>,
    /// Snapshot of `EncodeOptions.compression_backend`.
    compression_backend: pipeline::CompressionBackend,
    /// Snapshot of `EncodeOptions.allow_nan` / `allow_inf` — determines
    /// whether `write_object` substitutes non-finite values and emits
    /// a mask companion section (see `plans/WIRE_FORMAT.md` §6.5).
    allow_nan: bool,
    allow_inf: bool,
    /// Per-kind mask compression method snapshots.
    nan_mask_method: MaskMethod,
    pos_inf_mask_method: MaskMethod,
    neg_inf_mask_method: MaskMethod,
    /// Snapshot of the small-mask fallback threshold.
    small_mask_threshold_bytes: usize,
    /// Message-level annotations supplied after construction via
    /// [`set_footer_metadata`](StreamingEncoder::set_footer_metadata).
    /// Merged over the constructor metadata's `_extra_` map when the
    /// footer metadata frame is built, so late-known facts reach the
    /// footer frame that supersedes the header on decode.
    footer_extra: BTreeMap<String, ciborium::Value>,
}

impl<W: Write> StreamingEncoder<W> {
    /// Begin a new streaming message.
    ///
    /// Writes the preamble (with `total_length = 0` for streaming mode)
    /// and a header metadata frame containing the global metadata.
    pub fn new(
        mut writer: W,
        global_meta: &GlobalMetadata,
        options: &EncodeOptions,
    ) -> Result<Self> {
        // Strict-input contract: streaming mode rejects placements it
        // cannot satisfy (`Header`, `Both`).  `Auto` resolves to
        // `Footer` — the only valid placement when the header is
        // written before any data object.
        //
        // Earlier versions silently coerced `create_header_hashes=true`
        // into a footer hash, which made the docs disagree with the
        // code.  The new contract surfaces the mismatch as a typed
        // error at construction time.
        let resolved = options.aggregate_hash.resolved_streaming()?;
        let emit_footer_hash = options.hashing && resolved.emits_footer();

        let mut bytes_written = 0u64;
        write_preamble_and_header(
            &mut writer,
            &mut bytes_written,
            global_meta,
            options.hashing,
            emit_footer_hash,
        )?;

        // Snapshot the thread budget now so that mid-message changes to
        // TENSOGRAM_THREADS don't leak in between write_object calls —
        // one message is deterministic.
        let intra_codec_threads = crate::parallel::resolve_budget(options.threads)?;

        Ok(Self {
            writer,
            object_offsets: Vec::new(),
            object_lengths: Vec::new(),
            hash_entries: Vec::new(),
            completed_objects: Vec::new(),
            bytes_written,
            hashing: options.hashing,
            emit_footer_hash_frame: emit_footer_hash,
            global_meta: global_meta.clone(),
            held_preceder: None,
            preceder_payloads: Vec::new(),
            output_incomplete: false,
            intra_codec_threads,
            parallel_threshold_bytes: options.parallel_threshold_bytes,
            compression_backend: options.compression_backend,
            allow_nan: options.allow_nan,
            allow_inf: options.allow_inf,
            nan_mask_method: options.nan_mask_method.clone(),
            pos_inf_mask_method: options.pos_inf_mask_method.clone(),
            neg_inf_mask_method: options.neg_inf_mask_method.clone(),
            small_mask_threshold_bytes: options.small_mask_threshold_bytes,
            footer_extra: BTreeMap::new(),
        })
    }

    /// Add metadata to the preceder of the next data object.
    ///
    /// The encoder writes a PrecederMetadata frame before every data object.
    /// The keys of `metadata` go into its single `base` entry, beside the
    /// `_reserved_.tensor` the library fills in.  Must be followed by exactly
    /// one [`write_object`](Self::write_object) or
    /// [`write_object_pre_encoded`](Self::write_object_pre_encoded) call
    /// before another `write_preceder` or [`finish`](Self::finish).
    ///
    /// Nothing is written here: the frame goes out with the object, so
    /// [`bytes_written`](Self::bytes_written) does not grow and an error of
    /// the sink shows in the object write.  An object that is refused leaves
    /// the metadata held for the next attempt.
    pub fn write_preceder(&mut self, metadata: BTreeMap<String, ciborium::Value>) -> Result<()> {
        check_output_complete(self.output_incomplete)?;
        if self.held_preceder.is_some() {
            return Err(TensogramError::Framing(
                "write_preceder called twice without an intervening write_object/write_object_pre_encoded".to_string(),
            ));
        }

        // Reject _reserved_ in preceder metadata — this namespace is library-managed
        // and would collide with the encoder's auto-populated _reserved_.tensor.
        if metadata.contains_key(RESERVED_KEY) {
            return Err(TensogramError::Metadata(format!(
                "client code must not write '{RESERVED_KEY}' in preceder metadata; \
                     this field is populated by the library"
            )));
        }

        self.held_preceder = Some(metadata);
        Ok(())
    }

    /// Add message-level annotations to the footer metadata frame.
    ///
    /// Callable at any point before the message is finalised — use it for
    /// facts a producer only learns while encoding (which requested
    /// parameters actually had data, value ranges, counts).  The keys land
    /// in the footer metadata frame's `_extra_` map, overriding
    /// same-named keys from the constructor metadata's `_extra_` (see
    /// `plans/WIRE_FORMAT.md` §6.1).  A reader of the finished message gets
    /// the footer metadata; the constructor's values are only seen while
    /// the stream is unfinished.
    ///
    /// Repeated calls accumulate: each call merges its keys into the
    /// pending map and a repeated key replaces its previous value.  A
    /// nested map is replaced as a whole.
    ///
    /// The pending map is per-message — [`finish_and_reset`] clears it, so
    /// each message in a sequence carries only its own annotations.
    ///
    /// # Errors
    ///
    /// The keys `_reserved_`, `base`, `_extra_` and `extra` name sections of
    /// the message metadata and are refused.  A refused call adds nothing.
    /// After an object write that did not complete, every call is refused.
    ///
    /// ```no_run
    /// # use std::collections::BTreeMap;
    /// # use tensogram::streaming::StreamingEncoder;
    /// # use tensogram::{GlobalMetadata, EncodeOptions};
    /// # let meta = GlobalMetadata::default();
    /// # let mut enc = StreamingEncoder::new(
    /// #     std::io::Cursor::new(Vec::new()), &meta, &EncodeOptions::default()).unwrap();
    /// let mut extra = BTreeMap::new();
    /// extra.insert("written_params".to_string(), ciborium::Value::Integer(7.into()));
    /// enc.set_footer_metadata(extra).unwrap();
    /// let bytes = enc.finish().unwrap().into_inner();
    /// ```
    ///
    /// [`finish_and_reset`]: StreamingEncoder::finish_and_reset
    pub fn set_footer_metadata(&mut self, extra: BTreeMap<String, ciborium::Value>) -> Result<()> {
        check_output_complete(self.output_incomplete)?;
        check_footer_metadata_keys(&extra)?;
        self.footer_extra.extend(extra);
        Ok(())
    }

    /// Encode and write a single data object frame.
    ///
    /// The descriptor's encoding/filter/compression pipeline is applied,
    /// the payload is hashed (if configured), and the frame is written
    /// immediately — no buffering.
    ///
    /// When `EncodeOptions.threads > 0` was passed to
    /// [`StreamingEncoder::new`], the pipeline call may use up to that
    /// many threads internally (axis B).  Axis A is not available in
    /// streaming mode — each `write_object` is a caller-paced event
    /// with no cross-object parallelism opportunity.
    pub fn write_object(&mut self, desc: &DataObjectDescriptor, data: &[u8]) -> Result<()> {
        check_output_complete(self.output_incomplete)?;
        validate_object(desc, data.len())?;

        let num_elements = desc.num_elements()?;

        // Honour the intra-codec thread budget captured at construction.
        // Small-message threshold: if the payload is below the threshold,
        // skip the pool (the overhead would outweigh any codec win).
        let parallel = crate::parallel::should_parallelise(
            self.intra_codec_threads,
            data.len(),
            self.parallel_threshold_bytes,
        );

        // Pre-pipeline substitute-and-mask stage — see
        // [`crate::encode::encode_one_object`] for semantics.
        // `write_object_pre_encoded` treats its input as opaque and
        // bypasses the stage, matching buffered `encode_pre_encoded`.
        let (pipeline_input, mask_set) = substitute_and_mask::substitute_and_mask(
            data,
            desc.dtype,
            desc.byte_order,
            self.allow_nan,
            self.allow_inf,
            parallel,
        )?;
        let intra = if parallel {
            self.intra_codec_threads
        } else {
            0
        };

        // Complete the params up front: the szip settings, and the
        // simple_packing params, computed from the ORIGINAL pre-substitute
        // data when the user left out sp_reference_value /
        // sp_binary_scale_factor.  Must happen BEFORE pipeline config
        // construction because the pipeline reads them.  See the parallel
        // comment in encode::encode_one_object for why we use `data` rather
        // than `pipeline_input`.
        let mut final_desc = desc.clone();
        crate::encode::complete_params(&mut final_desc, data, &mask_set)?;

        let config = crate::encode::build_pipeline_config_with_backend(
            &final_desc,
            num_elements,
            desc.dtype,
            self.compression_backend,
            intra,
        )?;

        let result =
            crate::parallel::run_maybe_pooled(self.intra_codec_threads, parallel, intra, || {
                pipeline::encode_pipeline(pipeline_input.as_ref(), &config)
            })
            .map_err(|e| TensogramError::Encoding(e.to_string()))?;

        crate::szip_offsets::record(&mut final_desc, result.block_offsets.as_deref());

        // Compose the payload region: [encoded_payload][masks...] — see
        // `plans/WIRE_FORMAT.md` §6.5.  When no masks were produced
        // (the common case) this is a zero-cost passthrough.
        let (payload_region, masks_metadata) = crate::encode::compose_payload_region(
            result.encoded_bytes,
            mask_set,
            &self.nan_mask_method,
            &self.pos_inf_mask_method,
            &self.neg_inf_mask_method,
            self.small_mask_threshold_bytes,
        )?;
        if let Some(m) = masks_metadata {
            final_desc.masks = Some(m);
        }

        self.write_object_inner(final_desc, &payload_region)
    }

    /// Write a pre-encoded data object frame directly.
    ///
    /// Unlike [`write_object`](Self::write_object), this method does **not**
    /// run the encoding pipeline — `pre_encoded_bytes` are written to the
    /// stream as-is.  The descriptor must accurately describe the encoding
    /// that was already applied (encoding, filter, compression, params) so
    /// that decoders can reconstruct the original payload.
    ///
    /// The frame has a preceder like one of
    /// [`write_object`](Self::write_object), with which this method can be
    /// freely intermixed.
    ///
    /// # Errors
    ///
    /// Returns an error if the descriptor is invalid or the frame cannot be
    /// written to the underlying writer.
    #[tracing::instrument(skip(self, descriptor, pre_encoded_bytes))]
    pub fn write_object_pre_encoded(
        &mut self,
        descriptor: &DataObjectDescriptor,
        pre_encoded_bytes: &[u8],
    ) -> Result<()> {
        check_output_complete(self.output_incomplete)?;
        validate_object(descriptor, pre_encoded_bytes.len())?;

        let num_elements = descriptor.num_elements()?;

        // Validate descriptor pipeline configuration without encoding.
        let config = build_pipeline_config(descriptor, num_elements, descriptor.dtype)?;

        // Validate szip metadata — same checks as buffered encode_pre_encoded.
        validate_no_szip_offsets_for_non_szip(descriptor)?;
        let encoded_len = encoded_values_len(descriptor, pre_encoded_bytes.len());
        check_szip_stream(descriptor, &config, encoded_len)?;
        let mut final_desc = descriptor.clone();
        crate::szip_offsets::take_given_mark(&mut final_desc)?;

        self.write_object_inner(final_desc, pre_encoded_bytes)
    }

    /// Shared inner implementation for both [`write_object`](Self::write_object) and
    /// [`write_object_pre_encoded`](Self::write_object_pre_encoded).
    ///
    /// Writes the object's preceder and data object frames directly to the
    /// sink and — when a hash algorithm is configured — computes the xxh3-64
    /// digest inline with the payload write.  The payload bytes are therefore
    /// walked exactly once: no intermediate frame buffer is built in memory.
    ///
    /// Updates all bookkeeping and consumes any held preceder.
    fn write_object_inner(
        &mut self,
        final_desc: DataObjectDescriptor,
        encoded_bytes: &[u8],
    ) -> Result<()> {
        let object = EncodedObject {
            descriptor: final_desc,
            encoded_payload: Vec::new(),
        };

        // Everything that can refuse the object happens before the first byte.
        let (cbor_bytes, frame_len, mark_flags) =
            data_object_frame_parts(&object.descriptor, encoded_bytes.len())?;
        let preceder = build_preceder_frame(&object, self.held_preceder.as_ref(), self.hashing)?;
        let start_offset = self.bytes_written + preceder.len() as u64;

        self.output_incomplete = true;
        self.writer.write_all(&preceder)?;
        let inline_digest = write_data_object_frame_hashed(
            &mut self.writer,
            &cbor_bytes,
            frame_len,
            mark_flags,
            encoded_bytes,
            self.hashing,
        )?;
        self.bytes_written = start_offset + frame_len;
        // Align to 8 bytes
        write_padding(&mut self.writer, &mut self.bytes_written)?;
        self.output_incomplete = false;

        // v3: the per-object hash lives in the inline slot of the
        // frame footer (see `plans/WIRE_FORMAT.md` §2.4).  The
        // streaming encoder captures each object's digest in
        // `hash_entries` as it's written so the aggregate
        // `FooterHash` frame can be emitted at `finish()` without
        // a second pass over the payload.
        let hash_entry = inline_digest.map(|d| {
            (
                crate::hash::HASH_ALGORITHM_NAME.to_string(),
                crate::hash::format_xxh3_digest(d),
            )
        });

        self.object_offsets.push(start_offset);
        self.object_lengths.push(frame_len);
        self.hash_entries.push(hash_entry);
        // Retain only the descriptor for footer metadata population.
        // The encoded payload has already been written to the stream;
        // keeping it in memory would negate streaming's memory benefits.
        self.completed_objects.push(object);
        self.preceder_payloads.push(self.held_preceder.take());

        Ok(())
    }

    /// Finalize the streaming message.
    ///
    /// Writes footer frames (hash + index + payload metadata) and the postamble.
    /// Consumes the encoder and returns the underlying writer.
    ///
    /// # Errors
    ///
    /// Refused, with nothing written, while a preceder is held without its
    /// object, or when the message metadata has more `base` entries than
    /// objects were written.  The same holds for the other ways of finishing.
    pub fn finish(mut self) -> Result<W> {
        self.write_footer_frames_and_postamble()?;
        self.writer.flush()?;
        Ok(self.writer)
    }

    /// Write footer frames (optional hash + index + metadata) and the postamble
    /// to the underlying writer.
    ///
    /// This is the shared inner implementation for [`finish`](Self::finish),
    /// [`finish_with_backfill`](StreamingEncoder::finish_with_backfill), and
    /// [`finish_and_reset`](StreamingEncoder::finish_and_reset).  It operates
    /// on `&mut self` so that the specialized `finish_and_reset` variants can
    /// reset the encoder state and write a new preamble without consuming the
    /// encoder.
    ///
    /// After a successful call the accumulated per-message bookkeeping
    /// (`object_offsets`, `object_lengths`) is consumed by the index frame
    /// (via [`std::mem::take`]) and left empty; callers that reset the encoder
    /// must also clear the remaining fields.
    fn write_footer_frames_and_postamble(&mut self) -> Result<()> {
        check_output_complete(self.output_incomplete)?;
        if self.held_preceder.is_some() {
            return Err(TensogramError::Framing(
                "dangling PrecederMetadata: finish called without a following write_object/write_object_pre_encoded"
                    .to_string(),
            ));
        }
        check_base_fits_objects(&self.global_meta, self.completed_objects.len())?;

        let footer_start = self.bytes_written;

        // Footer hash frame — only when the caller opted in via
        // `EncodeOptions.aggregate_hash` (resolved to `Footer` for
        // streaming mode at construction time).  With no objects it is empty,
        // and still there as the preamble flag says.
        if self.emit_footer_hash_frame {
            let algorithm = if self.hashing {
                crate::hash::HASH_ALGORITHM_NAME.to_string()
            } else {
                String::new()
            };
            let hashes: Vec<String> = self
                .hash_entries
                .iter()
                .map(|e| e.as_ref().map(|(_, v)| v.clone()).unwrap_or_default())
                .collect();
            let hash_frame = HashFrame { algorithm, hashes };
            let hash_cbor = metadata::hash_frame_to_cbor(&hash_frame)?;
            let frame_bytes = build_frame(FrameType::FooterHash, 1, 0, &hash_cbor, self.hashing);
            self.writer.write_all(&frame_bytes)?;
            self.bytes_written += frame_bytes.len() as u64;

            write_padding(&mut self.writer, &mut self.bytes_written)?;
        }

        // Footer index frame — `mem::take` moves the vecs out without cloning,
        // leaving empty vecs in `self` (relevant for finish_and_reset callers).
        let index = IndexFrame {
            offsets: std::mem::take(&mut self.object_offsets),
            lengths: std::mem::take(&mut self.object_lengths),
        };
        let index_cbor = metadata::index_to_cbor(&index)?;
        let frame_bytes = build_frame(FrameType::FooterIndex, 1, 0, &index_cbor, self.hashing);
        self.writer.write_all(&frame_bytes)?;
        self.bytes_written += frame_bytes.len() as u64;

        write_padding(&mut self.writer, &mut self.bytes_written)?;

        // Footer metadata frame: updated global metadata with per-object payload entries.
        // The header metadata was written without knowing the objects; here we write
        // a footer metadata frame that supersedes it with payload populated.
        // Preceder payloads and any late message-level annotations are merged in
        // so the footer is complete even for decoders that skip PrecederMetadata
        // frames.
        {
            let meta_cbor = build_footer_metadata_cbor(
                &self.global_meta,
                &self.completed_objects,
                &self.preceder_payloads,
                &self.footer_extra,
            )?;
            let frame_bytes =
                build_frame(FrameType::FooterMetadata, 1, 0, &meta_cbor, self.hashing);
            self.writer.write_all(&frame_bytes)?;
            self.bytes_written += frame_bytes.len() as u64;
            write_padding(&mut self.writer, &mut self.bytes_written)?;
        }

        // Postamble.
        //
        // Streaming mode writes `total_length = 0` by default — the
        // writer is typed `W: Write` and we cannot seek back to
        // rewrite the preamble.  Callers with a seekable sink can
        // opt into back-filling via `finish_with_backfill` (below),
        // which populates both the preamble's and postamble's
        // `total_length` fields.
        let postamble = Postamble {
            first_footer_offset: footer_start,
            total_length: 0,
        };
        let mut postamble_bytes = Vec::with_capacity(POSTAMBLE_SIZE);
        postamble.write_to(&mut postamble_bytes);
        self.writer.write_all(&postamble_bytes)?;
        self.bytes_written += postamble_bytes.len() as u64;

        Ok(())
    }

    /// Returns the number of data objects written so far.
    pub fn object_count(&self) -> usize {
        self.object_offsets.len()
    }

    /// Returns the total bytes written so far.
    pub fn bytes_written(&self) -> u64 {
        self.bytes_written
    }
}

// ── Seekable-sink specialisation ─────────────────────────────────────────────

impl<W: Write + std::io::Seek> StreamingEncoder<W> {
    /// Finalize the streaming message and back-fill the `total_length`
    /// field in both the preamble and postamble (v3 §7 and §9.4).
    ///
    /// Equivalent to [`finish`] but at the end seeks back to the
    /// preamble offset (0) and the postamble's `total_length` slot
    /// (`end_pos - 16`), writing the real message length to both.
    /// Readers can then backward-scan from EOF using the mirrored
    /// length without fallback to forward scanning.
    ///
    /// Use this when the writer backs a seekable sink (file, cursor
    /// over a buffer) — it's a no-op semantic change over
    /// `finish()` but enables O(1) backward scan on the produced
    /// file.
    ///
    /// # Errors
    ///
    /// Returns any I/O error from the underlying writer's `seek`,
    /// `write_all`, or `flush`.
    ///
    /// [`finish`]: StreamingEncoder::finish
    pub fn finish_with_backfill(mut self) -> Result<W> {
        use std::io::SeekFrom;
        self.write_footer_frames_and_postamble()?;

        // Determine the current file position, which equals the full
        // message length after the footer + postamble have been written.
        let end_pos = self.writer.stream_position()?;
        let total_length = end_pos;

        // Back-fill the preamble's total_length (bytes 16..24).
        self.writer.seek(SeekFrom::Start(16))?;
        self.writer.write_all(&total_length.to_be_bytes())?;

        // Back-fill the postamble's total_length (second u64 field,
        // located at `end - 16 .. end - 8`; the trailing 8 bytes are
        // the END_MAGIC).
        self.writer.seek(SeekFrom::Start(end_pos - 16))?;
        self.writer.write_all(&total_length.to_be_bytes())?;

        // Seek back to EOF so the returned writer matches
        // `finish()`'s post-condition (cursor at the very end).
        self.writer.seek(SeekFrom::Start(end_pos))?;
        self.writer.flush()?;
        Ok(self.writer)
    }
}

// ── In-memory cursor specialisation — finish_and_reset ───────────────────────

impl StreamingEncoder<std::io::Cursor<Vec<u8>>> {
    /// Finalise the current message and immediately begin the next one.
    ///
    /// Returns the wire bytes of the completed message (streaming mode:
    /// `total_length = 0` in both preamble and postamble, matching the
    /// [`finish`](StreamingEncoder::finish) contract).
    ///
    /// The encoder's accumulated per-message state is cleared and a fresh
    /// preamble + header metadata frame are written so the same encoder
    /// object is immediately ready for the next sequence of
    /// [`write_object`](StreamingEncoder::write_object) calls.
    ///
    /// This is semantically equivalent to:
    /// ```no_run
    /// # use tensogram::streaming::StreamingEncoder;
    /// # use tensogram::{GlobalMetadata, EncodeOptions};
    /// # let meta = GlobalMetadata::default();
    /// # let opts = EncodeOptions::default();
    /// # let mut enc = StreamingEncoder::new(
    /// #     std::io::Cursor::new(Vec::new()), &meta, &opts).unwrap();
    /// let bytes: Vec<u8> = enc.finish().unwrap().into_inner();
    /// enc = StreamingEncoder::new(
    ///     std::io::Cursor::new(Vec::new()), &meta, &opts).unwrap();
    /// ```
    /// but without re-allocating the encoder object.
    ///
    /// # Errors
    ///
    /// Returns [`TensogramError::Framing`] if a
    /// [`write_preceder`](StreamingEncoder::write_preceder) call has no
    /// corresponding [`write_object`](StreamingEncoder::write_object)
    /// (dangling preceder), and [`TensogramError::Metadata`] if the message
    /// metadata has more `base` entries than objects were written.  Nothing
    /// is written then, and the encoder takes the missing objects.
    pub fn finish_and_reset(&mut self) -> Result<Vec<u8>> {
        self.write_footer_frames_and_postamble()?;
        self.writer.flush()?;
        let finished_bytes = self.writer.get_ref().clone();
        self.reset_message_state()?;
        Ok(finished_bytes)
    }

    /// Finalise the current message with back-filled length fields and
    /// immediately begin the next one.
    ///
    /// Like [`finish_and_reset`](Self::finish_and_reset) but patches
    /// `total_length` in both the preamble (byte offset 16) and the
    /// postamble (byte offset `end - 16`) before returning the bytes,
    /// satisfying the backward-locatability invariant from wire-format §7.
    ///
    /// Readers can then O(1) backward-scan the concatenated output produced
    /// by repeated `finish_and_reset_with_backfill` calls; use this variant
    /// when the multi-message sequence must support the bidirectional remote
    /// walker.
    ///
    /// # Errors
    ///
    /// As [`finish_and_reset`](Self::finish_and_reset).
    pub fn finish_and_reset_with_backfill(&mut self) -> Result<Vec<u8>> {
        use std::io::{Seek, SeekFrom};
        self.write_footer_frames_and_postamble()?;

        // Back-fill total_length in preamble and postamble.
        let end_pos = self.writer.stream_position()?;
        let total_length = end_pos;
        self.writer.seek(SeekFrom::Start(16))?;
        self.writer.write_all(&total_length.to_be_bytes())?;
        self.writer.seek(SeekFrom::Start(end_pos - 16))?;
        self.writer.write_all(&total_length.to_be_bytes())?;
        self.writer.seek(SeekFrom::Start(end_pos))?;
        self.writer.flush()?;

        let finished_bytes = self.writer.get_ref().clone();
        self.reset_message_state()?;
        Ok(finished_bytes)
    }

    /// Clear all per-message accumulated state and write a fresh preamble +
    /// header metadata frame so the encoder is ready for the next message.
    fn reset_message_state(&mut self) -> Result<()> {
        // Replace the cursor with a fresh empty buffer.
        self.writer = std::io::Cursor::new(Vec::new());
        // Clear per-message bookkeeping.  object_offsets and object_lengths
        // were already consumed by write_footer_frames_and_postamble via
        // mem::take, but we clear them defensively.
        self.object_offsets.clear();
        self.object_lengths.clear();
        self.hash_entries.clear();
        self.completed_objects.clear();
        self.held_preceder = None;
        self.preceder_payloads.clear();
        self.output_incomplete = false;
        self.footer_extra.clear();
        self.bytes_written = 0;
        // Snapshot fields that cannot be borrowed while self.writer is mutably
        // borrowed by write_preamble_and_header.
        let global_meta = self.global_meta.clone();
        let hashing = self.hashing;
        let emit_footer_hash_frame = self.emit_footer_hash_frame;
        write_preamble_and_header(
            &mut self.writer,
            &mut self.bytes_written,
            &global_meta,
            hashing,
            emit_footer_hash_frame,
        )
    }
}

// ── Helpers ──────────────────────────────────────────────────────────────────

/// Refuse to go on once an object write has left the output incomplete.
pub(crate) fn check_output_complete(output_incomplete: bool) -> Result<()> {
    if output_incomplete {
        return Err(TensogramError::Framing(
            "an earlier object write did not complete, so the output ends inside it; \
             the encoder cannot be used any further"
                .to_string(),
        ));
    }
    Ok(())
}

/// Refuse to finish a stream whose message metadata has more `base` entries
/// than objects were written: the footer metadata frame holds one per
/// object, so the surplus would be dropped.  Buffered encoding refuses the
/// same.
pub(crate) fn check_base_fits_objects(meta: &GlobalMetadata, objects: usize) -> Result<()> {
    if meta.base.len() > objects {
        return Err(TensogramError::Metadata(format!(
            "metadata base has {} entries but the stream has {objects} data objects; \
             extra base entries would be discarded",
            meta.base.len()
        )));
    }
    Ok(())
}

/// The PrecederMetadata frame of `object`, with its alignment padding: one
/// `base` entry holding the caller's keys and `_reserved_.tensor`.
pub(crate) fn build_preceder_frame(
    object: &EncodedObject,
    caller_keys: Option<&BTreeMap<String, ciborium::Value>>,
    hashing: bool,
) -> Result<Vec<u8>> {
    let mut base = vec![caller_keys.cloned().unwrap_or_default()];
    populate_base_entries(&mut base, std::slice::from_ref(object));
    let cbor = metadata::global_metadata_to_cbor(&GlobalMetadata {
        base,
        ..Default::default()
    })?;
    let mut frame = build_frame(FrameType::PrecederMetadata, 1, 0, &cbor, hashing);
    frame.resize(frame.len().next_multiple_of(8), 0);
    Ok(frame)
}

/// Refuse footer metadata keys that name a section of the message metadata.
///
/// Stored under `_extra_` they would not mean what they say: a caller who
/// passes `{"_extra_": {...}}`, the shape the constructors take, would get
/// the annotations one level too deep.
pub(crate) fn check_footer_metadata_keys(extra: &BTreeMap<String, ciborium::Value>) -> Result<()> {
    for key in [RESERVED_KEY, "base", "_extra_", "extra"] {
        if extra.contains_key(key) {
            return Err(TensogramError::Metadata(format!(
                "'{key}' cannot be a footer metadata key: it names a section of the message \
                 metadata; give each annotation as a key of its own"
            )));
        }
    }
    Ok(())
}

/// Build the CBOR payload of the `FooterMetadata` frame.
///
/// Shared by the sync [`StreamingEncoder`] and the async
/// [`crate::streaming_async::AsyncStreamingEncoder`] so the footer-frame
/// merge rules have one implementation:
///
/// - per-object payload entries are populated from the completed objects;
/// - `_reserved_` provenance is stamped;
/// - preceder payloads override `base[i]` keys (preceder wins);
/// - `footer_extra` overrides `_extra_` keys from the constructor metadata.
///
/// The footer frame supersedes the header metadata frame on decode, so the
/// last of these rules is what lets a producer finalise a provisional
/// header annotation (`plans/WIRE_FORMAT.md` §6.1).
pub(crate) fn build_footer_metadata_cbor(
    global_meta: &GlobalMetadata,
    completed_objects: &[EncodedObject],
    preceder_payloads: &[Option<BTreeMap<String, ciborium::Value>>],
    footer_extra: &BTreeMap<String, ciborium::Value>,
) -> Result<Vec<u8>> {
    let mut enriched_meta = global_meta.clone();
    populate_base_entries(&mut enriched_meta.base, completed_objects);
    populate_reserved_provenance(&mut enriched_meta.reserved);

    // preceder_payloads is aligned 1:1 with completed_objects by the
    // write_preceder/write_object bookkeeping, so the lengths must match.
    if preceder_payloads.len() != completed_objects.len() {
        return Err(TensogramError::Framing(format!(
            "internal: preceder_payloads ({}) out of sync with completed_objects ({})",
            preceder_payloads.len(),
            completed_objects.len()
        )));
    }
    for (i, prec) in preceder_payloads.iter().enumerate() {
        if let Some(prec_map) = prec
            && i < enriched_meta.base.len()
        {
            for (k, v) in prec_map {
                enriched_meta.base[i].insert(k.clone(), v.clone());
            }
        }
    }

    // Message-level annotations learnt during encoding win over the
    // constructor's `_extra_` on key conflict.
    for (k, v) in footer_extra {
        enriched_meta.extra.insert(k.clone(), v.clone());
    }

    metadata::global_metadata_to_cbor(&enriched_meta)
}

/// Write the streaming-mode preamble (`total_length = 0`) and the
/// `HeaderMetadata` frame to `writer`, updating `bytes_written` accordingly.
///
/// Extracted from [`StreamingEncoder::new`] so it can also be called by
/// [`StreamingEncoder::reset_message_state`] to begin a fresh message after
/// [`StreamingEncoder::finish_and_reset`].
fn write_preamble_and_header<W: Write>(
    writer: &mut W,
    bytes_written: &mut u64,
    global_meta: &GlobalMetadata,
    hashing: bool,
    emit_footer_hash_frame: bool,
) -> Result<()> {
    let (preamble_bytes, frame_bytes) =
        build_preamble_and_header_bytes(global_meta, hashing, emit_footer_hash_frame)?;
    writer.write_all(&preamble_bytes)?;
    *bytes_written += preamble_bytes.len() as u64;
    writer.write_all(&frame_bytes)?;
    *bytes_written += frame_bytes.len() as u64;
    write_padding(writer, bytes_written)?;
    Ok(())
}

/// Build the streaming-mode preamble + `HeaderMetadata` frame bytes.
///
/// Returns `(preamble_bytes, header_frame_bytes)`.  Shared by the sync
/// [`StreamingEncoder`] and the async
/// [`crate::streaming_async::AsyncStreamingEncoder`] so both produce
/// byte-identical output.
pub(crate) fn build_preamble_and_header_bytes(
    global_meta: &GlobalMetadata,
    hashing: bool,
    emit_footer_hash_frame: bool,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let meta_cbor = metadata::global_metadata_to_cbor(global_meta)?;

    // Streaming preamble: total_length=0 signals unknown length at write time.
    // PRECEDER_METADATA: the encoder writes a preceder before every data
    // object.
    let mut flags = MessageFlags::default();
    flags.set(MessageFlags::HEADER_METADATA);
    flags.set(MessageFlags::FOOTER_METADATA);
    flags.set(MessageFlags::FOOTER_INDEX);
    flags.set(MessageFlags::PRECEDER_METADATA);
    if hashing {
        // v3: HASHES_PRESENT signals per-frame inline hash slots
        // are populated; set whenever hashing is enabled.
        flags.set(MessageFlags::HASHES_PRESENT);
        if emit_footer_hash_frame {
            flags.set(MessageFlags::FOOTER_HASHES);
        }
    }

    let preamble = Preamble {
        version: crate::wire::WIRE_VERSION,
        flags,
        reserved: 0,
        total_length: 0,
    };
    let preamble_bytes = preamble_to_bytes(&preamble);
    let frame_bytes = build_frame(FrameType::HeaderMetadata, 1, 0, &meta_cbor, hashing);
    Ok((preamble_bytes, frame_bytes))
}

fn preamble_to_bytes(preamble: &Preamble) -> Vec<u8> {
    let mut out = Vec::with_capacity(PREAMBLE_SIZE);
    preamble.write_to(&mut out);
    out
}

/// Number of zero-padding bytes needed to align `bytes_written` to an
/// 8-byte boundary.  Used by the async sibling's padding helper; the
/// sync side here uses [`write_padding`] directly with a static
/// `ZERO_PAD` slice.  Gated on the async feature so default-feature
/// clippy doesn't flag it as dead code.
#[cfg(feature = "async")]
pub(crate) const fn padding_for(bytes_written: u64) -> usize {
    (8 - (bytes_written as usize % 8)) % 8
}

/// Build a non-data-object frame on the wire (v3).
///
/// Layout: `[frame header 16][payload][hash u64][ENDF]` — the
/// 12-byte common tail `[hash][ENDF]` is appended automatically.
/// When `hashing` is true, the frame header gains the
/// [`FrameFlags::HASH_PRESENT`] bit and the slot holds the
/// xxh3-64 digest of `payload` (including any legitimate zero
/// digest).  When false, the flag bit is clear and the slot is
/// written as zero by convention; readers must dispatch on the
/// per-frame flag rather than inspecting the slot value.
pub(crate) fn build_frame(
    frame_type: FrameType,
    version: u16,
    flags: u16,
    payload: &[u8],
    hashing: bool,
) -> Vec<u8> {
    debug_assert!(
        !frame_type.is_data_object(),
        "streaming::build_frame is for non-data-object frames only"
    );
    let total_length = (FRAME_HEADER_SIZE + payload.len() + FRAME_COMMON_FOOTER_SIZE) as u64;
    let header_flags = if hashing {
        flags | FrameFlags::HASH_PRESENT
    } else {
        flags & !FrameFlags::HASH_PRESENT
    };
    let fh = FrameHeader {
        frame_type,
        version,
        flags: header_flags,
        total_length,
    };
    let mut out = Vec::with_capacity(total_length as usize);
    fh.write_to(&mut out);
    out.extend_from_slice(payload);

    // Inline hash slot (8 bytes); see frame doc-comment above and
    // `plans/WIRE_FORMAT.md` §2.5 for the slot/flag contract.
    let hash_value: u64 = if hashing {
        xxhash_rust::xxh3::xxh3_64(payload)
    } else {
        0
    };
    out.extend_from_slice(&hash_value.to_be_bytes());
    out.extend_from_slice(FRAME_END);
    out
}

const ZERO_PAD: [u8; 7] = [0; 7];

fn write_padding(writer: &mut impl Write, bytes_written: &mut u64) -> std::io::Result<()> {
    let pad = (8 - (*bytes_written as usize % 8)) % 8;
    if pad > 0 {
        writer.write_all(&ZERO_PAD[..pad])?;
        *bytes_written += pad as u64;
    }
    Ok(())
}

/// The CBOR descriptor of a data object frame, the frame's `total_length` and
/// the header flags that stand for the descriptor's marks, worked out before
/// any byte of it is written.
///
/// # Errors
///
/// * [`TensogramError::Framing`] if `total_length` would overflow `u64`.
/// * [`TensogramError::Metadata`] if CBOR serialisation fails.
fn data_object_frame_parts(
    descriptor: &DataObjectDescriptor,
    payload_len: usize,
) -> Result<(Vec<u8>, u64, u16)> {
    use crate::wire::DATA_OBJECT_FOOTER_SIZE;

    // Serialise the CBOR descriptor up front — in v3 its length is
    // deterministic (no hash placeholder needed).
    let (stored, mark_flags) = crate::szip_offsets::split_mark(descriptor);
    let cbor_bytes = metadata::object_descriptor_to_cbor(&stored)?;
    let cbor_len = cbor_bytes.len();

    // Compute `total_length` with checked arithmetic.  An overflow
    // (only reachable on pathological 32-bit inputs) becomes a
    // clean `TensogramError::Framing` before any bytes are written.
    let total_length = (FRAME_HEADER_SIZE as u64)
        .checked_add(cbor_len as u64)
        .and_then(|n| n.checked_add(payload_len as u64))
        .and_then(|n| n.checked_add(DATA_OBJECT_FOOTER_SIZE as u64))
        .ok_or_else(|| {
            TensogramError::Framing(format!(
                "data object frame total_length overflows u64 \
                 (payload {payload_len} bytes, CBOR {cbor_len} bytes, \
                 framing {} bytes)",
                FRAME_HEADER_SIZE + DATA_OBJECT_FOOTER_SIZE
            ))
        })?;
    Ok((cbor_bytes, total_length, mark_flags))
}

/// Write a data object frame directly to `writer` while optionally hashing
/// the payload in a single pass.
///
/// This is the streaming equivalent of
/// [`crate::framing::encode_data_object_frame`], but instead of allocating a
/// `Vec<u8>` for the whole frame it streams pieces straight to the sink.
/// When `hashing` is true, the payload is fed to an `Xxh3Default` hasher in
/// 64 KiB chunks as it is written, so the payload is walked exactly once
/// end-to-end.
///
/// v3 frame layout (always `CBOR_AFTER_PAYLOAD`):
///
/// ```text
/// [FrameHeader 16B][Payload][CBOR][cbor_offset 8B][hash 8B][ENDF 4B]
/// ```
///
/// `cbor_bytes`, `total_length` and `mark_flags` come from
/// [`data_object_frame_parts`].
///
/// The inline hash slot is populated with the xxh3-64 digest of the
/// frame *body* (`payload + CBOR` in this layout — the hash scope
/// excludes the 16-byte header and the 20-byte type-specific
/// footer; see `plans/WIRE_FORMAT.md` §2.4).  In v3 the descriptor
/// no longer carries a `hash` field, so there is no CBOR-length
/// placeholder dance — the CBOR length is known exactly up front.
///
/// # Returns
///
/// The raw xxh3-64 digest installed in the inline slot (or `None` when
/// `hashing` is false).  The `total_length` bytes written exclude any
/// trailing 8-byte alignment padding, which is the caller's
/// responsibility.
///
/// # Errors
///
/// [`TensogramError::Io`] on any `writer` failure — partial writes may
/// already be on the sink.
fn write_data_object_frame_hashed<W: Write>(
    writer: &mut W,
    cbor_bytes: &[u8],
    total_length: u64,
    mark_flags: u16,
    payload: &[u8],
    hashing: bool,
) -> Result<Option<u64>> {
    use crate::wire::{DataObjectFlags, FRAME_END};

    let payload_len = payload.len();

    // ── 1) Frame header ──────────────────────────────────────────────
    //
    // v3 emits `NTensorFrame` (type 9).  Bit 0 = CBOR_AFTER_PAYLOAD
    // (always set — streaming layout puts payload first).  Bit 2 =
    // SZIP_OFFSETS_EXACT, part of `mark_flags`.  Bit 1 =
    // HASH_PRESENT, set when `hashing` is true so a reader can
    // identify the slot's contents from the frame header alone
    // without consulting the message preamble.
    let mut header_flags = DataObjectFlags::CBOR_AFTER_PAYLOAD | mark_flags;
    if hashing {
        header_flags |= FrameFlags::HASH_PRESENT;
    }
    let mut header_bytes = Vec::with_capacity(FRAME_HEADER_SIZE);
    FrameHeader {
        frame_type: FrameType::NTensorFrame,
        version: 1,
        flags: header_flags,
        total_length,
    }
    .write_to(&mut header_bytes);
    writer.write_all(&header_bytes)?;

    // ── 2) Payload — single walk, hashing inline in 64 KiB chunks ────
    //
    // The inline hash covers the frame *body* = payload + CBOR
    // (v3 §2.4).  We hash the payload chunks as we write them and
    // then fold the CBOR bytes into the same hasher in step 3.
    const CHUNK: usize = 64 * 1024;
    let mut inline_hasher: Option<xxhash_rust::xxh3::Xxh3Default> =
        hashing.then(xxhash_rust::xxh3::Xxh3Default::new);
    let mut offset = 0;
    while offset < payload_len {
        let end = (offset + CHUNK).min(payload_len);
        let chunk = &payload[offset..end];
        if let Some(h) = &mut inline_hasher {
            h.update(chunk);
        }
        writer.write_all(chunk)?;
        offset = end;
    }

    // ── 3) CBOR descriptor — written, then folded into the hash ─────
    writer.write_all(cbor_bytes)?;
    if let Some(h) = &mut inline_hasher {
        h.update(cbor_bytes);
    }

    // ── 4) cbor_offset — NOT part of the hash scope ─────────────────
    let cbor_offset = (FRAME_HEADER_SIZE + payload_len) as u64;
    writer.write_all(&cbor_offset.to_be_bytes())?;

    // ── 5) hash slot (8 bytes) ──────────────────────────────────────
    //
    // Finalised digest of the body (payload + CBOR).  When hashing
    // is disabled the slot is zero-filled; readers distinguish
    // via the preamble-level HASHES_PRESENT flag.
    let digest = inline_hasher.as_mut().map(|h| h.digest());
    let hash_slot = digest.unwrap_or(0);
    writer.write_all(&hash_slot.to_be_bytes())?;

    // ── 6) ENDF terminator ──────────────────────────────────────────
    writer.write_all(FRAME_END)?;

    Ok(digest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Dtype;
    use crate::decode::{DecodeOptions, decode};
    use crate::encode::{EncodeOptions, encode};
    use crate::types::{ByteOrder, DataObjectDescriptor};
    use std::collections::BTreeMap;

    fn make_descriptor(shape: Vec<u64>) -> DataObjectDescriptor {
        let ndim = shape.len() as u64;
        let mut strides = vec![0u64; shape.len()];
        if !shape.is_empty() {
            strides[shape.len() - 1] = 1;
            for i in (0..shape.len() - 1).rev() {
                strides[i] = strides[i + 1] * shape[i + 1];
            }
        }
        DataObjectDescriptor {
            obj_type: "ntensor".to_string(),
            ndim,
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

    #[test]
    fn streaming_single_object_round_trip() {
        let meta = GlobalMetadata::default();
        let desc = make_descriptor(vec![4]);
        let data = vec![0u8; 4 * 4];

        // Streaming encode
        let buf = Vec::new();
        let mut enc = StreamingEncoder::new(buf, &meta, &EncodeOptions::default()).unwrap();
        enc.write_object(&desc, &data).unwrap();
        let result = enc.finish().unwrap();

        // Decode should succeed
        let (_decoded_meta, objects) = decode(&result, &DecodeOptions::default()).unwrap();
        assert_eq!(objects.len(), 1);
        assert_eq!(objects[0].1, data);
    }

    #[test]
    fn streaming_multi_object_round_trip() {
        let meta = GlobalMetadata::default();
        let desc1 = make_descriptor(vec![4]);
        let desc2 = make_descriptor(vec![8]);
        let data1 = vec![1u8; 4 * 4];
        let data2 = vec![2u8; 8 * 4];

        let buf = Vec::new();
        let mut enc = StreamingEncoder::new(buf, &meta, &EncodeOptions::default()).unwrap();
        enc.write_object(&desc1, &data1).unwrap();
        enc.write_object(&desc2, &data2).unwrap();
        assert_eq!(enc.object_count(), 2);
        let result = enc.finish().unwrap();

        let (_, objects) = decode(&result, &DecodeOptions::default()).unwrap();
        assert_eq!(objects.len(), 2);
        assert_eq!(objects[0].1, data1);
        assert_eq!(objects[1].1, data2);
    }

    #[test]
    fn streaming_matches_buffered_single_object() {
        let meta = GlobalMetadata::default();
        let desc = make_descriptor(vec![4]);
        let data = vec![42u8; 4 * 4];
        let options = EncodeOptions {
            hashing: true,
            ..Default::default()
        };

        // Buffered encode
        let buffered = encode(&meta, &[(&desc, &data)], &options).unwrap();
        let (_buf_meta, buf_objects) = decode(&buffered, &DecodeOptions::default()).unwrap();

        // Streaming encode
        let buf = Vec::new();
        let mut enc = StreamingEncoder::new(buf, &meta, &options).unwrap();
        enc.write_object(&desc, &data).unwrap();
        let streamed = enc.finish().unwrap();
        let (_str_meta, str_objects) = decode(&streamed, &DecodeOptions::default()).unwrap();

        // Data must match (wire bytes may differ due to header vs footer layout).
        assert_eq!(buf_objects.len(), str_objects.len());
        assert_eq!(buf_objects[0].0.shape, str_objects[0].0.shape);
        assert_eq!(buf_objects[0].0.dtype, str_objects[0].0.dtype);
        assert_eq!(buf_objects[0].1, str_objects[0].1);
        // v3: per-object hash lives in the frame footer's inline
        // slot, not the CBOR descriptor.  Phase 6 adds a slot-level
        // cross-check between the two encoders here.
    }

    /// After a streaming encode with hashing enabled, every frame
    /// in the message must carry a non-zero inline hash slot that
    /// matches `xxh3-64` of the frame body.  Pinned via
    /// [`crate::hash::verify_frame_hash`] which is also the
    /// validator's fast-path check.
    #[test]
    fn streaming_hash_verification() {
        use crate::framing::{decode_message, scan};
        use crate::hash::verify_frame_hash;
        use crate::wire::{FrameHeader, MessageFlags, Preamble};

        let meta = GlobalMetadata::default();
        let desc = make_descriptor(vec![4]);
        let data = vec![42u8; 4 * 4];
        let options = EncodeOptions {
            hashing: true,
            ..Default::default()
        };

        let mut enc = StreamingEncoder::new(Vec::new(), &meta, &options).unwrap();
        enc.write_object(&desc, &data).unwrap();
        let wire = enc.finish().unwrap();

        // HASHES_PRESENT must be set in the preamble.
        let preamble = Preamble::read_from(&wire).unwrap();
        assert!(
            preamble.flags.has(MessageFlags::HASHES_PRESENT),
            "streaming encode with hash_algorithm=Some must set HASHES_PRESENT"
        );

        // Verify every frame's inline hash slot against the body.
        let messages = scan(&wire);
        assert_eq!(messages.len(), 1);
        let (offset, len) = messages[0];
        let msg = &wire[offset..offset + len];
        let decoded = decode_message(msg).unwrap();

        for (_, _, _, frame_offset) in &decoded.objects {
            let frame = &msg[*frame_offset..];
            let fh = FrameHeader::read_from(frame).unwrap();
            let frame_bytes = &frame[..fh.total_length as usize];
            verify_frame_hash(frame_bytes, fh.frame_type, None)
                .expect("streaming data-object inline hash must verify");
        }
    }

    #[test]
    fn streaming_no_objects() {
        let meta = GlobalMetadata::default();
        let options = EncodeOptions {
            hashing: false,
            ..Default::default()
        };

        let buf = Vec::new();
        let enc = StreamingEncoder::new(buf, &meta, &options).unwrap();
        assert_eq!(enc.object_count(), 0);
        let result = enc.finish().unwrap();

        let (_decoded_meta, objects) = decode(&result, &DecodeOptions::default()).unwrap();
        assert_eq!(objects.len(), 0);
    }

    /// Threads budget on `StreamingEncoder` must not change the encoded
    /// payload for transparent pipelines.  This locks in the pass-3
    /// consistency: axis-B dispatch inside `write_object` is opt-in and
    /// transparent-codec output is byte-identical across thread counts.
    #[test]
    fn streaming_threads_byte_identical_transparent() {
        let meta = GlobalMetadata::default();
        // One large object — 200 KiB — above the 64 KiB default threshold.
        let desc = make_descriptor(vec![50_000]);
        let data: Vec<u8> = (0..50_000)
            .flat_map(|i| (250.0f32 + (i as f32).sin() * 30.0).to_ne_bytes())
            .collect();

        let mk = |threads: u32| -> Vec<u8> {
            let buf = Vec::new();
            let opts = EncodeOptions {
                threads,
                parallel_threshold_bytes: Some(0), // force parallel
                ..Default::default()
            };
            let mut enc = StreamingEncoder::new(buf, &meta, &opts).unwrap();
            enc.write_object(&desc, &data).unwrap();
            enc.finish().unwrap()
        };

        // Compare encoded payload bytes (ignore provenance).
        let payloads = |buf: &[u8]| -> Vec<Vec<u8>> {
            crate::framing::decode_message(buf)
                .unwrap()
                .objects
                .iter()
                .map(|(_, p, _, _)| p.to_vec())
                .collect()
        };

        let baseline = mk(0);
        let payloads_baseline = payloads(&baseline);

        for t in [1u32, 2, 4, 8] {
            let got = mk(t);
            assert_eq!(
                payloads_baseline,
                payloads(&got),
                "streaming threads={t} payload must match sequential"
            );
        }
    }

    /// The two zstd implementations compress the same input to different
    /// bytes, so the payload shows which one ran.
    #[cfg(all(feature = "zstd", feature = "zstd-pure"))]
    #[test]
    fn streaming_payload_comes_from_the_requested_backend() {
        use crate::CompressionBackend;

        let meta = GlobalMetadata::default();
        let mut desc = make_descriptor(vec![4096]);
        desc.compression = "zstd".to_string();
        let data: Vec<u8> = (0..4096u32)
            .flat_map(|i| ((i % 97) as f32).to_ne_bytes())
            .collect();
        let payload = |message: &[u8]| {
            crate::framing::decode_message(message).unwrap().objects[0]
                .1
                .to_vec()
        };

        let mut seen = Vec::new();
        for compression_backend in [CompressionBackend::Ffi, CompressionBackend::Pure] {
            let options = EncodeOptions {
                compression_backend,
                ..Default::default()
            };
            let buffered = payload(&encode(&meta, &[(&desc, &data)], &options).unwrap());

            let mut enc = StreamingEncoder::new(Vec::new(), &meta, &options).unwrap();
            enc.write_object(&desc, &data).unwrap();
            let streamed = payload(&enc.finish().unwrap());

            assert_eq!(streamed, buffered, "{compression_backend:?}");
            seen.push(buffered);
        }
        assert_ne!(
            seen[0], seen[1],
            "the input must tell the implementations apart"
        );
    }

    #[test]
    fn streaming_with_metadata() {
        let mut extra = BTreeMap::new();
        extra.insert(
            "centre".to_string(),
            ciborium::Value::Text("ecmwf".to_string()),
        );
        let meta = GlobalMetadata {
            extra,
            ..Default::default()
        };

        let desc = make_descriptor(vec![4]);
        let data = vec![0u8; 4 * 4];

        let buf = Vec::new();
        let mut enc = StreamingEncoder::new(buf, &meta, &EncodeOptions::default()).unwrap();
        enc.write_object(&desc, &data).unwrap();
        let result = enc.finish().unwrap();

        let (decoded_meta, _) = decode(&result, &DecodeOptions::default()).unwrap();
        assert_eq!(
            decoded_meta.extra.get("centre"),
            Some(&ciborium::Value::Text("ecmwf".to_string()))
        );
    }

    // ── PrecederMetadata tests ───────────────────────────────────────────

    #[test]
    fn streaming_preceder_round_trip() {
        let meta = GlobalMetadata::default();
        let desc = make_descriptor(vec![4]);
        let data = vec![42u8; 4 * 4];

        let mut prec = BTreeMap::new();
        prec.insert(
            "mars".to_string(),
            ciborium::Value::Map(vec![(
                ciborium::Value::Text("param".to_string()),
                ciborium::Value::Text("2t".to_string()),
            )]),
        );

        let buf = Vec::new();
        let mut enc = StreamingEncoder::new(buf, &meta, &EncodeOptions::default()).unwrap();
        enc.write_preceder(prec).unwrap();
        enc.write_object(&desc, &data).unwrap();
        let result = enc.finish().unwrap();

        let (decoded_meta, objects) = decode(&result, &DecodeOptions::default()).unwrap();
        assert_eq!(objects.len(), 1);
        assert_eq!(objects[0].1, data);

        // Preceder mars keys should be in base[0]
        let mars = decoded_meta.base[0].get("mars");
        assert!(mars.is_some(), "mars key should be in base[0]");
    }

    #[test]
    fn streaming_preceder_wins_over_footer() {
        // Pre-populate global_meta.base[0] with a value — the preceder
        // should override it after decode.
        let mut footer_base = BTreeMap::new();
        footer_base.insert(
            "source".to_string(),
            ciborium::Value::Text("footer".to_string()),
        );
        let meta = GlobalMetadata {
            base: vec![footer_base],
            ..Default::default()
        };

        let mut prec = BTreeMap::new();
        prec.insert(
            "source".to_string(),
            ciborium::Value::Text("preceder".to_string()),
        );

        let desc = make_descriptor(vec![4]);
        let data = vec![0u8; 4 * 4];

        let buf = Vec::new();
        let mut enc = StreamingEncoder::new(buf, &meta, &EncodeOptions::default()).unwrap();
        enc.write_preceder(prec).unwrap();
        enc.write_object(&desc, &data).unwrap();
        let result = enc.finish().unwrap();

        let (decoded_meta, _) = decode(&result, &DecodeOptions::default()).unwrap();
        let source = decoded_meta.base[0].get("source").and_then(|v| match v {
            ciborium::Value::Text(s) => Some(s.as_str()),
            _ => None,
        });
        assert_eq!(source, Some("preceder"), "preceder should win over footer");
    }

    #[test]
    fn streaming_consecutive_preceder_error() {
        let meta = GlobalMetadata::default();
        let buf = Vec::new();
        let mut enc = StreamingEncoder::new(buf, &meta, &EncodeOptions::default()).unwrap();

        enc.write_preceder(BTreeMap::new()).unwrap();
        let result = enc.write_preceder(BTreeMap::new());
        assert!(
            result.is_err(),
            "two write_preceder calls without intervening write_object should fail"
        );
    }

    #[test]
    fn streaming_dangling_preceder_error() {
        let meta = GlobalMetadata::default();
        let buf = Vec::new();
        let mut enc = StreamingEncoder::new(buf, &meta, &EncodeOptions::default()).unwrap();

        enc.write_preceder(BTreeMap::new()).unwrap();
        let result = enc.finish();
        assert!(
            result.is_err(),
            "finish with a dangling preceder should fail"
        );
    }

    #[test]
    fn streaming_mixed_objects_with_and_without_preceders() {
        let meta = GlobalMetadata::default();
        let desc0 = make_descriptor(vec![4]);
        let desc1 = make_descriptor(vec![8]);
        let data0 = vec![1u8; 4 * 4];
        let data1 = vec![2u8; 8 * 4];

        let mut prec = BTreeMap::new();
        prec.insert(
            "note".to_string(),
            ciborium::Value::Text("only for obj 0".to_string()),
        );

        let buf = Vec::new();
        let mut enc = StreamingEncoder::new(buf, &meta, &EncodeOptions::default()).unwrap();
        // Object 0: with preceder
        enc.write_preceder(prec).unwrap();
        enc.write_object(&desc0, &data0).unwrap();
        // Object 1: without preceder
        enc.write_object(&desc1, &data1).unwrap();
        let result = enc.finish().unwrap();

        let (decoded_meta, objects) = decode(&result, &DecodeOptions::default()).unwrap();
        assert_eq!(objects.len(), 2);
        assert_eq!(objects[0].1, data0);
        assert_eq!(objects[1].1, data1);

        // base[0] should have preceder entry
        assert!(decoded_meta.base[0].contains_key("note"));
        // base[1] should NOT have it
        assert!(!decoded_meta.base[1].contains_key("note"));
    }

    #[test]
    fn streaming_preceder_metadata_preservation() {
        // Verify application metadata from preceder survives the full
        // encode → footer-merge → decode → preceder-merge path.
        let meta = GlobalMetadata::default();
        let desc = make_descriptor(vec![2]);
        let data = vec![0u8; 2 * 4];

        let mut prec = BTreeMap::new();
        prec.insert("units".to_string(), ciborium::Value::Text("K".to_string()));
        prec.insert(
            "mars".to_string(),
            ciborium::Value::Map(vec![
                (
                    ciborium::Value::Text("param".to_string()),
                    ciborium::Value::Text("2t".to_string()),
                ),
                (
                    ciborium::Value::Text("levtype".to_string()),
                    ciborium::Value::Text("sfc".to_string()),
                ),
            ]),
        );

        let buf = Vec::new();
        let mut enc = StreamingEncoder::new(buf, &meta, &EncodeOptions::default()).unwrap();
        enc.write_preceder(prec).unwrap();
        enc.write_object(&desc, &data).unwrap();
        let result = enc.finish().unwrap();

        let (decoded_meta, _) = decode(&result, &DecodeOptions::default()).unwrap();
        let p = &decoded_meta.base[0];
        assert_eq!(
            p.get("units"),
            Some(&ciborium::Value::Text("K".to_string()))
        );
        assert!(p.contains_key("mars"));
        // Structural keys (ndim, shape) should be under _reserved_.tensor
        assert!(p.contains_key("_reserved_"));
    }

    // ── Edge case: preceder with _reserved_ rejected ─────────────────────

    #[test]
    fn streaming_preceder_with_reserved_rejected() {
        let meta = GlobalMetadata::default();
        let buf = Vec::new();
        let mut enc = StreamingEncoder::new(buf, &meta, &EncodeOptions::default()).unwrap();

        let mut prec = BTreeMap::new();
        prec.insert("_reserved_".to_string(), ciborium::Value::Map(vec![]));

        let result = enc.write_preceder(prec);
        assert!(result.is_err(), "_reserved_ in preceder should be rejected");
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("_reserved_"),
            "error should mention _reserved_: {err}"
        );
    }

    #[test]
    fn streaming_preceder_reserved_stripped_on_decode() {
        // If a non-standard producer includes _reserved_ in a preceder,
        // the decoder strips it rather than failing, and the encoder's
        // _reserved_.tensor is preserved.

        // Build a raw message with a preceder that contains _reserved_.
        // We bypass the encoder's validation by constructing frames manually.
        let mut prec_entry = BTreeMap::new();
        prec_entry.insert(
            "mars".to_string(),
            ciborium::Value::Map(vec![(
                ciborium::Value::Text("param".to_string()),
                ciborium::Value::Text("2t".to_string()),
            )]),
        );
        prec_entry.insert(
            "_reserved_".to_string(),
            ciborium::Value::Map(vec![(
                ciborium::Value::Text("rogue".to_string()),
                ciborium::Value::Text("bad".to_string()),
            )]),
        );

        // Encode normally to get a valid message first, then decode
        // and verify _reserved_ from preceder doesn't clobber.
        // We test via the framing level directly.
        let preceder_meta = GlobalMetadata {
            base: vec![prec_entry],
            ..Default::default()
        };
        let preceder_cbor = crate::metadata::global_metadata_to_cbor(&preceder_meta).unwrap();

        // Build a raw message with preceder + data object
        let desc_for_frame = make_descriptor(vec![4]);
        let payload = vec![0u8; 4 * 4];
        let frame =
            crate::framing::encode_data_object_frame(&desc_for_frame, &payload, false, false)
                .unwrap();

        // Footer metadata with _reserved_.tensor
        let mut footer_base = BTreeMap::new();
        let tensor_map = ciborium::Value::Map(vec![
            (
                ciborium::Value::Text("ndim".to_string()),
                ciborium::Value::Integer(1.into()),
            ),
            (
                ciborium::Value::Text("shape".to_string()),
                ciborium::Value::Array(vec![ciborium::Value::Integer(4.into())]),
            ),
            (
                ciborium::Value::Text("strides".to_string()),
                ciborium::Value::Array(vec![ciborium::Value::Integer(1.into())]),
            ),
            (
                ciborium::Value::Text("dtype".to_string()),
                ciborium::Value::Text("float32".to_string()),
            ),
        ]);
        footer_base.insert(
            "_reserved_".to_string(),
            ciborium::Value::Map(vec![(
                ciborium::Value::Text("tensor".to_string()),
                tensor_map,
            )]),
        );
        let footer_meta = GlobalMetadata {
            base: vec![footer_base],
            ..Default::default()
        };
        let footer_cbor = crate::metadata::global_metadata_to_cbor(&footer_meta).unwrap();

        // Assemble raw message (v3 frame footers = `[hash u64][ENDF]`).
        use crate::wire::*;
        let header_meta_cbor =
            crate::metadata::global_metadata_to_cbor(&GlobalMetadata::default()).unwrap();

        let mut out = Vec::new();
        out.extend_from_slice(&[0u8; PREAMBLE_SIZE]);

        // Header metadata
        let total_length =
            (FRAME_HEADER_SIZE + header_meta_cbor.len() + FRAME_COMMON_FOOTER_SIZE) as u64;
        let fh = FrameHeader {
            frame_type: FrameType::HeaderMetadata,
            version: 1,
            flags: 0,
            total_length,
        };
        fh.write_to(&mut out);
        out.extend_from_slice(&header_meta_cbor);
        out.extend_from_slice(&0u64.to_be_bytes()); // hash slot
        out.extend_from_slice(FRAME_END);
        let pad = (8 - (out.len() % 8)) % 8;
        out.extend(std::iter::repeat_n(0u8, pad));

        // Preceder metadata
        let total_length =
            (FRAME_HEADER_SIZE + preceder_cbor.len() + FRAME_COMMON_FOOTER_SIZE) as u64;
        let fh = FrameHeader {
            frame_type: FrameType::PrecederMetadata,
            version: 1,
            flags: 0,
            total_length,
        };
        fh.write_to(&mut out);
        out.extend_from_slice(&preceder_cbor);
        out.extend_from_slice(&0u64.to_be_bytes()); // hash slot
        out.extend_from_slice(FRAME_END);
        let pad = (8 - (out.len() % 8)) % 8;
        out.extend(std::iter::repeat_n(0u8, pad));

        // Data object
        out.extend_from_slice(&frame);
        let pad = (8 - (out.len() % 8)) % 8;
        out.extend(std::iter::repeat_n(0u8, pad));

        // Footer metadata
        let total_length =
            (FRAME_HEADER_SIZE + footer_cbor.len() + FRAME_COMMON_FOOTER_SIZE) as u64;
        let fh = FrameHeader {
            frame_type: FrameType::FooterMetadata,
            version: 1,
            flags: 0,
            total_length,
        };
        fh.write_to(&mut out);
        out.extend_from_slice(&footer_cbor);
        out.extend_from_slice(&0u64.to_be_bytes()); // hash slot
        out.extend_from_slice(FRAME_END);
        let pad = (8 - (out.len() % 8)) % 8;
        out.extend(std::iter::repeat_n(0u8, pad));

        // Postamble (patched with total_length after preamble is
        // finalised).
        let postamble_offset = out.len();
        let postamble = Postamble {
            first_footer_offset: postamble_offset as u64,
            total_length: 0,
        };
        postamble.write_to(&mut out);

        // Patch preamble
        let total_length = out.len() as u64;
        let mut flags = MessageFlags::default();
        flags.set(MessageFlags::HEADER_METADATA);
        flags.set(MessageFlags::FOOTER_METADATA);
        flags.set(MessageFlags::PRECEDER_METADATA);
        let preamble = Preamble {
            version: crate::wire::WIRE_VERSION,
            flags,
            reserved: 0,
            total_length,
        };
        let mut preamble_bytes = Vec::new();
        preamble.write_to(&mut preamble_bytes);
        out[0..PREAMBLE_SIZE].copy_from_slice(&preamble_bytes);
        // Patch postamble total_length
        out[postamble_offset + 8..postamble_offset + 16]
            .copy_from_slice(&total_length.to_be_bytes());

        // Decode
        let decoded = crate::framing::decode_message(&out).unwrap();

        // The preceder's _reserved_ should have been stripped by the decoder.
        // The footer's _reserved_.tensor should be preserved.
        let base0 = &decoded.global_metadata.base[0];
        assert!(
            base0.contains_key("mars"),
            "mars from preceder should survive"
        );
        // _reserved_ should come from footer, not preceder
        let reserved = base0.get("_reserved_");
        assert!(
            reserved.is_some(),
            "_reserved_ from footer should be present"
        );
        if let Some(ciborium::Value::Map(pairs)) = reserved {
            let has_tensor = pairs
                .iter()
                .any(|(k, _)| *k == ciborium::Value::Text("tensor".to_string()));
            assert!(has_tensor, "tensor key from footer should be preserved");
            let has_rogue = pairs
                .iter()
                .any(|(k, _)| *k == ciborium::Value::Text("rogue".to_string()));
            assert!(
                !has_rogue,
                "rogue key from preceder's _reserved_ should have been stripped"
            );
        }
    }

    // ── write_object_pre_encoded tests ───────────────────────────────────

    #[test]
    fn test_streaming_mixed_mode_pre_encoded() {
        // write_object (raw), write_object_pre_encoded, write_object (raw) — decode all 3.
        let meta = GlobalMetadata::default();

        let desc0 = make_descriptor(vec![4]);
        let desc2 = make_descriptor(vec![6]);
        // Pre-encoded object: encoding="none" so pre-encoded bytes == raw bytes.
        let desc1 = make_descriptor(vec![5]);

        let data0 = vec![1u8; 4 * 4];
        let pre_encoded1 = vec![2u8; 5 * 4]; // treated as already-encoded
        let data2 = vec![3u8; 6 * 4];

        let buf = Vec::new();
        let mut enc = StreamingEncoder::new(buf, &meta, &EncodeOptions::default()).unwrap();
        enc.write_object(&desc0, &data0).unwrap();
        enc.write_object_pre_encoded(&desc1, &pre_encoded1).unwrap();
        enc.write_object(&desc2, &data2).unwrap();
        assert_eq!(enc.object_count(), 3);
        let result = enc.finish().unwrap();

        let (_, objects) = decode(&result, &DecodeOptions::default()).unwrap();
        assert_eq!(objects.len(), 3);
        // Don't compare raw message bytes (provenance is non-deterministic).
        // Compare decoded payloads.
        assert_eq!(objects[0].1, data0, "object 0 payload mismatch");
        assert_eq!(objects[1].1, pre_encoded1, "object 1 payload mismatch");
        assert_eq!(objects[2].1, data2, "object 2 payload mismatch");
    }

    #[test]
    fn test_streaming_preceder_then_pre_encoded() {
        // write_preceder followed by write_object_pre_encoded — preceder metadata
        // should appear in base[0] after decode.
        let meta = GlobalMetadata::default();
        let desc = make_descriptor(vec![4]);
        let pre_encoded = vec![42u8; 4 * 4];

        let mut prec = BTreeMap::new();
        prec.insert(
            "mars".to_string(),
            ciborium::Value::Map(vec![(
                ciborium::Value::Text("param".to_string()),
                ciborium::Value::Text("2t".to_string()),
            )]),
        );

        let buf = Vec::new();
        let mut enc = StreamingEncoder::new(buf, &meta, &EncodeOptions::default()).unwrap();
        enc.write_preceder(prec).unwrap();
        enc.write_object_pre_encoded(&desc, &pre_encoded).unwrap();
        let result = enc.finish().unwrap();

        let (decoded_meta, objects) = decode(&result, &DecodeOptions::default()).unwrap();
        assert_eq!(objects.len(), 1);
        // Payload must round-trip correctly.
        assert_eq!(objects[0].1, pre_encoded, "pre-encoded payload mismatch");
        // Preceder mars key should be in base[0].
        let mars = decoded_meta.base[0].get("mars");
        assert!(
            mars.is_some(),
            "mars key from preceder should be in base[0]"
        );
    }

    #[test]
    fn streaming_finish_preserves_preceder_does_not_clobber_reserved_tensor() {
        // Verify that preceder metadata does NOT clobber the encoder's
        // _reserved_.tensor in the footer metadata.
        let meta = GlobalMetadata::default();
        let desc = make_descriptor(vec![4]);
        let data = vec![42u8; 4 * 4];

        let mut prec = BTreeMap::new();
        prec.insert("units".to_string(), ciborium::Value::Text("K".to_string()));

        let buf = Vec::new();
        let mut enc = StreamingEncoder::new(buf, &meta, &EncodeOptions::default()).unwrap();
        enc.write_preceder(prec).unwrap();
        enc.write_object(&desc, &data).unwrap();
        let result = enc.finish().unwrap();

        let (decoded_meta, _) = decode(&result, &DecodeOptions::default()).unwrap();
        let base0 = &decoded_meta.base[0];

        // preceder key should be present
        assert!(base0.contains_key("units"));

        // _reserved_.tensor should also be present
        let reserved = base0.get("_reserved_").expect("_reserved_ missing");
        if let ciborium::Value::Map(pairs) = reserved {
            let has_tensor = pairs
                .iter()
                .any(|(k, _)| *k == ciborium::Value::Text("tensor".to_string()));
            assert!(
                has_tensor,
                "_reserved_.tensor should be present after preceder merge"
            );
        } else {
            panic!("_reserved_ should be a map");
        }
    }

    // ── AggregateHashPolicy strict-input tests ─────────────────────────

    #[test]
    fn streaming_rejects_aggregate_hash_header() {
        // Strict-input contract: Header placement is impossible in
        // streaming because the header is written before any data
        // object.  Earlier versions silently coerced this to Footer.
        let meta = GlobalMetadata::default();
        let opts = EncodeOptions {
            aggregate_hash: crate::encode::AggregateHashPolicy::Header,
            ..Default::default()
        };
        match StreamingEncoder::new(Vec::new(), &meta, &opts) {
            Ok(_) => panic!("expected Header to be rejected in streaming mode"),
            Err(TensogramError::Encoding(msg)) => {
                assert!(
                    msg.contains("Header is not supported in streaming"),
                    "expected Header rejection, got: {msg}"
                );
                assert!(msg.contains("Footer"), "should suggest Footer: {msg}");
            }
            Err(other) => panic!("expected Encoding error, got: {other:?}"),
        }
    }

    #[test]
    fn streaming_rejects_aggregate_hash_both() {
        let meta = GlobalMetadata::default();
        let opts = EncodeOptions {
            aggregate_hash: crate::encode::AggregateHashPolicy::Both,
            ..Default::default()
        };
        match StreamingEncoder::new(Vec::new(), &meta, &opts) {
            Ok(_) => panic!("expected Both to be rejected in streaming mode"),
            Err(TensogramError::Encoding(msg)) => {
                assert!(
                    msg.contains("Both is not supported in streaming"),
                    "expected Both rejection, got: {msg}"
                );
            }
            Err(other) => panic!("expected Encoding error, got: {other:?}"),
        }
    }

    #[test]
    fn streaming_accepts_aggregate_hash_auto() {
        // Auto resolves to Footer in streaming mode — no error.
        let meta = GlobalMetadata::default();
        let opts = EncodeOptions {
            aggregate_hash: crate::encode::AggregateHashPolicy::Auto,
            ..Default::default()
        };
        let res = StreamingEncoder::new(Vec::new(), &meta, &opts);
        assert!(res.is_ok(), "Auto must be accepted in streaming mode");
    }

    #[test]
    fn streaming_accepts_aggregate_hash_footer() {
        let meta = GlobalMetadata::default();
        let opts = EncodeOptions {
            aggregate_hash: crate::encode::AggregateHashPolicy::Footer,
            ..Default::default()
        };
        let res = StreamingEncoder::new(Vec::new(), &meta, &opts);
        assert!(res.is_ok(), "Footer must be accepted in streaming mode");
    }

    #[test]
    fn streaming_accepts_aggregate_hash_none() {
        // Explicit "no aggregate" is also valid; per-frame inline
        // hashes are still produced when hash_algorithm is set.
        let meta = GlobalMetadata::default();
        let opts = EncodeOptions {
            aggregate_hash: crate::encode::AggregateHashPolicy::None,
            ..Default::default()
        };
        let res = StreamingEncoder::new(Vec::new(), &meta, &opts);
        assert!(res.is_ok(), "None must be accepted in streaming mode");
    }

    // ── finish_and_reset tests ────────────────────────────────────────────

    #[test]
    fn finish_and_reset_produces_independently_decodable_messages() {
        let meta = GlobalMetadata::default();
        let desc = make_descriptor(vec![4]);
        let data1 = vec![1u8; 4 * 4];
        let data2 = vec![2u8; 4 * 4];

        let mut enc = StreamingEncoder::new(
            std::io::Cursor::new(Vec::new()),
            &meta,
            &EncodeOptions::default(),
        )
        .unwrap();

        enc.write_object(&desc, &data1).unwrap();
        let msg1 = enc.finish_and_reset().unwrap();

        enc.write_object(&desc, &data2).unwrap();
        let msg2 = enc.finish_and_reset().unwrap();

        let (_, objs1) = decode(&msg1, &DecodeOptions::default()).unwrap();
        assert_eq!(objs1.len(), 1);
        assert_eq!(objs1[0].1, data1, "message 1 payload mismatch");

        let (_, objs2) = decode(&msg2, &DecodeOptions::default()).unwrap();
        assert_eq!(objs2.len(), 1);
        assert_eq!(objs2[0].1, data2, "message 2 payload mismatch");
    }

    #[test]
    fn finish_and_reset_streaming_mode_zero_lengths() {
        // finish_and_reset (without backfill) matches finish(): total_length = 0.
        let meta = GlobalMetadata::default();
        let desc = make_descriptor(vec![4]);
        let data = vec![0u8; 4 * 4];

        let mut enc = StreamingEncoder::new(
            std::io::Cursor::new(Vec::new()),
            &meta,
            &EncodeOptions::default(),
        )
        .unwrap();
        enc.write_object(&desc, &data).unwrap();
        let msg = enc.finish_and_reset().unwrap();

        let preamble_len = u64::from_be_bytes(msg[16..24].try_into().unwrap());
        let postamble_len =
            u64::from_be_bytes(msg[msg.len() - 16..msg.len() - 8].try_into().unwrap());
        assert_eq!(
            preamble_len, 0,
            "streaming mode preamble total_length must be 0"
        );
        assert_eq!(
            postamble_len, 0,
            "streaming mode postamble total_length must be 0"
        );
    }

    #[test]
    fn finish_and_reset_with_backfill_fills_total_length() {
        let meta = GlobalMetadata::default();
        let desc = make_descriptor(vec![4]);
        let data = vec![0u8; 4 * 4];

        let mut enc = StreamingEncoder::new(
            std::io::Cursor::new(Vec::new()),
            &meta,
            &EncodeOptions::default(),
        )
        .unwrap();
        enc.write_object(&desc, &data).unwrap();
        let msg = enc.finish_and_reset_with_backfill().unwrap();

        let total = msg.len() as u64;
        let preamble_len = u64::from_be_bytes(msg[16..24].try_into().unwrap());
        let postamble_len =
            u64::from_be_bytes(msg[msg.len() - 16..msg.len() - 8].try_into().unwrap());
        assert_eq!(
            preamble_len, total,
            "backfilled preamble total_length must equal message length"
        );
        assert_eq!(
            postamble_len, total,
            "backfilled postamble total_length must equal message length"
        );
    }

    #[test]
    fn finish_and_reset_allows_multiple_resets() {
        let meta = GlobalMetadata::default();
        let desc = make_descriptor(vec![4]);

        let mut enc = StreamingEncoder::new(
            std::io::Cursor::new(Vec::new()),
            &meta,
            &EncodeOptions::default(),
        )
        .unwrap();

        let mut messages = Vec::new();
        for i in 0u8..5 {
            let data = vec![i; 4 * 4];
            enc.write_object(&desc, &data).unwrap();
            messages.push((enc.finish_and_reset_with_backfill().unwrap(), data));
        }

        for (msg, expected_data) in &messages {
            let (_, objs) = decode(msg, &DecodeOptions::default()).unwrap();
            assert_eq!(objs.len(), 1);
            assert_eq!(&objs[0].1, expected_data);
        }
    }

    #[test]
    fn finish_and_reset_encoder_still_usable_after_reset() {
        // After finish_and_reset(), calling finish() on the same encoder must work.
        let meta = GlobalMetadata::default();
        let desc = make_descriptor(vec![4]);
        let data1 = vec![10u8; 4 * 4];
        let data2 = vec![20u8; 4 * 4];

        let mut enc = StreamingEncoder::new(
            std::io::Cursor::new(Vec::new()),
            &meta,
            &EncodeOptions::default(),
        )
        .unwrap();

        enc.write_object(&desc, &data1).unwrap();
        let _msg1 = enc.finish_and_reset().unwrap();

        // enc is now reset; use finish() for the final message.
        enc.write_object(&desc, &data2).unwrap();
        let cursor = enc.finish().unwrap();
        let (_, objs) = decode(cursor.get_ref(), &DecodeOptions::default()).unwrap();
        assert_eq!(objs[0].1, data2);
    }

    #[test]
    fn finish_and_reset_dangling_preceder_returns_error() {
        let meta = GlobalMetadata::default();
        let mut prec = BTreeMap::new();
        prec.insert("key".to_string(), ciborium::Value::Text("val".to_string()));

        let mut enc = StreamingEncoder::new(
            std::io::Cursor::new(Vec::new()),
            &meta,
            &EncodeOptions::default(),
        )
        .unwrap();
        enc.write_preceder(prec).unwrap();
        // finish_and_reset without the corresponding write_object must fail.
        let result = enc.finish_and_reset();
        assert!(
            result.is_err(),
            "dangling preceder must cause finish_and_reset to fail"
        );
    }

    #[test]
    fn finish_and_reset_concatenated_messages_scannable() {
        // Messages produced by finish_and_reset_with_backfill can be concatenated
        // and scanned back as independent messages.
        use crate::framing::scan;

        let meta = GlobalMetadata::default();
        let desc = make_descriptor(vec![4]);

        let mut enc = StreamingEncoder::new(
            std::io::Cursor::new(Vec::new()),
            &meta,
            &EncodeOptions::default(),
        )
        .unwrap();

        let mut parts: Vec<Vec<u8>> = Vec::new();
        for i in 0u8..3 {
            enc.write_object(&desc, &[i; 16]).unwrap();
            parts.push(enc.finish_and_reset_with_backfill().unwrap());
        }

        let combined: Vec<u8> = parts.iter().flatten().copied().collect();
        let scanned = scan(&combined);
        assert_eq!(
            scanned.len(),
            3,
            "three concatenated messages must scan as three"
        );

        let mut offset = 0usize;
        for (i, part) in parts.iter().enumerate() {
            assert_eq!(
                scanned[i],
                (offset, part.len()),
                "scan offset/length mismatch for message {i}"
            );
            offset += part.len();
        }
    }

    #[test]
    fn finish_and_reset_empty_message_is_decodable() {
        // finish_and_reset with no objects must produce a valid empty message.
        let meta = GlobalMetadata::default();

        let mut enc = StreamingEncoder::new(
            std::io::Cursor::new(Vec::new()),
            &meta,
            &EncodeOptions::default(),
        )
        .unwrap();

        let msg = enc.finish_and_reset().unwrap();
        let (_, objs) = decode(&msg, &DecodeOptions::default()).unwrap();
        assert_eq!(
            objs.len(),
            0,
            "empty message after finish_and_reset must decode to 0 objects"
        );
    }

    // ── Footer metadata supplied at finish time ──────────────────────────

    fn text(s: &str) -> ciborium::Value {
        ciborium::Value::Text(s.to_string())
    }

    fn extra_map(pairs: &[(&str, &str)]) -> BTreeMap<String, ciborium::Value> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), text(v)))
            .collect()
    }

    #[test]
    fn footer_metadata_reaches_the_decoded_extra_map() {
        let meta = GlobalMetadata::default();
        let desc = make_descriptor(vec![4]);

        let mut enc = StreamingEncoder::new(Vec::new(), &meta, &EncodeOptions::default()).unwrap();
        enc.write_object(&desc, &[0u8; 16]).unwrap();
        enc.set_footer_metadata(extra_map(&[("written_params", "2t,10u")]))
            .unwrap();
        let msg = enc.finish().unwrap();

        let (decoded_meta, _) = decode(&msg, &DecodeOptions::default()).unwrap();
        assert_eq!(
            decoded_meta.extra.get("written_params"),
            Some(&text("2t,10u")),
            "annotations set before finish must appear in the decoded `_extra_`"
        );
    }

    #[test]
    fn footer_metadata_overrides_the_header_value_on_conflict() {
        // The header carries a provisional value; the footer carries the
        // final one.  A decoder that reads the footer frame sees the final
        // value because the footer supersedes the header.
        let meta = GlobalMetadata {
            extra: extra_map(&[("status", "provisional"), ("centre", "ecmwf")]),
            ..Default::default()
        };
        let desc = make_descriptor(vec![4]);

        let mut enc = StreamingEncoder::new(Vec::new(), &meta, &EncodeOptions::default()).unwrap();
        enc.write_object(&desc, &[1u8; 16]).unwrap();
        enc.set_footer_metadata(extra_map(&[("status", "complete")]))
            .unwrap();
        let msg = enc.finish().unwrap();

        let (decoded_meta, _) = decode(&msg, &DecodeOptions::default()).unwrap();
        assert_eq!(
            decoded_meta.extra.get("status"),
            Some(&text("complete")),
            "footer `_extra_` keys win over header keys of the same name"
        );
        assert_eq!(
            decoded_meta.extra.get("centre"),
            Some(&text("ecmwf")),
            "header-only keys survive into the footer frame"
        );

        // `decode_metadata` of a finished message gives the footer value.
        let read = crate::framing::decode_metadata_only(&msg).unwrap();
        assert_eq!(read.extra.get("status"), Some(&text("complete")));

        // The header value shows only while the stream is unfinished: here
        // cut off where the footer starts.
        let postamble = Postamble::read_from(&msg[msg.len() - POSTAMBLE_SIZE..]).unwrap();
        let unfinished = &msg[..usize::try_from(postamble.first_footer_offset).unwrap()];
        let read = crate::framing::decode_metadata_only(unfinished).unwrap();
        assert_eq!(read.extra.get("status"), Some(&text("provisional")));
    }

    #[test]
    fn footer_metadata_accumulates_over_repeated_calls() {
        let meta = GlobalMetadata::default();
        let desc = make_descriptor(vec![4]);

        let mut enc = StreamingEncoder::new(Vec::new(), &meta, &EncodeOptions::default()).unwrap();
        enc.set_footer_metadata(extra_map(&[("first", "a"), ("shared", "old")]))
            .unwrap();
        enc.write_object(&desc, &[2u8; 16]).unwrap();
        enc.set_footer_metadata(extra_map(&[("second", "b"), ("shared", "new")]))
            .unwrap();
        let msg = enc.finish().unwrap();

        let (decoded_meta, _) = decode(&msg, &DecodeOptions::default()).unwrap();
        assert_eq!(decoded_meta.extra.get("first"), Some(&text("a")));
        assert_eq!(decoded_meta.extra.get("second"), Some(&text("b")));
        assert_eq!(
            decoded_meta.extra.get("shared"),
            Some(&text("new")),
            "a repeated key takes the value from the later call"
        );
    }

    #[test]
    fn empty_footer_metadata_leaves_the_message_unchanged() {
        // Setting no annotations must produce the same message as never
        // setting any: same length, same metadata (provenance aside, which
        // carries a fresh uuid and timestamp per message).
        let meta = GlobalMetadata {
            extra: extra_map(&[("centre", "ecmwf")]),
            ..Default::default()
        };
        let desc = make_descriptor(vec![4]);

        let mut plain =
            StreamingEncoder::new(Vec::new(), &meta, &EncodeOptions::default()).unwrap();
        plain.write_object(&desc, &[3u8; 16]).unwrap();
        let plain_msg = plain.finish().unwrap();

        let mut annotated =
            StreamingEncoder::new(Vec::new(), &meta, &EncodeOptions::default()).unwrap();
        annotated.write_object(&desc, &[3u8; 16]).unwrap();
        annotated.set_footer_metadata(BTreeMap::new()).unwrap();
        let annotated_msg = annotated.finish().unwrap();

        assert_eq!(plain_msg.len(), annotated_msg.len());
        let (plain_meta, _) = decode(&plain_msg, &DecodeOptions::default()).unwrap();
        let (annotated_meta, _) = decode(&annotated_msg, &DecodeOptions::default()).unwrap();
        assert_eq!(plain_meta.extra, annotated_meta.extra);
        assert_eq!(plain_meta.base, annotated_meta.base);
    }

    #[test]
    fn footer_metadata_is_per_message_across_resets() {
        let meta = GlobalMetadata::default();
        let desc = make_descriptor(vec![4]);

        let mut enc = StreamingEncoder::new(
            std::io::Cursor::new(Vec::new()),
            &meta,
            &EncodeOptions::default(),
        )
        .unwrap();

        enc.write_object(&desc, &[4u8; 16]).unwrap();
        enc.set_footer_metadata(extra_map(&[("coverage", "first")]))
            .unwrap();
        let first = enc.finish_and_reset().unwrap();

        enc.write_object(&desc, &[5u8; 16]).unwrap();
        let second = enc.finish_and_reset_with_backfill().unwrap();

        enc.write_object(&desc, &[6u8; 16]).unwrap();
        enc.set_footer_metadata(extra_map(&[("coverage", "third")]))
            .unwrap();
        let third = enc.finish_and_reset().unwrap();

        let (first_meta, _) = decode(&first, &DecodeOptions::default()).unwrap();
        let (second_meta, _) = decode(&second, &DecodeOptions::default()).unwrap();
        let (third_meta, _) = decode(&third, &DecodeOptions::default()).unwrap();

        assert_eq!(first_meta.extra.get("coverage"), Some(&text("first")));
        assert_eq!(
            second_meta.extra.get("coverage"),
            None,
            "a reset clears the pending annotations"
        );
        assert_eq!(third_meta.extra.get("coverage"), Some(&text("third")));
    }

    #[test]
    fn footer_metadata_coexists_with_preceder_entries() {
        let meta = GlobalMetadata::default();
        let desc = make_descriptor(vec![4]);

        let mut enc = StreamingEncoder::new(Vec::new(), &meta, &EncodeOptions::default()).unwrap();
        let mut prec = BTreeMap::new();
        prec.insert("units".to_string(), text("K"));
        enc.write_preceder(prec).unwrap();
        enc.write_object(&desc, &[7u8; 16]).unwrap();
        enc.set_footer_metadata(extra_map(&[("value_range", "250:300")]))
            .unwrap();
        let msg = enc.finish().unwrap();

        let (decoded_meta, objects) = decode(&msg, &DecodeOptions::default()).unwrap();
        assert_eq!(objects.len(), 1);
        assert_eq!(decoded_meta.base[0].get("units"), Some(&text("K")));
        assert_eq!(
            decoded_meta.extra.get("value_range"),
            Some(&text("250:300"))
        );
    }

    #[test]
    fn footer_metadata_refuses_the_names_of_metadata_sections() {
        let meta = GlobalMetadata::default();
        let mut enc = StreamingEncoder::new(Vec::new(), &meta, &EncodeOptions::default()).unwrap();
        for key in ["_reserved_", "base", "_extra_", "extra"] {
            let err = enc
                .set_footer_metadata(extra_map(&[("kept_out", "a"), (key, "b")]))
                .unwrap_err();
            assert!(
                matches!(&err, TensogramError::Metadata(m) if m.contains(&format!("'{key}'"))),
                "{key}: {err}"
            );
        }
        let msg = enc.finish().unwrap();
        let (decoded_meta, _) = decode(&msg, &DecodeOptions::default()).unwrap();
        assert!(decoded_meta.extra.is_empty(), "a refused call adds nothing");
    }

    #[test]
    fn footer_metadata_version_is_an_ordinary_key() {
        let meta = GlobalMetadata::default();
        let mut enc = StreamingEncoder::new(Vec::new(), &meta, &EncodeOptions::default()).unwrap();
        enc.set_footer_metadata(extra_map(&[("version", "7")]))
            .unwrap();
        let msg = enc.finish().unwrap();
        let (decoded_meta, _) = decode(&msg, &DecodeOptions::default()).unwrap();
        assert_eq!(decoded_meta.extra.get("version"), Some(&text("7")));
    }

    #[test]
    fn a_file_with_footer_metadata_validates_and_reads_the_footer_value() {
        let meta = GlobalMetadata {
            extra: extra_map(&[("status", "provisional")]),
            ..Default::default()
        };
        let desc = make_descriptor(vec![4]);
        let mut enc = StreamingEncoder::new(Vec::new(), &meta, &EncodeOptions::default()).unwrap();
        enc.write_object(&desc, &[8u8; 16]).unwrap();
        enc.set_footer_metadata(extra_map(&[("status", "complete")]))
            .unwrap();
        let msg = enc.finish().unwrap();

        let report = crate::validate::validate_message(&msg, &Default::default());
        assert!(report.issues.is_empty(), "{:?}", report.issues);

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("footer.tgm");
        std::fs::write(&path, &msg).unwrap();
        let file = crate::TensogramFile::open(&path).unwrap();
        let read = file.decode_metadata(0).unwrap();
        assert_eq!(read.extra.get("status"), Some(&text("complete")));
    }
}
