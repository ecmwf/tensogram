// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::Path;

use ciborium::Value as CborValue;
use eccodes::GribMessage;

use tensogram::pipeline::{PackingValues, apply_pipeline};
use tensogram::types::{ByteOrder, DataObjectDescriptor, GlobalMetadata};
use tensogram::{DataPipeline, Dtype, EncodeOptions, encode};

use crate::area::{RegularLlGeometry, compute_regular_ll_area};
use crate::error::GribError;
use crate::input::{path_messages, reader_messages};
use crate::library;
use crate::metadata::{
    GribKeySet, NOTHING_MISSING_KEY, USUAL_MISSING_VALUE, extract_all_namespace_keys,
    extract_mars_keys, extract_reconstruct_keys, read_string,
};

/// Options for GRIB → Tensogram conversion.
#[derive(Debug, Clone)]
pub struct ConvertOptions {
    /// How to group GRIB messages into Tensogram messages.
    pub grouping: Grouping,
    /// Tensogram encode options (hash algorithm, etc.).
    pub encode_options: EncodeOptions,
    /// When `true`, extract keys from all ecCodes namespaces (ls, geography,
    /// time, vertical, parameter, statistics) and store them under a `"grib"`
    /// sub-object.  MARS keys always go in `"mars"` regardless of this flag.
    /// Default: `false`.
    pub preserve_all_keys: bool,
    /// Encoding/filter/compression pipeline for data objects.
    /// Defaults to all "none" (uncompressed raw float64).
    pub pipeline: DataPipeline,
}

/// How to group input GRIB messages.
#[derive(Debug, Clone)]
pub enum Grouping {
    /// Each GRIB message becomes one Tensogram message with one data object.
    OneToOne,
    /// All GRIB messages merged into a single Tensogram message
    /// with N data objects. Each `base[i]` holds ALL metadata
    /// for that object independently.
    MergeAll,
}

impl Default for ConvertOptions {
    fn default() -> Self {
        Self {
            grouping: Grouping::MergeAll,
            encode_options: EncodeOptions::default(),
            preserve_all_keys: false,
            pipeline: DataPipeline::default(),
        }
    }
}

/// Data extracted from a single GRIB message.
pub(crate) struct GribExtracted {
    pub(crate) keys: GribKeySet,
    /// The values, NaN at the missing points.
    pub(crate) values: Vec<f64>,
    /// Whether any point is missing.
    pub(crate) has_missing: bool,
    pub(crate) shape: Vec<u64>,
    /// Non-mars namespace keys (`{ ns → { key → value } }`).
    /// `None` when `preserve_all_keys` is disabled.
    pub(crate) grib_keys: Option<BTreeMap<String, BTreeMap<String, CborValue>>>,
    /// Flat key-set needed to rebuild the message on `to-grib` export.
    /// Always captured (independent of `preserve_all_keys`).
    pub(crate) reconstruct_keys: BTreeMap<String, CborValue>,
}

/// Convert all GRIB messages from a file path into Tensogram wire bytes.
///
/// Reads GRIB messages using ecCodes, extracts each message's `values`
/// payload and its MARS namespace keys (discovered dynamically), and
/// produces one or more Tensogram messages depending on
/// [`ConvertOptions::grouping`].
///
/// Missing points are NaN in the data.  A message that holds any is encoded
/// with [`EncodeOptions::allow_nan`], whatever `options` says.
///
/// A GRIB message of several fields gives one object per field. The path may
/// name a pipe, such as `/dev/stdin`; its content is then copied into a
/// temporary file, because ecCodes splits fields only in a file.
///
/// MARS keys are stored under `base[i]["mars"]` for each data object —
/// every `base[i]` entry is self-contained (see `plans/DESIGN.md`, the
/// v0.6 metadata-major-refactor). The ecCodes `gridType` key is stored
/// as `"grid"` within the mars namespace.
///
/// When `preserve_all_keys` is enabled, all non-mars namespace keys
/// (`ls`, `geography`, `time`, `vertical`, `parameter`, `statistics`)
/// are also stored under `base[i]["grib"]` for each data object.
pub fn convert_grib_file(path: &Path, options: &ConvertOptions) -> Result<Vec<Vec<u8>>, GribError> {
    library::require_usable()?;
    let grib_messages = extract_messages(path_messages(path)?, options.preserve_all_keys)?;
    finish_conversion(grib_messages, options)
}

/// Convert all GRIB messages from an in-memory buffer into Tensogram wire bytes.
///
/// Identical semantics to [`convert_grib_file`], but reads from memory
/// instead of a file path. Useful for byte-range downloads, in-memory
/// staging pipelines, and Python bindings where callers already hold the
/// GRIB bytes (e.g. from `requests.get(...).content` or a `BytesIO` buffer).
///
/// The buffer is written to a temporary file and read from there, because
/// ecCodes splits a message of several fields only in a file.
///
/// # Errors
///
/// - [`GribError::EcCodes`] — a message cannot be read, or an ecCodes call
///   failed during message iteration.
/// - [`GribError::Io`] — the temporary file cannot be written.
/// - [`GribError::UnsuitableLibrary`] — the ecCodes in use is too old or has
///   no MEMFS.
/// - [`GribError::NoMessages`] — the buffer contained zero valid GRIB
///   messages (empty buffer, junk, or unrelated format).
/// - [`GribError::InvalidData`] — a message holds another number of values
///   than its grid has points, or a grid dimension overflowed `u64` (not
///   reachable on 64-bit targets).
/// - [`GribError::Encode`] — the Tensogram encode stage rejected the
///   produced descriptors (e.g. bad pipeline arguments).
pub fn convert_grib_buffer(
    buffer: Vec<u8>,
    options: &ConvertOptions,
) -> Result<Vec<Vec<u8>>, GribError> {
    library::require_usable()?;
    let messages = reader_messages(buffer.as_slice())?;
    let grib_messages = extract_messages(messages, options.preserve_all_keys)?;
    finish_conversion(grib_messages, options)
}

/// Extract every GRIB message from the stream into our intermediate
/// [`GribExtracted`] form. The file-path and in-memory entry points share
/// this loop.
fn extract_messages(
    messages: impl Iterator<Item = eccodes::Result<GribMessage>>,
    preserve_all_keys: bool,
) -> Result<Vec<GribExtracted>, GribError> {
    let mut grib_messages = Vec::new();
    for msg in messages {
        let mut msg = msg?;
        let mut keys = extract_mars_keys(&msg)?;

        // gridType is outside the MARS namespace — read it separately
        // and store as "grid" within the mars key set.
        let grid_type = read_string(&msg, "gridType");
        if let Some(gt) = &grid_type {
            keys.keys
                .insert("grid".to_string(), CborValue::Text(gt.clone()));
        }

        // For regular_ll grids, also lift the geography corner keys into
        // `mars.area = [N, W, S, E]` (via `compute_regular_ll_area`).  The
        // Tensoscope viewer consumes this to place data on the map; without
        // it the geometry is ambiguous, and the viewer's compat-bridge
        // default will misrender any file whose scan convention differs
        // from its default (e.g. Greenwich-first files under a dateline-
        // first default, or vice versa).
        if grid_type.as_deref() == Some("regular_ll") {
            let geo = RegularLlGeometry {
                lat_first: msg
                    .get("latitudeOfFirstGridPointInDegrees")
                    .unwrap_or(f64::NAN),
                lon_first: msg
                    .get("longitudeOfFirstGridPointInDegrees")
                    .unwrap_or(f64::NAN),
                lat_last: msg
                    .get("latitudeOfLastGridPointInDegrees")
                    .unwrap_or(f64::NAN),
                lon_last: msg
                    .get("longitudeOfLastGridPointInDegrees")
                    .unwrap_or(f64::NAN),
                i_scans_negatively: msg.get("iScansNegatively").unwrap_or(-1),
                j_scans_positively: msg.get("jScansPositively").unwrap_or(-1),
                ni: msg.get("Ni").unwrap_or(0),
                i_direction_increment: msg.get("iDirectionIncrementInDegrees").unwrap_or(f64::NAN),
            };
            if let Some(area) = compute_regular_ll_area(geo) {
                keys.keys.insert(
                    "area".to_string(),
                    CborValue::Array(area.into_iter().map(CborValue::Float).collect()),
                );
            }
        }

        // Optionally extract all non-mars namespace keys.
        let grib_keys = if preserve_all_keys {
            Some(extract_all_namespace_keys(&msg)?)
        } else {
            None
        };

        // Always capture the key-set needed to rebuild the message on export.
        let mut reconstruct_keys = extract_reconstruct_keys(&msg)?;

        // After every other key: the values are read with a `missingValue`
        // that the statistics of the field must not see.
        let (values, has_missing) = read_values(&mut msg)?;

        // A bitmap that marks no point, over values of which one is the usual
        // `missingValue`: `to-grib` must not take that value for a missing point.
        if !has_missing
            && reconstruct_keys.contains_key("bitmapPresent")
            && values.contains(&USUAL_MISSING_VALUE)
        {
            reconstruct_keys.insert(
                NOTHING_MISSING_KEY.to_string(),
                CborValue::Integer(0.into()),
            );
        }

        let shape = grid_shape(&msg, values.len(), grib_messages.len() + 1)?;

        grib_messages.push(GribExtracted {
            keys,
            values,
            has_missing,
            shape,
            grib_keys,
            reconstruct_keys,
        });
    }
    Ok(grib_messages)
}

/// The values of one message, NaN at its missing points, and whether it has any.
fn read_values(msg: &mut GribMessage) -> Result<(Vec<f64>, bool), GribError> {
    // A bitmap, or a packing that codes the missing values itself.  Both keys
    // are asked: with a damaged bitmap ecCodes cannot tell the second, and
    // still has missing points.
    let marks_missing = ["bitmapPresent", "missingValuesPresent"]
        .iter()
        .any(|key| msg.get::<i64>(key).is_ok_and(|marks| marks != 0));
    if marks_missing {
        // ecCodes writes this at the missing points and compares nothing with
        // it, so no value of the field can be taken for a missing one.
        msg.set("missingValue", f64::NAN)?;
    }
    let values: Vec<f64> = msg.get("values")?;
    // Counted here: `numberOfMissing` knows only the points of a bitmap.
    let has_missing = marks_missing && values.iter().any(|value| value.is_nan());
    Ok((values, has_missing))
}

/// The options to encode these fields as one message with: NaN is allowed when
/// one of them has missing points.
fn encode_options_for(options: &EncodeOptions, fields: &[GribExtracted]) -> EncodeOptions {
    let mut options = options.clone();
    options.allow_nan |= fields.iter().any(|field| field.has_missing);
    options
}

/// The shape of the values of one message: `[Nj, Ni]` for a grid with rows
/// of one length whose values run along them, else `[number of values]`.
///
/// `number` counts the messages from 1, for the error.
fn grid_shape(msg: &GribMessage, values: usize, number: usize) -> Result<Vec<u64>, GribError> {
    let count = u64::try_from(values)
        .map_err(|_| GribError::InvalidData("numberOfPoints out of u64 range".into()))?;
    let refuse = |what: String| {
        Err(GribError::InvalidData(format!(
            "message {number} holds {count} values, but {what}: the message is damaged or \
             inconsistent"
        )))
    };

    // Every grid says how many points it has: a reduced one is the sum of
    // its rows, `pl`.
    if let Ok(points) = msg.get::<i64>("numberOfDataPoints")
        && u64::try_from(points) != Ok(count)
    {
        return refuse(format!("its grid has {points} points"));
    }

    // Values stored column by column, or along rows that alternate in
    // direction, are not rows one after the other.
    let in_rows = ["jPointsAreConsecutive", "alternativeRowScanning"]
        .iter()
        .all(|key| msg.get::<i64>(key).unwrap_or(0) == 0);

    match (grid_size(msg, "Ni"), grid_size(msg, "Nj")) {
        (Some(ni), Some(nj)) if nj.checked_mul(ni) != Some(count) => refuse(format!(
            "its grid of {nj} x {ni} has {} points",
            u128::from(nj) * u128::from(ni)
        )),
        // Row-major: [lat, lon].
        (Some(ni), Some(nj)) if in_rows => Ok(vec![nj, ni]),
        _ => Ok(vec![count]),
    }
}

/// The number of points along one direction of the grid, or `None` when there
/// is no such number: the grid has no such key, or codes it as missing, as a
/// reduced grid does for the direction whose rows differ in length.
fn grid_size(msg: &GribMessage, key: &str) -> Option<u64> {
    if msg.key(key).is_value_missing().unwrap_or(true) {
        return None;
    }
    let size = msg.get::<i64>(key).ok()?;
    u64::try_from(size).ok().filter(|&size| size > 0)
}

/// Finalise the conversion by checking we got at least one message and
/// dispatching to the appropriate grouping strategy.
fn finish_conversion(
    grib_messages: Vec<GribExtracted>,
    options: &ConvertOptions,
) -> Result<Vec<Vec<u8>>, GribError> {
    if grib_messages.is_empty() {
        return Err(GribError::NoMessages);
    }

    match options.grouping {
        Grouping::OneToOne => {
            convert_one_to_one(&grib_messages, &options.encode_options, &options.pipeline)
        }
        Grouping::MergeAll => {
            convert_merge_all(&grib_messages, &options.encode_options, &options.pipeline)
        }
    }
}

/// One GRIB → one Tensogram message (1:1 mapping).
///
/// All MARS keys go to `base[0]["mars"]`; all grib keys to `base[0]["grib"]`.
fn convert_one_to_one(
    messages: &[GribExtracted],
    encode_options: &EncodeOptions,
    pipeline: &DataPipeline,
) -> Result<Vec<Vec<u8>>, GribError> {
    let mut results = Vec::with_capacity(messages.len());

    for msg in messages {
        let mut entry = BTreeMap::new();
        if !msg.keys.keys.is_empty() {
            entry.insert("mars".to_string(), btree_to_cbor_map(&msg.keys.keys));
        }
        if let Some(grib) = &msg.grib_keys
            && !grib.is_empty()
        {
            entry.insert("grib".to_string(), nested_btree_to_cbor_map(grib));
        }
        if !msg.reconstruct_keys.is_empty() {
            entry.insert(
                "grib_repro".to_string(),
                btree_to_cbor_map(&msg.reconstruct_keys),
            );
        }

        let global_meta = GlobalMetadata {
            base: vec![entry],
            ..Default::default()
        };

        let (desc, data_bytes) = build_data_object(&msg.values, &msg.shape, pipeline)?;
        let options = encode_options_for(encode_options, std::slice::from_ref(msg));
        let encoded = encode(&global_meta, &[(&desc, &data_bytes)], &options)
            .map_err(|e| GribError::Encode(e.to_string()))?;

        results.push(encoded);
    }

    Ok(results)
}

/// All GRIBs → one Tensogram message with N data objects.
///
/// Each object gets ALL its metadata in `base[i]` independently.
/// No common/varying partitioning is needed — each base entry is self-contained.
fn convert_merge_all(
    messages: &[GribExtracted],
    encode_options: &EncodeOptions,
    pipeline: &DataPipeline,
) -> Result<Vec<Vec<u8>>, GribError> {
    // Build per-object base entries — each entry holds ALL metadata for that object.
    let base: Vec<BTreeMap<String, CborValue>> = messages
        .iter()
        .map(|msg| {
            let mut entry = BTreeMap::new();
            if !msg.keys.keys.is_empty() {
                entry.insert("mars".to_string(), btree_to_cbor_map(&msg.keys.keys));
            }
            if let Some(grib) = &msg.grib_keys
                && !grib.is_empty()
            {
                entry.insert("grib".to_string(), nested_btree_to_cbor_map(grib));
            }
            if !msg.reconstruct_keys.is_empty() {
                entry.insert(
                    "grib_repro".to_string(),
                    btree_to_cbor_map(&msg.reconstruct_keys),
                );
            }
            entry
        })
        .collect();

    let global_meta = GlobalMetadata {
        base,
        ..Default::default()
    };

    let mut descriptors_and_data = Vec::with_capacity(messages.len());
    for msg in messages {
        let (desc, data_bytes) = build_data_object(&msg.values, &msg.shape, pipeline)?;
        descriptors_and_data.push((desc, data_bytes));
    }

    let refs: Vec<_> = descriptors_and_data
        .iter()
        .map(|(desc, data)| (desc, data.as_slice()))
        .collect();

    let options = encode_options_for(encode_options, messages);
    let encoded =
        encode(&global_meta, &refs, &options).map_err(|e| GribError::Encode(e.to_string()))?;

    Ok(vec![encoded])
}

// ── CBOR map helpers ─────────────────────────────────────────────────────────

/// Convert a flat `BTreeMap<String, CborValue>` into a `CborValue::Map`.
fn btree_to_cbor_map(map: &BTreeMap<String, CborValue>) -> CborValue {
    CborValue::Map(
        map.iter()
            .map(|(k, v)| (CborValue::Text(k.clone()), v.clone()))
            .collect(),
    )
}

/// Convert a nested `{ ns → { key → value } }` into a `CborValue::Map`
/// of maps — used for the `"grib"` section.
fn nested_btree_to_cbor_map(map: &BTreeMap<String, BTreeMap<String, CborValue>>) -> CborValue {
    CborValue::Map(
        map.iter()
            .map(|(ns, inner)| (CborValue::Text(ns.clone()), btree_to_cbor_map(inner)))
            .collect(),
    )
}

/// Build a `DataObjectDescriptor` + raw f64 bytes from GRIB values,
/// applying the configured encoding/filter/compression pipeline via the
/// shared [`tensogram::pipeline::apply_pipeline`] helper.
///
/// Byte order is little-endian: ecCodes returns native f64 values which
/// we serialize as LE bytes. MARS keys are carried in
/// `GlobalMetadata.base[i]["mars"]`, not in the descriptor params.
fn build_data_object(
    values: &[f64],
    shape: &[u64],
    pipeline: &DataPipeline,
) -> Result<(DataObjectDescriptor, Vec<u8>), GribError> {
    let ndim = shape.len() as u64;
    let mut strides = vec![0u64; shape.len()];
    if !shape.is_empty() {
        strides[shape.len() - 1] = 1;
        for i in (0..shape.len() - 1).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
    }

    let mut desc = DataObjectDescriptor {
        obj_type: "ntensor".to_string(),
        ndim,
        shape: shape.to_vec(),
        strides,
        dtype: Dtype::Float64,
        byte_order: ByteOrder::Little,
        encoding: "none".to_string(),
        filter: "none".to_string(),
        compression: "none".to_string(),
        params: BTreeMap::new(),
        masks: None,
    };

    // GRIB data is always float64: simple_packing is always applicable if the
    // user requests it.  Its parameters come from the finite values, as in the
    // encoder, which masks the others or refuses them.
    let finite: Cow<'_, [f64]> =
        if pipeline.encoding == "simple_packing" && !values.iter().all(|v| v.is_finite()) {
            values.iter().copied().filter(|v| v.is_finite()).collect()
        } else {
            Cow::Borrowed(values)
        };
    apply_pipeline(
        &mut desc,
        Some(PackingValues::Float64(&finite)),
        pipeline,
        "GRIB message",
    )
    .map_err(GribError::InvalidData)?;

    let data_bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    Ok((desc, data_bytes))
}

#[cfg(test)]
mod tests {
    //! Tests for [`convert_grib_buffer`], including parity with
    //! [`convert_grib_file`].
    //!
    //! The two entry points share `extract_messages` + `finish_conversion`
    //! internally and diverge only at the message source (the file itself,
    //! or a temporary copy of the buffer).  `buffer_matches_file` locks in
    //! decoded-payload equality; the remaining tests exercise the buffer
    //! path in isolation across grouping modes, flags, and error cases.

    use std::path::PathBuf;

    use super::*;

    fn testdata(name: &str) -> PathBuf {
        let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("testdata");
        path.push(name);
        path
    }

    #[test]
    fn buffer_matches_file() {
        // Feed the same GRIB to both entry points and compare the
        // produced Tensogram bytes: any divergence between the two
        // sources would surface here.
        let path = testdata("2t.grib2");
        let bytes = std::fs::read(&path).expect("read 2t.grib2");

        let opts = ConvertOptions::default();
        let from_file = convert_grib_file(&path, &opts).expect("convert file");
        let from_buf = convert_grib_buffer(bytes, &opts).expect("convert buffer");

        // NOTE: hashes and CBOR provenance fields (time, uuid) can differ
        // between runs because `populate_reserved_provenance` stamps
        // epoch-seconds + a random uuid. We compare the decoded payloads
        // + descriptor shape/dtype/pipeline instead.
        assert_eq!(from_file.len(), from_buf.len());
        let opts = tensogram::DecodeOptions::default();
        for (a, b) in from_file.iter().zip(from_buf.iter()) {
            let (_, objs_a) = tensogram::decode(a, &opts).expect("decode file");
            let (_, objs_b) = tensogram::decode(b, &opts).expect("decode buffer");
            assert_eq!(objs_a.len(), objs_b.len());
            for ((da, ba), (db, bb)) in objs_a.iter().zip(objs_b.iter()) {
                assert_eq!(da.shape, db.shape);
                assert_eq!(da.dtype, db.dtype);
                assert_eq!(da.encoding, db.encoding);
                assert_eq!(da.filter, db.filter);
                assert_eq!(da.compression, db.compression);
                assert_eq!(ba, bb, "payload bytes must match");
            }
        }
    }

    #[test]
    fn buffer_rejects_garbage() {
        // A non-GRIB buffer must produce a clean error, not a panic.
        let garbage = b"this is not a grib message".to_vec();
        let result = convert_grib_buffer(garbage, &ConvertOptions::default());
        assert!(result.is_err(), "expected error on garbage input");
    }

    #[test]
    fn buffer_merge_all_grouping() {
        // Exercise the MergeAll path from memory — single output message
        // with one object, since 2t.grib2 has one GRIB message.
        let bytes = std::fs::read(testdata("2t.grib2")).expect("read 2t.grib2");
        let opts = ConvertOptions {
            grouping: Grouping::MergeAll,
            ..Default::default()
        };
        let result = convert_grib_buffer(bytes, &opts).expect("convert buffer");
        assert_eq!(result.len(), 1);
    }

    #[test]
    fn buffer_one_to_one_grouping() {
        // Exercise the OneToOne path from memory. 2t.grib2 contains a
        // single GRIB message so we should still get one output.
        let bytes = std::fs::read(testdata("2t.grib2")).expect("read 2t.grib2");
        let opts = ConvertOptions {
            grouping: Grouping::OneToOne,
            ..Default::default()
        };
        let result = convert_grib_buffer(bytes, &opts).expect("convert buffer");
        assert_eq!(result.len(), 1);
    }

    #[test]
    fn buffer_preserve_all_keys() {
        // Check that the `preserve_all_keys` flag routes through the
        // buffer path identically to the file path.
        let bytes = std::fs::read(testdata("2t.grib2")).expect("read 2t.grib2");
        let opts = ConvertOptions {
            preserve_all_keys: true,
            ..Default::default()
        };
        let messages = convert_grib_buffer(bytes, &opts).expect("convert buffer");
        let meta = tensogram::decode_metadata(&messages[0]).expect("decode metadata");
        assert!(
            meta.base.iter().any(|entry| entry.contains_key("grib")),
            "preserve_all_keys should populate the grib sub-object"
        );
    }

    #[test]
    fn buffer_empty_returns_error() {
        // An empty buffer must surface *some* error — not a panic and
        // not a silent success.  We intentionally do NOT assert on the
        // exact variant here — what matters is that the caller gets a
        // clean `Result::Err` (`GribError::NoMessages` today).
        let result = convert_grib_buffer(Vec::new(), &ConvertOptions::default());
        assert!(result.is_err(), "empty buffer must produce an error");
    }
}
