// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! Shared encoding/filter/compression pipeline helpers for importers.
//!
//! Both `tensogram-grib` and `tensogram-netcdf` accept the same set of CLI
//! flags (`--encoding` / `--bits` / `--filter` / `--compression` /
//! `--compression-level`) and translate them into
//! [`DataObjectDescriptor`] fields + `params` map entries in exactly the
//! same way. This module centralises that translation so the two
//! importers cannot drift out of sync.
//!
//! ## Usage
//!
//! ```no_run
//! use tensogram::pipeline::{DataPipeline, PackingValues, apply_pipeline};
//! use tensogram::types::{ByteOrder, DataObjectDescriptor};
//! use tensogram::Dtype;
//! use std::collections::BTreeMap;
//!
//! let mut desc = DataObjectDescriptor {
//!     obj_type: "ntensor".to_string(),
//!     ndim: 1,
//!     shape: vec![4],
//!     strides: vec![1],
//!     dtype: Dtype::Float64,
//!     byte_order: ByteOrder::Little,
//!     encoding: "none".to_string(),
//!     filter: "none".to_string(),
//!     compression: "none".to_string(),
//!     masks: None,
//!     params: BTreeMap::new(),
//! };
//!
//! let pipeline = DataPipeline {
//!     compression: "zstd".to_string(),
//!     ..Default::default()
//! };
//!
//! let values = [1.0_f64, 2.0, 3.0, 4.0];
//! let values = Some(PackingValues::Float64(&values));
//! apply_pipeline(&mut desc, values, &pipeline, "my_var").unwrap();
//! assert_eq!(desc.compression, "zstd");
//! ```

use ciborium::Value as CborValue;
use tensogram_encodings::simple_packing;

use crate::Dtype;
use crate::encode::{name_packing_for_compression, unsupported_codec_input};
use crate::types::DataObjectDescriptor;

/// Default bit count for `simple_packing` when the caller did not
/// supply `--bits N` to the converter CLIs (or omitted
/// [`DataPipeline::bits`] when calling [`apply_pipeline`] directly).
///
/// 16 bits is a reasonable default for typical scientific data —
/// preserves ~4-decimal-digit precision per value while halving the
/// payload size vs. raw f64.  Hard-coding the value here (rather than
/// in two `unwrap_or(16)` call sites) makes the default discoverable
/// through Cargo doc and easy to bump in one place.
pub const DEFAULT_SIMPLE_PACKING_BITS: u32 = 16;

/// The szip settings used for values that are encoded, when the caller does not
/// give them: a reference sample interval of 128 blocks, blocks of 16 samples,
/// and preprocessing (`AEC_DATA_PREPROCESS`).  The encoders and the converters
/// write them into the object.
const SZIP_DEFAULTS: [(&str, u64); 3] = [
    ("szip_rsi", 128),
    ("szip_block_size", 16),
    ("szip_flags", 8),
];

/// Give an szip descriptor each setting of [`SZIP_DEFAULTS`] that it does not
/// hold.  A setting that it holds is left as it is, also one that is invalid.
///
/// Only for values that are about to be encoded: the settings of bytes that are
/// encoded already say how those were made, so nothing can stand in for them.
pub(crate) fn fill_szip_defaults(desc: &mut DataObjectDescriptor) {
    if desc.compression != "szip" {
        return;
    }
    for (key, value) in SZIP_DEFAULTS {
        desc.params
            .entry(key.to_string())
            .or_insert_with(|| CborValue::Integer(value.into()));
    }
}

/// Encoding/filter/compression configuration for data objects.
///
/// Defaults to all `"none"` — produces uncompressed raw little-endian
/// payloads identical to the pre-pipeline behaviour. This is the shared
/// type used by both `tensogram-grib` and `tensogram-netcdf`; the two
/// crates re-export it from their own `lib.rs` for convenience.
#[derive(Debug, Clone)]
pub struct DataPipeline {
    /// Encoding stage: `"none"` (default) or `"simple_packing"`.
    pub encoding: String,
    /// Bits per value for `simple_packing`. Defaults to 16 when `None`.
    pub bits: Option<u32>,
    /// Filter stage: `"none"` (default) or `"shuffle"`.
    pub filter: String,
    /// Compression codec: `"none"` (default), `"zstd"`, `"lz4"`,
    /// `"blosc2"`, or `"szip"`.
    pub compression: String,
    /// Optional compression level (used by `zstd` and `blosc2`; ignored
    /// by other codecs).
    pub compression_level: Option<i32>,
}

impl Default for DataPipeline {
    fn default() -> Self {
        Self {
            encoding: "none".to_string(),
            bits: None,
            filter: "none".to_string(),
            compression: "none".to_string(),
            compression_level: None,
        }
    }
}

/// The values `simple_packing` computes its parameters from, in the float type
/// the caller holds them in.
///
/// The parameters of float32 values are those of the same values as float64.
#[derive(Debug, Clone, Copy)]
pub enum PackingValues<'a> {
    Float32(&'a [f32]),
    Float64(&'a [f64]),
}

/// Apply a [`DataPipeline`] to a [`DataObjectDescriptor`] by setting its
/// `encoding` / `filter` / `compression` fields and populating `params`.
///
/// `values` carries the data that `simple_packing` computes its parameters
/// from.  It is ignored by every other encoding, and may then be `None`.
/// `simple_packing` packs float32 and float64 objects only, as
/// `desc.dtype` says.  On any error `desc` is unchanged: nothing is skipped,
/// downgraded or left half applied.
///
/// With `simple_packing` and szip compression, a bit count from 1 to 32 that
/// does not fill whole bytes sets the encoding `simple_packing_aligned`.
///
/// `var_label` is embedded in error messages for human-readable
/// diagnostics — typically the variable name (`"temperature"`) or
/// something like `"GRIB message"`.
///
/// # Errors
///
/// Returns a human-readable error string when:
/// - `pipeline.encoding`, `pipeline.filter`, or `pipeline.compression`
///   is not one of the recognised values.
/// - `pipeline.encoding == "simple_packing"` is requested for a dtype other
///   than float32 and float64.
/// - `pipeline.encoding == "simple_packing"` is requested but `values` is
///   `None`.
/// - `simple_packing::compute_params` rejects the input (NaN, Inf,
///   `bits_per_value > 64`, or a range of values that no scale factor fits).
/// - The compression cannot take the object: `szip` works with
///   `simple_packing` of 0 to 32 bits and no filter, or else with samples of
///   8, 16, 24 or 32 bits.
///
/// Strict-input contract: this helper does not silently downgrade, which
/// would hide data-quality and configuration mistakes from callers.
pub fn apply_pipeline(
    desc: &mut DataObjectDescriptor,
    values: Option<PackingValues<'_>>,
    pipeline: &DataPipeline,
    var_label: &str,
) -> Result<(), String> {
    // The stages are applied to a copy, which replaces `desc` only when all of
    // them succeed.
    let mut staged = desc.clone();
    apply_stages(&mut staged, values, pipeline, var_label)?;
    *desc = staged;
    Ok(())
}

/// The stages of [`apply_pipeline`], applied in order to `desc`.  An error
/// leaves the stages before it in place.
fn apply_stages(
    desc: &mut DataObjectDescriptor,
    values: Option<PackingValues<'_>>,
    pipeline: &DataPipeline,
    var_label: &str,
) -> Result<(), String> {
    // ── Encoding stage ─────────────────────────────────────────────────
    let mut applied_simple_packing = false;
    match pipeline.encoding.as_str() {
        "none" => {}
        "simple_packing" => {
            if !matches!(desc.dtype, Dtype::Float32 | Dtype::Float64) {
                return Err(format!(
                    "simple_packing cannot pack {var_label}: its dtype is {}, and only \
                     float32 and float64 can be packed. Use encoding=\"none\" for this \
                     variable.",
                    desc.dtype
                ));
            }
            let Some(values) = values else {
                return Err(format!(
                    "simple_packing was asked for {var_label}, but no values were given to \
                     compute its parameters from. Pass the values, or use encoding=\"none\" \
                     for this variable."
                ));
            };
            let bits = pipeline.bits.unwrap_or(DEFAULT_SIMPLE_PACKING_BITS);
            // Hard-fail on any `compute_params` error — most often NaN or Inf
            // in the input data.  The remedy hint fits every failure mode:
            // fix the data, or pick a different encoding (which also covers
            // `BitsPerValueTooLarge` via `--bits`).
            let params = match values {
                PackingValues::Float32(values) => {
                    simple_packing::compute_params_f32(values, bits, 0)
                }
                PackingValues::Float64(values) => simple_packing::compute_params(values, bits, 0),
            }
            .map_err(|e| {
                format!(
                    "simple_packing failed for {var_label}: {e}. \
                     Pre-process the data or choose a different \
                     encoding (e.g. encoding=\"none\")."
                )
            })?;
            desc.encoding = "simple_packing".to_string();
            desc.params.insert(
                "sp_reference_value".to_string(),
                CborValue::Float(params.reference_value),
            );
            desc.params.insert(
                "sp_binary_scale_factor".to_string(),
                CborValue::Integer((i64::from(params.binary_scale_factor)).into()),
            );
            desc.params.insert(
                "sp_decimal_scale_factor".to_string(),
                CborValue::Integer((i64::from(params.decimal_scale_factor)).into()),
            );
            desc.params.insert(
                "sp_bits_per_value".to_string(),
                CborValue::Integer((i64::from(params.bits_per_value)).into()),
            );
            applied_simple_packing = true;
        }
        other => {
            return Err(format!(
                "unknown encoding '{other}'; expected 'none' or 'simple_packing'"
            ));
        }
    }

    // ── Filter stage ───────────────────────────────────────────────────
    match pipeline.filter.as_str() {
        "none" => {}
        "shuffle" => {
            desc.filter = "shuffle".to_string();
            // shuffle is run AFTER encoding by the pipeline, so the
            // element size is the *post-encoding* byte width:
            //   - simple_packing applied → ⌈bpv/8⌉
            //   - otherwise → native dtype byte width
            let element_size = if applied_simple_packing {
                let bpv = pipeline.bits.unwrap_or(DEFAULT_SIMPLE_PACKING_BITS) as usize;
                bpv.div_ceil(8).max(1)
            } else {
                desc.dtype.byte_width()
            };
            desc.params.insert(
                "shuffle_element_size".to_string(),
                CborValue::Integer((element_size as i64).into()),
            );
        }
        other => {
            return Err(format!(
                "unknown filter '{other}'; expected 'none' or 'shuffle'"
            ));
        }
    }

    // ── Compression stage ──────────────────────────────────────────────
    match pipeline.compression.as_str() {
        "none" => {}
        "zstd" => {
            desc.compression = "zstd".to_string();
            let level = pipeline.compression_level.unwrap_or(3);
            desc.params.insert(
                "zstd_level".to_string(),
                CborValue::Integer((i64::from(level)).into()),
            );
        }
        "lz4" => {
            desc.compression = "lz4".to_string();
        }
        "blosc2" => {
            desc.compression = "blosc2".to_string();
            let clevel = pipeline.compression_level.unwrap_or(5);
            desc.params.insert(
                "blosc2_clevel".to_string(),
                CborValue::Integer((i64::from(clevel)).into()),
            );
            // Default sub-codec — users wanting a different one should
            // construct a `DataObjectDescriptor` manually.
            desc.params.insert(
                "blosc2_codec".to_string(),
                CborValue::Text("lz4".to_string()),
            );
        }
        "szip" => {
            desc.compression = "szip".to_string();
            // A converter has no option for these: the defaults replace
            // whatever the descriptor held.
            for (key, value) in SZIP_DEFAULTS {
                desc.params
                    .insert(key.to_string(), CborValue::Integer(value.into()));
            }
        }
        other => {
            return Err(format!(
                "unknown compression '{other}'; expected one of: none, zstd, lz4, blosc2, szip"
            ));
        }
    }

    name_packing_for_compression(desc);

    // Refuse here what encoding would refuse, so that a converter stops
    // before it has written anything.
    if let Some(reason) = unsupported_codec_input(desc, desc.dtype) {
        return Err(format!("{var_label}: {reason}"));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::types::ByteOrder;

    fn mk_desc() -> DataObjectDescriptor {
        DataObjectDescriptor {
            obj_type: "ntensor".to_string(),
            ndim: 1,
            shape: vec![4],
            strides: vec![1],
            dtype: Dtype::Float64,
            byte_order: ByteOrder::Little,
            encoding: "none".to_string(),
            filter: "none".to_string(),
            compression: "none".to_string(),
            params: BTreeMap::new(),
            masks: None,
        }
    }

    fn int_param(desc: &DataObjectDescriptor, key: &str) -> i64 {
        match desc.params.get(key) {
            Some(CborValue::Integer(i)) => {
                let n: i128 = (*i).into();
                n as i64
            }
            other => panic!("{key} not an integer: {other:?}"),
        }
    }

    // ── Defaults ────────────────────────────────────────────────────

    #[test]
    fn default_pipeline_is_all_none() {
        let p = DataPipeline::default();
        assert_eq!(p.encoding, "none");
        assert_eq!(p.filter, "none");
        assert_eq!(p.compression, "none");
        assert!(p.bits.is_none());
        assert!(p.compression_level.is_none());
    }

    #[test]
    fn default_pipeline_leaves_descriptor_unchanged() {
        let mut desc = mk_desc();
        let values = [1.0, 2.0, 3.0, 4.0];
        apply_pipeline(
            &mut desc,
            Some(PackingValues::Float64(&values)),
            &DataPipeline::default(),
            "x",
        )
        .unwrap();
        assert_eq!(desc.encoding, "none");
        assert_eq!(desc.filter, "none");
        assert_eq!(desc.compression, "none");
        assert!(desc.params.is_empty());
    }

    // ── Encoding ────────────────────────────────────────────────────

    #[test]
    fn simple_packing_populates_four_params() {
        let mut desc = mk_desc();
        let p = DataPipeline {
            encoding: "simple_packing".to_string(),
            bits: Some(16),
            ..Default::default()
        };
        let values = [0.0_f64, 1.0, 2.0, 3.0];
        apply_pipeline(&mut desc, Some(PackingValues::Float64(&values)), &p, "test").unwrap();
        assert_eq!(desc.encoding, "simple_packing");
        assert_eq!(int_param(&desc, "sp_bits_per_value"), 16);
        assert_eq!(int_param(&desc, "sp_decimal_scale_factor"), 0);
        assert!(desc.params.contains_key("sp_reference_value"));
        assert!(desc.params.contains_key("sp_binary_scale_factor"));
    }

    fn packing_16_bits() -> DataPipeline {
        DataPipeline {
            encoding: "simple_packing".to_string(),
            bits: Some(16),
            ..Default::default()
        }
    }

    #[test]
    fn simple_packing_of_another_dtype_names_the_two_supported_ones() {
        let values = [1.0_f64, 2.0, 3.0, 4.0];
        for values in [None, Some(PackingValues::Float64(&values))] {
            for dtype in [Dtype::Int32, Dtype::Float16, Dtype::Complex64] {
                let mut desc = mk_desc();
                desc.dtype = dtype;
                let err =
                    apply_pipeline(&mut desc, values, &packing_16_bits(), "int_var").unwrap_err();
                for word in [
                    "simple_packing",
                    "int_var",
                    "float32",
                    "float64",
                    &dtype.to_string(),
                ] {
                    assert!(err.contains(word), "{word}: {err}");
                }
                assert!(!err.contains("no values"), "{err}");
                // Descriptor must be unchanged on error — no half-baked state.
                assert_eq!(desc.encoding, "none");
                assert!(desc.params.is_empty());
            }
        }
    }

    #[test]
    fn simple_packing_without_values_says_that_none_were_given() {
        for dtype in [Dtype::Float32, Dtype::Float64] {
            let mut desc = mk_desc();
            desc.dtype = dtype;
            let err = apply_pipeline(&mut desc, None, &packing_16_bits(), "float_var").unwrap_err();
            assert!(err.contains("simple_packing"), "{err}");
            assert!(err.contains("float_var"), "{err}");
            assert!(err.contains("no values"), "{err}");
            assert!(!err.contains("cast"), "{err}");
            assert_eq!(desc.encoding, "none");
            assert!(desc.params.is_empty());
        }
    }

    #[test]
    fn an_error_in_a_later_stage_leaves_the_descriptor_unchanged() {
        let values = [1.0_f64, 2.0, 3.0, 4.0];
        for encoding in ["none", "simple_packing"] {
            for (filter, compression) in [
                ("wibble", "none"),
                ("none", "bogus"),
                ("shuffle", "bogus"),
                ("wibble", "zstd"),
            ] {
                let mut desc = mk_desc();
                desc.params
                    .insert("note".to_string(), CborValue::Text("kept".to_string()));
                let before = desc.clone();
                let p = DataPipeline {
                    encoding: encoding.to_string(),
                    filter: filter.to_string(),
                    compression: compression.to_string(),
                    ..Default::default()
                };
                let values = Some(PackingValues::Float64(&values));
                apply_pipeline(&mut desc, values, &p, "x").unwrap_err();
                assert_eq!(desc.encoding, before.encoding, "{encoding} {filter}");
                assert_eq!(desc.filter, before.filter, "{encoding} {filter}");
                assert_eq!(desc.compression, before.compression);
                assert_eq!(desc.params, before.params, "{encoding} {filter}");
            }
        }
    }

    #[test]
    fn float32_values_give_the_parameters_of_the_same_values_as_float64() {
        let narrow = [270.0_f32, 273.15, 281.4, 300.0];
        let wide = narrow.map(f64::from);
        let mut desc32 = mk_desc();
        desc32.dtype = Dtype::Float32;
        let mut desc64 = mk_desc();
        let p = packing_16_bits();
        apply_pipeline(&mut desc32, Some(PackingValues::Float32(&narrow)), &p, "x").unwrap();
        apply_pipeline(&mut desc64, Some(PackingValues::Float64(&wide)), &p, "x").unwrap();
        assert_eq!(desc32.encoding, "simple_packing");
        assert_eq!(desc32.params, desc64.params);

        // The descriptor encodes the float32 values it was built from.
        let data: Vec<u8> = narrow.iter().flat_map(|v| v.to_le_bytes()).collect();
        let message = crate::encode(
            &Default::default(),
            &[(&desc32, &data)],
            &Default::default(),
        )
        .unwrap();
        let (_, objects) = crate::decode(&message, &Default::default()).unwrap();
        for (&value, bytes) in narrow.iter().zip(objects[0].1.as_chunks::<4>().0) {
            let out = f32::from_ne_bytes(*bytes);
            assert!((value - out).abs() < 0.001, "{value} -> {out}");
        }
    }

    #[test]
    fn float32_values_with_nan_fail_as_float64_values_do() {
        let mut desc = mk_desc();
        desc.dtype = Dtype::Float32;
        let values = [1.0_f32, f32::NAN];
        let err = apply_pipeline(
            &mut desc,
            Some(PackingValues::Float32(&values)),
            &packing_16_bits(),
            "nan_var",
        )
        .unwrap_err();
        assert!(err.contains("nan_var") && err.contains("NaN"), "{err}");
    }

    #[test]
    fn simple_packing_with_nan_values_fails_hard() {
        // Post-0.17: NaN in input to simple_packing is a hard failure.
        // The converter no longer silently downgrades to encoding="none"
        // because that hid data-quality problems from callers.
        let mut desc = mk_desc();
        let p = DataPipeline {
            encoding: "simple_packing".to_string(),
            ..Default::default()
        };
        let values = [1.0_f64, f64::NAN, 3.0];
        let err = apply_pipeline(
            &mut desc,
            Some(PackingValues::Float64(&values)),
            &p,
            "nan_var",
        )
        .unwrap_err();
        assert!(
            err.contains("simple_packing"),
            "error should name the encoding: {err}"
        );
        assert!(
            err.contains("nan_var"),
            "error should name the variable: {err}"
        );
        assert!(
            err.contains("NaN"),
            "error should name the trigger kind: {err}"
        );
    }

    #[test]
    fn simple_packing_with_inf_values_fails_hard() {
        // Sibling of the NaN hard-fail.  `simple_packing::compute_params`
        // rejects Inf in input (added in 0.16); this pins that the
        // converter propagates rather than silently downgrading.
        let mut desc = mk_desc();
        let p = DataPipeline {
            encoding: "simple_packing".to_string(),
            ..Default::default()
        };
        let values = [1.0_f64, f64::INFINITY, 3.0];
        let err = apply_pipeline(
            &mut desc,
            Some(PackingValues::Float64(&values)),
            &p,
            "inf_var",
        )
        .unwrap_err();
        assert!(
            err.contains("simple_packing"),
            "error should name the encoding: {err}"
        );
        assert!(
            err.contains("inf_var"),
            "error should name the variable: {err}"
        );
        // The underlying PackingError::InfiniteValue stringifies as "Inf value at index N".
        assert!(
            err.to_lowercase().contains("inf"),
            "error should name the trigger kind: {err}"
        );
    }

    #[test]
    fn simple_packing_with_finite_data_still_succeeds() {
        // Regression guard: the hard-fail must not break the happy path.
        let mut desc = mk_desc();
        let p = DataPipeline {
            encoding: "simple_packing".to_string(),
            bits: Some(12),
            ..Default::default()
        };
        let values = [1.0_f64, 2.0, 3.0, 4.0];
        apply_pipeline(
            &mut desc,
            Some(PackingValues::Float64(&values)),
            &p,
            "clean_var",
        )
        .unwrap();
        assert_eq!(desc.encoding, "simple_packing");
        assert!(desc.params.contains_key("sp_reference_value"));
    }

    // (Wave 1.8 removed the soft-fail behaviour — see
    // `simple_packing_with_no_values_is_a_hard_error` above.)

    #[test]
    fn unknown_encoding_errors() {
        let mut desc = mk_desc();
        let p = DataPipeline {
            encoding: "magic_packing".to_string(),
            ..Default::default()
        };
        let err = apply_pipeline(&mut desc, None, &p, "x").unwrap_err();
        assert!(err.contains("magic_packing"));
        assert!(err.contains("simple_packing"));
    }

    // ── Filter ──────────────────────────────────────────────────────

    #[test]
    fn shuffle_on_raw_f64_uses_native_byte_width() {
        let mut desc = mk_desc(); // f64 → 8 bytes
        let p = DataPipeline {
            filter: "shuffle".to_string(),
            ..Default::default()
        };
        apply_pipeline(&mut desc, None, &p, "x").unwrap();
        assert_eq!(desc.filter, "shuffle");
        assert_eq!(int_param(&desc, "shuffle_element_size"), 8);
    }

    #[test]
    fn shuffle_on_simple_packed_uses_post_pack_byte_width() {
        let mut desc = mk_desc();
        let p = DataPipeline {
            encoding: "simple_packing".to_string(),
            bits: Some(16),
            filter: "shuffle".to_string(),
            ..Default::default()
        };
        let values = [0.0_f64, 1.0, 2.0, 3.0];
        apply_pipeline(&mut desc, Some(PackingValues::Float64(&values)), &p, "x").unwrap();
        assert_eq!(desc.filter, "shuffle");
        assert_eq!(
            int_param(&desc, "shuffle_element_size"),
            2,
            "16-bit packed → 2-byte elements"
        );
    }

    #[test]
    fn shuffle_with_24bit_packing_rounds_up() {
        let mut desc = mk_desc();
        let p = DataPipeline {
            encoding: "simple_packing".to_string(),
            bits: Some(24),
            filter: "shuffle".to_string(),
            ..Default::default()
        };
        let values = [0.0_f64, 1.0, 2.0, 3.0];
        apply_pipeline(&mut desc, Some(PackingValues::Float64(&values)), &p, "x").unwrap();
        assert_eq!(int_param(&desc, "shuffle_element_size"), 3);
    }

    #[test]
    fn unknown_filter_errors() {
        let mut desc = mk_desc();
        let p = DataPipeline {
            filter: "wibble".to_string(),
            ..Default::default()
        };
        let err = apply_pipeline(&mut desc, None, &p, "x").unwrap_err();
        assert!(err.contains("wibble"));
    }

    // ── Compression ─────────────────────────────────────────────────

    #[test]
    fn zstd_with_default_level() {
        let mut desc = mk_desc();
        let p = DataPipeline {
            compression: "zstd".to_string(),
            ..Default::default()
        };
        apply_pipeline(&mut desc, None, &p, "x").unwrap();
        assert_eq!(desc.compression, "zstd");
        assert_eq!(int_param(&desc, "zstd_level"), 3);
    }

    #[test]
    fn zstd_with_custom_level() {
        let mut desc = mk_desc();
        let p = DataPipeline {
            compression: "zstd".to_string(),
            compression_level: Some(9),
            ..Default::default()
        };
        apply_pipeline(&mut desc, None, &p, "x").unwrap();
        assert_eq!(int_param(&desc, "zstd_level"), 9);
    }

    #[test]
    fn lz4_has_no_params() {
        let mut desc = mk_desc();
        let p = DataPipeline {
            compression: "lz4".to_string(),
            ..Default::default()
        };
        apply_pipeline(&mut desc, None, &p, "x").unwrap();
        assert_eq!(desc.compression, "lz4");
        assert!(desc.params.is_empty());
    }

    #[test]
    fn blosc2_with_custom_level() {
        let mut desc = mk_desc();
        let p = DataPipeline {
            compression: "blosc2".to_string(),
            compression_level: Some(7),
            ..Default::default()
        };
        apply_pipeline(&mut desc, None, &p, "x").unwrap();
        assert_eq!(desc.compression, "blosc2");
        assert_eq!(int_param(&desc, "blosc2_clevel"), 7);
        match desc.params.get("blosc2_codec") {
            Some(CborValue::Text(s)) => assert_eq!(s, "lz4"),
            other => panic!("blosc2_codec should be lz4: {other:?}"),
        }
    }

    #[test]
    fn szip_sets_defaults() {
        // szip takes no float64 values as they are.
        let mut desc = mk_desc();
        desc.dtype = Dtype::Float32;
        let p = DataPipeline {
            compression: "szip".to_string(),
            ..Default::default()
        };
        apply_pipeline(&mut desc, None, &p, "x").unwrap();
        assert_eq!(desc.compression, "szip");
        assert_eq!(int_param(&desc, "szip_rsi"), 128);
        assert_eq!(int_param(&desc, "szip_block_size"), 16);
        assert_eq!(int_param(&desc, "szip_flags"), 8);
    }

    #[test]
    fn unknown_compression_errors() {
        let mut desc = mk_desc();
        let p = DataPipeline {
            compression: "bogus".to_string(),
            ..Default::default()
        };
        let err = apply_pipeline(&mut desc, None, &p, "x").unwrap_err();
        assert!(err.contains("bogus"));
    }

    // ── Combined ────────────────────────────────────────────────────

    #[test]
    fn full_pipeline_simple_packing_shuffle_zstd() {
        let mut desc = mk_desc();
        let p = DataPipeline {
            encoding: "simple_packing".to_string(),
            bits: Some(24),
            filter: "shuffle".to_string(),
            compression: "zstd".to_string(),
            compression_level: Some(5),
        };
        let values = [1.0_f64, 2.0, 3.0, 4.0];
        apply_pipeline(&mut desc, Some(PackingValues::Float64(&values)), &p, "x").unwrap();
        assert_eq!(desc.encoding, "simple_packing");
        assert_eq!(desc.filter, "shuffle");
        assert_eq!(desc.compression, "zstd");
        assert_eq!(int_param(&desc, "sp_bits_per_value"), 24);
        assert_eq!(int_param(&desc, "shuffle_element_size"), 3);
        assert_eq!(int_param(&desc, "zstd_level"), 5);
    }
}
