// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! GRIB export: reconstruct GRIB messages from a Tensogram message.
//!
//! Reads each object's `base[i]["grib_repro"]` reconstruct key-set and its
//! decoded `f64` values, builds a message from an ecCodes sample, sets the
//! captured keys + values, and re-emits GRIB.  This is the reverse of
//! [`crate::convert_grib_file`].  See `plans/GRIB_NETCDF_ROUNDTRIP.md`.
//!
//! Scope: the grids of [`SAMPLES`] and the product templates of
//! [`PRODUCT_TEMPLATES`].  The WMO geometry / product / packing / level keys,
//! the identification section, and the ECMWF local-use section (section 2) are
//! restored — `grib_compare` on all keys is clean for the real ECMWF field
//! `2t.grib2`.  Each rebuilt message is read back, and refused when its
//! parameter, product, grid, level or values are not the source's.
//!
//! NaN is a missing point: the rebuilt message marks it in a bitmap.

use std::borrow::Cow;
use std::collections::BTreeMap;

use ciborium::Value as CborValue;
use eccodes::GribMessage;

use tensogram::types::{ByteOrder, GlobalMetadata};
use tensogram::{DecodeOptions, Dtype, decode};

use crate::error::GribError;
use crate::library;
use crate::metadata::{
    LAYER_KEYS, MISSING_COUNT_KEY, PRODUCT_TEMPLATES, TEMPLATE_KEY, USUAL_MISSING_VALUE,
    coded_groups, product_keys, read_cbor, read_code, read_coded, read_string, says_the_same,
    value_outside,
};

/// The grids that can be rebuilt, each with the ecCodes sample it starts
/// from.  Other grids need keys that are not stored, such as the projection or
/// the rotation of the pole, so they are refused.
///
/// The samples are resolved by the C library itself: it looks in
/// `ECCODES_SAMPLES_PATH` first and then among its own samples, which MEMFS
/// keeps inside the library.
const SAMPLES: &[(&str, &str)] = &[
    ("regular_ll", "regular_ll_sfc_grib2"),
    ("regular_gg", "regular_gg_sfc_grib2"),
    ("reduced_gg", "reduced_gg_sfc_grib2"),
    ("reduced_ll", "reduced_ll_sfc_grib2"),
];

/// Keys set *first*, in this order, because they select templates / sizing /
/// sections.  ecCodes is order-sensitive: the identification and grid template
/// must precede the local section, which must precede the mars keys it defines,
/// and packing/precision must precede the values.  Remaining keys are set after
/// (tolerant of read-only rejects).
const PRIORITY_KEYS: &[&str] = &[
    "edition",
    "tablesVersion",
    "centre",
    "subCentre",
    "gridType",
    "setLocalDefinition",
    "grib2LocalSectionNumber",
    TEMPLATE_KEY,
    "packingType",
    "bitsPerValue",
];

/// Keys set *last*, before the values, in this order: the type of level resets
/// the level, and the parameter may set both.  `pv` holds the coefficients of
/// model levels.
const LEVEL_KEYS: &[&str] = &["typeOfLevel", "pv", "level", "topLevel", "bottomLevel"];

/// The keys of the packing, which say how the values are coded and nothing
/// about what they are.
const PACKING_KEYS: &[&str] = &[
    "packingType",
    "bitsPerValue",
    "decimalScaleFactor",
    "precision",
];

/// Names that follow from `paramId`, and are not set when there is one:
/// a short name may stand for another parameter.
const PARAMETER_NAMES: &[&str] = &["shortName", "name", "units"];

/// The keys that say what was measured and when, where the points are and at
/// which level.  What the source had of them, a rebuilt message must have too.
const CHECKED_KEYS: &[&str] = &[
    "precision",
    "paramId",
    "dataDate",
    "dataTime",
    "stepType",
    "stepRange",
    "gridType",
    "N",
    "Ni",
    "Nj",
    "pl",
    "iScansNegatively",
    "jScansPositively",
    "jPointsAreConsecutive",
    "alternativeRowScanning",
    "latitudeOfFirstGridPointInDegrees",
    "longitudeOfFirstGridPointInDegrees",
    "latitudeOfLastGridPointInDegrees",
    "longitudeOfLastGridPointInDegrees",
    "iDirectionIncrementInDegrees",
    "jDirectionIncrementInDegrees",
    "bitmapPresent",
    "shapeOfTheEarth",
    "typeOfLevel",
    "pv",
    "level",
    "topLevel",
    "bottomLevel",
];

/// Reconstruct a GRIB file (one message per data object) from a Tensogram
/// message produced by [`crate::convert_grib_file`] / [`crate::convert_grib_buffer`].
///
/// # Errors
///
/// - [`GribError::InvalidData`] — the message is not decodable, an object is
///   not `float64`, an object lacks the `grib_repro` key-set (i.e. was not
///   produced by `convert-grib`), its grid or product template is not one of
///   those that can be rebuilt, it holds an infinite value, or the rebuilt
///   message would not have its parameter, product, grid, level and values.
/// - [`GribError::EcCodes`] — ecCodes rejected a key or failed to encode.
/// - [`GribError::UnsuitableLibrary`] — the ecCodes in use is too old or has
///   no MEMFS.
pub fn to_grib(message: &[u8]) -> Result<Vec<u8>, GribError> {
    library::require_usable()?;
    let (meta, objects) = decode(message, &DecodeOptions::default())
        .map_err(|e| GribError::InvalidData(format!("decode tensogram message: {e}")))?;

    let mut out = Vec::new();
    for (i, (desc, payload)) in objects.iter().enumerate() {
        let repro = repro_keys(&meta, i)?;
        let values = payload_to_f64(desc.dtype, desc.byte_order, payload)?;
        out.extend_from_slice(&reconstruct_message(i, &repro, &values)?);
    }
    Ok(out)
}

/// Pull the flat `grib_repro` key map for object `i` out of the metadata.
fn repro_keys(meta: &GlobalMetadata, i: usize) -> Result<BTreeMap<String, CborValue>, GribError> {
    let entry = meta
        .base
        .get(i)
        .ok_or_else(|| GribError::InvalidData(format!("no base metadata for object {i}")))?;
    let Some(CborValue::Map(m)) = entry.get("grib_repro") else {
        return Err(GribError::InvalidData(format!(
            "object {i} has no 'grib_repro' key-set; was it produced by convert-grib?"
        )));
    };
    let mut keys = BTreeMap::new();
    for (k, v) in m {
        if let CborValue::Text(name) = k {
            keys.insert(name.clone(), v.clone());
        }
    }
    Ok(keys)
}

/// Decode the object payload into `f64` grid-point values.
fn payload_to_f64(dtype: Dtype, order: ByteOrder, bytes: &[u8]) -> Result<Vec<f64>, GribError> {
    if dtype != Dtype::Float64 {
        return Err(GribError::InvalidData(format!(
            "to-grib expects float64 objects, got {dtype}"
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 8);
    for &chunk in bytes.as_chunks::<8>().0 {
        out.push(match order {
            ByteOrder::Little => f64::from_le_bytes(chunk),
            ByteOrder::Big => f64::from_be_bytes(chunk),
        });
    }
    Ok(out)
}

/// The sample to rebuild a grid of this type from.
fn sample_of(object: usize, repro: &BTreeMap<String, CborValue>) -> Result<&str, GribError> {
    let grid = repro
        .get("gridType")
        .and_then(CborValue::as_text)
        .unwrap_or("unknown");
    if let Some((_, sample)) = SAMPLES.iter().find(|(name, _)| *name == grid) {
        // Without the length of each row, the sample's own rows would stay.
        if grid.starts_with("reduced_") && !repro.contains_key("pl") {
            return Err(refused(
                object,
                "the lengths of the rows of its reduced grid ('pl') are not stored",
            ));
        }
        return Ok(sample);
    }
    let supported: Vec<_> = SAMPLES.iter().map(|(name, _)| *name).collect();
    Err(refused(
        object,
        &format!(
            "it is on a '{grid}' grid, and only these grids can be rebuilt: {}",
            supported.join(", ")
        ),
    ))
}

fn refused(object: usize, why: &str) -> GribError {
    GribError::InvalidData(format!(
        "cannot rebuild the GRIB message of object {object}: {why}"
    ))
}

fn integer(repro: &BTreeMap<String, CborValue>, key: &str) -> Option<i64> {
    let value = repro.get(key)?.as_integer()?;
    i64::try_from(value).ok()
}

/// The product definition template of a message of edition 2: the one stored,
/// else that of a single forecast, at one time (4.0) or over an interval (4.8).
fn template_of(repro: &BTreeMap<String, CborValue>) -> i64 {
    integer(repro, TEMPLATE_KEY).unwrap_or_else(|| {
        let statistic = repro
            .get("stepType")
            .and_then(CborValue::as_text)
            .is_some_and(|step_type| step_type != "instant");
        if statistic { 8 } else { 0 }
    })
}

/// Refuse a product of which not every key is stored.
fn check_product(
    object: usize,
    repro: &BTreeMap<String, CborValue>,
    edition: i64,
) -> Result<(), GribError> {
    if edition == 1 {
        return match integer(repro, "localDefinitionNumber") {
            Some(number) if number != 1 => Err(refused(
                object,
                &format!(
                    "the keys of its local definition {number} are not stored, and only local \
                     definition 1 can be rebuilt"
                ),
            )),
            _ => Ok(()),
        };
    }
    let template = template_of(repro);
    if !PRODUCT_TEMPLATES
        .iter()
        .any(|&(number, _)| number == template)
    {
        let supported: Vec<_> = PRODUCT_TEMPLATES
            .iter()
            .map(|(number, _)| format!("4.{number}"))
            .collect();
        return Err(refused(
            object,
            &format!(
                "it has product definition template 4.{template}, and only these templates can \
                 be rebuilt: {}",
                supported.join(", ")
            ),
        ));
    }
    match integer(repro, "numberOfTimeRange") {
        Some(ranges) if ranges != 1 => Err(refused(
            object,
            &format!("it has {ranges} time ranges, and only one can be rebuilt"),
        )),
        _ => Ok(()),
    }
}

/// Build a message from the sample, set the captured keys + values, and
/// return the encoded GRIB message bytes.  The message is read back first, and
/// refused when it does not say what the source says.
fn reconstruct_message(
    object: usize,
    repro: &BTreeMap<String, CborValue>,
    values: &[f64],
) -> Result<Vec<u8>, GribError> {
    if values.iter().any(|value| value.is_infinite()) {
        return Err(refused(object, "GRIB cannot store an infinite value"));
    }
    // NaN is a missing point, marked in a bitmap.  A message of tensogram
    // 0.25.0 holds 9999 at its missing points, and says that it has a bitmap.
    let holds_9999 = !values.iter().any(|value| value.is_nan())
        && !repro.contains_key(MISSING_COUNT_KEY)
        && repro.contains_key("bitmapPresent");
    let mut msg = build_keys(object, repro, values.len())?;
    set_values(&mut msg, repro, values, holds_9999)?;

    check_keys(object, &msg, repro, values.len())?;
    check_values(object, &mut msg, values, |value| {
        value.is_nan() || (holds_9999 && value == USUAL_MISSING_VALUE)
    })?;

    Ok(msg.to_vec()?)
}

/// The coded keys of `source` with which the message rebuilt from `repro` would
/// say something else, for the converter to store.
pub(crate) fn coded_keys_to_store(
    source: &GribMessage,
    repro: &BTreeMap<String, CborValue>,
) -> Result<BTreeMap<String, CborValue>, GribError> {
    let points = source.get::<i64>("numberOfDataPoints")?;
    let points = usize::try_from(points)
        .map_err(|_| GribError::InvalidData(format!("a grid of {points} points")))?;
    // What the other keys say depends neither on the values nor on how they are
    // packed: the message is left with the sample's packing and without values.
    let mut unpacked = repro.clone();
    unpacked.retain(|key, _| !PACKING_KEYS.contains(&key.as_str()));
    let rebuilt = match build_keys(0, &unpacked, points) {
        Ok(msg) => Some(msg),
        // `to-grib` refuses such a message whatever is stored.
        Err(GribError::InvalidData(_)) => return Ok(BTreeMap::new()),
        // Nothing to compare with: store all, for `to-grib` to check.
        Err(_) => None,
    };
    let edition = integer(repro, "edition").unwrap_or(2);
    Ok(coded_groups(edition)
        .iter()
        .filter(|group| {
            rebuilt
                .as_ref()
                .is_none_or(|rebuilt| !says_the_same(source, rebuilt, group))
        })
        .flat_map(|group| group.iter())
        .filter_map(|&key| Some((key.to_string(), read_coded(source, key)?)))
        .collect())
}

/// The message that the keys make, for a field of `points` values, before the
/// values are set.  Whether it says what the keys say is for the caller to
/// check.
fn build_keys(
    object: usize,
    repro: &BTreeMap<String, CborValue>,
    points: usize,
) -> Result<GribMessage, GribError> {
    let sample = sample_of(object, repro)?;
    let edition = integer(repro, "edition").unwrap_or(2);
    check_product(object, repro, edition)?;
    let template = template_of(repro);
    let product = product_keys(edition, template);
    // These shapes come with a radius or axes of their own, which are not
    // stored.
    if let Some(shape) = repro.get("shapeOfTheEarth")
        && [1, 3, 7]
            .iter()
            .any(|&custom| *shape == CborValue::Integer(custom.into()))
    {
        return Err(refused(
            object,
            "the size of the shape of the Earth it uses is not stored",
        ));
    }
    let mut msg = GribMessage::from_sample(sample)?;

    // `setLocalDefinition` is a write-only *trigger*: it always reads back `0`,
    // so the captured value cannot recreate the section.  When the source
    // carried an ECMWF local section (evidenced by `grib2LocalSectionNumber`),
    // fire the trigger with a literal `1` to allocate section 2 before the mars
    // keys that live inside it are set.
    let has_local_section = repro.contains_key("grib2LocalSectionNumber");

    // A key that cannot be set is left as the sample has it, here and below:
    // many are derived and read-only.  The message is checked at the end.
    let set = |msg: &mut GribMessage, key: &str| {
        if let Some(value) = repro.get(key) {
            let _ = set_key(msg, key, value);
        }
    };

    // Priority keys first (order-sensitive template/sizing selectors).
    for &k in PRIORITY_KEYS {
        if k == "setLocalDefinition" {
            if has_local_section {
                let _ = set_key(&mut msg, k, &CborValue::Integer(1_i64.into()));
            }
            continue;
        }
        set(&mut msg, k);
    }
    let has_param_id = repro.contains_key("paramId");
    // 0 is the `paramId` of a parameter that has none: there is none to set.
    let unknown_parameter = integer(repro, "paramId") == Some(0);
    // A parameter of a layer can only be set once its surfaces are.
    let layer = LAYER_KEYS.iter().any(|&key| repro.contains_key(key));
    let coded = coded_groups(edition).concat();
    for k in repro.keys() {
        let k = k.as_str();
        let set_elsewhere = k == "pl"
            || k == MISSING_COUNT_KEY
            || PRIORITY_KEYS.contains(&k)
            || LEVEL_KEYS.contains(&k)
            // `discipline` selects the tables that the parameter is read in.
            || (coded.contains(&k) && k != "discipline")
            || product.contains(&k)
            || (has_param_id && PARAMETER_NAMES.contains(&k))
            || ((unknown_parameter || layer) && k == "paramId");
        if !set_elsewhere {
            set(&mut msg, k);
        }
    }
    // The rows of a reduced grid.  Edition 2 also codes the number of points.
    if repro.contains_key("pl") {
        set(&mut msg, "pl");
        let points =
            i64::try_from(points).map_err(|_| refused(object, "it has too many values"))?;
        let _ = msg.set("numberOfDataPoints", points);
    }
    for &k in LEVEL_KEYS {
        // The message has no room for `pv` until it is told to have it.
        if k == "pv" && repro.contains_key("pv") {
            let _ = msg.set("PVPresent", 1_i64);
        }
        set(&mut msg, k);
    }
    // The type of level sets the surfaces of a layer, so what the source coded
    // of them, and of its parameter, comes after it.
    for &k in LAYER_KEYS {
        set(&mut msg, k);
    }
    // Some parameters can only be set once the type of level is, so the
    // `paramId` is said again when it does not hold.  Only then: setting it can
    // move a parameter to another coding than the source had.
    if !unknown_parameter && repro.get("paramId") != read_cbor(&msg, "paramId").as_ref() {
        set(&mut msg, "paramId");
    }
    // The parameter and the local section may select another product template.
    if edition == 2 && msg.get::<i64>(TEMPLATE_KEY).ok() != Some(template) {
        msg.set(TEMPLATE_KEY, template)?;
    }
    // A range of steps holds only once the message is a statistic over time.
    if repro.get("stepRange") != read_cbor(&msg, "stepRange").as_ref() {
        set(&mut msg, "stepType");
        set(&mut msg, "stepRange");
    }
    // What the product says beyond its parameter, level and step comes last, so
    // that nothing set after it changes it.
    for &k in &product {
        set(&mut msg, k);
    }

    // What the source coded, where the keys above say less.
    for &k in &coded {
        set(&mut msg, k);
    }

    Ok(msg)
}

/// Set the values last: this sizes the data section (`numberOfValues`).
/// `holds_9999` says that the missing points hold 9999, not NaN.
fn set_values(
    msg: &mut GribMessage,
    repro: &BTreeMap<String, CborValue>,
    values: &[f64],
    holds_9999: bool,
) -> Result<(), GribError> {
    // A marker outside the range of the values stands for the missing points,
    // unless they already hold 9999.  A bitmap that marks no point is rebuilt
    // too.
    let marker =
        if values.iter().any(|value| value.is_nan()) || repro.contains_key(MISSING_COUNT_KEY) {
            Some(value_outside(values))
        } else {
            holds_9999.then_some(USUAL_MISSING_VALUE)
        };
    let marked: Cow<[f64]> = match marker {
        Some(marker) => {
            msg.set("bitmapPresent", 1_i64)?;
            msg.set("missingValue", marker)?;
            let marked = values.iter().map(|&v| if v.is_nan() { marker } else { v });
            marked.collect::<Vec<_>>().into()
        }
        None => values.into(),
    };
    msg.set("values", marked.as_ref())?;
    Ok(())
}

/// Refuse a message whose parameter, product, grid or level is not the source's.
fn check_keys(
    object: usize,
    msg: &GribMessage,
    repro: &BTreeMap<String, CborValue>,
    values: usize,
) -> Result<(), GribError> {
    let edition = integer(repro, "edition").unwrap_or(2);
    let product = product_keys(edition, template_of(repro));
    let not_kept = |key: &str| refused(object, &format!("'{key}' would not be kept"));
    if integer(repro, "edition") != Some(1)
        && msg.get::<i64>(TEMPLATE_KEY).ok() != Some(template_of(repro))
    {
        return Err(not_kept(TEMPLATE_KEY));
    }
    let named = CHECKED_KEYS.iter().map(|&key| (key, read_cbor(msg, key)));
    let of_layer = LAYER_KEYS.iter().map(|&key| (key, read_code(msg, key)));
    let coded = coded_groups(edition)
        .iter()
        .flat_map(|group| group.iter())
        .chain(&product)
        .map(|&key| (key, read_coded(msg, key)));
    for (key, found) in named.chain(of_layer).chain(coded) {
        let Some(wanted) = repro.get(key) else {
            continue;
        };
        if !found.is_some_and(|found| same(wanted, &found)) {
            return Err(not_kept(key));
        }
    }
    let points = msg.get::<i64>("numberOfDataPoints")?;
    if usize::try_from(points) != Ok(values) {
        return Err(refused(
            object,
            &format!("its grid would have {points} points for {values} values"),
        ));
    }
    Ok(())
}

/// Whether two key values are the same, allowing for the rounding of angles
/// and coefficients.
fn same(a: &CborValue, b: &CborValue) -> bool {
    match (a, b) {
        (CborValue::Float(a), CborValue::Float(b)) => (a - b).abs() <= 1e-6 * a.abs().max(1.0),
        (CborValue::Array(a), CborValue::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same(a, b))
        }
        (a, b) => a == b,
    }
}

/// How far from a value the message may read it back: the step of the packed
/// integers, or the precision of the floats.
fn tolerance(msg: &GribMessage) -> impl Fn(f64) -> f64 {
    let number = |key| msg.get::<i64>(key).ok().and_then(|n| i32::try_from(n).ok());
    let (step, relative) = if read_string(msg, "packingType").as_deref() == Some("grid_ieee") {
        // Single precision rounds to 24 bits; double and more keep an `f64`.
        match number("precision") {
            Some(1) => (0.0, f64::from(f32::EPSILON) / 2.0),
            _ => (0.0, 0.0),
        }
    } else {
        match (
            number("bitsPerValue"),
            number("binaryScaleFactor"),
            number("decimalScaleFactor"),
        ) {
            // The arithmetic of decoding rounds too.
            (Some(bits), Some(binary), Some(decimal)) if bits > 0 => {
                (2f64.powi(binary) * 10f64.powi(-decimal), 1e-12)
            }
            // A constant field is coded as one single float.
            _ => (0.0, f64::from(f32::EPSILON)),
        }
    };
    move |value| step + relative * value.abs()
}

/// Refuse a message that does not give the values back, up to what its packing
/// loses, or whose missing points are not those that `missing` says.
fn check_values(
    object: usize,
    msg: &mut GribMessage,
    values: &[f64],
    missing: impl Fn(f64) -> bool,
) -> Result<(), GribError> {
    // NaN then stands where the message marks no value.
    msg.set("missingValue", f64::NAN)?;
    let stored: Vec<f64> = msg.get("values")?;
    let tolerance = tolerance(msg);
    let kept = stored.len() == values.len()
        && values.iter().zip(&stored).all(|(&a, &b)| {
            if missing(a) {
                b.is_nan()
            } else {
                (a - b).abs() <= tolerance(a)
            }
        });
    if kept {
        Ok(())
    } else {
        Err(refused(object, "its values would not be kept"))
    }
}

/// Set one CBOR-typed key on the message, mapping to the ecCodes setter.
fn set_key(msg: &mut GribMessage, key: &str, value: &CborValue) -> Result<(), GribError> {
    let out_of_range = || GribError::InvalidData(format!("key {key}: integer out of i64 range"));
    match value {
        CborValue::Integer(i) => {
            msg.set(key, i64::try_from(*i).map_err(|_| out_of_range())?)?;
        }
        CborValue::Float(f) => {
            msg.set(key, *f)?;
        }
        CborValue::Text(s) => {
            msg.set(key, s.as_str())?;
        }
        CborValue::Bytes(b) => {
            msg.set(key, b.as_slice())?;
        }
        // `pl` and `pv`: all integers or all floats.
        CborValue::Array(items) => {
            let integers: Option<Vec<i64>> = items
                .iter()
                .map(|item| item.as_integer().and_then(|i| i64::try_from(i).ok()))
                .collect();
            if let Some(integers) = integers {
                msg.set(key, integers.as_slice())?;
            } else {
                let floats: Option<Vec<f64>> = items.iter().map(CborValue::as_float).collect();
                if let Some(floats) = floats {
                    msg.set(key, floats.as_slice())?;
                }
            }
        }
        // Coded as missing.
        CborValue::Null => msg.set_value_missing(key)?,
        _ => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    //! Error-path unit tests for the pure (ecCodes-free) helpers.  The happy
    //! path (sample clone → set keys → encode) is covered end-to-end against
    //! real fixtures in `tests/roundtrip.rs`; here we pin the `InvalidData`
    //! contracts that a caller relies on when a message is not `to-grib` shaped.

    use super::*;

    #[test]
    fn payload_to_f64_rejects_non_float64() {
        let err = payload_to_f64(Dtype::Int32, ByteOrder::Little, &[0u8; 4]).unwrap_err();
        assert!(
            matches!(err, GribError::InvalidData(m) if m.contains("float64")),
            "non-float64 payload must be a float64 InvalidData error"
        );
    }

    #[test]
    fn payload_to_f64_reads_both_endiannesses() {
        let le = payload_to_f64(Dtype::Float64, ByteOrder::Little, &1.5_f64.to_le_bytes()).unwrap();
        let be = payload_to_f64(Dtype::Float64, ByteOrder::Big, &1.5_f64.to_be_bytes()).unwrap();
        assert_eq!(le, vec![1.5]);
        assert_eq!(be, vec![1.5]);
    }

    #[test]
    fn repro_keys_errors_when_object_absent() {
        let meta = GlobalMetadata::default();
        assert!(
            repro_keys(&meta, 0).is_err(),
            "no base entry for object 0 must error"
        );
    }

    #[test]
    fn repro_keys_errors_without_grib_repro() {
        let meta = GlobalMetadata {
            base: vec![BTreeMap::new()],
            ..Default::default()
        };
        let err = repro_keys(&meta, 0).unwrap_err();
        assert!(
            matches!(err, GribError::InvalidData(m) if m.contains("grib_repro")),
            "an object without grib_repro must name the missing key-set"
        );
    }

    #[test]
    fn to_grib_rejects_undecodable_message() {
        assert!(
            to_grib(b"not a tensogram message").is_err(),
            "garbage input must not be decoded as a message"
        );
    }
}
