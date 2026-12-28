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
//! Scope: the grids of [`SAMPLES`].  The WMO geometry / product / packing /
//! level keys, the identification section, and the ECMWF local-use section
//! (section 2) are restored — `grib_compare` on all keys is clean for the real
//! ECMWF field `2t.grib2`.  Each rebuilt message is read back, and refused
//! when its parameter, grid, level or values are not the source's.

use std::collections::BTreeMap;

use ciborium::Value as CborValue;
use eccodes::GribMessage;

use tensogram::types::{ByteOrder, GlobalMetadata};
use tensogram::{DecodeOptions, Dtype, decode};

use crate::error::GribError;
use crate::library;
use crate::metadata::{LAYER_KEYS, read_cbor, read_code};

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
    "packingType",
    "bitsPerValue",
];

/// Keys set *last*, before the values, in this order: the type of level resets
/// the level, and the parameter may set both.  `pv` holds the coefficients of
/// model levels.
const LEVEL_KEYS: &[&str] = &["typeOfLevel", "pv", "level", "topLevel", "bottomLevel"];

/// Names that follow from `paramId`, and are not set when there is one:
/// a short name may stand for another parameter.
const PARAMETER_NAMES: &[&str] = &["shortName", "name", "units"];

/// The keys that say what was measured and when, where the points are and at
/// which level.  What the source had of them, a rebuilt message must have too.
const CHECKED_KEYS: &[&str] = &[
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
///   produced by `convert-grib`), its grid is not one of those that can be
///   rebuilt, or the rebuilt message would not have its parameter, grid, level
///   and values.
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

/// Build a message from the sample, set the captured keys + values, and
/// return the encoded GRIB message bytes.
fn reconstruct_message(
    object: usize,
    repro: &BTreeMap<String, CborValue>,
    values: &[f64],
) -> Result<Vec<u8>, GribError> {
    let sample = sample_of(object, repro)?;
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
    if values.iter().any(|value| !value.is_finite()) {
        return Err(refused(
            object,
            "GRIB cannot store a value that is not finite",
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
    for k in repro.keys() {
        let k = k.as_str();
        let set_elsewhere = k == "pl"
            || PRIORITY_KEYS.contains(&k)
            || LEVEL_KEYS.contains(&k)
            || LAYER_KEYS.contains(&k)
            || (has_param_id && PARAMETER_NAMES.contains(&k));
        if !set_elsewhere {
            set(&mut msg, k);
        }
    }
    // The rows of a reduced grid.  Edition 2 also codes the number of points.
    if repro.contains_key("pl") {
        set(&mut msg, "pl");
        let points =
            i64::try_from(values.len()).map_err(|_| refused(object, "it has too many values"))?;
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
    if repro.get("paramId") != read_cbor(&msg, "paramId").as_ref() {
        set(&mut msg, "paramId");
    }
    // Values last — this sizes the data section (`numberOfValues`).
    msg.set("values", values)?;

    check_keys(object, &msg, repro, values.len())?;
    check_values(object, &msg, values)?;

    Ok(msg.to_vec()?)
}

/// Refuse a message whose parameter, grid or level is not the source's.
fn check_keys(
    object: usize,
    msg: &GribMessage,
    repro: &BTreeMap<String, CborValue>,
    values: usize,
) -> Result<(), GribError> {
    let named = CHECKED_KEYS.iter().map(|&key| (key, read_cbor(msg, key)));
    let coded = LAYER_KEYS.iter().map(|&key| (key, read_code(msg, key)));
    for (key, found) in named.chain(coded) {
        let Some(wanted) = repro.get(key) else {
            continue;
        };
        if !found.is_some_and(|found| same(wanted, &found)) {
            return Err(refused(object, &format!("'{key}' would not be kept")));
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

/// Refuse a message that does not give the values back, up to what its
/// packing loses: one step of the packed integers, and the precision of single
/// floats.
fn check_values(object: usize, msg: &GribMessage, values: &[f64]) -> Result<(), GribError> {
    let factor = |key| msg.get::<i64>(key).ok().and_then(|f| i32::try_from(f).ok());
    let step = match (
        msg.get::<i64>("bitsPerValue"),
        factor("binaryScaleFactor"),
        factor("decimalScaleFactor"),
    ) {
        (Ok(bits), Some(binary), Some(decimal)) if bits > 0 => {
            2f64.powi(binary) * 10f64.powi(-decimal)
        }
        _ => 0.0,
    };
    let stored: Vec<f64> = msg.get("values")?;
    let kept = stored.len() == values.len()
        && values
            .iter()
            .zip(&stored)
            .all(|(a, b)| (a - b).abs() <= step + 1e-6 * a.abs());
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
