// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

use std::collections::BTreeMap;
use std::ffi::{CStr, CString};

use ciborium::Value as CborValue;
use eccodes::{GribMessage, KeyType};
use eccodes_sys as sys;

/// Non-mars GRIB namespaces to iterate when `preserve_all_keys` is enabled.
const GRIB_NAMESPACES: &[&str] = &[
    "ls",
    "geography",
    "time",
    "vertical",
    "parameter",
    "statistics",
];

/// Extracted key-value pairs from one GRIB message.
#[derive(Debug, Clone)]
pub(crate) struct GribKeySet {
    pub(crate) keys: BTreeMap<String, CborValue>,
}

// ── Dynamic key reads ────────────────────────────────────────────────────────

/// A dynamically-typed ecCodes key value.
///
/// The official `eccodes` crate reads keys typed; this enum carries the
/// result of asking a key what it is (`value_type()` + `len()`) and reading
/// it accordingly — see [`read_key_value`].
#[derive(Debug, Clone, PartialEq)]
enum KeyValue {
    Str(String),
    Int(i64),
    Float(f64),
    IntArray(Vec<i64>),
    FloatArray(Vec<f64>),
    Bytes(Vec<u8>),
}

/// Read one key dynamically: dispatch on the key's native type and length.
///
/// Returns `None` for missing keys and for keys that fail to read under
/// every applicable type (mirroring the lenient reads this module always
/// did — a key that cannot be read is skipped, not an error).
fn read_key_value(msg: &GribMessage, name: &str) -> Option<KeyValue> {
    let key = msg.key(name);
    let key_type = key.value_type().ok()?;
    let len = key.len().ok()?;
    // A key reporting zero elements is skipped, not read as an empty array.
    if len == 0 {
        return None;
    }

    let read = match key_type {
        KeyType::I64 if len == 1 => msg.get(name).map(KeyValue::Int),
        KeyType::I64 => msg.get(name).map(KeyValue::IntArray),
        KeyType::F64 if len == 1 => msg.get(name).map(KeyValue::Float),
        KeyType::F64 => msg.get(name).map(KeyValue::FloatArray),
        KeyType::Bytes => msg.get(name).map(KeyValue::Bytes),
        KeyType::Missing => return None,
        _ => {
            return read_string(msg, name)
                .map(KeyValue::Str)
                .or_else(|| msg.get(name).map(KeyValue::Bytes).ok());
        }
    };
    // Some keys misreport their native type; raw octets always read.
    read.or_else(|_| msg.get(name).map(KeyValue::Bytes)).ok()
}

/// Read a string key, or `None` when it cannot be read.
///
/// The value is taken up to its NUL. `GribMessage::get::<String>` of the
/// `eccodes` crate trusts the length that the C library returns, and for some
/// keys, `expver` among them, that length does not count the NUL: the last
/// character is then lost.
pub(crate) fn read_string(msg: &GribMessage, name: &str) -> Option<String> {
    // Room for the NUL, whether or not the key's length counts it.
    let mut buffer = vec![0_u8; msg.key(name).string_len().ok()? + 1];
    let mut length = buffer.len();
    let name = CString::new(name).ok()?;
    // SAFETY: the handle lives as long as `msg` is borrowed, `name` is
    // NUL-terminated, and the library writes at most `length` bytes, which
    // `buffer` holds.
    let status = unsafe {
        sys::codes_get_string(
            msg.as_raw(),
            name.as_ptr(),
            buffer.as_mut_ptr().cast(),
            &raw mut length,
        )
    };
    if i64::from(status) != i64::from(sys::CODES_SUCCESS) {
        return None;
    }
    let text = CStr::from_bytes_until_nul(&buffer).ok()?;
    text.to_str().ok().map(str::to_owned)
}

// ── Namespace extraction ─────────────────────────────────────────────────────

/// Read all keys from a single ecCodes namespace.
///
/// Key names are discovered at runtime via the message's keys iterator and
/// collected before any value is read, so the C iterator never interleaves
/// with key reads on the same handle.
fn read_namespace_keys(
    msg: &GribMessage,
    namespace: &str,
) -> Result<BTreeMap<String, CborValue>, eccodes::Error> {
    // Phase 1: collect key names.
    let key_names: Vec<String> = msg
        .keys()
        .namespace(namespace)
        .skip_duplicates()
        .into_iter()
        .collect::<Result<_, _>>()?;

    // Phase 2: read each key's value dynamically.
    let mut keys = BTreeMap::new();
    for key_name in &key_names {
        if let Some(val) = read_key_value(msg, key_name)
            && let Some(cbor) = dynamic_to_cbor(val)
        {
            keys.insert(key_name.clone(), cbor);
        }
    }

    Ok(keys)
}

/// Upper bound on array length kept in metadata. Small *definition* arrays
/// (`pl` for reduced grids, `pv` for hybrid levels, `scaledValues`) are needed
/// to reconstruct a message and must be preserved; the huge *data* arrays
/// (`values`/`codedValues`, ~10^6 elements) are the payload and are read
/// separately — never through this path — but the guard keeps the CBOR bounded
/// against any pathological namespace key.
const MAX_ARRAY_LEN: usize = 8192;

/// Convert a dynamically-read [`KeyValue`] to a CBOR value, filtering out
/// missing/sentinel values and oversized arrays. Returns `None` to skip.
///
/// Small arrays and byte strings (local-section blobs) ARE kept — they are
/// required for lossless round-trip reconstruction (`plans/GRIB_NETCDF_ROUNDTRIP.md`).
fn dynamic_to_cbor(val: KeyValue) -> Option<CborValue> {
    match val {
        KeyValue::Str(s) if s != "MISSING" && s != "not_found" => Some(CborValue::Text(s)),
        KeyValue::Int(i) if i != 2147483647 && i != -2147483647 => {
            Some(CborValue::Integer(i.into()))
        }
        KeyValue::Float(f) if f.is_finite() => Some(CborValue::Float(f)),
        KeyValue::IntArray(a) if a.len() <= MAX_ARRAY_LEN => Some(CborValue::Array(
            a.into_iter()
                .map(|i| CborValue::Integer(i.into()))
                .collect(),
        )),
        KeyValue::FloatArray(a) if a.len() <= MAX_ARRAY_LEN && a.iter().all(|f| f.is_finite()) => {
            Some(CborValue::Array(
                a.into_iter().map(CborValue::Float).collect(),
            ))
        }
        // No bytes: the raw read of a key that ecCodes failed to compute.
        KeyValue::Bytes(b) if !b.is_empty() => Some(CborValue::Bytes(b)),
        _ => None, // missing, sentinel, empty, or oversized/non-finite array
    }
}

/// Dynamically read all MARS namespace keys from a single ecCodes message.
pub(crate) fn extract_mars_keys(msg: &GribMessage) -> Result<GribKeySet, eccodes::Error> {
    let keys = read_namespace_keys(msg, "mars")?;
    Ok(GribKeySet { keys })
}

/// Read all non-mars GRIB namespace keys from a single ecCodes message.
///
/// Returns `{ namespace_name → { key → value } }` for each of the
/// standard GRIB namespaces (ls, geography, time, vertical, parameter,
/// statistics).  Empty namespaces are omitted.
pub(crate) fn extract_all_namespace_keys(
    msg: &GribMessage,
) -> Result<BTreeMap<String, BTreeMap<String, CborValue>>, eccodes::Error> {
    let mut result = BTreeMap::new();
    for &ns in GRIB_NAMESPACES {
        let keys = read_namespace_keys(msg, ns)?;
        if !keys.is_empty() {
            result.insert(ns.to_string(), keys);
        }
    }
    Ok(result)
}

// ── Reconstruct key-set (for lossless round-trip / `to-grib`) ────────────────

/// WMO namespaces whose keys define the message geometry, product, time, and
/// vertical level and are settable on a cloned ecCodes sample. Together with
/// the scalar keys below they let `to-grib` rebuild a message from scratch —
/// ecCodes computes the remaining (read-only/derived) keys.
const RECONSTRUCT_NAMESPACES: &[&str] = &["geography", "parameter", "time", "vertical"];

/// Extra scalar keys, outside the namespaces above, needed to select the grid
/// template, product template, packing, identification section, and the ECMWF
/// local-use section on reconstruction.
const RECONSTRUCT_SCALAR_KEYS: &[&str] = &[
    "edition",
    "discipline",
    "gridType",
    "packingType",
    "bitsPerValue",
    "decimalScaleFactor",
    // Identification (section 1) + processing metadata.
    "tablesVersion",
    "centre",
    "subCentre",
    "productionStatusOfProcessedData",
    "typeOfProcessedData",
    "typeOfGeneratingProcess",
    "generatingProcessIdentifier",
    // ECMWF local-use section (section 2). `setLocalDefinition` must be set
    // first on export (see `export::PRIORITY_KEYS`) before these can exist.
    "setLocalDefinition",
    "grib2LocalSectionNumber",
    "marsClass",
    "marsType",
    "marsStream",
    "experimentVersionNumber",
];

/// Keys that no namespace lists, each with the value of the samples that
/// `to-grib` starts from.  A key is stored only when the message differs.
const KEYS_OF_NO_NAMESPACE: &[(&str, i64)] = &[
    // Whether missing points are marked in a bitmap.
    ("bitmapPresent", 0),
    // Whether every second row runs backwards.
    ("alternativeRowScanning", 0),
    // The floats of IEEE packing: 1 is single, 2 double precision.
    ("precision", 1),
];

/// The shape of the Earth of the samples.  Edition 1 has no such key.
const SPHERE_OF_6371_KM: i64 = 6;

/// What is stored in addition for a layer of edition 2: the two surfaces that
/// bound it, and how its parameter is coded.
///
/// `level`, `topLevel` and `bottomLevel` are whole numbers in the unit of the
/// type of level, so they are the same for two soil layers thinner than a
/// metre.  A `paramId` of the soil cannot be set before the surfaces are, and
/// may stand for more than one coding.
pub(crate) const LAYER_KEYS: &[&str] = &[
    "typeOfFirstFixedSurface",
    "scaleFactorOfFirstFixedSurface",
    "scaledValueOfFirstFixedSurface",
    "typeOfSecondFixedSurface",
    "scaleFactorOfSecondFixedSurface",
    "scaledValueOfSecondFixedSurface",
    "parameterCategory",
    "parameterNumber",
];

/// The code of a surface that is not there.
const NO_SURFACE: i64 = 255;

/// The type, scale factor and scaled value of the two surfaces of edition 2.
const SURFACES: [[&str; 3]; 2] = [
    [
        "typeOfFirstFixedSurface",
        "scaleFactorOfFirstFixedSurface",
        "scaledValueOfFirstFixedSurface",
    ],
    [
        "typeOfSecondFixedSurface",
        "scaleFactorOfSecondFixedSurface",
        "scaledValueOfSecondFixedSurface",
    ],
];

/// Coded keys of which a derived key can say less: a level is a whole number, a
/// time has no seconds, and a parameter without a `paramId` has no number.  A
/// group is stored, whole, when the message that `to-grib` would rebuild from
/// the other keys says something else with it.
const CODED_GROUPS_2: &[&[&str]] = &[
    &["discipline", "parameterCategory", "parameterNumber"],
    &SURFACES[0],
    &SURFACES[1],
    &["hour", "minute", "second"],
    &["indicatorOfUnitOfTimeRange", "forecastTime"],
];

/// The same for edition 1.
const CODED_GROUPS_1: &[&[&str]] = &[
    &["table2Version", "indicatorOfParameter"],
    &["indicatorOfTypeOfLevel"],
    &["hour", "minute"],
    &[
        "indicatorOfUnitOfTimeRange",
        "P1",
        "P2",
        "timeRangeIndicator",
    ],
    &[
        "numberIncludedInAverage",
        "numberMissingFromAveragesOrAccumulations",
    ],
];

pub(crate) fn coded_groups(edition: i64) -> &'static [&'static [&'static str]] {
    match edition {
        1 => CODED_GROUPS_1,
        _ => CODED_GROUPS_2,
    }
}

/// Whether a surface of this type has a value: the ground, the cloud base, the
/// mean sea level and the like are where they are.
fn has_value(surface: i64) -> bool {
    !matches!(surface, 1..=10 | 101 | 255)
}

/// A surface as a reader takes it: its type, and its value where the type has
/// one.  One value can be coded with several scale factors.
fn surface(msg: &GribMessage, [kind, factor, scaled]: [&str; 3]) -> (Option<i64>, Option<f64>) {
    let kind = msg.get::<i64>(kind).ok();
    let number = |key| match read_coded(msg, key)? {
        CborValue::Integer(number) => i32::try_from(number).ok(),
        _ => None,
    };
    let value = kind
        .filter(|&kind| has_value(kind))
        .and_then(|_| Some((number(factor)?, number(scaled)?)))
        .map(|(factor, scaled)| {
            // Division by a power of ten rounds once, multiplication by its
            // inverse twice.
            let power = 10f64.powi(factor.saturating_abs());
            if factor < 0 {
                f64::from(scaled) * power
            } else {
                f64::from(scaled) / power
            }
        });
    (kind, value)
}

/// Whether two messages say the same with the keys of a group.
pub(crate) fn says_the_same(a: &GribMessage, b: &GribMessage, group: &[&str]) -> bool {
    match SURFACES.iter().find(|keys| group == keys.as_slice()) {
        Some(&keys) => surface(a, keys) == surface(b, keys),
        None => group
            .iter()
            .all(|key| read_coded(a, key) == read_coded(b, key)),
    }
}

/// The `missingValue` of a message that nothing else was set on.
pub(crate) const USUAL_MISSING_VALUE: f64 = 9999.0;

/// The number of missing points, stored for a message with a bitmap: `to-grib`
/// tells by it that the missing points are the NaN ones.  Without it they are
/// those that hold [`USUAL_MISSING_VALUE`], as in the messages of tensogram
/// 0.25.0.
pub(crate) const MISSING_COUNT_KEY: &str = "numberOfMissing";

/// A value outside the range of these, to stand for missing points: no value of
/// the field is taken for it.
pub(crate) fn value_outside(values: &[f64]) -> f64 {
    let largest = values
        .iter()
        .filter(|value| value.is_finite())
        .fold(0.0_f64, |largest, value| largest.max(value.abs()));
    (2.0 * largest + USUAL_MISSING_VALUE).min(f64::MAX)
}

/// The key of the product definition template.
pub(crate) const TEMPLATE_KEY: &str = "productDefinitionTemplateNumber";

/// The keys of the identification and product definition sections of edition 2
/// that every product template has and that no namespace lists, each with the
/// value of the samples.  A key is stored only when the message differs.
const SECTION_KEYS: &[(&str, i64)] = &[
    (TEMPLATE_KEY, 0),
    ("localTablesVersion", 0),
    ("significanceOfReferenceTime", 1),
    ("backgroundProcess", 255),
    ("hoursAfterDataCutoff", 0),
    ("minutesAfterDataCutoff", 0),
];

/// The same for the ECMWF local definition of edition 1, which holds the member
/// of an ensemble.  Only local definition 1 can be rebuilt, so the number of
/// another one is stored for `to-grib` to refuse.
const EDITION_1_KEYS: &[(&str, i64)] = &[
    ("localDefinitionNumber", 1),
    ("perturbationNumber", 0),
    ("numberOfForecastsInEnsemble", 0),
];

/// A member of an ensemble.
const ENSEMBLE_KEYS: &[&str] = &[
    "typeOfEnsembleForecast",
    "perturbationNumber",
    "numberOfForecastsInEnsemble",
];

/// A value derived from all members, such as their mean or spread.
const DERIVED_KEYS: &[&str] = &["derivedForecast", "numberOfForecastsInEnsemble"];

/// The probability of an event.
const PROBABILITY_KEYS: &[&str] = &[
    "forecastProbabilityNumber",
    "totalNumberOfForecastProbabilities",
    "probabilityType",
    "scaleFactorOfLowerLimit",
    "scaledValueOfLowerLimit",
    "scaleFactorOfUpperLimit",
    "scaledValueOfUpperLimit",
];

/// A statistic over a time interval, such as an accumulation.
const INTERVAL_KEYS: &[&str] = &[
    "indicatorOfUnitOfTimeRange",
    "forecastTime",
    "yearOfEndOfOverallTimeInterval",
    "monthOfEndOfOverallTimeInterval",
    "dayOfEndOfOverallTimeInterval",
    "hourOfEndOfOverallTimeInterval",
    "minuteOfEndOfOverallTimeInterval",
    "secondOfEndOfOverallTimeInterval",
    "numberOfTimeRange",
    "numberOfMissingInStatisticalProcess",
    "typeOfStatisticalProcessing",
    "typeOfTimeIncrement",
    "indicatorOfUnitForTimeRange",
    "lengthOfTimeRange",
    "indicatorOfUnitForTimeIncrement",
    "timeIncrement",
];

/// The product definition templates of edition 2 that `to-grib` can rebuild,
/// each with the keys it adds to those of template 4.0.
pub(crate) const PRODUCT_TEMPLATES: &[(i64, &[&[&str]])] = &[
    (0, &[]),
    (1, &[ENSEMBLE_KEYS]),
    (2, &[DERIVED_KEYS]),
    (5, &[PROBABILITY_KEYS]),
    (8, &[INTERVAL_KEYS]),
    (9, &[PROBABILITY_KEYS, INTERVAL_KEYS]),
    (11, &[ENSEMBLE_KEYS, INTERVAL_KEYS]),
    (12, &[DERIVED_KEYS, INTERVAL_KEYS]),
];

/// The keys of the product definition of a message of this edition and product
/// template that are set and checked after all others.
pub(crate) fn product_keys(edition: i64, template: i64) -> Vec<&'static str> {
    if edition == 1 {
        return EDITION_1_KEYS
            .iter()
            .map(|&(key, _)| key)
            .filter(|&key| key != "localDefinitionNumber")
            .collect();
    }
    let section = SECTION_KEYS.iter().map(|&(key, _)| key);
    let of_template = PRODUCT_TEMPLATES
        .iter()
        .filter(|(number, _)| *number == template)
        .flat_map(|(_, groups)| groups.iter().copied().flatten().copied());
    section
        .filter(|&key| key != TEMPLATE_KEY)
        .chain(of_template)
        .collect()
}

/// Read a key of the product definition: the number that is coded, or null when
/// it is coded as missing.  `None` when the message has no such key.
pub(crate) fn read_coded(msg: &GribMessage, name: &str) -> Option<CborValue> {
    if msg.key(name).is_value_missing().ok()? {
        return Some(CborValue::Null);
    }
    msg.get::<i64>(name)
        .ok()
        .map(|number| CborValue::Integer(number.into()))
}

/// Store what the message says about its product beyond what the namespaces
/// list.
fn extract_product_keys(msg: &GribMessage, edition: i64, keys: &mut BTreeMap<String, CborValue>) {
    let usual_keys = match edition {
        1 => EDITION_1_KEYS,
        _ => SECTION_KEYS,
    };
    for &(key, usual) in usual_keys {
        if let Some(value) = read_coded(msg, key)
            && value != CborValue::Integer(usual.into())
        {
            keys.insert(key.to_string(), value);
        }
    }
    if edition != 2 {
        return;
    }
    let Ok(template) = msg.get::<i64>(TEMPLATE_KEY) else {
        return;
    };
    for key in product_keys(edition, template) {
        let section_key = SECTION_KEYS.iter().any(|&(section, _)| section == key);
        if !section_key && let Some(value) = read_coded(msg, key) {
            keys.insert(key.to_string(), value);
        }
    }
}

/// Capture the key-set needed to rebuild this message from an ecCodes sample.
///
/// Stored flat under `base[i]["grib_repro"]`; consumed by the `to-grib`
/// exporter. See `plans/GRIB_NETCDF_ROUNDTRIP.md`.
pub(crate) fn extract_reconstruct_keys(
    msg: &GribMessage,
) -> Result<BTreeMap<String, CborValue>, eccodes::Error> {
    let mut keys = BTreeMap::new();
    for &ns in RECONSTRUCT_NAMESPACES {
        for (k, v) in read_namespace_keys(msg, ns)? {
            keys.insert(k, v);
        }
    }
    for &k in RECONSTRUCT_SCALAR_KEYS {
        if let Some(cbor) = read_cbor(msg, k) {
            keys.insert(k.to_string(), cbor);
        }
    }
    let edition = msg.get::<i64>("edition")?;
    extract_product_keys(msg, edition, &mut keys);
    let edition_2 = edition == 2;
    let shape = edition_2.then_some(("shapeOfTheEarth", SPHERE_OF_6371_KM));
    for &(key, usual) in KEYS_OF_NO_NAMESPACE.iter().chain(&shape) {
        if let Ok(value) = msg.get::<i64>(key)
            && value != usual
        {
            keys.insert(key.to_string(), CborValue::Integer(value.into()));
        }
    }
    let layer = msg
        .get::<i64>("typeOfSecondFixedSurface")
        .is_ok_and(|surface| surface != NO_SURFACE);
    if edition_2 && layer {
        for &key in LAYER_KEYS {
            if let Some(cbor) = read_code(msg, key) {
                keys.insert(key.to_string(), cbor);
            }
        }
    }
    Ok(keys)
}

/// Read one key as it is stored in the metadata, or `None` when it is not.
pub(crate) fn read_cbor(msg: &GribMessage, name: &str) -> Option<CborValue> {
    read_key_value(msg, name).and_then(dynamic_to_cbor)
}

/// Read a key as the number that is coded.  By its native type, a code table
/// gives an abbreviation, and one abbreviation may stand for several codes.
pub(crate) fn read_code(msg: &GribMessage, name: &str) -> Option<CborValue> {
    msg.get::<i64>(name)
        .ok()
        .and_then(|code| dynamic_to_cbor(KeyValue::Int(code)))
}

// Note: The old partition_flat_keys / partition_keys / partition_grib_keys
// functions were removed during the metadata-major-refactor.  The new model
// stores ALL metadata per object in `base[i]` independently — no
// common/varying split is needed at encode time.  Use
// `tensogram::compute_common()` at display/merge time if you need to
// extract shared keys from base entries.

// Tests for extract_mars_keys / extract_all_namespace_keys require real
// ecCodes handles and live in the integration test suite (tests/integration.rs).

#[cfg(test)]
mod tests {
    //! Unit tests for [`dynamic_to_cbor`].
    //!
    //! The happy-path branches (`Str`, `Int`, `Float`) are already exercised
    //! end-to-end by `tests/integration.rs` on real GRIB fixtures; these
    //! cases fire so often that coverage shows high hit counts.  What
    //! integration tests *cannot* reach are the skip branches — sentinel
    //! strings, sentinel integers, NaN floats, and the array variants —
    //! because none of our fixtures contain such keys.  This module pokes
    //! those branches directly with synthesised [`KeyValue`]s.

    use super::*;

    #[test]
    fn str_non_sentinel_becomes_text() {
        assert_eq!(
            dynamic_to_cbor(KeyValue::Str("2t".to_string())),
            Some(CborValue::Text("2t".to_string())),
        );
    }

    #[test]
    fn str_missing_sentinel_returns_none() {
        assert_eq!(dynamic_to_cbor(KeyValue::Str("MISSING".to_string())), None);
    }

    #[test]
    fn str_not_found_sentinel_returns_none() {
        assert_eq!(
            dynamic_to_cbor(KeyValue::Str("not_found".to_string())),
            None,
        );
    }

    #[test]
    fn int_non_sentinel_becomes_integer() {
        assert_eq!(
            dynamic_to_cbor(KeyValue::Int(42)),
            Some(CborValue::Integer(42_i64.into())),
        );
    }

    #[test]
    fn int_positive_sentinel_returns_none() {
        // ecCodes' i32::MAX sentinel for "missing" integer keys.
        assert_eq!(dynamic_to_cbor(KeyValue::Int(2147483647)), None);
    }

    #[test]
    fn int_negative_sentinel_returns_none() {
        assert_eq!(dynamic_to_cbor(KeyValue::Int(-2147483647)), None);
    }

    #[test]
    fn float_finite_becomes_float() {
        assert_eq!(
            dynamic_to_cbor(KeyValue::Float(1.5)),
            Some(CborValue::Float(1.5)),
        );
    }

    #[test]
    fn float_nan_returns_none() {
        assert_eq!(dynamic_to_cbor(KeyValue::Float(f64::NAN)), None);
    }

    #[test]
    fn float_positive_infinity_returns_none() {
        assert_eq!(dynamic_to_cbor(KeyValue::Float(f64::INFINITY)), None);
    }

    #[test]
    fn float_negative_infinity_returns_none() {
        assert_eq!(dynamic_to_cbor(KeyValue::Float(f64::NEG_INFINITY)), None);
    }

    #[test]
    fn small_float_array_is_kept() {
        // Small definition arrays (e.g. `pv`, `scaledValues`) are needed for
        // lossless round-trip reconstruction, so they are preserved.
        assert_eq!(
            dynamic_to_cbor(KeyValue::FloatArray(vec![1.0, 2.0, 3.0])),
            Some(CborValue::Array(vec![
                CborValue::Float(1.0),
                CborValue::Float(2.0),
                CborValue::Float(3.0),
            ])),
        );
    }

    #[test]
    fn small_int_array_is_kept() {
        // Small definition arrays (e.g. `pl` for reduced grids) are preserved.
        assert_eq!(
            dynamic_to_cbor(KeyValue::IntArray(vec![1, 2, 3])),
            Some(CborValue::Array(vec![
                CborValue::Integer(1_i64.into()),
                CborValue::Integer(2_i64.into()),
                CborValue::Integer(3_i64.into()),
            ])),
        );
    }

    #[test]
    fn oversized_array_returns_none() {
        // The data payload never routes through here, but a pathological
        // oversized namespace key is dropped to keep the CBOR bounded.
        let big = vec![0_i64; MAX_ARRAY_LEN + 1];
        assert_eq!(dynamic_to_cbor(KeyValue::IntArray(big)), None);
    }

    #[test]
    fn non_finite_float_array_returns_none() {
        assert_eq!(
            dynamic_to_cbor(KeyValue::FloatArray(vec![1.0, f64::NAN])),
            None,
        );
    }

    #[test]
    fn bytes_are_kept() {
        // Bytes is the "binary section" variant (local-section blobs) — kept
        // verbatim as a CBOR byte string for reconstruction.
        assert_eq!(
            dynamic_to_cbor(KeyValue::Bytes(vec![0xDE, 0xAD, 0xBE, 0xEF])),
            Some(CborValue::Bytes(vec![0xDE, 0xAD, 0xBE, 0xEF])),
        );
    }

    #[test]
    fn empty_bytes_return_none() {
        assert_eq!(dynamic_to_cbor(KeyValue::Bytes(Vec::new())), None);
    }
}
