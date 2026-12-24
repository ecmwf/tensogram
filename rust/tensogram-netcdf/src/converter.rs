// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use ciborium::Value as CborValue;
use netcdf::types::{FloatType, IntType, NcVariableType};

use tensogram::pipeline::{DEFAULT_SIMPLE_PACKING_BITS, PackingValues, apply_pipeline};
use tensogram::types::{ByteOrder, DataObjectDescriptor, GlobalMetadata};
use tensogram::{DataPipeline, Dtype, encode};

use crate::coordinates::coordinate_names;
use crate::error::NetcdfError;
use crate::metadata::{
    attr_value_to_cbor, attr_value_type_tag, extract_cf_attrs, extract_var_attr_types,
    extract_var_attrs,
};
use crate::unpack::{Packing, Unusable, damage_by_packing, elements, unusable_fill_attributes};

/// How to group NetCDF variables into Tensogram messages.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum SplitBy {
    /// All variables from one file → one Tensogram message with N objects.
    #[default]
    File,
    /// Each variable → its own Tensogram message.
    Variable,
    /// Split along the unlimited (record) dimension — one message per record.
    /// Errors if the file has no unlimited dimension.
    ///
    /// Unlike `File` / `Variable`, this preserves each variable's *native*
    /// on-disk dtype and attributes: CF `scale_factor` / `add_offset` unpacking
    /// is not applied per record, so a packed variable stays packed (short/int)
    /// with its packing attributes intact — the record slices remain compact and
    /// self-describing rather than widening to `f64`.
    Record,
}

/// Options for NetCDF → Tensogram conversion.
#[derive(Debug, Clone, Default)]
pub struct ConvertOptions {
    /// How to group variables into Tensogram messages. See [`SplitBy`].
    pub split_by: SplitBy,
    /// Encode-side knobs passed verbatim to `tensogram::encode`.
    /// Most callers can leave this at `Default`.
    pub encode_options: tensogram::EncodeOptions,
    /// When `true`, lift the 16 allow-listed CF attributes into
    /// `base[i]["cf"]`. The full attribute dump is always available
    /// under `base[i]["netcdf"]` regardless.
    pub cf: bool,
    /// Encoding/filter/compression pipeline applied to every data object.
    /// Defaults to all `"none"` (raw little-endian payload, no compression).
    ///
    /// The encoding `simple_packing` applies to float32 and float64 data
    /// variables only.  Coordinate variables are never packed.  Other data
    /// variables, and float ones that cannot be packed (packing would damage
    /// their NaN, infinity or fill values, or cannot hold their range), are
    /// stored unpacked with a warning.  Filter
    /// and compression apply to every variable; `szip` without a filter gets
    /// `shuffle` for 8-byte elements, which it cannot take as they are.
    pub pipeline: DataPipeline,
}

/// Extracted data for one variable ready to encode.
struct ExtractedVar {
    name: String,
    dtype: Dtype,
    shape: Vec<u64>,
    data_bytes: Vec<u8>,
    base_entry: BTreeMap<String, CborValue>,
    /// Whether `simple_packing` applies to this variable, if asked for.
    packable: bool,
}

/// Where the values of a variable come from, as far as packing them cares.
enum Values {
    /// As they are stored in the file.
    Stored,
    /// Unpacked; with the reason, if any, that unpacking found against packing.
    Unpacked(Option<String>),
    /// As they are stored, and never to be packed, because an attribute cannot
    /// be used to tell what they mean: which one and why.
    Unusable(String),
    /// The same, and already warned about when they were not unpacked.
    NotUnpacked,
}

/// What every variable of one file is extracted with.
struct FileContext<'a> {
    options: &'a ConvertOptions,
    path: String,
    global_attrs: BTreeMap<String, CborValue>,
    global_attr_types: BTreeMap<String, CborValue>,
    file_meta: CborValue,
    coordinates: BTreeSet<String>,
    /// What has been warned about: a record split reads each variable once
    /// per record, and must warn about it once.
    warnings: RefCell<BTreeSet<String>>,
}

impl<'a> FileContext<'a> {
    fn new(file: &netcdf::File, path: &Path, options: &'a ConvertOptions) -> Self {
        Self {
            options,
            path: path.to_string_lossy().into_owned(),
            global_attrs: extract_global_attrs(file),
            global_attr_types: extract_global_attr_types(file),
            file_meta: build_file_meta(file),
            coordinates: coordinate_names(file),
            warnings: RefCell::new(BTreeSet::new()),
        }
    }

    fn warn(&self, warning: String) {
        self.warn_once(warning.clone(), warning);
    }

    /// Print `warning`, unless one was already printed for `subject`.
    fn warn_once(&self, subject: String, warning: String) {
        if self.warnings.borrow_mut().insert(subject) {
            eprintln!("warning: {warning}");
        }
    }

    /// Whether `simple_packing`, if asked for, applies to the values `data` of
    /// `var`, those of one record only if `of_one_record`.  Warns when they are
    /// data and are not going to be packed.
    fn packable(
        &self,
        var: &netcdf::Variable<'_>,
        dtype: Dtype,
        data: &[u8],
        values: &Values,
        of_one_record: bool,
    ) -> bool {
        let name = var.name();
        if self.options.pipeline.encoding != "simple_packing" || self.coordinates.contains(&name) {
            return false;
        }
        let reason = match values {
            Values::NotUnpacked => return false,
            Values::Unusable(reason) => reason.clone(),
            _ if !matches!(dtype, Dtype::Float32 | Dtype::Float64) => {
                format!("simple_packing takes float32 and float64 values, and these are {dtype}")
            }
            _ => {
                let unpacked = matches!(values, Values::Unpacked(_));
                let found = damage_by_packing(var, dtype, data, unpacked)
                    .or_else(|| match values {
                        Values::Unpacked(found) => found.clone(),
                        _ => None,
                    })
                    .or_else(|| beyond_packing(&self.options.pipeline, dtype, data));
                let Some(found) = found else {
                    return true;
                };
                if of_one_record {
                    format!("{found} (only the records that do are stored unpacked)")
                } else {
                    found
                }
            }
        };
        self.warn_once(
            format!("not packed: {name}"),
            format!(
                "{}: variable '{name}' is stored unpacked: {reason}",
                self.path
            ),
        );
        false
    }
}

/// Wrap a `BTreeMap<String, CborValue>` into a `CborValue::Map` by
/// cloning every key/value into the CBOR key shape. This is the
/// one-liner for the "turn a Rust string map into a CBOR map" pattern
/// that used to appear inline at four call sites.
fn cbor_map_from(map: &BTreeMap<String, CborValue>) -> CborValue {
    CborValue::Map(
        map.iter()
            .map(|(k, v)| (CborValue::Text(k.clone()), v.clone()))
            .collect(),
    )
}

/// Build the `base[i]` entry for one variable: always contains `name`,
/// gains a `netcdf` sub-map when any attributes were extracted, and
/// gains a `cf` sub-map when CF extraction is enabled and at least one
/// allow-listed attribute is present.
fn build_base_entry(
    var_name: &str,
    netcdf_meta: &BTreeMap<String, CborValue>,
    cf_meta: Option<&BTreeMap<String, CborValue>>,
) -> BTreeMap<String, CborValue> {
    let mut base_entry: BTreeMap<String, CborValue> = BTreeMap::new();
    base_entry.insert("name".to_string(), CborValue::Text(var_name.to_string()));

    if !netcdf_meta.is_empty() {
        base_entry.insert("netcdf".to_string(), cbor_map_from(netcdf_meta));
    }

    if let Some(cf) = cf_meta
        && !cf.is_empty()
    {
        base_entry.insert("cf".to_string(), cbor_map_from(cf));
    }

    base_entry
}

/// Convert all variables from a NetCDF file into Tensogram wire bytes.
///
/// Variables with `scale_factor` or `add_offset` are unpacked to float64, with
/// NaN at the missing points (not in the records of a record split).  Warnings
/// about single variables go to standard error.
///
///
/// # Errors
///
/// - [`NetcdfError::Netcdf`] if the file cannot be opened or a read fails.
/// - [`NetcdfError::NoVariables`] if the root group has no supported
///   numeric variables (char/string/compound/vlen are silently skipped
///   with a warning — this error fires only when *every* variable is
///   unsupported).
/// - [`NetcdfError::NoUnlimitedDimension`] if `split_by = Record` is
///   requested on a file without an unlimited dimension.
/// - [`NetcdfError::InvalidData`] on unknown pipeline codec names, a number
///   of bits for `simple_packing` outside 1 to 64, or low-level read errors.
/// - [`NetcdfError::Encode`] if the underlying Tensogram encoder rejects
///   the configured pipeline (e.g. `szip` on >32-bit samples).
///
/// With `simple_packing`, settings are checked before the variables: they are
/// an error even if no variable would be packed.
pub fn convert_netcdf_file(
    path: &Path,
    options: &ConvertOptions,
) -> Result<Vec<Vec<u8>>, NetcdfError> {
    let file = netcdf::open(path)?;

    if let Ok(mut groups) = file.groups()
        && groups.next().is_some()
    {
        eprintln!(
            "warning: {}: sub-groups found; only root-group variables are converted",
            path.to_string_lossy()
        );
    }

    check_packing_settings(&options.pipeline)?;
    let ctx = FileContext::new(&file, path, options);
    let encode_options = effective_encode_options(&options.encode_options);
    match options.split_by {
        SplitBy::File => encode_as_one_message(
            &extract_all(&file, &ctx)?,
            &encode_options,
            &options.pipeline,
        ),
        SplitBy::Variable => encode_one_per_variable(
            &extract_all(&file, &ctx)?,
            &encode_options,
            &options.pipeline,
        ),
        SplitBy::Record => encode_by_record(&file, &ctx, &encode_options),
    }
}

/// Refuse settings of `simple_packing` that it cannot pack with, so that they
/// are an error even when no variable of the file would be packed.
///
/// Whatever the encoder refuses is refused: it is asked to encode some values.
fn check_packing_settings(pipeline: &DataPipeline) -> Result<(), NetcdfError> {
    if pipeline.encoding != "simple_packing" {
        return Ok(());
    }
    let bits = pipeline.bits.unwrap_or(DEFAULT_SIMPLE_PACKING_BITS);
    if !(1..=64).contains(&bits) {
        return Err(NetcdfError::InvalidData(format!(
            "simple_packing takes 1 to 64 bits per value, not {bits}"
        )));
    }
    // Packed to any number of bits, so many values fill a whole number of
    // elements of 1 to 8 bytes, as `shuffle` and `szip` need them.
    let values: Vec<f64> = (0..8 * 840).map(f64::from).collect();
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut desc = raw_descriptor(Dtype::Float64, vec![values.len() as u64]);
    apply_pipeline(
        &mut desc,
        Some(PackingValues::Float64(&values)),
        pipeline,
        "the settings",
    )
    .map_err(NetcdfError::InvalidData)?;
    encode(
        &GlobalMetadata::default(),
        &[(&desc, bytes.as_slice())],
        &Default::default(),
    )
    .map_err(|e| NetcdfError::Encode(e.to_string()))?;
    Ok(())
}

/// Every supported variable of the file, whole.
fn extract_all(
    file: &netcdf::File,
    ctx: &FileContext<'_>,
) -> Result<Vec<ExtractedVar>, NetcdfError> {
    let mut extracted: Vec<ExtractedVar> = Vec::new();
    for var in file.variables() {
        push_extracted_or_warn(extract_variable(&var, ctx), ctx, &mut extracted)?;
    }
    if extracted.is_empty() {
        return Err(NetcdfError::NoVariables);
    }
    Ok(extracted)
}

/// The encode options actually used for NetCDF data.
///
/// NetCDF's data model maps fill / missing values — and any genuinely stored
/// NaNs — to `f64::NAN` (see [`crate::unpack`]).  The Tensogram encoder
/// rejects non-finite values unless `allow_nan` is set, so force it on: NaNs are
/// substituted with `0.0` and their positions recorded in a companion mask,
/// which `decode` restores on the way back out.  Finite data is unaffected (no
/// mask is emitted), so byte-for-byte output is unchanged when no NaN is present.
fn effective_encode_options(base: &tensogram::EncodeOptions) -> tensogram::EncodeOptions {
    let mut o = base.clone();
    o.allow_nan = true;
    o
}

/// CF attributes that give limits of the values in their *packed* type.
const PACKED_RANGE_ATTRS: [&str; 3] = ["valid_min", "valid_max", "valid_range"];

/// CF attributes that describe the *packed* on-disk representation.  Once a
/// variable is unpacked to physical `f64` values, these no longer apply and are
/// dropped from the captured metadata, as are [`PACKED_RANGE_ATTRS`] (see
/// [`extract_variable`]).
///
/// `scale_factor` / `add_offset` would unpack twice, `_FillValue` /
/// `missing_value` are packed-typed (a packed `_FillValue` on an f64 variable
/// is a write error), and `_Unsigned` speaks of the stored integers.
const CF_PACKING_ATTRS: &[&str] = &[
    "scale_factor",
    "add_offset",
    "_FillValue",
    "missing_value",
    "_Unsigned",
];

fn extract_variable(
    var: &netcdf::Variable<'_>,
    ctx: &FileContext<'_>,
) -> Result<ExtractedVar, NetcdfError> {
    let var_name = var.name();
    let vartype = var.vartype();
    reject_unsupported_vartype(&var_name, &vartype)?;

    let dims = var.dimensions();
    let shape: Vec<u64> = dims.iter().map(|d| d.len() as u64).collect();
    let dim_names: Vec<CborValue> = dims.iter().map(|d| CborValue::Text(d.name())).collect();

    let mut values = Values::Stored;
    let packing = match Packing::of(var) {
        None => {
            values = unusable_values(&unusable_fill_attributes(var));
            None
        }
        Some(Ok(packing)) => Some(packing),
        Some(Err(unusable)) => {
            values = Values::NotUnpacked;
            for u in unusable {
                ctx.warn(format!(
                    "{}: variable '{var_name}' is not unpacked: its attribute '{}' {}. \
                     Its values are stored as they are in the file, with all its attributes",
                    ctx.path, u.attribute, u.reason
                ));
            }
            None
        }
    };

    let (dtype, data_bytes) = match &packing {
        Some(packing) => {
            let unpacked = packing.unpack(var, &var_name)?;
            values = Values::Unpacked(unpacked.default_fill);
            (Dtype::Float64, unpacked.data)
        }
        None => {
            // Build full-range extents so we can funnel through the same
            // `read_native_extents` helper as the record-split path.
            let full_extents = build_full_extents(dims);
            read_native_extents(var, &var_name, &vartype, &full_extents)?
        }
    };

    let mut netcdf_meta = extract_var_attrs(var);
    let mut attr_types = extract_var_attr_types(var);
    let mut cf_meta = ctx.options.cf.then(|| extract_cf_attrs(var));

    // An unpacked variable holds physical f64 values, so the attributes that
    // described its packed integer form must not travel with it: a CF reader
    // would otherwise re-apply the scale to already-unpacked data.  Missing
    // values survive as NaN in the data itself.
    if packing.is_some() {
        for key in CF_PACKING_ATTRS.iter().chain(&PACKED_RANGE_ATTRS) {
            netcdf_meta.remove(*key);
            attr_types.remove(*key);
        }
        if let Some(cf) = &mut cf_meta {
            let left_out: Vec<&str> = PACKED_RANGE_ATTRS
                .into_iter()
                .filter(|key| cf.remove(*key).is_some())
                .collect();
            if !left_out.is_empty() {
                ctx.warn(format!(
                    "{}: variable '{var_name}': left out {} of the CF attributes: they are \
                     limits of the packed values, and the values are stored unpacked from \
                     scale_factor / add_offset",
                    ctx.path,
                    left_out.join(", ")
                ));
            }
        }
    }

    netcdf_meta.insert("_dims".to_string(), CborValue::Array(dim_names));
    netcdf_meta.insert("_file".to_string(), ctx.file_meta.clone());

    if !attr_types.is_empty() {
        netcdf_meta.insert("_attr_types".to_string(), cbor_map_from(&attr_types));
    }

    if !ctx.global_attrs.is_empty() {
        netcdf_meta.insert("_global".to_string(), cbor_map_from(&ctx.global_attrs));
        if !ctx.global_attr_types.is_empty() {
            netcdf_meta.insert(
                "_global_types".to_string(),
                cbor_map_from(&ctx.global_attr_types),
            );
        }
    }

    let base_entry = build_base_entry(&var_name, &netcdf_meta, cf_meta.as_ref());
    let packable = ctx.packable(var, dtype, &data_bytes, &values, false);

    Ok(ExtractedVar {
        name: var_name,
        dtype,
        shape,
        data_bytes,
        base_entry,
        packable,
    })
}

/// The first of the attributes that cannot be used, as the reason not to pack.
fn unusable_values(unusable: &[Unusable]) -> Values {
    unusable.first().map_or(Values::Stored, |u| {
        Values::Unusable(format!("its attribute '{}' {}", u.attribute, u.reason))
    })
}

/// Build full-range `Extent::SliceCount` values — one per dimension —
/// that together cover every element of a variable. This is the
/// explicit equivalent of passing `..` to `netcdf::Variable::get_values`
/// and lets us funnel both the file-wide read and the record-split
/// read through a single [`read_native_extents`] implementation.
fn build_full_extents(dims: &[netcdf::Dimension<'_>]) -> Vec<netcdf::Extent> {
    dims.iter()
        .map(|d| netcdf::Extent::SliceCount {
            start: 0,
            stride: 1,
            count: d.len(),
        })
        .collect()
}

/// Reject NetCDF variable types that have no clean tensor representation.
///
/// `Char` and `String` carry text data that can't be flattened into a
/// numeric byte payload. `Compound`, `Opaque`, `Enum`, and `Vlen` are
/// NetCDF-4 user-defined types whose layout is implementation-defined
/// — supporting them is intentionally out of scope for v1.
///
/// Both `extract_variable` and `extract_variable_record` call this as
/// the first thing they do; the caller catches `UnsupportedType` and
/// downgrades it to a stderr warning + skip.
fn reject_unsupported_vartype(var_name: &str, vartype: &NcVariableType) -> Result<(), NetcdfError> {
    match vartype {
        NcVariableType::Char | NcVariableType::String => Err(NetcdfError::UnsupportedType {
            name: var_name.to_string(),
            reason: format!("{vartype:?} variables are not supported"),
        }),
        NcVariableType::Compound(_)
        | NcVariableType::Opaque(_)
        | NcVariableType::Enum(_)
        | NcVariableType::Vlen(_) => Err(NetcdfError::UnsupportedType {
            name: var_name.to_string(),
            reason: format!("complex type {vartype:?} is not supported"),
        }),
        _ => Ok(()),
    }
}

/// Append a freshly extracted variable to the working list, or downgrade
/// `UnsupportedType` errors to a warning. Any other error type is
/// propagated to the caller.
fn push_extracted_or_warn(
    result: Result<ExtractedVar, NetcdfError>,
    ctx: &FileContext<'_>,
    extracted: &mut Vec<ExtractedVar>,
) -> Result<(), NetcdfError> {
    match result {
        Ok(ev) => {
            extracted.push(ev);
            Ok(())
        }
        Err(NetcdfError::UnsupportedType { name, reason }) => {
            ctx.warn(format!("skipping variable '{name}': {reason}"));
            Ok(())
        }
        Err(e) => Err(e),
    }
}

/// Build the file-level structure map (`{ dims: [{name,len,unlimited}] }`)
/// stored under `base[i]["netcdf"]["_file"]`. Consumed by the `to-netcdf`
/// exporter to recreate the dimension registry. See
/// `plans/GRIB_NETCDF_ROUNDTRIP.md`.
fn build_file_meta(file: &netcdf::File) -> CborValue {
    let dims: Vec<CborValue> = file
        .dimensions()
        .map(|d| {
            CborValue::Map(vec![
                (
                    CborValue::Text("name".to_string()),
                    CborValue::Text(d.name()),
                ),
                (
                    CborValue::Text("len".to_string()),
                    CborValue::Integer((d.len() as i64).into()),
                ),
                (
                    CborValue::Text("unlimited".to_string()),
                    CborValue::Bool(d.is_unlimited()),
                ),
            ])
        })
        .collect();
    CborValue::Map(vec![(
        CborValue::Text("dims".to_string()),
        CborValue::Array(dims),
    )])
}

/// Extract every file-level (global) attribute as a CBOR map.
///
/// Mirrors [`metadata::extract_var_attrs`]: unreadable attributes
/// produce a stderr warning rather than silently disappearing.
fn extract_global_attrs(file: &netcdf::File) -> BTreeMap<String, CborValue> {
    let mut map = BTreeMap::new();
    for attr in file.attributes() {
        let name = attr.name();
        match attr.value() {
            Ok(val) => {
                map.insert(name.to_string(), attr_value_to_cbor(&val));
            }
            Err(e) => {
                eprintln!("warning: failed to read global attribute '{name}': {e}");
            }
        }
    }
    map
}

/// Extract a `name → type-tag` map for the file-level (global) attributes,
/// mirroring [`metadata::extract_var_attr_types`] for variables.  Stored under
/// `_global_types` so the exporter can restore exact global-attribute types.
fn extract_global_attr_types(file: &netcdf::File) -> BTreeMap<String, CborValue> {
    let mut map = BTreeMap::new();
    for attr in file.attributes() {
        if let Ok(val) = attr.value() {
            map.insert(
                attr.name().to_string(),
                CborValue::Text(attr_value_type_tag(&val).to_string()),
            );
        }
    }
    map
}

/// The descriptor of a little-endian payload with no encoding, filter or
/// compression.
fn raw_descriptor(dtype: Dtype, shape: Vec<u64>) -> DataObjectDescriptor {
    let mut strides = vec![0u64; shape.len()];
    if !shape.is_empty() {
        strides[shape.len() - 1] = 1;
        for i in (0..shape.len() - 1).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
    }
    DataObjectDescriptor {
        obj_type: "ntensor".to_string(),
        ndim: shape.len() as u64,
        shape,
        strides,
        dtype,
        byte_order: ByteOrder::Little,
        encoding: "none".to_string(),
        filter: "none".to_string(),
        compression: "none".to_string(),
        params: BTreeMap::new(),
        masks: None,
    }
}

/// Why `simple_packing` cannot hold the finite float values in `data` with the
/// bits of `pipeline`; `None` when it can.
///
/// Its parameters, and how far from the values they are read back, depend on
/// the first, the smallest and the largest value alone: encoding those three
/// gives the answer of the encoder for all of them.
fn beyond_packing(pipeline: &DataPipeline, dtype: Dtype, data: &[u8]) -> Option<String> {
    let bits = pipeline.bits.unwrap_or(DEFAULT_SIMPLE_PACKING_BITS);
    let packing = DataPipeline {
        encoding: "simple_packing".to_string(),
        bits: Some(bits),
        ..Default::default()
    };
    let encodes = |values: PackingValues<'_>, bytes: Vec<u8>| {
        let mut desc = raw_descriptor(dtype, vec![3]);
        apply_pipeline(&mut desc, Some(values), &packing, "").is_ok()
            && encode(
                &GlobalMetadata::default(),
                &[(&desc, bytes.as_slice())],
                &Default::default(),
            )
            .is_ok()
    };
    let refused = |smallest: f64, largest: f64| {
        format!(
            "its values, from {smallest:e} to {largest:e}, cannot be packed with {bits} bits \
             per value"
        )
    };
    match dtype {
        Dtype::Float32 => {
            let three = extremes(elements(data, f32::from_le_bytes))?;
            let bytes = three.iter().flat_map(|v| v.to_le_bytes()).collect();
            (!encodes(PackingValues::Float32(&three), bytes))
                .then(|| refused(three[1].into(), three[2].into()))
        }
        Dtype::Float64 => {
            let three = extremes(elements(data, f64::from_le_bytes))?;
            let bytes = three.iter().flat_map(|v| v.to_le_bytes()).collect();
            (!encodes(PackingValues::Float64(&three), bytes)).then(|| refused(three[1], three[2]))
        }
        _ => None,
    }
}

/// The first, the smallest and the largest of `values`.
fn extremes<T: Copy + PartialOrd>(mut values: impl Iterator<Item = T>) -> Option<[T; 3]> {
    let first = values.next()?;
    let (smallest, largest) = values.fold((first, first), |(smallest, largest), v| {
        (
            if v < smallest { v } else { smallest },
            if v > largest { v } else { largest },
        )
    });
    Some([first, smallest, largest])
}

/// Build a `DataObjectDescriptor` from an extracted variable, applying the
/// requested encoding/filter/compression pipeline.
///
/// The raw `data_bytes` are passed to the Tensogram encoder unchanged — the
/// encoder runs the pipeline (simple_packing → shuffle → compression) when
/// the descriptor's `encoding`/`filter`/`compression` fields and `params`
/// map ask for it.
fn build_descriptor(
    ev: &ExtractedVar,
    pipeline: &DataPipeline,
) -> Result<DataObjectDescriptor, NetcdfError> {
    let mut desc = raw_descriptor(ev.dtype, ev.shape.clone());

    let unpacked;
    let pipeline = if pipeline.encoding == "simple_packing" && !ev.packable {
        unpacked = DataPipeline {
            encoding: "none".to_string(),
            ..pipeline.clone()
        };
        &unpacked
    } else {
        pipeline
    };

    // szip takes samples of 32 bits at most; shuffled elements are bytes to it.
    let shuffled;
    let pipeline = if pipeline.compression == "szip"
        && pipeline.encoding == "none"
        && pipeline.filter == "none"
        && ev.dtype.byte_width() > 4
    {
        shuffled = DataPipeline {
            filter: "shuffle".to_string(),
            ..pipeline.clone()
        };
        &shuffled
    } else {
        pipeline
    };

    // Typed copies of the values only when they are going to be packed.
    let packed = pipeline.encoding == "simple_packing";
    let float32: Option<Vec<f32>> = (packed && ev.dtype == Dtype::Float32)
        .then(|| elements(&ev.data_bytes, f32::from_le_bytes).collect());
    let float64: Option<Vec<f64>> = (packed && ev.dtype == Dtype::Float64)
        .then(|| elements(&ev.data_bytes, f64::from_le_bytes).collect());

    // Delegate to the shared helper in tensogram::pipeline; map
    // its human-readable error string into NetcdfError::InvalidData.
    let values_to_pack = float32
        .as_deref()
        .map(PackingValues::Float32)
        .or_else(|| float64.as_deref().map(PackingValues::Float64));
    apply_pipeline(&mut desc, values_to_pack, pipeline, &ev.name)
        .map_err(NetcdfError::InvalidData)?;

    Ok(desc)
}

fn encode_as_one_message(
    extracted: &[ExtractedVar],
    encode_options: &tensogram::EncodeOptions,
    pipeline: &DataPipeline,
) -> Result<Vec<Vec<u8>>, NetcdfError> {
    let base: Vec<BTreeMap<String, CborValue>> =
        extracted.iter().map(|ev| ev.base_entry.clone()).collect();

    let global_meta = GlobalMetadata {
        base,
        ..Default::default()
    };

    let descriptors_and_data: Vec<(DataObjectDescriptor, &[u8])> = extracted
        .iter()
        .map(|ev| Ok((build_descriptor(ev, pipeline)?, ev.data_bytes.as_slice())))
        .collect::<Result<Vec<_>, NetcdfError>>()?;

    let refs: Vec<(&DataObjectDescriptor, &[u8])> =
        descriptors_and_data.iter().map(|(d, b)| (d, *b)).collect();

    let encoded = encode(&global_meta, &refs, encode_options)
        .map_err(|e| NetcdfError::Encode(e.to_string()))?;

    Ok(vec![encoded])
}

fn encode_one_per_variable(
    extracted: &[ExtractedVar],
    encode_options: &tensogram::EncodeOptions,
    pipeline: &DataPipeline,
) -> Result<Vec<Vec<u8>>, NetcdfError> {
    let mut results = Vec::with_capacity(extracted.len());

    for ev in extracted {
        let global_meta = GlobalMetadata {
            base: vec![ev.base_entry.clone()],
            ..Default::default()
        };

        let desc = build_descriptor(ev, pipeline)?;
        let encoded = encode(
            &global_meta,
            &[(&desc, ev.data_bytes.as_slice())],
            encode_options,
        )
        .map_err(|e| NetcdfError::Encode(e.to_string()))?;

        results.push(encoded);
    }

    Ok(results)
}

fn encode_by_record(
    file: &netcdf::File,
    ctx: &FileContext<'_>,
    encode_options: &tensogram::EncodeOptions,
) -> Result<Vec<Vec<u8>>, NetcdfError> {
    if !file
        .variables()
        .any(|var| reject_unsupported_vartype(&var.name(), &var.vartype()).is_ok())
    {
        return Err(NetcdfError::NoVariables);
    }

    let unlimited_dim = file
        .dimensions()
        .find(|d| d.is_unlimited())
        .map(|d| (d.name().to_string(), d.len()));

    let (unlimited_name, record_count) =
        unlimited_dim.ok_or_else(|| NetcdfError::NoUnlimitedDimension {
            file: ctx.path.clone(),
        })?;

    let mut results = Vec::with_capacity(record_count);

    for record_idx in 0..record_count {
        let mut extracted: Vec<ExtractedVar> = Vec::new();

        for var in file.variables() {
            let has_unlimited = var.dimensions().iter().any(|d| d.name() == unlimited_name);
            let result = if has_unlimited {
                extract_variable_record(&var, ctx, record_idx, &unlimited_name)
            } else {
                extract_variable(&var, ctx)
            };
            push_extracted_or_warn(result, ctx, &mut extracted)?;
        }

        if !extracted.is_empty() {
            let msgs = encode_as_one_message(&extracted, encode_options, &ctx.options.pipeline)?;
            results.extend(msgs);
        }
    }

    Ok(results)
}

fn extract_variable_record(
    var: &netcdf::Variable<'_>,
    ctx: &FileContext<'_>,
    record_idx: usize,
    unlimited_name: &str,
) -> Result<ExtractedVar, NetcdfError> {
    let var_name = var.name();
    let vartype = var.vartype();
    reject_unsupported_vartype(&var_name, &vartype)?;

    let dims = var.dimensions();
    let shape: Vec<u64> = dims
        .iter()
        .filter(|d| d.name() != unlimited_name)
        .map(|d| d.len() as u64)
        .collect();
    // Per-record objects drop the unlimited dimension from their shape.
    let dim_names: Vec<CborValue> = dims
        .iter()
        .filter(|d| d.name() != unlimited_name)
        .map(|d| CborValue::Text(d.name()))
        .collect();

    // Invariant: encode_by_record only calls us with variables that
    // actually have the unlimited dimension in their dim list. If a
    // future caller violates that we'd rather get a clear error than
    // silently read from position 0.
    let unlimited_pos = dims
        .iter()
        .position(|d| d.name() == unlimited_name)
        .ok_or_else(|| {
            NetcdfError::InvalidData(format!(
                "extract_variable_record: variable '{var_name}' has no dimension \
                 matching unlimited '{unlimited_name}'"
            ))
        })?;

    let extents = build_record_extents(dims, unlimited_pos, record_idx);

    let (dtype, data_bytes) = read_native_extents(var, &var_name, &vartype, &extents)?;

    let mut netcdf_meta = extract_var_attrs(var);
    netcdf_meta.insert("_dims".to_string(), CborValue::Array(dim_names));
    netcdf_meta.insert("_file".to_string(), ctx.file_meta.clone());
    netcdf_meta.insert(
        "record_index".to_string(),
        CborValue::Integer((record_idx as i64).into()),
    );

    let attr_types = extract_var_attr_types(var);
    if !attr_types.is_empty() {
        netcdf_meta.insert("_attr_types".to_string(), cbor_map_from(&attr_types));
    }

    if !ctx.global_attrs.is_empty() {
        netcdf_meta.insert("_global".to_string(), cbor_map_from(&ctx.global_attrs));
        if !ctx.global_attr_types.is_empty() {
            netcdf_meta.insert(
                "_global_types".to_string(),
                cbor_map_from(&ctx.global_attr_types),
            );
        }
    }

    let cf_meta = ctx.options.cf.then(|| extract_cf_attrs(var));
    let base_entry = build_base_entry(&var_name, &netcdf_meta, cf_meta.as_ref());
    // A record split unpacks nothing, but values that could not be read
    // properly are not to be packed either.
    let unusable = match Packing::of(var) {
        Some(Err(unusable)) => unusable,
        _ => unusable_fill_attributes(var),
    };
    let values = unusable_values(&unusable);
    let packable = ctx.packable(var, dtype, &data_bytes, &values, true);

    Ok(ExtractedVar {
        name: var_name,
        dtype,
        shape,
        data_bytes,
        base_entry,
        packable,
    })
}

fn build_record_extents(
    dims: &[netcdf::Dimension<'_>],
    unlimited_pos: usize,
    record_idx: usize,
) -> Vec<netcdf::Extent> {
    dims.iter()
        .enumerate()
        .map(|(i, d)| {
            if i == unlimited_pos {
                netcdf::Extent::Index(record_idx)
            } else {
                netcdf::Extent::SliceCount {
                    start: 0,
                    stride: 1,
                    count: d.len(),
                }
            }
        })
        .collect()
}

fn read_native_extents(
    var: &netcdf::Variable<'_>,
    var_name: &str,
    vartype: &NcVariableType,
    extents: &[netcdf::Extent],
) -> Result<(Dtype, Vec<u8>), NetcdfError> {
    macro_rules! read_ext {
        ($t:ty, $dtype:expr) => {{
            let vals: Vec<$t> = var
                .get_values(extents)
                .map_err(|e| NetcdfError::InvalidData(format!("reading '{var_name}': {e}")))?;
            let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            Ok(($dtype, bytes))
        }};
    }

    match vartype {
        NcVariableType::Int(IntType::I8) => read_ext!(i8, Dtype::Int8),
        NcVariableType::Int(IntType::U8) => {
            let vals: Vec<u8> = var
                .get_values(extents)
                .map_err(|e| NetcdfError::InvalidData(format!("reading '{var_name}': {e}")))?;
            Ok((Dtype::Uint8, vals))
        }
        NcVariableType::Int(IntType::I16) => read_ext!(i16, Dtype::Int16),
        NcVariableType::Int(IntType::U16) => read_ext!(u16, Dtype::Uint16),
        NcVariableType::Int(IntType::I32) => read_ext!(i32, Dtype::Int32),
        NcVariableType::Int(IntType::U32) => read_ext!(u32, Dtype::Uint32),
        NcVariableType::Int(IntType::I64) => read_ext!(i64, Dtype::Int64),
        NcVariableType::Int(IntType::U64) => read_ext!(u64, Dtype::Uint64),
        NcVariableType::Float(FloatType::F32) => read_ext!(f32, Dtype::Float32),
        NcVariableType::Float(FloatType::F64) => read_ext!(f64, Dtype::Float64),
        _ => Err(NetcdfError::UnsupportedType {
            name: var_name.to_string(),
            reason: format!("unhandled type {vartype:?}"),
        }),
    }
}
