// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! Reading a variable that is packed with `scale_factor` / `add_offset`, and
//! telling which values `simple_packing` would damage.
//!
//! Points never written hold the default fill value of the stored type, unless
//! the variable has its own `_FillValue`.  Such points are not taken as missing,
//! but they stop packing.  That goes for `byte` and `ubyte` too, although their
//! defaults may well be data: not packing loses nothing.
//!
//! Points equal to `_FillValue` or `missing_value` are missing.  They are
//! found by comparing the values as they are stored, before the scale and the
//! offset: float64 cannot tell all 64-bit integers apart.
//!
//! `_Unsigned = "true"` marks a signed integer variable whose values, fill and
//! missing values included, are unsigned: the classic NetCDF formats have no
//! unsigned types.

use netcdf::AttributeValue;
use netcdf::NcTypeDescriptor;
use netcdf::types::{FloatType, IntType, NcVariableType};
use tensogram::Dtype;

use crate::coordinates::texts;
use crate::error::NetcdfError;

/// One element of a numeric attribute, exact for every NetCDF type.
#[derive(Debug, Clone, Copy)]
enum Number {
    Int(i128),
    Float(f64),
}

/// The elements of a numeric attribute, or `None` for a text attribute.
fn numbers(value: &AttributeValue) -> Option<Vec<Number>> {
    use AttributeValue as A;

    fn ints<T: Copy + Into<i128>>(values: &[T]) -> Vec<Number> {
        values.iter().map(|&v| Number::Int(v.into())).collect()
    }
    fn floats<T: Copy + Into<f64>>(values: &[T]) -> Vec<Number> {
        values.iter().map(|&v| Number::Float(v.into())).collect()
    }

    Some(match value {
        A::Schar(v) => ints(&[*v]),
        A::Schars(v) => ints(v),
        A::Uchar(v) => ints(&[*v]),
        A::Uchars(v) => ints(v),
        A::Short(v) => ints(&[*v]),
        A::Shorts(v) => ints(v),
        A::Ushort(v) => ints(&[*v]),
        A::Ushorts(v) => ints(v),
        A::Int(v) => ints(&[*v]),
        A::Ints(v) => ints(v),
        A::Uint(v) => ints(&[*v]),
        A::Uints(v) => ints(v),
        A::Longlong(v) => ints(&[*v]),
        A::Longlongs(v) => ints(v),
        A::Ulonglong(v) => ints(&[*v]),
        A::Ulonglongs(v) => ints(v),
        A::Float(v) => floats(&[*v]),
        A::Floats(v) => floats(v),
        A::Double(v) => floats(&[*v]),
        A::Doubles(v) => floats(v),
        A::Str(_) | A::Strs(_) => return None,
    })
}

/// A negative attribute value of an unsigned variable of `bits` bits is
/// written in the signed type: -1 stands for the largest value.
fn as_unsigned(number: Number, bits: u32) -> Number {
    let size = 1_i128 << bits;
    let integral = match number {
        Number::Int(i) => i,
        Number::Float(f) if f.fract() == 0.0 => f as i128,
        Number::Float(_) => return number,
    };
    if (-size / 2..0).contains(&integral) {
        Number::Int(integral + size)
    } else {
        number
    }
}

/// A type the values of a variable are stored or meant in.
trait StoredValue: NcTypeDescriptor + Copy + PartialEq + std::fmt::Debug {
    /// What the library writes where a variable of this type, without
    /// `_FillValue`, was never written (the `NC_FILL_*` value).
    const DEFAULT_FILL: Self;
    /// The stored value an attribute element stands for, or `None` when this
    /// type cannot hold it, so that no point can be equal to it.
    fn from_number(number: Number) -> Option<Self>;
    fn to_f64(self) -> f64;
}

macro_rules! stored_integer {
    ($($t:ty: $default_fill:expr),*) => {$(
        impl StoredValue for $t {
            const DEFAULT_FILL: Self = $default_fill;
            fn from_number(number: Number) -> Option<Self> {
                match number {
                    Number::Int(i) => Self::try_from(i).ok(),
                    // Saturates far outside every integer type of NetCDF.
                    Number::Float(f) if f.fract() == 0.0 => Self::try_from(f as i128).ok(),
                    Number::Float(_) => None,
                }
            }
            fn to_f64(self) -> f64 {
                self as f64
            }
        }
    )*};
}

stored_integer!(
    i8: -127,
    u8: u8::MAX,
    i16: -32_767,
    u16: u16::MAX,
    i32: -2_147_483_647,
    u32: u32::MAX,
    i64: -9_223_372_036_854_775_806,
    u64: u64::MAX - 1
);

impl StoredValue for f32 {
    const DEFAULT_FILL: Self = 9.969_21e36;
    fn from_number(number: Number) -> Option<Self> {
        match number {
            Number::Int(i) => Some(i as f32),
            // A float64 too large for float32 must not stand for infinity.
            Number::Float(f) => Some(f as f32).filter(|v| v.is_finite() || !f.is_finite()),
        }
    }
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
}

impl StoredValue for f64 {
    const DEFAULT_FILL: Self = 9.969_209_968_386_869e36;
    fn from_number(number: Number) -> Option<Self> {
        match number {
            Number::Int(i) => Some(i as f64),
            Number::Float(f) => Some(f),
        }
    }
    fn to_f64(self) -> f64 {
        self
    }
}

/// Why packing would damage values that hold the default fill value.
fn holds_default_fill<T: StoredValue>(
    var: &netcdf::Variable<'_>,
    mut values: impl Iterator<Item = T>,
) -> Option<String> {
    let default_fill = T::DEFAULT_FILL;
    (var.attribute("_FillValue").is_none() && values.any(|v| v == default_fill)).then(|| {
        format!("it holds {default_fill:?}, the NetCDF default fill value of points never written")
    })
}

/// The values of an unpacked variable.
pub(crate) struct Unpacked {
    /// Little-endian float64, with NaN at the missing points.
    pub(crate) data: Vec<u8>,
    /// Points never written were scaled like data: why they must not be packed.
    pub(crate) default_fill: Option<String>,
}

/// An attribute that stops its variable from being unpacked.
pub(crate) struct Unusable {
    pub(crate) attribute: &'static str,
    pub(crate) reason: String,
}

/// The attributes that name the missing points of a variable.
const FILL_ATTRIBUTES: [&str; 2] = ["_FillValue", "missing_value"];

/// The elements of the numeric attribute `attribute`, or why they cannot be
/// used; `None` when `var` does not have it.
fn read_numbers(
    var: &netcdf::Variable<'_>,
    attribute: &'static str,
) -> Option<Result<Vec<Number>, Unusable>> {
    let reason = match var.attribute(attribute)?.value() {
        Ok(value) => match numbers(&value) {
            Some(numbers) => return Some(Ok(numbers)),
            None => "is text".to_string(),
        },
        Err(e) => format!("cannot be read ({e})"),
    };
    Some(Err(Unusable { attribute, reason }))
}

/// The fill attributes of `var` that cannot be used to find its missing points,
/// whether it is packed or not.
pub(crate) fn unusable_fill_attributes(var: &netcdf::Variable<'_>) -> Vec<Unusable> {
    FILL_ATTRIBUTES
        .iter()
        .filter_map(|attribute| read_numbers(var, attribute)?.err())
        .collect()
}

/// What the attributes of a packed variable say about its stored values.
pub(crate) struct Packing {
    scale_factor: Option<f64>,
    add_offset: Option<f64>,
    missing: Vec<Number>,
    /// `_Unsigned = "true"`, which matters for signed integer variables.
    unsigned: bool,
}

impl Packing {
    /// `None` for a variable with neither `scale_factor` nor `add_offset`,
    /// which is not packed.
    pub(crate) fn of(var: &netcdf::Variable<'_>) -> Option<Result<Self, Vec<Unusable>>> {
        var.attribute("scale_factor")
            .or_else(|| var.attribute("add_offset"))?;

        let mut unusable = Vec::new();
        let mut read = |attribute: &'static str| -> Option<Vec<Number>> {
            read_numbers(var, attribute)?
                .map_err(|e| unusable.push(e))
                .ok()
        };

        let scale_factor = read("scale_factor");
        let add_offset = read("add_offset");
        let missing: Vec<Number> = FILL_ATTRIBUTES
            .into_iter()
            .filter_map(read)
            .flatten()
            .collect();

        let mut single = |attribute: &'static str, numbers: Option<Vec<Number>>| {
            let reason = match numbers?.as_slice() {
                &[number] => match f64::from_number(number) {
                    Some(value) if value.is_finite() => return Some(value),
                    _ => "is not a finite number".to_string(),
                },
                other => format!("has {} values instead of one", other.len()),
            };
            unusable.push(Unusable { attribute, reason });
            None
        };

        let scale_factor = single("scale_factor", scale_factor);
        let add_offset = single("add_offset", add_offset);

        let unsigned = texts(var, "_Unsigned")
            .iter()
            .any(|text| text.eq_ignore_ascii_case("true"));

        Some(if unusable.is_empty() {
            Ok(Self {
                scale_factor,
                add_offset,
                missing,
                unsigned,
            })
        } else {
            Err(unusable)
        })
    }

    /// The whole variable, unpacked.
    pub(crate) fn unpack(
        &self,
        var: &netcdf::Variable<'_>,
        var_name: &str,
    ) -> Result<Unpacked, NetcdfError> {
        /// Unpack a variable stored as `$stored` whose values mean `$meant`.
        macro_rules! unpack {
            ($stored:ty as $meant:ty, $missing:expr) => {
                self.unpack_values(var, var_name, |v: $stored| v as $meant, $missing)
            };
        }
        /// A signed integer type, or with `_Unsigned` its unsigned twin.
        macro_rules! signed {
            ($signed:ty, $unsigned:ty) => {
                if self.unsigned {
                    let missing = self
                        .missing
                        .iter()
                        .map(|&number| as_unsigned(number, <$unsigned>::BITS));
                    unpack!($signed as $unsigned, missing)
                } else {
                    unpack!($signed as $signed, self.missing.iter().copied())
                }
            };
        }
        /// A type that is read as it is stored.
        macro_rules! plain {
            ($t:ty) => {
                unpack!($t as $t, self.missing.iter().copied())
            };
        }

        match var.vartype() {
            NcVariableType::Int(IntType::I8) => signed!(i8, u8),
            NcVariableType::Int(IntType::I16) => signed!(i16, u16),
            NcVariableType::Int(IntType::I32) => signed!(i32, u32),
            NcVariableType::Int(IntType::I64) => signed!(i64, u64),
            NcVariableType::Int(IntType::U8) => plain!(u8),
            NcVariableType::Int(IntType::U16) => plain!(u16),
            NcVariableType::Int(IntType::U32) => plain!(u32),
            NcVariableType::Int(IntType::U64) => plain!(u64),
            NcVariableType::Float(FloatType::F32) => plain!(f32),
            NcVariableType::Float(FloatType::F64) => plain!(f64),
            other => Err(NetcdfError::UnsupportedType {
                name: var_name.to_string(),
                reason: format!("unhandled type {other:?}"),
            }),
        }
    }

    /// Read the values as stored, take each for what it means, and apply
    /// `missing`, the scale and the offset.
    fn unpack_values<S, M>(
        &self,
        var: &netcdf::Variable<'_>,
        var_name: &str,
        meaning: fn(S) -> M,
        missing: impl Iterator<Item = Number>,
    ) -> Result<Unpacked, NetcdfError>
    where
        S: StoredValue,
        M: StoredValue,
    {
        let missing: Vec<M> = missing.filter_map(M::from_number).collect();
        let stored: Vec<S> = var.get_values(..).map_err(|e| {
            NetcdfError::InvalidData(format!("reading '{var_name}' for unpacking: {e}"))
        })?;

        let default_fill = holds_default_fill(var, stored.iter().copied());
        let data = stored
            .into_iter()
            .flat_map(|stored| {
                let meant = meaning(stored);
                let mut value = meant.to_f64();
                if missing.contains(&meant) {
                    value = f64::NAN;
                } else {
                    if let Some(scale_factor) = self.scale_factor {
                        value *= scale_factor;
                    }
                    if let Some(add_offset) = self.add_offset {
                        value += add_offset;
                    }
                }
                value.to_le_bytes()
            })
            .collect();
        Ok(Unpacked { data, default_fill })
    }
}

/// The elements of a little-endian payload, read one by one.
pub(crate) fn elements<const N: usize, T>(
    bytes: &[u8],
    from: fn([u8; N]) -> T,
) -> impl Iterator<Item = T> + Clone {
    bytes.chunks_exact(N).map(move |chunk| {
        let mut element = [0u8; N];
        element.copy_from_slice(chunk);
        from(element)
    })
}

/// Why `simple_packing` would damage the float values in `data`, the payload of
/// `var` with type `dtype`; `None` when it would not.
///
/// It has no NaN or infinity.  A variable that was not `unpacked` also holds
/// its fill and missing values as numbers: packing would change them and, when
/// they are large, every other value.  Only values that are there count.  (What
/// unpacking finds is in [`Unpacked`].)
pub(crate) fn damage_by_packing(
    var: &netcdf::Variable<'_>,
    dtype: Dtype,
    data: &[u8],
    unpacked: bool,
) -> Option<String> {
    match dtype {
        Dtype::Float32 => damage(var, elements(data, f32::from_le_bytes), unpacked),
        Dtype::Float64 => damage(var, elements(data, f64::from_le_bytes), unpacked),
        _ => None,
    }
}

fn damage<T: StoredValue>(
    var: &netcdf::Variable<'_>,
    values: impl Iterator<Item = T> + Clone,
    unpacked: bool,
) -> Option<String> {
    if values.clone().any(|v| v.to_f64().is_nan()) {
        return Some("it holds NaN".to_string());
    }
    if values.clone().any(|v| v.to_f64().is_infinite()) {
        return Some("it holds infinity".to_string());
    }
    if unpacked {
        return None;
    }
    for attribute in FILL_ATTRIBUTES {
        let Some(Ok(numbers)) = read_numbers(var, attribute) else {
            continue;
        };
        let missing: Vec<T> = numbers.into_iter().filter_map(T::from_number).collect();
        if let Some(found) = values.clone().find(|v| missing.contains(v)) {
            return Some(format!("it holds {found:?}, its {attribute}"));
        }
    }
    holds_default_fill(var, values)
}
