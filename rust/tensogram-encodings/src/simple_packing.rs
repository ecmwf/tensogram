// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

use thiserror::Error;

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum PackingError {
    #[error("NaN value encountered at index {0}")]
    NanValue(usize),
    /// A ±Infinity value was encountered.  Simple-packing's scale-factor
    /// computation would otherwise produce a meaningless (infinite or
    /// `i32::MAX`-saturated) `binary_scale_factor`, so infinities are
    /// rejected alongside NaN.  Report the first offending index.
    #[error("infinite value encountered at index {0}")]
    InfiniteValue(usize),
    #[error("bits_per_value {0} exceeds maximum of 64")]
    BitsPerValueTooLarge(u32),
    /// A [`SimplePackingParams`] field is outside the range that encoding and
    /// decoding accept: a `reference_value` that is not finite, or a scale
    /// factor beyond [`MAX_REASONABLE_BINARY_SCALE`] or
    /// [`MAX_REASONABLE_DECIMAL_SCALE`], or two factors whose step is infinite
    /// or zero.  [`compute_params`] reports it too, when the data would need
    /// such a factor.
    ///
    /// `field` names the offending field; `reason` explains the rule broken.
    #[error("invalid {field}: {reason}")]
    InvalidParams { field: &'static str, reason: String },
    /// No binary scale factor can be computed for data whose range, times
    /// `10^decimal_scale_factor` and divided over the packed integers, is
    /// infinite or too small for float64.
    #[error(
        "simple_packing cannot compute a binary scale factor for values from {min:e} to {max:e} \
         with decimal_scale_factor {decimal_scale_factor}: (max - min) * 10^D / (2^bits - 1) is \
         not a finite non-zero float64"
    )]
    UnpackableRange {
        min: f64,
        max: f64,
        decimal_scale_factor: i32,
    },
    #[error("insufficient data: expected at least {expected} bytes, got {actual}")]
    InsufficientData { expected: usize, actual: usize },
    #[error("output size overflow: {num_values} values × {bytes_per_value} bytes")]
    OutputSizeOverflow {
        num_values: usize,
        bytes_per_value: usize,
    },
    /// Total-bits math overflowed `u128` before any slice or
    /// allocation step. Structurally unreachable under the current
    /// public API — `usize::MAX * 64` still fits in `u128` on every
    /// supported target, and `bits_per_value > 64` is rejected earlier
    /// via [`BitsPerValueTooLarge`](PackingError::BitsPerValueTooLarge).
    /// The variant is kept as defensive insurance so a future increase
    /// in the `bits_per_value` width does not silently wrap.
    #[error("bit-count overflow: {num_values} values × {bits_per_value} bits per value")]
    BitCountOverflow {
        num_values: usize,
        bits_per_value: u32,
    },
    /// Fallible output-buffer reservation failed — the descriptor-derived
    /// `num_values` is too large for the allocator to satisfy. Guards
    /// against pathological sizes aborting the process in place of an
    /// infallible `vec![_; N]` / `Vec::with_capacity`. Fires from the
    /// `simple_packing` decode paths that produce the `Vec<f64>` output
    /// buffer.
    #[error("failed to reserve {bytes} bytes for simple_packing decode output buffer: {reason}")]
    AllocationFailed { bytes: usize, reason: String },
    /// Internal invariant violation — specialised aligned-width encoder
    /// was invoked with an unsupported byte width. This is unreachable
    /// under the public API; surfaced as an error instead of panicking
    /// so the library remains panic-free even on developer error.
    #[error("internal error: aligned packing does not support byte width {0}")]
    UnsupportedAlignedWidth(usize),
    /// A packed integer held in whole bytes has a bit set above its width, so
    /// it was not written by a packer.  `index` counts from the first decoded
    /// value.
    #[error(
        "simple_packing_aligned: packed value {index} has bits set above its {bits_per_value} \
         bits; the data is damaged"
    )]
    BitsAboveWidth { index: usize, bits_per_value: u32 },
    /// The pipeline was given elements that are neither float32 nor float64,
    /// or whose size does not fit the type it was told to pack.
    #[error(
        "simple_packing supports only float32 (element size 4) and float64 (element size 8); \
         configured for {expected}, got element size {element_size} with swap unit {swap_unit_size}"
    )]
    UnsupportedElements {
        expected: &'static str,
        element_size: usize,
        swap_unit_size: usize,
    },
    /// Packing float32 elements would write a value that cannot be read back:
    /// `value` would decode as `read_back`, which is not a finite float32.
    #[error(
        "simple_packing cannot store {value:e} as float32 with these parameters: it would be \
         read back as {read_back:e}, outside the float32 range; use more bits per value, other \
         parameters, or float64"
    )]
    OutsideFloat32Range { value: f64, read_back: f64 },
    /// A decoded value is not a finite float32, so the data or its parameters
    /// are not those of a float32 object.  `index` counts from the first
    /// decoded value.
    #[error(
        "simple_packing: decoded value {index} is {value:e}, which is not a finite float32; \
         the data or its sp_* parameters are damaged"
    )]
    NotFiniteAsFloat32 { index: usize, value: f64 },
    /// Packing would write a value that cannot be read back: `value` would
    /// decode as `read_back`, which is not a finite float64.
    #[error(
        "simple_packing cannot store {value:e} with these parameters: it would be read back as \
         {read_back:e}, outside the float64 range; use more bits per value or other parameters"
    )]
    OutsideFloat64Range { value: f64, read_back: f64 },
    /// A decoded value overflowed float64.  `index` counts from the first
    /// decoded value.
    #[error(
        "simple_packing: decoded value {index} is {value:e}, which is not finite; \
         the data or its sp_* parameters are damaged"
    )]
    NotFinite { index: usize, value: f64 },
}

/// Largest accepted `|binary_scale_factor|`: `2^E` and `2^-E` are both finite,
/// non-zero float64 numbers up to it.  It is wide enough for float64 data of any
/// magnitude.
///
/// Exposed as a constant so downstream callers can check their own params.
pub const MAX_REASONABLE_BINARY_SCALE: i32 = 1023;

/// Largest accepted `|decimal_scale_factor|`: `10^D` and `10^-D` are both
/// finite, non-zero float64 numbers up to it.
pub const MAX_REASONABLE_DECIMAL_SCALE: i32 = 308;

/// Refuse a scale factor further from zero than `max`.
fn check_scale_factor(field: &'static str, value: i32, max: i32) -> Result<(), PackingError> {
    // `unsigned_abs` also holds for `i32::MIN`.
    if value.unsigned_abs() > max.unsigned_abs() {
        return Err(PackingError::InvalidParams {
            field,
            reason: format!("value {value} is outside the accepted range -{max}..={max}"),
        });
    }
    Ok(())
}

/// Refuse params that no value could be packed or read with.
///
/// Encoding and decoding run it first; callers that only hold a description of
/// packed data can run it without the data.  It requires:
///
/// - `bits_per_value <= 64`;
/// - a finite `reference_value`;
///
/// and, when `bits_per_value > 0`:
///
/// - `|binary_scale_factor| <= MAX_REASONABLE_BINARY_SCALE`;
/// - `|decimal_scale_factor| <= MAX_REASONABLE_DECIMAL_SCALE`;
/// - a packing scale `10^D * 2^-E` and inverse that are finite and non-zero,
///   so the arithmetic on the factors that follows cannot overflow.
///
/// With `bits_per_value == 0` (a constant field) the payload is empty and every
/// value is the reference value: the scale factors take no part, and any are
/// accepted.
pub fn validate_params(params: &SimplePackingParams) -> Result<(), PackingError> {
    if params.bits_per_value > 64 {
        return Err(PackingError::BitsPerValueTooLarge(params.bits_per_value));
    }
    if !params.reference_value.is_finite() {
        return Err(PackingError::InvalidParams {
            field: "reference_value",
            reason: format!("must be finite, got {}", params.reference_value),
        });
    }
    if params.bits_per_value == 0 {
        return Ok(());
    }
    check_scale_factor(
        "binary_scale_factor",
        params.binary_scale_factor,
        MAX_REASONABLE_BINARY_SCALE,
    )?;
    check_scale_factor(
        "decimal_scale_factor",
        params.decimal_scale_factor,
        MAX_REASONABLE_DECIMAL_SCALE,
    )?;
    let usable = |scale: f64| scale.is_finite() && scale > 0.0;
    if !usable(packing_scale(params)) || !usable(unpacking_scale(params)) {
        return Err(PackingError::InvalidParams {
            field: "binary_scale_factor",
            reason: format!(
                "with value {} and decimal_scale_factor {}, the step 2^E * 10^-D or its \
                 inverse is not a finite non-zero float64",
                params.binary_scale_factor, params.decimal_scale_factor,
            ),
        });
    }
    Ok(())
}

/// Minimum number of values below which the parallel simple_packing
/// paths (min/max scan, encode, decode) fall back to sequential.
/// Rayon's par_iter cost on small buffers exceeds the gain; 64 KiB of
/// f64 = 8192 values is a reasonable break-even on modern CPUs.
#[cfg(feature = "threads")]
const PARALLEL_MIN_VALUES: usize = 8192;

/// Classify `v` for simple-packing validation.  Finite values flow
/// through; NaN and ±Infinity are rejected with an index-qualified
/// error.  Inlined so the sequential and parallel scans share one
/// source of truth for the "what counts as an encodable value?"
/// predicate.
#[inline]
fn validate_sample(v: f64, i: usize) -> Result<(), PackingError> {
    if v.is_nan() {
        Err(PackingError::NanValue(i))
    } else if v.is_infinite() {
        Err(PackingError::InfiniteValue(i))
    } else {
        Ok(())
    }
}

/// Run a min/max scan over `values`, returning the first
/// `NanValue`/`InfiniteValue` error observed.
///
/// In parallel mode (`threads >= 2`), work-stealing means the reported
/// index is whichever offending sample the first-to-fail worker saw —
/// not necessarily the globally-first one.  Sequential mode preserves
/// the first-offender guarantee.
fn scan_min_max<T: Copy + Into<f64> + Sync>(
    values: &[T],
    #[allow(unused_variables)] threads: u32,
) -> Result<(f64, f64), PackingError> {
    #[cfg(feature = "threads")]
    {
        if threads >= 2 && values.len() >= PARALLEL_MIN_VALUES {
            use rayon::prelude::*;
            return values
                .par_iter()
                .enumerate()
                .try_fold(
                    || (f64::INFINITY, f64::NEG_INFINITY),
                    |(mn, mx), (i, &v)| {
                        let v: f64 = v.into();
                        validate_sample(v, i)?;
                        Ok((mn.min(v), mx.max(v)))
                    },
                )
                .try_reduce(
                    || (f64::INFINITY, f64::NEG_INFINITY),
                    |(amn, amx), (bmn, bmx)| Ok((amn.min(bmn), amx.max(bmx))),
                );
        }
    }

    // Sequential scan — preserves first-offender-index semantics.
    let mut min_val = f64::INFINITY;
    let mut max_val = f64::NEG_INFINITY;
    for (i, &v) in values.iter().enumerate() {
        let v: f64 = v.into();
        validate_sample(v, i)?;
        if v < min_val {
            min_val = v;
        }
        if v > max_val {
            max_val = v;
        }
    }
    Ok((min_val, max_val))
}

#[derive(Debug, Clone)]
pub struct SimplePackingParams {
    pub reference_value: f64,
    pub binary_scale_factor: i32,
    pub decimal_scale_factor: i32,
    pub bits_per_value: u32,
}

pub fn compute_params(
    values: &[f64],
    bits_per_value: u32,
    decimal_scale_factor: i32,
) -> Result<SimplePackingParams, PackingError> {
    compute_params_with_threads(values, bits_per_value, decimal_scale_factor, 0)
}

/// Thread-aware variant of [`compute_params`].
///
/// `threads == 0` preserves the pre-0.13.0 sequential scan, including
/// the guarantee that the reported `NanValue(i)` is the **first** NaN
/// in `values`.
///
/// `threads > 0` splits the scan across rayon workers.  Output
/// `SimplePackingParams` are byte-identical to the sequential path
/// (min/max are associative and NaN-free slices produce the same
/// reduction regardless of split).  The caveat is NaN reporting:
/// when more than one NaN is present, the **index reported** may
/// belong to any of them (rayon's work-stealing reduction is not
/// order-preserving for short-circuit errors).  This trade-off was
/// accepted in the feature design — see
/// `docs/src/guide/multi-threaded-pipeline.md`.
pub fn compute_params_with_threads(
    values: &[f64],
    bits_per_value: u32,
    decimal_scale_factor: i32,
    threads: u32,
) -> Result<SimplePackingParams, PackingError> {
    params_for(values, bits_per_value, decimal_scale_factor, threads)
}

/// [`compute_params`] for float32 values, without a widened copy of them.
///
/// The parameters are those of the same values given as float64.
pub fn compute_params_f32(
    values: &[f32],
    bits_per_value: u32,
    decimal_scale_factor: i32,
) -> Result<SimplePackingParams, PackingError> {
    params_for(values, bits_per_value, decimal_scale_factor, 0)
}

/// Thread-aware variant of [`compute_params_f32`], on the same terms as
/// [`compute_params_with_threads`].
pub fn compute_params_f32_with_threads(
    values: &[f32],
    bits_per_value: u32,
    decimal_scale_factor: i32,
    threads: u32,
) -> Result<SimplePackingParams, PackingError> {
    params_for(values, bits_per_value, decimal_scale_factor, threads)
}

fn params_for<T: Copy + Into<f64> + Sync>(
    values: &[T],
    bits_per_value: u32,
    decimal_scale_factor: i32,
    threads: u32,
) -> Result<SimplePackingParams, PackingError> {
    if bits_per_value > 64 {
        return Err(PackingError::BitsPerValueTooLarge(bits_per_value));
    }
    // A constant field uses no scale factor, so any is kept as given.
    if bits_per_value > 0 {
        check_scale_factor(
            "decimal_scale_factor",
            decimal_scale_factor,
            MAX_REASONABLE_DECIMAL_SCALE,
        )?;
    }

    if values.is_empty() || bits_per_value == 0 {
        let reference_value = values.first().map_or(0.0, |&v| v.into());
        return Ok(SimplePackingParams {
            reference_value,
            binary_scale_factor: 0,
            decimal_scale_factor,
            bits_per_value,
        });
    }

    // Parallel scan when the `threads` feature is compiled in and the
    // caller requested it AND the input is large enough to amortise
    // the rayon split overhead.
    let (min_val, max_val) = scan_min_max(values, threads)?;

    let d_scale = 10f64.powi(decimal_scale_factor);

    let reference_value = min_val;
    let range = (max_val - min_val) * d_scale;

    let max_packed = if bits_per_value >= 64 {
        u64::MAX as f64
    } else {
        ((1u64 << bits_per_value) - 1) as f64
    };

    // binary_scale_factor E: range = 2^E * max_packed, so E = log2(range / max_packed)
    let quotient = range / max_packed;
    if !range.is_finite() || (quotient == 0.0 && max_val > min_val) {
        return Err(PackingError::UnpackableRange {
            min: min_val,
            max: max_val,
            decimal_scale_factor,
        });
    }
    // The cast is exact: the logarithm of a finite non-zero float64 is small.
    let binary_scale_factor = if quotient == 0.0 {
        0
    } else {
        quotient.log2().ceil() as i32
    };

    let params = SimplePackingParams {
        reference_value,
        binary_scale_factor,
        decimal_scale_factor,
        bits_per_value,
    };
    // Data too wide or too narrow for the bit count needs a factor outside the
    // accepted range: refuse it here rather than return unusable params.
    validate_params(&params)?;
    Ok(params)
}

/// The largest packed integer of `bits_per_value` bits (at most 64).
fn max_packed_int(bits_per_value: u32) -> u64 {
    if bits_per_value >= 64 {
        u64::MAX
    } else {
        (1u64 << bits_per_value) - 1
    }
}

/// `10^D * 2^-E`, from a difference to the reference value to a packed integer.
fn packing_scale(params: &SimplePackingParams) -> f64 {
    10f64.powi(params.decimal_scale_factor) * 2f64.powi(-params.binary_scale_factor)
}

/// `2^E * 10^-D`, from a packed integer to a difference to the reference value.
fn unpacking_scale(params: &SimplePackingParams) -> f64 {
    2f64.powi(params.binary_scale_factor) * 10f64.powi(-params.decimal_scale_factor)
}

/// `round((value - ref) * scale)`, kept within the packed width.
#[inline]
fn quantise(value: f64, refv: f64, scale: f64, max_packed: u64) -> u64 {
    // The saturating f64→u64 cast handles negative differences (→ 0);
    // `min` handles the rare +1 overshoot from rounding.
    (((value - refv) * scale).round() as u64).min(max_packed)
}

/// The value that a packed integer stands for.
#[inline]
fn dequantise(packed_int: u64, refv: f64, inv_scale: f64) -> f64 {
    refv + inv_scale * packed_int as f64
}

/// The first of the smallest and the largest of `values` that `fits` refuses
/// once packed and read back, with what it reads back as.
///
/// The packed integer grows with the value, and the decoded value with the
/// packed integer, so those two speak for all of `values`.
fn misread_extreme(
    values: &[f64],
    params: &SimplePackingParams,
    threads: u32,
    fits: fn(f64) -> bool,
) -> Result<Option<(f64, f64)>, PackingError> {
    if values.is_empty() {
        return Ok(None);
    }
    let (smallest, largest) = scan_min_max(values, threads)?;
    let read_back = |value: f64| {
        if params.bits_per_value == 0 {
            return params.reference_value;
        }
        let packed_int = quantise(
            value,
            params.reference_value,
            packing_scale(params),
            max_packed_int(params.bits_per_value),
        );
        dequantise(packed_int, params.reference_value, unpacking_scale(params))
    };
    Ok([smallest, largest]
        .into_iter()
        .map(|value| (value, read_back(value)))
        .find(|&(_, back)| !fits(back)))
}

/// Whether some packed integer of `params` stands for a value beyond float64.
/// While none does, no decoded value can overflow and none needs a look.
fn grid_overflows(params: &SimplePackingParams) -> bool {
    // Without packed bits every value is the finite reference value, and the
    // scale factors, which may then be anything, are not to be used.
    params.bits_per_value > 0
        && !dequantise(
            max_packed_int(params.bits_per_value),
            params.reference_value,
            unpacking_scale(params),
        )
        .is_finite()
}

/// How packed integers are laid out in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Layout {
    /// One after the other, without gaps: `simple_packing`.
    BitPacked,
    /// Each in its own `ceil(bits_per_value / 8)` bytes, most significant byte
    /// first, the bits above its width zero: `simple_packing_aligned`.  For 1
    /// to 32 bits.
    WholeBytes,
}

impl Layout {
    /// The bytes of each value, when every value has bytes of its own.
    pub(crate) fn value_width(self, bits_per_value: u32) -> Option<usize> {
        match (self, bits_per_value) {
            (Layout::BitPacked, 8 | 16 | 24 | 32) | (Layout::WholeBytes, 1..=32) => {
                Some((bits_per_value as usize).div_ceil(8))
            }
            _ => None,
        }
    }

    /// Refuse a bit count this layout cannot hold.
    fn check_bits(self, bits_per_value: u32) -> Result<(), PackingError> {
        if self == Layout::WholeBytes && self.value_width(bits_per_value).is_none() {
            return Err(PackingError::InvalidParams {
                field: "bits_per_value",
                reason: format!("whole-byte packing takes 1 to 32 bits, got {bits_per_value}"),
            });
        }
        Ok(())
    }
}

/// Pack values that will be read back as float32 elements.
///
/// The bytes are those of [`encode_in_layout`].  Parameters under which a
/// value would not be read back as a finite float32 are refused: rounding to
/// the packing grid can lift a value near `f32::MAX` above it, and given
/// parameters can place the grid outside the float32 range.
pub(crate) fn encode_for_float32(
    values: &[f64],
    params: &SimplePackingParams,
    threads: u32,
    layout: Layout,
) -> Result<Vec<u8>, PackingError> {
    let packed = encode_in_layout(values, params, threads, layout)?;
    let fits = |back: f64| (back as f32).is_finite();
    match misread_extreme(values, params, threads, fits)? {
        Some((value, read_back)) => Err(PackingError::OutsideFloat32Range { value, read_back }),
        None => Ok(packed),
    }
}

/// Encode f64 values to packed integer bytes (MSB-first bit packing).
pub fn encode(values: &[f64], params: &SimplePackingParams) -> Result<Vec<u8>, PackingError> {
    encode_with_threads(values, params, 0)
}

/// Thread-aware variant of [`encode`].
///
/// `threads == 0` preserves the pre-0.13.0 sequential path.
/// `threads > 0` splits the packing work across rayon workers.  Output
/// bytes are byte-identical to the sequential path regardless of
/// thread count (simple_packing is transparent under chunked
/// parallelism — each chunk produces the same MSB-first bits it would
/// in a sequential scan).
///
/// NaN handling: same short-circuit semantics as
/// [`compute_params_with_threads`] — when `threads > 0` the reported
/// NaN index may belong to any of several NaNs in the input.
pub fn encode_with_threads(
    values: &[f64],
    params: &SimplePackingParams,
    threads: u32,
) -> Result<Vec<u8>, PackingError> {
    encode_in_layout(values, params, threads, Layout::BitPacked)
}

/// [`encode_with_threads`], laying the packed integers out as `layout` says.
pub(crate) fn encode_in_layout(
    values: &[f64],
    params: &SimplePackingParams,
    threads: u32,
    layout: Layout,
) -> Result<Vec<u8>, PackingError> {
    let packed = pack(values, params, threads, layout)?;
    if grid_overflows(params)
        && let Some((value, read_back)) = misread_extreme(values, params, threads, f64::is_finite)?
    {
        return Err(PackingError::OutsideFloat64Range { value, read_back });
    }
    Ok(packed)
}

/// Check the params and the values, then pack them.
fn pack(
    values: &[f64],
    params: &SimplePackingParams,
    #[allow(unused_variables)] threads: u32,
    layout: Layout,
) -> Result<Vec<u8>, PackingError> {
    // Safety net: check params before any real work.  Catches
    // hand-crafted or mutated params that would otherwise produce
    // silently-wrong output.  See `validate_params` for the full
    // catalogue of failure modes.
    validate_params(params)?;

    if params.bits_per_value > 64 {
        return Err(PackingError::BitsPerValueTooLarge(params.bits_per_value));
    }
    layout.check_bits(params.bits_per_value)?;

    // NaN / Inf scan.  When parallel, this is fused into the packing
    // loop below; sequential goes through the fast check so the
    // first-offender-index guarantee holds.
    // With 0 bits there is no packing loop to fuse the check into.
    #[cfg(feature = "threads")]
    let parallel =
        threads >= 2 && values.len() >= PARALLEL_MIN_VALUES && params.bits_per_value != 0;
    #[cfg(not(feature = "threads"))]
    let parallel = false;

    if !parallel {
        for (i, &v) in values.iter().enumerate() {
            validate_sample(v, i)?;
        }
    }

    if params.bits_per_value == 0 {
        return Ok(Vec::new());
    }

    let bpv = params.bits_per_value;
    // packed_int = round((value - ref) * 10^D / 2^E)
    //            = round((value - ref) * scale)
    let scale = packing_scale(params);
    let refv = params.reference_value;
    let max_packed = max_packed_int(bpv);
    let width = layout.value_width(bpv);

    if parallel {
        #[cfg(feature = "threads")]
        {
            return match width {
                Some(1) => encode_aligned_par::<1>(values, refv, scale, max_packed),
                Some(2) => encode_aligned_par::<2>(values, refv, scale, max_packed),
                Some(3) => encode_aligned_par::<3>(values, refv, scale, max_packed),
                Some(4) => encode_aligned_par::<4>(values, refv, scale, max_packed),
                _ => encode_generic_par(values, refv, scale, max_packed, bpv),
            };
        }
    }

    match width {
        Some(1) => encode_aligned::<1>(values, refv, scale, max_packed),
        Some(2) => encode_aligned::<2>(values, refv, scale, max_packed),
        Some(3) => encode_aligned::<3>(values, refv, scale, max_packed),
        Some(4) => encode_aligned::<4>(values, refv, scale, max_packed),
        _ => encode_generic(values, refv, scale, max_packed, bpv),
    }
}

/// Write `q` into a chunk as `N` MSB-first big-endian bytes.
///
/// Shared by the aligned sequential and parallel paths.  `N` is always
/// one of 1, 2, 3, 4 — the compiler specialises each caller. All public
/// callers go through `encode_aligned`, which rejects unsupported widths
/// with `PackingError::UnsupportedAlignedWidth` before this helper runs,
/// so the fall-through arm is unreachable in practice. We use `continue`
/// rather than `unreachable!()` so the library remains panic-free even
/// under developer misuse.
#[inline]
fn splat_aligned<const N: usize>(chunk: &mut [u8], q: u64) {
    match N {
        1 => {
            chunk[0] = q as u8;
        }
        2 => {
            chunk[0] = (q >> 8) as u8;
            chunk[1] = q as u8;
        }
        3 => {
            chunk[0] = (q >> 16) as u8;
            chunk[1] = (q >> 8) as u8;
            chunk[2] = q as u8;
        }
        4 => {
            chunk[0] = (q >> 24) as u8;
            chunk[1] = (q >> 16) as u8;
            chunk[2] = (q >> 8) as u8;
            chunk[3] = q as u8;
        }
        // Unreachable under the public API — `encode_aligned` filters N
        // first. No-op on unexpected N keeps us panic-free.
        _ => {}
    }
}

fn encode_aligned<const N: usize>(
    values: &[f64],
    refv: f64,
    scale: f64,
    max_packed: u64,
) -> Result<Vec<u8>, PackingError> {
    let len = values
        .len()
        .checked_mul(N)
        .ok_or(PackingError::OutputSizeOverflow {
            num_values: values.len(),
            bytes_per_value: N,
        })?;
    let mut out = vec![0u8; len];

    // Surface unsupported widths as errors instead of panicking. The public
    // `encode()` dispatcher only ever calls this with N ∈ {1, 2, 3, 4}.
    if !matches!(N, 1..=4) {
        return Err(PackingError::UnsupportedAlignedWidth(N));
    }

    for (chunk, &v) in out.as_chunks_mut::<N>().0.iter_mut().zip(values) {
        let q = quantise(v, refv, scale, max_packed);
        splat_aligned::<N>(chunk, q);
    }
    Ok(out)
}

/// Parallel aligned encode.  Each output N-byte chunk is computed
/// independently from the corresponding input f64, so rayon's
/// `par_chunks_mut` gives byte-identical output to the sequential
/// path.  NaN check is fused into the packing loop and short-circuits
/// the whole parallel reduction on the first sighting in the current
/// worker's slice.
#[cfg(feature = "threads")]
fn encode_aligned_par<const N: usize>(
    values: &[f64],
    refv: f64,
    scale: f64,
    max_packed: u64,
) -> Result<Vec<u8>, PackingError> {
    use rayon::prelude::*;

    let len = values
        .len()
        .checked_mul(N)
        .ok_or(PackingError::OutputSizeOverflow {
            num_values: values.len(),
            bytes_per_value: N,
        })?;
    let mut out = vec![0u8; len];

    // Work per chunk is ~N bytes + 1 f64 load.  We let rayon pick
    // chunk boundaries via par_chunks_mut; pair output chunks with
    // input values by index.
    out.par_chunks_exact_mut(N)
        .zip(values.par_iter().enumerate())
        .try_for_each(|(chunk, (i, &v))| -> Result<(), PackingError> {
            validate_sample(v, i)?;
            let q = quantise(v, refv, scale, max_packed);
            splat_aligned::<N>(chunk, q);
            Ok(())
        })?;

    Ok(out)
}

/// Parallel generic encode for non-byte-aligned bit widths.
///
/// Splits the work into chunks sized at `lcm(8, bpv) / bpv` values —
/// guaranteeing each chunk starts and ends on a byte boundary, so
/// workers never share output bytes.  Output bytes are byte-identical
/// to the sequential path.
#[cfg(feature = "threads")]
fn encode_generic_par(
    values: &[f64],
    refv: f64,
    scale: f64,
    max_packed: u64,
    bpv: u32,
) -> Result<Vec<u8>, PackingError> {
    use rayon::prelude::*;

    let total_bits =
        (values.len() as u64)
            .checked_mul(bpv as u64)
            .ok_or(PackingError::OutputSizeOverflow {
                num_values: values.len(),
                bytes_per_value: (bpv as usize).div_ceil(8),
            })?;
    let total_bytes =
        usize::try_from(total_bits.div_ceil(8)).map_err(|_| PackingError::OutputSizeOverflow {
            num_values: values.len(),
            bytes_per_value: (bpv as usize).div_ceil(8),
        })?;
    let mut output = vec![0u8; total_bytes];

    // Chunk size in values: lcm(8, bpv) / bpv.
    // lcm(a, b) = a*b / gcd(a, b).
    let bpv_usize = bpv as usize;
    let g = gcd(8, bpv_usize);
    let values_per_chunk = (8 * bpv_usize / g) / bpv_usize;
    let bytes_per_chunk = values_per_chunk * bpv_usize / 8;

    // Pair value chunks with output byte chunks.  The last chunk may
    // be shorter — fall back to sequential packing for it so we
    // don't need a separate tail path.
    let full_chunks = values.len() / values_per_chunk;
    let head_values = &values[..full_chunks * values_per_chunk];
    let head_bytes = &mut output[..full_chunks * bytes_per_chunk];
    head_values
        .par_chunks(values_per_chunk)
        .zip(head_bytes.par_chunks_mut(bytes_per_chunk))
        .try_for_each(|(vchunk, bchunk)| -> Result<(), PackingError> {
            let mut bit_pos: u64 = 0;
            for (local_i, &value) in vchunk.iter().enumerate() {
                // Index is chunk-local — recovering the global index
                // under parallel reduction would add bookkeeping for
                // little benefit.  Callers that opt into `threads > 0`
                // accept the doc'd non-determinism of the reported
                // offender index.
                validate_sample(value, local_i)?;
                let packed = quantise(value, refv, scale, max_packed);
                write_bits(bchunk, bit_pos, packed, bpv);
                bit_pos += bpv as u64;
            }
            Ok(())
        })?;

    // Tail (if any): sequential.
    let tail_values = &values[full_chunks * values_per_chunk..];
    if !tail_values.is_empty() {
        let tail_byte_start = full_chunks * bytes_per_chunk;
        let tail_bytes = &mut output[tail_byte_start..];
        let mut bit_pos: u64 = 0;
        for (i, &value) in tail_values.iter().enumerate() {
            validate_sample(value, full_chunks * values_per_chunk + i)?;
            let packed = quantise(value, refv, scale, max_packed);
            write_bits(tail_bytes, bit_pos, packed, bpv);
            bit_pos += bpv as u64;
        }
    }

    Ok(output)
}

#[cfg(feature = "threads")]
const fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    a
}

fn encode_generic(
    values: &[f64],
    refv: f64,
    scale: f64,
    max_packed: u64,
    bpv: u32,
) -> Result<Vec<u8>, PackingError> {
    let total_bits =
        (values.len() as u64)
            .checked_mul(bpv as u64)
            .ok_or(PackingError::OutputSizeOverflow {
                num_values: values.len(),
                bytes_per_value: (bpv as usize).div_ceil(8),
            })?;
    let total_bytes =
        usize::try_from(total_bits.div_ceil(8)).map_err(|_| PackingError::OutputSizeOverflow {
            num_values: values.len(),
            bytes_per_value: (bpv as usize).div_ceil(8),
        })?;
    let mut output = vec![0u8; total_bytes];

    let mut bit_pos: u64 = 0;
    for &value in values {
        let packed = quantise(value, refv, scale, max_packed);
        write_bits(&mut output, bit_pos, packed, bpv);
        bit_pos += bpv as u64;
    }

    Ok(output)
}

/// Decode packed bytes back to f64 values.
pub fn decode(
    packed: &[u8],
    num_values: usize,
    params: &SimplePackingParams,
) -> Result<Vec<f64>, PackingError> {
    decode_with_threads(packed, num_values, params, 0)
}

/// Thread-aware variant of [`decode`].
///
/// `threads == 0` preserves the pre-0.13.0 sequential path.
/// `threads > 0` uses rayon to unpack in parallel.  Output values are
/// byte-identical to the sequential path (floating-point math is
/// trivially associative here — each value is computed independently
/// from its packed bits).
pub fn decode_with_threads(
    packed: &[u8],
    num_values: usize,
    params: &SimplePackingParams,
    threads: u32,
) -> Result<Vec<f64>, PackingError> {
    decode_in_layout(packed, num_values, params, threads, Layout::BitPacked)
}

/// [`decode_with_threads`], for packed integers laid out as `layout` says.
pub(crate) fn decode_in_layout(
    packed: &[u8],
    num_values: usize,
    params: &SimplePackingParams,
    threads: u32,
    layout: Layout,
) -> Result<Vec<f64>, PackingError> {
    validate_params(params)?;
    let values = unpack(packed, num_values, params, threads, layout)?;
    check_decoded(values, params)
}

/// Refuse decoded values that overflowed float64.
fn check_decoded(values: Vec<f64>, params: &SimplePackingParams) -> Result<Vec<f64>, PackingError> {
    if grid_overflows(params)
        && let Some((index, &value)) = values.iter().enumerate().find(|(_, v)| !v.is_finite())
    {
        return Err(PackingError::NotFinite { index, value });
    }
    Ok(values)
}

/// The values of `num_values` packed integers, for checked params.
fn unpack(
    packed: &[u8],
    num_values: usize,
    params: &SimplePackingParams,
    #[allow(unused_variables)] threads: u32,
    layout: Layout,
) -> Result<Vec<f64>, PackingError> {
    if params.bits_per_value > 64 {
        return Err(PackingError::BitsPerValueTooLarge(params.bits_per_value));
    }
    layout.check_bits(params.bits_per_value)?;

    if params.bits_per_value == 0 {
        let mut values: Vec<f64> = Vec::new();
        try_reserve_f64(&mut values, num_values)?;
        values.resize(num_values, params.reference_value);
        return Ok(values);
    }

    let bpv = params.bits_per_value;
    // u128 arithmetic: a hostile `num_values * bpv` still fits in u128
    // for any `num_values` representable in `usize` (u64), so this
    // cannot overflow unless bpv somehow exceeds u64 — caught by the
    // earlier bits_per_value>64 check.
    let total_bits =
        (num_values as u128)
            .checked_mul(bpv as u128)
            .ok_or(PackingError::BitCountOverflow {
                num_values,
                bits_per_value: bpv,
            })?;
    let total_bytes = match layout {
        Layout::BitPacked => total_bits.div_ceil(8),
        Layout::WholeBytes => (num_values as u128) * u128::from(bpv.div_ceil(8)),
    };
    let required_bytes =
        usize::try_from(total_bytes).map_err(|_| PackingError::OutputSizeOverflow {
            num_values,
            bytes_per_value: bpv.div_ceil(8) as usize,
        })?;
    if packed.len() < required_bytes {
        return Err(PackingError::InsufficientData {
            expected: required_bytes,
            actual: packed.len(),
        });
    }
    let width = layout.value_width(bpv);
    if layout == Layout::WholeBytes {
        check_bits_above_width(&packed[..required_bytes], bpv)?;
    }

    let refv = params.reference_value;
    // value = ref + 2^E * 10^(-D) * packed_int = ref + inv_scale * packed_int
    let inv_scale = unpacking_scale(params);

    #[cfg(feature = "threads")]
    let parallel = threads >= 2 && num_values >= PARALLEL_MIN_VALUES;
    #[cfg(not(feature = "threads"))]
    let parallel = false;

    if parallel {
        #[cfg(feature = "threads")]
        {
            return match width {
                Some(1) => decode_aligned_par::<1>(packed, num_values, refv, inv_scale),
                Some(2) => decode_aligned_par::<2>(packed, num_values, refv, inv_scale),
                Some(3) => decode_aligned_par::<3>(packed, num_values, refv, inv_scale),
                Some(4) => decode_aligned_par::<4>(packed, num_values, refv, inv_scale),
                _ => decode_generic_par(packed, num_values, refv, inv_scale, bpv),
            };
        }
    }

    match width {
        Some(1) => decode_aligned::<1>(packed, num_values, refv, inv_scale),
        Some(2) => decode_aligned::<2>(packed, num_values, refv, inv_scale),
        Some(3) => decode_aligned::<3>(packed, num_values, refv, inv_scale),
        Some(4) => decode_aligned::<4>(packed, num_values, refv, inv_scale),
        _ => decode_generic(packed, num_values, refv, inv_scale, bpv),
    }
}

/// Refuse whole-byte packed integers with a bit set above `bits_per_value`,
/// which is from 1 to 32.
fn check_bits_above_width(packed: &[u8], bits_per_value: u32) -> Result<(), PackingError> {
    let width = bits_per_value.div_ceil(8);
    // Only the first, most significant byte of a value can have such bits.
    let used = bits_per_value - 8 * (width - 1);
    let above = (0xff_u32 << used) as u8;
    match packed
        .chunks_exact(width as usize)
        .position(|value| value[0] & above != 0)
    {
        Some(index) => Err(PackingError::BitsAboveWidth {
            index,
            bits_per_value,
        }),
        None => Ok(()),
    }
}

fn try_reserve_f64(v: &mut Vec<f64>, n: usize) -> Result<(), PackingError> {
    v.try_reserve_exact(n)
        .map_err(|e| PackingError::AllocationFailed {
            bytes: n.saturating_mul(std::mem::size_of::<f64>()),
            reason: e.to_string(),
        })
}

/// Read `N` MSB-first big-endian bytes from `chunk` as a `u64`.
///
/// Shared by the aligned sequential and parallel decode paths. All
/// public callers go through `decode_aligned`, which rejects unsupported
/// widths with `PackingError::UnsupportedAlignedWidth` before this
/// helper runs, so the fall-through arm is unreachable in practice. We
/// return `0` rather than `unreachable!()` so the library stays
/// panic-free under developer misuse.
#[inline]
fn gather_aligned<const N: usize>(chunk: &[u8]) -> u64 {
    match N {
        1 => chunk[0] as u64,
        2 => ((chunk[0] as u64) << 8) | chunk[1] as u64,
        3 => ((chunk[0] as u64) << 16) | ((chunk[1] as u64) << 8) | chunk[2] as u64,
        4 => {
            ((chunk[0] as u64) << 24)
                | ((chunk[1] as u64) << 16)
                | ((chunk[2] as u64) << 8)
                | chunk[3] as u64
        }
        // Unreachable under the public API — `decode_aligned` filters N
        // first. Returning 0 keeps us panic-free on developer misuse.
        _ => 0,
    }
}

fn decode_aligned<const N: usize>(
    packed: &[u8],
    num_values: usize,
    refv: f64,
    inv_scale: f64,
) -> Result<Vec<f64>, PackingError> {
    // Surface unsupported widths as errors instead of panicking. The public
    // `decode()` dispatcher only ever calls this with N ∈ {1, 2, 3, 4}.
    if !matches!(N, 1..=4) {
        return Err(PackingError::UnsupportedAlignedWidth(N));
    }

    let mut values: Vec<f64> = Vec::new();
    try_reserve_f64(&mut values, num_values)?;
    for chunk in packed[..num_values * N].as_chunks::<N>().0 {
        let packed_int = gather_aligned::<N>(chunk);
        values.push(dequantise(packed_int, refv, inv_scale));
    }
    Ok(values)
}

/// Parallel aligned decode — byte-identical to the sequential path.
#[cfg(feature = "threads")]
fn decode_aligned_par<const N: usize>(
    packed: &[u8],
    num_values: usize,
    refv: f64,
    inv_scale: f64,
) -> Result<Vec<f64>, PackingError> {
    use rayon::prelude::*;

    let mut values: Vec<f64> = Vec::new();
    try_reserve_f64(&mut values, num_values)?;
    values.resize(num_values, 0.0);
    values
        .par_iter_mut()
        .zip(packed[..num_values * N].par_chunks_exact(N))
        .for_each(|(out, chunk)| {
            let packed_int = gather_aligned::<N>(chunk);
            *out = dequantise(packed_int, refv, inv_scale);
        });
    Ok(values)
}

/// Parallel generic decode for non-byte-aligned bit widths.  Uses the
/// same byte-aligned chunking trick as `encode_generic_par`: chunks
/// of `lcm(8, bpv) / bpv` values start and end on byte boundaries.
#[cfg(feature = "threads")]
fn decode_generic_par(
    packed: &[u8],
    num_values: usize,
    refv: f64,
    inv_scale: f64,
    bpv: u32,
) -> Result<Vec<f64>, PackingError> {
    use rayon::prelude::*;

    let bpv_usize = bpv as usize;
    let g = gcd(8, bpv_usize);
    let values_per_chunk = (8 * bpv_usize / g) / bpv_usize;
    let bytes_per_chunk = values_per_chunk * bpv_usize / 8;

    let full_chunks = num_values / values_per_chunk;
    let mut values: Vec<f64> = Vec::new();
    try_reserve_f64(&mut values, num_values)?;
    values.resize(num_values, 0.0);

    {
        let head_values_slice = &mut values[..full_chunks * values_per_chunk];
        let head_bytes = &packed[..full_chunks * bytes_per_chunk];

        head_values_slice
            .par_chunks_mut(values_per_chunk)
            .zip(head_bytes.par_chunks(bytes_per_chunk))
            .for_each(|(vchunk, bchunk)| {
                let mut bit_pos: u64 = 0;
                for out in vchunk.iter_mut() {
                    let packed_int = read_bits(bchunk, bit_pos, bpv);
                    *out = dequantise(packed_int, refv, inv_scale);
                    bit_pos += bpv as u64;
                }
            });
    }

    // Tail — sequential.
    let tail_count = num_values - full_chunks * values_per_chunk;
    if tail_count > 0 {
        let tail_byte_start = full_chunks * bytes_per_chunk;
        let tail_bytes = &packed[tail_byte_start..];
        let tail_values = &mut values[full_chunks * values_per_chunk..];
        let mut bit_pos: u64 = 0;
        for out in tail_values.iter_mut() {
            let packed_int = read_bits(tail_bytes, bit_pos, bpv);
            *out = dequantise(packed_int, refv, inv_scale);
            bit_pos += bpv as u64;
        }
    }

    Ok(values)
}

fn decode_generic(
    packed: &[u8],
    num_values: usize,
    refv: f64,
    inv_scale: f64,
    bpv: u32,
) -> Result<Vec<f64>, PackingError> {
    let mut values: Vec<f64> = Vec::new();
    try_reserve_f64(&mut values, num_values)?;
    let mut bit_pos: u64 = 0;

    for _ in 0..num_values {
        let packed_int = read_bits(packed, bit_pos, bpv);
        values.push(dequantise(packed_int, refv, inv_scale));
        bit_pos += bpv as u64;
    }
    Ok(values)
}

/// Decode a range of packed values starting at an arbitrary bit offset.
///
/// `packed` is a byte slice containing the packed bits.
/// `bit_offset` is the starting bit position within `packed`.
/// `num_values` is how many values to unpack.
pub fn decode_range(
    packed: &[u8],
    bit_offset: usize,
    num_values: usize,
    params: &SimplePackingParams,
) -> Result<Vec<f64>, PackingError> {
    validate_params(params)?;
    let values = unpack_range(packed, bit_offset, num_values, params)?;
    check_decoded(values, params)
}

/// [`unpack`], from `bit_offset` onwards.
fn unpack_range(
    packed: &[u8],
    bit_offset: usize,
    num_values: usize,
    params: &SimplePackingParams,
) -> Result<Vec<f64>, PackingError> {
    if params.bits_per_value > 64 {
        return Err(PackingError::BitsPerValueTooLarge(params.bits_per_value));
    }

    if params.bits_per_value == 0 {
        let mut values: Vec<f64> = Vec::new();
        try_reserve_f64(&mut values, num_values)?;
        values.resize(num_values, params.reference_value);
        return Ok(values);
    }

    let bpv = params.bits_per_value;

    let end_bit = (bit_offset as u128)
        .checked_add((num_values as u128).checked_mul(bpv as u128).ok_or(
            PackingError::BitCountOverflow {
                num_values,
                bits_per_value: bpv,
            },
        )?)
        .ok_or(PackingError::BitCountOverflow {
            num_values,
            bits_per_value: bpv,
        })?;
    let required_bytes =
        usize::try_from(end_bit.div_ceil(8)).map_err(|_| PackingError::OutputSizeOverflow {
            num_values,
            bytes_per_value: bpv.div_ceil(8) as usize,
        })?;
    if packed.len() < required_bytes {
        return Err(PackingError::InsufficientData {
            expected: required_bytes,
            actual: packed.len(),
        });
    }

    let inv_scale = unpacking_scale(params);

    let mut values: Vec<f64> = Vec::new();
    try_reserve_f64(&mut values, num_values)?;
    let mut bit_pos = bit_offset as u64;

    for _ in 0..num_values {
        let packed_int = read_bits(packed, bit_pos, bpv);
        values.push(dequantise(packed_int, params.reference_value, inv_scale));
        bit_pos += bpv as u64;
    }

    Ok(values)
}

/// The byte holding the bit at `bit_offset`.
///
/// Bit positions are kept in `u64`: on a 32-bit target they do not fit
/// `usize` past 512 MiB of packed data, although the byte index does.
#[inline]
fn byte_of(bit_offset: u64) -> usize {
    // Every caller has checked that its buffer holds the bits, so the
    // conversion cannot fail; a position that did not fit would index out of
    // bounds, never wrap round to another byte.
    usize::try_from(bit_offset / 8).unwrap_or(usize::MAX)
}

/// Write `nbits` bits of `value` at `bit_offset` in `buf`, MSB-first.
fn write_bits(buf: &mut [u8], bit_offset: u64, value: u64, nbits: u32) {
    if nbits == 0 {
        return;
    }

    if bit_offset.is_multiple_of(8) {
        let idx = byte_of(bit_offset);
        match nbits {
            8 => {
                buf[idx] = value as u8;
                return;
            }
            16 => {
                buf[idx] = (value >> 8) as u8;
                buf[idx + 1] = value as u8;
                return;
            }
            24 => {
                buf[idx] = (value >> 16) as u8;
                buf[idx + 1] = (value >> 8) as u8;
                buf[idx + 2] = value as u8;
                return;
            }
            32 => {
                buf[idx] = (value >> 24) as u8;
                buf[idx + 1] = (value >> 16) as u8;
                buf[idx + 2] = (value >> 8) as u8;
                buf[idx + 3] = value as u8;
                return;
            }
            _ => {}
        }
    }

    let mut remaining = nbits;
    let mut byte = byte_of(bit_offset);
    let used = (bit_offset % 8) as u32;
    let mut val = value;

    let first_avail = 8 - used;
    if remaining <= first_avail {
        // Entire value fits in one byte
        let shift = first_avail - remaining;
        let mask = ((1u64 << remaining) - 1) as u8;
        buf[byte] |= (val as u8 & mask) << shift;
        return;
    }

    // Write partial first byte
    if used != 0 {
        let top_bits = (val >> (remaining - first_avail)) as u8;
        let mask = (1u8 << first_avail) - 1;
        buf[byte] |= top_bits & mask;
        remaining -= first_avail;
        byte += 1;
        val &= (1u64 << remaining) - 1;
    }

    // Write full bytes
    while remaining >= 8 {
        remaining -= 8;
        buf[byte] = (val >> remaining) as u8;
        byte += 1;
        if remaining > 0 {
            val &= (1u64 << remaining) - 1;
        }
    }

    // Write partial last byte
    if remaining > 0 {
        let shift = 8 - remaining;
        buf[byte] |= (val as u8) << shift;
    }
}

/// Read `nbits` bits at `bit_offset` from `buf`, MSB-first.
fn read_bits(buf: &[u8], bit_offset: u64, nbits: u32) -> u64 {
    if nbits == 0 {
        return 0;
    }
    let mut remaining = nbits;
    let mut byte = byte_of(bit_offset);
    let used = (bit_offset % 8) as u32;
    let mut value: u64 = 0;

    // Bits available in the first byte
    let first_avail = 8 - used;
    if remaining <= first_avail {
        // Entire value in one byte
        let shift = first_avail - remaining;
        let mask = (1u64 << remaining) - 1;
        return ((buf[byte] >> shift) as u64) & mask;
    }

    // Read partial first byte
    if used != 0 {
        let mask = (1u8 << first_avail) - 1;
        value = (buf[byte] & mask) as u64;
        remaining -= first_avail;
        byte += 1;
    }

    // Read full bytes
    while remaining >= 8 {
        value = (value << 8) | buf[byte] as u64;
        remaining -= 8;
        byte += 1;
    }

    // Read partial last byte
    if remaining > 0 {
        let shift = 8 - remaining;
        value = (value << remaining) | ((buf[byte] >> shift) as u64);
    }

    value
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── Threading determinism ─────────────────────────────────────────
    //
    // The invariants tested here are the foundation of the
    // multi-threaded pipeline: for simple_packing the output must be
    // byte-identical across all thread counts (it is a transparent
    // codec — no internal block reordering).  This is stronger than
    // the blosc2/zstd contract which only guarantees round-trip
    // identity.

    #[cfg(feature = "threads")]
    #[test]
    fn threads_byte_identical_aligned_widths() {
        let values: Vec<f64> = (0..100_000).map(|i| 200.0 + i as f64 * 0.001).collect();
        for bpv in [8u32, 16, 24, 32] {
            let params = compute_params(&values, bpv, 0).unwrap();
            let seq = encode_with_threads(&values, &params, 0).unwrap();
            for t in [1u32, 2, 4, 8] {
                let par = encode_with_threads(&values, &params, t).unwrap();
                assert_eq!(seq, par, "encode threads={t} bpv={bpv} mismatch");
                let rt = decode_with_threads(&par, values.len(), &params, t).unwrap();
                let rt_seq = decode_with_threads(&seq, values.len(), &params, 0).unwrap();
                assert_eq!(rt, rt_seq, "decode threads={t} bpv={bpv} mismatch");
            }
        }
    }

    #[cfg(feature = "threads")]
    #[test]
    fn threads_byte_identical_generic_widths() {
        // Non-byte-aligned widths exercise the chunked-lcm parallel path.
        let values: Vec<f64> = (0..100_000).map(|i| 1.0 + i as f64 * 0.001).collect();
        for bpv in [12u32, 20, 7, 13] {
            let params = compute_params(&values, bpv, 0).unwrap();
            let seq = encode_with_threads(&values, &params, 0).unwrap();
            for t in [1u32, 2, 4, 8] {
                let par = encode_with_threads(&values, &params, t).unwrap();
                assert_eq!(seq, par, "encode threads={t} bpv={bpv} mismatch");
                let rt = decode_with_threads(&par, values.len(), &params, t).unwrap();
                let rt_seq = decode_with_threads(&seq, values.len(), &params, 0).unwrap();
                assert_eq!(rt, rt_seq, "decode threads={t} bpv={bpv} mismatch");
            }
        }
    }

    #[cfg(feature = "threads")]
    #[test]
    fn threads_below_threshold_uses_sequential_path() {
        // Below PARALLEL_MIN_VALUES the threaded API should still
        // produce byte-identical output (it falls back to sequential).
        let values: Vec<f64> = (0..100).map(|i| i as f64).collect();
        let params = compute_params(&values, 16, 0).unwrap();
        let seq = encode(&values, &params).unwrap();
        let par = encode_with_threads(&values, &params, 8).unwrap();
        assert_eq!(seq, par);
    }

    #[cfg(feature = "threads")]
    #[test]
    fn threads_compute_params_matches_sequential_on_clean_input() {
        // Without NaN, the min/max reduction produces identical params.
        let values: Vec<f64> = (0..100_000)
            .map(|i| (i as f64).sin() * 50.0 + 100.0)
            .collect();
        let seq = compute_params(&values, 16, 0).unwrap();
        let par = compute_params_with_threads(&values, 16, 0, 8).unwrap();
        assert_eq!(seq.reference_value.to_bits(), par.reference_value.to_bits());
        assert_eq!(seq.binary_scale_factor, par.binary_scale_factor);
        assert_eq!(seq.bits_per_value, par.bits_per_value);
    }

    #[test]
    fn test_constant_field() {
        let values = vec![42.0; 100];
        let params = SimplePackingParams {
            reference_value: 42.0,
            binary_scale_factor: 0,
            decimal_scale_factor: 0,
            bits_per_value: 0,
        };
        let encoded = encode(&values, &params).unwrap();
        assert!(encoded.is_empty());
        let decoded = decode(&encoded, 100, &params).unwrap();
        assert_eq!(decoded.len(), 100);
        for v in decoded {
            assert!((v - 42.0).abs() < 1e-10);
        }
    }

    #[test]
    fn test_nan_rejection_in_compute_params() {
        let values = vec![1.0, f64::NAN, 3.0];
        assert!(matches!(
            compute_params(&values, 16, 0),
            Err(PackingError::NanValue(1))
        ));
    }

    #[test]
    fn test_nan_rejection_in_encode() {
        let values = vec![1.0, f64::NAN, 3.0];
        let params = SimplePackingParams {
            reference_value: 0.0,
            binary_scale_factor: 0,
            decimal_scale_factor: 0,
            bits_per_value: 16,
        };
        assert!(matches!(
            encode(&values, &params),
            Err(PackingError::NanValue(1))
        ));
    }

    #[test]
    fn test_positive_infinity_rejected_in_compute_params() {
        let values = vec![1.0, f64::INFINITY, 3.0];
        assert!(matches!(
            compute_params(&values, 16, 0),
            Err(PackingError::InfiniteValue(1))
        ));
    }

    #[test]
    fn test_negative_infinity_rejected_in_compute_params() {
        let values = vec![f64::NEG_INFINITY, 1.0, 2.0];
        assert!(matches!(
            compute_params(&values, 16, 0),
            Err(PackingError::InfiniteValue(0))
        ));
    }

    #[test]
    fn test_infinity_rejected_in_encode() {
        let values = vec![1.0, 2.0, f64::INFINITY];
        let params = SimplePackingParams {
            reference_value: 0.0,
            binary_scale_factor: 0,
            decimal_scale_factor: 0,
            bits_per_value: 16,
        };
        assert!(matches!(
            encode(&values, &params),
            Err(PackingError::InfiniteValue(2))
        ));
    }

    #[test]
    fn test_round_trip_16bit() {
        let values: Vec<f64> = (0..100).map(|i| 230.0 + i as f64 * 0.5).collect();
        let params = compute_params(&values, 16, 0).unwrap();
        let encoded = encode(&values, &params).unwrap();
        let decoded = decode(&encoded, values.len(), &params).unwrap();
        for (orig, dec) in values.iter().zip(decoded.iter()) {
            assert!((orig - dec).abs() < 0.01, "orig={orig}, dec={dec}");
        }
    }

    #[test]
    fn test_round_trip_12bit() {
        let values: Vec<f64> = (0..10).map(|i| i as f64).collect();
        let params = compute_params(&values, 12, 0).unwrap();
        let encoded = encode(&values, &params).unwrap();
        // 10 values * 12 bits = 120 bits = 15 bytes
        assert_eq!(encoded.len(), 15);
        let decoded = decode(&encoded, values.len(), &params).unwrap();
        for (orig, dec) in values.iter().zip(decoded.iter()) {
            assert!((orig - dec).abs() < 0.01, "orig={orig}, dec={dec}");
        }
    }

    #[test]
    fn test_round_trip_1bit() {
        let values = vec![0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0];
        let params = SimplePackingParams {
            reference_value: 0.0,
            binary_scale_factor: 0,
            decimal_scale_factor: 0,
            bits_per_value: 1,
        };
        let encoded = encode(&values, &params).unwrap();
        // 9 bits = 2 bytes
        assert_eq!(encoded.len(), 2);
        let decoded = decode(&encoded, values.len(), &params).unwrap();
        for (orig, dec) in values.iter().zip(decoded.iter()) {
            assert!((orig - dec).abs() < 1e-10);
        }
    }

    #[test]
    fn test_bits_per_value_too_large() {
        let values = vec![1.0];
        let params = SimplePackingParams {
            reference_value: 0.0,
            binary_scale_factor: 0,
            decimal_scale_factor: 0,
            bits_per_value: 65,
        };
        assert!(encode(&values, &params).is_err());
    }

    // ── Coverage: edge cases ─────────────────────────────────────────

    #[test]
    fn test_compute_params_nan_detection() {
        let values = vec![1.0, f64::NAN, 3.0];
        let result = compute_params(&values, 16, 0);
        assert!(result.is_err());
        match result.unwrap_err() {
            PackingError::NanValue(idx) => assert_eq!(idx, 1),
            other => panic!("expected NanValue, got {other:?}"),
        }
    }

    #[test]
    fn test_compute_params_nan_at_start() {
        let values = vec![f64::NAN, 1.0, 2.0];
        match compute_params(&values, 16, 0).unwrap_err() {
            PackingError::NanValue(idx) => assert_eq!(idx, 0),
            other => panic!("expected NanValue(0), got {other:?}"),
        }
    }

    #[test]
    fn test_compute_params_empty_array() {
        let params = compute_params(&[], 8, 0).unwrap();
        assert_eq!(params.reference_value, 0.0);
        assert_eq!(params.binary_scale_factor, 0);
    }

    #[test]
    fn test_compute_params_zero_bits() {
        let params = compute_params(&[1.5, 2.5], 0, 0).unwrap();
        assert_eq!(params.bits_per_value, 0);
        assert_eq!(params.reference_value, 1.5);
    }

    #[test]
    fn test_compute_params_bpv_too_large() {
        match compute_params(&[1.0], 65, 0).unwrap_err() {
            PackingError::BitsPerValueTooLarge(bpv) => assert_eq!(bpv, 65),
            other => panic!("expected BitsPerValueTooLarge, got {other:?}"),
        }
    }

    #[test]
    fn test_compute_params_constant_field() {
        // All values identical → range = 0
        let params = compute_params(&[42.0; 100], 16, 0).unwrap();
        assert_eq!(params.binary_scale_factor, 0);
        assert!((params.reference_value - 42.0).abs() < 1e-10);
    }

    #[test]
    fn test_compute_params_64_bit() {
        // bits_per_value = 64 → uses u64::MAX branch
        let params = compute_params(&[0.0, 1e18], 64, 0).unwrap();
        assert_eq!(params.bits_per_value, 64);
    }

    #[test]
    fn test_encode_zero_bits() {
        let params = SimplePackingParams {
            reference_value: 5.0,
            binary_scale_factor: 0,
            decimal_scale_factor: 0,
            bits_per_value: 0,
        };
        let encoded = encode(&[5.0, 5.0, 5.0], &params).unwrap();
        assert!(encoded.is_empty());
    }

    #[test]
    fn test_decode_zero_bits() {
        let params = SimplePackingParams {
            reference_value: 7.5,
            binary_scale_factor: 0,
            decimal_scale_factor: 0,
            bits_per_value: 0,
        };
        let decoded = decode(&[], 5, &params).unwrap();
        assert_eq!(decoded.len(), 5);
        for v in &decoded {
            assert!((v - 7.5).abs() < 1e-10);
        }
    }

    #[test]
    fn test_decode_insufficient_data() {
        let params = SimplePackingParams {
            reference_value: 0.0,
            binary_scale_factor: 0,
            decimal_scale_factor: 0,
            bits_per_value: 8,
        };
        // Need 100 bytes for 100 values at 8 bpv, provide only 10
        match decode(&[0u8; 10], 100, &params).unwrap_err() {
            PackingError::InsufficientData { expected, actual } => {
                assert_eq!(expected, 100);
                assert_eq!(actual, 10);
            }
            other => panic!("expected InsufficientData, got {other:?}"),
        }
    }

    #[test]
    fn test_decode_range_zero_bits() {
        let params = SimplePackingParams {
            reference_value: 3.125,
            binary_scale_factor: 0,
            decimal_scale_factor: 0,
            bits_per_value: 0,
        };
        // decode_range(packed, bit_offset, num_values, params)
        let decoded = decode_range(&[], 0, 3, &params).unwrap();
        assert_eq!(decoded.len(), 3);
        for v in &decoded {
            assert!((v - 3.125).abs() < 1e-10);
        }
    }

    #[test]
    fn test_decode_range_insufficient_data() {
        let params = SimplePackingParams {
            reference_value: 0.0,
            binary_scale_factor: 0,
            decimal_scale_factor: 0,
            bits_per_value: 16,
        };
        // decode_range(packed, bit_offset, num_values, params)
        // bit_offset=80, num_values=3, bpv=16 → need (80+48)/8 = 16 bytes, provide 8
        match decode_range(&[0u8; 8], 80, 3, &params).unwrap_err() {
            PackingError::InsufficientData { .. } => {}
            other => panic!("expected InsufficientData, got {other:?}"),
        }
    }

    #[test]
    fn test_encode_bpv_too_large() {
        let params = SimplePackingParams {
            reference_value: 0.0,
            binary_scale_factor: 0,
            decimal_scale_factor: 0,
            bits_per_value: 65,
        };
        assert!(encode(&[1.0], &params).is_err());
    }

    // ── Standalone-API safety-net tests for `validate_params` ──
    //
    // These pin the behaviour of `encode_with_threads`'s `validate_params`
    // check for hand-crafted / mutated `SimplePackingParams` that would
    // otherwise produce silently-wrong output.

    #[test]
    fn test_encode_rejects_nan_reference_value() {
        // FM1: non-finite `reference_value` silently produces
        // Inf/NaN-everywhere on decode.  The safety net catches it up
        // front with a clear error.
        let params = SimplePackingParams {
            reference_value: f64::NAN,
            binary_scale_factor: 0,
            decimal_scale_factor: 0,
            bits_per_value: 16,
        };
        let err = encode(&[1.0, 2.0], &params).unwrap_err();
        match err {
            PackingError::InvalidParams { field, reason } => {
                assert_eq!(field, "reference_value");
                assert!(reason.contains("finite"), "reason: {reason}");
            }
            other => panic!("expected InvalidParams, got {other:?}"),
        }
    }

    #[test]
    fn test_encode_rejects_positive_inf_reference_value() {
        let params = SimplePackingParams {
            reference_value: f64::INFINITY,
            binary_scale_factor: 0,
            decimal_scale_factor: 0,
            bits_per_value: 16,
        };
        assert!(matches!(
            encode(&[1.0], &params),
            Err(PackingError::InvalidParams {
                field: "reference_value",
                ..
            })
        ));
    }

    #[test]
    fn test_encode_rejects_negative_inf_reference_value() {
        let params = SimplePackingParams {
            reference_value: f64::NEG_INFINITY,
            binary_scale_factor: 0,
            decimal_scale_factor: 0,
            bits_per_value: 16,
        };
        assert!(matches!(
            encode(&[1.0], &params),
            Err(PackingError::InvalidParams {
                field: "reference_value",
                ..
            })
        ));
    }

    #[test]
    fn test_encode_rejects_binary_scale_factor_above_threshold() {
        // FM2: huge `binary_scale_factor` (the i32::MAX-saturation
        // fingerprint from feeding Inf through compute_params).
        // The safety net fires for `|bsf| > 1023`.
        let params = SimplePackingParams {
            reference_value: 0.0,
            binary_scale_factor: 1024,
            decimal_scale_factor: 0,
            bits_per_value: 16,
        };
        let err = encode(&[1.0, 2.0], &params).unwrap_err();
        match err {
            PackingError::InvalidParams { field, reason } => {
                assert_eq!(field, "binary_scale_factor");
                assert!(reason.contains("1024"), "reason: {reason}");
                assert!(reason.contains("1023"), "reason: {reason}");
            }
            other => panic!("expected InvalidParams, got {other:?}"),
        }
    }

    #[test]
    fn test_encode_rejects_binary_scale_factor_below_negative_threshold() {
        let params = SimplePackingParams {
            reference_value: 0.0,
            binary_scale_factor: -1024,
            decimal_scale_factor: 0,
            bits_per_value: 16,
        };
        assert!(matches!(
            encode(&[1.0], &params),
            Err(PackingError::InvalidParams {
                field: "binary_scale_factor",
                ..
            })
        ));
    }

    #[test]
    fn test_encode_rejects_i32_max_binary_scale_factor() {
        // The specific signature of the §3.1 silent-Inf-corruption
        // bug: `binary_scale_factor = i32::MAX`.
        let params = SimplePackingParams {
            reference_value: 1.0,
            binary_scale_factor: i32::MAX,
            decimal_scale_factor: 0,
            bits_per_value: 16,
        };
        assert!(matches!(
            encode(&[1.0], &params),
            Err(PackingError::InvalidParams {
                field: "binary_scale_factor",
                ..
            })
        ));
    }

    #[test]
    fn test_encode_rejects_i32_min_binary_scale_factor() {
        // Regression: `i32::MIN.abs()` overflows (panics in debug,
        // returns `i32::MIN` in release).  `unsigned_abs` handles it.
        // Either way: `i32::MIN` is massively out of the reasonable
        // range, so rejection is the right answer.
        let params = SimplePackingParams {
            reference_value: 1.0,
            binary_scale_factor: i32::MIN,
            decimal_scale_factor: 0,
            bits_per_value: 16,
        };
        assert!(matches!(
            encode(&[1.0], &params),
            Err(PackingError::InvalidParams {
                field: "binary_scale_factor",
                ..
            })
        ));
    }

    #[test]
    fn test_safety_net_catches_compute_params_extreme_range() {
        // All values are finite, but `max - min` overflows float64: there is
        // no binary scale factor to compute.
        let values = [f64::MIN, f64::MAX];
        assert!(matches!(
            compute_params(&values, 16, 0),
            Err(PackingError::UnpackableRange { .. })
        ));
    }

    #[test]
    fn test_encode_accepts_binary_scale_factor_at_threshold() {
        // Threshold is inclusive: `|bsf| == 1023` passes, `|bsf| == 1024` fails.
        let params_ok = SimplePackingParams {
            reference_value: 0.0,
            binary_scale_factor: 1023,
            decimal_scale_factor: 0,
            bits_per_value: 16,
        };
        // May not produce meaningful bits with this scale, but must not error.
        assert!(encode(&[1.0, 2.0], &params_ok).is_ok());

        let params_fail = SimplePackingParams {
            binary_scale_factor: 1024,
            ..params_ok
        };
        assert!(encode(&[1.0, 2.0], &params_fail).is_err());
    }

    #[test]
    fn test_encode_accepts_realistic_binary_scale_factor() {
        // Weather data lives in [-60, 30]; pinning this to catch future
        // tightening of the threshold below real-world needs.
        for bsf in [-60, -30, -1, 0, 1, 30, 60] {
            let params = SimplePackingParams {
                reference_value: 273.15,
                binary_scale_factor: bsf,
                decimal_scale_factor: 0,
                bits_per_value: 16,
            };
            assert!(
                encode(&[273.15, 283.15, 293.15], &params).is_ok(),
                "realistic bsf {bsf} must be accepted"
            );
        }
    }

    #[test]
    fn test_encode_bits_per_value_zero_still_valid() {
        // Regression: `bits_per_value = 0` is a legitimate constant-field
        // encoding (decoder reconstructs from `reference_value` alone).
        // The safety net must NOT reject this.
        let params = SimplePackingParams {
            reference_value: 42.0,
            binary_scale_factor: 0,
            decimal_scale_factor: 0,
            bits_per_value: 0,
        };
        let encoded = encode(&[42.0; 100], &params).unwrap();
        assert!(encoded.is_empty(), "constant field → zero packed bytes");
    }

    #[test]
    fn test_max_reasonable_binary_scale_constant_is_exposed() {
        // `MAX_REASONABLE_BINARY_SCALE` is public so downstream callers
        // can align their own validations.  This just pins the value
        // so a future change is a conscious decision.
        assert_eq!(MAX_REASONABLE_BINARY_SCALE, 1023);
    }

    #[test]
    fn test_decode_bpv_too_large() {
        let params = SimplePackingParams {
            reference_value: 0.0,
            binary_scale_factor: 0,
            decimal_scale_factor: 0,
            bits_per_value: 65,
        };
        assert!(decode(&[0u8; 16], 1, &params).is_err());
    }

    #[test]
    fn test_decode_range_bpv_too_large() {
        let params = SimplePackingParams {
            reference_value: 0.0,
            binary_scale_factor: 0,
            decimal_scale_factor: 0,
            bits_per_value: 65,
        };
        assert!(decode_range(&[0u8; 16], 0, 1, &params).is_err());
    }

    #[test]
    fn test_write_read_bits_zero() {
        // write_bits and read_bits with 0 bits should be no-ops
        let mut buf = vec![0u8; 4];
        write_bits(&mut buf, 0, 0, 0);
        assert_eq!(read_bits(&buf, 0, 0), 0);
    }

    /// Direct invocation of `encode_aligned` with an unsupported const-generic
    /// width must return `PackingError::UnsupportedAlignedWidth` rather than
    /// panic. The public `encode()` dispatcher never picks such widths, but
    /// this test pins the private contract in case of a future refactor.
    #[test]
    fn encode_aligned_rejects_unsupported_width() {
        let values = vec![1.0f64, 2.0, 3.0];
        let result = encode_aligned::<5>(&values, 0.0, 1.0, u64::MAX);
        assert!(matches!(
            result,
            Err(PackingError::UnsupportedAlignedWidth(5))
        ));
    }

    #[test]
    fn decode_aligned_rejects_unsupported_width() {
        let packed = vec![0u8; 16];
        let result = decode_aligned::<6>(&packed, 3, 0.0, 1.0);
        assert!(matches!(
            result,
            Err(PackingError::UnsupportedAlignedWidth(6))
        ));
    }

    // ── Coverage closers for bpv edge cases ─────────────────────────────

    #[test]
    fn encode_decode_bpv_64() {
        // bpv=64 takes the u64::MAX branch for max_packed and goes through encode_generic.
        let values = vec![0.0f64, 1e-9, 1e9];
        let params = SimplePackingParams {
            reference_value: 0.0,
            binary_scale_factor: 0,
            decimal_scale_factor: 0,
            bits_per_value: 64,
        };
        let encoded = encode(&values, &params).unwrap();
        assert_eq!(encoded.len(), values.len() * 8);
        let decoded = decode(&encoded, values.len(), &params).unwrap();
        assert_eq!(decoded.len(), values.len());
    }

    #[test]
    fn encode_decode_bpv_7() {
        // Odd bpv (not aligned to 8/16/24/32) goes through encode_generic
        // and write_bits' multi-byte straddling path.
        let values: Vec<f64> = (0..20).map(|i| i as f64).collect();
        let params = compute_params(&values, 7, 0).unwrap();
        let encoded = encode(&values, &params).unwrap();
        let decoded = decode(&encoded, values.len(), &params).unwrap();
        assert_eq!(decoded.len(), 20);
        for (a, b) in values.iter().zip(decoded.iter()) {
            assert!((a - b).abs() < 1.0, "loss out of range: {a} vs {b}");
        }
    }

    #[test]
    fn encode_decode_bpv_9() {
        // Another non-aligned bpv — crosses byte boundaries.
        let values: Vec<f64> = (0..50).map(|i| 100.0 + i as f64).collect();
        let params = compute_params(&values, 9, 0).unwrap();
        let encoded = encode(&values, &params).unwrap();
        let decoded = decode(&encoded, values.len(), &params).unwrap();
        for (a, b) in values.iter().zip(decoded.iter()) {
            assert!((a - b).abs() < 1.0);
        }
    }

    #[test]
    fn decode_range_generic_bpv() {
        // Exercise the generic (non-aligned) decode_range path.
        let values: Vec<f64> = (0..100).map(|i| i as f64).collect();
        let params = compute_params(&values, 7, 0).unwrap();
        let encoded = encode(&values, &params).unwrap();
        // Decode a sub-range from the middle.
        let range = decode_range(&encoded, 7 * 10, 20, &params).unwrap();
        assert_eq!(range.len(), 20);
        for (i, v) in range.iter().enumerate() {
            assert!((v - (i + 10) as f64).abs() < 1.0);
        }
    }

    #[test]
    fn decode_range_aligned_bpv_8() {
        // Aligned bpv triggers the read_bits fast path for 8-bit reads.
        let values: Vec<f64> = (0..100).map(|i| i as f64 * 0.5).collect();
        let params = compute_params(&values, 8, 0).unwrap();
        let encoded = encode(&values, &params).unwrap();
        let range = decode_range(&encoded, 8 * 5, 10, &params).unwrap();
        assert_eq!(range.len(), 10);
    }

    #[test]
    fn decode_range_aligned_bpv_16() {
        let values: Vec<f64> = (0..100).map(|i| 200.0 + i as f64).collect();
        let params = compute_params(&values, 16, 0).unwrap();
        let encoded = encode(&values, &params).unwrap();
        let range = decode_range(&encoded, 16 * 20, 30, &params).unwrap();
        assert_eq!(range.len(), 30);
    }

    #[test]
    fn decode_range_aligned_bpv_24() {
        let values: Vec<f64> = (0..200).map(|i| 1e5 + i as f64).collect();
        let params = compute_params(&values, 24, 0).unwrap();
        let encoded = encode(&values, &params).unwrap();
        let range = decode_range(&encoded, 24 * 50, 50, &params).unwrap();
        assert_eq!(range.len(), 50);
    }

    #[test]
    fn decode_range_aligned_bpv_32() {
        let values: Vec<f64> = (0..300).map(|i| i as f64 * 0.25).collect();
        let params = compute_params(&values, 32, 0).unwrap();
        let encoded = encode(&values, &params).unwrap();
        let range = decode_range(&encoded, 32 * 100, 50, &params).unwrap();
        assert_eq!(range.len(), 50);
    }

    #[test]
    fn encode_value_clamped_above_max() {
        // A value far above the range should saturate to max_packed, not panic.
        let values = vec![0.0f64, 1e9, -1e9];
        let params = SimplePackingParams {
            reference_value: 0.0,
            binary_scale_factor: 0,
            decimal_scale_factor: 0,
            bits_per_value: 8, // tiny range
        };
        let encoded = encode(&values, &params).unwrap();
        let decoded = decode(&encoded, values.len(), &params).unwrap();
        // Positive overshoot clamps to u8::MAX, negative clamps to 0.
        assert_eq!(decoded[1], 255.0);
        assert_eq!(decoded[2], 0.0);
    }

    #[test]
    fn write_bits_zero_nbits_is_noop() {
        let mut buf = vec![0xFFu8; 4];
        write_bits(&mut buf, 0, 0x12345678, 0);
        assert_eq!(buf, vec![0xFF; 4]);
    }

    #[test]
    fn read_bits_crosses_byte_boundary() {
        // Write a value that spans two bytes at an unaligned position.
        let mut buf = vec![0u8; 4];
        write_bits(&mut buf, 3, 0b11111, 5); // 5 bits at bit offset 3
        let val = read_bits(&buf, 3, 5);
        assert_eq!(val, 0b11111);
    }

    #[test]
    fn read_bits_spans_three_bytes() {
        // A value wider than 8 bits at a non-aligned offset spans 3 bytes.
        let mut buf = vec![0u8; 8];
        write_bits(&mut buf, 5, 0b1111_0000_1111, 12);
        let val = read_bits(&buf, 5, 12);
        assert_eq!(val, 0b1111_0000_1111);
    }

    // ── Preallocation / overflow hardening ────────────────────────────────
    //
    // Regression tests for the descriptor-driven allocation / arithmetic
    // guards.  Before the fix, a malformed descriptor whose `num_values`
    // was close to `usize::MAX` could abort the decode process via
    // `Vec::with_capacity` / `vec![_; N]` or via panicking / wrapping
    // arithmetic on `num_values * bits_per_value`.  After the fix each
    // path surfaces a typed `PackingError` instead.

    #[test]
    fn try_reserve_f64_rejects_pathological_capacity() {
        let mut v: Vec<f64> = Vec::new();
        let err = try_reserve_f64(&mut v, usize::MAX)
            .expect_err("try_reserve of usize::MAX f64s must fail the capacity check");
        match err {
            PackingError::AllocationFailed { .. } => {}
            other => panic!("expected AllocationFailed, got {other:?}"),
        }
    }

    #[test]
    fn decode_rejects_bit_count_overflow() {
        // num_values * bits_per_value would overflow u128 only for
        // values beyond usize's range; instead exercise the subsequent
        // `usize::try_from` by picking a num_values where
        // `num_values * bpv / 8` exceeds `usize::MAX`.  A bpv of 64 and
        // num_values close to usize::MAX does the job: the u128 product
        // does not overflow but the byte-count conversion to usize does.
        let params = SimplePackingParams {
            reference_value: 0.0,
            binary_scale_factor: 0,
            decimal_scale_factor: 0,
            bits_per_value: 64,
        };
        let err = decode(&[], usize::MAX, &params)
            .expect_err("pathological num_values must surface as an error");
        match err {
            PackingError::OutputSizeOverflow { .. } | PackingError::BitCountOverflow { .. } => {}
            other => panic!("expected OutputSizeOverflow or BitCountOverflow, got {other:?}"),
        }
    }

    #[test]
    fn decode_bpv_zero_rejects_pathological_num_values() {
        // The bpv==0 fast path is a different reservation code path.
        let params = SimplePackingParams {
            reference_value: 0.0,
            binary_scale_factor: 0,
            decimal_scale_factor: 0,
            bits_per_value: 0,
        };
        let err = decode(&[], usize::MAX, &params)
            .expect_err("bpv=0 with usize::MAX num_values must surface as an error");
        match err {
            PackingError::AllocationFailed { .. } => {}
            other => panic!("expected AllocationFailed, got {other:?}"),
        }
    }

    #[test]
    fn decode_range_rejects_pathological_num_values() {
        let params = SimplePackingParams {
            reference_value: 0.0,
            binary_scale_factor: 0,
            decimal_scale_factor: 0,
            bits_per_value: 64,
        };
        let err = decode_range(&[], 0, usize::MAX, &params)
            .expect_err("pathological num_values must surface as an error");
        match err {
            PackingError::OutputSizeOverflow { .. } | PackingError::BitCountOverflow { .. } => {}
            other => panic!("expected OutputSizeOverflow or BitCountOverflow, got {other:?}"),
        }
    }

    #[test]
    fn decode_range_bpv_zero_rejects_pathological_num_values() {
        let params = SimplePackingParams {
            reference_value: 0.0,
            binary_scale_factor: 0,
            decimal_scale_factor: 0,
            bits_per_value: 0,
        };
        let err = decode_range(&[], 0, usize::MAX, &params)
            .expect_err("bpv=0 with usize::MAX num_values must surface as an error");
        match err {
            PackingError::AllocationFailed { .. } => {}
            other => panic!("expected AllocationFailed, got {other:?}"),
        }
    }

    // ── Coverage closers: write_bits aligned fast-paths ────────────────
    //
    // `write_bits` carries byte-aligned fast paths for nbits ∈
    // {8, 16, 24, 32} when `bit_offset % 8 == 0`.  These are never hit
    // through the public `encode` API (aligned widths dispatch to
    // `encode_aligned`/`splat_aligned`, not the generic bit packer), so
    // they are exercised here directly to pin the optimisation against
    // regression.  Each writes a known value at an aligned offset and
    // confirms `read_bits` recovers it byte-for-byte.

    #[test]
    fn write_bits_aligned_fast_path_8() {
        let mut buf = vec![0u8; 4];
        write_bits(&mut buf, 8, 0xAB, 8); // aligned offset, 8 bits
        assert_eq!(buf[1], 0xAB);
        assert_eq!(read_bits(&buf, 8, 8), 0xAB);
    }

    #[test]
    fn write_bits_aligned_fast_path_16() {
        let mut buf = vec![0u8; 6];
        write_bits(&mut buf, 16, 0xBEEF, 16); // aligned offset, 16 bits
        assert_eq!(&buf[2..4], &[0xBE, 0xEF]);
        assert_eq!(read_bits(&buf, 16, 16), 0xBEEF);
    }

    #[test]
    fn write_bits_aligned_fast_path_24() {
        let mut buf = vec![0u8; 8];
        write_bits(&mut buf, 0, 0x0A_BC_DE, 24); // aligned offset, 24 bits
        assert_eq!(&buf[0..3], &[0x0A, 0xBC, 0xDE]);
        assert_eq!(read_bits(&buf, 0, 24), 0x0A_BC_DE);
    }

    #[test]
    fn write_bits_aligned_fast_path_32() {
        let mut buf = vec![0u8; 8];
        write_bits(&mut buf, 32, 0xDEAD_BEEF, 32); // aligned offset, 32 bits
        assert_eq!(&buf[4..8], &[0xDE, 0xAD, 0xBE, 0xEF]);
        assert_eq!(read_bits(&buf, 32, 32), 0xDEAD_BEEF);
    }

    #[test]
    fn write_bits_aligned_offset_non_fast_width_falls_through() {
        // Aligned offset but a width outside {8,16,24,32}: the fast-path
        // `match` arm falls through to the generic bit-by-bit writer.
        let mut buf = vec![0u8; 4];
        write_bits(&mut buf, 8, 0b101_0101, 7);
        assert_eq!(read_bits(&buf, 8, 7), 0b101_0101);
    }

    // ── Coverage closer: gather_aligned defensive arm ──────────────────

    #[test]
    fn gather_aligned_unsupported_width_returns_zero() {
        // `gather_aligned` is only reached via `decode_aligned`, which
        // rejects N ∉ {1,2,3,4} first, so its fall-through arm is
        // unreachable through the public API.  Exercised directly here
        // to pin the panic-free `_ => 0` contract.
        let chunk = [0xFFu8; 8];
        assert_eq!(gather_aligned::<5>(&chunk), 0);
    }

    // ── Coverage closers: parallel generic tail paths ──────────────────
    //
    // `encode_generic_par` / `decode_generic_par` split work into
    // byte-aligned chunks of `lcm(8, bpv) / bpv` values and handle any
    // trailing partial chunk sequentially.  Hitting the tail requires a
    // value count that is NOT a multiple of `values_per_chunk` AND large
    // enough (≥ PARALLEL_MIN_VALUES) with `threads ≥ 2` to take the
    // parallel branch.  For bpv=12, values_per_chunk = lcm(8,12)/12 = 2,
    // so an odd count leaves a 1-value tail.

    #[cfg(feature = "threads")]
    #[test]
    fn parallel_generic_encode_decode_with_tail() {
        // 12289 is odd → bpv=12 (values_per_chunk=2) leaves a 1-value tail.
        let n = PARALLEL_MIN_VALUES + 4097; // 12289, well above threshold, odd
        assert_eq!(n % 2, 1, "count must be odd to force a tail");
        let values: Vec<f64> = (0..n).map(|i| 1.0 + i as f64 * 0.001).collect();
        let params = compute_params(&values, 12, 0).unwrap();

        // Sequential baseline.
        let seq = encode_with_threads(&values, &params, 0).unwrap();
        // Parallel: must hit the head (par_chunks) + tail (sequential) path.
        let par = encode_with_threads(&values, &params, 4).unwrap();
        assert_eq!(
            seq, par,
            "parallel generic encode (with tail) must match seq"
        );

        // Parallel decode must also exercise its head + tail split.
        let dec_seq = decode_with_threads(&seq, n, &params, 0).unwrap();
        let dec_par = decode_with_threads(&par, n, &params, 4).unwrap();
        assert_eq!(
            dec_seq, dec_par,
            "parallel generic decode (with tail) must match seq"
        );
        assert_eq!(dec_par.len(), n);
        for (a, b) in values.iter().zip(dec_par.iter()) {
            assert!((a - b).abs() < 0.01, "round-trip loss: {a} vs {b}");
        }
    }

    #[cfg(feature = "threads")]
    #[test]
    fn parallel_generic_encode_decode_tail_bpv_20() {
        // bpv=20: gcd(8,20)=4, values_per_chunk = (8*20/4)/20 = 2 → odd
        // count leaves a tail.  A second non-aligned width broadens the
        // tail coverage beyond bpv=12.
        let n = PARALLEL_MIN_VALUES + 1; // odd
        let values: Vec<f64> = (0..n).map(|i| 100.0 + i as f64 * 0.01).collect();
        let params = compute_params(&values, 20, 0).unwrap();
        let seq = encode_with_threads(&values, &params, 0).unwrap();
        let par = encode_with_threads(&values, &params, 4).unwrap();
        assert_eq!(seq, par);
        let dec = decode_with_threads(&par, n, &params, 4).unwrap();
        let dec_seq = decode_with_threads(&seq, n, &params, 0).unwrap();
        assert_eq!(dec, dec_seq);
    }

    // ── Coverage closers: edge-case data through compute_params ─────────

    #[test]
    fn compute_params_all_equal_zero_range() {
        // All-equal input → range == 0 → binary_scale_factor stays 0
        // (the `range == 0.0` short-circuit in compute_params).
        let values = vec![7.0f64; 64];
        let params = compute_params(&values, 16, 0).unwrap();
        assert_eq!(params.binary_scale_factor, 0);
        assert_eq!(params.reference_value, 7.0);
        // Round-trips back to the constant.
        let encoded = encode(&values, &params).unwrap();
        let decoded = decode(&encoded, values.len(), &params).unwrap();
        for v in decoded {
            assert!((v - 7.0).abs() < 1e-9);
        }
    }

    #[test]
    fn compute_params_decimal_scale_factor_applied() {
        // A non-zero decimal_scale_factor feeds the `d_scale` multiply
        // and the inv-scale reconstruction on decode.
        let values: Vec<f64> = (0..40).map(|i| 0.001 * i as f64).collect();
        let params = compute_params(&values, 16, 3).unwrap();
        assert_eq!(params.decimal_scale_factor, 3);
        let encoded = encode(&values, &params).unwrap();
        let decoded = decode(&encoded, values.len(), &params).unwrap();
        for (a, b) in values.iter().zip(decoded.iter()) {
            assert!((a - b).abs() < 1e-3, "{a} vs {b}");
        }
    }
}
