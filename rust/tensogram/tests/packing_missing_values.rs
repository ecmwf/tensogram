// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! `simple_packing` of values with NaN or ±Inf that `allow_nan` / `allow_inf`
//! let through: the packing parameters are those of the other values, and the
//! missing ones come back where they were.

use std::collections::BTreeMap;

use ciborium::Value;
use tensogram::{
    ByteOrder, DataObjectDescriptor, DecodeOptions, Dtype, EncodeOptions, FrameType,
    GlobalMetadata, StreamingEncoder, ValidateOptions, ValidationLevel, decode, decode_range,
    encode, frames, validate_message,
};

/// More than the least that the codec splits between threads.
const COUNT: usize = 10_000;

const COMPRESSIONS: &[&str] = &[
    "none",
    #[cfg(any(feature = "szip", feature = "szip-pure"))]
    "szip",
    #[cfg(any(feature = "zstd", feature = "zstd-pure"))]
    "zstd",
    #[cfg(feature = "lz4")]
    "lz4",
    #[cfg(feature = "blosc2")]
    "blosc2",
];

const DTYPES: [Dtype; 2] = [Dtype::Float32, Dtype::Float64];
const ORDERS: [ByteOrder; 2] = [ByteOrder::Little, ByteOrder::Big];
const PARAMS: [&str; 4] = [
    "sp_reference_value",
    "sp_binary_scale_factor",
    "sp_decimal_scale_factor",
    "sp_bits_per_value",
];

fn int(value: i64) -> Value {
    Value::Integer(value.into())
}

fn descriptor(num_values: usize, dtype: Dtype, bits: u32) -> DataObjectDescriptor {
    DataObjectDescriptor {
        obj_type: "ntensor".to_string(),
        ndim: 1,
        shape: vec![num_values as u64],
        strides: vec![1],
        dtype,
        byte_order: ByteOrder::native(),
        encoding: "simple_packing".to_string(),
        filter: "none".to_string(),
        compression: "none".to_string(),
        masks: None,
        params: BTreeMap::from([("sp_bits_per_value".to_string(), int(bits.into()))]),
    }
}

fn compressed(mut desc: DataObjectDescriptor, compression: &str) -> DataObjectDescriptor {
    desc.compression = compression.to_string();
    desc
}

fn bytes(values: &[f64], desc: &DataObjectDescriptor) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&v| match (desc.dtype, desc.byte_order) {
            (Dtype::Float32, ByteOrder::Big) => (v as f32).to_be_bytes().to_vec(),
            (Dtype::Float32, ByteOrder::Little) => (v as f32).to_le_bytes().to_vec(),
            (_, ByteOrder::Big) => v.to_be_bytes().to_vec(),
            (_, ByteOrder::Little) => v.to_le_bytes().to_vec(),
        })
        .collect()
}

fn allow_both() -> EncodeOptions {
    EncodeOptions {
        allow_nan: true,
        allow_inf: true,
        ..Default::default()
    }
}

/// `desc` for `len` elements.
fn sized(desc: &DataObjectDescriptor, len: usize) -> DataObjectDescriptor {
    let mut desc = desc.clone();
    desc.shape = vec![len as u64];
    desc
}

fn buffered(
    desc: &DataObjectDescriptor,
    values: &[f64],
    options: &EncodeOptions,
) -> Result<Vec<u8>, String> {
    let data = bytes(values, desc);
    encode(&GlobalMetadata::default(), &[(desc, &data)], options).map_err(|e| e.to_string())
}

fn streaming(
    desc: &DataObjectDescriptor,
    values: &[f64],
    options: &EncodeOptions,
) -> Result<Vec<u8>, String> {
    let data = bytes(values, desc);
    let meta = GlobalMetadata::default();
    let mut encoder = StreamingEncoder::new(Vec::new(), &meta, options).unwrap();
    encoder
        .write_object(desc, &data)
        .map_err(|e| e.to_string())?;
    Ok(encoder.finish().unwrap())
}

#[cfg(feature = "async")]
fn asynchronous(
    desc: &DataObjectDescriptor,
    values: &[f64],
    options: &EncodeOptions,
) -> Result<Vec<u8>, String> {
    let data = bytes(values, desc);
    let meta = GlobalMetadata::default();
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(async {
            let mut encoder = tensogram::AsyncStreamingEncoder::new(Vec::new(), &meta, options)
                .await
                .unwrap();
            encoder
                .write_object(desc, &data)
                .await
                .map_err(|e| e.to_string())?;
            Ok(encoder.finish().await.unwrap())
        })
}

type Writer = fn(&DataObjectDescriptor, &[f64], &EncodeOptions) -> Result<Vec<u8>, String>;

const WRITERS: &[(&str, Writer)] = &[
    ("buffered", buffered),
    ("streaming", streaming),
    #[cfg(feature = "async")]
    ("async", asynchronous),
];

/// The bytes of the data object frame: all that depends on the object.
fn object_frame(message: &[u8]) -> Vec<u8> {
    let frame = frames(message)
        .unwrap()
        .map(Result::unwrap)
        .find(|frame| frame.frame_type == FrameType::NTensorFrame)
        .unwrap();
    message[frame.offset..frame.offset + frame.length].to_vec()
}

fn widen(data: &[u8], dtype: Dtype) -> Vec<f64> {
    match dtype {
        Dtype::Float32 => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f64::from(f32::from_ne_bytes(b)))
            .collect(),
        _ => data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&b| f64::from_ne_bytes(b))
            .collect(),
    }
}

/// The only object of `message`; `restore` puts NaN and ±Inf back.
fn read_with(message: &[u8], restore: bool) -> (DataObjectDescriptor, Vec<f64>) {
    let options = DecodeOptions {
        restore_non_finite: restore,
        ..Default::default()
    };
    let (_, mut objects) = decode(message, &options).unwrap_or_else(|e| panic!("decode: {e}"));
    let (desc, data) = objects.remove(0);
    let values = widen(&data, desc.dtype);
    (desc, values)
}

fn read(message: &[u8]) -> (DataObjectDescriptor, Vec<f64>) {
    read_with(message, true)
}

fn params_of(desc: &DataObjectDescriptor) -> [Value; 4] {
    PARAMS.map(|key| desc.params[key].clone())
}

fn reference_and_scale(desc: &DataObjectDescriptor) -> (f64, i32) {
    let reference = desc.params["sp_reference_value"].as_float().unwrap();
    let scale = desc.params["sp_binary_scale_factor"].as_integer().unwrap();
    (reference, i32::try_from(scale).unwrap())
}

/// The same bits, with every NaN taken as the same.
fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

fn without_missing(values: &[f64]) -> Vec<f64> {
    values.iter().copied().filter(|v| v.is_finite()).collect()
}

/// `message`, written from `values`, holds the parameters and the values that
/// writing only the finite ones gives, and NaN and ±Inf where `values` has
/// them.
fn check(message: &[u8], desc: &DataObjectDescriptor, values: &[f64], context: &str) {
    let valid = without_missing(values);
    let compact = buffered(&sized(desc, valid.len()), &valid, &EncodeOptions::default())
        .unwrap_or_else(|e| panic!("{context}: the valid values alone: {e}"));
    let (compact_desc, expected) = read(&compact);
    let (stored, decoded) = read(message);
    assert_eq!(
        params_of(&stored),
        params_of(&compact_desc),
        "{context}: other parameters than for the valid values alone"
    );
    assert_eq!(stored.encoding, compact_desc.encoding, "{context}");
    let mut next = expected.into_iter();
    for (i, (&input, &output)) in values.iter().zip(&decoded).enumerate() {
        if input.is_finite() {
            let valid = next.next().unwrap();
            assert!(
                same(output, valid),
                "{context}: element {i} is {output}, without the missing values {valid}"
            );
        } else {
            assert!(same(output, input), "{context}: element {i} is {output}");
        }
    }
    assert_eq!(decoded.len(), values.len(), "{context}");
}

/// Values from `low` to `high`, with missing values at both ends, alone and in
/// runs.
fn with_gaps(low: f64, high: f64) -> Vec<f64> {
    let mut values: Vec<f64> = (0..COUNT)
        .map(|i| low + (high - low) * ((i * 7919) % 2003) as f64 / 2002.0)
        .collect();
    for i in (0..COUNT).step_by(97) {
        values[i] = f64::NAN;
    }
    values[1] = f64::INFINITY;
    values[2] = f64::NEG_INFINITY;
    values[4000..4700].fill(f64::NAN);
    values[COUNT - 2] = f64::NEG_INFINITY;
    values[COUNT - 1] = f64::NAN;
    values
}

#[test]
fn the_parameters_are_those_of_the_valid_values() {
    let values = with_gaps(230.0, 310.0);
    for dtype in DTYPES {
        for order in ORDERS {
            for bits in [1, 8, 12, 16, 24, 32] {
                for &compression in COMPRESSIONS {
                    let mut desc = compressed(descriptor(COUNT, dtype, bits), compression);
                    desc.byte_order = order;
                    for &(writer, write) in WRITERS {
                        let context =
                            format!("{dtype} {order:?} {bits} bits {compression} {writer}");
                        let message = write(&desc, &values, &allow_both())
                            .unwrap_or_else(|e| panic!("{context}: {e}"));
                        check(&message, &desc, &values, &context);
                        let threaded = EncodeOptions {
                            threads: 4,
                            parallel_threshold_bytes: Some(0),
                            ..allow_both()
                        };
                        let split = write(&desc, &values, &threaded).unwrap();
                        // zstd and blosc2 may order their blocks differently
                        // between threads; the values must be the same.
                        if matches!(compression, "zstd" | "blosc2") {
                            check(&split, &desc, &values, &format!("{context}, 4 threads"));
                        } else {
                            assert!(
                                object_frame(&split) == object_frame(&message),
                                "{context}: threads change the bytes"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn a_shuffle_filter_and_a_decimal_scale_factor_work_as_well() {
    let values = with_gaps(-42.0, 17.5);
    for &compression in COMPRESSIONS {
        let mut desc = compressed(descriptor(COUNT, Dtype::Float64, 16), compression);
        desc.filter = "shuffle".to_string();
        desc.params
            .insert("shuffle_element_size".to_string(), int(2));
        desc.params
            .insert("sp_decimal_scale_factor".to_string(), int(2));
        for &(writer, write) in WRITERS {
            let message = write(&desc, &values, &allow_both()).unwrap();
            check(&message, &desc, &values, &format!("{compression} {writer}"));
        }
    }
}

/// With 0 bits every value is the first one that is there.
#[test]
fn zero_bits_take_the_first_valid_value() {
    let mut values = vec![7.25; 100];
    values[0] = f64::NAN;
    values[1] = f64::INFINITY;
    values[50] = f64::NAN;
    for dtype in DTYPES {
        let desc = descriptor(values.len(), dtype, 0);
        for &(writer, write) in WRITERS {
            let message = write(&desc, &values, &allow_both()).unwrap();
            check(&message, &desc, &values, writer);
            assert_eq!(reference_and_scale(&read(&message).0), (7.25, 0));
        }
    }
}

#[test]
fn each_option_lets_its_own_values_through() {
    let desc = descriptor(8, Dtype::Float64, 16);
    let nan = EncodeOptions {
        allow_nan: true,
        ..Default::default()
    };
    let inf = EncodeOptions {
        allow_inf: true,
        ..Default::default()
    };
    let neither = EncodeOptions::default();
    let cases = [
        (f64::NAN, &nan, &[&inf, &neither], "NaN at element 5"),
        (f64::INFINITY, &inf, &[&nan, &neither], "+Inf at element 5"),
        (
            f64::NEG_INFINITY,
            &inf,
            &[&nan, &neither],
            "-Inf at element 5",
        ),
    ];
    for (missing, allowing, refusing, refusal) in cases {
        let mut values: Vec<f64> = (0..8).map(f64::from).collect();
        values[5] = missing;
        for &(writer, write) in WRITERS {
            let message = write(&desc, &values, allowing)
                .unwrap_or_else(|e| panic!("{missing} {writer}: {e}"));
            check(&message, &desc, &values, writer);
            for options in refusing {
                let error = write(&desc, &values, options).expect_err("refused");
                assert!(error.contains(refusal), "{writer}: {error}");
            }
        }
    }
}

/// A missing value is packed as 0.0 is: the grid value nearest to it.  The
/// valid values come back as they do without the missing ones, wherever 0.0
/// lies.
#[test]
fn a_missing_position_holds_what_zero_packs_to() {
    for (low, high) in [(250.0, 300.0), (-300.0, -250.0), (-10.0, 10.0)] {
        let values = with_gaps(low, high);
        for bits in [12, 16] {
            let desc = descriptor(COUNT, Dtype::Float64, bits);
            let message = buffered(&desc, &values, &allow_both()).unwrap();
            check(&message, &desc, &values, &format!("{low}..{high}"));

            let (stored, raw) = read_with(&message, false);
            let (reference, scale) = reference_and_scale(&stored);
            let step = 2f64.powi(scale);
            let largest = f64::from((1u32 << bits) - 1);
            let zero = reference + step * ((0.0 - reference) / step).round().clamp(0.0, largest);
            for (i, (&input, &output)) in values.iter().zip(&raw).enumerate() {
                if !input.is_finite() {
                    assert_eq!(output, zero, "{low}..{high} {bits} bits: element {i}");
                }
            }
        }
    }
}

#[test]
fn no_valid_value_at_all_reads_back_as_it_was() {
    let cases = [
        vec![f64::NAN; 100],
        vec![f64::INFINITY; 100],
        [f64::NAN, f64::NEG_INFINITY, f64::INFINITY].repeat(40),
        Vec::new(),
    ];
    for values in cases {
        for dtype in DTYPES {
            for bits in [0, 12, 16] {
                for &compression in COMPRESSIONS {
                    let desc = compressed(descriptor(values.len(), dtype, bits), compression);
                    for &(writer, write) in WRITERS {
                        let context = format!(
                            "{} values {dtype} {bits} bits {compression} {writer}",
                            values.len()
                        );
                        let message = write(&desc, &values, &allow_both())
                            .unwrap_or_else(|e| panic!("{context}: {e}"));
                        let (stored, decoded) = read(&message);
                        assert_eq!(reference_and_scale(&stored), (0.0, 0), "{context}");
                        assert_eq!(decoded.len(), values.len(), "{context}");
                        for (&input, &output) in values.iter().zip(&decoded) {
                            assert!(same(output, input), "{context}: {output} for {input}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn one_valid_value_and_equal_valid_values_are_exact() {
    for value in [-4.5, 0.0, 7.25] {
        let mut one = vec![f64::NAN; 200];
        one[77] = value;
        let mut equal = vec![value; 200];
        equal[0] = f64::NAN;
        equal[199] = f64::INFINITY;
        for values in [one, equal] {
            for dtype in DTYPES {
                for bits in [0, 1, 12, 16] {
                    for &compression in COMPRESSIONS {
                        let desc = compressed(descriptor(values.len(), dtype, bits), compression);
                        let message = buffered(&desc, &values, &allow_both()).unwrap();
                        let context = format!("{value} {dtype} {bits} bits {compression}");
                        assert_eq!(reference_and_scale(&read(&message).0), (value, 0));
                        for (&input, &output) in values.iter().zip(&read(&message).1) {
                            assert!(same(output, input), "{context}: {output} for {input}");
                        }
                    }
                }
            }
        }
    }
}

/// Where the valid values are at the limits of their type, the missing ones
/// change neither what is refused nor what is stored.
#[test]
fn missing_values_change_nothing_at_the_limits_of_the_types() {
    let max32 = f64::from(f32::MAX);
    let ranges = [
        (Dtype::Float32, -max32, max32),
        (Dtype::Float32, 0.0, max32),
        (Dtype::Float32, -max32, -max32 / 2.0),
        (Dtype::Float32, max32 / 2.0, max32),
        (Dtype::Float32, -max32, -max32),
        (Dtype::Float64, -f64::MAX, -f64::MAX / 2.0),
        (Dtype::Float64, f64::MAX / 2.0, f64::MAX),
        (Dtype::Float64, -f64::MAX / 2.0, f64::MAX / 4.0),
    ];
    for (dtype, low, high) in ranges {
        let values = [f64::NAN, low, f64::INFINITY, high, f64::NEG_INFINITY];
        for bits in [1, 8, 16, 24] {
            let desc = descriptor(values.len(), dtype, bits);
            let context = format!("{dtype} {low:e}..{high:e} {bits} bits");
            let alone = buffered(&sized(&desc, 2), &[low, high], &EncodeOptions::default());
            let gaps = buffered(&desc, &values, &allow_both());
            match (alone, gaps) {
                (Ok(_), Ok(message)) => check(&message, &desc, &values, &context),
                (Err(alone), Err(gaps)) => assert_eq!(gaps, alone, "{context}"),
                (alone, gaps) => panic!(
                    "{context}: the valid values alone: {:?}, with missing ones: {:?}",
                    alone.err(),
                    gaps.err()
                ),
            }
        }
    }
}

#[test]
fn the_message_validates_and_ranges_read_as_the_whole_does() {
    let values = with_gaps(-10.0, 10.0);
    for dtype in DTYPES {
        for &compression in COMPRESSIONS {
            let desc = compressed(descriptor(COUNT, dtype, 12), compression);
            let message = buffered(&desc, &values, &allow_both()).unwrap();
            let options = ValidateOptions {
                max_level: ValidationLevel::Fidelity,
                ..Default::default()
            };
            let report = validate_message(&message, &options);
            assert!(report.issues.is_empty(), "{:?}", report.issues);
            if matches!(compression, "none" | "szip" | "blosc2") {
                let ranges = [(0, 3), (3990, 20), (COUNT as u64 - 3, 3)];
                let (_, parts) =
                    decode_range(&message, 0, &ranges, &DecodeOptions::default()).unwrap();
                let whole = read(&message).1;
                for ((start, count), part) in ranges.into_iter().zip(parts) {
                    let part = widen(&part, dtype);
                    let expected = &whole[start as usize..(start + count) as usize];
                    assert!(part.iter().zip(expected).all(|(&a, &b)| same(a, b)));
                }
            }
        }
    }
}
