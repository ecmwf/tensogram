// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

use std::time::Instant;

use eccodes::GribMessage;
use tensogram_encodings::pipeline::{decode_pipeline, encode_pipeline_f64};
use tensogram_encodings::simple_packing::compute_params;
use tensogram_encodings::{ByteOrder, CompressionType, EncodingType, FilterType, PipelineConfig};

use crate::constants::AEC_DATA_PREPROCESS;
use crate::datagen::generate_smooth_field;
use crate::report::{BenchmarkResult, compute_fidelity, compute_timing_stats};
use crate::{BenchmarkError, BenchmarkRun, CaseFailure};

// ── ecCodes errors ───────────────────────────────────────────────────────────

fn ecc<T>(what: &str, result: eccodes::Result<T>) -> Result<T, BenchmarkError> {
    result.map_err(|e| BenchmarkError::Pipeline(format!("ecCodes, {what}: {e}")))
}

// ── Grid utilities ───────────────────────────────────────────────────────────

fn factorize(n: usize) -> (usize, usize) {
    let root = (n as f64).sqrt() as usize;
    for i in (1..=root).rev() {
        if n.is_multiple_of(i) {
            let j = n / i;
            return (i, j);
        }
    }
    (1, n)
}

fn setup_grib_handle(
    n: usize,
    packing_type: &str,
    bits_per_value: i64,
) -> Result<GribMessage, BenchmarkError> {
    let mut h = ecc("sample GRIB2", GribMessage::from_sample("GRIB2"))?;

    let (ni, nj) = factorize(n);

    let i_inc = 360_000_000i64 / ni as i64;
    let j_inc = 160_000_000i64 / nj as i64;

    ecc("set gridType", h.set("gridType", "regular_ll"))?;
    let keys = [
        ("Ni", ni as i64),
        ("Nj", nj as i64),
        ("latitudeOfFirstGridPoint", 80_000_000),
        (
            "latitudeOfLastGridPoint",
            80_000_000 - j_inc * (nj as i64 - 1),
        ),
        ("longitudeOfFirstGridPoint", 0),
        ("longitudeOfLastGridPoint", i_inc * (ni as i64 - 1)),
        ("iDirectionIncrement", i_inc),
        ("jDirectionIncrement", j_inc),
        ("bitsPerValue", bits_per_value),
    ];
    for (key, value) in keys {
        ecc(key, h.set(key, value))?;
    }
    ecc("set packingType", h.set("packingType", packing_type))?;

    Ok(h)
}

// ── GRIB timing (end-to-end: setup + pack/unpack + serialize) ────────────────

fn time_grib(
    values: &[f64],
    packing_type: &str,
    bits_per_value: i64,
    iterations: usize,
    warmup: usize,
    original_bytes: usize,
) -> Result<BenchmarkResult, BenchmarkError> {
    let n = values.len();

    for _ in 0..warmup {
        let mut h = setup_grib_handle(n, packing_type, bits_per_value)?;
        ecc("set values", h.set("values", values))?;
        let msg = ecc("message", h.to_vec())?;
        let dec_h = ecc("read message", GribMessage::from_bytes(&msg))?;
        let _: Vec<f64> = ecc("get values", dec_h.get("values"))?;
    }

    // End-to-end encode: handle setup + set values + message bytes.
    // End-to-end decode: read the message + get values.
    let mut encode_ns = Vec::with_capacity(iterations);
    let mut decode_ns = Vec::with_capacity(iterations);
    let mut compressed_sizes: Vec<usize> = Vec::with_capacity(iterations);
    let mut last_decoded_vals: Vec<f64> = Vec::new();

    for _ in 0..iterations {
        let t0 = Instant::now();
        let mut h = setup_grib_handle(n, packing_type, bits_per_value)?;
        ecc("set values", h.set("values", values))?;
        let msg = ecc("message", h.to_vec())?;
        encode_ns.push(t0.elapsed().as_nanos() as u64);

        compressed_sizes.push(msg.len());

        let t0 = Instant::now();
        let dec_h = ecc("read message", GribMessage::from_bytes(&msg))?;
        last_decoded_vals = ecc("get values", dec_h.get("values"))?;
        decode_ns.push(t0.elapsed().as_nanos() as u64);
    }

    let orig_bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let dec_bytes: Vec<u8> = last_decoded_vals
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let fidelity = compute_fidelity(&orig_bytes, &dec_bytes, true);
    if matches!(fidelity, crate::report::Fidelity::Unchecked) {
        return Err(BenchmarkError::Pipeline(
            "fidelity could not be computed (unexpected decode output length)".to_string(),
        ));
    }

    let compressed_bytes = compressed_sizes
        .last()
        .copied()
        .expect("iterations validated > 0");
    let compressed_bytes_varied = compressed_sizes.windows(2).any(|w| w[0] != w[1]);

    Ok(BenchmarkResult {
        name: String::new(),
        encode: compute_timing_stats(&mut encode_ns),
        decode: compute_timing_stats(&mut decode_ns),
        compressed_bytes,
        original_bytes,
        compressed_bytes_varied,
        fidelity,
    })
}

// ── Tensogram timing (end-to-end: compute_params + encode/decode pipeline) ───

fn time_tensogram_sp_szip(
    values: &[f64],
    bits: u32,
    iterations: usize,
    warmup: usize,
    original_bytes: usize,
) -> Result<BenchmarkResult, BenchmarkError> {
    let data_bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let num_points = values.len();

    let build_config = |vals: &[f64]| -> Result<PipelineConfig, BenchmarkError> {
        let params = compute_params(vals, bits, 0)
            .map_err(|e| BenchmarkError::Pipeline(format!("compute_params({bits}): {e}")))?;
        Ok(PipelineConfig {
            encoding: EncodingType::SimplePacking(params),
            filter: FilterType::None,
            compression: CompressionType::Szip {
                rsi: 128,
                block_size: 16,
                flags: AEC_DATA_PREPROCESS,
                bits_per_sample: bits,
            },
            num_values: num_points,
            byte_order: ByteOrder::Little,
            dtype_byte_width: 8,
            swap_unit_size: 8, // f64
            compression_backend: Default::default(),
            intra_codec_threads: 0,
            compute_hash: false,
        })
    };

    for _ in 0..warmup {
        let config = build_config(values)?;
        let encoded = encode_pipeline_f64(values, &config)?;
        let _ = decode_pipeline(&encoded.encoded_bytes, &config, false)?;
    }

    let mut encode_ns = Vec::with_capacity(iterations);
    let mut decode_ns = Vec::with_capacity(iterations);
    let mut compressed_sizes: Vec<usize> = Vec::with_capacity(iterations);
    let mut last_decoded: Vec<u8> = Vec::new();

    for _ in 0..iterations {
        let t0 = Instant::now();
        let config = build_config(values)?;
        let result = encode_pipeline_f64(values, &config)?;
        encode_ns.push(t0.elapsed().as_nanos() as u64);

        compressed_sizes.push(result.encoded_bytes.len());

        let t0 = Instant::now();
        let decoded = decode_pipeline(&result.encoded_bytes, &config, false)?;
        decode_ns.push(t0.elapsed().as_nanos() as u64);

        last_decoded = decoded;
    }

    let fidelity = compute_fidelity(&data_bytes, &last_decoded, true);
    if matches!(fidelity, crate::report::Fidelity::Unchecked) {
        return Err(BenchmarkError::Pipeline(
            "fidelity could not be computed (unexpected decode output length)".to_string(),
        ));
    }

    let compressed_bytes = compressed_sizes
        .last()
        .copied()
        .expect("iterations validated > 0");
    let compressed_bytes_varied = compressed_sizes.windows(2).any(|w| w[0] != w[1]);

    Ok(BenchmarkResult {
        name: String::new(),
        encode: compute_timing_stats(&mut encode_ns),
        decode: compute_timing_stats(&mut decode_ns),
        compressed_bytes,
        original_bytes,
        compressed_bytes_varied,
        fidelity,
    })
}

// ── Public API ───────────────────────────────────────────────────────────────

pub fn run_grib_comparison(
    num_points: usize,
    iterations: usize,
    warmup: usize,
    seed: u64,
) -> Result<BenchmarkRun, BenchmarkError> {
    if num_points == 0 {
        return Err(BenchmarkError::Validation(
            "num_points must be > 0".to_string(),
        ));
    }
    if iterations == 0 {
        return Err(BenchmarkError::Validation(
            "iterations must be > 0".to_string(),
        ));
    }
    if warmup == 0 {
        return Err(BenchmarkError::Validation("warmup must be > 0".to_string()));
    }

    eprintln!("Generating {num_points} smooth scientific-like float64 values (seed={seed})...");
    let values = generate_smooth_field(num_points, seed);
    let original_bytes = num_points * 8;

    let bits = 24i64;
    let total_cases = 3;
    let mut results = Vec::with_capacity(total_cases);
    let mut failures = Vec::new();

    fn collect(
        name: &str,
        result: Result<BenchmarkResult, BenchmarkError>,
        results: &mut Vec<BenchmarkResult>,
        failures: &mut Vec<CaseFailure>,
    ) {
        match result {
            Ok(mut r) => {
                r.name = name.to_string();
                eprintln!(
                    " {:.1} ms enc, {:.1} ms dec",
                    r.encode.median_ms, r.decode.median_ms
                );
                results.push(r);
            }
            Err(e) => {
                eprintln!(" FAILED: {e}");
                failures.push(CaseFailure {
                    name: name.to_string(),
                    error: e.to_string(),
                });
            }
        }
    }

    eprint!("  eccodes grid_ccsds (24-bit)...");
    collect(
        "eccodes grid_ccsds",
        time_grib(
            &values,
            "grid_ccsds",
            bits,
            iterations,
            warmup,
            original_bytes,
        ),
        &mut results,
        &mut failures,
    );

    eprint!("  eccodes grid_simple (24-bit)...");
    collect(
        "eccodes grid_simple",
        time_grib(
            &values,
            "grid_simple",
            bits,
            iterations,
            warmup,
            original_bytes,
        ),
        &mut results,
        &mut failures,
    );

    eprint!("  tensogram sp(24)+szip...");
    collect(
        "tensogram sp(24)+szip",
        time_tensogram_sp_szip(&values, bits as u32, iterations, warmup, original_bytes),
        &mut results,
        &mut failures,
    );

    Ok(BenchmarkRun {
        results,
        failures,
        total_cases,
    })
}
