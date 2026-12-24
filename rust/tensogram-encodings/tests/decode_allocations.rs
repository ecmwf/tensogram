// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! Tensogram's decoders reserve no memory for a size their payload claims
//! beyond what the descriptor says.
//!
//! The allocator of this test binary records the largest request of each
//! thread, and refuses any above [`CAP`]: a decoder that takes a claim of the
//! payload at its word fails at once instead of using the memory.  It sees
//! Rust allocations only.  The payloads are small enough that the C libraries
//! they reach (libzstd, c-blosc2, SZ3, libaec) stay far below 100 MiB.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

#[cfg(any(
    feature = "zstd",
    feature = "zstd-pure",
    feature = "lz4",
    feature = "blosc2",
    feature = "sz3"
))]
use tensogram_encodings::pipeline::encode_pipeline;
use tensogram_encodings::pipeline::{
    ByteOrder, CompressionBackend, CompressionType, EncodingType, FilterType, PipelineConfig,
    decode_pipeline,
};

thread_local! {
    static LARGEST: Cell<usize> = const { Cell::new(0) };
}

struct Recording;

/// The largest request the allocator grants.
const CAP: usize = 64 << 20;
/// What the payloads of these tests claim to hold: far above [`BOUND`], below
/// [`CAP`].
const CLAIM: u32 = 32 << 20;

/// Record a request of `size` bytes, and say whether to grant it.
fn record(size: usize) -> bool {
    // Ignored while the thread is being torn down.
    let _ = LARGEST.try_with(|largest| largest.set(largest.get().max(size)));
    size <= CAP
}

// SAFETY: every call is forwarded unchanged to the system allocator, or
// refused with a null pointer, which leaves any old block as it is.
unsafe impl GlobalAlloc for Recording {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if !record(layout.size()) {
            return std::ptr::null_mut();
        }
        // SAFETY: the caller's contract is that of `System`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if !record(layout.size()) {
            return std::ptr::null_mut();
        }
        // SAFETY: as above.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if !record(new_size) {
            return std::ptr::null_mut();
        }
        // SAFETY: as above.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: as above.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Recording = Recording;

/// The size of the payloads before compression.
#[cfg(any(
    feature = "zstd",
    feature = "zstd-pure",
    feature = "lz4",
    feature = "blosc2",
    feature = "sz3"
))]
const LARGE: usize = 4 << 20;
/// Far below the size of those payloads, above the working buffers of the
/// decoders.
const BOUND: usize = 1 << 20;

fn config(compression: CompressionType, width: usize, n: usize) -> PipelineConfig {
    PipelineConfig {
        encoding: EncodingType::None,
        filter: FilterType::None,
        compression,
        num_values: n,
        byte_order: ByteOrder::native(),
        dtype_byte_width: width,
        swap_unit_size: width,
        compression_backend: CompressionBackend::Ffi,
        intra_codec_threads: 0,
        compute_hash: false,
    }
}

/// Decode `payload`, which must fail without a request above [`BOUND`].
fn refused_within_bound(name: &str, payload: &[u8], config: &PipelineConfig) {
    LARGEST.set(0);
    let result = decode_pipeline(payload, config, true);
    let largest = LARGEST.get();
    assert!(result.is_err(), "{name}: decoded");
    assert!(
        largest <= BOUND,
        "{name}: reserved {largest} bytes, above {BOUND}"
    );
}

/// A payload of [`LARGE`] zero bytes, decoded as 64 bytes.
#[cfg(any(
    feature = "zstd",
    feature = "zstd-pure",
    feature = "lz4",
    feature = "blosc2",
    feature = "sz3"
))]
fn bomb(name: &str, compression: CompressionType, width: usize, backend: CompressionBackend) {
    let n = LARGE / width;
    let mut written = config(compression, width, n);
    written.compression_backend = backend;
    let payload = encode_pipeline(&vec![0; LARGE], &written)
        .unwrap()
        .encoded_bytes;
    let claimed = PipelineConfig {
        num_values: 64 / width,
        ..written
    };
    refused_within_bound(name, &payload, &claimed);
}

#[cfg(feature = "zstd")]
#[test]
fn zstd_output_stops_at_the_descriptor() {
    let zstd = CompressionType::Zstd { level: 3 };
    bomb("zstd", zstd, 4, CompressionBackend::Ffi);
}

#[cfg(feature = "zstd-pure")]
#[test]
fn zstd_pure_output_stops_at_the_descriptor() {
    let zstd = CompressionType::Zstd { level: 3 };
    bomb("zstd-pure", zstd, 4, CompressionBackend::Pure);
}

#[cfg(feature = "lz4")]
#[test]
fn lz4_prefix_is_not_reserved() {
    bomb("lz4", CompressionType::Lz4, 4, CompressionBackend::Ffi);
    let mut payload = CLAIM.to_le_bytes().to_vec();
    payload.push(0);
    refused_within_bound("lz4 prefix", &payload, &config(CompressionType::Lz4, 4, 16));
}

#[cfg(feature = "blosc2")]
#[test]
fn blosc2_chunks_are_not_reserved() {
    let blosc2 = CompressionType::Blosc2 {
        codec: tensogram_encodings::Blosc2Codec::Lz4,
        clevel: 5,
        typesize: 4,
    };
    bomb("blosc2", blosc2, 4, CompressionBackend::Ffi);
}

#[cfg(feature = "sz3")]
#[test]
fn sz3_value_count_is_not_reserved() {
    let sz3 = CompressionType::Sz3 {
        error_bound: tensogram_encodings::Sz3ErrorBound::Absolute(1e-4),
    };
    bomb("sz3", sz3, 8, CompressionBackend::Ffi);
}

#[test]
fn rle_and_roaring_prefixes_are_not_reserved() {
    // An RLE body of one run of set bits (1, then the run length, 32 << 20, as
    // LEB128) and a Roaring bitmap of eight bits, both behind a prefix
    // claiming CLAIM bits.
    let run = [1, 0x80, 0x80, 0x80, 0x10];
    let bitmap = tensogram_encodings::bitmask::roaring::encode(&[true; 8]).unwrap();
    for (name, compression, body) in [
        ("rle", CompressionType::Rle, &run[..]),
        ("roaring", CompressionType::Roaring, &bitmap[..]),
    ] {
        let mut payload = CLAIM.to_be_bytes().to_vec();
        payload.extend_from_slice(body);
        refused_within_bound(name, &payload, &config(compression, 0, 64));
    }
}

/// An szip run of zero blocks longer than its reference sample interval.
///
/// Preprocessed 8-bit samples, blocks of 8, one block to an interval: the
/// identifier 000, the zero-block bit 0, the reference sample, then the run
/// length less one as that many zero bits and a one.
#[cfg(any(feature = "szip", feature = "szip-pure"))]
fn long_zero_run(zero_bits: usize) -> Vec<u8> {
    let one = 3 + 1 + 8 + zero_bits;
    let mut stream = vec![0; one / 8 + 1];
    stream[one / 8] = 0x80 >> (one % 8);
    stream
}

#[cfg(any(feature = "szip", feature = "szip-pure"))]
#[test]
fn szip_zero_runs_stop_at_the_reference_sample_interval() {
    let szip = CompressionType::Szip {
        rsi: 1,
        block_size: 8,
        flags: 8,
        bits_per_sample: 8,
    };
    let backends = [
        #[cfg(feature = "szip")]
        CompressionBackend::Ffi,
        #[cfg(feature = "szip-pure")]
        CompressionBackend::Pure,
    ];

    // 32 KiB of payload would be 8 MiB of samples.
    let stream = long_zero_run(1 << 18);
    for backend in backends {
        let mut claimed = config(szip.clone(), 1, 64);
        claimed.compression_backend = backend;
        refused_within_bound(&format!("szip {backend:?}"), &stream, &claimed);
    }
}
