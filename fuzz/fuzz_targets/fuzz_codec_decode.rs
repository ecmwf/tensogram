// Fuzz the codec decode path directly: arbitrary "compressed" bytes +
// an arbitrary descriptor fed straight into `decode_pipeline`, for each
// compression codec.  This reaches the decompressors (szip / zstd /
// lz4 / blosc2 / zfp / sz3 / rle / roaring) with attacker-controlled
// payloads and a hostile `num_values` (decompression-bomb / output-
// size-overflow surface) far more directly than going through full
// framing.
//
// Security invariant: never panic / hang / UB / OOM-abort on any input.
// A malformed payload or an impossible descriptor must return a
// structured `Err` (or decode), bounded by the fallible-allocation
// guards.
//
// The allocator here refuses any request above 128 MiB, so that a decoder
// which believes a payload or a descriptor cannot use much memory: a fallible
// reservation returns its error, any other ends the run as a finding.  It does
// not see the allocations of the C libraries, some of which are sized from the
// payload: run with `-rss_limit_mb=512`.
#![no_main]

use std::alloc::{GlobalAlloc, Layout, System};

use libfuzzer_sys::fuzz_target;
use tensogram_encodings::pipeline::{
    self, ByteOrder, CompressionType, EncodingType, FilterType, PipelineConfig,
};

/// The largest request the allocator grants.
const CAP: usize = 128 << 20;

struct Capped;

// SAFETY: every call is forwarded unchanged to the system allocator, or
// refused with a null pointer, which leaves any old block as it is.
unsafe impl GlobalAlloc for Capped {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() > CAP {
            return std::ptr::null_mut();
        }
        // SAFETY: the caller's contract is that of `System`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if layout.size() > CAP {
            return std::ptr::null_mut();
        }
        // SAFETY: as above.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if new_size > CAP {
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
static ALLOCATOR: Capped = Capped;

fuzz_target!(|data: &[u8]| {
    // First two bytes pick the codec and a (bounded) num_values
    // exponent; the rest is the "compressed" payload.
    let (codec_sel, num_exp, payload): (u8, u8, &[u8]) = match data {
        [a, b, rest @ ..] => (*a, *b, rest),
        _ => return,
    };

    // num_values is attacker-controlled but we cap the *test* loop's
    // exponent so the harness itself doesn't legitimately try to alloc
    // exabytes for every iteration (the library's own guards are what
    // we're testing; we just want a spread of small..huge claims).
    // Cap the shift below `usize::BITS` so `1usize << shift` never
    // overflows — 39 would panic on a 32-bit target where usize is 32
    // bits wide; keep the harness panic-free on every target.
    let max_shift = (usize::BITS - 1).min(40);
    let shift = (num_exp as u32) % max_shift;
    let num_values: usize = 1usize << shift; // up to ~512 GiB claim

    let selected = codec_sel % 9;
    let compression = match selected {
        0 => CompressionType::None,
        1 => CompressionType::Lz4,
        2 => CompressionType::Zstd { level: 3 },
        3 => CompressionType::Szip {
            rsi: 128,
            block_size: 16,
            flags: 0,
            bits_per_sample: 32,
        },
        4 => CompressionType::Blosc2 {
            codec: pipeline::Blosc2Codec::Lz4,
            clevel: 5,
            typesize: 4,
        },
        5 => CompressionType::Zfp {
            mode: pipeline::ZfpMode::FixedRate { rate: 16.0 },
        },
        6 => CompressionType::Sz3 {
            error_bound: pipeline::Sz3ErrorBound::Absolute(1e-3),
        },
        7 => CompressionType::Rle,
        _ => CompressionType::Roaring,
    };

    // zfp and sz3 take float64 elements only; any other width is refused
    // before their decoders run.  rle and roaring are for bitmasks, whose
    // width is zero.
    let width = match selected {
        5 | 6 => 8,
        7 | 8 => 0,
        _ => 4,
    };

    let config = PipelineConfig {
        encoding: EncodingType::None,
        filter: FilterType::None,
        compression,
        num_values,
        byte_order: ByteOrder::Little,
        dtype_byte_width: width,
        swap_unit_size: width,
        compression_backend: pipeline::CompressionBackend::default(),
        intra_codec_threads: 0,
        compute_hash: false,
    };

    // native_byte_order=true exercises the byteswap branch too.
    let _ = pipeline::decode_pipeline(payload, &config, true);
});
