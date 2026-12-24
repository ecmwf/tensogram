// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

//! Decoding gives exactly the number of bytes the descriptor says, or an
//! error: a payload that decodes to another size is refused.
//!
//! Every payload is written by our own encoder, then decoded with a
//! configuration that says fewer or more values.

use tensogram_encodings::pipeline::{
    ByteOrder, CompressionBackend, CompressionType, EncodingType, FilterType, PipelineConfig,
    decode_pipeline, decode_range_pipeline, encode_pipeline,
};
use tensogram_encodings::simple_packing;

/// The number of values of the payloads decoded with a wrong count.
const N: usize = 4096;

/// What the stream of a codec tells about the number of values it holds.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Records {
    /// Another count is a decoded size mismatch.
    Size,
    /// szip does not record its length: a stream decoded with fewer values
    /// gives the first of them; with more, it runs out.
    Szip,
}

#[derive(Clone, Copy)]
struct Codec {
    name: &'static str,
    records: Records,
    /// The smallest difference in the number of values that always shows:
    /// a byte of bits, an szip block, a ZFP block, or, where a ZFP block of
    /// zeros takes one bit, the 64 blocks of a stream word.
    step: usize,
    /// Bytes per element, `0` for bitmask.
    width: usize,
    /// Bits of a `simple_packing` value, or `0` for no encoding.
    packed_bits: u32,
    shuffled: bool,
    backend: CompressionBackend,
    compression: fn() -> CompressionType,
}

impl Codec {
    fn new(name: &'static str, width: usize, compression: fn() -> CompressionType) -> Self {
        Self {
            name,
            records: Records::Size,
            step: 1,
            width,
            packed_bits: 0,
            shuffled: false,
            backend: CompressionBackend::Ffi,
            compression,
        }
    }

    fn data(&self, n: usize) -> Vec<u8> {
        match self.width {
            0 => (0..n.div_ceil(8)).map(|i| (i / 5) as u8).collect(),
            8 => (0..n)
                .flat_map(|i| (250.0 + (i as f64 * 0.013).sin() * 30.0).to_ne_bytes())
                .collect(),
            _ => (0..n as u32)
                .flat_map(|i| (i % 977 * 3).to_ne_bytes())
                .collect(),
        }
    }

    /// The configuration that writes `data`, holding `n` values.
    fn config(&self, data: &[u8], n: usize) -> PipelineConfig {
        let encoding = if self.packed_bits == 0 {
            EncodingType::None
        } else {
            let values: Vec<f64> = data
                .chunks_exact(8)
                .map(|c| f64::from_ne_bytes(c.try_into().unwrap()))
                .collect();
            EncodingType::SimplePacking(
                simple_packing::compute_params(&values, self.packed_bits, 0).unwrap(),
            )
        };
        PipelineConfig {
            encoding,
            filter: if self.shuffled {
                FilterType::Shuffle {
                    element_size: self.width,
                }
            } else {
                FilterType::None
            },
            compression: (self.compression)(),
            num_values: n,
            byte_order: ByteOrder::native(),
            dtype_byte_width: self.width,
            swap_unit_size: self.width,
            compression_backend: self.backend,
            intra_codec_threads: 0,
            compute_hash: false,
        }
    }

    /// Encode `n` values: the payload, its block offsets and the
    /// configuration that wrote it.
    fn encode(&self, n: usize) -> (Vec<u8>, Vec<u64>, PipelineConfig) {
        let data = self.data(n);
        let config = self.config(&data, n);
        let encoded = encode_pipeline(&data, &config)
            .unwrap_or_else(|e| panic!("{}: encode {n}: {e}", self.name));
        (
            encoded.encoded_bytes,
            encoded.block_offsets.unwrap_or_default(),
            config,
        )
    }

    /// Bytes the decoder returns for `n` values.
    fn decoded_len(&self, n: usize) -> usize {
        match (self.packed_bits, self.width) {
            (0, 0) => n.div_ceil(8),
            (0, width) => n * width,
            _ => n * 8,
        }
    }
}

fn codecs() -> Vec<Codec> {
    #[allow(unused_mut)]
    let mut codecs = vec![
        Codec {
            shuffled: true,
            ..Codec::new("shuffle", 4, || CompressionType::None)
        },
        Codec {
            step: 8,
            ..Codec::new("rle", 0, || CompressionType::Rle)
        },
        Codec {
            step: 8,
            ..Codec::new("roaring", 0, || CompressionType::Roaring)
        },
    ];
    #[cfg(feature = "lz4")]
    {
        let lz4 = Codec::new("lz4", 4, || CompressionType::Lz4);
        codecs.push(lz4);
        codecs.push(Codec {
            name: "simple_packing+lz4",
            width: 8,
            packed_bits: 16,
            ..lz4
        });
    }
    #[cfg(any(feature = "zstd", feature = "zstd-pure"))]
    {
        let zstd = Codec::new("zstd", 4, || CompressionType::Zstd { level: 3 });
        let mut backends = Vec::new();
        #[cfg(feature = "zstd")]
        backends.push(zstd);
        #[cfg(feature = "zstd-pure")]
        backends.push(Codec {
            name: "zstd-pure",
            backend: CompressionBackend::Pure,
            ..zstd
        });
        for codec in backends {
            codecs.push(codec);
            codecs.push(Codec {
                width: 8,
                packed_bits: 16,
                ..codec
            });
        }
    }
    #[cfg(feature = "blosc2")]
    {
        let blosc2 = Codec::new("blosc2", 4, || CompressionType::Blosc2 {
            codec: tensogram_encodings::Blosc2Codec::Lz4,
            clevel: 5,
            typesize: 4,
        });
        codecs.push(blosc2);
        codecs.push(Codec {
            name: "simple_packing+blosc2",
            width: 8,
            packed_bits: 16,
            ..blosc2
        });
    }
    #[cfg(any(feature = "szip", feature = "szip-pure"))]
    {
        let szip = Codec {
            records: Records::Szip,
            step: 16,
            ..Codec::new("szip", 4, || CompressionType::Szip {
                rsi: 128,
                block_size: 16,
                flags: 8,
                bits_per_sample: 32,
            })
        };
        let packed = Codec {
            name: "simple_packing+szip",
            width: 8,
            packed_bits: 16,
            compression: || CompressionType::Szip {
                rsi: 128,
                block_size: 16,
                flags: 8,
                bits_per_sample: 16,
            },
            ..szip
        };
        #[cfg(feature = "szip")]
        codecs.extend([szip, packed]);
        #[cfg(feature = "szip-pure")]
        codecs.extend([szip, packed].map(|codec| Codec {
            backend: CompressionBackend::Pure,
            ..codec
        }));
    }
    #[cfg(feature = "zfp")]
    codecs.extend([
        Codec {
            step: 4,
            ..Codec::new("zfp-rate", 8, || CompressionType::Zfp {
                mode: tensogram_encodings::ZfpMode::FixedRate { rate: 16.0 },
            })
        },
        Codec {
            step: 256,
            ..Codec::new("zfp-precision", 8, || CompressionType::Zfp {
                mode: tensogram_encodings::ZfpMode::FixedPrecision { precision: 24 },
            })
        },
        Codec {
            step: 256,
            ..Codec::new("zfp-accuracy", 8, || CompressionType::Zfp {
                mode: tensogram_encodings::ZfpMode::FixedAccuracy { tolerance: 1e-6 },
            })
        },
    ]);
    #[cfg(feature = "sz3")]
    codecs.push(Codec::new("sz3", 8, || CompressionType::Sz3 {
        error_bound: tensogram_encodings::Sz3ErrorBound::Absolute(1e-4),
    }));
    codecs
}

#[test]
fn valid_payloads_of_every_length_decode() {
    for codec in codecs() {
        for n in [0, 1, 2, 3, 5, 7, 8, 9, 63, 100, 2048, 2049, N, 70_001] {
            // SZ3 has no dimension of length one.
            if codec.name == "sz3" && n == 1 {
                continue;
            }
            let (payload, _, config) = codec.encode(n);
            let decoded = decode_pipeline(&payload, &config, true).unwrap_or_else(|e| {
                panic!("{} ({:?}), {n} values: {e}", codec.name, codec.backend)
            });
            assert_eq!(
                decoded.len(),
                codec.decoded_len(n),
                "{}, {n} values",
                codec.name
            );
        }
    }
}

#[test]
fn a_payload_with_more_values_than_the_descriptor_says_is_refused() {
    let mut failures = Vec::new();
    for codec in codecs() {
        let (payload, _, written) = codec.encode(N);
        for n in [0, 1, N - 1000, N - codec.step] {
            let config = PipelineConfig {
                num_values: n,
                ..written.clone()
            };
            let context = format!("{} ({:?}), {n} of {N} values", codec.name, codec.backend);
            match (codec.records, decode_pipeline(&payload, &config, true)) {
                (Records::Size, Err(e)) => {
                    if !e.to_string().contains("decoded size mismatch") {
                        failures.push(format!("{context}: other error: {e}"));
                    }
                }
                (Records::Size, Ok(out)) => {
                    failures.push(format!("{context}: decoded {} bytes", out.len()));
                }
                // No record of the length: never more than asked for.
                (Records::Szip, Ok(out)) => {
                    if out.len() != codec.decoded_len(n) {
                        failures.push(format!("{context}: decoded {} bytes", out.len()));
                    }
                }
                (Records::Szip, Err(_)) => {}
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_payload_with_fewer_values_than_the_descriptor_says_is_refused() {
    let mut failures = Vec::new();
    for codec in codecs() {
        let (payload, _, written) = codec.encode(N);
        for n in [N + codec.step, N + 1000, 4 * N] {
            let config = PipelineConfig {
                num_values: n,
                ..written.clone()
            };
            let context = format!("{} ({:?}), {n} of {N} values", codec.name, codec.backend);
            match decode_pipeline(&payload, &config, true) {
                Err(e) => {
                    if codec.records == Records::Size
                        && !e.to_string().contains("decoded size mismatch")
                    {
                        failures.push(format!("{context}: other error: {e}"));
                    }
                }
                Ok(out) => failures.push(format!("{context}: decoded {} bytes", out.len())),
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Partial reads of the codecs that have random access and record their
/// length, or whose stream shows it.
#[test]
fn partial_reads_refuse_a_payload_of_another_size() {
    let mut failures = Vec::new();
    for codec in codecs() {
        if !(codec.name.ends_with("blosc2") || codec.name.starts_with("zfp")) {
            continue;
        }
        let (payload, offsets, written) = codec.encode(N);
        let whole = decode_pipeline(&payload, &written, true).unwrap();
        let width = codec.decoded_len(1);
        let part = decode_range_pipeline(&payload, &written, &offsets, 100, 16, true).unwrap();
        assert!(part == whole[100 * width..116 * width], "{}", codec.name);

        for n in [N - 1000, N - codec.step, N + codec.step, N + 1000] {
            let config = PipelineConfig {
                num_values: n,
                ..written.clone()
            };
            let context = format!("{}, {n} of {N} values", codec.name);
            match decode_range_pipeline(&payload, &config, &offsets, 100, 16, true) {
                Err(e) if e.to_string().contains("decoded size mismatch") => {}
                Err(e) => failures.push(format!("{context}: other error: {e}")),
                Ok(out) => failures.push(format!("{context}: read {} bytes", out.len())),
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Whatever follows the values in a payload is part of it: a stream of
/// another size is refused.
#[cfg(feature = "zfp")]
#[test]
fn zfp_refuses_bytes_after_the_last_value() {
    for codec in codecs().into_iter().filter(|c| c.name.starts_with("zfp")) {
        let (mut payload, _, config) = codec.encode(N);
        payload.extend([0; 8]);
        let error = decode_pipeline(&payload, &config, true)
            .map(|out| out.len())
            .expect_err("eight more bytes")
            .to_string();
        assert!(
            error.contains("decoded size mismatch"),
            "{}: {error}",
            codec.name
        );
    }
}

/// LZ4 payloads start with their decoded size, which nothing vouches for.
#[cfg(feature = "lz4")]
#[test]
fn lz4_size_prefix_is_compared_before_it_is_used() {
    let codec = Codec::new("lz4", 4, || CompressionType::Lz4);
    let (payload, _, config) = codec.encode(16);
    for prefix in [u32::MAX, 0, 63, 65] {
        let mut damaged = payload.clone();
        damaged[..4].copy_from_slice(&prefix.to_le_bytes());
        let error = decode_pipeline(&damaged, &config, true)
            .map(|out| out.len())
            .expect_err("damaged prefix")
            .to_string();
        assert!(error.contains("decoded size mismatch"), "{prefix}: {error}");
    }
    // A right prefix before a block that stops early.
    let mut short = vec![64, 0, 0, 0];
    short.extend(&lz4_flex::block::compress(&[7; 40]));
    let error = decode_pipeline(&short, &config, true)
        .map(|out| out.len())
        .expect_err("short block")
        .to_string();
    assert!(error.contains("decoded size mismatch"), "{error}");
}

/// RLE and Roaring payloads start with their number of bits.
#[test]
fn bit_count_prefix_is_compared_before_it_is_used() {
    for codec in codecs()
        .into_iter()
        .filter(|c| c.name == "rle" || c.name == "roaring")
    {
        let (payload, _, config) = codec.encode(64);
        for prefix in [u32::MAX, 0, 56, 72] {
            let mut damaged = payload.clone();
            damaged[..4].copy_from_slice(&prefix.to_be_bytes());
            let error = decode_pipeline(&damaged, &config, true)
                .map(|out| out.len())
                .expect_err("damaged prefix")
                .to_string();
            assert!(
                error.contains("decoded size mismatch"),
                "{}, {prefix}: {error}",
                codec.name
            );
        }
    }
}

/// A zstd payload may be several frames, and may hold skippable ones; both
/// libraries read them all.
#[cfg(any(feature = "zstd", feature = "zstd-pure"))]
#[test]
fn zstd_payloads_of_several_frames_decode() {
    let data: Vec<u8> = (0..400_000_u32).flat_map(|i| i.to_le_bytes()).collect();
    let n = data.len() / 4;
    // A skippable frame: magic number, length, content.
    let skippable = [0x50, 0x2A, 0x4D, 0x18, 3, 0, 0, 0, 1, 2, 3];

    for codec in codecs().into_iter().filter(|c| c.name.starts_with("zstd")) {
        if codec.packed_bits != 0 {
            continue;
        }
        let config = codec.config(&[], n);
        let frame = |part: &[u8]| {
            encode_pipeline(part, &codec.config(&[], part.len() / 4))
                .unwrap()
                .encoded_bytes
        };
        let (head, tail) = data.split_at(1_000_000);
        let mut payload = skippable.to_vec();
        payload.extend(frame(head));
        payload.extend(skippable);
        payload.extend(frame(&[]));
        payload.extend(frame(tail));
        payload.extend(skippable);

        let decoded = decode_pipeline(&payload, &config, false)
            .unwrap_or_else(|e| panic!("{}: {e}", codec.name));
        assert!(decoded == data, "{}: bytes differ", codec.name);

        for wrong in [n - 1, n + 1, head.len() / 4, 0] {
            let config = codec.config(&[], wrong);
            let error = decode_pipeline(&payload, &config, false)
                .map(|out| out.len())
                .expect_err("another size")
                .to_string();
            assert!(
                error.contains("decoded size mismatch"),
                "{}, {wrong}: {error}",
                codec.name
            );
        }
        // Bytes that are no frame are not ignored.
        payload.extend([1, 2, 3, 4, 5]);
        assert!(
            decode_pipeline(&payload, &config, false).is_err(),
            "{}",
            codec.name
        );
    }
}

/// The masks of NaN and infinity have their own decoders, told the number of
/// elements by the descriptor.
mod masks {
    use tensogram_encodings::bitmask::{Bitmask, MaskError, codecs, rle, roaring};

    const BITS: usize = 4096;

    type Decode = fn(&[u8], usize) -> Result<Bitmask, MaskError>;

    fn blobs() -> Vec<(&'static str, Vec<u8>, Decode)> {
        let bits: Vec<bool> = (0..BITS).map(|i| i % 97 < 13).collect();
        #[allow(unused_mut)]
        let mut blobs: Vec<(&'static str, Vec<u8>, Decode)> = vec![
            (
                "none",
                codecs::encode_none(&bits).unwrap(),
                codecs::decode_none,
            ),
            ("rle", rle::encode(&bits), rle::decode),
        ];
        #[cfg(feature = "lz4")]
        blobs.push((
            "lz4",
            codecs::encode_lz4(&bits).unwrap(),
            codecs::decode_lz4,
        ));
        #[cfg(feature = "zstd")]
        blobs.push((
            "zstd",
            codecs::encode_zstd(&bits, None).unwrap(),
            codecs::decode_zstd,
        ));
        #[cfg(feature = "blosc2")]
        blobs.push((
            "blosc2",
            codecs::encode_blosc2(&bits, tensogram_encodings::Blosc2Codec::Lz4, 5).unwrap(),
            codecs::decode_blosc2,
        ));
        blobs
    }

    #[test]
    fn a_mask_of_another_size_is_refused() {
        for (name, blob, decode) in blobs() {
            assert_eq!(decode(&blob, BITS).unwrap().len(), BITS, "{name}");
            for n in [0, 8, BITS - 8, BITS + 8, 1000 * BITS] {
                assert!(decode(&blob, n).is_err(), "{name}, {n} of {BITS} bits");
            }
        }
    }

    /// A Roaring mask lists the set positions, not its length: only a
    /// position past the last element shows a difference.
    #[test]
    fn a_roaring_mask_refuses_positions_past_the_last_element() {
        let bits: Vec<bool> = (0..BITS).map(|i| i % 97 < 13).collect();
        let blob = roaring::encode(&bits).unwrap();
        assert_eq!(roaring::decode(&blob, BITS).unwrap(), bits);
        assert!(roaring::decode(&blob, BITS - 64).is_err());
    }

    #[cfg(feature = "lz4")]
    #[test]
    fn lz4_mask_prefix_is_compared_before_it_is_used() {
        let mut blob = codecs::encode_lz4(&[true; 64]).unwrap();
        blob[..4].copy_from_slice(&u32::MAX.to_le_bytes());
        let error = codecs::decode_lz4(&blob, 64).unwrap_err().to_string();
        assert!(error.contains("decoded size mismatch"), "{error}");
    }
}
