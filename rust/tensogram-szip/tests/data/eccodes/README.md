# CCSDS streams made by ecCodes

Three streams that ecCodes wrote as CCSDS packing from real forecast fields,
with the samples that each of them codes.  `tests/eccodes_streams.rs` reads
them.

Each of them starts a reference sample interval with a Second Extension block.
The pure Rust decoder of tensogram 0.24.0 and earlier read such a block wrongly.

## Files

`NAME.ccsds` is the data of section 7 of a GRIB2 message, without its 5-byte
header.  `NAME.samples` holds the integers that the stream codes, as the decoder
returns them with these flags: one sample in 1 byte (8 bits) or 2 bytes (12 and
16 bits), most significant byte first.

All three have block size 32, reference sample interval 128 blocks and flags 14
(`AEC_DATA_3BYTE`, `AEC_DATA_MSB`, `AEC_DATA_PREPROCESS`), the settings of
ecCodes.

| Name | Bits | Samples | Stream bytes | Field | Values of the field | Wrong in 0.24.0 |
|------|------|---------|--------------|-------|---------------------|-----------------|
| `r850_8bit` | 8 | 6144 | 1571 | `r` at 850 hPa, 2024-01-01 00 UTC | 4096 to 10239 | 19 |
| `gh300_12bit` | 12 | 8190 | 4455 | `gh` at 300 hPa, 2024-01-01 00 UTC | 22784 to 30973 | 3160 |
| `tprate_16bit` | 16 | 6144 | 6833 | `tprate` at the surface, 2025-09-12 12 UTC | 434176 to 440319 | 2 |

"Values of the field" counts from 0 in the order of the GRIB message.

## Where the samples come from

Not from our decoder.  ecCodes 2.50.2 decompressed each of its own messages with
libaec, and `make_streams.py` turned the values that it returned back into the
integers of the packing: `(value * 10^D - R) / 2^E`.

## Data and licence

The fields are ECMWF open data, step 0 of the `oper` forecasts, published under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Copyright European Centre for Medium-Range Weather Forecasts (ECMWF), source
<https://www.ecmwf.int/en/forecasts/datasets/open-data>.  ECMWF does not accept
any liability for errors or omissions in the data.

Changes made here: pieces of consecutive values were cut from the fields and
packed again by ecCodes, at the number of bits of the field, so reference value
and scale factors are those of the piece.

## Making the files again

Fetch the two source files: the first ten messages of one forecast (0.4 degree
grid) and the `tprate` message of another (0.25 degree grid).

```sh
curl -r 0-2014942 -o levels.grib2 \
  https://storage.googleapis.com/ecmwf-open-data/20240101/00z/0p4-beta/oper/20240101000000-0h-oper-fc.grib2
curl -r 58651591-59356233 -o tprate.grib2 \
  https://storage.googleapis.com/ecmwf-open-data/20250912/12z/ifs/0p25/oper/20250912120000-0h-oper-fc.grib2
```

Then, with the Python packages `eccodes` and `numpy`:

```sh
python make_streams.py levels.grib2 tprate.grib2
```

It writes the six files beside itself and prints the settings of each stream.
Another version of ecCodes or libaec may code the same samples in other bytes.
Check then that the tests still pass: they fail when a stream no longer starts
with a Second Extension block.
