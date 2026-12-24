# tensogram reshuffle

Reshuffle frames: move footer frames to header position.

## Usage

```bash
tensogram reshuffle --output <OUTPUT> <INPUT>
```

## Options

| Option | Description |
|---|---|
| `-o, --output <OUTPUT>` | Output file |
| `-h, --help` | Print help |

## Description

Converts streaming-mode messages (footer-based index and hash frames) into random-access-mode messages (header-based index and hash frames).

This is a decode → re-encode operation: index and hash information moves in front of the data objects, enabling efficient random access. Keep in mind:

- With a lossless pipeline the values come back unchanged. Data compressed with a lossy codec (`zfp`, `sz3`) is compressed a second time, so its values can change slightly.
- Data with NaN or Inf needs `--allow-nan` / `--allow-inf`, or the command fails.
- The provenance (`_reserved_`: time, uuid, encoder) is that of the rewrite.

The messages written have no preceder frames and their `PRECEDER_METADATA` flag is clear. This is how to repair a stream of version 0.24.0 or earlier that `tensogram validate` reports with a [`flag_mismatch` error](../format/wire-format.md#preceder-metadata-frame). Per-object metadata stays.

Because every object is encoded again, `reshuffle` also repairs the `szip_block_offsets` of files written by releases up to 0.24.0 (see [Partial reads of older szip files](../edge-cases.md#partial-reads-of-older-szip-files)).

## Examples

```bash
tensogram reshuffle streamed.tgm -o random_access.tgm
```
