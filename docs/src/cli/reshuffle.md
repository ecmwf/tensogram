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

This is a decode → re-encode operation. The values are not modified by lossless codecs, `szip` or `simple_packing`; the frame layout changes so that index and hash information appears before the data objects, enabling efficient random access. Objects compressed with a lossy codec (`zfp`, `sz3`) are compressed again. For files with NaN or Infinity masks, add `--allow-nan` and `--allow-inf`.

Because every object is encoded again, `reshuffle` also repairs the `szip_block_offsets` of files written by releases up to 0.24.0 (see [Partial reads of older szip files](../edge-cases.md#partial-reads-of-older-szip-files)).

## Examples

```bash
tensogram reshuffle streamed.tgm -o random_access.tgm
```
