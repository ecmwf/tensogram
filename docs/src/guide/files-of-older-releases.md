# Check data from 0.24.0 and earlier

Releases up to 0.24.0 had errors that stored wrong values, lost data, or returned
wrong values, without an error message. This page helps you find out whether you
are concerned. The
[CHANGELOG](https://github.com/ecmwf/tensogram/blob/main/CHANGELOG.md) has the
details of each point.

**No compression method rules these errors out by itself.** Look at how you
passed the arrays, how you encoded them, and how you read them.
`tensogram validate` finds some of these errors, among them the cases marked
below. It cannot know which values you meant to store.

> Files written by releases up to 0.16.1 use an older wire format, which this
> release does not read. Read them with a release of their time. The commands on
> this page are for files of 0.17.0 and later.

## Start with these questions

1. Did you write from **Python** with transposed or Fortran-ordered arrays?
2. Did you use **`szip`** together with `simple_packing`, write 32-bit data with
   `szip` from TypeScript or with the pure Rust library, or read **parts** of
   `szip` data?
3. Did you use **`zfp`** or **`sz3`** with anything but plain `float64` data?
4. Did you write with **`tensogram-zarr`**?
5. Did you open files with **several messages** in xarray or earthkit?
6. Did you set **`byte_order`** yourself?
7. Did you import **NetCDF** variables with `scale_factor` or `add_offset`?
8. Did you read `szip` data in a **browser**, with Node.js (the npm package), in
   **Tensoscope** or with the **pure Rust library**?

9. Did you convert **GRIB** files (with releases up to 0.25.0)?

If every answer is no, look at the rarer cases and at the table of reading errors
below.

## The stored data may be wrong or incomplete

Compare the file with its source. "Write again" means from the source.

| What you did | What happened | What to do |
|---|---|---|
| Python: wrote an array whose memory is in Fortran order and not also in C order (`a.T`, `np.asfortranarray(a)`, some results of Fortran libraries) | values, and NaN or Inf masks, in the wrong places | `x.ravel().reshape(shape_of_the_array, order="F")` restores the array `x` that you read. Use it only if you know that the array was concerned: it scrambles correct data |
| Python or TypeScript: declared a `byte_order` that is not the machine's (usually `"big"`) for an ordinary array | wrong values | The CHANGELOG has the repair for `encoding: "none"` with lossless compression. `simple_packing`: write again. `zfp`, `sz3`: the values are right, except those that were taken for NaN or Inf by mistake; with `zfp`, real NaN and Inf also damage values near them |
| `simple_packing` with `szip`, at a bit count other than 0, 8, 16, 24 or 32 | wrong values | Write again. **`validate` reports it**, and the values can no longer be read |
| `zfp` or `sz3` with another type than `float64`, with an encoding, or with a filter | wrong values | Write again. **`validate` reports it**, and the values can no longer be read. If the source is lost, an older release may still read some of them: check the values |
| `szip` with 32-bit samples (packed, `int32`, `uint32`, `float32`) written from TypeScript or with the pure Rust library | wrong values where the data do not compress | Compare with the source |
| NetCDF import of variables with `scale_factor` or `add_offset` | scale and offset of byte or unsigned types ignored, missing points scaled as data, valid 64-bit integers taken for missing points, or unsigned values read as negative. With `--cf`, the valid range stayed in packed units | Convert again |
| GRIB conversion, up to 0.25.0, of a message that holds several fields (such as u and v) | only the first field was converted | Convert again |
| GRIB conversion, up to 0.25.0, of fields with missing points | the missing points were stored as `9999`, not marked as missing | Convert again |
| `to-grib`, up to 0.25.0, of fields on pressure levels or of ensemble members | pressure levels came back as level 0, and the member number was lost | Convert the GRIB source again, then run `to-grib` again |
| `tensogram-zarr`: wrote arrays that hold only their fill value, arrays never written, scalars, an array at the root, arrays with another chunk key encoding (`.` or `v2`), or Zarr format 2 | not in the file | Check that every array is there; write again |
| `tensogram-zarr`: used compression, filters, `transpose`, another byte order, uneven chunks, several chunks of which only one was written, or a resized array | compressed bytes stored as values, or values in the wrong places | Compare the values, not only the names. The CHANGELOG has a repair for simple cases |
| `tensogram-zarr`: changed existing arrays in mode `a`, wrote to a deleted array, after `close()` or from other processes, or did not close the store | changes lost | Compare with what you meant to write |
| `tensogram-zarr`: set attributes on a group without arrays or on nested groups, attributes with names that the store uses itself, or `dimension_names` | lost | Check them; write again |

### Rarer cases

| What you did | What happened | What to do |
|---|---|---|
| Python or TypeScript: passed an array of multi-byte elements whose size differs from that of the descriptor's `dtype` (three `int32` as twelve `uint8`) | bytes taken as other elements | Write again |
| Python: passed a buffer (`memoryview`, `array.array`) of wider integers as `uint8`, or a wider integer array as data that is already encoded | one byte for each element | Compare with the bytes you meant; write again |
| Python: integers below -2⁶³ or above 2⁶³ - 1 in metadata or parameters | could be rounded to floating point | Compare with the source; write again |
| `zfp` or `sz3` with bytes in the other order than the machine's, declared as such | wrong values | Write again |
| `szip_flags` containing 16 or 32 | possibly wrong values | Write again. **`validate` reports it** |
| `simple_packing` with more than 0 bits and scale factors outside the accepted ranges, a combined step that is zero or infinite, or values that overflow `float64` | the reference value, infinity or NaN instead of the data | Write again. **`validate` reports it** |
| wrote or read more than 512 MiB of packed `simple_packing` data in WebAssembly or on a 32-bit system | some values at wrong positions | If written there, compare with the source. If only read there, read again |
| Streams with more metadata entries than objects | the surplus was dropped | Add the metadata again |
| Fortran: text with a NUL character | cut off there | Write again |

## The file may be right, but what you read was wrong

Read the data again with this release, and repeat what you computed from it. If
damage could have gone unnoticed, run `tensogram validate` first, and replace a
damaged file by a sound copy.

| What you did | What happened |
|---|---|
| Read a **part** of an `szip` object: `decode_range`, or a selection in xarray or dask | wrong values, mostly in fields with constant areas, such as precipitation |
| Opened several messages as one xarray Dataset (`merge_objects=True`), or used `to_xarray()` of earthkit | only the first message or the first Dataset |
| Opened objects with the same name, or with dimension names that did not agree, in xarray | objects missing, or a wrong coordinate |
| Opened objects in xarray whose distinguishing keys changed together (an index and its label), or messages that repeat a coordinate with other values | objects missing, or the first coordinate used for all |
| Read `szip` data with the npm package, in Tensoscope or with the pure Rust library | Some values could be wrong, especially in 8-bit and shuffled data. Packed 16-bit data and plain 16-bit or 32-bit integers can also be affected. In our tests, up to 2.1 % of the values were wrong; a user reported up to 1.18 % for packed 16-bit fields. With `shuffle`, single errors could be far larger than the range of the field; without it, the largest error we measured was 7.2 % of that range. Signed samples can also be affected |
| Looked at fields in Tensoscope | the picture or the value of another field, level or step could stay |
| Read parts of remote data with NaN or Inf | zero instead of NaN or Inf |
| Used `verify_hash` with ranges, object iterators, masked data or lazy xarray reads | not checked: damage could go unnoticed |
| TypeScript: used `verifyHash` with `messageObject` or `messageObjectBatch` over HTTP | not checked: damage could go unnoticed |
| TypeScript: read from a server that answers range requests wrongly | bytes of another part of the file |
| TypeScript: used `nativeByteOrder: false` | ignored in some calls |
| C++: used `restore_non_finite = false` | ignored in some calls |
| Read only the metadata of streams, or filtered them with `tensogram copy`, `set` or `ls` | no objects listed, so filters did not match |
| Read a range beyond the end of an array, or damaged compressed data | bytes that are not values, or another number of values |

xarray still shows only one of several objects that nothing tells apart. It now
says so in a warning that names the others.

## Look into a file

```bash
tensogram validate FILE.tgm
```

This checks structure, metadata and integrity. Do not add `--quick` or
`--checksum` here: they skip the checks that find the cases above.

To see how each object is stored, and which release wrote the message:

```python
import tensogram

with open("FILE.tgm", "rb") as f:
    data = f.read()
for start, length in tensogram.scan(data):
    meta, descriptors = tensogram.decode_descriptors(data[start:start + length])
    print(meta.reserved.get("encoder", {}).get("version"))
    for d in descriptors:
        print(" ", d.dtype, d.byte_order, d.encoding, d.filter, d.compression, d.params)
```

The version is that of the release which wrote the message last. If a file was
rewritten, the errors of the first release can still be in it.

## Make old szip files fast again

This release reads parts of sound old `szip` files correctly, but more slowly
than parts of new ones. `validate` warns about wrong positions
(`szip_block_offsets_wrong`). This command writes the file anew:

```bash
tensogram reshuffle OLD.tgm -o NEW.tgm
```

Keep the old file until you have checked the new one. `reshuffle` does not bring
back values that were lost when the file was written, and it cannot rewrite
objects that this release refuses to read. It compresses `zfp` and
`sz3` data a second time, which can change values slightly, and it needs
`--allow-nan` or `--allow-inf` for data with NaN or Inf.
