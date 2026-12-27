# Zarr v3 Backend

The `tensogram-zarr` package implements a [Zarr v3 Store](https://zarr.readthedocs.io/en/stable/user-guide/stores.html) backed by `.tgm` files. This lets you read and write Tensogram data through the standard Zarr Python API.

## Installation

```bash
uv venv .venv && source .venv/bin/activate   # if not already in a virtualenv
uv pip install tensogram-zarr
```

Requires `zarr >= 3.1.3`, `tensogram`, and `numpy`.

## Reading a .tgm file through Zarr

```python
import zarr
from tensogram_zarr import TensogramStore

# Open existing .tgm file as a read-only Zarr store
store = TensogramStore.open_tgm("data.tgm")
root = zarr.open_group(store=store, mode="r")

# Browse available arrays
for name, arr in root.members():
    print(f"{name}: shape={arr.shape}, dtype={arr.dtype}")

# Read an array (decoded eagerly at store open, served from memory)
temperature = root["2t"][:]
print(temperature.shape, temperature.mean())

# Access group-level metadata (from GlobalMetadata _extra_)
# The example below shows a MARS namespace; the attributes dict reflects
# whatever namespaces the producer put in the message's GlobalMetadata.
print(root.attrs["mars"])  # {'class': 'od', 'type': 'fc', ...}
```

## How the mapping works

Each `.tgm` message maps to a Zarr group:

```
zarr.json                     # root group ← GlobalMetadata
temperature/zarr.json         # array metadata ← DataObjectDescriptor
temperature/c/0/0             # chunk data ← decoded object payload
obs/zarr.json                 # a group that a nested array is in
obs/pressure/zarr.json        # a nested array
obs/pressure/c/0/0            # its chunk data
```

```mermaid
graph LR
    TGM[".tgm file"] --> GM["GlobalMetadata"]
    TGM --> OBJ1["Object 0: temperature"]
    TGM --> OBJ2["Object 1: pressure"]
    
    GM --> GZJ["zarr.json (group)"]
    OBJ1 --> AZJ1["temperature/zarr.json"]
    OBJ1 --> CHK1["temperature/c/0/0"]
    OBJ2 --> AZJ2["pressure/zarr.json"]
    OBJ2 --> CHK2["pressure/c/0/0"]
```

Key design decisions:

- Each TGM data object becomes **one Zarr array** with a **single chunk** (chunk shape = array shape)
- An array written through the store is read back under the path it was written with
- Other objects are named from their metadata via a default lookup path (`name`, `mars.param`, `param`, `mars.shortName`, `shortName`), or a custom dot-path you supply
- TGM encoding metadata is preserved in Zarr array attributes under `_tensogram_*` keys
- Duplicate variable names get a numeric suffix (`field`, `field_1`)

## Variable naming

The store names each object by the first of these that it has:

1. the `variable_key` you supply (see below), if any
2. `base[i]["_tensogram_path"]`, the [path the array was written under](#the-path-of-an-array)
3. `name`
4. `mars.param`
5. `param`
6. `mars.shortName`
7. `shortName`
8. `object_<index>`

The lookup of items 1 and 3 to 7 runs against a **shallow root-key merge** of `meta.base[i]`
and `desc.params` (matching the xarray backend's long-standing
behaviour): for each top-level key, `meta.base[i]` wins if present,
otherwise `desc.params` fills in.  Nested dicts are *not* deep-merged,
so a `base[i]` entry with `{"mars": {"levtype": "sfc"}}` entirely
shadows a `desc.params["mars"]` with `{"param": "2t"}`; no `mars.param`
from the descriptor survives that case.  After merging, the priority
chain above is applied to the combined dict, so a higher-priority key
from either source beats a lower-priority one.

You can override with any dot-path, including non-MARS vocabularies.
It names the objects that have it, also those that have a stored path;
the others are named as without it:

```python
# Weather pipeline using MARS
store = TensogramStore.open_tgm("weather.tgm", variable_key="mars.param")

# Neuroimaging pipeline using BIDS
store = TensogramStore.open_tgm("scans.tgm", variable_key="bids.task")

# Custom vocabulary
store = TensogramStore.open_tgm("data.tgm", variable_key="product.name")
```

### Common pitfall: `name` in the descriptor dict

Application metadata belongs in `meta["base"][i]`, not in the descriptor:

```python
# ✗ Avoid — triggers a UserWarning; works via fallback but is not canonical
desc = {"type": "ntensor", "shape": [10, 8], "dtype": "float32",
        "name": "temperature"}  # ← goes into desc.params, flagged
tensogram.encode({}, [(desc, data)])

# ✓ Canonical — the simplest form
meta = { "base": [{"name": "temperature"}]}
desc = {"type": "ntensor", "shape": [10, 8], "dtype": "float32"}
tensogram.encode(meta, [(desc, data)])
```

The descriptor fallback exists so files produced by the ✗ form still
surface the correct names in zarr (and xarray); the write-side warning
exists so the mistake is visible at the time it's made.
See [issue #67](https://github.com/ecmwf/tensogram/issues/67).

## The path of an array

The store writes the path of every array, such as `temperature` or
`obs/pressure`, into its `base[i]` entry as `_tensogram_path`: a CBOR text
string, the names of the groups and of the array separated by `/`. Reading, the
store puts the array under that path and makes the groups it is in. The path is
not an attribute of the array. A `name` attribute stays what it is and does not
rename the array:

```python
import os
import tempfile

import numpy as np
import tensogram
import zarr
from tensogram_zarr import TensogramStore

path = os.path.join(tempfile.mkdtemp(), "names.tgm")
with TensogramStore(path, mode="w") as store:
    root = zarr.open_group(store=store, mode="w")
    root.create_array("obs/temperature", data=np.zeros(3), attributes={"name": "t2m"})

with TensogramStore(path) as store:
    root = zarr.open_group(store=store, mode="r")
    array = root["obs/temperature"]
    assert array.attrs["name"] == "t2m"
    assert "_tensogram_path" not in array.attrs

with tensogram.TensogramFile.open(path) as f:
    meta, _ = tensogram.decode_descriptors(f.read_message(0))
assert meta.base[0]["_tensogram_path"] == "obs/temperature"
```

Other programs can use the key: read it to find the arrays of the store, or
write it in `base[i]` to choose where an object appears. A path has no empty
name (so no leading, trailing or doubled `/`), no `.` or `..`, and no
backslash. It has at most 32 names and 1024 bytes of UTF-8. A
`_tensogram_path` that is not such a text is ignored with a `WARNING` log, and
the object is named from its other metadata.

**Older files and readers.** Files without `_tensogram_path`, written by
`tensogram-zarr` 0.25.0 and earlier or by other writers, are named from their
metadata. `tensogram-zarr` 0.25.0 reads the values of newer files but does not
know the key: it names the arrays from their metadata, shows `_tensogram_path`
as an attribute, and leaves it out when it writes an array again in mode `"a"`.

## Multi-message files

By default the store reads message 0. Select a different message with `message_index`:

```python
store = TensogramStore.open_tgm("multi.tgm", message_index=2)
```

## Writing a .tgm file through Zarr

```python
import numpy as np
import zarr
from tensogram_zarr import TensogramStore

store = TensogramStore("output.tgm", mode="w")
root = zarr.open_group(store=store, mode="w")

# Create arrays — data is buffered in memory. One chunk per array.
temperature = np.random.rand(100, 200).astype(np.float32)
root.create_array(
    "temperature",
    data=temperature,
    chunks=temperature.shape,
    attributes={"units": "K"},
)
pressure = np.array([1000, 925, 850, 700], dtype=np.float64)
root.create_array(
    "pressure",
    data=pressure,
    chunks=pressure.shape,
    attributes={"_tensogram_compression": "zstd"},
)

# Close flushes to .tgm
store.close()
```

The write path assembles all arrays into a single TGM message when the store is
closed. **Close the store**, or use it in a `with` block: a store that is never
closed writes nothing, and can only log an error.

- **Zarr's codecs** (compressors, filters, sharding) are undone before the values
  are written, so Zarr's defaults work, and they have no effect on the file. To
  compress in the file, set the array attribute `_tensogram_compression`, for
  example `"zstd"` or `"lz4"`.
- **One chunk per array**: pass `chunks=shape` (or one shard, `shards=shape`).
  Zarr's default chunking splits large arrays.
- **Names**: each array is read back under [its path](#the-path-of-an-array), in
  its groups. A group without arrays is not kept.
- **`dimension_names`** are written as the object's `dim_names`, which
  `tensogram-xarray` reads, so `xarray.Dataset.to_zarr` keeps its dimensions.

### Modes

| Store mode | What it does | What raises |
|------------|--------------|-------------|
| `"r"` (default) | Reads one message | Any write. `zarr.open_group(..., mode="r")` works; `"r+"`, `"a"` and `"w"` do not |
| `"w"` | Writes a new file, replacing an existing one when the store closes | What the file cannot hold (below) |
| `"a"` | Adds one message to the file | Changing what the file holds: writing values into, resizing, deleting or replacing its arrays |

The store has no mode `"r+"` of its own. Zarr's `"r+"` on a store in mode `"a"`
follows the rules of `"a"`.

In mode `"a"` the added message holds the arrays created in the session, and
those of the file whose attributes were changed (with their values). Group
attributes are written too, also without arrays. Read it with its
`message_index`. To change values, write a new file.

An append that fails partway is not undone. When an `xarray`
`to_zarr(..., mode="a")` holds new variables and ones that the file has, it
raises, but the new ones can still be added to the file when the store closes
(a `with` block closes it also on an error). Append only new variables.

Consolidated metadata is not kept, in any mode. `xarray.open_zarr` then reads
without it, with a `RuntimeWarning`, and raises with `consolidated=True`: pass
`consolidated=False`.

### What raises

What the file cannot hold is refused, so that no write is lost without an error:

- an array at the root of the store (`zarr.save(store, x)`, or
  `zarr.create_array` without a name);
- attributes of a nested group (the file has one group), and the attribute names
  `base`, `extra`, `_extra_` and `_reserved_`;
- an array name that no [path](#the-path-of-an-array) can hold: more than 32
  names or 1024 bytes of UTF-8, a lone surrogate, or a key with empty names,
  `.`, `..` or backslashes set on the store directly. Zarr itself turns `a//b`,
  `/a/` and `a\b` into `a/b`, `a` and `a/b`, and refuses an empty name, `.` and
  `..`;
- a group or an array inside an array, such as
  `root.create_group("x/c", overwrite=True)` where `x` is an array, also through
  `create_hierarchy`. The values of `x` stay. The whole array can be replaced or
  deleted. (Inside an array there is nothing to delete: `del root["x/c"]` there
  deletes nothing and raises nothing, not even `KeyError`, because the store
  cannot tell it from a deletion that Zarr makes while it replaces `x`);
- `_tensogram_` names, but for `_tensogram_encoding`, `_tensogram_filter` and
  `_tensogram_compression` on arrays. The others are added when a file is read:
  unchanged they are accepted in mode `"a"`, and you leave them out when you copy
  attributes to a new file;
- writing through the handle of a deleted array, and a chunk left outside its
  array by `resize(delete_outside_chunks=False)`;
- chunk grids other than the regular one;
- a write after `close()`;
- pickling a writable store: write from one process (threads are fine);
- chunks smaller than the array, `float16`, `complex` and `bool` arrays, and
  Zarr format 2.

### Arrays without a chunk

Zarr stores no chunk that holds only the array's `fill_value`, and none for an
array that was created and never written. The store writes such an array filled
with its fill value, so every array is there when the file is read. In the file,
and in memory while the store closes, it takes the space of its data. The fill
value itself is not kept: read back, the array has the fill value that the store
gives its dtype (NaN for floating point, 0 for integers).

NaN and infinities are written like other values, and read back as such (a NaN
as the standard NaN).

`float16`, `complex64` and `complex128` arrays can be read but not written, and
`bool` arrays can be neither: closing the store raises `ValueError`.

Only Zarr format 3, the default, can be written. Creating a group or an array
with `zarr_format=2` raises `ValueError`, and no file is written.

## Context manager

```python
with TensogramStore("data.tgm", mode="r") as store:
    root = zarr.open_group(store=store, mode="r")
    data = root["temperature"][:]
# Store automatically closed
```

## Supported data types

| Tensogram dtype | Zarr data_type | NumPy dtype |
|----------------|---------------|-------------|
| `float16`      | `float16`     | `float16`   |
| `float32`      | `float32`     | `float32`   |
| `float64`      | `float64`     | `float64`   |
| `int8`         | `int8`        | `int8`      |
| `int16`        | `int16`       | `int16`     |
| `int32`        | `int32`       | `int32`     |
| `int64`        | `int64`       | `int64`     |
| `uint8`        | `uint8`       | `uint8`     |
| `uint16`       | `uint16`      | `uint16`    |
| `uint32`       | `uint32`      | `uint32`    |
| `uint64`       | `uint64`      | `uint64`    |
| `complex64`    | `complex64`   | `complex64` |
| `complex128`   | `complex128`  | `complex128`|
| `bitmask`      | `uint8`       | `uint8`     |

## Byte range support

The store supports Zarr's `ByteRequest` types for efficient partial reads:

- `RangeByteRequest(start, end)` — read a byte range
- `OffsetByteRequest(offset)` — read from offset to end
- `SuffixByteRequest(suffix)` — read last N bytes

## Comparison with tensogram-xarray

| Feature | `tensogram-zarr` | `tensogram-xarray` |
|---------|------------------|--------------------|
| API level | Low-level (Zarr Store) | High-level (xarray engine) |
| Dimensions | Generic (dim_0, dim_1) | Named (lat, lon, time) |
| Coordinates | Not interpreted | Auto-detected from metadata |
| Multi-message | One message per store | Auto-merge into hypercubes |
| Write support | Yes | No |
| Data loading | Eager (all at open) | Lazy (on-demand `decode_range`) |

Use `tensogram-zarr` when you need direct Zarr API access or write support. Use `tensogram-xarray` when you want automatic coordinate detection and multi-message merging.

## Edge cases and limitations

### Variable name sanitization

If a metadata value used as a variable name contains `/` or `\`, those characters are replaced with `_` to prevent spurious directory nesting in the virtual key space. Empty names become `_`. Only `_tensogram_path` puts an array in a group.

```
mars.param = "temperature/surface"  →  variable name "temperature_surface"
```

### Duplicate variable names

When multiple objects resolve to the same name, suffixes are appended: `field`, `field_1`, `field_2`, etc. A suffix that another object has as its own name is passed over, so no object hides another: `field`, `field`, `field_1` read as `field`, `field_2`, `field_1`. An object whose name is also the name of a group gets a suffix too. The store itself writes no such files.

### Zero-object messages

A message with no data objects is valid (metadata-only). The store produces a root group with attributes but no arrays.

### Single chunk per array

Each TGM data object maps to a Zarr array with **chunk_shape == array_shape** (one chunk). There is no sub-chunking; partial reads within the array are handled by Zarr's byte-range support against the single chunk. If a Zarr writer stores a chunk of an array whose chunks are smaller than the array, a `ValueError` is raised — TensogramStore does not silently drop extra or missing chunks. Zarr's default chunking splits large arrays, so pass `chunks=shape`.

### Out-of-range message index

If `message_index` exceeds the number of messages in the file, an `IndexError` is raised. Negative indices are rejected with `ValueError`.

### bfloat16 dtype

`bfloat16` maps to Zarr data type `"bfloat16"` but is stored as raw 2-byte values (`<V2` numpy dtype) since numpy has no native bfloat16 type. Use `ml_dtypes.bfloat16` for interpretation.

### Byte order handling

The read path normalises all chunk data to little-endian (matching the Zarr `bytes` codec default). On writing, Zarr's codecs turn each chunk back into values, so the byte order, transposes and memory order of a Zarr array do not matter.

### JSON serialization (RFC 8259)

`serialize_zarr_json()` converts non-finite float values to their Zarr v3 string sentinels (`"NaN"`, `"Infinity"`, `"-Infinity"`) so the output is valid RFC 8259 JSON.

### Write path validation

A chunk that does not give `product(chunk_shape)` values of the array's dtype raises `ValueError`: the byte count of an uncompressed chunk, or Zarr's error when its codecs cannot decode it.

### When `close()` fails

A `close()` that fails raises, and leaves the file as it was: an existing file
keeps its content, and no new file appears. The store keeps what was written, so
`close()` can be called again. In a `with` block that already raises, the failure
is logged at `WARNING` level instead of replacing that error.

In mode `"a"` the message is encoded first and then added to the file. If adding
it fails, the file is cut back to the length it had just before, but only when
everything after that is the start of this message: what another writer appended
is never removed. The error then says that the file was left as it is. Use one
writer at a time: the store takes no lock.

In mode `"w"` the new file is written beside the old one, as
`.<name>.<random>.tmp`, and then takes its place. So it needs write access to the
folder and room for both files. As with a plain overwrite, a symbolic link stays
a link, a file without write permission is refused, and the permissions stay;
owner and group stay where the system allows it. Missing folders of a new file
are made, except for a path that goes back up (`..`) from a missing one, which
is an error. **Not kept**: other hard links keep the old content, and access
control lists and extended attributes are those of a new file. A process that is
killed may leave the `.tmp` file behind.

## Error handling

All errors surface with enough context for debugging:

| Scenario | Exception | Message includes |
|----------|-----------|------------------|
| File not found / unreadable | `OSError` | File path |
| Invalid TGM message | `ValueError` | File path + message index |
| Object decode failure | `ValueError` | File path + message index + object index + variable name |
| Out-of-range message index | `IndexError` | Requested index + available count |
| Negative message index | `ValueError` | The invalid index value |
| Invalid mode | `ValueError` | The invalid mode string |
| Empty path | `ValueError` | The value passed |
| Chunk byte-count mismatch | `ValueError` | Variable name + expected vs actual byte count |
| Chunk that cannot be decoded | `ValueError` | Variable name + Zarr's error |
| A write that the file cannot hold | `ValueError` | The key, attribute or array, and what to do |
| Pickling a writable store | `TypeError` | File path |
| Unsupported dtype on write | `ValueError` | Variable name + dtype |
| Invalid JSON in zarr.json | `ValueError` | Byte count + hex preview |
| Unknown ByteRequest type | `TypeError` | The type name |
| No arrays and no group attributes to write | `WARNING` log | File path |
| Store dropped with unwritten data | `ERROR` log | File path |

Errors from the underlying Rust tensogram library are wrapped with Python-level context so users see which file, message, and variable caused the problem.
