# xarray Integration

The `tensogram-xarray` package provides a read-only xarray backend engine
for `.tgm` files.  Once installed, you can open tensogram data with:

```python
import xarray as xr
ds = xr.open_dataset("data.tgm", engine="tensogram")
```

This chapter explains the conversion philosophy, the mapping rules, and
walks through progressively complex examples so you know exactly what
to expect -- and what to provide -- when loading tensogram data into xarray.

---

## Philosophy: Why Mapping is Needed

Tensogram and xarray have fundamentally different data models:

| Concept | Tensogram | xarray |
|---------|-----------|--------|
| Dimensions | Unnamed, positional (`shape = [512, 512]`) | Named (`"x"`, `"y"`, `"latitude"`, `"time"`) |
| Coordinates | Not built-in; application metadata | Arrays of values labelling each dimension |
| Variables | Data objects, indexed by position | Named DataArrays inside a Dataset |
| Attributes | CBOR maps at message and per-object level | Key-value dicts on Dataset and DataArray |

Tensogram is **vocabulary-agnostic** by design.  The library never interprets
metadata keys -- it does not know what `"mars.param"`, `"bids.subject"`, or
`"product.name"` means.  xarray, on the other hand, requires named dimensions
and coordinate arrays to enable its powerful label-based indexing and
alignment.

The `tensogram-xarray` backend bridges this gap.  It applies a set of rules
to translate tensogram structure into xarray structure, and lets you override
those rules when the defaults are not enough.

```mermaid
flowchart LR
    A["Tensogram Message"] --> B["tensogram-xarray"]
    B --> C["xr.Dataset"]
    D["User Mapping<br/>(optional)"] -.-> B
    E["Coordinate<br/>Auto-Detection"] -.-> B
```

### The Mapping Pipeline

When you call `xr.open_dataset("file.tgm", engine="tensogram")`:

1. **Read metadata** -- only the CBOR metadata is parsed (no payload decode).
2. **Detect coordinates** -- data objects whose `name` or `param` matches a
   known coordinate name (`latitude`, `longitude`, `time`, ...) become
   coordinate arrays.  One with several dimensions does so only when all of
   them [have names](#known-coordinate-names).
3. **Name dimensions** -- if you provided `dim_names`, those are used.
   Otherwise the names in the file are used.  An axis without a name takes
   the dimension of a coordinate of the same length, with a
   [warning](#the-dimension-guess-warning) where that is a guess; remaining
   axes become `dim_0`, `dim_1`, ...
4. **Name variables** -- if you provided `variable_key`, the value at that
   metadata path becomes the variable name.  Otherwise the object's `name`,
   `param` or `shortName`, else the end of its
   [stored path](#stored-paths), else `object_0`,
   `object_1`, ...
5. **Wrap data lazily** -- each tensor is backed by a `BackendArray` that
   decodes on demand.  No payload bytes are read until you access `.values`.

---

## Example 1: Simplest Case -- Single Object, No Metadata

**Creating the file:**

```python
import numpy as np
import tensogram

data = np.arange(60, dtype=np.float32).reshape(6, 10)
meta = {}
desc = {"type": "ntensor", "shape": [6, 10], "dtype": "float32",
        "byte_order": "little", "encoding": "none",
        "filter": "none", "compression": "none"}

with tensogram.TensogramFile.create("simple.tgm") as f:
    f.append(meta, [(desc, data)])
```

**Opening in xarray:**

```python
>>> import xarray as xr
>>> ds = xr.open_dataset("simple.tgm", engine="tensogram")
>>> ds
<xarray.Dataset>
Dimensions:   (dim_0: 6, dim_1: 10)
Dimensions without coordinates: dim_0, dim_1
Data variables:
    object_0  (dim_0, dim_1) float32 ...
Attributes:
    tensogram_version:  3
```

The data object became a variable named `object_0`.  Dimensions are
auto-generated as `dim_0`, `dim_1`.  No coordinates -- tensogram has
no information to generate them.

**Adding dimension names:**

```python
>>> ds = xr.open_dataset("simple.tgm", engine="tensogram",
...                      dim_names=["latitude", "longitude"])
>>> ds["object_0"].dims
('latitude', 'longitude')
```

---

## Example 2: Single Object with Coordinate Objects

When coordinate arrays are stored as separate data objects in the same
message, the backend auto-detects them by name.

**Creating the file:**

```python
lat = np.linspace(-90, 90, 5, dtype=np.float64)
lon = np.linspace(0, 360, 8, endpoint=False, dtype=np.float64)
temp = np.random.default_rng(42).random((5, 8)).astype(np.float32)

meta = {"base": [
    {"name": "latitude"},
    {"name": "longitude"},
    {"name": "temperature", "dim_names": ["latitude", "longitude"]},
]}

with tensogram.TensogramFile.create("with_coords.tgm") as f:
    f.append(meta, [
        ({"type": "ntensor", "shape": [5], "dtype": "float64", ...}, lat),
        ({"type": "ntensor", "shape": [8], "dtype": "float64", ...}, lon),
        ({"type": "ntensor", "shape": [5, 8], "dtype": "float32", ...}, temp),
    ])
```

**Opening in xarray:**

```python
>>> ds = xr.open_dataset("with_coords.tgm", engine="tensogram")
>>> ds
<xarray.Dataset>
Dimensions:      (latitude: 5, longitude: 8)
Coordinates:
  * latitude     (latitude) float64 -90.0 -45.0 0.0 45.0 90.0
  * longitude    (longitude) float64 0.0 45.0 90.0 135.0 180.0 225.0 270.0 315.0
Data variables:
    temperature  (latitude, longitude) float32 ...
Attributes:
    tensogram_version:  3
```

**How it works:**

- Objects with `name: "latitude"` and `name: "longitude"` match known
  coordinate names (case-insensitive).
- They become coordinate arrays on the Dataset.
- The temperature object says with `dim_names` which dimensions its axes
  are: `("latitude", "longitude")`.
- Without `dim_names` the lengths decide: 5 is `latitude`, 8 is
  `longitude`.  See
  [The dimension guess warning](#the-dimension-guess-warning) for when this
  warns.

### Known Coordinate Names

The following names are recognized (case-insensitive):

| Name | Canonical dimension |
|------|-------------------|
| `lat`, `latitude` | `latitude` |
| `lon`, `longitude` | `longitude` |
| `x` | `x` |
| `y` | `y` |
| `time` | `time` |
| `level` | `level` |
| `pressure` | `pressure` |
| `height` | `height` |
| `depth` | `depth` |
| `frequency` | `frequency` |
| `step` | `step` |

The name is the object's `base[i]` entry `name`, else `param`, else
`mars.param`, and for an object that nothing names at all, the last part of
its [stored path](#stored-paths).  With a name from the
table:

| The object has | It is |
|---|---|
| one dimension (or none) | a coordinate |
| several dimensions, each with a name | a coordinate |
| several dimensions, not all with a name | a data variable |

(One exception: [coordinates of Zarr groups](#coordinates-of-zarr-groups) that
differ are data variables.)

So a surface `pressure` field, a field called `level`, `step`, `height` or
`depth`, or the 2-D `latitude` and `longitude` of a curvilinear grid are
data variables when nothing names their dimensions.

A one-dimensional object from the table is a coordinate whatever its units or
meaning.  `variable_key` does not change that; to keep such a field as data,
give it a name that is not in the table.

A coordinate lies along these dimensions:

- its own `dim_names` hint, if it has one;
- else the message's `_extra_["dim_names"]` — the list form only when all
  objects of that rank have one shape, since it names axes by position;
- else, for one dimension, a dimension of its own name (`latitude`);
- else, for several, the names of the `dim_names=` argument, if it has one
  per dimension.

The NetCDF names (`netcdf._dims`) do not count here: they name no dimension.

`dim_names=` therefore makes a multi-dimensional `pressure` a coordinate, not
a data variable.  A Dataset has one set of values per coordinate, so if those
values differ between messages, `open_datasets()` and `merge_objects=True`
raise `ValueError`.  To stack such a field, open without `dim_names=` and
rename its dimensions afterwards (`ds.rename_dims(dim_0="y", dim_1="x")`).

xarray makes a variable a coordinate when a dimension has its name.  So that
a field stays data, a multi-dimensional object from the table that is a data
variable does not take the name of a dimension: a 2-D `x` field beside
`t` on `(y, x)` opens as `x_field`, with a warning.  The dimensions of
everything opened count, those of dropped variables too.

### Stored paths

`_tensogram_path` is the path under which the
[Zarr store](zarr-backend.md#the-path-of-an-array) wrote an array, such as
`obs/temperature`.  It is not an attribute, never a dimension that objects are
stacked along, and cannot be a `variable_key`.  Blocks of one array
([`chunk_offset`](#arrays-split-into-blocks-chunk_offset)) have one path.
Other metadata keys, also those that begin with `_tensogram_`, are metadata
like any.

The path serves as a name where the other names are not enough:

- An object that nothing else names (it would be `object_<index>`) takes the
  last part of its path, here `temperature`.  The rules for
  [coordinate names](#known-coordinate-names) apply to it as to any other, so
  an array `latitude` is a coordinate.  A `name`, `param`, `shortName` or
  `variable_key` value comes first, unlike in the Zarr store, which reads by
  path.
- Data variables of one name at different paths each take their whole path,
  with `_` for `/`: `a/t` and `b/t` open as `a_t` and `b_t`.  Where another
  variable has that name already, `_field` is appended.  The paths of all
  messages that are opened count.
- The same path in several messages is one field, stacked by the other keys.

#### Coordinates of Zarr groups

Coordinates of one name at several paths are one coordinate when they have the
same type, shape and values.  When they differ, as groups on their own grids do,
**none of them is a coordinate**: each is a data variable named by its path
(`a_latitude`, `b_latitude`), and a warning says so.  A Dataset has one
`latitude`, which would label the other group's data wrongly.

The shapes are compared first, which reads nothing.  Values are read only when
the shapes match: each object whole, up to the first that differs, as a
partial read of an object fetches all of it anyway.  When the coordinates of
one name would take more than 256 MiB together, all messages that are opened
counted, they are not read and are taken to differ, and the warning says so.

For the labels, open each group with `tensogram-zarr`:

```python
store = TensogramStore("file.tgm")  # message_index= for another message
xr.open_zarr(store, group="a", consolidated=False)
```

Where the groups also differ in the size of a dimension, opening one message
names those axes `obj_<i>_dim_<axis>`, `open_datasets()` returns a Dataset for
each size, and `merge_objects=True` raises a `ValueError` that lists the
objects by their paths.

A coordinate that only some groups have labels every variable on its
dimension, also those of other groups: xarray puts it there.  A coordinate of
the root group, or of a group above the variable, is the normal way to share
labels.  Any other raises the
[`DimensionGuessWarning`](#the-dimension-guess-warning), which names the
coordinate and the variables:

```text
DimensionGuessWarning: f.tgm: labels from another group: coordinate
'latitude' of a/latitude labels 'b_t', whose groups have no such coordinate.
If they are not theirs, open each group with tensogram-zarr.
```

A Dataset has no groups, so two more things do not carry over:

- Equal coordinates along dimensions of different names are not one: opening
  one message keeps the first, and reading all messages raises `ValueError`.
- A dimension coordinate whose name is not in the table above, such as
  `member`, is a data variable: from two groups it is `a_member` and
  `b_member`, and the dimension has no labels.

### Two objects of one name

A Dataset holds one variable per name.  Copies of a coordinate with the same
dimensions and values are one coordinate.  Otherwise, when one message has
several data objects of a name, or several different coordinates of a name,
the first is used and a warning names the others (`message 0, objects 1-2`).
Read those with `tensogram.decode_object()`, or tell data objects apart with
`variable_key`.  Coordinates that differ between messages make
`open_datasets()` raise `ValueError`.

A data variable named like a coordinate is kept as well, with `_field`
appended (again while that name is taken), and a warning says which object it
is.  So a 1-D `pressure` coordinate and a 2-D `pressure` field without names
open as the coordinate `pressure` and the variable `pressure_field`.

`drop_variables` takes the names that the Dataset shows: here
`["pressure"]` drops the coordinate and `["pressure_field"]` the field.  The
same holds whenever what is opened has a multi-dimensional field from the
table above.  Otherwise, opening one message keeps its coordinates whatever
`drop_variables` says, while `merge_objects=True` drops them too.

If no matching coordinate objects are found and no `dim_names` are provided,
dimensions fall back to `dim_0`, `dim_1`, ... per variable.  When two
variables of different shapes would claim the same generic name, the
colliding axes are renamed to `obj_{i}_dim_{axis}` so the Dataset opens
cleanly even for mixed-rank messages without coord hints.

---

### Per-object `dim_names` hint

Producers that know their axes' semantic meaning can embed an
axis-ordered list into each `base[i]` entry under the `dim_names` key:

```python
meta = {
        "base": [
        {"name": "reflectance",       "dim_names": ["time", "y", "x"]},
        {"name": "count_flash_all",   "dim_names": ["time"]},
        {"name": "ny",                "dim_names": ["y"]},
        {"name": "nx",                "dim_names": ["x"]},
    ],
}
```

The reader validates each list strictly — exactly as many non-empty,
distinct strings as the object has axes.  Malformed hints are silently
ignored so files remain openable; the validator emits a DEBUG log line
explaining why the hint was rejected.

When two objects assign the same name to equally sized axes, those axes
share the resulting xarray dimension.  When the same name is used at
different sizes across objects, a warning is logged and the conflicting
axes fall back to `obj_{i}_dim_{axis}`.

### Resolution priority

Dimension names are resolved per data variable using this chain
(highest priority first):

1. `dim_names=[...]` kwarg passed to `xr.open_dataset`.
2. Per-object `base[i]["dim_names"]` — validated axis-ordered list.
3. Message-level `_extra_["dim_names"]` — list (axis-ordered) or
   `{size: name}` dict.
4. Coord size-match — an existing coordinate variable whose size
   equals the axis size.
5. Generic `dim_{axis}` fallback — eligible for per-object
   disambiguation on collision.

A hint always wins over a coordinate that merely has the size of the axis.
A hint may also name a 1-d coordinate (`lat`, say, for a `latitude` that
lies along `point`); the axis then takes that coordinate's dimension.  To
attach a coordinate to a hinted dimension, give it the same `dim_names`.

The same chain applies in the merge path (`open_datasets` and
`xr.open_dataset(..., merge_objects=True)`) to keep behaviour
consistent regardless of entry point.

### The dimension guess warning

Step 4 is a guess: nothing says that an axis of 5 values is `latitude` just
because `latitude` has 5 values.  Points that carry their own latitude and
longitude, such as weather stations, are the usual case: the field's axis is
taken as `latitude`, although it is an axis of stations.

Such a guess raises `tensogram_xarray.DimensionGuessWarning`, a subclass of
`UserWarning`.  It comes once for each call that opens a file or a Dataset,
and names the variables, the axis and the coordinate:

```text
DimensionGuessWarning: stations.tgm: dimension guessed from the length alone,
as no name says it: axis 0 (length 5) of 't', 'q' taken as dimension
'latitude' of coordinate 'latitude'. ...
```

To silence it, state the names:

- in the file, best for whoever writes it: `dim_names` in each object's
  `base[i]` entry, on fields and coordinates alike (for the stations,
  `["station"]` on all of them), or `_extra_["dim_names"]`;
- when opening: `dim_names=[...]`.  It names the axes of every data
  variable, so all of them need that number of axes.  It also names a
  [multi-dimensional object with a coordinate name](#known-coordinate-names)
  that the file leaves unnamed, and so makes it a coordinate.

Or filter the category:

```python
import warnings
import tensogram_xarray

warnings.filterwarnings("ignore", category=tensogram_xarray.DimensionGuessWarning)
```

The same warning, still one for each call, also tells of
[labels from another Zarr group](#coordinates-of-zarr-groups).

A guess by length gives **no warning** when:

- a name says so (the argument or a hint), or the object is itself the
  coordinate;
- the NetCDF names confirm the match.  The NetCDF importer records the
  dimensions of each variable in `netcdf._dims`.  When the field's axis and the
  coordinate's axis have the same name there, the match is right: a time series
  `t(time)` with its `time` coordinate is quiet;
- the lengths leave one way only: the field has **two or more axes, all of
  different lengths, each with exactly one coordinate dimension of its
  length**, and **no coordinate is left over** by all the fields together.  A
  field of shape `(5, 8)` with `latitude` (5) and `longitude` (8) is quiet, and
  so is it beside a field of shape `(level, 5, 8)` in a file with `level`.
  This does not hold when the NetCDF names differ.

When the field and the coordinate both have a NetCDF name for the axis and the
names differ, it **always warns**, and quotes both.  Every name that is there
counts: of each array of a stack, and of each repeated copy of a coordinate.

It warns for a single axis (unless a name confirms it), for two axes of one
length, for two coordinates of one length, for an axis with no name and a
coordinate that no field uses.  With `open_datasets()` the coordinates and
fields of the whole file count, and so do variables left out with
`drop_variables`.

`netcdf._dims` only confirms: it never changes which dimension an axis gets.
So for stations imported from NetCDF, with `t`, `latitude` and `longitude` all
on the NetCDF dimension `station`, `t` is quietly taken along `latitude`, and
`longitude` keeps a dimension of its own.  Pass `dim_names` to put them
together, or write `dim_names` in the file.

---

## Example 3: Multi-Object with `variable_key`

When a message contains multiple data objects, each with per-object metadata
identifying the parameter, you can use `variable_key` to name the variables.

**Creating the file:**

```python
t2m = np.ones((3, 4), dtype=np.float32) * 273.15
u10 = np.ones((3, 4), dtype=np.float32) * 5.0

meta = {     "base": [
        {"mars": {"class": "od", "date": "20260401", "type": "fc", "param": "2t", "levtype": "sfc"}},
        {"mars": {"class": "od", "date": "20260401", "type": "fc", "param": "10u", "levtype": "sfc"}},
    ],
}

with tensogram.TensogramFile.create("mars.tgm") as f:
    f.append(meta, [
        ({"type": "ntensor", "shape": [3, 4], "dtype": "float32", ...}, t2m),
        ({"type": "ntensor", "shape": [3, 4], "dtype": "float32", ...}, u10),
    ])
```

**Without `variable_key`:**

```python
>>> ds = xr.open_dataset("mars.tgm", engine="tensogram")
>>> list(ds.data_vars)
['object_0', 'object_1']
```

**With `variable_key`:**

```python
>>> ds = xr.open_dataset("mars.tgm", engine="tensogram",
...                      variable_key="mars.param")
>>> list(ds.data_vars)
['2t', '10u']
>>> ds.attrs
{'tensogram_version': 3}
```

The `variable_key` supports dotted paths: `"mars.param"` navigates into
the nested `mars` dict within each object's metadata.

### Where to put `name` / `param` / `units`

Application metadata belongs in `meta["base"][i]`, not in the descriptor
dict.  The descriptor is only for tensor shape/dtype and encoding
parameters (`reference_value`, `bits_per_value`, ...).  Unknown keys in
a descriptor dict are still preserved for wire compatibility (they land
in `DataObjectDescriptor.params`), and the xarray backend's per-object
merge picks them up as a last-resort fallback — so naming-chain keys
(`name`, `mars.param`, `param`, `mars.shortName`, `shortName`) and the
`dim_names` hint still reach the consumer from either source.  Other
keys (`units`, `long_name`, `description`, ...) survive on the
descriptor but only reach xarray-visible attributes through the same
fallback, which is why `tensogram.encode()`, `encode_pre_encoded()`,
`TensogramFile.append()`, and `StreamingEncoder.write_object*()` emit a
`UserWarning` pointing at the canonical location.  See
[issue #67](https://github.com/ecmwf/tensogram/issues/67).

---

## Example 4: Multi-Message File with Auto-Merge

When a `.tgm` file contains many messages (one object each) that differ
only in metadata, `open_datasets()` can stack them along outer dimensions.

**Creating the file:**

```python
import tensogram_xarray

rng = np.random.default_rng(99)
with tensogram.TensogramFile.create("multi.tgm") as f:
    for param in ["2t", "10u"]:
        for date in ["20260401", "20260402"]:
            data = rng.random((3, 4), dtype=np.float32).astype(np.float32)
            meta = {                     "base": [{"mars": {"param": param, "date": date}}]}
            desc = {"type": "ntensor", "shape": [3, 4], "dtype": "float32",
                    "byte_order": "little", "encoding": "none",
                    "filter": "none", "compression": "none"}
            f.append(meta, [(desc, data)])
```

**Opening with `open_datasets()`:**

```python
>>> datasets = tensogram_xarray.open_datasets(
...     "multi.tgm", variable_key="mars.param"
... )
>>> len(datasets)
1
>>> ds = datasets[0]
>>> list(ds.data_vars)
['2t', '10u']
```

**What happened:**

1. The scanner read metadata from all 4 messages (no payload decode).
2. Objects were grouped by structure: all have shape `(3, 4)` and `float32`.
3. `variable_key="mars.param"` split by parameter: `2t` (2 objects) and
   `10u` (2 objects).
4. Within each sub-group, `mars.date` varies across `["20260401", "20260402"]`,
   so it became an outer dimension.
5. Each variable has shape `(2, 3, 4)` with a `mars.date` coordinate.

### How the outer dimensions are chosen

Message-level (`_extra_`) and per-object (`base[i]`) metadata are combined
key by key, and nested maps are flattened to dotted keys (`mars.step`).
Descriptor parameters that say how a payload is stored (`sp_*`, `szip_*`,
`zfp_*`, …) are never dimensions or coordinates: a parameter that all
objects of a variable share is an attribute, the others are left out.
For the objects of one variable:

1. Keys that change together (`mars.step` and a running `coverage` index,
   say) are one candidate dimension.  It is named after a known axis key
   (`number`, `step`, `levelist`, `date`, `time`), else a dotted key; the
   other keys become coordinates on it.
2. Keys that only label the objects (unique per object, or numbering the
   combinations of other keys) are axes only when nothing else works.
3. The fewest candidates whose value combinations each hold exactly one
   object become the outer dimensions, slowest-varying first.  Other
   varying keys become coordinates on the dimensions that determine them
   (`mars.type` on `mars.number`).
4. If the objects form no complete hypercube, the first is kept, with a
   warning that names the objects left out; if their number fills the grid
   but a combination is missing, `ValueError` is raised.

A dimension made this way, and a label on it, never takes a name that is
already in use: a variable's, any variable's own (inner) dimension, a
coordinate's dimension, or another dimension of the same variable.  It gets
the variable's name as a suffix (`point_t`).

Stacked objects must name their own dimensions alike: each object's
`dim_names`, else its message's, else nothing (which agrees with any name).
Other names raise `ValueError`.

Selecting a single value on an outer dimension drops that dimension, as in
numpy.

### All messages as one Dataset (`merge_objects=True`)

`xr.open_dataset(..., merge_objects=True)` returns what `open_datasets()`
finds as one Dataset.  Variables may differ in dtype, and in the dimensions
they use.  Unnamed dimensions (`dim_0`) of different sizes are renamed after
a variable (`counts_dim_0`).  A `ValueError` is raised when one variable name
has two shapes or dtypes, or a named dimension has two sizes or two sets of
labels; use `open_datasets()` then.

### Unstructured points

Points without latitude and longitude axes (a polygon cut out of a reduced
Gaussian grid, say): give the coordinate objects and the fields the same
`dim_names` hint (`["point"]`), and `latitude` and `longitude` become
coordinates along `point`.

### Arrays split into blocks (`chunk_offset`)

A writer that bounds its message size can split an array into blocks, in
one message or several.  Each block carries `base[i]["chunk_offset"]`, the
index of its first element on every axis.  `open_datasets()` joins blocks
with the same hinted dimension names and otherwise equal metadata (storage
parameters aside) into one array, read lazily block by block.  A
`{size: name}` hint of any block that names the joined size names the array;
two such names raise `ValueError`.
Blocks that overlap or leave a gap raise `ValueError`; a missing last block
cannot be detected, as the size is taken from the blocks.  Coordinates may
be repeated in every message: a copy is read once, other values or other
dimension names raise `ValueError`.

```python
for start in range(0, n, block):
    f.append(
        {"_extra_": {"mars": {"step": step}},
         "base": [{"name": "t", "dim_names": ["point"], "chunk_offset": [start]}]},
        [(desc_for(values[start:start + block]), values[start:start + block])],
    )
```

polytope-mars' tensogram output uses both hints, so a feature-extraction
result opens as one Dataset.

---

## Example 5: Heterogeneous File -- Auto-Split

When a file contains objects of different shapes or dtypes, they cannot
be merged into a single Dataset.  `open_datasets()` automatically splits
them into compatible groups.

**Creating the file:**

```python
with tensogram.TensogramFile.create("hetero.tgm") as f:
    # Message 0: 2D float32 temperature field
    f.append({"base": [{"name": "temp"}]},
             [({"type": "ntensor", "shape": [3, 4], "dtype": "float32", ...},
               np.ones((3, 4), dtype=np.float32))])

    # Message 1: 2D float32 wind field (same shape -- compatible)
    f.append({"base": [{"name": "wind"}]},
             [({"type": "ntensor", "shape": [3, 4], "dtype": "float32", ...},
               np.ones((3, 4), dtype=np.float32) * 2)])

    # Message 2: 1D int32 counts (different shape AND dtype -- incompatible)
    f.append({"base": [{"name": "counts"}]},
             [({"type": "ntensor", "shape": [5], "dtype": "int32", ...},
               np.array([1, 2, 3, 4, 5], dtype=np.int32))])
```

**Opening:**

```python
>>> datasets = tensogram_xarray.open_datasets("hetero.tgm")
>>> len(datasets)
2
>>> datasets[0]  # The (3, 4) float32 group
<xarray.Dataset>
Dimensions:  (dim_0: 3, dim_1: 4)
Data variables:
    temp     (dim_0, dim_1) float32 ...
    wind     (dim_0, dim_1) float32 ...

>>> datasets[1]  # The (5,) int32 group
<xarray.Dataset>
Dimensions:  (dim_0: 5)
Data variables:
    counts   (dim_0) int32 ...
```

Objects that share `(shape, dtype)` are grouped together.  Incompatible
objects go to separate Datasets.

---

## Example 6: Providing Full User Mapping

For complete control, pass all mapping parameters:

```python
ds = xr.open_dataset(
    "forecast.tgm",
    engine="tensogram",
    dim_names=["latitude", "longitude"],
    variable_key="mars.param",
    message_index=0,         # which message in a multi-message file
    verify_hash=True,        # verify xxh3 integrity on decode
)
```

| Parameter | Type | Effect |
|-----------|------|--------|
| `dim_names` | `list[str]` | Names for the innermost tensor axes (positional) |
| `variable_key` | `str` | Dotted path in per-object metadata for variable naming |
| `message_index` | `int` | Which message to open (default `0`) |
| `merge_objects` | `bool` | If `True`, opens all messages as one Dataset; raises `ValueError` when they do not fit in one |
| `verify_hash` | `bool` | Verify xxh3 hashes during decode |
| `drop_variables` | `list[str]` | Variables to exclude from the Dataset |
| `range_threshold` | `float` | Fraction of total elements below which partial reads are used (default `0.5`) |

For multi-message files, use `tensogram_xarray.open_datasets()` directly:

```python
import tensogram_xarray

datasets = tensogram_xarray.open_datasets(
    "forecast.tgm",
    dim_names=["latitude", "longitude"],
    variable_key="mars.param",
    verify_hash=True,
)
```

---

## Example 7: Lazy Loading with Dask

Data is always loaded lazily.  Opening a file only reads metadata -- the
tensor payloads are decoded on first access.  This enables working with
larger-than-memory files via dask.

```python
# Open with dask chunking
ds = xr.open_dataset("large.tgm", engine="tensogram", chunks={})
print(ds["object_0"])
# <xarray.DataArray 'object_0' (dim_0: 10000, dim_1: 10000)>
# dask.array<...>

# Compute a mean without loading the full array
mean = ds["object_0"].mean().compute()
```

> **See also:** [Dask Integration](dask-integration.md) for a complete
> walkthrough with distributed computation, performance tuning, and
> a runnable 4-D tensor example.

### When Partial Reads Are Used

The backend inspects each data object's encoding pipeline to determine
whether partial reads via `decode_range(join=False)` are available:

| Compression | Filter | Partial Read? | Mechanism |
|-------------|--------|:-------------:|-----------|
| `none` | `none` | Yes | Direct byte offset |
| `szip` | `none` | Yes | RSI block offset seeking |
| `blosc2` | `none` | Yes | Independent chunk decompression |
| `zfp` (fixed_rate) | `none` | Yes | Fixed-size blocks, computable offsets |
| `zfp` (fixed_precision) | `none` | No | Variable-size blocks |
| `zfp` (fixed_accuracy) | `none` | No | Variable-size blocks |
| `zstd` | `none` | No | Stream compressor |
| `lz4` | `none` | No | Stream compressor |
| `sz3` | `none` | No | Stream compressor |
| Any | `shuffle` | No | Byte rearrangement breaks contiguous ranges |

When partial reads are available, slicing a lazy array decodes only the
requested region.  One exception: in `szip` files written by tensogram
0.24.0 or earlier, a slice is read from the beginning of the compressed
stream up to the region, which is right but slower (see
[Partial reads of older szip files](../edge-cases.md#partial-reads-of-older-szip-files)):

```python
ds = xr.open_dataset("szip_data.tgm", engine="tensogram")
# Only the bytes for rows 100-110 are decompressed:
subset = ds["object_0"][100:110, :].values
```

When partial reads are not available (stream compressors or shuffle filter),
the full object is decoded and then sliced in memory.  This is transparent
to the user -- the API is identical.

### N-Dimensional Slice Mapping

When you slice a lazy xarray variable backed by tensogram, the backend must
convert an N-dimensional slice into flat element ranges that `decode_range()`
understands.  Here is how the decomposition works:

1. **Find the split point** -- scan the slice dimensions from innermost to
   outermost and find the first (innermost) dimension whose slice does not
   cover the full axis.  All dimensions inner to this point are contiguous
   in memory and form a single block per outer-index combination.

2. **Compute the contiguous block size** -- multiply the lengths of all
   dimensions inner to (and including) the split dimension's slice width.
   This gives the number of elements in each flat range.

3. **Generate one range per outer-index combination** -- iterate over the
   Cartesian product of sliced indices in all dimensions outer to the split
   point.  Each combination produces one `(offset, count)` pair.

4. **Merge adjacent ranges** -- if two consecutive ranges abut in the flat
   layout (i.e. `offset_i + count_i == offset_{i+1}`), they are merged into
   a single wider range to reduce I/O calls.

**Concrete example:** an array of shape `(100, 200)` sliced as `[10:20, 50:100]`:

- The innermost dimension (axis 1) has slice `50:100` (width 50), which does
  not cover the full axis (200), so it is the split point.
- Contiguous block size = 50 elements (just the inner slice width).
- Outer indices: axis 0 slice `10:20` gives indices `[10, 11, ..., 19]` --
  10 combinations.
- This produces **10 flat ranges**, each of 50 elements:
  `(10*200+50, 50)`, `(11*200+50, 50)`, ..., `(19*200+50, 50)`.
- None are adjacent (gap of 150 elements between each), so no merging occurs.

If the slice were `[10:20, :]` instead (full inner axis), the split point
moves to axis 0 and the 10 individual ranges of 200 elements each are
adjacent in memory -- they merge into a single range `(10*200, 10*200)`.

```mermaid
flowchart TD
    A["N-D slice<br/>arr[10:20, 50:100]"] --> B["Find split point<br/>axis 1 (not full)"]
    B --> C["Block size = 50"]
    C --> D["Outer indices:<br/>axis 0 → [10..19]"]
    D --> E["10 ranges of 50 elements"]
    E --> F["Merge adjacent?<br/>No — gap of 150"]
    F --> G["decode_range()<br/>10 × (offset, 50)"]
```

### Range Threshold Heuristic

Even when partial reads are technically available, reading many small ranges
can be slower than decoding the entire array -- especially for compressed
data where decompression has fixed overhead per block.

The backend uses a **ratio-based heuristic** controlled by the
`range_threshold` parameter (default **0.5**):

> **Rule:** partial reads are used only when the total number of requested
> elements is less than `range_threshold × total_elements`.

With the default of `0.5`, if you request more than 50% of the array, the
backend falls back to a full decode and slices in memory.  Lower values
make the backend more aggressive about using partial reads; higher values
make it prefer full decodes.

```python
# More aggressive partial reads (use when each range is cheap, e.g. uncompressed)
ds = xr.open_dataset("file.tgm", engine="tensogram", range_threshold=0.3)

# Almost always full decode (use when decode overhead is very low)
ds = xr.open_dataset("file.tgm", engine="tensogram", range_threshold=0.9)
```

---

## Installation

```bash
uv venv .venv && source .venv/bin/activate   # if not already in a virtualenv
uv pip install tensogram-xarray
```

This pulls in `tensogram` and `xarray` as dependencies.  The xarray backend
is registered automatically via entry points -- no extra configuration needed.

```python
>>> import xarray as xr
>>> "tensogram" in xr.backends.list_engines()
True
```

For dask support:

```bash
source .venv/bin/activate   # if not already in the virtualenv
uv pip install "tensogram-xarray[dask]"
```

---

## Error Handling

The backend reports errors with enough context for diagnosis.
Common error scenarios and their messages:

| Scenario | Error type | Message includes |
|----------|-----------|------------------|
| File not found | `OSError` | File path (from OS) |
| Negative `message_index` | `ValueError` | `"message_index must be >= 0, got -1"` |
| `message_index` out of range | `ValueError` | Index and file message count |
| `dim_names` length mismatch | `ValueError` | Actual vs expected count |
| Unsupported dtype | `TypeError` | `"unsupported tensogram dtype 'foo'"` |
| `decode_range` failure | Falls back to `decode_object` | Warning logged at DEBUG level with file, message, object, and cause |
| Incomplete hypercube in merge | `ValueError` | Which coordinate combination is missing |
| Silent data loss in merge | `WARNING` log | Variable name and count of dropped objects |
| Hash mismatch (`verify_hash=True`) | `tensogram.HashMismatchError` | Object index and expected/actual hash |
| Object without a hash (`verify_hash=True`) | `tensogram.MissingHashError` | Object index |
| Conflicting coordinate objects | `ValueError` | Dimension name and mismatch details |

### Hash Verification and Partial Reads

When `verify_hash=True` is passed, every read of a lazily-loaded array is
checked against the object's xxh3 hash, whether it takes the whole object
or a range of it.  The hash covers the whole payload.  A partial read
fetches the whole object anyway, so verification costs only the computation
of the hash, with no second download.  It still decodes only the part asked
for, except with `tensogram` 0.24.0, which cannot verify a partial read:
there the whole object is decoded.

### Warnings

`DimensionGuessWarning` is a Python warning: see
[The dimension guess warning](#the-dimension-guess-warning).  Everything else
the backend reports goes to the log.

### Logging

The backend uses Python's standard `logging` module.  To see partial-read
fallback diagnostics:

```python
import logging
logging.getLogger("tensogram_xarray").setLevel(logging.DEBUG)
```

To see merge data-loss warnings (enabled by default at WARNING level):

```python
import logging
logging.basicConfig(level=logging.WARNING)
```
