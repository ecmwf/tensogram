# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""earthkit-data encoder plugin — ``data.to_target(…, encoder="tensogram")``.

The encoder produces a single tensogram message containing one data
object per input field / variable.  It is deliberately simple — no
compression, no filter, no encoding pipeline — so the encoded file is
a lossless mirror of the input values.  Callers who want a tuned
encoding pipeline can drop down to the ``tensogram`` Python API
directly; earthkit integration is about round-trip fidelity first.

The :class:`TensogramEncodedData` envelope is the interface
earthkit-data's :class:`Target` s consume — it exposes ``to_bytes``
and ``to_file``.
"""

from __future__ import annotations

import inspect
import warnings
from importlib.metadata import version
from typing import Any

import numpy as np
from earthkit.data.encoders import EncodedData, Encoder, create_encoder

from tensogram_earthkit.mars import field_to_base_entry

__all__ = ["TensogramEncodedData", "TensogramEncoder", "encoder", "register_encoder"]


# ---------------------------------------------------------------------------
# EncodedData envelope
# ---------------------------------------------------------------------------


_TENSOGRAM_DTYPES: dict[np.dtype, str] = {
    np.dtype("float16"): "float16",
    np.dtype("float32"): "float32",
    np.dtype("float64"): "float64",
    np.dtype("complex64"): "complex64",
    np.dtype("complex128"): "complex128",
    np.dtype("int8"): "int8",
    np.dtype("int16"): "int16",
    np.dtype("int32"): "int32",
    np.dtype("int64"): "int64",
    np.dtype("uint8"): "uint8",
    np.dtype("uint16"): "uint16",
    np.dtype("uint32"): "uint32",
    np.dtype("uint64"): "uint64",
}


def _numpy_to_tgm_dtype(arr: np.ndarray) -> str:
    """Map a numpy dtype to its tensogram dtype string."""
    name = _TENSOGRAM_DTYPES.get(arr.dtype)
    if name is None:
        raise ValueError(f"unsupported numpy dtype for tensogram encoding: {arr.dtype!r}")
    return name


def _compute_strides(shape: tuple[int, ...]) -> list[int]:
    """C-contiguous (row-major) strides in elements (not bytes)."""
    if not shape:
        return []
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return strides


def _xarray_field_data(field: Any) -> Any:
    """The array of the DataArray behind a field of an xarray dataset, else ``None``.

    earthkit-data reads such a field with ``.values``, which computes a Dask
    array and drops the mask of its masked chunks, and it has no public way to
    the DataArray.  ``_components`` and ``XArrayData.selection`` are private to
    it: only this function reads them, and only when exactly that structure is
    there.  A test fails when a release of earthkit-data changes it.
    """
    try:
        from earthkit.data.field.xarray.data import XArrayData
    except ImportError:
        return None

    import xarray as xr

    components = getattr(field, "_components", None)
    if not isinstance(components, dict):
        return None
    handler = components.get("data")
    if type(handler) is not XArrayData:
        return None
    selection = getattr(handler, "selection", None)
    return selection.data if isinstance(selection, xr.DataArray) else None


def _field_values(field: Any) -> Any:
    """The values of *field*, as the field holds them.

    The ``to_numpy`` of an earthkit Field drops the mask of a masked array.
    ``to_array(copy=False)`` does not, except for a field of an xarray dataset,
    whose DataArray is read instead.
    """
    values = _xarray_field_data(field)
    if values is None and hasattr(field, "to_array"):
        values = field.to_array(copy=False)
    if isinstance(values, np.ndarray) or hasattr(values, "compute"):
        return values
    # No Field, or the array of another library, which ``to_numpy`` converts.
    return field.to_numpy()


def _array_to_encode(values: Any) -> np.ndarray:
    """*values* as the NumPy array to hand to tensogram, a mask kept.

    An xarray object gives its data: made into an array itself, it loses the
    mask.  A Dask array is computed here, once: ``np.asarray`` on it, as xarray's
    ``.values`` does, drops the mask of its masked chunks.  tensogram stores a
    masked value as a missing one or refuses it, never what lies below.

    The array is C-contiguous, so the descriptor strides match the raw bytes
    that the encoder writes.
    """
    import xarray as xr

    if isinstance(values, (xr.DataArray, xr.Variable)):
        values = values.data
    if hasattr(values, "compute"):
        values = values.compute()
    return np.asanyarray(values, order="C")


def _make_descriptor(arr: np.ndarray) -> dict[str, Any]:
    """Build a minimal tensogram DataObjectDescriptor dict for *arr*.

    No compression, no filter, no encoding — straight-through bytes.
    """
    shape = tuple(arr.shape)
    return {
        "type": "ntensor",
        "dtype": _numpy_to_tgm_dtype(arr),
        "ndim": len(shape),
        "shape": list(shape),
        "strides": _compute_strides(shape),
        "encoding": "none",
        "filter": "none",
        "compression": "none",
    }


class TensogramEncodedData(EncodedData):
    """Bytes of a single tensogram message, ready for any target sink."""

    prefer_file_path = False

    def __init__(self, payload: bytes, metadata: dict | None = None) -> None:
        self._payload = payload
        self._metadata = metadata or {}

    def to_bytes(self) -> bytes:
        return self._payload

    def to_file(self, file: Any) -> None:
        """Write bytes to *file* — path string or file-like object."""
        if isinstance(file, (str, bytes)):
            with open(file, "wb") as fh:
                fh.write(self._payload)
            return
        # file-like object
        file.write(self._payload)

    def get(self, key: Any = None, default: Any = None) -> Any:
        """Return one metadata value (or the whole dict for ``key=None``)."""
        if key is None:
            return dict(self._metadata)
        return self._metadata.get(key, default)


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------


class TensogramEncoder(Encoder):
    """Encode earthkit data to a tensogram message.

    In earthkit-data NaN stands for a missing value, so ``allow_nan`` is on by
    default: a NaN or masked value is recorded in a mask, and reading the
    message gives NaN there.  ``allow_nan=False`` refuses both.  It is an
    option of the encoder and of a single call, and the only one.
    """

    def __init__(
        self, *, template: Any = None, metadata: dict | None = None, allow_nan: bool = True
    ) -> None:
        super().__init__(template=template, metadata=metadata)
        self.allow_nan = allow_nan

    def encode(
        self,
        data: Any = None,
        target: Any = None,
        *,
        template: Any = None,
        metadata: dict | None = None,
        allow_nan: bool | None = None,
        **options: Any,
    ) -> EncodedData:
        # earthkit-data passes ``target`` and ``template=None`` by itself, its
        # targets give every encoder an empty ``metadata``, and some options of
        # the target (``path`` of "file-pattern") reach the encoder too.
        # Anything else was asked for by the caller and must not be ignored
        # without a word.
        own = inspect.signature(type(target).__init__).parameters if target is not None else ()
        unknown = {name for name in options if name not in own}
        if template is not None or self.template is not None:
            unknown.add("template")
        if metadata or self.metadata:
            unknown.add("metadata")
        if unknown:
            raise TypeError(
                f"the tensogram encoder does not take {', '.join(sorted(unknown))}; "
                "its only option is allow_nan"
            )
        if data is None:
            raise ValueError("tensogram encoder requires a data object to encode")

        # Fast-path xarray inputs — no need to round-trip through the
        # earthkit-data wrapper machinery.  xarray is always available
        # because tensogram-xarray is a hard dependency of this package.
        import xarray as xr

        if isinstance(data, (xr.Dataset, xr.DataArray)):
            return self._encode_xarray(data, allow_nan=allow_nan)

        # Double-dispatch through the wrapper machinery the same way
        # NetCDFEncoder does — this lets the encoder accept arbitrary
        # earthkit data types without an explicit dispatch table.
        from earthkit.data.data.wrappers import from_object

        data = from_object(data)
        if hasattr(data, "_encode"):
            return data._encode(self, target=target, allow_nan=allow_nan)
        return self._encode(data, target=target, allow_nan=allow_nan)

    def _encode(self, data: Any, *, target: Any = None, **kwargs: Any) -> EncodedData:
        """Generic double-dispatch entry point.

        earthkit's data wrappers call this when they don't know the
        concrete type.  Route on what we can detect: FieldList-ish
        things (``__iter__`` + fields), xarray objects, single fields.
        """
        # Field-like?  Many earthkit Fields have ``metadata`` and
        # ``to_numpy``.
        if (
            hasattr(data, "metadata")
            and hasattr(data, "to_numpy")
            and not hasattr(data, "__len__")
        ):
            return self._encode_field(data, **kwargs)

        # FieldList-like?
        if hasattr(data, "__iter__") and hasattr(data, "__len__"):
            return self._encode_fieldlist(data, **kwargs)

        raise ValueError(
            f"cannot encode {type(data).__name__} as tensogram — "
            "supported inputs are earthkit FieldList / Field and xarray "
            "Dataset / DataArray"
        )

    def _encode_field(
        self, field: Any, *, target: Any = None, allow_nan: bool | None = None, **_kwargs: Any
    ) -> EncodedData:
        return self._encode_fieldlist_like([field], allow_nan=allow_nan)

    def _encode_fieldlist(
        self, fieldlist: Any, *, target: Any = None, allow_nan: bool | None = None, **_kwargs: Any
    ) -> EncodedData:
        return self._encode_fieldlist_like(list(fieldlist), allow_nan=allow_nan)

    def _encode_featurelist(
        self, featurelist: Any, *, target: Any = None, **_kwargs: Any
    ) -> EncodedData:
        raise ValueError(
            "tensogram encoder does not support FeatureList input — "
            "supported inputs are earthkit FieldList / Field and xarray Dataset / DataArray"
        )

    def _encode_path(self, path_info: Any, *, target: Any = None, **_kwargs: Any) -> EncodedData:
        raise ValueError(
            "tensogram encoder does not support path input — "
            "supported inputs are earthkit FieldList / Field and xarray Dataset / DataArray"
        )

    def _encode_xarray(
        self, data: Any, *, target: Any = None, allow_nan: bool | None = None, **_kwargs: Any
    ) -> EncodedData:
        import xarray as xr

        if isinstance(data, xr.DataArray):
            # DataArrays without a name would surface as a variable
            # keyed by ``None`` and serialise as the literal string
            # ``"None"`` in the base entry.  Synthesise a stable name
            # so the round-trip stays deterministic.
            if data.name is None:
                data = data.rename("data")
            datasets = [data.to_dataset()]
        elif isinstance(data, xr.Dataset):
            datasets = [data]
        else:  # pragma: no cover - guarded at call site
            raise TypeError(f"expected xarray.Dataset/DataArray, got {type(data)}")

        arrays: list[np.ndarray] = []
        base: list[dict[str, Any]] = []

        for ds in datasets:
            for name, var in ds.data_vars.items():
                # ``var.data``, not ``var.values``: see ``_array_to_encode``.
                arrays.append(_array_to_encode(var.data))
                # Stash the xarray variable name so it round-trips.
                entry: dict[str, Any] = {"name": str(name)}
                if var.attrs:
                    entry["_extra_"] = {k: str(v) for k, v in var.attrs.items()}
                base.append(entry)

        if not arrays:
            raise ValueError("cannot encode an xarray object with no data variables")

        return self._message(base, arrays, allow_nan)

    # -- helpers ---------------------------------------------------------------

    def _message(
        self, base: list[dict[str, Any]], arrays: list[np.ndarray], allow_nan: bool | None
    ) -> EncodedData:
        """One message with *arrays*; ``None`` takes the encoder's ``allow_nan``."""
        import tensogram

        meta = {"base": base, "_extra_": {"encoder": "tensogram-earthkit"}}
        buf = tensogram.encode(
            meta,
            [(_make_descriptor(arr), arr) for arr in arrays],
            allow_nan=self.allow_nan if allow_nan is None else allow_nan,
        )
        return TensogramEncodedData(buf)

    def _encode_fieldlist_like(
        self, fields: list[Any], *, allow_nan: bool | None = None
    ) -> EncodedData:
        if not fields:
            raise ValueError("cannot encode an empty FieldList")

        arrays: list[np.ndarray] = []
        base: list[dict[str, Any]] = []
        for field in fields:
            arr = _array_to_encode(_field_values(field))
            # A flat vector gets the 2-D shape back from the field's own
            # shape attribute, so consumers see the grid properly.
            target_shape = tuple(getattr(field, "shape", arr.shape))
            if arr.shape != target_shape and arr.size == int(np.prod(target_shape)):
                arr = np.asanyarray(arr.reshape(target_shape), order="C")
            arrays.append(arr)
            base.append(field_to_base_entry(field))

        return self._message(base, arrays, allow_nan)


def register_encoder() -> None:
    """Make ``encoder="tensogram"`` resolve by name on every earthkit-data 1.x.

    earthkit-data 1.4 no longer reads the ``earthkit.data.encoders`` entry
    points: ``create_encoder`` only finds its own modules and the names already
    in its ``ENCODERS`` cache.  It has no public registration function, so this
    is the one place that writes to that cache.
    """
    # Read from the class: an unknown attribute of the ``create_encoder`` object
    # is looked up as an encoder name.
    registry = getattr(type(create_encoder), "ENCODERS", None)
    if not isinstance(registry, dict):
        warnings.warn(
            "tensogram-earthkit cannot register the 'tensogram' encoder by name with "
            f"earthkit-data {version('earthkit-data')}; pass encoder=TensogramEncoder() "
            "(from tensogram_earthkit) instead of encoder='tensogram'",
            RuntimeWarning,
            stacklevel=2,
        )
        return
    registry.setdefault("tensogram", TensogramEncoder)


# The attribute the entry point names.
encoder = TensogramEncoder
register_encoder()
