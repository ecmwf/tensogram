# (C) Copyright 2025 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.

import logging
from functools import cache, cached_property
from pathlib import Path

import numpy as np
from anemoi.inference.context import Context
from anemoi.inference.decorators import main_argument
from anemoi.inference.output import Output
from anemoi.inference.types import ProcessorConfig, State

LOG = logging.getLogger(__name__)

# Written into base[i]["name"] for lat/lon objects.  These names are
# deliberately NOT in tensogram-xarray's KNOWN_COORD_NAMES, so that lat/lon do
# not spawn dimensions of their own: their ``dim_names`` hint puts them on the
# flat grid dimension of the fields.  The canonical names are preserved in the
# "anemoi" namespace for downstream consumers.
_COORD_NAME_MAP = {
    "latitude": "grid_latitude",
    "longitude": "grid_longitude",
}


@cache
def _has_new_packing() -> bool:
    """Whether the installed ``tensogram`` has the packing that came after 0.24.0:
    float32 with ``simple_packing``, and szip at every bit count up to 32.

    Releases up to 0.24.0 take float64 only and raise ``ValueError`` for float32,
    and they store wrong values with szip at bit counts that are not divisible
    by 8.  This asks the library itself, once per process, rather than reading
    its version.
    """
    import tensogram

    descriptor = {
        "type": "ntensor",
        "shape": [1],
        "dtype": "float32",
        "encoding": "simple_packing",
        "sp_bits_per_value": 16,
    }
    try:
        message = tensogram.encode({}, [(descriptor, np.zeros(1, dtype=np.float32))])
    except ValueError:
        return False
    _, objects = tensogram.decode(message)
    return objects[0][1].dtype == np.float32


@main_argument("path")
class TensogramOutput(Output):
    """Tensogram output plugin for anemoi-inference.

    Writes each forecast step as one tensogram message to a .tgm file.
    Each message contains lat/lon coordinate
    objects followed by one object per field (or one stacked object per
    pressure-level parameter when ``stack_pressure_levels=True``).

    Per-object metadata is stored under the ``"anemoi"`` namespace in CBOR.
    Dimension-name hints are written into each base entry's ``dim_names``
    key (per-object, axis-ordered) *and* into ``_extra_["dim_names"]``
    (message-level size-to-name dict) so readers on either convention can
    resolve meaningful names without callers passing ``dim_names`` explicitly.

    Supports local paths and remote URLs (s3://, gs://, az://, ...) via fsspec.
    Each step is encoded and written immediately -- no full-forecast buffering.

    Pressure-level stacking
    -----------------------
    When ``stack_pressure_levels=True``, all fields sharing the same ``param``
    are stacked into a single 2-D object of shape ``(n_grid, n_levels)``,
    sorted by level in ascending order.  The per-object metadata stores
    ``"levelist": [500, 850, ...]`` in the ``"mars"`` namespace instead of
    the scalar ``"level"`` key used for unstacked fields.

    Without stacking (default), every field is a separate 1-D object and the
    scalar ``"level"`` key is always stored when it is present in the
    checkpoint's GRIB keys.

    Missing values
    --------------
    With ``allow_nan`` (the default, unless the run sets ``allow_nans: false``)
    NaN and masked values are stored as NaN and read back as NaN, also with
    ``encoding="simple_packing"``.  Without it a step that holds one raises
    ``ValueError``.  ±Inf is always refused.
    """

    def __init__(
        self,
        context: Context,
        path: str,
        *,
        encoding: str = "none",
        bits: int | None = None,
        compression: str = "zstd",
        dtype: str = "float32",
        allow_nan: bool | None = None,
        storage_options: dict | None = None,
        stack_pressure_levels: bool = False,
        variables: list[str] | None = None,
        post_processors: list[ProcessorConfig] | None = None,
        output_frequency: int | None = None,
        write_initial_state: bool | None = None,
    ) -> None:
        super().__init__(
            context,
            variables=variables,
            post_processors=post_processors,
            output_frequency=output_frequency,
            write_initial_state=write_initial_state,
        )
        if encoding == "simple_packing" and bits is None:
            raise ValueError("bits must be set when encoding='simple_packing'")
        if (
            encoding == "simple_packing"
            and compression == "szip"
            and bits % 8 != 0
            and not _has_new_packing()
        ):
            raise ValueError(
                f"compression='szip' with bits={bits}: the installed tensogram would store "
                "wrong values; update tensogram, or set bits to 8, 16, 24 or 32"
            )
        self.path = path
        self.encoding = encoding
        self.bits = bits
        self.compression = compression
        self.dtype = dtype
        # anemoi-inference's ``allow_nans`` is None until the run's input is
        # seen to hold NaN: only False forbids it.
        if allow_nan is None:
            allow_nan = getattr(context, "allow_nans", None) is not False
        self.allow_nan = allow_nan
        self.storage_options = storage_options or {}
        self.stack_pressure_levels = stack_pressure_levels
        self._handle = None

    def __repr__(self) -> str:
        return f"TensogramOutput({self.path})"

    @cached_property
    def _numpy_dtype(self) -> np.dtype:
        return np.dtype(self.dtype)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def open(self, state: State) -> None:
        import fsspec

        path_str = str(self.path)
        if "://" not in path_str:
            Path(path_str).parent.mkdir(parents=True, exist_ok=True)

        self._handle = fsspec.open(path_str, "wb", **self.storage_options).open()
        LOG.info("TensogramOutput: writing to %s", path_str)

    def write_initial_state(self, state: State) -> None:
        """Write the initial state, reducing multi-step fields to the last step."""
        from anemoi.inference.state import reduce_state

        state = reduce_state(state)
        return super().write_initial_state(state)

    def write_step(self, state: State) -> None:
        """Encode one forecast step as a tensogram message and write it immediately."""
        if self._handle is None:
            raise RuntimeError(f"{self!r}: write_step called before open() or after close()")

        # The wire-format version is carried by the tensogram preamble
        # (see ``plans/WIRE_FORMAT.md`` §3); the CBOR metadata frame is
        # free-form, so we only populate the library-interpreted
        # sections here.
        global_meta = {
            "base": [],
            "_extra_": {},
        }
        descriptors_and_data = []

        step_seconds = state["step"].total_seconds()
        step_hours = int(step_seconds / 3600) if step_seconds % 3600 == 0 else step_seconds / 3600
        base_dt = state["date"] - state["step"]
        mars_extra = {
            "date": base_dt.strftime("%Y%m%d"),
            "time": base_dt.strftime("%H%M"),
            "step": step_hours,
        }

        for coord_name, coord_arr in [
            ("latitude", state["latitudes"]),
            ("longitude", state["longitudes"]),
        ]:
            # A masked value is a missing one: NaN, not what lies below the mask.
            arr = np.ma.filled(np.asanyarray(coord_arr, dtype=np.float64), np.nan)
            global_meta["base"].append(
                {
                    "name": _COORD_NAME_MAP[coord_name],
                    "anemoi": {"variable": coord_name},
                    "dim_names": ["values"],  # the grid dimension of the fields
                }
            )
            descriptors_and_data.append(
                (
                    {"type": "ntensor", "shape": list(arr.shape), "dtype": "float64"},
                    arr,
                )
            )

        if self.stack_pressure_levels:
            self._add_fields_stacked(state, global_meta, descriptors_and_data, mars_extra)
        else:
            self._add_fields_flat(state, global_meta, descriptors_and_data, mars_extra)

        n_grid = len(state["latitudes"])
        dim_names_hint: dict[str, str] = {str(n_grid): "values"}
        if self.stack_pressure_levels:
            for _, arr in descriptors_and_data:
                if arr.ndim == 2:
                    level_size = str(arr.shape[1])
                    if level_size not in dim_names_hint:
                        dim_names_hint[level_size] = "level"
        global_meta["_extra_"]["dim_names"] = dim_names_hint

        import tensogram

        msg_bytes = tensogram.encode(global_meta, descriptors_and_data, allow_nan=self.allow_nan)
        self._handle.write(msg_bytes)

    def close(self) -> None:
        """Flush and close the output stream."""
        if self._handle is not None:
            try:
                self._handle.flush()
            except Exception:
                LOG.warning(
                    "TensogramOutput: failed to flush output stream before close", exc_info=True
                )
            self._handle.close()
            self._handle = None

    # ------------------------------------------------------------------
    # Field object builders
    # ------------------------------------------------------------------

    def _add_fields_flat(
        self,
        state: State,
        global_meta: dict,
        descriptors_and_data: list,
        mars_extra: dict,
    ) -> None:
        """Add one object per field (default, no stacking)."""
        for name, values in state["fields"].items():
            if self.skip_variable(name):
                continue
            variable = self.typed_variables.get(name)
            if variable is None:
                LOG.warning(
                    "TensogramOutput: no typed variable for %r -- metadata will be incomplete",
                    name,
                )
            grib = getattr(variable, "grib_keys", {}) if variable else {}
            base_entry, descriptor, arr = self._build_field_object(name, grib, values, mars_extra)
            global_meta["base"].append(base_entry)
            descriptors_and_data.append((descriptor, arr))

    def _add_fields_stacked(
        self,
        state: State,
        global_meta: dict,
        descriptors_and_data: list,
        mars_extra: dict,
    ) -> None:
        """Group pressure-level fields by param and stack; write others flat."""
        pl_groups: dict[str, list[tuple[int, str, dict, np.ndarray]]] = {}
        non_pl: list[tuple[str, dict, np.ndarray]] = []

        for name, values in state["fields"].items():
            if self.skip_variable(name):
                continue
            variable = self.typed_variables.get(name)
            if variable is None:
                LOG.warning(
                    "TensogramOutput: no typed variable for %r -- metadata will be incomplete",
                    name,
                )
            grib = getattr(variable, "grib_keys", {}) if variable else {}
            if variable is not None and variable.is_pressure_level:
                param = variable.param
                level = variable.level
                pl_groups.setdefault(param, []).append((level, name, grib, values))
            else:
                non_pl.append((name, grib, values))

        if not pl_groups:
            LOG.warning(
                "TensogramOutput: stack_pressure_levels=True but no pressure-level fields found"
            )

        for name, grib, values in non_pl:
            base_entry, descriptor, arr = self._build_field_object(name, grib, values, mars_extra)
            global_meta["base"].append(base_entry)
            descriptors_and_data.append((descriptor, arr))

        for param in sorted(pl_groups):
            group = sorted(pl_groups[param], key=lambda x: x[0])
            base_entry, descriptor, arr = self._build_stacked_object(param, group, mars_extra)
            global_meta["base"].append(base_entry)
            descriptors_and_data.append((descriptor, arr))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _prepare_array(self, values: np.ndarray) -> np.ndarray:
        # A masked value is a missing one: NaN, not what lies below the mask.
        arr = np.ma.filled(np.asanyarray(values, dtype=self._numpy_dtype, order="C"), np.nan)
        if self.encoding == "simple_packing" and not (
            arr.dtype == np.float32 and _has_new_packing()
        ):
            # ``simple_packing`` takes float64, and float32 where the
            # installed tensogram can.
            arr = arr.astype(np.float64)
        return arr

    def _build_descriptor(self, arr: np.ndarray) -> dict:
        descriptor = {
            "type": "ntensor",
            "shape": list(arr.shape),
            "dtype": arr.dtype.name,
            "encoding": self.encoding,
            "compression": self.compression,
        }
        if self.encoding == "simple_packing" and self.bits is not None:
            # Let the encoder auto-compute sp_reference_value and
            # sp_binary_scale_factor from the payload at encode time.
            # Callers who want the same reference value pinned across
            # many fields can drop in to `tensogram.compute_packing_params`
            # and spread the returned dict into the descriptor instead.
            descriptor["sp_bits_per_value"] = self.bits
        if self.compression == "szip":
            # The converters' settings. tensogram 0.25.0, which this package
            # accepts, has no defaults for them.
            descriptor.update(szip_rsi=128, szip_block_size=16, szip_flags=8)
        return descriptor

    def _build_field_object(
        self,
        name: str,
        grib: dict,
        values: np.ndarray,
        mars_extra: dict,
    ) -> tuple[dict, dict, np.ndarray]:
        """Build (base_entry, descriptor, array) for a single flat field object."""
        mars = {**mars_extra, **grib}
        base_entry: dict = {
            "name": name,
            "anemoi": {"variable": name},
            "dim_names": ["values"],
        }
        if mars:
            base_entry["mars"] = mars
        arr = self._prepare_array(values)
        return base_entry, self._build_descriptor(arr), arr

    def _build_stacked_object(
        self,
        param: str,
        group: list[tuple[int, str, dict, np.ndarray]],
        mars_extra: dict,
    ) -> tuple[dict, dict, np.ndarray]:
        """Build (base_entry, descriptor, array) for a stacked pressure-level object."""
        levels = [item[0] for item in group]
        first_grib = group[0][2]

        arrays = [self._prepare_array(item[3]) for item in group]
        stacked = np.column_stack(arrays)

        mars = {
            **mars_extra,
            **{k: v for k, v in first_grib.items() if k != "level"},
            "levelist": levels,
        }

        base_entry: dict = {
            "name": param,
            "anemoi": {"variable": param},
            "dim_names": ["values", "level"],
        }
        if mars:
            base_entry["mars"] = mars
        return base_entry, self._build_descriptor(stacked), stacked
