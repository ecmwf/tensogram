# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""Example 22 — unstructured points and chunked arrays in xarray

A feature-extraction result (a polygon cut out of a reduced Gaussian grid,
say) is a cloud of points: every point has its own latitude and longitude.
A producer that bounds its message size writes one message per
(member, step) and may split a long field into several blocks.

Covers:
  - ``dim_names: ["point"]`` on coordinate and field objects, so lat, lon
    and every field share one ``point`` dimension
  - ``chunk_offset``: blocks of one array, here spread over messages,
    joined by ``open_datasets()`` and read block by block
  - MARS keys in ``_extra_`` (``mars.number``, ``mars.step``) and in
    ``base[i]`` (``mars.levelist``) becoming outer dimensions
  - a running index (``coverage``) kept as a label, not an axis

Prerequisites:
  pip install tensogram-xarray   # or: pip install -e python/tensogram-xarray/
"""

import tempfile
from pathlib import Path

import numpy as np
import tensogram
import tensogram_xarray

N_POINTS = 1000
BLOCK = 400  # values per object: each field is three blocks


def write_result(path: Path) -> None:
    rng = np.random.default_rng(0)
    lat = rng.uniform(45.8, 47.8, N_POINTS)
    lon = rng.uniform(5.9, 10.5, N_POINTS)

    with tensogram.TensogramFile.create(str(path)) as f:
        coverage = 0
        for number in (0, 1, 2):
            for step in (0, 1, 2, 3):
                extra = {
                    "coverage": coverage,
                    "mars": {"class": "od", "number": number, "step": step},
                }
                arrays = [("latitude", None, lat), ("longitude", None, lon)]
                for level in (500, 850):
                    arrays.append(("t", level, rng.normal(260, 5, N_POINTS)))
                for name, level, values in arrays:
                    for start in range(0, N_POINTS, BLOCK):
                        block = values[start : start + BLOCK]
                        base = {
                            "name": name,
                            "dim_names": ["point"],
                            "chunk_offset": [start],
                        }
                        if level is not None:
                            base["mars"] = {"param": "130", "levelist": level}
                        desc = {
                            "type": "ntensor",
                            "shape": [block.size],
                            "dtype": "float64",
                            "compression": "zstd",
                        }
                        f.append({"base": [base], "_extra_": extra}, [(desc, block)])
                coverage += 1


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "points.tgm"
        write_result(path)

        (ds,) = tensogram_xarray.open_datasets(str(path))
        print(ds)

        t = ds["t"]
        assert t.dims == ("mars.number", "mars.step", "mars.levelist", "point")
        assert t.shape == (3, 4, 2, N_POINTS)
        assert ds["latitude"].dims == ("point",)
        assert ds["coverage"].dims == ("mars.number", "mars.step")

        # One field, across block boundaries: only the blocks touched are decoded.
        member = t.sel({"mars.number": 2, "mars.step": 3, "mars.levelist": 850})
        print(
            "points 350-450 of member 2, step 3, 850 hPa:",
            member[350:450].values[:3],
            "...",
        )

        # A box on the points, as a mask on the point coordinates.
        box = (ds["latitude"] > 46.5) & (ds["longitude"] < 8.0)
        print("points in the box:", int(box.sum()))
        print(
            "box mean per (step, level):",
            t.where(box).mean(("mars.number", "point")).values,
        )


if __name__ == "__main__":
    main()
