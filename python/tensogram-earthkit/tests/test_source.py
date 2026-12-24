# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""Smoke tests for the ``earthkit.data.sources.tensogram`` entry point.

Covers the wiring only — not the data paths (those live in
:mod:`test_nonmars_path` and :mod:`test_mars_path`).  The three invariants
pinned here are:

* The entry point is discoverable by ``entrypoints.get_group_all``.
* The entry point loads our source class, and ``ekd.from_source`` builds it.
* A smoke ``ekd.from_source("tensogram", path)`` succeeds for both MARS
  and non-MARS files and returns an object exposing ``to_xarray``.
"""

from __future__ import annotations

from importlib.metadata import entry_points

import earthkit.data as ekd
import entrypoints
import pytest

from tensogram_earthkit import TensogramData, TensogramSource

# ---------------------------------------------------------------------------
# Entry-point discovery
# ---------------------------------------------------------------------------


class TestEntryPoint:
    def test_tensogram_source_entry_point_registered(self) -> None:
        """The ``tensogram`` source entry point is installed."""
        names = {e.name for e in entrypoints.get_group_all("earthkit.data.sources")}
        assert "tensogram" in names

    def test_source_entry_point_loads_the_source_class(self) -> None:
        """The entry point names the class itself, not its module.

        earthkit-data 1.4 calls whatever the entry point loads.  Earlier 1.x
        releases accept a class as well.
        """
        (entry,) = entry_points(group="earthkit.data.sources", name="tensogram")
        assert entry.load() is TensogramSource

    def test_from_source_builds_our_source(self, nonmars_tensogram_file) -> None:
        """earthkit-data's own lookup reaches our source class."""
        data = ekd.from_source("tensogram", str(nonmars_tensogram_file))
        assert isinstance(data, TensogramData)
        assert isinstance(data._reader.source, TensogramSource)


# ---------------------------------------------------------------------------
# Smoke: from_source returns something usable
# ---------------------------------------------------------------------------


class TestFromSourceSmoke:
    def test_from_source_with_mars_file(self, mars_tensogram_file) -> None:
        data = ekd.from_source("tensogram", str(mars_tensogram_file))
        assert data is not None
        assert hasattr(data, "to_xarray")

    def test_from_source_with_nonmars_file(self, nonmars_tensogram_file) -> None:
        data = ekd.from_source("tensogram", str(nonmars_tensogram_file))
        assert data is not None
        assert hasattr(data, "to_xarray")

    def test_from_source_with_missing_file(self, tmp_path) -> None:
        """Missing files raise a clear ``FileNotFoundError``.

        earthkit-data already raises this for unknown paths; we just
        assert our source doesn't hide the error under a different type.
        """
        missing = tmp_path / "does_not_exist.tgm"
        with pytest.raises(FileNotFoundError):
            ekd.from_source("tensogram", str(missing))
