# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""Make the fixtures that are not downloaded.

Needs the ecCodes tools (``grib_filter``, ``grib_set``, ``grib_get_data``) with
JPEG 2000 and PNG support. Run it from any folder::

    python3 make_small.py

It writes beside itself:

- ``small.grib2``: the 16 x 31 regular_ll sample, field t, values 0 to 495.
- ``small_jpeg.grib2``, ``small_png.grib2``: the same field, packed with
  JPEG 2000 and with PNG.
- ``multi_field.grib2``: one message of two fields, t (0 to 495) and r
  (1000 to 1495).
- ``short_data.grib2``: ``small.grib2`` packed with CCSDS and then relabelled
  as IEEE without repacking, so it holds fewer values than its grid.
- ``2t_ieee.grib2``: every fourth point of ``2t.grib2`` (1 degree), as IEEE.
"""

import pathlib
import struct
import subprocess
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
SAMPLE = "regular_ll_sfc_grib2"
POINTS = 16 * 31


def run(*command):
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


def sample():
    path = run("codes_info", "-s").strip()
    return str(pathlib.Path(path) / f"{SAMPLE}.tmpl")


def with_values(work, source, keys, values, target):
    """Write ``source`` with ``keys`` and then ``values`` set."""
    rules = work / "rules"
    settings = "".join(f"set {key}={value};\n" for key, value in keys.items())
    array = ",".join(repr(value) for value in values)
    rules.write_text(f'{settings}set values={{{array}}};\nwrite "{target}";\n')
    run("grib_filter", str(rules), str(source))


def repacked(source, packing, target):
    run("grib_set", "-r", "-s", f"packingType={packing}", str(source), str(target))


def sections(message):
    """The numbered sections of a GRIB edition 2 message, without sections 0 and 8."""
    position = 16
    while message[position : position + 4] != b"7777":
        length = struct.unpack(">I", message[position : position + 4])[0]
        yield message[position + 4], message[position : position + length]
        position += length


def multi_field(first, second):
    """One message: ``first``, and sections 4 to 7 of ``second``."""
    body = b"".join(section for _, section in sections(first))
    body += b"".join(section for number, section in sections(second) if number >= 4)
    total = 16 + len(body) + 4
    return first[:8] + struct.pack(">Q", total) + body + b"7777"


def every_fourth_point(source):
    """The values of the 721 x 1440 field ``source`` at every whole degree."""
    lines = run("grib_get_data", str(source)).splitlines()[1:]
    values = [float(line.split()[2]) for line in lines]
    return [
        values[row * 1440 + column]
        for row in range(0, 721, 4)
        for column in range(0, 1440, 4)
    ]


def main():
    with tempfile.TemporaryDirectory() as folder:
        work = pathlib.Path(folder)
        small = HERE / "small.grib2"
        with_values(
            work, sample(), {"paramId": 130, "bitsPerValue": 16}, range(POINTS), small
        )
        other = work / "r.grib2"
        with_values(
            work,
            sample(),
            {"paramId": 157, "bitsPerValue": 16},
            range(1000, 1000 + POINTS),
            other,
        )
        repacked(small, "grid_jpeg", HERE / "small_jpeg.grib2")
        repacked(small, "grid_png", HERE / "small_png.grib2")
        (HERE / "multi_field.grib2").write_bytes(
            multi_field(small.read_bytes(), other.read_bytes())
        )

        ccsds = work / "ccsds.grib2"
        repacked(small, "grid_ccsds", ccsds)
        run(
            "grib_set",
            "-s",
            "packingType=grid_ieee",
            str(ccsds),
            str(HERE / "short_data.grib2"),
        )

        degrees = {
            "Ni": 360,
            "Nj": 181,
            "iDirectionIncrementInDegrees": 1,
            "jDirectionIncrementInDegrees": 1,
            "longitudeOfLastGridPointInDegrees": 179,
            "packingType": '"grid_ieee"',
        }
        field = HERE / "2t.grib2"
        with_values(
            work, field, degrees, every_fourth_point(field), HERE / "2t_ieee.grib2"
        )


if __name__ == "__main__":
    main()
