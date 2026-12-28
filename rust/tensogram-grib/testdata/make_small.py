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

Fields of other grids have the values 0, 1, 2 and so on, one for each point.
With a bitmap, every seventh point from the fourth is missing (9999).

- ``reduced_o8*.grib1`` and ``.grib2``: the octahedral reduced Gaussian grid O8
  (544 points) on a pressure level, plain, ``_bitmap`` and ``_ccsds``.
  ``reduced_o8_short.grib2`` holds fewer values than points, and
  ``reduced_o8_levels.grib2`` is on a model level, with ``pv``.
- ``reduced_n8.grib2``: a classic reduced Gaussian grid N8 (588 points).
- ``reduced_ll.grib2``: a reduced latitude/longitude grid (164 points).
- ``regular_gg.grib2``: the regular Gaussian grid F8 (512 points).
- ``level_500.grib2``: ``small.grib2`` at 500 hPa.
- ``small_bitmap.grib2``: ``small.grib2`` with a bitmap.
- ``rain_rate.grib2``: ``small.grib2`` as the total precipitation rate
  (paramId 260048, shortName tprate).
- ``soil.grib2``: ``small.grib2`` as the temperature of the soil layer from
  0.07 m to 0.28 m, which recent definitions call paramId 228139.
- ``accumulation.grib2``: ``small.grib2`` as total precipitation from step 0
  to step 6.
- ``earth_shape.grib2``: ``small.grib2`` on the sphere of 6367.47 km
  (``shapeOfTheEarth`` 0).
- ``scan_columns.grib2`` and ``scan_alternate_rows.grib2``: the regular_ll
  sample with ``jPointsAreConsecutive`` and ``alternativeRowScanning`` set.
- ``rotated_ll.grib2``, ``sh.grib2`` (T10), ``polar_stereographic.grib2``,
  ``lambert.grib2``, ``healpix.grib2`` (Nside 2), ``unstructured.grib2``.

The kinds of product, each as ``small.grib2`` with another product definition:

- ``ensemble.grib2`` (template 4.1, member 7 of 51, with the ECMWF local
  section), ``ensemble_accumulation.grib2`` (4.11),
  ``ensemble_mean.grib2`` (4.2), ``ensemble_mean_accumulation.grib2`` (4.12),
  ``probability.grib2`` (4.5, above a limit, so the other one is missing),
  ``probability_accumulation.grib2`` (4.9) and ``percentile.grib2`` (4.10).
- ``process.grib2``: an analysis with a background process, a process
  identifier and data cut-off times; ``no_cut_off.grib2`` codes the cut-off
  times as missing.
- ``member.grib1``, ``control.grib1`` and ``member_accumulation.grib1``:
  edition 1 with the ECMWF local definition 1.  ``accumulation.grib1`` is a
  single forecast.  ``seasonal.grib1`` has the local definition 16.

Fields with missing points, again every seventh point from the fourth:

- ``missing_ieee.grib2``: a bitmap, packed as IEEE.
- ``missing_complex.grib2`` and ``missing_spatial.grib2``: no bitmap, the
  complex packings code the missing values themselves.
- ``missing_all.grib2``: every point is missing.
- ``missing_and_9999.grib2``: a bitmap, and the value 9999 at the first point.
- ``bitmap_full_9999.grib2``: a bitmap that marks no point, and the value 9999
  at the first point.
- ``two_bits.grib2``: a bitmap, packed with 2 bits; the values are 9997, 9998
  and 10000.

Messages that say more than their derived keys do:

- ``level_3m5.grib2``: 3.5 m above ground.
- ``lake_bottom.grib2``: a layer down to the bottom of a lake, whose value is
  coded as missing.
- ``seconds.grib2``: a reference time of 12:30:45.
- ``minutes.grib2``: a forecast of 90 minutes, coded in minutes.
- ``local_parameter.grib2`` and ``.grib1``: parameters that ecCodes has no
  name for, discipline 192, category 201, number 220 and table 2, number 220.
- ``average.grib1``: an average of 30 values, 2 of them missing.
- ``mean_sea_level.grib2``: the pressure at mean sea level, the value of the
  surface coded as missing.
- ``double.grib2``: IEEE in double precision, the first value 1.00000001.

Damaged messages, and one that is sound:

- ``short_bitmap.grib2`` and ``.grib1``: half of the bitmap is cut off.
- ``wrong_count.grib2``: the bitmap marks one point fewer than the data section
  holds values for.
- ``predetermined_bitmap.grib2``: the message names a bitmap of the centre.
- ``multi_field_bitmap.grib2``: two fields, the second with the bitmap of the
  first (bitmap indicator 254).
"""

import pathlib
import struct
import subprocess
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
SAMPLE = "regular_ll_sfc_grib2"
POINTS = 16 * 31
# Half of the points per latitude, from the pole to the equator.
OCTAHEDRAL = [20, 24, 28, 32, 36, 40, 44, 48]
CLASSIC = [20, 25, 32, 36, 40, 45, 48, 48]
# The northernmost latitude of the Gaussian grids with 8 rows per hemisphere.
GAUSSIAN_NORTH = 81.651


def run(*command):
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


def sample(name=SAMPLE):
    path = run("codes_info", "-s").strip()
    return str(pathlib.Path(path) / f"{name}.tmpl")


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


def field(work, template, keys, points, target, bitmap=False):
    """Write a field of ``points`` points with the values 0, 1, 2 and so on."""
    values = list(range(points))
    keys = {"paramId": 130, **keys, "bitsPerValue": 16}
    if bitmap:
        keys |= {"missingValue": 9999, "bitmapPresent": 1}
        values = [9999 if i % 7 == 3 else i for i in range(points)]
    with_values(work, sample(template), keys, values, target)


def pl_keys(pl, edition=2):
    keys = {"pl": "{" + ",".join(map(str, pl)) + "}"}
    # Edition 2 codes the number of points, edition 1 computes it.
    if edition == 2:
        keys["numberOfDataPoints"] = sum(pl)
    return keys


def reduced_gaussian(work, half, target, edition=2, bitmap=False, template=None):
    pl = half + half[::-1]
    keys = {"N": 8, "Nj": 16, **pl_keys(pl, edition)}
    keys |= {
        "latitudeOfFirstGridPointInDegrees": GAUSSIAN_NORTH,
        "longitudeOfFirstGridPointInDegrees": 0,
        "latitudeOfLastGridPointInDegrees": -GAUSSIAN_NORTH,
        "longitudeOfLastGridPointInDegrees": round(360 - 360 / max(pl), 3),
    }
    template = template or f"reduced_gg_pl_32_grib{edition}"
    field(work, template, keys, sum(pl), target, bitmap)


def reduced_grids(work):
    for edition in (1, 2):
        name = f"reduced_o8.grib{edition}"
        reduced_gaussian(work, OCTAHEDRAL, HERE / name, edition)
        name = f"reduced_o8_bitmap.grib{edition}"
        reduced_gaussian(work, OCTAHEDRAL, HERE / name, edition, bitmap=True)
    reduced_gaussian(work, CLASSIC, HERE / "reduced_n8.grib2")
    reduced_gaussian(
        work,
        OCTAHEDRAL,
        HERE / "reduced_o8_levels.grib2",
        template="reduced_gg_ml_grib2",
    )
    ccsds = HERE / "reduced_o8_ccsds.grib2"
    repacked(HERE / "reduced_o8.grib2", "grid_ccsds", ccsds)
    run(
        "grib_set",
        "-s",
        "packingType=grid_ieee",
        str(ccsds),
        str(HERE / "reduced_o8_short.grib2"),
    )

    pl = [4, 12, 20, 28, 36, 28, 20, 12, 4]
    keys = {
        "Nj": 9,
        **pl_keys(pl),
        "latitudeOfFirstGridPointInDegrees": 90,
        "longitudeOfFirstGridPointInDegrees": 0,
        "latitudeOfLastGridPointInDegrees": -90,
        "longitudeOfLastGridPointInDegrees": 350,
        "jDirectionIncrementInDegrees": 22.5,
    }
    field(work, "reduced_ll_sfc_grib2", keys, sum(pl), HERE / "reduced_ll.grib2")


def other_grids(work):
    keys = {
        "N": 8,
        "Ni": 32,
        "Nj": 16,
        "numberOfDataPoints": 512,
        "latitudeOfFirstGridPointInDegrees": GAUSSIAN_NORTH,
        "longitudeOfFirstGridPointInDegrees": 0,
        "latitudeOfLastGridPointInDegrees": -GAUSSIAN_NORTH,
        "longitudeOfLastGridPointInDegrees": 348.75,
        "iDirectionIncrementInDegrees": 11.25,
    }
    field(work, "regular_gg_sfc_grib2", keys, 512, HERE / "regular_gg.grib2")

    level = {"typeOfLevel": '"isobaricInhPa"', "level": 500}
    field(work, SAMPLE, level, POINTS, HERE / "level_500.grib2")
    field(work, SAMPLE, {}, POINTS, HERE / "small_bitmap.grib2", bitmap=True)
    rain = {"paramId": 260048}
    field(work, SAMPLE, rain, POINTS, HERE / "rain_rate.grib2")
    soil = {
        "discipline": 2,
        "parameterCategory": 0,
        "parameterNumber": 2,
        "typeOfFirstFixedSurface": 106,
        "typeOfSecondFixedSurface": 106,
        "scaleFactorOfFirstFixedSurface": 2,
        "scaledValueOfFirstFixedSurface": 7,
        "scaleFactorOfSecondFixedSurface": 2,
        "scaledValueOfSecondFixedSurface": 28,
    }
    field(work, SAMPLE, soil, POINTS, HERE / "soil.grib2")
    accumulation = {"paramId": 228, "stepType": '"accum"', "startStep": 0, "endStep": 6}
    field(work, SAMPLE, accumulation, POINTS, HERE / "accumulation.grib2")
    earth = {"shapeOfTheEarth": 0}
    field(work, SAMPLE, earth, POINTS, HERE / "earth_shape.grib2")
    columns = {"jPointsAreConsecutive": 1}
    field(work, SAMPLE, columns, POINTS, HERE / "scan_columns.grib2")
    alternate = {"alternativeRowScanning": 1}
    field(work, SAMPLE, alternate, POINTS, HERE / "scan_alternate_rows.grib2")

    pole = {
        "latitudeOfSouthernPoleInDegrees": -40,
        "longitudeOfSouthernPoleInDegrees": 10,
    }
    field(work, "rotated_ll_sfc_grib2", pole, POINTS, HERE / "rotated_ll.grib2")

    truncation = {key: 10 for key in ("J", "K", "M")}
    truncation |= {key: 5 for key in ("JS", "KS", "MS")}
    field(work, "sh_sfc_grib2", truncation, 11 * 12, HERE / "sh.grib2")

    # The grid type comes first: setting it resets the rest of the grid.
    def grid(name, keys, points, target):
        keys = {"gridType": f'"{name}"', "numberOfDataPoints": points, **keys}
        field(work, "GRIB2", keys, points, HERE / target)

    xy = {"Nx": 10, "Ny": 8}
    grid("polar_stereographic", xy, 80, "polar_stereographic.grib2")
    grid("lambert", xy, 80, "lambert.grib2")
    grid("healpix", {"Nside": 2}, 48, "healpix.grib2")
    grid("unstructured_grid", {}, 100, "unstructured.grib2")


def products(work):
    ensemble = {
        "typeOfEnsembleForecast": 3,
        "perturbationNumber": 7,
        "numberOfForecastsInEnsemble": 51,
    }
    mean = {"derivedForecast": 4, "numberOfForecastsInEnsemble": 51}
    probability = {
        "forecastProbabilityNumber": 2,
        "totalNumberOfForecastProbabilities": 5,
        "probabilityType": 3,
        "scaleFactorOfLowerLimit": 1,
        "scaledValueOfLowerLimit": 25,
        "scaleFactorOfUpperLimit": "MISSING",
        "scaledValueOfUpperLimit": "MISSING",
    }
    accumulation = {"paramId": 228, "stepType": '"accum"', "startStep": 0, "endStep": 6}

    def product(target, template, keys):
        keys = {"productDefinitionTemplateNumber": template, **keys}
        field(work, SAMPLE, keys, POINTS, HERE / target)

    local = {
        "setLocalDefinition": 1,
        "localDefinitionNumber": 1,
        "marsType": '"pf"',
        "marsStream": '"enfo"',
    }
    product("ensemble.grib2", 1, {**local, "step": 12, **ensemble})
    product("ensemble_accumulation.grib2", 11, {**accumulation, **ensemble})
    product("ensemble_mean.grib2", 2, {"step": 12, **mean})
    product("ensemble_mean_accumulation.grib2", 12, {**accumulation, **mean})
    product("probability.grib2", 5, {"step": 12, **probability})
    product("probability_accumulation.grib2", 9, {**accumulation, **probability})
    product(
        "percentile.grib2",
        10,
        {"paramId": 228, "percentileValue": 90, "startStep": 0, "endStep": 6},
    )

    process = {
        "localTablesVersion": 1,
        "significanceOfReferenceTime": 0,
        "typeOfGeneratingProcess": 0,
        "backgroundProcess": 5,
        "generatingProcessIdentifier": 77,
        "hoursAfterDataCutoff": 3,
        "minutesAfterDataCutoff": 30,
    }
    field(work, SAMPLE, process, POINTS, HERE / "process.grib2")
    no_cut_off = {
        "hoursAfterDataCutoff": "MISSING",
        "minutesAfterDataCutoff": "MISSING",
    }
    field(work, SAMPLE, no_cut_off, POINTS, HERE / "no_cut_off.grib2")

    edition_1 = "regular_ll_sfc_grib1"
    member = {
        "marsType": '"pf"',
        "marsStream": '"enfo"',
        "perturbationNumber": 7,
        "numberOfForecastsInEnsemble": 51,
    }
    control = {
        "marsType": '"cf"',
        "marsStream": '"enfo"',
        "numberOfForecastsInEnsemble": 51,
    }
    field(work, edition_1, {**member, "step": 12}, POINTS, HERE / "member.grib1")
    field(work, edition_1, control, POINTS, HERE / "control.grib1")
    keys = {**accumulation, **member}
    field(work, edition_1, keys, POINTS, HERE / "member_accumulation.grib1")
    field(work, edition_1, accumulation, POINTS, HERE / "accumulation.grib1")
    seasonal = {"setLocalDefinition": 1, "localDefinitionNumber": 16}
    field(work, edition_1, seasonal, POINTS, HERE / "seasonal.grib1")


def missing_points(work):
    missing = [9999 if i % 7 == 3 else i for i in range(POINTS)]
    keys = {"paramId": 130, "bitsPerValue": 16, "missingValue": 9999}
    bitmap = {**keys, "bitmapPresent": 1}

    ieee = {**bitmap, "packingType": '"grid_ieee"'}
    with_values(work, sample(), ieee, missing, HERE / "missing_ieee.grib2")
    for name, packing in (
        ("missing_complex.grib2", "grid_complex"),
        ("missing_spatial.grib2", "grid_complex_spatial_differencing"),
    ):
        managed = {
            **keys,
            "packingType": f'"{packing}"',
            "missingValueManagementUsed": 1,
        }
        with_values(work, sample(), managed, missing, HERE / name)
    nothing = [9999] * POINTS
    with_values(work, sample(), bitmap, nothing, HERE / "missing_all.grib2")

    # Here the marker of the missing points is not 9999, which is a value.
    other = {**bitmap, "missingValue": -1}
    values = [9999 if i == 0 else -1 if i % 7 == 3 else i for i in range(POINTS)]
    with_values(work, sample(), other, values, HERE / "missing_and_9999.grib2")
    values = [9999 if i == 0 else i for i in range(POINTS)]
    with_values(work, sample(), other, values, HERE / "bitmap_full_9999.grib2")


def coded_identities(work):
    def message(target, keys, template=SAMPLE):
        field(work, template, keys, POINTS, HERE / target)

    height = {
        "typeOfFirstFixedSurface": 103,
        "scaleFactorOfFirstFixedSurface": 1,
        "scaledValueOfFirstFixedSurface": 35,
    }
    message("level_3m5.grib2", height)
    message("lake_bottom.grib2", {"typeOfLevel": '"lakeBottom"'})
    message("seconds.grib2", {"hour": 12, "minute": 30, "second": 45})
    minutes = {"indicatorOfUnitOfTimeRange": 0, "forecastTime": 90}
    message("minutes.grib2", minutes)
    local = {"discipline": 192, "parameterCategory": 201, "parameterNumber": 220}
    message("local_parameter.grib2", local)
    edition_1 = "regular_ll_sfc_grib1"
    local = {"table2Version": 2, "indicatorOfParameter": 220}
    message("local_parameter.grib1", local, edition_1)
    average = {
        "indicatorOfUnitOfTimeRange": 1,
        "timeRangeIndicator": 3,
        "P1": 0,
        "P2": 24,
        "numberIncludedInAverage": 30,
        "numberMissingFromAveragesOrAccumulations": 2,
    }
    message("average.grib1", average, edition_1)
    pressure = {
        "paramId": 151,
        "scaleFactorOfFirstFixedSurface": "MISSING",
        "scaledValueOfFirstFixedSurface": "MISSING",
    }
    message("mean_sea_level.grib2", pressure)

    keys = {"paramId": 130, "packingType": '"grid_ieee"', "precision": 2}
    values = [1.00000001 if i == 0 else i for i in range(POINTS)]
    with_values(work, sample(), keys, values, HERE / "double.grib2")

    keys = {
        "paramId": 130,
        "bitsPerValue": 2,
        "missingValue": -1,
        "bitmapPresent": 1,
    }
    values = [-1 if i % 7 == 3 else (9997, 9998, 10000)[i % 3] for i in range(POINTS)]
    with_values(work, sample(), keys, values, HERE / "two_bits.grib2")


def with_section(message, number, change):
    """``message``, edition 2, with its section ``number`` changed by ``change``."""
    body = b""
    for found, section in sections(message):
        if found == number:
            section = change(section)
            section = struct.pack(">I", len(section)) + section[4:]
        body += section
    total = 16 + len(body) + 4
    return message[:8] + struct.pack(">Q", total) + body + b"7777"


def without_half_the_bitmap(message):
    """``message``, edition 1, with half of its bitmap cut off."""
    start = 8 + int.from_bytes(message[8:11], "big")
    start += int.from_bytes(message[start : start + 3], "big")
    length = int.from_bytes(message[start : start + 3], "big")
    half = 6 + (length - 6) // 2
    section = half.to_bytes(3, "big") + bytes([0]) + message[start + 4 : start + half]
    body = message[8:start] + section + message[start + length :]
    total = 8 + len(body)
    return message[:4] + total.to_bytes(3, "big") + message[7:8] + body


def damaged(work):
    bitmap = (HERE / "small_bitmap.grib2").read_bytes()
    half = with_section(bitmap, 6, lambda s: s[: 6 + (len(s) - 6) // 2])
    (HERE / "short_bitmap.grib2").write_bytes(half)
    cleared = with_section(bitmap, 6, lambda s: s[:6] + bytes([s[6] & 0x7F]) + s[7:])
    (HERE / "wrong_count.grib2").write_bytes(cleared)
    named = with_section(bitmap, 6, lambda s: s[:5] + bytes([5]))
    (HERE / "predetermined_bitmap.grib2").write_bytes(named)

    second = with_section(bitmap, 6, lambda s: s[:5] + bytes([254]))
    (HERE / "multi_field_bitmap.grib2").write_bytes(multi_field(bitmap, second))

    source = work / "bitmap.grib1"
    field(work, "regular_ll_sfc_grib1", {}, POINTS, source, bitmap=True)
    cut = without_half_the_bitmap(source.read_bytes())
    (HERE / "short_bitmap.grib1").write_bytes(cut)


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
        source = HERE / "2t.grib2"
        with_values(
            work, source, degrees, every_fourth_point(source), HERE / "2t_ieee.grib2"
        )

        reduced_grids(work)
        other_grids(work)
        products(work)
        missing_points(work)
        coded_identities(work)
        damaged(work)


if __name__ == "__main__":
    main()
