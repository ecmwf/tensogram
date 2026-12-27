# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""Make the CCSDS streams of this folder with ecCodes from ECMWF open data.

usage: python make_streams.py FIELDS_00UTC.grib2 FIELD_TPRATE.grib2

README.md says which two files these are.  Each piece is a run of consecutive
values of one field, packed again by ecCodes as CCSDS at the field's own number
of bits.  The expected samples are the integers behind the values that ecCodes
reads back from that message, which it decompresses with libaec.
"""

import sys
from pathlib import Path

import eccodes as ec
import numpy as np

# output name, index of the source file, shortName, level, first value, values
PIECES = (
    ("r850_8bit", 0, "r", 850, 4096, 6144),
    ("gh300_12bit", 0, "gh", 300, 22784, 8190),
    ("tprate_16bit", 1, "tprate", None, 434176, 6144),
)


def read_field(path, short_name, level):
    """The values and the number of bits of one field of a GRIB file."""
    with open(path, "rb") as file:
        while (handle := ec.codes_grib_new_from_file(file)) is not None:
            try:
                if ec.codes_get(handle, "shortName") != short_name:
                    continue
                if level is not None and ec.codes_get(handle, "level") != level:
                    continue
                values = ec.codes_get_values(handle)
                return values, ec.codes_get(handle, "bitsPerValue")
            finally:
                ec.codes_release(handle)
    raise SystemExit(f"{path}: no field {short_name} at level {level}")


def pack(values, bits):
    """A CCSDS message of ecCodes holding `values` in one row."""
    handle = ec.codes_grib_new_from_samples("GRIB2")
    grid = {
        "gridType": "regular_ll",
        "Ni": len(values),
        "Nj": 1,
        "latitudeOfFirstGridPointInDegrees": 0,
        "latitudeOfLastGridPointInDegrees": 0,
        "longitudeOfFirstGridPointInDegrees": 0,
        "longitudeOfLastGridPointInDegrees": 1,
    }
    for key, value in grid.items():
        ec.codes_set(handle, key, value)
    ec.codes_set(handle, "packingType", "grid_ccsds")
    ec.codes_set(handle, "bitsPerValue", bits)
    ec.codes_set_values(handle, values)
    return handle


def stream_and_samples(handle):
    """The compressed data section, the samples it codes, and its settings."""

    def get(key):
        return ec.codes_get(handle, key)

    message = ec.codes_get_message(handle)
    start = get("offsetSection7")
    stream = message[start + 5 : start + get("section7Length")]

    bits = get("bitsPerValue")
    block_size, rsi, flags = (
        get("ccsdsBlockSize"),
        get("ccsdsRsi"),
        get("ccsdsFlags"),
    )
    reference = ec.codes_get_double(handle, "referenceValue")
    step = 2.0 ** get("binaryScaleFactor")
    decimal = 10.0 ** get("decimalScaleFactor")
    values = ec.codes_get_values(handle)
    samples = np.rint((values * decimal - reference) / step).astype(np.int64)
    if not np.allclose(
        (reference + samples * step) / decimal,
        values,
        rtol=0,
        atol=step / decimal * 1e-6,
    ):
        raise SystemExit("the values of ecCodes are not on the packing grid")
    if samples.min() < 0 or samples.max() >= 2**bits:
        raise SystemExit("a sample does not fit the number of bits")

    # The containers that the decoder writes with these flags: whole bytes,
    # most significant first when flag 4 is set.
    order = ">" if flags & 4 else "<"
    container = f"{order}u{(bits + 7) // 8}"
    settings = f"bits {bits}, block size {block_size}, rsi {rsi}, flags {flags}"
    return stream, samples.astype(container).tobytes(), settings


def main(sources):
    folder = Path(__file__).parent
    print("ecCodes", ec.codes_get_api_version())
    for name, source, short_name, level, first, count in PIECES:
        values, bits = read_field(sources[source], short_name, level)
        handle = pack(values[first : first + count], bits)
        stream, samples, settings = stream_and_samples(handle)
        ec.codes_release(handle)
        (folder / f"{name}.ccsds").write_bytes(stream)
        (folder / f"{name}.samples").write_bytes(samples)
        print(f"{name}: {settings}, {count} samples, stream {len(stream)} bytes")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1:])
