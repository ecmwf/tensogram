"""Make the `.tgm` files of this folder with the published tensogram 0.24.0.

In `szip.tgm` the values of every object are stored right, but some of its
`szip_block_offsets` are wrong: libaec records where a reference sample interval
starts too early when the interval before ends in zero blocks (constant values)
and one block that is not.  Partial reads of 0.24.0 return wrong values here.
Run with that version only:

    uv venv ~/tmp/tgm024 && uv pip install --python ~/tmp/tgm024 \
        tensogram==0.24.0 numpy
    ~/tmp/tgm024/bin/python make.py

`exact.tgm` and `rewritten.tgm` show why a later version says in the frame
header, not in the descriptor, that offsets are exact.  `exact.tgm` is as that
version writes it: right offsets, and the header bit.  `rewritten.tgm` is what
0.24.0 makes of it when it writes the object again with other values: the same
list of offsets, now wrong, and no bit.

The script fails unless 0.24.0 itself returns a wrong part of every object with
wrong offsets.  The test that reads the files makes the same values again, so
the two must be changed together.
"""

from pathlib import Path

import numpy as np
import tensogram

assert tensogram.__version__ == "0.24.0", "this file must come from 0.24.0"

HERE = Path(__file__).parent
# Intervals of 4 blocks of 8 samples.
RSI, BLOCK = 4, 8
INTERVAL = RSI * BLOCK
SIZE = 6 * INTERVAL + 5
SZIP = {
    "compression": "szip",
    "szip_rsi": RSI,
    "szip_block_size": BLOCK,
    "szip_flags": 8,
}
# Bit 2 of the flags of a data object frame: the offsets are exact.
EXACT_BIT = 4


def values(dtype):
    """Noise, constant over the third block of every second interval."""
    data = ((np.arange(SIZE, dtype=np.uint32) * 37 + 11) % 251).astype(dtype)
    for start in range(0, SIZE, 2 * INTERVAL):
        data[start + 2 * BLOCK - 1 : start + 3 * BLOCK] = 5
    return data


def descriptor(data, **extra):
    return {
        "type": "ntensor",
        "shape": list(data.shape),
        "dtype": data.dtype.name,
        **SZIP,
        **extra,
    }


def objects():
    for dtype in (np.uint8, np.uint16, np.uint32):
        data = values(dtype)
        yield descriptor(data), data
    # Packed to 16 bits with a step of 1, so that the values are whole numbers.
    data = values(np.float64)
    params = {
        "sp_reference_value": 0.0,
        "sp_binary_scale_factor": 0,
        "sp_decimal_scale_factor": 0,
        "sp_bits_per_value": 16,
    }
    packed = descriptor(data, encoding="simple_packing", **params)
    # A descriptor that says "exact" about offsets that are not: a later version
    # takes a mark from the frame header only, and drops this one as it reads.
    yield {**packed, "szip_block_offsets_exact": True}, data
    yield packed, data


def check(message):
    """Fail unless the complete read is right and a partial one is not."""
    decoded = tensogram.decode(message).objects
    for index, ((desc, data), (got_desc, full)) in enumerate(
        zip(objects(), decoded, strict=True)
    ):
        assert np.array_equal(full, data), index
        assert "szip_block_offsets" in got_desc.params, index
        if "szip_block_offsets_exact" in desc:
            assert got_desc.params["szip_block_offsets_exact"] is True, index
        wrong = []
        for interval in range(SIZE // INTERVAL):
            start = interval * INTERVAL
            try:
                part = tensogram.decode_range(
                    message, index, [(start, BLOCK)], join=True
                )
            except (ValueError, RuntimeError):
                wrong.append(interval)
                continue
            if not np.array_equal(part, data[start : start + BLOCK]):
                wrong.append(interval)
        assert wrong, f"0.24.0 reads every part of object {index} right"
        print(f"object {index} ({desc['dtype']}): wrong intervals {wrong}")


def object_frames(message):
    """The place and the flags of the header of every data object frame."""
    found, at = [], 24
    while message[at : at + 2] == b"FR":
        kind = int.from_bytes(message[at + 2 : at + 4], "big")
        flags = int.from_bytes(message[at + 6 : at + 8], "big")
        length = int.from_bytes(message[at + 8 : at + 16], "big")
        if kind == 9:
            found.append((at, flags))
        at = (at + length + 7) // 8 * 8
    return found


def rewritten_pair():
    """8-bit samples without preprocessing, two intervals of 3 blocks of 8."""
    szip = {"szip_rsi": 3, "szip_block_size": 8, "szip_flags": 0}
    second = [i * 7 for i in range(24)]
    # The last block of the first interval is zero here: libaec is right.
    first = np.array([63] + [64] * 7 + [0] * 16 + second, dtype=np.uint8)
    # Here it is not, and follows a zero block: libaec is wrong, by a code that
    # makes up for what the other values made the first block longer.
    other = np.array([255] * 8 + [0] * 8 + [255] * 8 + second, dtype=np.uint8)

    exact = bytearray(
        tensogram.encode({"version": 3}, [(descriptor(first, **szip), first)])
    )
    ((at, flags),) = object_frames(exact)
    exact[at + 6 : at + 8] = (flags | EXACT_BIT).to_bytes(2, "big")
    exact = bytes(exact)
    assert not tensogram.validate(exact)["issues"], "0.24.0 faults the bit"

    old, decoded = tensogram.decode(exact).objects[0]
    assert np.array_equal(decoded, first)
    again = descriptor(other, **old.params)
    rewritten = bytes(tensogram.encode({"version": 3}, [(again, other)]))

    for message, data, right in ((exact, first, True), (rewritten, other, False)):
        desc, decoded = tensogram.decode(message).objects[0]
        assert np.array_equal(decoded, data)
        assert list(desc.params["szip_block_offsets"]) == [0, 72]
        ((_, flags),) = object_frames(message)
        assert bool(flags & EXACT_BIT) == right
        part = tensogram.decode_range(message, 0, [(24, 24)], join=True)
        assert np.array_equal(part, data[24:]) == right
    return exact, rewritten


message = bytes(tensogram.encode({"version": 3}, list(objects())))
check(message)
exact, rewritten = rewritten_pair()
for name, content in (
    ("szip.tgm", message),
    ("exact.tgm", exact),
    ("rewritten.tgm", rewritten),
):
    (HERE / name).write_bytes(content)
    print(f"{name}: {len(content)} bytes")
