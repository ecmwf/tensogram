"""Make `szip.tgm` of this folder with the published tensogram 0.24.0.

The values of every object are stored right, but some of its
`szip_block_offsets` are wrong: libaec records where a reference sample interval
starts too early when the interval before ends in zero blocks (constant values)
and one block that is not.  Partial reads of 0.24.0 return wrong values here.
Run with that version only:

    uv venv ~/tmp/tgm024 && uv pip install --python ~/tmp/tgm024 \
        tensogram==0.24.0 numpy
    ~/tmp/tgm024/bin/python make.py

The script fails unless 0.24.0 itself returns a wrong part of every object.
The test that reads the file makes the same values again, so the two must be
changed together.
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
# A later version vouches for its offsets with a parameter of this name, which
# 0.24.0 keeps when it writes an object again, with other offsets.
STALE_MARK = "0123456789abcdef"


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
    data = values(np.uint8)
    yield descriptor(data, szip_block_offsets_exact=STALE_MARK), data
    # Packed to 16 bits with a step of 1, so that the values are whole numbers.
    data = values(np.float64)
    params = {
        "sp_reference_value": 0.0,
        "sp_binary_scale_factor": 0,
        "sp_decimal_scale_factor": 0,
        "sp_bits_per_value": 16,
    }
    yield descriptor(data, encoding="simple_packing", **params), data


def check(message):
    """Fail unless the complete read is right and a partial one is not."""
    decoded = tensogram.decode(message).objects
    for index, ((desc, data), (got_desc, full)) in enumerate(
        zip(objects(), decoded, strict=True)
    ):
        assert np.array_equal(full, data), index
        assert "szip_block_offsets" in got_desc.params, index
        if "szip_block_offsets_exact" in desc:
            assert got_desc.params["szip_block_offsets_exact"] == STALE_MARK, index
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


message = bytes(tensogram.encode({"version": 3}, list(objects())))
check(message)
(HERE / "szip.tgm").write_bytes(message)
print(f"szip.tgm: {len(message)} bytes")
