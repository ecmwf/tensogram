"""Make the damaged files of this folder with the published tensogram 0.24.0.

0.24.0 accepted `simple_packing` with szip at any bit count, packed the values
without gaps and told szip that each took two bytes: the stored stream holds
damaged values.  Run with that version only:

    uv venv ~/tmp/tgm024 && uv pip install --python ~/tmp/tgm024 \\
        tensogram==0.24.0 numpy
    ~/tmp/tgm024/bin/python make.py

Each file is read back with 0.24.0 before it is written, to make sure that it
reads without an error and returns values far from those given.
"""

from pathlib import Path

import numpy as np
import tensogram

assert tensogram.__version__ == "0.24.0", "these files must come from 0.24.0"

HERE = Path(__file__).parent
N = 512
META = {"version": 3, "base": [{}]}
SMOOTH = 250.0 + 20.0 * np.sin(np.arange(N) * 0.05)


def descriptor(values, bits=12):
    finite = values[np.isfinite(values)]
    return {
        "type": "ntensor",
        "shape": [N],
        "dtype": "float64",
        "encoding": "simple_packing",
        "compression": "szip",
        "szip_rsi": 128,
        "szip_block_size": 16,
        "szip_flags": 8,
        **tensogram.compute_packing_params(finite, bits, 0),
    }


def buffered(values, **options):
    return bytes(tensogram.encode(META, [(descriptor(values), values)], **options))


def streamed(values):
    encoder = tensogram.StreamingEncoder({"version": 3})
    encoder.write_object(descriptor(values), values)
    return bytes(encoder.finish())


def write(name, message, values):
    decoded = tensogram.decode(message).objects[0][1]
    finite = np.isfinite(values)
    error = np.abs(decoded[finite] - values[finite]).max()
    assert error > 1.0, f"{name}: 0.24.0 reads it correctly (error {error})"
    assert np.array_equal(np.isnan(decoded), np.isnan(values))
    assert len(message) < 2048, f"{name}: {len(message)} bytes"
    (HERE / name).write_bytes(message)
    print(f"{name}: {len(message)} bytes, values wrong by up to {error:.1f}")


with_gap = SMOOTH.copy()
with_gap[100:110] = np.nan

write("buffered_12bit.tgm", buffered(SMOOTH), SMOOTH)
write("streamed_12bit.tgm", streamed(SMOOTH), SMOOTH)
write("masked_12bit.tgm", buffered(with_gap, allow_nan=True), with_gap)
