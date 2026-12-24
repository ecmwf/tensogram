"""Make `szip.tgm` of this folder with the published tensogram 0.24.0.

Every object in it is one that 0.24.0 stored correctly, so later versions must
read it: whole and short last intervals, constant and tiny fields, buffered and
streamed.  Run with that version only:

    uv venv ~/tmp/tgm024 && uv pip install --python ~/tmp/tgm024 \\
        tensogram==0.24.0 numpy
    ~/tmp/tgm024/bin/python make.py

Each message is read back with 0.24.0 first, and the hash of the values it
returns is kept in the metadata of the message.
"""

from pathlib import Path

import numpy as np
import tensogram

assert tensogram.__version__ == "0.24.0", "these files must come from 0.24.0"

HERE = Path(__file__).parent
# Intervals of 16 samples.
SZIP = {"compression": "szip", "szip_rsi": 2, "szip_block_size": 8, "szip_flags": 8}
LENGTHS = [0, 1, 16, 17, 40]


def noise(n):
    return np.random.default_rng(1).uniform(227.0, 274.0, n)


def constant(n):
    return np.full(n, 273.15)


def descriptor(values, **extra):
    return {
        "type": "ntensor",
        "shape": list(values.shape),
        "dtype": values.dtype.name,
        **SZIP,
        **extra,
    }


def packed(values, bits):
    params = tensogram.compute_packing_params(values, bits, 0)
    return descriptor(values, encoding="simple_packing", **params), values


def plain(values):
    return descriptor(values), values


def shuffled(values):
    return descriptor(values, filter="shuffle", shuffle_element_size=values.itemsize), values


def objects():
    for n in LENGTHS:
        for values in (noise(n), constant(n)):
            for bits in (8, 16, 24, 32):
                if n:
                    yield packed(values, bits)
            yield plain((values * 3 % 251).astype(np.uint8))
            yield plain(values.astype(np.int16))
            yield plain((values * 1e6).astype(np.uint32))
            yield plain(values.astype(np.float32))
            yield shuffled(values)
            yield shuffled(values.astype(np.int16))


def buffered(pairs, meta):
    return bytes(tensogram.encode(meta, pairs))


def streamed(pairs, meta):
    encoder = tensogram.StreamingEncoder(meta)
    for desc, values in pairs:
        encoder.write_object(desc, values)
    return bytes(encoder.finish())


def message(write, pairs):
    written = write(pairs, {"version": 3})
    digests = []
    for (desc, values), (_, decoded) in zip(pairs, tensogram.decode(written).objects, strict=True):
        assert decoded.shape == values.shape
        if desc.get("encoding") != "simple_packing":
            assert np.array_equal(decoded, values), desc
        else:
            step = 2.0 ** desc["sp_binary_scale_factor"]
            assert np.abs(decoded - values).max() <= step, desc
        digests.append(tensogram.compute_hash(decoded.tobytes()))
    return written, ",".join(digests)


pairs = list(objects())
file = b""
for write in (buffered, streamed):
    _, digests = message(write, pairs)
    file += write(pairs, {"version": 3, "decoded_xxh3": digests})
(HERE / "szip.tgm").write_bytes(file)
print(f"2 messages of {len(pairs)} objects, {len(file)} bytes")
