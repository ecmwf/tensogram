# (C) Copyright 2026- ECMWF and individual contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation nor
# does it submit to any jurisdiction.

"""A NumPy array is taken only under a dtype that its type fits."""

from __future__ import annotations

import asyncio
import collections.abc
import re
import sys

import numpy as np
import pytest
import tensogram

# Bytes of one element of each dtype (a bitmask packs eight elements in one).
WIDTHS = {
    "float16": 2,
    "bfloat16": 2,
    "float32": 4,
    "float64": 8,
    "complex64": 8,
    "complex128": 16,
    "int8": 1,
    "int16": 2,
    "int32": 4,
    "int64": 8,
    "uint8": 1,
    "uint16": 2,
    "uint32": 4,
    "uint64": 8,
    "bitmask": None,
}

# The NumPy types that a dtype accepts, besides the arrays of bytes, which any
# dtype accepts.
BYTE_TYPES = ["uint8", "int8"]
ACCEPTED = {
    "float16": ["uint16"],
    "bfloat16": ["uint16"],
    "float32": ["float32"],
    "float64": ["float64"],
    "complex64": ["float32"],
    "complex128": ["float64"],
    "int8": [],
    "int16": ["int16"],
    "int32": ["int32"],
    "int64": ["int64"],
    "uint8": [],
    "uint16": ["uint16"],
    "uint32": ["uint32"],
    "uint64": ["uint64"],
    "bitmask": [],
}

# Arrays of the dtype's own type that have to be given in another form, and the
# form that the error names.
OWN_TYPE_FORMS = {
    "float16": "a.view(np.uint16)",
    "complex64": "np.ravel(a).view(np.float32)",
    "complex128": "np.ravel(a).view(np.float64)",
}

COUNT = 16


def _numbers(array_type):
    return lambda: np.arange(1, COUNT + 1).astype(array_type)


ARRAY_TYPES = {
    name: _numbers(name)
    for name in [
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "int8",
        "int16",
        "int32",
        "int64",
        "float16",
        "float32",
        "float64",
        "complex64",
        "complex128",
    ]
}
ARRAY_TYPES |= {
    "bool": lambda: np.arange(COUNT) % 2 == 0,
    "longdouble": _numbers(np.longdouble),
    "datetime64": lambda: np.arange(COUNT).astype("M8[ns]"),
    "timedelta64": lambda: np.arange(COUNT).astype("m8[s]"),
    "bytes_": lambda: np.full(COUNT, b"a", dtype="S1"),
    "str_": lambda: np.full(COUNT, "a", dtype="U2"),
    "object": lambda: np.arange(COUNT, dtype=object),
    "void2": lambda: np.zeros(COUNT, dtype="V2"),
    "structured2": lambda: np.zeros(COUNT, dtype=[("a", "u1"), ("b", "u1")]),
    "structured4": lambda: np.zeros(COUNT, dtype=[("a", "<i2"), ("b", "<i2")]),
}

ACCEPTED_PAIRS = [(d, t) for d, typed in ACCEPTED.items() for t in typed + BYTE_TYPES]
REFUSED_PAIRS = [
    (dtype, array_type)
    for dtype in ACCEPTED
    for array_type in ARRAY_TYPES
    if (dtype, array_type) not in ACCEPTED_PAIRS
    and not (array_type == dtype and dtype in OWN_TYPE_FORMS)
]


def _descriptor(dtype, data, byte_order=None):
    """A descriptor that ``data`` has exactly the bytes for, so that only its
    type can be what is refused."""
    width = WIDTHS[dtype]
    shape = [data.nbytes * 8] if width is None else [data.nbytes // width]
    descriptor = {"type": "ntensor", "shape": shape, "dtype": dtype}
    if byte_order is not None:
        descriptor["byte_order"] = byte_order
    return descriptor


# ── Every way an array comes in ──────────────────────────────────────────────


def _encode(descriptor, data, _tmp_path):
    return bytes(tensogram.encode({}, [(descriptor, data)]))


def _append(descriptor, data, tmp_path):
    path = str(tmp_path / "f.tgm")
    with tensogram.TensogramFile.create(path) as file:
        file.append({}, [(descriptor, data)])
    with tensogram.TensogramFile.open(path) as file:
        return bytes(file.read_message(0))


def _streaming(descriptor, data, _tmp_path):
    encoder = tensogram.StreamingEncoder({})
    encoder.write_object(descriptor, data)
    return bytes(encoder.finish())


def _async_streaming(descriptor, data, _tmp_path):
    async def write():
        encoder = await tensogram.AsyncStreamingEncoder.create({})
        await encoder.write_object(descriptor, data)
        return await encoder.finish()

    return asyncio.run(write())


ENTRY_POINTS = {
    "encode": _encode,
    "append": _append,
    "streaming": _streaming,
    "async_streaming": _async_streaming,
}


@pytest.fixture(params=ENTRY_POINTS, ids=str)
def write(request, tmp_path):
    entry_point = ENTRY_POINTS[request.param]
    return lambda descriptor, data: entry_point(descriptor, data, tmp_path)


def _stored_bytes(message):
    _, [(_, stored)] = tensogram.decode(message, native_byte_order=False)
    return np.asarray(stored).tobytes()


def _expected_bytes(dtype, data, byte_order):
    """Bytes are stored as they are; anything wider in the declared order."""
    if data.itemsize == 1 or byte_order == sys.byteorder:
        return data.tobytes()
    unit = WIDTHS[dtype] // (2 if dtype.startswith("complex") else 1)
    return np.frombuffer(data.tobytes(), dtype=f"u{unit}").byteswap().tobytes()


@pytest.mark.parametrize("byte_order", ["little", "big"])
@pytest.mark.parametrize(("dtype", "array_type"), ACCEPTED_PAIRS)
def test_accepted_array_type_keeps_its_values(dtype, array_type, byte_order, write):
    data = ARRAY_TYPES[array_type]()

    message = write(_descriptor(dtype, data, byte_order), data)

    assert _stored_bytes(message) == _expected_bytes(dtype, data, byte_order)


@pytest.mark.parametrize(("dtype", "array_type"), REFUSED_PAIRS)
def test_other_array_type_is_refused(dtype, array_type, write):
    data = ARRAY_TYPES[array_type]()
    names_both = f"'{re.escape(data.dtype.name)}'.*'{dtype}'"
    says_what_to_do = "convert the array or correct the descriptor's dtype"

    with pytest.raises(ValueError, match=f"{names_both}.*{says_what_to_do}"):
        write(_descriptor(dtype, data), data)


@pytest.mark.parametrize(("dtype", "form"), OWN_TYPE_FORMS.items())
def test_array_of_the_own_type_that_needs_another_form(dtype, form, write):
    data = ARRAY_TYPES[dtype]()
    says = f"a '{dtype}' array is not taken as it is, dtype '{dtype}' takes .*{re.escape(form)}"

    with pytest.raises(ValueError, match=says):
        write(_descriptor(dtype, data), data)

    # The form that the error names is taken, and keeps the values.
    given = eval(form, {"np": np, "a": data})
    _, [(_, decoded)] = tensogram.decode(write(_descriptor(dtype, data), given))
    assert np.array_equal(decoded, data)


@pytest.mark.parametrize(
    ("array_type", "dtype", "advice"),
    [
        ("int32", "float32", "a float32 array"),
        ("int32", "float16", "a uint16 array of its bits"),
        ("int16", "bfloat16", "a uint16 array of its bits"),
        ("int64", "complex64", "a float32 array of its parts"),
        ("bool", "bitmask", "np.packbits"),
        ("bool", "uint8", "a uint8 array"),
        ("datetime64", "int64", "an int64 array"),
    ],
)
def test_the_error_says_what_the_dtype_takes(array_type, dtype, advice):
    data = ARRAY_TYPES[array_type]()

    with pytest.raises(ValueError, match=re.escape(advice)):
        _encode(_descriptor(dtype, data), data, None)


@pytest.mark.parametrize(
    ("dtype", "array_type"),
    [
        ("int32", "int32"),
        ("float32", "float32"),
        ("complex64", "float32"),
        ("float16", "uint16"),
    ],
)
def test_array_in_the_other_byte_order_keeps_its_values(dtype, array_type, write):
    values = ARRAY_TYPES[array_type]()
    data = values.astype(values.dtype.newbyteorder())

    message = write(_descriptor(dtype, data), data)

    _, [(_, decoded)] = tensogram.decode(message)
    assert np.asarray(decoded).tobytes() == values.tobytes()


@pytest.mark.parametrize("dtype", ACCEPTED)
@pytest.mark.parametrize("bytes_like", [bytes, bytearray, memoryview])
def test_raw_bytes_fit_any_dtype(bytes_like, dtype, write):
    raw = bytes(range(16))

    message = write(_descriptor(dtype, np.frombuffer(raw, np.uint8)), bytes_like(raw))

    assert _stored_bytes(message) == raw


# ── Sequences of numbers ─────────────────────────────────────────────────────
#
# Without a buffer there are no bytes, only numbers.  Under ``uint8`` those are
# the values; under another dtype each would be stored as one byte of a value.


class _Numbers(collections.abc.Sequence):
    """A sequence that is neither a ``list`` nor a ``tuple``."""

    def __init__(self, values):
        self._values = list(values)

    def __getitem__(self, index):
        return self._values[index]

    def __len__(self):
        return len(self._values)


SEQUENCES = [list, tuple, lambda values: range(values[0], values[-1] + 1), _Numbers]
SEQUENCE_IDS = ["list", "tuple", "range", "Sequence"]

# What the error advises for a sequence of numbers, by dtype.
ARRAY_OF_NUMBERS = {
    "float16": "np.asarray(data, dtype=np.float16).view(np.uint16)",
    "float32": "np.asarray(data, dtype=np.float32)",
    "float64": "np.asarray(data, dtype=np.float64)",
    "complex64": "np.ravel(np.asarray(data, dtype=np.complex64)).view(np.float32)",
    "complex128": "np.ravel(np.asarray(data, dtype=np.complex128)).view(np.float64)",
    "int8": "np.asarray(data, dtype=np.int8)",
    "int16": "np.asarray(data, dtype=np.int16)",
    "int32": "np.asarray(data, dtype=np.int32)",
    "int64": "np.asarray(data, dtype=np.int64)",
    "uint16": "np.asarray(data, dtype=np.uint16)",
    "uint32": "np.asarray(data, dtype=np.uint32)",
    "uint64": "np.asarray(data, dtype=np.uint64)",
    "bitmask": "np.packbits(data)",
}


def _vector(dtype, count):
    return {"type": "ntensor", "shape": [count], "dtype": dtype}


@pytest.mark.parametrize("sequence", SEQUENCES, ids=SEQUENCE_IDS)
def test_sequence_of_integers_is_taken_under_uint8(sequence, write):
    message = write(_vector("uint8", 4), sequence([1, 2, 3, 4]))

    _, [(_, decoded)] = tensogram.decode(message)
    assert decoded.tolist() == [1, 2, 3, 4]


@pytest.mark.parametrize("dtype", [d for d in ACCEPTED if d != "uint8"])
@pytest.mark.parametrize("sequence", SEQUENCES, ids=SEQUENCE_IDS)
def test_sequence_of_numbers_is_refused_under_another_dtype(sequence, dtype, write):
    # As many integers as the dtype has bytes: taken as bytes, they would fit.
    data = sequence(list(range(1, 17)))
    count = 128 if dtype == "bitmask" else 16 // WIDTHS[dtype]
    says = f"a '{type(data).__name__}' under dtype '{dtype}'"

    with pytest.raises(ValueError, match=f"{says}.*np\\."):
        write(_vector(dtype, count), data)


@pytest.mark.parametrize("data", [[1.5, -2.0], [300, -1], [[1, 2]], [], "ab", 7, None])
def test_other_objects_without_a_buffer_get_the_same_advice(data, write):
    with pytest.raises(ValueError, match=r"under dtype 'float32'.*np\.asarray"):
        write(_vector("float32", 2), data)


@pytest.mark.parametrize(("dtype", "advice"), ARRAY_OF_NUMBERS.items())
def test_the_array_that_the_error_advises_is_taken(dtype, advice, write):
    values = [1, 0, 1, 1, 0, 0, 1, 0]
    descriptor = _vector(dtype, len(values))

    with pytest.raises(ValueError, match=re.escape(advice)):
        write(descriptor, values)

    given = eval(advice, {"np": np, "data": values})
    _, [(_, decoded)] = tensogram.decode(write(descriptor, given))
    decoded = np.asarray(decoded)
    if dtype == "bitmask":
        decoded = np.unpackbits(decoded)
    elif dtype == "float16":
        assert decoded.dtype == np.float16
    assert decoded.tolist() == values


def test_ml_dtypes_bfloat16_arrays_are_given_as_their_bits(write):
    ml_dtypes = pytest.importorskip("ml_dtypes")
    values = np.array([1.5, -2.0, 3.25, 8.0], dtype=ml_dtypes.bfloat16)

    with pytest.raises(ValueError, match="a 'bfloat16' array is not taken as it is"):
        write(_descriptor("bfloat16", values), values)
    for dtype in ["float16", "uint16", "int16"]:
        with pytest.raises(ValueError, match=f"'bfloat16' does not fit .*'{dtype}'"):
            write(_descriptor(dtype, values), values)

    bits = values.view(np.uint16)
    _, [(_, decoded)] = tensogram.decode(write(_descriptor("bfloat16", bits), bits))
    assert np.asarray(decoded).tobytes() == values.tobytes()
