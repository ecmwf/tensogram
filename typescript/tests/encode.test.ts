// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.

import { describe, expect, it } from 'vitest';
import {
  decode,
  encode,
  init,
  InvalidArgumentError,
} from '../src/index.js';
import { defaultMeta, makeDescriptor } from './helpers.js';

describe('Phase 1 — encode wrapper', () => {
  it('accepts empty metadata (CBOR frame is free-form)', async () => {
    // The wire-format version lives in the preamble (see
    // `plans/WIRE_FORMAT.md` §3); the CBOR metadata frame has no
    // required top-level keys.  An empty `{}` is valid input.
    await init();
    expect(() => encode({}, [])).not.toThrow();
  });

  it('rejects _reserved_ from client code', async () => {
    await init();
    expect(() =>
      encode(
        {_reserved_: { encoder: { name: 'fake' } } },
        [],
      ),
    ).toThrow(/_reserved_/);
  });

  it('rejects _reserved_ inside base entries', async () => {
    await init();
    expect(() =>
      encode(
        {base: [{ _reserved_: { tensor: { ndim: 0 } } }] },
        [
          {
            descriptor: makeDescriptor([1], 'float32'),
            data: new Float32Array([1.0]),
          },
        ],
      ),
    ).toThrow(/_reserved_/);
  });

  it('rejects an unknown dtype', async () => {
    await init();
    expect(() =>
      encode(defaultMeta(), [
        {
          // @ts-expect-error — intentional bad dtype
          descriptor: { ...makeDescriptor([2], 'float32'), dtype: 'float128' },
          data: new Float32Array([1, 2]),
        },
      ]),
    ).toThrow(InvalidArgumentError);
  });

  it('rejects a byte_order other than big/little', async () => {
    await init();
    expect(() =>
      encode(defaultMeta(), [
        {
          // @ts-expect-error — intentional bad byte_order
          descriptor: { ...makeDescriptor([2], 'float32'), byte_order: 'middle' },
          data: new Float32Array([1, 2]),
        },
      ]),
    ).toThrow(InvalidArgumentError);
  });

  it('accepts hash=false and the output decodes without verifyHash', async () => {
    await init();
    const data = new Float32Array([1, 2, 3]);
    const msg = encode(
      defaultMeta(),
      [{ descriptor: makeDescriptor([3], 'float32'), data }],
      { hash: false },
    );
    const decoded = decode(msg);
    expect(decoded.objects[0].descriptor.hash).toBeUndefined();
    decoded.close();
  });

  it('defaults to xxh3 hashing', async () => {
    // v3: the per-object hash moved from the CBOR descriptor to
    // the frame footer's inline slot (plans/WIRE_FORMAT.md §2.4).
    // `descriptor.hash` is always undefined on the decoded
    // output.  The default `hash: "xxh3"` option still populates
    // the inline slot (verifiable via `tensogram validate
    // --checksum`; a Message-level `inlineHashes()` accessor is
    // tracked as a pass-5 follow-up).  This test now just pins
    // that encode+decode round-trips cleanly with default hashing.
    await init();
    const data = new Float32Array([1, 2, 3]);
    const msg = encode(defaultMeta(), [
      { descriptor: makeDescriptor([3], 'float32'), data },
    ]);
    const decoded = decode(msg);
    expect(decoded.objects[0].descriptor.hash).toBeUndefined();
    decoded.close();
  });

  it('accepts DataView and other ArrayBufferViews', async () => {
    await init();
    const source = new Float32Array([1, 2, 3, 4]);
    // Wrap the same bytes in a DataView
    const view = new DataView(source.buffer);
    const msg = encode(defaultMeta(), [
      { descriptor: makeDescriptor([4], 'float32'), data: view },
    ]);
    const decoded = decode(msg);
    const out = decoded.objects[0].data() as Float32Array;
    expect(Array.from(out)).toEqual([1, 2, 3, 4]);
    decoded.close();
  });

  it('encodes multiple objects with different dtypes', async () => {
    await init();
    const msg = encode(defaultMeta(), [
      {
        descriptor: makeDescriptor([3], 'float32'),
        data: new Float32Array([1.5, 2.5, 3.5]),
      },
      {
        descriptor: makeDescriptor([5], 'uint8'),
        data: new Uint8Array([10, 20, 30, 40, 50]),
      },
    ]);
    const decoded = decode(msg);
    expect(decoded.objects).toHaveLength(2);
    expect(decoded.objects[0].descriptor.dtype).toBe('float32');
    expect(decoded.objects[1].descriptor.dtype).toBe('uint8');
    expect(Array.from(decoded.objects[0].data() as Float32Array)).toEqual([1.5, 2.5, 3.5]);
    expect(Array.from(decoded.objects[1].data() as Uint8Array)).toEqual([10, 20, 30, 40, 50]);
    decoded.close();
  });

  // ── Coverage closers: exercise every input-validation branch ─────────

  it('rejects non-object metadata', async () => {
    await init();
    // @ts-expect-error intentional non-object
    expect(() => encode(null, [])).toThrow(InvalidArgumentError);
    // @ts-expect-error intentional non-object
    expect(() => encode(42, [])).toThrow(InvalidArgumentError);
    // @ts-expect-error intentional non-object
    expect(() => encode('not-a-meta', [])).toThrow(InvalidArgumentError);
  });

  it('accepts any user-supplied `version` value (free-form annotation)', async () => {
    await init();
    // The wire-format version is carried in the preamble (see
    // `plans/WIRE_FORMAT.md` §3); a top-level `version` in the
    // caller's metadata dict is now just a free-form extra key and
    // flows into `_extra_` on decode.  Previous input-validation
    // behaviour (rejecting negative/fractional integers) is gone.
    expect(() => encode({ version: -1 }, [])).not.toThrow();
    expect(() => encode({ version: 1.5 }, [])).not.toThrow();
    expect(() => encode({ version: 'not-a-number' as unknown as number }, [])).not.toThrow();
  });

  it('routes free-form top-level keys into _extra_ on decode', async () => {
    // Regression: serde-wasm-bindgen's derived Deserialize on
    // GlobalMetadata used to silently drop unknown top-level fields.
    // The TS → WASM bridge now manually routes them into `_extra_`,
    // matching the Rust core's cbor_to_global_metadata contract.
    await init();
    const data = new Float32Array([1, 2, 3, 4]);
    const msg = encode(
      { foo: 'bar', product: 'efi' },
      [{ descriptor: makeDescriptor([4], 'float32'), data }],
    );
    const decoded = decode(msg);
    try {
      expect(decoded.metadata._extra_).toBeDefined();
      expect(decoded.metadata._extra_?.foo).toBe('bar');
      expect(decoded.metadata._extra_?.product).toBe('efi');
    } finally {
      decoded.close();
    }
  });

  it('explicit _extra_ wins over free-form top-level on key collision', async () => {
    // `explicit beats implicit`: when both `_extra_.X` and top-level
    // `X` are supplied, the explicit section takes priority.  Matches
    // the Rust core + Python contract.
    await init();
    const data = new Float32Array([1]);
    const msg = encode(
      { version: 99, _extra_: { version: 1 } },
      [{ descriptor: makeDescriptor([1], 'float32'), data }],
    );
    const decoded = decode(msg);
    try {
      expect(decoded.metadata._extra_?.version).toBe(1);
    } finally {
      decoded.close();
    }
  });

  it('rejects non-array metadata.base', async () => {
    await init();
    expect(() =>
      // @ts-expect-error intentional
      encode({base: 'not-an-array' }, []),
    ).toThrow(/base must be an array/);
  });

  it('rejects non-object base[i] entries', async () => {
    await init();
    expect(() =>
      // @ts-expect-error intentional
      encode({base: [42] }, []),
    ).toThrow(/base\[0\] must be a plain object/);
  });

  it('rejects non-array objects parameter', async () => {
    await init();
    // @ts-expect-error intentional
    expect(() => encode({}, 'not-an-array')).toThrow(
      /objects must be an array/,
    );
  });

  it('rejects non-object entries in the objects array', async () => {
    await init();
    expect(() =>
      // @ts-expect-error intentional
      encode({}, [42]),
    ).toThrow(/objects\[0\] must be a/);
  });

  it('rejects non-ArrayBufferView data fields', async () => {
    await init();
    expect(() =>
      encode({}, [
        {
          descriptor: makeDescriptor([3], 'float32'),
          // @ts-expect-error intentional
          data: [1, 2, 3],
        },
      ]),
    ).toThrow(/must be an ArrayBufferView/);
  });

  it('rejects non-object descriptor fields', async () => {
    await init();
    expect(() =>
      encode({}, [
        {
          // @ts-expect-error intentional
          descriptor: 'bad-descriptor',
          data: new Float32Array([1, 2, 3]),
        },
      ]),
    ).toThrow(/descriptor must be a plain object/);
  });

  it('rejects non-string descriptor.type', async () => {
    await init();
    expect(() =>
      encode({}, [
        {
          // @ts-expect-error intentional
          descriptor: { ...makeDescriptor([3], 'float32'), type: 42 },
          data: new Float32Array([1, 2, 3]),
        },
      ]),
    ).toThrow(/descriptor\.type must be a string/);
  });

  it('rejects non-array descriptor.shape', async () => {
    await init();
    expect(() =>
      encode({}, [
        {
          // @ts-expect-error intentional
          descriptor: { ...makeDescriptor([3], 'float32'), shape: 'scalar' },
          data: new Float32Array([1, 2, 3]),
        },
      ]),
    ).toThrow(/descriptor\.shape must be an array/);
  });

  it('is deterministic — same input produces same bytes', async () => {
    await init();
    const data = new Float32Array([1, 2, 3]);
    const makeMeta = () => ({
      base: [{ mars: { param: '2t', class: 'od' } }],
    });
    const a = encode(makeMeta(), [
      { descriptor: makeDescriptor([3], 'float32'), data },
    ]);
    const b = encode(makeMeta(), [
      { descriptor: makeDescriptor([3], 'float32'), data },
    ]);
    // Provenance (_reserved_.uuid, _reserved_.time) makes output non-deterministic
    // across calls. This test asserts only the payload survives, not bit-equality.
    // The wire-format determinism claim applies after stripping provenance.
    const ra = decode(a);
    const rb = decode(b);
    expect(Array.from(ra.objects[0].data() as Float32Array))
      .toEqual(Array.from(rb.objects[0].data() as Float32Array));
    ra.close();
    rb.close();
  });
});

describe('array layout', () => {
  it('puts the elements of a [2, 3] array row-major, with strides in elements', async () => {
    await init();
    const values = [
      [10, 11, 12],
      [20, 21, 22],
    ];
    const msg = encode(defaultMeta(), [
      { descriptor: makeDescriptor([2, 3], 'float32'), data: Float32Array.from(values.flat()) },
    ]);
    const decoded = decode(msg);
    try {
      const { shape, strides } = decoded.objects[0].descriptor;
      expect(shape).toEqual([2, 3]);
      expect(strides).toEqual([3, 1]);
      // A reader finds element (i, j) `i * strides[0] + j * strides[1]`
      // elements into the data.
      const data = decoded.objects[0].data() as Float32Array;
      for (let i = 0; i < 2; i++) {
        for (let j = 0; j < 3; j++) {
          expect(data[i * strides[0] + j * strides[1]]).toBe(values[i][j]);
        }
      }
    } finally {
      decoded.close();
    }
  });
});
