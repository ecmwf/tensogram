// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.

/**
 * A typed array is stored in the byte order its descriptor declares, whatever
 * the host's.  The bytes of a `Uint8Array` or `DataView` are stored as they
 * are: the descriptor says what they hold.
 */

import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  ComplexArray,
  decode,
  encode,
  getFloat16ArrayCtor,
  hasNativeFloat16Array,
  InvalidArgumentError,
  StreamingEncoder,
  TensogramFile,
} from '../src/index.js';
import type { ByteOrder, DataObjectDescriptor, Dtype } from '../src/index.js';
import { defaultMeta, initOnce, makeDescriptor } from './helpers.js';

initOnce();

const ORDERS: ByteOrder[] = ['little', 'big'];

const ARRAYS: Array<[Dtype, ArrayBufferView & ArrayLike<number | bigint>]> = [
  ['int16', new Int16Array([1, -2, 300])],
  ['uint32', new Uint32Array([1, 2, 0x01020304])],
  ['float32', new Float32Array([1.5, -2.25, 1000])],
  ['float64', new Float64Array([1.5, -2.25, 1000])],
  ['int64', new BigInt64Array([1n, -2n, 300n])],
];

/** The bytes the values of `values` have in `order`. */
function bytesIn(values: ArrayBufferView, order: ByteOrder, width: number): number[] {
  const bytes = new Uint8Array(values.buffer, values.byteOffset, values.byteLength).slice();
  const hostLittle = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;
  if ((order === 'little') !== hostLittle) {
    for (let start = 0; start < bytes.length; start += width) {
      bytes.subarray(start, start + width).reverse();
    }
  }
  return Array.from(bytes);
}

function encoded(descriptor: DataObjectDescriptor, data: ArrayBufferView): Uint8Array[] {
  const streaming = new StreamingEncoder(defaultMeta());
  streaming.writeObject(descriptor, data);
  return [encode(defaultMeta(), [{ descriptor, data }]), streaming.finish()];
}

function decodedValues(message: Uint8Array): Array<number | bigint> {
  const decoded = decode(message);
  const values = Array.from(decoded.objects[0].data() as ArrayLike<number | bigint>);
  decoded.close();
  return values;
}

/** The bytes behind what `data()` returns: a complex dtype's are wrapped. */
function payloadBytes(data: unknown): number[] {
  const view = data instanceof ComplexArray ? data.data : (data as ArrayBufferView);
  return Array.from(new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
}

function storedBytes(message: Uint8Array): number[] {
  const decoded = decode(message, { nativeByteOrder: false });
  const bytes = payloadBytes(decoded.objects[0].data());
  decoded.close();
  return bytes;
}

describe('byte order of typed arrays on encode', () => {
  for (const order of ORDERS) {
    it(`stores a typed array in the declared ${order}-endian order`, () => {
      for (const [dtype, values] of ARRAYS) {
        const descriptor = { ...makeDescriptor([3], dtype), byte_order: order };
        const width = (values as unknown as Float64Array).BYTES_PER_ELEMENT;
        const before = Array.from(values);
        for (const message of encoded(descriptor, values)) {
          expect(decodedValues(message)).toEqual(before);
          expect(storedBytes(message)).toEqual(bytesIn(values, order, width));
        }
        // The caller's array is left as it was.
        expect(Array.from(values)).toEqual(before);
      }
    });
  }

  it('reads the values of a big-endian simple_packing object', () => {
    const values = new Float64Array([1, 2, 3, 4]);
    const descriptor: DataObjectDescriptor = {
      ...makeDescriptor([4], 'float64'),
      byte_order: 'big',
      encoding: 'simple_packing',
      sp_bits_per_value: 24,
    };
    for (const message of encoded(descriptor, values)) {
      decodedValues(message).forEach((value, i) => {
        expect(Number(value)).toBeCloseTo(values[i], 5);
      });
    }
  });

  it('converts each part of complex numbers given as their parts', () => {
    const parts = new Float32Array([1, -2, 3, -4]);
    const descriptor = { ...makeDescriptor([2], 'complex64'), byte_order: 'big' as const };
    for (const message of encoded(descriptor, parts)) {
      expect(storedBytes(message)).toEqual(bytesIn(parts, 'big', 4));
    }
  });

  it('takes only the elements of a view that starts inside its buffer', () => {
    const whole = new Float32Array([-1, -1, 1.5, -2.25, 1000, -1]);
    const view = whole.subarray(2, 5);
    for (const order of ORDERS) {
      const descriptor = { ...makeDescriptor([3], 'float32'), byte_order: order };
      for (const message of encoded(descriptor, view)) {
        expect(decodedValues(message)).toEqual([1.5, -2.25, 1000]);
        expect(storedBytes(message)).toEqual(bytesIn(view, order, 4));
      }
    }
    expect(Array.from(whole)).toEqual([-1, -1, 1.5, -2.25, 1000, -1]);
  });

  it('converts on TensogramFile#append too', async () => {
    const directory = mkdtempSync(join(tmpdir(), 'tensogram-ts-byte-order-'));
    const file = await TensogramFile.create(join(directory, 'appended.tgm'));
    try {
      const values = new Uint32Array([1, 2, 0x01020304]);
      const descriptor = { ...makeDescriptor([3], 'uint32'), byte_order: 'big' as const };
      await file.append(defaultMeta(), [{ descriptor, data: values }]);

      const native = await file.message(0);
      expect(Array.from(native.objects[0].data() as Uint32Array)).toEqual(Array.from(values));
      native.close();
      const wire = await file.message(0, { nativeByteOrder: false });
      expect(payloadBytes(wire.objects[0].data())).toEqual(bytesIn(values, 'big', 4));
      wire.close();
    } finally {
      file.close();
      rmSync(directory, { recursive: true, force: true });
    }
  });

  it.skipIf(!hasNativeFloat16Array())('converts a Float16Array', () => {
    const Float16 = getFloat16ArrayCtor();
    const values = new Float16([1.5, -2.25, 1000]) as unknown as ArrayBufferView &
      ArrayLike<number>;
    for (const order of ORDERS) {
      const descriptor = { ...makeDescriptor([3], 'float16'), byte_order: order };
      for (const message of encoded(descriptor, values)) {
        expect(decodedValues(message)).toEqual([1.5, -2.25, 1000]);
        expect(storedBytes(message)).toEqual(bytesIn(values, order, 2));
      }
    }
  });

  it('stores Uint8Array and DataView bytes as they are', () => {
    const wire = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
    const descriptor = { ...makeDescriptor([2], 'uint32'), byte_order: 'big' as const };
    for (const data of [wire, new DataView(wire.buffer)]) {
      for (const message of encoded(descriptor, data)) {
        expect(storedBytes(message)).toEqual(Array.from(wire));
        expect(decodedValues(message)).toEqual([0x01020304, 0x05060708]);
      }
    }
  });

  for (const order of ORDERS) {
    it(`refuses an array of another width than the dtype, declared ${order}-endian`, () => {
      const cases: Array<[Dtype, number, ArrayBufferView]> = [
        ['uint8', 12, new Int32Array([1, 2, 3])],
        ['float32', 6, new Float64Array([1, 2, 3])],
        ['float64', 1, new Float32Array([1, 2])],
        ['complex64', 1, new BigUint64Array([1n])],
        ['bitmask', 16, new Uint16Array([1])],
      ];
      for (const [dtype, count, data] of cases) {
        const descriptor = { ...makeDescriptor([count], dtype), byte_order: order };
        expect(() => encode(defaultMeta(), [{ descriptor, data }])).toThrow(InvalidArgumentError);
        const streaming = new StreamingEncoder(defaultMeta());
        expect(() => streaming.writeObject(descriptor, data)).toThrow(InvalidArgumentError);
        streaming.close();
      }
    });
  }
});
