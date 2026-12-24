// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.

/**
 * A typed array is stored in the byte order its descriptor declares, whatever
 * the host's.  The bytes of a `Uint8Array` or `DataView` are stored as they
 * are: the descriptor says what they hold.
 */

import { describe, expect, it } from 'vitest';
import { decode, encode, InvalidArgumentError, StreamingEncoder } from '../src/index.js';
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

function storedBytes(message: Uint8Array): number[] {
  const decoded = decode(message, { nativeByteOrder: false });
  const view = decoded.objects[0].data() as unknown as ArrayBufferView;
  const bytes = Array.from(new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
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

  it('refuses an array whose elements have another width than the dtype', () => {
    const descriptor = { ...makeDescriptor([12], 'uint8'), byte_order: 'big' as const };
    const data = new Int32Array([1, 2, 3]);

    expect(() => encode(defaultMeta(), [{ descriptor, data }])).toThrow(InvalidArgumentError);
    const streaming = new StreamingEncoder(defaultMeta());
    expect(() => streaming.writeObject(descriptor, data)).toThrow(InvalidArgumentError);
    streaming.close();
  });
});
