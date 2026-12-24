// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.

/**
 * `simple_packing` with szip at 12 bits, which do not fill whole bytes: stored
 * as `simple_packing_aligned`, and read back whole and in parts.
 */

import { describe, expect, it } from 'vitest';
import {
  decode,
  decodeObject,
  decodeRange,
  encode,
  EncodingError,
  simplePackingComputeParams,
  StreamingEncoder,
} from '../src/index.js';
import type { DataObjectDescriptor, DecodedMessage } from '../src/index.js';
import { defaultMeta, initOnce, makeDescriptor } from './helpers.js';

const SHAPE = [6, 40] as const;

const FIELDS = {
  float32: () => Float32Array.from({ length: 240 }, (_, i) => 273.15 + 20 * Math.sin(i / 7)),
  float64: () => Float64Array.from({ length: 240 }, (_, i) => 273.15 + 20 * Math.sin(i / 7)),
};

type Field = Float32Array | Float64Array;

function szipDescriptor(
  dtype: keyof typeof FIELDS,
  extra: Record<string, unknown> = {},
): DataObjectDescriptor {
  return {
    ...makeDescriptor([...SHAPE], dtype),
    encoding: 'simple_packing',
    compression: 'szip',
    // Intervals of 64 values: three whole ones and a short one of 48.
    szip_rsi: 4,
    szip_block_size: 16,
    szip_flags: 8,
    sp_bits_per_value: 12,
    ...extra,
  };
}

/** `data` is of the type of `expected`, within the packing error of it. */
function expectValues(data: unknown, expected: Field): void {
  expect(data).toBeInstanceOf(expected.constructor);
  const actual = data as Field;
  expect(actual.length).toBe(expected.length);
  // The field spans 40 units, so a 12-bit step is at most 2^-6.
  for (let i = 0; i < expected.length; i++) {
    expect(Math.abs(actual[i] - expected[i])).toBeLessThanOrEqual(2 ** -7 + 2 ** -16);
  }
}

function expectObject(message: DecodedMessage, dtype: keyof typeof FIELDS): void {
  const object = message.objects[0];
  expect(object.descriptor.encoding).toBe('simple_packing_aligned');
  expect(object.descriptor.compression).toBe('szip');
  expect(object.descriptor.dtype).toBe(dtype);
  expect(object.descriptor.shape).toEqual([...SHAPE]);
  expect(object.descriptor.sp_bits_per_value).toBe(12);
  expectValues(object.data(), FIELDS[dtype]());
}

describe('simple_packing with szip at 12 bits', () => {
  initOnce();

  for (const dtype of ['float32', 'float64'] as const) {
    it(`computes the parameters and reads ${dtype} back`, () => {
      const values = FIELDS[dtype]();
      const msg = encode(defaultMeta(), [{ descriptor: szipDescriptor(dtype), data: values }]);

      for (const message of [decode(msg), decodeObject(msg, 0)]) {
        try {
          expectObject(message, dtype);
        } finally {
          message.close();
        }
      }

      const { parts } = decodeRange(msg, 0, [
        [0, 3],
        [60, 10],
        [232, 8],
      ]);
      expectValues(parts[0], values.slice(0, 3));
      expectValues(parts[1], values.slice(60, 70));
      expectValues(parts[2], values.slice(232, 240));
    });

    it(`takes explicit parameters and the streaming encoder for ${dtype}`, () => {
      const values = FIELDS[dtype]();
      const params = simplePackingComputeParams(values, 12);
      const encoder = new StreamingEncoder(defaultMeta());
      encoder.writeObject(szipDescriptor(dtype, { ...params }), values);
      const msg = encoder.finish();
      encoder.close();

      const message = decode(msg);
      try {
        expectObject(message, dtype);
      } finally {
        message.close();
      }
    });

    it(`refuses what szip cannot take for ${dtype}`, () => {
      for (const extra of [
        { sp_bits_per_value: 40 },
        { filter: 'shuffle', shuffle_element_size: 2 },
      ]) {
        expect(() =>
          encode(defaultMeta(), [
            { descriptor: szipDescriptor(dtype, extra), data: FIELDS[dtype]() },
          ]),
        ).toThrow(EncodingError);
      }
    });
  }
});
