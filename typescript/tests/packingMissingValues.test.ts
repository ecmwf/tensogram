// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.

/**
 * `allowNan` and `allowInf` work with `simple_packing` parameters that the
 * encoder computes: it computes them from the other values.
 */

import { describe, expect, it } from 'vitest';
import { decode, encode, StreamingEncoder } from '../src/index.js';
import type { DataObjectDescriptor } from '../src/index.js';
import { defaultMeta, initOnce, makeDescriptor } from './helpers.js';

const OPTIONS = { allowNan: true, allowInf: true };
const KEYS = ['sp_reference_value', 'sp_binary_scale_factor'] as const;

/** Values from 250 to 300, some of them missing. */
const VALUES = Float64Array.from(
  { length: 1000 },
  (_, i) => 250 + (50 * ((i * 7919) % 2003)) / 2002,
);
for (let i = 0; i < VALUES.length; i += 7) VALUES[i] = NaN;
VALUES[2] = Infinity;
VALUES[3] = -Infinity;
const VALID = VALUES.filter((v) => Number.isFinite(v));

function descriptor(values: Float64Array): DataObjectDescriptor {
  return {
    ...makeDescriptor([values.length], 'float64'),
    encoding: 'simple_packing',
    compression: 'szip',
    sp_bits_per_value: 16,
  };
}

function read(msg: Uint8Array): { params: unknown[]; values: number[] } {
  const message = decode(msg);
  try {
    const object = message.objects[0];
    return {
      params: KEYS.map((key) => object.descriptor[key]),
      values: Array.from(object.data() as Float64Array),
    };
  } finally {
    message.close();
  }
}

/** `msg` holds what writing only the valid values gives, the rest as it was. */
function check(msg: Uint8Array): void {
  const alone = read(encode(defaultMeta(), [{ descriptor: descriptor(VALID), data: VALID }]));
  const got = read(msg);
  expect(got.params).toEqual(alone.params);
  let next = 0;
  const expected = Array.from(VALUES, (v) => (Number.isFinite(v) ? alone.values[next++] : v));
  expect(got.values).toEqual(expected);
}

describe('simple_packing of values with gaps', () => {
  initOnce();

  it('encode computes the parameters from the other values', () => {
    check(encode(defaultMeta(), [{ descriptor: descriptor(VALUES), data: VALUES }], OPTIONS));
  });

  it('the streaming encoder does too', () => {
    const encoder = new StreamingEncoder(defaultMeta(), OPTIONS);
    try {
      encoder.writeObject(descriptor(VALUES), VALUES);
      check(encoder.finish());
    } finally {
      encoder.close();
    }
  });
});
