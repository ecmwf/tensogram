// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.

/**
 * `szip_rsi`, `szip_block_size` and `szip_flags` have defaults for encoding.
 * The values used are written into the object, so reading, and writing bytes
 * that are already encoded, still need all three.
 */

import { describe, expect, it } from 'vitest';
import { decode, encode, encodePreEncoded, StreamingEncoder } from '../src/index.js';
import type { DataObjectDescriptor } from '../src/index.js';
import { defaultMeta, initOnce, makeDescriptor } from './helpers.js';

const DEFAULTS = { szip_rsi: 128, szip_block_size: 16, szip_flags: 8 };
const KEYS = Object.keys(DEFAULTS) as (keyof typeof DEFAULTS)[];
// One setting at a time: the other two take their defaults.
const GIVEN = [{}, { szip_rsi: 64 }, { szip_block_size: 32 }, { szip_flags: 8 | 64 }];

const VALUES = Float32Array.from({ length: 5000 }, (_, i) => 250 + 23 * Math.sin(i / 100));

function descriptor(extra: Record<string, unknown> = {}): DataObjectDescriptor {
  return { ...makeDescriptor([VALUES.length], 'float32'), compression: 'szip', ...extra };
}

const packed = (extra: Record<string, unknown> = {}) =>
  descriptor({ encoding: 'simple_packing', ...extra });

const DESCRIPTORS = {
  unencoded: descriptor(),
  'packed to 16 bits': packed({ sp_bits_per_value: 16 }),
  'packed to 12 bits': packed({ sp_bits_per_value: 12 }),
};

/** The values of `desc` as they come back without compression. */
function uncompressed(desc: DataObjectDescriptor): unknown {
  const message = decode(
    encode(defaultMeta(), [{ descriptor: { ...desc, compression: 'none' }, data: VALUES }]),
  );
  try {
    return message.objects[0].data();
  } finally {
    message.close();
  }
}

/** `msg` holds the three settings and the values of `desc`. */
function check(msg: Uint8Array, desc: DataObjectDescriptor, given: object): void {
  const expected = uncompressed(desc);
  const message = decode(msg);
  try {
    const object = message.objects[0];
    for (const [key, value] of Object.entries({ ...DEFAULTS, ...given })) {
      expect(object.descriptor[key], key).toBe(value);
    }
    expect(object.data()).toEqual(expected);
  } finally {
    message.close();
  }
}

describe('szip without its settings', () => {
  initOnce();

  for (const [name, desc] of Object.entries(DESCRIPTORS)) {
    it(`encode fills them in and keeps the given ones: ${name}`, () => {
      for (const given of GIVEN) {
        const msg = encode(defaultMeta(), [{ descriptor: { ...desc, ...given }, data: VALUES }]);
        check(msg, desc, given);
      }
    });

    it(`the streaming encoder fills them in and keeps the given ones: ${name}`, () => {
      for (const given of GIVEN) {
        const encoder = new StreamingEncoder(defaultMeta());
        try {
          encoder.writeObject({ ...desc, ...given }, VALUES);
          check(encoder.finish(), desc, given);
        } finally {
          encoder.close();
        }
      }
    });
  }

  for (const missing of KEYS) {
    it(`pre-encoded bytes need ${missing}`, () => {
      const settings: Record<string, number> = { ...DEFAULTS };
      delete settings[missing];
      const data = new Uint8Array(VALUES.buffer);
      expect(() =>
        encodePreEncoded(defaultMeta(), [{ descriptor: descriptor(settings), data }]),
      ).toThrow(missing);
      const encoder = new StreamingEncoder(defaultMeta());
      try {
        expect(() => encoder.writeObjectPreEncoded(descriptor(settings), data)).toThrow(missing);
      } finally {
        encoder.close();
      }
    });

    it(`reading needs ${missing}`, () => {
      const msg = encode(defaultMeta(), [{ descriptor: descriptor(), data: VALUES }]);
      // The object holds the key under another name of the same length.
      const key = new TextEncoder().encode(missing);
      const at = msg.findIndex((_, i) => key.every((byte, j) => msg[i + j] === byte));
      expect(at).toBeGreaterThan(0);
      msg[at + key.length - 1] = '_'.charCodeAt(0);
      expect(() => decode(msg)).toThrow(missing);
    });
  }

  it('a missing number of bits says what to add', () => {
    const expected = /add sp_bits_per_value to the descriptor/;
    expect(() => encode(defaultMeta(), [{ descriptor: packed(), data: VALUES }])).toThrow(
      expected,
    );
    const encoder = new StreamingEncoder(defaultMeta());
    try {
      expect(() => encoder.writeObject(packed(), VALUES)).toThrow(expected);
    } finally {
      encoder.close();
    }
  });
});
