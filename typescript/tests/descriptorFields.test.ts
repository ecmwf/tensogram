// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.

/**
 * A descriptor that JavaScript callers can get wrong, which the types would
 * not allow, is refused with a typed error that names the field.
 */

import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  decode,
  encode,
  encodePreEncoded,
  InvalidArgumentError,
  StreamingEncoder,
  TensogramFile,
} from '../src/index.js';
import type { DataObjectDescriptor } from '../src/index.js';
import { defaultMeta, initOnce, makeDescriptor } from './helpers.js';

initOnce();

type Write = (descriptor: DataObjectDescriptor, data: Float32Array) => Promise<Uint8Array>;

function streamed(write: (encoder: StreamingEncoder) => void): Uint8Array {
  const encoder = new StreamingEncoder(defaultMeta());
  try {
    write(encoder);
    return encoder.finish();
  } finally {
    encoder.close();
  }
}

const bytesOf = (data: Float32Array): Uint8Array =>
  new Uint8Array(data.buffer, data.byteOffset, data.byteLength);

/** Every way a descriptor comes in. */
const ENTRY_POINTS: Record<string, Write> = {
  encode: async (descriptor, data) => encode(defaultMeta(), [{ descriptor, data }]),
  encodePreEncoded: async (descriptor, data) =>
    encodePreEncoded(defaultMeta(), [{ descriptor, data: bytesOf(data) }]),
  writeObject: async (descriptor, data) =>
    streamed((encoder) => encoder.writeObject(descriptor, data)),
  writeObjectPreEncoded: async (descriptor, data) =>
    streamed((encoder) => encoder.writeObjectPreEncoded(descriptor, bytesOf(data))),
  append: async (descriptor, data) => {
    const directory = mkdtempSync(join(tmpdir(), 'tensogram-descriptor-'));
    const path = join(directory, 'f.tgm');
    try {
      writeFileSync(path, new Uint8Array());
      const file = await TensogramFile.open(path);
      try {
        await file.append(defaultMeta(), [{ descriptor, data }]);
      } finally {
        file.close();
      }
      return new Uint8Array(readFileSync(path));
    } finally {
      rmSync(directory, { recursive: true });
    }
  },
};

/** The descriptor of two `float32` values with `fields` put in, unchecked. */
function descriptorWith(fields: Record<string, unknown>): DataObjectDescriptor {
  return { ...makeDescriptor([2], 'float32'), ...fields } as unknown as DataObjectDescriptor;
}

const DATA = new Float32Array([1, 2]);

async function expectRefused(write: Promise<Uint8Array>, message: string): Promise<void> {
  await expect(write).rejects.toThrow(InvalidArgumentError);
  await expect(write).rejects.toThrow(message);
}

describe.each(Object.entries(ENTRY_POINTS))('%s', (_entry, write) => {
  it.each([
    ['an unknown dtype', 'float33'],
    ['a name every object has', 'toString'],
    ['no dtype', undefined],
  ])('refuses %s', async (_case, dtype) => {
    const descriptor = descriptorWith({ dtype });
    await expectRefused(
      write(descriptor, DATA),
      `descriptor.dtype=${dtype} is not a recognised dtype`,
    );
  });

  describe.each(['shape', 'strides'])('%s', (field) => {
    it.each([
      ['a bigint', 2n, '2n'],
      ['a large bigint', 2n ** 60n, '1152921504606846976n'],
      ['negative', -1, '-1'],
      ['not whole', 1.5, '1.5'],
      ['NaN', NaN, 'NaN'],
      ['infinite', Infinity, 'Infinity'],
      ['above Number.MAX_SAFE_INTEGER', 2 ** 53, '9007199254740992'],
      ['a string', '2', '"2"'],
      ['missing', undefined, 'undefined'],
    ])('refuses a dimension that is %s', async (_case, dimension, shown) => {
      const descriptor = descriptorWith({ ndim: 2, shape: [2, 1], strides: [1, 1] });
      const values = [...(descriptor[field] as readonly unknown[])];
      values[1] = dimension;

      await expectRefused(
        write(descriptorWith({ ...descriptor, [field]: values }), DATA),
        `descriptor.${field}[1] must be a non-negative safe integer, got ${shown}`,
      );
    });
  });

  it.each([
    ['far too large', 2n ** 60n + 1n, '1152921504606846977n'],
    ['a bigint of the right value', 1n, '1n'],
    ['another number', 2, '2'],
    ['negative', -1, '-1'],
    ['not whole', 1.5, '1.5'],
    ['above Number.MAX_SAFE_INTEGER', 2 ** 53 + 2, '9007199254740994'],
    ['a string', '1', '"1"'],
    ['null', null, 'null'],
  ])('refuses an ndim that is %s', async (_case, ndim, shown) => {
    await expectRefused(
      write(descriptorWith({ ndim }), DATA),
      `descriptor.ndim must be 1, the length of shape, got ${shown}`,
    );
  });

  it('still asks for an ndim that was left out', async () => {
    const descriptor: Record<string, unknown> = { ...makeDescriptor([2], 'float32') };
    delete descriptor.ndim;
    await expect(write(descriptor as unknown as DataObjectDescriptor, DATA)).rejects.toThrow(
      /missing field `ndim`/,
    );
  });

  it('refuses a dimension that was left out', async () => {
    const shape: number[] = [];
    shape[1] = 2;
    await expectRefused(
      write(descriptorWith({ ndim: 2, shape, strides: [2, 1] }), DATA),
      'descriptor.shape[0] must be a non-negative safe integer, got undefined',
    );
  });

  it('takes the largest safe integer', async () => {
    const shape = [0, Number.MAX_SAFE_INTEGER];
    const descriptor = descriptorWith({ ndim: 2, shape, strides: [0, 1] });

    const message = await write(descriptor, new Float32Array(0));

    const decoded = decode(message);
    expect(decoded.objects[0].descriptor.shape).toStrictEqual(shape);
    decoded.close();
  });
});
