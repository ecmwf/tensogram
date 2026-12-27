// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.

/**
 * The index takes its shapes from `_reserved_.tensor` metadata, where a
 * dimension beyond the JS safe range (possible in an empty tensor) is a
 * `bigint`.  Decoded fields take theirs from the typed descriptor, which is
 * always `number`.  The viewer does arithmetic on both.
 */

import { readFileSync } from 'node:fs';
import { encode, type DataObjectDescriptor } from '@ecmwf.int/tensogram';
import { beforeAll, describe, expect, it } from 'vitest';
import { ensureInit, Tensoscope } from '..';

/**
 * An empty `float32` field named `2t` of shape `[2**60, 0]`, which `encode()`
 * refuses to write: the Python package wrote it, see `largeDimensionMessage` in
 * `typescript/tests/helpers.ts`.
 */
const HUGE_DIMENSION = '../typescript/tests/fixtures/huge_dimension.tgm';

/** Open a message in the viewer. */
async function view(message: Uint8Array): Promise<Tensoscope> {
  return Tensoscope.fromFile(new File([new Uint8Array(message)], 'test.tgm'));
}

/** Open a one-object message in the viewer. */
async function open(shape: number[], strides: number[], values: number[]): Promise<Tensoscope> {
  const descriptor: DataObjectDescriptor = {
    type: 'ntensor',
    ndim: shape.length,
    shape,
    strides,
    dtype: 'float32',
    byte_order: 'little',
    encoding: 'none',
    filter: 'none',
    compression: 'none',
  };
  return view(encode({ base: [{ name: '2t' }] }, [{ descriptor, data: new Float32Array(values) }]));
}

beforeAll(ensureInit);

describe('slicing a field', () => {
  it('uses number shapes from both the index and the decoded field', async () => {
    const viewer = await open([2, 3], [3, 1], [0, 1, 2, 3, 4, 5]);
    const index = await viewer.buildIndex();
    const field = await viewer.decodeField(0, 0);
    expect(index.variables[0].shape).toStrictEqual([2, 3]);
    expect(field.shape).toStrictEqual([2, 3]);

    const slice = await viewer.decodeFieldSlice(0, 0, 0, 1);
    expect(Array.from(slice.data)).toEqual([3, 4, 5]);
    expect(slice.shape).toStrictEqual([3]);
    viewer.close();
  });

  it('indexes a dimension beyond the safe range and says why it cannot be decoded', async () => {
    const viewer = await view(readFileSync(HUGE_DIMENSION));
    const index = await viewer.buildIndex();
    expect(index.variables[0].shape).toStrictEqual([2 ** 60, 0]);
    await expect(viewer.decodeFieldSlice(0, 0, 1, 0)).rejects.toThrow(
      `descriptor field 'shape[0]' is ${2n ** 60n}, beyond Number.MAX_SAFE_INTEGER`,
    );
    viewer.close();
  });
});
