// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.

/**
 * `simple_packing` of float32 data: the object decodes to float32 through
 * every reading call, and its parameters are those of the same values given
 * as float64.
 */

import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  decode,
  decodeObject,
  decodeRange,
  decodeStream,
  decodeWithMasks,
  encode,
  InvalidArgumentError,
  simplePackingComputeParams,
  StreamingEncoder,
  TensogramFile,
} from '../src/index.js';
import type { DataObjectDescriptor, SimplePackingParams } from '../src/index.js';
import { defaultMeta, initOnce, makeDescriptor } from './helpers.js';

const SHAPE = [6, 40] as const;

function field(): Float32Array {
  const values = new Float32Array(SHAPE[0] * SHAPE[1]);
  for (let i = 0; i < values.length; i++) {
    values[i] = 273.15 + 20 * Math.sin(i / 7);
  }
  return values;
}

function packedDescriptor(extra: Record<string, unknown> = {}): DataObjectDescriptor {
  return {
    ...makeDescriptor([...SHAPE], 'float32'),
    encoding: 'simple_packing',
    sp_bits_per_value: 16,
    ...extra,
  };
}

/** Half a packing step plus the rounding to float32. */
function bound(params: SimplePackingParams): number {
  const step = 2 ** params.sp_binary_scale_factor * 10 ** -params.sp_decimal_scale_factor;
  return step / 2 + 2 ** -16;
}

function expectValues(data: unknown, expected: Float32Array): void {
  expect(data).toBeInstanceOf(Float32Array);
  const actual = data as Float32Array;
  expect(actual.length).toBe(expected.length);
  const tolerance = bound(simplePackingComputeParams(field(), 16));
  for (let i = 0; i < expected.length; i++) {
    expect(Math.abs(actual[i] - expected[i])).toBeLessThanOrEqual(tolerance);
  }
}

describe('simple_packing of float32 data', () => {
  initOnce();

  it('computes the parameters that the same values give as float64', () => {
    const narrow = field();
    const wide = Float64Array.from(narrow);
    for (const [bits, decimal] of [
      [1, 0],
      [16, 0],
      [24, 2],
      [32, -1],
      [0, 0],
    ] as const) {
      expect(simplePackingComputeParams(narrow, bits, decimal)).toEqual(
        simplePackingComputeParams(wide, bits, decimal),
      );
    }
  });

  it('rejects non-finite float32 values', () => {
    for (const bad of [NaN, Infinity, -Infinity]) {
      expect(() => simplePackingComputeParams(new Float32Array([1, bad, 3]), 16)).toThrow(
        InvalidArgumentError,
      );
    }
  });

  it('decodes to float32: whole message, single object and ranges', () => {
    const values = field();
    const msg = encode(defaultMeta(), [{ descriptor: packedDescriptor(), data: values }]);

    const all = decode(msg);
    const one = decodeObject(msg, 0);
    try {
      for (const message of [all, one]) {
        const object = message.objects[0];
        expect(object.descriptor.dtype).toBe('float32');
        expect(object.descriptor.shape).toEqual([...SHAPE]);
        expectValues(object.data(), values);
      }
    } finally {
      all.close();
      one.close();
    }

    const split = decodeRange(msg, 0, [
      [0, 3],
      [100, 5],
    ]);
    expect(split.descriptor.dtype).toBe('float32');
    expectValues(split.parts[0], values.slice(0, 3));
    expectValues(split.parts[1], values.slice(100, 105));

    const joined = decodeRange(
      msg,
      0,
      [
        [0, 3],
        [100, 5],
      ],
      { join: true },
    );
    expectValues(joined.parts[0], Float32Array.of(...values.slice(0, 3), ...values.slice(100, 105)));
  });

  it('keeps explicit parameters and decodes to float32', () => {
    const values = field();
    const params = simplePackingComputeParams(values, 16);
    const msg = encode(defaultMeta(), [
      { descriptor: packedDescriptor({ ...params }), data: values },
    ]);
    const decoded = decode(msg);
    try {
      const { descriptor } = decoded.objects[0];
      expect(descriptor.sp_reference_value).toBe(params.sp_reference_value);
      expect(descriptor.sp_binary_scale_factor).toBe(params.sp_binary_scale_factor);
      expectValues(decoded.objects[0].data(), values);
    } finally {
      decoded.close();
    }
  });

  it('decodes to float32 with masks beside the values', () => {
    const values = field();
    values[7] = NaN;
    // NaN is stored in the mask and 0 takes its place, so the parameters are
    // computed with 0 there.  (Auto-computed parameters refuse NaN.)
    const params = simplePackingComputeParams(
      values.map((v) => (Number.isNaN(v) ? 0 : v)),
      16,
    );
    const msg = encode(
      defaultMeta(),
      [{ descriptor: packedDescriptor({ ...params }), data: values }],
      { allowNan: true },
    );
    const decoded = decodeWithMasks(msg);
    try {
      const object = decoded.objects[0];
      expect(object.descriptor.dtype).toBe('float32');
      expect(object.data()).toBeInstanceOf(Float32Array);
      expect(object.data().length).toBe(values.length);
      expect(object.masks.nan?.[7]).toBeTruthy();
    } finally {
      decoded.close();
    }
  });

  it('decodes to float32 from the streaming encoder and the stream decoder', async () => {
    const values = field();
    const encoder = new StreamingEncoder(defaultMeta());
    encoder.writeObject(packedDescriptor(), values);
    const msg = encoder.finish();
    encoder.close();

    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(msg);
        controller.close();
      },
    });
    let seen = 0;
    for await (const frame of decodeStream(stream)) {
      expect(frame.descriptor.dtype).toBe('float32');
      expect(frame.descriptor.shape).toEqual([...SHAPE]);
      expectValues(frame.data(), values);
      frame.close();
      seen++;
    }
    expect(seen).toBe(1);
  });

  it('decodes to float32 from a file', async () => {
    const values = field();
    const msg = encode(defaultMeta(), [{ descriptor: packedDescriptor(), data: values }]);
    const dir = await mkdtemp(join(tmpdir(), 'tgm-float32-'));
    try {
      const path = join(dir, 'packed.tgm');
      await writeFile(path, msg);
      const file = await TensogramFile.open(path);
      try {
        await file.append(defaultMeta(), [{ descriptor: packedDescriptor(), data: values }]);
        expect(file.messageCount).toBe(2);
        for (const index of [0, 1]) {
          const whole = await file.message(index);
          const one = await file.messageObject(index, 0);
          for (const message of [whole, one]) {
            expect(message.objects[0].descriptor.dtype).toBe('float32');
            expectValues(message.objects[0].data(), values);
            message.close();
          }
          const range = await file.messageObjectRange(index, 0, [[10, 4]]);
          expectValues(range.parts[0], values.slice(10, 14));
        }
      } finally {
        file.close();
      }
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });
});
