// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.

/**
 * A typed array is taken only under a dtype that its type fits.  The arrays of
 * bytes and `DataView` fit any dtype.
 */

import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { runInNewContext } from 'node:vm';
import { describe, expect, it } from 'vitest';
import {
  decode,
  encode,
  InvalidArgumentError,
  StreamingEncoder,
  TensogramFile,
} from '../src/index.js';
import type { DataObjectDescriptor, Dtype } from '../src/index.js';
import { defaultMeta, initOnce, makeDescriptor } from './helpers.js';

initOnce();

/** Bytes of one element of each dtype; a bitmask packs eight in one. */
const WIDTHS: Record<Dtype, number> = {
  float16: 2,
  bfloat16: 2,
  float32: 4,
  float64: 8,
  complex64: 8,
  complex128: 16,
  int8: 1,
  int16: 2,
  int32: 4,
  int64: 8,
  uint8: 1,
  uint16: 2,
  uint32: 4,
  uint64: 8,
  bitmask: 1 / 8,
};

type Make = (buffer: ArrayBuffer) => ArrayBufferView;

/** Every kind of view over 16 bytes. */
const VIEWS: Record<string, Make> = {
  Uint8Array: (b) => new Uint8Array(b),
  Int8Array: (b) => new Int8Array(b),
  Uint8ClampedArray: (b) => new Uint8ClampedArray(b),
  DataView: (b) => new DataView(b),
  Int16Array: (b) => new Int16Array(b),
  Uint16Array: (b) => new Uint16Array(b),
  Int32Array: (b) => new Int32Array(b),
  Uint32Array: (b) => new Uint32Array(b),
  Float32Array: (b) => new Float32Array(b),
  Float64Array: (b) => new Float64Array(b),
  BigInt64Array: (b) => new BigInt64Array(b),
  BigUint64Array: (b) => new BigUint64Array(b),
};

// Only where the engine has it.
const NativeFloat16Array = (globalThis as { Float16Array?: new (b: ArrayBuffer) => ArrayBufferView })
  .Float16Array;
if (NativeFloat16Array !== undefined) {
  VIEWS.Float16Array = (b) => new NativeFloat16Array(b);
}

/** Views that any dtype takes: their bytes are stored as they are. */
const BYTE_VIEWS = ['Uint8Array', 'Int8Array', 'Uint8ClampedArray', 'DataView'];

/** The typed arrays that a dtype accepts besides the views of bytes. */
const ACCEPTED: Record<Dtype, string[]> = {
  float16: ['Uint16Array', 'Float16Array'],
  bfloat16: ['Uint16Array'],
  float32: ['Float32Array'],
  float64: ['Float64Array'],
  complex64: ['Float32Array'],
  complex128: ['Float64Array'],
  int8: [],
  int16: ['Int16Array'],
  int32: ['Int32Array'],
  int64: ['BigInt64Array'],
  uint8: [],
  uint16: ['Uint16Array'],
  uint32: ['Uint32Array'],
  uint64: ['BigUint64Array'],
  bitmask: [],
};

const DTYPES = Object.keys(ACCEPTED) as Dtype[];

const BYTES = Array.from({ length: 16 }, (_, i) => i + 1);

function buffer16(): ArrayBuffer {
  return new Uint8Array(BYTES).buffer;
}

/** A descriptor for 16 bytes, so that only the type can be what is refused. */
function descriptorFor(dtype: Dtype): DataObjectDescriptor {
  return makeDescriptor([16 / WIDTHS[dtype]], dtype);
}

/** The bytes of the one object of `message`, as they are stored. */
function storedBytes(message: Uint8Array): number[] {
  const decoded = decode(message, { nativeByteOrder: false });
  const data: unknown = decoded.objects[0].data();
  const view = ArrayBuffer.isView(data)
    ? data
    : ((data as { bits?: Uint16Array }).bits ?? (data as { data: ArrayBufferView }).data);
  const bytes = Array.from(new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
  decoded.close();
  return bytes;
}

type Write = (descriptor: DataObjectDescriptor, data: ArrayBufferView) => Promise<Uint8Array>;

/** Every way an array comes in. */
const ENTRY_POINTS: Record<string, Write> = {
  encode: async (descriptor, data) => encode(defaultMeta(), [{ descriptor, data }]),
  streaming: async (descriptor, data) => {
    const encoder = new StreamingEncoder(defaultMeta());
    try {
      encoder.writeObject(descriptor, data);
      return encoder.finish();
    } finally {
      encoder.close();
    }
  },
  'streaming to a callback': async (descriptor, data) => {
    const chunks: number[] = [];
    const encoder = new StreamingEncoder(defaultMeta(), {
      onBytes: (chunk) => chunks.push(...chunk),
    });
    try {
      encoder.writeObject(descriptor, data);
      encoder.finish();
      return new Uint8Array(chunks);
    } finally {
      encoder.close();
    }
  },
  append: async (descriptor, data) => {
    const directory = mkdtempSync(join(tmpdir(), 'tensogram-array-types-'));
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

describe('the type of a typed array and the dtype', () => {
  for (const [entry, write] of Object.entries(ENTRY_POINTS)) {
    for (const dtype of DTYPES) {
      it(`${entry}: ${dtype} takes its own arrays and the views of bytes`, async () => {
        const accepted = [...ACCEPTED[dtype], ...BYTE_VIEWS].filter((name) => name in VIEWS);
        for (const name of accepted) {
          const message = await write(descriptorFor(dtype), VIEWS[name](buffer16()));
          expect(storedBytes(message), name).toEqual(BYTES);
        }
      });

      it(`${entry}: ${dtype} refuses every other typed array`, async () => {
        const refused = Object.keys(VIEWS).filter(
          (name) => !BYTE_VIEWS.includes(name) && !ACCEPTED[dtype].includes(name),
        );
        for (const name of refused) {
          const writing = write(descriptorFor(dtype), VIEWS[name](buffer16()));
          await expect(writing, name).rejects.toThrow(InvalidArgumentError);
          await expect(writing, name).rejects.toThrow(new RegExp(`${name}.*'${dtype}'`));
          await expect(writing, name).rejects.toThrow(/correct the descriptor's dtype/);
        }
      });
    }
  }

  it('says what the dtype takes', () => {
    const cases: Array<[Dtype, ArrayBufferView, string]> = [
      ['float32', new Int32Array(4), 'a Float32Array'],
      ['float16', new Int16Array(8), 'a Float16Array, or a Uint16Array of its bits'],
      ['bfloat16', new Int16Array(8), 'a Uint16Array of its bits'],
      ['complex64', new BigInt64Array(2), 'a Float32Array of its parts'],
      ['bitmask', new Uint16Array(8), 'a Uint8Array of the packed bits'],
      ['uint8', new Uint16Array(8), 'a Uint8Array'],
    ];
    for (const [dtype, data, advice] of cases) {
      expect(() => encode(defaultMeta(), [{ descriptor: descriptorFor(dtype), data }])).toThrow(
        advice,
      );
    }
  });

  it('does not take an array for bytes because it says its elements are one byte', () => {
    class Disguised extends Int32Array {}
    Object.defineProperty(Disguised.prototype, 'BYTES_PER_ELEMENT', { get: () => 1 });
    const data = new Disguised([1, 2, 3, 4]);
    expect(data.BYTES_PER_ELEMENT).toBe(1);

    expect(() =>
      encode(defaultMeta(), [{ descriptor: descriptorFor('float32'), data }]),
    ).toThrow(/Int32Array.*'float32'/);

    // Under its own dtype it is still converted to the declared byte order.
    for (const byte_order of ['little', 'big'] as const) {
      const descriptor = { ...descriptorFor('int32'), byte_order };
      const decoded = decode(encode(defaultMeta(), [{ descriptor, data }]));
      expect(Array.from(decoded.objects[0].data() as Int32Array)).toEqual([1, 2, 3, 4]);
      decoded.close();
    }
  });

  it('goes by the type of the array, not by its class or realm', () => {
    class Temperatures extends Float32Array {}
    const foreign = runInNewContext('new Int32Array([1, 2, 3, 4])') as Int32Array;
    const descriptor = descriptorFor('float32');

    const data = new Temperatures([1, 2, 3, 4]);
    const decoded = decode(encode(defaultMeta(), [{ descriptor, data }]));
    expect(Array.from(decoded.objects[0].data() as Float32Array)).toEqual([1, 2, 3, 4]);
    decoded.close();

    expect(() => encode(defaultMeta(), [{ descriptor, data: foreign }])).toThrow(
      /Int32Array.*'float32'/,
    );
  });
});
