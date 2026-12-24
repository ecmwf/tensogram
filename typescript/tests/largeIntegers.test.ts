// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.

/**
 * Metadata integers beyond `Number.MAX_SAFE_INTEGER` are read and written
 * exactly, as `bigint`; integers within the safe range stay `number`.
 */

import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import {
  computeCommon,
  decode,
  decodeMetadata,
  decodeObject,
  decodeRange,
  decodeStream,
  decodeWithMasks,
  encode,
  encodePreEncoded,
  getMetaInt,
  MetadataError,
  objects,
  objectsMetadata,
  StreamingEncoder,
  TensogramFile,
  type CborValue,
  type DataObjectDescriptor,
  type DecodedFrame,
  type GlobalMetadata,
} from '../src/index.js';
import { initOnce, makeDescriptor, rangeFetch } from './helpers.js';

const MAX_SAFE = Number.MAX_SAFE_INTEGER;
const MIN_SAFE = Number.MIN_SAFE_INTEGER;

/** Integers on both sides of the safe range, in the type they decode to. */
const BOUNDARIES = {
  max_safe: MAX_SAFE,
  max_safe_plus_1: 2n ** 53n,
  max_safe_plus_2: 2n ** 53n + 1n,
  i64_max: 2n ** 63n - 1n,
  i64_max_plus_1: 2n ** 63n,
  u64_max: 2n ** 64n - 1n,
  min_safe: MIN_SAFE,
  min_safe_minus_1: -(2n ** 53n),
  min_safe_minus_2: -(2n ** 53n) - 1n,
  i64_min: -(2n ** 63n),
};

const PAYLOAD = new Float32Array([1]);

/**
 * Written by the Python package:
 * `tensogram.encode({"base": [{"ids": <BOUNDARIES>, "list": [2**64 - 1, 7,
 * [-(2**63)]]}], "run_id": 2**53 + 1}, [({"type": "ntensor", "shape": [1],
 * "dtype": "float32", "custom_id": 2**63 + 1}, np.array([1.0], np.float32))])`.
 */
function pythonMessage(): Uint8Array {
  const url = new URL('./fixtures/large_integers.tgm', import.meta.url);
  return new Uint8Array(readFileSync(fileURLToPath(url)));
}

function expectPythonMetadata(meta: GlobalMetadata): void {
  expect(meta.base?.[0].ids).toStrictEqual(BOUNDARIES);
  expect(meta.base?.[0].list).toStrictEqual([2n ** 64n - 1n, 7, [-(2n ** 63n)]]);
  expect(meta._extra_?.run_id).toBe(2n ** 53n + 1n);
}

function streamOf(bytes: Uint8Array): ReadableStream<Uint8Array> {
  return new ReadableStream({
    start(controller) {
      controller.enqueue(bytes);
      controller.close();
    },
  });
}

async function frames(bytes: Uint8Array): Promise<DecodedFrame[]> {
  const out: DecodedFrame[] = [];
  for await (const frame of decodeStream(streamOf(bytes))) out.push(frame);
  return out;
}

function descriptorWith(params: Record<string, CborValue>): DataObjectDescriptor {
  return { ...makeDescriptor([1], 'float32'), ...params };
}

initOnce();

describe('reading large integers', () => {
  it('decodes a message written by Python exactly', () => {
    const msg = decode(pythonMessage());
    try {
      expectPythonMetadata(msg.metadata);
      expect(msg.objects[0].descriptor.custom_id).toBe(2n ** 63n + 1n);
    } finally {
      msg.close();
    }
  });

  it('decodes them through every read path', async () => {
    const bytes = pythonMessage();
    expectPythonMetadata(decodeMetadata(bytes));

    const one = decodeObject(bytes, 0);
    expectPythonMetadata(one.metadata);
    expect(one.objects[0].descriptor.custom_id).toBe(2n ** 63n + 1n);
    one.close();

    const range = decodeRange(bytes, 0, [[0, 1]]);
    expect(range.descriptor.custom_id).toBe(2n ** 63n + 1n);

    const file = TensogramFile.fromBytes(bytes);
    expectPythonMetadata(await file.messageMetadata(0));
    file.close();

    const [listed] = [...objectsMetadata(bytes)];
    expect(listed.custom_id).toBe(2n ** 63n + 1n);
    const [iterated] = [...objects(bytes)];
    expect(iterated.descriptor.custom_id).toBe(2n ** 63n + 1n);

    const masked = decodeWithMasks(bytes);
    expectPythonMetadata(masked.metadata);
    expect(masked.objects[0].descriptor.custom_id).toBe(2n ** 63n + 1n);
    masked.close();

    const [frame] = await frames(bytes);
    expect(frame.descriptor.custom_id).toBe(2n ** 63n + 1n);
    expect(frame.baseEntry?.ids).toStrictEqual(BOUNDARIES);
    frame.close();
  });

  it('keeps every descriptor field within the safe range a number', () => {
    const msg = decode(pythonMessage());
    const { descriptor } = msg.objects[0];
    expect(descriptor.ndim).toBe(1);
    expect(descriptor.shape).toStrictEqual([1]);
    expect(descriptor.strides).toStrictEqual([1]);
    const tensor = (msg.metadata.base?.[0]._reserved_ as Record<string, CborValue>)
      .tensor as Record<string, CborValue>;
    expect(tensor.shape).toStrictEqual([1]);
    expect(msg.metadata.version).toBe(3);
    msg.close();
  });

  it('works with the metadata helpers', () => {
    const meta = decodeMetadata(pythonMessage());
    expect(getMetaInt(meta, 'ids.u64_max')).toBe(2n ** 64n - 1n);
    expect(getMetaInt(meta, 'ids.max_safe')).toBe(MAX_SAFE);
    expect(computeCommon(meta).ids).toStrictEqual(BOUNDARIES);
  });
});

function openRemote(body: Uint8Array): Promise<TensogramFile> {
  const { fetch } = rangeFetch(body);
  return TensogramFile.fromUrl('https://example.invalid/large.tgm', { fetch });
}

/**
 * An empty tensor, which may have dimensions of any size.  The descriptor
 * type only allows `number`, so a larger dimension takes a cast to write.
 */
function emptyTensor(shape: Array<number | bigint>, strides: Array<number | bigint>): Uint8Array {
  const descriptor = {
    ...makeDescriptor([0], 'float32'),
    ndim: shape.length,
    shape,
    strides,
  } as unknown as DataObjectDescriptor;
  return encode({}, [{ descriptor, data: new Float32Array(0) }]);
}

describe('a descriptor dimension beyond the safe range', () => {
  const huge = 2n ** 60n;
  const message = (): Uint8Array => emptyTensor([huge, 0], [0, 1]);

  const expected = `descriptor field 'shape[0]' is ${huge}, beyond Number.MAX_SAFE_INTEGER`;

  async function expectRejected(read: () => unknown): Promise<void> {
    const reading = (async () => read())();
    await expect(reading).rejects.toThrow(MetadataError);
    await expect(reading).rejects.toThrow(expected);
  }

  it('is rejected by every buffer read that returns a descriptor', async () => {
    const bytes = message();
    await expectRejected(() => decode(bytes));
    await expectRejected(() => decodeObject(bytes, 0));
    await expectRejected(() => decodeRange(bytes, 0, []));
    await expectRejected(() => frames(bytes));
    await expectRejected(() => [...objectsMetadata(bytes)]);
    await expectRejected(() => [...objects(bytes)]);
    await expectRejected(() => decodeWithMasks(bytes));
  });

  it('is rejected by an in-memory file', async () => {
    const file = TensogramFile.fromBytes(message());
    await expectRejected(() => file.message(0));
    await expectRejected(() => file.messageObject(0, 0));
    await expectRejected(() => file.messageDescriptors(0));
    await expectRejected(() => file.messageObjectRange(0, 0, []));
    file.close();
  });

  it('is rejected by a lazy remote file', async () => {
    const file = await openRemote(message());
    await expectRejected(() => file.messageDescriptors(0));
    await expectRejected(() => file.messageObject(0, 0));
    await expectRejected(() => file.messageObjectRange(0, 0, []));
    file.close();
  });

  it('leaves the metadata readable and exact', async () => {
    const tensorShape = (meta: GlobalMetadata): CborValue =>
      (meta.base?.[0]._reserved_ as { tensor: { shape: CborValue } }).tensor.shape;

    expect(tensorShape(decodeMetadata(message()))).toStrictEqual([huge, 0]);
    const file = await openRemote(message());
    expect(tensorShape(await file.messageMetadata(0))).toStrictEqual([huge, 0]);
    file.close();
  });

  it('starts just above Number.MAX_SAFE_INTEGER', () => {
    const msg = decode(emptyTensor([MAX_SAFE, 0], [0, 1]));
    expect(msg.objects[0].descriptor.shape).toStrictEqual([MAX_SAFE, 0]);
    msg.close();
    expect(() => decode(emptyTensor([2n ** 53n, 0], [0, 1]))).toThrow(
      `descriptor field 'shape[0]' is ${2n ** 53n},`,
    );
  });

  it('is named when it is a stride', () => {
    expect(() => decode(emptyTensor([0], [huge]))).toThrow(
      `descriptor field 'strides[0]' is ${huge},`,
    );
  });
});

/**
 * A message with a large integer takes a second conversion, which must not
 * change anything else in it.
 */
describe('values beside a large integer', () => {
  const values = {
    one: 1,
    negative_zero: -0,
    nan: NaN,
    none: null,
    small: -5,
    nested: { map: { two: 2, list: [3, null, {}] } },
  };

  /** Two messages written by Python: the second also holds `large: 2**63`. */
  function pythonMessages(): Uint8Array {
    const url = new URL('./fixtures/values_beside_large_integers.tgm', import.meta.url);
    return new Uint8Array(readFileSync(fileURLToPath(url)));
  }

  it('keep their type and value, read lazily from a remote file', async () => {
    const file = await openRemote(pythonMessages());
    for (const [index, large] of [undefined, 2n ** 63n].entries()) {
      const { metadata, descriptors } = await file.messageDescriptors(index);
      const object = await file.messageObject(index, 0);
      for (const entry of [metadata.base?.[0], object.metadata.base?.[0]]) {
        expect(entry?.values).toStrictEqual(values);
        expect(entry?.large).toBe(large);
      }
      for (const descriptor of [descriptors[0], object.objects[0].descriptor]) {
        expect(descriptor.values).toStrictEqual(values);
        expect(descriptor.large).toBe(large);
      }
      object.close();
    }
    file.close();
  });

  it('keep their type and value when written by encode(), bytes included', () => {
    const written = {
      bytes: new Uint8Array([0, 1, 255]) as unknown as CborValue,
      nan: NaN,
      none: null,
      nested: { map: { half: 0.5 } },
    };
    const read = (extra: Record<string, CborValue>) =>
      decodeMetadata(encode({ _extra_: { written, ...extra } }, []))._extra_?.written;

    const plain = read({});
    expect(plain).toStrictEqual({ ...written, bytes: [0, 1, 255] });
    expect(read({ large: 2n ** 63n })).toStrictEqual(plain);
  });
});

describe('writing large integers', () => {
  const meta: GlobalMetadata = {
    base: [{ ids: BOUNDARIES, list: [2n ** 64n - 1n, [{ deep: -(2n ** 63n) }]] }],
    _extra_: { explicit: 2n ** 63n },
    free: 2n ** 53n + 1n,
  };

  function expectRoundTrip(decoded: GlobalMetadata): void {
    expect(decoded.base?.[0].ids).toStrictEqual(BOUNDARIES);
    expect(decoded.base?.[0].list).toStrictEqual([2n ** 64n - 1n, [{ deep: -(2n ** 63n) }]]);
    expect(decoded._extra_?.explicit).toBe(2n ** 63n);
    expect(decoded._extra_?.free).toBe(2n ** 53n + 1n);
  }

  const descriptor = descriptorWith({ big: 2n ** 64n - 1n, nested: { list: [-(2n ** 63n), 3n] } });

  function expectDescriptor(decoded: DataObjectDescriptor): void {
    expect(decoded.big).toBe(2n ** 64n - 1n);
    expect(decoded.nested).toStrictEqual({ list: [-(2n ** 63n), 3] });
  }

  it('encode() writes bigint values exactly', () => {
    const msg = decode(encode(meta, [{ descriptor, data: PAYLOAD }]));
    expectRoundTrip(msg.metadata);
    expectDescriptor(msg.objects[0].descriptor);
    msg.close();
  });

  it('encodePreEncoded() writes bigint values exactly', () => {
    const data = new Uint8Array(PAYLOAD.buffer);
    const msg = decode(encodePreEncoded(meta, [{ descriptor, data }]));
    expectRoundTrip(msg.metadata);
    expectDescriptor(msg.objects[0].descriptor);
    msg.close();
  });

  it('StreamingEncoder writes bigint values exactly', async () => {
    const encoder = new StreamingEncoder(meta);
    encoder.writePreceder({ preceder: 2n ** 63n });
    encoder.writeObject(descriptor, PAYLOAD);
    encoder.writeObjectPreEncoded(descriptor, new Uint8Array(PAYLOAD.buffer));
    const bytes = encoder.finish();

    const msg = decode(bytes);
    expect(msg.metadata._extra_?.free).toBe(2n ** 53n + 1n);
    expect(msg.metadata.base?.[0].preceder).toBe(2n ** 63n);
    expect(msg.metadata.base?.[0].ids).toStrictEqual(BOUNDARIES);
    for (const object of msg.objects) expectDescriptor(object.descriptor);
    msg.close();

    for (const frame of await frames(bytes)) frame.close();
  });

  it('a bigint within the safe range reads back as a number', () => {
    const decoded = decodeMetadata(encode({ _extra_: { small: 5n, negative: -5n } }, []));
    expect(decoded._extra_).toStrictEqual({ small: 5, negative: -5 });
  });

  it('a number beyond the safe range is written as a float', () => {
    // JavaScript has already rounded such a number, so it is not an integer
    // that can be written exactly.
    const bytes = encode({ _extra_: { rounded: 2 ** 53 } }, []);
    const decoded = decodeMetadata(bytes);
    expect(decoded._extra_?.rounded).toBe(2 ** 53);
    // 0xfa introduces a CBOR float32, which holds 2^53 exactly.
    expect(Buffer.from(bytes).includes(Buffer.from([0xfa, 0x5a, 0x00, 0x00, 0x00]))).toBe(true);
  });
});

describe('writing an integer outside -2**63 to 2**64 - 1', () => {
  const tooBig = 2n ** 64n;
  const tooSmall = -(2n ** 63n) - 1n;

  function expectOutOfRange(write: () => unknown, key: string, value: bigint): void {
    expect(write).toThrow(MetadataError);
    expect(write).toThrow(
      `integer at key '${key}' is out of range: ${value}. Metadata integers go from ` +
        '-2**63 to 2**64 - 1; store it as text, for example String(value)',
    );
  }

  const cases: Array<[string, GlobalMetadata, string]> = [
    ['a free-form key', { run_id: tooBig }, 'run_id'],
    ['_extra_', { _extra_: { a: { b: tooBig } } }, '_extra_.a.b'],
    ['base', { base: [{}, { mars: { levels: [1, 2, tooBig] } }] }, 'base[1].mars.levels[2]'],
    ['a Map', { base: [{ m: new Map([['k', tooBig]]) as unknown as CborValue }] }, 'base[0].m.k'],
  ];

  it.each(cases)('names the key path in %s', (_where, meta, key) => {
    const objects = (meta.base ?? []).map(() => ({
      descriptor: makeDescriptor([1], 'float32'),
      data: PAYLOAD,
    }));
    expectOutOfRange(() => encode(meta, objects), key, tooBig);
  });

  it('rejects the first value below -2**63', () => {
    expectOutOfRange(() => encode({ low: tooSmall }, []), 'low', tooSmall);
  });

  it('rejects descriptor parameters', () => {
    const descriptor = descriptorWith({ custom: { ids: [tooSmall] } });
    expectOutOfRange(
      () => encode({}, [{ descriptor, data: PAYLOAD }]),
      'custom.ids[0]',
      tooSmall,
    );
    expectOutOfRange(
      () =>
        encodePreEncoded({}, [{ descriptor, data: new Uint8Array(PAYLOAD.buffer) }]),
      'custom.ids[0]',
      tooSmall,
    );
  });

  it('is rejected by the streaming encoder', () => {
    expectOutOfRange(() => new StreamingEncoder({ run_id: tooBig }), 'run_id', tooBig);

    const encoder = new StreamingEncoder({});
    expectOutOfRange(
      () => encoder.writePreceder({ mars: { id: tooBig } }),
      'base[0].mars.id',
      tooBig,
    );
    expectOutOfRange(
      () => encoder.writeObject(descriptorWith({ id: tooBig }), PAYLOAD),
      'id',
      tooBig,
    );
    encoder.close();
  });
});
