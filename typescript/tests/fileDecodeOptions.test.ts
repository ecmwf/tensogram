// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

/**
 * `verifyHash` and `nativeByteOrder` mean the same on every kind of
 * `TensogramFile`: local, in memory, downloaded whole, and lazy HTTP (which
 * decodes single frames fetched by Range request).
 */

import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import {
  EncodingError,
  decode,
  encode,
  frames,
  HashMismatchError,
  MissingHashError,
  TensogramFile,
} from '../src/index.js';
import type { DataObjectDescriptor, DecodedMessage } from '../src/index.js';
import { defaultMeta, initOnce, makeDescriptor, rangeFetch } from './helpers.js';

initOnce();

/** Two `uint32` values per object, stored big-endian. */
const WIRE = [
  new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]),
  new Uint8Array([9, 10, 11, 12, 13, 14, 15, 16]),
];
const VALUES = [
  [0x01020304, 0x05060708],
  [0x090a0b0c, 0x0d0e0f10],
];
const BIG_U32: DataObjectDescriptor = { ...makeDescriptor([2], 'uint32'), byte_order: 'big' };

function bigEndianMessage(hash: 'xxh3' | false = 'xxh3'): Uint8Array {
  return encode(
    defaultMeta(),
    WIRE.map((data) => ({ descriptor: BIG_U32, data })),
    { hash },
  );
}

/** The message with one payload byte of object 1 changed. */
function corruptedMessage(): Uint8Array {
  const msg = bigEndianMessage();
  const frame = frames(msg).filter((f) => f.frameType === 'NTensorFrame')[1];
  msg[frame.offset + 16] ^= 0xff;
  return msg;
}

/** A message whose only payload cannot be decompressed. */
function undecodableMessage(): Uint8Array {
  const data = new Uint32Array(1000);
  const msg = encode(defaultMeta(), [
    { descriptor: { ...makeDescriptor([1000], 'uint32'), compression: 'lz4' }, data },
  ]);
  const [frame] = frames(msg).filter((f) => f.frameType === 'NTensorFrame');
  // Behind the 4-byte LZ4 size prefix.
  msg.fill(0xff, frame.offset + 20, frame.offset + 24);
  return msg;
}

let directory: string;
beforeAll(() => {
  directory = mkdtempSync(join(tmpdir(), 'tensogram-ts-options-'));
});
afterAll(() => {
  rmSync(directory, { recursive: true, force: true });
});

let written = 0;

const BACKENDS: Array<[string, (msg: Uint8Array) => Promise<TensogramFile>]> = [
  [
    'lazy HTTP',
    async (msg) => {
      const { fetch } = rangeFetch(msg);
      return TensogramFile.fromUrl('https://example.invalid/a.tgm', { fetch });
    },
  ],
  [
    'downloaded HTTP',
    async (msg) =>
      TensogramFile.fromUrl('https://example.invalid/a.tgm', {
        fetch: async (_input, init) =>
          init?.method === 'HEAD'
            ? new Response(null, { status: 405 })
            : new Response(msg.slice()),
      }),
  ],
  ['in-memory', async (msg) => TensogramFile.fromBytes(msg)],
  [
    'local',
    async (msg) => {
      const path = join(directory, `${written++}.tgm`);
      writeFileSync(path, msg);
      return TensogramFile.open(path);
    },
  ],
];

/** The bytes behind the single object of a decoded message. */
function rawBytes(message: DecodedMessage): number[] {
  const view = message.objects[0].data() as unknown as ArrayBufferView;
  message.close();
  return Array.from(new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
}

function values(message: DecodedMessage): number[] {
  const data = message.objects[0].data() as Uint32Array;
  message.close();
  return Array.from(data);
}

describe.each(BACKENDS)('%s file', (_name, open) => {
  it('refuses a corrupted frame with verifyHash, naming the object', async () => {
    const file = await open(corruptedMessage());
    const single = file.messageObject(0, 1, { verifyHash: true });
    await expect(single).rejects.toThrow(HashMismatchError);
    await expect(single).rejects.toMatchObject({ objectIndex: 1 });
    await expect(file.messageObjectBatch([0], 1, { verifyHash: true })).rejects.toThrow(
      HashMismatchError,
    );
    // The intact object passes, and verification stays opt-in.
    expect(values(await file.messageObject(0, 0, { verifyHash: true }))).toEqual(VALUES[0]);
    (await file.messageObject(0, 1)).close();
    file.close();
  });

  it('refuses a frame without a hash with verifyHash', async () => {
    const file = await open(bigEndianMessage(false));
    const single = file.messageObject(0, 1, { verifyHash: true });
    await expect(single).rejects.toThrow(MissingHashError);
    await expect(single).rejects.toMatchObject({ objectIndex: 1 });
    await expect(file.messageObjectBatch([0], 1, { verifyHash: true })).rejects.toThrow(
      MissingHashError,
    );
    expect(values(await file.messageObject(0, 1))).toEqual(VALUES[1]);
    file.close();
  });

  it('returns a big-endian frame in the byte order asked for', async () => {
    const file = await open(bigEndianMessage());
    const wire = Array.from(WIRE[1]);
    expect(rawBytes(await file.messageObject(0, 1, { nativeByteOrder: false }))).toEqual(wire);
    const [batched] = await file.messageObjectBatch([0], 1, { nativeByteOrder: false });
    expect(rawBytes(batched)).toEqual(wire);
    expect(values(await file.messageObject(0, 1))).toEqual(VALUES[1]);
    const [native] = await file.messageObjectBatch([0], 1, { nativeByteOrder: true });
    expect(values(native)).toEqual(VALUES[1]);
    file.close();
  });

  it('describes a message without decoding its payloads', async () => {
    const msg = undecodableMessage();
    expect(() => decode(msg)).toThrow(EncodingError);
    const file = await open(msg);
    const { descriptors, metadata } = await file.messageDescriptors(0);
    expect(descriptors.map((d) => d.shape)).toEqual([[1000]]);
    expect(metadata.base).toHaveLength(1);
    file.close();
  });

  it('reads ranges of a big-endian frame in the host byte order', async () => {
    const file = await open(bigEndianMessage());
    const single = await file.messageObjectRange(0, 1, [[1, 1]]);
    expect(Array.from(single.parts[0] as Uint32Array)).toEqual([VALUES[1][1]]);
    const [batched] = await file.messageObjectRangeBatch([0], 1, [[0, 2]]);
    expect(Array.from(batched.parts[0] as Uint32Array)).toEqual(VALUES[1]);
    file.close();
  });
});
