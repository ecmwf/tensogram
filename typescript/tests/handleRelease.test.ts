// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

/**
 * A wrapper that cannot finish building its result frees the WASM handle it
 * was building it from: the caller never gets anything to `close()`.
 */

import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  decode,
  decodeObject,
  decodeStream,
  decodeWithMasks,
  encode,
  MetadataError,
  TensogramFile,
} from '../src/index.js';
import type { DataObjectDescriptor } from '../src/index.js';
import { getWbg } from '../src/init.js';
import { initOnce, makeDescriptor, rangeFetch } from './helpers.js';

initOnce();
afterEach(() => {
  vi.restoreAllMocks();
});

/**
 * An empty tensor with a dimension beyond the safe integer range: the message
 * decodes, and converting its descriptor throws.
 */
function unreadableDescriptor(): Uint8Array {
  const descriptor = {
    ...makeDescriptor([0], 'float32'),
    ndim: 2,
    shape: [2n ** 60n, 0],
    strides: [0, 1],
  } as unknown as DataObjectDescriptor;
  return encode({}, [{ descriptor, data: new Float32Array(0) }]);
}

/** Count the calls to `free()` on a handle. */
function countFrees(handle: { free(): void }, freed: { count: number }): void {
  const free = handle.free.bind(handle);
  handle.free = () => {
    freed.count += 1;
    free();
  };
}

type Factory = 'decode' | 'decode_object' | 'decode_with_masks' | 'decode_object_from_frame';

/** Count the frees of every handle that the WASM export `name` returns. */
function watch(name: Factory): { count: number } {
  const freed = { count: 0 };
  const wbg = getWbg();
  const original = wbg[name] as (...args: unknown[]) => { free(): void };
  vi.spyOn(wbg, name).mockImplementation(((...args: unknown[]) => {
    const handle = original(...args);
    countFrees(handle, freed);
    return handle;
  }) as never);
  return freed;
}

function streamOf(bytes: Uint8Array): ReadableStream<Uint8Array> {
  return new ReadableStream({
    start(controller) {
      controller.enqueue(bytes);
      controller.close();
    },
  });
}

describe('a handle whose conversion throws is freed', () => {
  it.each([
    ['decode', 'decode', (msg: Uint8Array) => decode(msg)],
    ['decodeObject', 'decode_object', (msg: Uint8Array) => decodeObject(msg, 0)],
    ['decodeWithMasks', 'decode_with_masks', (msg: Uint8Array) => decodeWithMasks(msg)],
  ] as const)('%s', (_name, factory, read) => {
    const msg = unreadableDescriptor();
    const freed = watch(factory);
    expect(() => read(msg)).toThrow(MetadataError);
    expect(freed.count).toBe(1);
  });

  it('messageObject on a lazy remote file', async () => {
    const { fetch } = rangeFetch(unreadableDescriptor());
    const file = await TensogramFile.fromUrl('https://example.invalid/a.tgm', { fetch });
    const freed = watch('decode_object_from_frame');
    await expect(file.messageObject(0, 0)).rejects.toThrow(MetadataError);
    expect(freed.count).toBe(1);
  });

  it('a frame of decodeStream', async () => {
    const prototype = getWbg().StreamingDecoder.prototype;
    const nextFrame = prototype.next_frame;
    const freed = { count: 0 };
    vi.spyOn(prototype, 'next_frame').mockImplementation(function (this: typeof prototype) {
      const handle = nextFrame.call(this);
      if (handle !== undefined) countFrees(handle, freed);
      return handle;
    });
    const frames = decodeStream(streamOf(unreadableDescriptor()));
    await expect(frames.next()).rejects.toThrow(MetadataError);
    expect(freed.count).toBe(1);
  });

  it('the decoder of decodeStream on a locked stream', async () => {
    const free = vi.spyOn(getWbg().StreamingDecoder.prototype, 'free');
    const stream = streamOf(new Uint8Array(0));
    stream.getReader();
    await expect(decodeStream(stream).next()).rejects.toThrow(TypeError);
    expect(free).toHaveBeenCalledTimes(1);
  });
});
