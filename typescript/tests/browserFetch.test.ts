// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.

/**
 * Remote access with a `fetch` that checks its receiver as a browser's does.
 *
 * A browser's `fetch` throws `TypeError: Illegal invocation` when it is called
 * as a method of another object.  Node's does not, so these tests stand in for
 * a browser: every one of them requires that no complete download happens.
 */

import { readFile } from 'node:fs/promises';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { createAwsSigV4Fetch, encode, TensogramFile } from '../src/index.js';
import type { FromUrlOptions } from '../src/index.js';
import { defaultMeta, initOnce, makeDescriptor } from './helpers.js';

const URL_UNDER_TEST = 'https://example.invalid/browser.tgm';

interface Seen {
  method: string;
  range: string | null;
  authorization: string | null;
}

/** A Range-capable server behind a `fetch` that refuses a foreign receiver. */
function browserServer(body: Uint8Array): {
  fetch: typeof globalThis.fetch;
  requests: Seen[];
  fullDownloads: () => number;
} {
  const requests: Seen[] = [];
  async function fetch(
    this: unknown,
    _input: string | URL | Request,
    init?: RequestInit,
  ): Promise<Response> {
    if (this !== undefined && this !== globalThis) {
      throw new TypeError("Failed to execute 'fetch' on 'Window': Illegal invocation");
    }
    const headers = new Headers(init?.headers);
    const method = init?.method ?? 'GET';
    const range = headers.get('range');
    requests.push({ method, range, authorization: headers.get('authorization') });
    if (method === 'HEAD') {
      return new Response(null, {
        status: 200,
        headers: { 'accept-ranges': 'bytes', 'content-length': String(body.byteLength) },
      });
    }
    if (range === null) return new Response(body.slice(), { status: 200 });
    const [, start, end] = /^bytes=(\d+)-(\d+)$/.exec(range) ?? [];
    return new Response(body.slice(Number(start), Number(end) + 1), { status: 206 });
  }
  return {
    fetch,
    requests,
    fullDownloads: () => requests.filter((r) => r.method === 'GET' && r.range === null).length,
  };
}

function message(values: number): Uint8Array {
  return encode(defaultMeta(), [
    {
      descriptor: makeDescriptor([values], 'float32'),
      data: new Float32Array(values).map((_, i) => i),
    },
  ]);
}

function concat(parts: readonly Uint8Array[]): Uint8Array {
  const out = new Uint8Array(parts.reduce((n, p) => n + p.byteLength, 0));
  let offset = 0;
  for (const part of parts) {
    out.set(part, offset);
    offset += part.byteLength;
  }
  return out;
}

/** Five messages, the third with a frame too large to be read for its descriptor. */
function sampleFile(): Uint8Array {
  return concat([message(3), message(4), message(50_000), message(5), message(6)]);
}

/** The ways a browser application can end up with the browser's own `fetch`. */
const ways: ReadonlyArray<[string, (fetch: typeof globalThis.fetch) => FromUrlOptions]> = [
  [
    'the default fetch',
    (fetch) => {
      vi.stubGlobal('fetch', fetch);
      return {};
    },
  ],
  ['the browser fetch passed as the fetch option', (fetch) => ({ fetch })],
  [
    'createAwsSigV4Fetch over the default fetch',
    (fetch) => {
      vi.stubGlobal('fetch', fetch);
      return {
        fetch: createAwsSigV4Fetch({
          accessKeyId: 'AKIDEXAMPLE',
          secretAccessKey: 'secret',
          region: 'eu-west-1',
        }),
      };
    },
  ],
  [
    'createAwsSigV4Fetch over the browser fetch as fetchImpl',
    (fetch) => ({
      fetch: createAwsSigV4Fetch(
        { accessKeyId: 'AKIDEXAMPLE', secretAccessKey: 'secret', region: 'eu-west-1' },
        { fetchImpl: fetch },
      ),
    }),
  ],
];

describe.each(ways)('remote access in a browser with %s', (way, optionsFor) => {
  initOnce();
  afterEach(() => vi.unstubAllGlobals());

  const signed = way.startsWith('createAwsSigV4Fetch');

  async function open(body: Uint8Array, extra: FromUrlOptions = {}) {
    const server = browserServer(body);
    const file = await TensogramFile.fromUrl(URL_UNDER_TEST, {
      ...optionsFor(server.fetch),
      ...extra,
    });
    return { file, server };
  }

  function expectRangesOnly(server: ReturnType<typeof browserServer>): void {
    expect(server.fullDownloads()).toBe(0);
    for (const request of server.requests) {
      expect(request.authorization !== null).toBe(signed);
    }
  }

  it.each([true, false])('opens lazily (bidirectional: %s)', async (bidirectional) => {
    const body = sampleFile();
    const { file, server } = await open(body, { bidirectional });
    expect(file.messageCount).toBe(5);
    expectRangesOnly(server);
    const last = file.messageLayouts[4];
    const postamble = `bytes=${body.byteLength - 24}-${body.byteLength - 1}`;
    expect(server.requests.some((r) => r.range === postamble)).toBe(bidirectional);
    expect(last.offset + last.length).toBe(body.byteLength);
    file.close();
  });

  it('reads one message with one request', async () => {
    const { file, server } = await open(sampleFile());
    const before = server.requests.length;
    const decoded = await file.message(1);
    expect(decoded.objects[0].data()).toEqual(new Float32Array([0, 1, 2, 3]));
    decoded.close();
    expect(server.requests.length - before).toBe(1);
    expectRangesOnly(server);
    file.close();
  });

  it('prefetches layouts, reads descriptors and batches by range', async () => {
    const { file, server } = await open(sampleFile());
    const all = [0, 1, 2, 3, 4];
    await file.prefetchLayouts(all);
    expect((await file.messageMetadata(3)).version).toBe(3);
    expect((await file.messageDescriptors(2)).descriptors[0].shape).toEqual([50_000]);
    const objects = await file.messageObjectBatch(all, 0);
    expect(objects.map((o) => o.objects[0].data().length)).toEqual([3, 4, 50_000, 5, 6]);
    for (const object of objects) object.close();
    const ranges = await file.messageObjectRangeBatch(all, 0, [[1, 2]]);
    expect(ranges[2].parts[0]).toEqual(new Float32Array([1, 2]));
    expectRangesOnly(server);
    file.close();
  });

  it('reads a footer-indexed file by range', async () => {
    const fixture = new URL(
      '../../tests/remote-parity/fixtures/ten-msg-footer.tgm',
      import.meta.url,
    );
    const { file, server } = await open(new Uint8Array(await readFile(fixture)));
    expect(file.messageCount).toBe(10);
    await file.prefetchLayouts([0, 9]);
    const object = await file.messageObject(9, 0);
    expect(object.objects).toHaveLength(1);
    object.close();
    expectRangesOnly(server);
    file.close();
  });
});

describe("a caller's fetch", () => {
  initOnce();

  it('is called without a receiver, as `fetch(...)` calls it', async () => {
    const { fetch: browser } = browserServer(sampleFile());
    const receivers: unknown[] = [];
    const client = {
      fetch(this: unknown, input: string | URL | Request, init?: RequestInit) {
        receivers.push(this);
        return browser(input, init);
      },
    };
    const file = await TensogramFile.fromUrl(URL_UNDER_TEST, { fetch: client.fetch });
    (await file.messageObject(0, 0)).close();
    expect(receivers.length).toBeGreaterThan(2);
    expect(receivers.filter((r) => r !== undefined)).toEqual([]);
    file.close();
  });
});
