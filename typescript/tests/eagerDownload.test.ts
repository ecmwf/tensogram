// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.

/**
 * When `TensogramFile.fromUrl` downloads the complete file, and when it
 * passes an error on instead.
 */

import { afterEach, describe, expect, it, vi } from 'vitest';
import { encode, IoError, TensogramFile } from '../src/index.js';
import type { FromUrlOptions } from '../src/index.js';
import { defaultMeta, initOnce, makeDescriptor } from './helpers.js';

const URL_UNDER_TEST = 'https://example.invalid/eager.tgm';

/** Three messages. */
function sampleFile(): Uint8Array {
  const one = encode(defaultMeta(), [
    { descriptor: makeDescriptor([4], 'float32'), data: new Float32Array([1, 2, 3, 4]) },
  ]);
  const body = new Uint8Array(3 * one.byteLength);
  for (let i = 0; i < 3; i++) body.set(one, i * one.byteLength);
  return body;
}

interface Behaviour {
  /** Answer to `HEAD`; by default a `200` that advertises ranges. */
  head?: () => Response;
  /** Answer to the Range request with this number (from 0); by default a `206`. */
  range?: (nth: number) => Response | undefined;
}

function server(body: Uint8Array, behaviour: Behaviour = {}) {
  let fullDownloads = 0;
  let ranges = 0;
  const fetch: typeof globalThis.fetch = async (_input, init) => {
    if (init?.method === 'HEAD') {
      return (
        behaviour.head?.() ??
        new Response(null, {
          status: 200,
          headers: { 'accept-ranges': 'bytes', 'content-length': String(body.byteLength) },
        })
      );
    }
    const range = new Headers(init?.headers).get('range');
    if (range === null) {
      fullDownloads++;
      return new Response(body.slice(), { status: 200 });
    }
    const answer = behaviour.range?.(ranges++);
    if (answer !== undefined) return answer;
    const [, start, end] = /^bytes=(\d+)-(\d+)$/.exec(range) ?? [];
    return new Response(body.slice(Number(start), Number(end) + 1), { status: 206 });
  };
  return { fetch, fullDownloads: () => fullDownloads };
}

/** The reasons logged for downloading the complete file. */
async function eagerReasons(options: FromUrlOptions): Promise<unknown[]> {
  const debug = vi.spyOn(console, 'debug').mockImplementation(() => {});
  const file = await TensogramFile.fromUrl(URL_UNDER_TEST, { debug: true, ...options });
  file.close();
  return debug.mock.calls
    .filter((call) => call[0] === 'tensogram:scan:eager-download')
    .map((call) => call[1]);
}

describe.each([true, false])('a failed range request (bidirectional: %s)', (bidirectional) => {
  initOnce();

  // The first request of the walk, and a later one.
  it.each([0, 2])('passes a network error on (request %i)', async (failing) => {
    const failure = new TypeError('Failed to fetch');
    const { fetch, fullDownloads } = server(sampleFile(), {
      range: (nth) => {
        if (nth === failing) throw failure;
        return undefined;
      },
    });
    const opening = TensogramFile.fromUrl(URL_UNDER_TEST, { fetch, bidirectional });
    await expect(opening).rejects.toThrow(IoError);
    await expect(opening).rejects.toThrow('Failed to fetch');
    await expect(opening).rejects.toMatchObject({ cause: failure });
    expect(fullDownloads()).toBe(0);
  });

  it.each([403, 416, 500])('passes HTTP %i on', async (status) => {
    const { fetch, fullDownloads } = server(sampleFile(), {
      range: () => new Response(null, { status }),
    });
    const opening = TensogramFile.fromUrl(URL_UNDER_TEST, { fetch, bidirectional });
    await expect(opening).rejects.toThrow(IoError);
    await expect(opening).rejects.toThrow(`HTTP ${status}`);
    expect(fullDownloads()).toBe(0);
  });

  it('reports a broken transfer of a range', async () => {
    const failure = new TypeError('network error');
    const { fetch, fullDownloads } = server(sampleFile(), {
      range: () =>
        new Response(new ReadableStream({ start: (stream) => stream.error(failure) }), {
          status: 206,
        }),
    });
    const opening = TensogramFile.fromUrl(URL_UNDER_TEST, { fetch, bidirectional });
    await expect(opening).rejects.toThrow(IoError);
    await expect(opening).rejects.toMatchObject({ cause: failure });
    expect(fullDownloads()).toBe(0);
  });

  it('rejects when the caller aborts during the walk', async () => {
    const controller = new AbortController();
    const { fetch, fullDownloads } = server(sampleFile(), {
      range: () => {
        controller.abort();
        return undefined;
      },
    });
    const opening = TensogramFile.fromUrl(URL_UNDER_TEST, {
      fetch,
      bidirectional,
      signal: controller.signal,
    });
    await expect(opening).rejects.toThrow(IoError);
    expect(fullDownloads()).toBe(0);
  });
});

describe('downloading the complete file', () => {
  initOnce();
  afterEach(() => vi.restoreAllMocks());

  const head = (status: number, headers: Record<string, string>) => () =>
    new Response(null, { status, headers });

  it.each<[string, Behaviour]>([
    [
      'head-request-failed',
      {
        head: () => {
          throw new TypeError('Failed to fetch');
        },
      },
    ],
    ['head-status-405', { head: head(405, {}) }],
    [
      'no-accept-ranges',
      { head: () => head(200, { 'content-length': String(sampleFile().byteLength) })() },
    ],
    ['unusable-content-length', { head: head(200, { 'accept-ranges': 'bytes' }) }],
    ['range-ignored', { range: () => new Response(sampleFile().slice(), { status: 200 }) }],
  ])('reports %s', async (reason, behaviour) => {
    const { fetch, fullDownloads } = server(sampleFile(), behaviour);
    expect(await eagerReasons({ fetch })).toEqual([reason]);
    expect(fullDownloads()).toBe(1);
  });

  it('reports a streaming message, which cannot be walked by ranges', async () => {
    const body = sampleFile();
    const lastStart = (2 * body.byteLength) / 3;
    body.fill(0, lastStart + 16, lastStart + 24);
    const { fetch, fullDownloads } = server(body);
    expect(await eagerReasons({ fetch, bidirectional: false })).toEqual(['streaming-fwd']);
    expect(fullDownloads()).toBe(1);
  });

  it('reports a file whose start is not a message', async () => {
    const body = sampleFile();
    body.fill(0, 0, 8);
    const { fetch } = server(body);
    const [reason] = await eagerReasons({ fetch, bidirectional: false });
    expect(reason).toMatch(/^terminate-/);
  });

  it('is silent without `debug`', async () => {
    const debug = vi.spyOn(console, 'debug').mockImplementation(() => {});
    const { fetch } = server(sampleFile(), { head: head(405, {}) });
    (await TensogramFile.fromUrl(URL_UNDER_TEST, { fetch })).close();
    expect(debug).not.toHaveBeenCalled();
  });

  it('is not reported for a lazy open', async () => {
    const { fetch } = server(sampleFile());
    expect(await eagerReasons({ fetch })).toEqual([]);
  });
});
