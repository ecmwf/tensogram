// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.

/**
 * What `TensogramFile.fromUrl` makes of a server's answers: a wrong one is
 * an `IoError`, and a body that will not be read is cancelled.
 */

import { readFile } from 'node:fs/promises';
import { Readable } from 'node:stream';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { encode, IoError, TensogramFile } from '../src/index.js';
import { defaultMeta, initOnce, makeDescriptor } from './helpers.js';

const URL_UNDER_TEST = 'https://user:password@example.invalid/data.tgm?signature=secret';
const URL_IN_MESSAGES = 'https://example.invalid/data.tgm';

function message(values: number): Uint8Array {
  return encode(defaultMeta(), [
    {
      descriptor: makeDescriptor([values], 'float32'),
      data: new Float32Array(values).map((_, i) => i),
    },
  ]);
}

/** Three messages, the second with a frame too large to be read for its descriptor. */
function sampleFile(): Uint8Array {
  const parts = [message(4), message(50_000), message(5)];
  const body = new Uint8Array(parts.reduce((n, p) => n + p.byteLength, 0));
  let offset = 0;
  for (const part of parts) {
    body.set(part, offset);
    offset += part.byteLength;
  }
  return body;
}

async function footerIndexedFile(): Promise<Uint8Array> {
  const fixture = new URL(
    '../../tests/remote-parity/fixtures/ten-msg-footer.tgm',
    import.meta.url,
  );
  return new Uint8Array(await readFile(fixture));
}

/** One Range request: `[start, end)` of a file of `total` bytes. */
interface Asked {
  start: number;
  end: number;
  total: number;
  body: Uint8Array;
}

type Answer = (asked: Asked) => Response | undefined;

function partial(
  bytes: Uint8Array,
  contentRange?: string,
  headers: Record<string, string> = {},
): Response {
  return new Response(bytes.slice(), {
    status: 206,
    headers: {
      ...(contentRange === undefined ? {} : { 'content-range': contentRange }),
      ...headers,
    },
  });
}

/** `bytes a-b/total` of what was asked, each number moved by the given amount. */
function contentRange({ start, end, total }: Asked, dStart = 0, dEnd = 0, dTotal = 0): string {
  return `bytes ${start + dStart}-${end - 1 + dEnd}/${total + dTotal}`;
}

const exact = ({ body, start, end }: Asked): Uint8Array => body.subarray(start, end);

/** A server whose answers to Range requests `answer` may replace. */
function server(body: Uint8Array, head: Record<string, string> = {}) {
  const state: { answer: Answer; fullDownloads: number } = {
    answer: () => undefined,
    fullDownloads: 0,
  };
  const fetch: typeof globalThis.fetch = async (_input, init) => {
    if (init?.method === 'HEAD') {
      return new Response(null, {
        status: 200,
        headers: {
          'accept-ranges': 'bytes',
          'content-length': String(body.byteLength),
          ...head,
        },
      });
    }
    const range = new Headers(init?.headers).get('range');
    if (range === null) {
      state.fullDownloads++;
      return new Response(body.slice(), { status: 200 });
    }
    const [, first, last] = /^bytes=(\d+)-(\d+)$/.exec(range) ?? [];
    const asked = { start: Number(first), end: Number(last) + 1, total: body.byteLength, body };
    return state.answer(asked) ?? partial(exact(asked), contentRange(asked));
  };
  return { fetch, state };
}

const wrong: ReadonlyArray<[string, (asked: Asked) => Response, RegExp]> = [
  ['a short body', (a) => partial(exact(a).subarray(1), contentRange(a)), /\d+ bytes/],
  [
    'a long body',
    (a) => partial(a.body.subarray(a.start, a.end + 1), contentRange(a)),
    /\d+ bytes/,
  ],
  ['a short body and no Content-Range', (a) => partial(exact(a).subarray(1)), /\d+ bytes/],
  [
    'another start',
    (a) => partial(exact(a), contentRange(a, 1, 0)),
    /Content-Range "bytes \d+-\d+\/\d+"/,
  ],
  ['another end', (a) => partial(exact(a), contentRange(a, 0, 1)), /Content-Range/],
  ['another total', (a) => partial(exact(a), contentRange(a, 0, 0, 1)), /Content-Range/],
  [
    'no total',
    (a) => partial(exact(a), contentRange(a).replace(/\d+$/, '*')),
    /Content-Range "bytes \d+-\d+\/\*"/,
  ],
  [
    'a multipart body',
    (a) =>
      partial(exact(a), undefined, { 'content-type': 'multipart/byteranges; boundary=x' }),
    /multipart\/byteranges/,
  ],
  [
    'a coded body',
    (a) => partial(exact(a), contentRange(a), { 'content-encoding': 'gzip' }),
    /Content-Encoding "gzip"/,
  ],
];

describe.each(wrong)('a 206 with %s', (_name, answer, described) => {
  initOnce();

  it.each([true, false])('rejects the open (bidirectional: %s)', async (bidirectional) => {
    const { fetch, state } = server(sampleFile());
    state.answer = answer;
    const opening = TensogramFile.fromUrl(URL_UNDER_TEST, { fetch, bidirectional });
    await expect(opening).rejects.toThrow(IoError);
    await expect(opening).rejects.toThrow(URL_IN_MESSAGES);
    await expect(opening).rejects.toThrow(/bytes=\d+-\d+/);
    await expect(opening).rejects.toThrow(described);
    await expect(opening).rejects.not.toThrow(/secret|password/);
    expect(state.fullDownloads).toBe(0);
  });
});

describe('accepted answers', () => {
  initOnce();

  it.each<[string, (asked: Asked) => Response]>([
    ['no Content-Range, as across origins', (a) => partial(exact(a))],
    [
      'Content-Encoding identity',
      (a) => partial(exact(a), contentRange(a), { 'content-encoding': 'identity' }),
    ],
  ])('%s', async (_name, answer) => {
    const { fetch, state } = server(sampleFile());
    state.answer = answer;
    const file = await TensogramFile.fromUrl(URL_UNDER_TEST, { fetch });
    const decoded = await file.messageObject(2, 0);
    expect(decoded.objects[0].data()).toEqual(new Float32Array([0, 1, 2, 3, 4]));
    decoded.close();
    expect(state.fullDownloads).toBe(0);
    file.close();
  });
});

/** Every read of a lazy file that sends a Range request. */
const reads: ReadonlyArray<[string, (file: TensogramFile) => Promise<unknown>]> = [
  ['rawMessage', (f) => f.rawMessage(1)],
  ['message', (f) => f.message(1)],
  ['messageMetadata', (f) => f.messageMetadata(1)],
  ['messageDescriptors', (f) => f.messageDescriptors(1)],
  ['messageObject', (f) => f.messageObject(1, 0)],
  ['messageObjectRange', (f) => f.messageObjectRange(1, 0, [[1, 2]])],
  ['messageObjectBatch', (f) => f.messageObjectBatch([0, 1, 2], 0)],
  ['messageObjectRangeBatch', (f) => f.messageObjectRangeBatch([0, 1, 2], 0, [[1, 2]])],
  ['prefetchLayouts', (f) => f.prefetchLayouts([0, 1, 2])],
];

describe.each(reads)('a wrong answer to %s', (_name, read) => {
  initOnce();

  it.each<[string, (asked: Asked) => Response]>([
    ['a short body', (a) => partial(exact(a).subarray(1))],
    [
      'the bytes of another range',
      (a) =>
        partial(a.body.subarray(a.start - 8, a.end - 8), contentRange(a, -8, -8)),
    ],
    ['a 200 with a body of another length', () => new Response(new Uint8Array(8))],
  ])('is an IoError, and is not kept: %s', async (_case, answer) => {
    const { fetch, state } = server(sampleFile());
    const file = await TensogramFile.fromUrl(URL_UNDER_TEST, { fetch });
    state.answer = answer;
    await expect(read(file)).rejects.toThrow(IoError);
    await expect(read(file)).rejects.toThrow(URL_IN_MESSAGES);
    state.answer = () => undefined;
    await read(file);
    expect(state.fullDownloads).toBe(0);
    file.close();
  });
});

describe('the footer request of the open', () => {
  initOnce();
  afterEach(() => vi.restoreAllMocks());

  /** Answers the footer requests, which are the ones longer than a preamble. */
  const footers =
    (answer: (asked: Asked) => Response): Answer =>
    (asked) =>
      asked.end - asked.start > 24 ? answer(asked) : undefined;

  async function open(answer: (asked: Asked) => Response) {
    const { fetch, state } = server(await footerIndexedFile());
    let footerRequests = 0;
    state.answer = footers((asked) => {
      footerRequests++;
      return answer(asked);
    });
    const opening = TensogramFile.fromUrl(URL_UNDER_TEST, { fetch, debug: true });
    return { opening, state, footerRequests: () => footerRequests };
  }

  it.each<[string, () => Response, string]>([
    ['HTTP 500', () => new Response(null, { status: 500 }), 'HTTP 500'],
    [
      'a network error',
      () => {
        throw new TypeError('Failed to fetch');
      },
      'Failed to fetch',
    ],
    ['a short body', () => partial(new Uint8Array(1)), '1 bytes'],
  ])('passes %s on', async (_case, answer, text) => {
    vi.spyOn(console, 'debug').mockImplementation(() => {});
    const { opening, state, footerRequests } = await open(answer);
    await expect(opening).rejects.toThrow(IoError);
    await expect(opening).rejects.toThrow(text);
    expect(footerRequests()).toBeGreaterThan(0);
    expect(state.fullDownloads).toBe(0);
  });

  it('downloads the file once when answered with 200', async () => {
    const debug = vi.spyOn(console, 'debug').mockImplementation(() => {});
    const { opening, state } = await open(({ body }) => new Response(body.slice()));
    (await opening).close();
    expect(debug).toHaveBeenCalledWith('tensogram:scan:eager-download', 'range-ignored');
    expect(state.fullDownloads).toBe(1);
  });

  it('is still best effort when the footer does not parse', async () => {
    vi.spyOn(console, 'debug').mockImplementation(() => {});
    const { opening, state, footerRequests } = await open((a) =>
      partial(new Uint8Array(a.end - a.start)),
    );
    const file = await opening;
    expect(footerRequests()).toBeGreaterThan(0);
    expect(file.messageCount).toBe(10);
    state.answer = () => undefined;
    expect((await file.messageMetadata(9)).version).toBe(3);
    expect(state.fullDownloads).toBe(0);
    file.close();
  });
});

describe('a body that will not be read', () => {
  initOnce();

  /** An answer with a body of many chunks, noting whether it is cancelled. */
  function streamed(status: number, headers: Record<string, string> = {}) {
    const answers: { cancelled: boolean }[] = [];
    const answer = (): Response => {
      const seen = { cancelled: false };
      answers.push(seen);
      let chunks = 64;
      const body = new ReadableStream<Uint8Array>({
        pull: (stream) => {
          if (chunks-- > 0) stream.enqueue(new Uint8Array(1024));
          else stream.close();
        },
        cancel: () => {
          seen.cancelled = true;
        },
      });
      return new Response(body, { status, headers });
    };
    return { answer, answers };
  }

  it.each<[string, number, Record<string, string>]>([
    ['a 200 (the server ignores Range)', 200, {}],
    ['an error status', 500, {}],
    ['a refused 206', 206, { 'content-encoding': 'gzip' }],
  ])('is cancelled: %s', async (_case, status, headers) => {
    for (const bidirectional of [true, false]) {
      const { fetch, state } = server(sampleFile());
      const { answer, answers } = streamed(status, headers);
      state.answer = answer;
      const opening = TensogramFile.fromUrl(URL_UNDER_TEST, { fetch, bidirectional });
      if (status === 200) {
        (await opening).close();
        expect(state.fullDownloads).toBe(1);
      } else {
        await expect(opening).rejects.toThrow(IoError);
      }
      expect(answers.length).toBeGreaterThan(0);
      expect(answers.filter((a) => !a.cancelled)).toEqual([]);
    }
  });

  it.each<[string, () => Response]>([
    ['is missing', () => new Response(null, { status: 200 })],
    [
      'has already failed',
      () =>
        new Response(new ReadableStream({ start: (s) => s.error(new TypeError('aborted')) })),
    ],
  ])('downloads the file when the body of a 200 %s', async (_case, answer) => {
    const { fetch, state } = server(sampleFile());
    state.answer = answer;
    const file = await TensogramFile.fromUrl(URL_UNDER_TEST, { fetch });
    expect(file.messageCount).toBe(3);
    expect(state.fullDownloads).toBe(1);
    file.close();
  });
});

/**
 * A body of `length` zero bytes in chunks of 1 KiB, each made only when it is
 * asked for.  It is finite, so that a reader without a bound cannot run away.
 */
function counted(length: number) {
  const seen = { sent: 0, cancelled: false };
  const stream = new ReadableStream<Uint8Array>(
    {
      pull: (controller) => {
        const size = Math.min(1024, length - seen.sent);
        if (size === 0) return controller.close();
        seen.sent += size;
        controller.enqueue(new Uint8Array(size));
      },
      cancel: () => {
        seen.cancelled = true;
      },
    },
    { highWaterMark: 0 },
  );
  return { stream, seen };
}

/** How far past what was asked for the long bodies go. */
const EXCESS = 8 * 1024;

describe('a body longer than asked', () => {
  initOnce();

  async function opened() {
    const { fetch, state } = server(sampleFile());
    const file = await TensogramFile.fromUrl(URL_UNDER_TEST, { fetch });
    return { file, state };
  }

  it.each<[string, number, (asked: Asked) => number]>([
    ['206', 206, (a) => a.end - a.start],
    ['200', 200, (a) => a.total],
  ])('of a %s to a payload read is cancelled, not read to its end', async (_c, status, wanted) => {
    const { file, state } = await opened();
    let sent = () => 0;
    let cancelled = () => false;
    let length = 0;
    state.answer = (asked) => {
      length = wanted(asked) + EXCESS;
      const body = counted(length);
      sent = () => body.seen.sent;
      cancelled = () => body.seen.cancelled;
      return new Response(body.stream, { status });
    };
    // A message small enough that its bytes end well before the body does.
    const reading = file.rawMessage(0);
    await expect(reading).rejects.toThrow(IoError);
    await expect(reading).rejects.toThrow(/more than \d+ bytes/);
    await expect(reading).rejects.toThrow(URL_IN_MESSAGES);
    expect(cancelled()).toBe(true);
    expect(sent()).toBeLessThan(length);
    file.close();
  });

  it('of a 206 to the open is cancelled, not read to its end', async () => {
    const { fetch, state } = server(sampleFile());
    const body = counted(EXCESS);
    state.answer = () => new Response(body.stream, { status: 206 });
    const opening = TensogramFile.fromUrl(URL_UNDER_TEST, { fetch, bidirectional: false });
    await expect(opening).rejects.toThrow('more than 24 bytes');
    expect(body.seen.cancelled).toBe(true);
    expect(body.seen.sent).toBeLessThan(EXCESS);
  });

  it('with a Content-Length that says so is not read at all', async () => {
    const { fetch, state } = server(sampleFile());
    const body = counted(EXCESS);
    state.answer = () =>
      new Response(body.stream, {
        status: 206,
        headers: { 'content-length': String(EXCESS) },
      });
    const opening = TensogramFile.fromUrl(URL_UNDER_TEST, { fetch, bidirectional: false });
    await expect(opening).rejects.toThrow(IoError);
    expect(body.seen).toEqual({ sent: 0, cancelled: true });
  });

  it('is refused when the response has no stream', async () => {
    const { fetch, state } = server(sampleFile());
    state.answer = () =>
      ({
        status: 206,
        headers: new Headers(),
        body: null,
        arrayBuffer: async () => new ArrayBuffer(EXCESS),
      }) as unknown as Response;
    const opening = TensogramFile.fromUrl(URL_UNDER_TEST, { fetch, bidirectional: false });
    await expect(opening).rejects.toThrow(IoError);
  });
});

describe('the complete download', () => {
  initOnce();

  /** A server without Range support whose `GET` answers `body`. */
  function eagerServer(headStatus: number, headLength: number, get: () => Response) {
    const fetch: typeof globalThis.fetch = async (_input, init) =>
      init?.method === 'HEAD'
        ? new Response(null, {
            status: headStatus,
            headers: { 'content-length': String(headLength) },
          })
        : get();
    return fetch;
  }

  it('is cancelled once it passes the length that HEAD gave, declaring none', async () => {
    const length = sampleFile().byteLength;
    const body = counted(length + EXCESS);
    const fetch = eagerServer(200, length, () => new Response(body.stream));
    const opening = TensogramFile.fromUrl(URL_UNDER_TEST, { fetch });
    await expect(opening).rejects.toThrow(IoError);
    await expect(opening).rejects.toThrow(`more than ${length} bytes`);
    await expect(opening).rejects.toThrow(URL_IN_MESSAGES);
    await expect(opening).rejects.not.toThrow(/secret|password/);
    expect(body.seen.cancelled).toBe(true);
    expect(body.seen.sent).toBeLessThan(length + EXCESS);
  });

  it('opens a file that has grown since HEAD and declares its length', async () => {
    const body = sampleFile();
    const fetch = eagerServer(
      200,
      body.byteLength - 100,
      () =>
        new Response(body.slice(), {
          headers: { 'content-length': String(body.byteLength) },
        }),
    );
    const file = await TensogramFile.fromUrl(URL_UNDER_TEST, { fetch });
    expect(file.messageCount).toBe(3);
    file.close();
  });

  it('has no bound when the GET is coded', async () => {
    const fetch = eagerServer(
      200,
      100,
      () => new Response(sampleFile().slice(), { headers: { 'content-encoding': 'gzip' } }),
    );
    const file = await TensogramFile.fromUrl(URL_UNDER_TEST, { fetch });
    expect(file.messageCount).toBe(3);
    file.close();
  });

  // A browser hides `Content-Encoding` across origins: the lengths are then
  // those of the coded file, and the body is the file itself.
  it('takes a body longer than both Content-Lengths as a coded one', async () => {
    const fetch = eagerServer(
      200,
      100,
      () => new Response(sampleFile().slice(), { headers: { 'content-length': '100' } }),
    );
    const file = await TensogramFile.fromUrl(URL_UNDER_TEST, { fetch });
    expect(file.messageCount).toBe(3);
    file.close();
  });

  it('has no bound when HEAD gave no length of the file', async () => {
    const fetch = eagerServer(405, 100, () => new Response(sampleFile().slice()));
    const file = await TensogramFile.fromUrl(URL_UNDER_TEST, { fetch });
    expect(file.messageCount).toBe(3);
    file.close();
  });
});

/**
 * A response as `node-fetch` gives it: its body is a Node stream, which has
 * `destroy` but neither `getReader` nor `cancel`.
 */
function nodeResponse(status: number, bytes: Uint8Array) {
  const body = Readable.from([bytes.slice()]);
  const response = {
    status,
    ok: status >= 200 && status < 300,
    statusText: '',
    headers: new Headers(),
    body,
    arrayBuffer: async () => {
      const chunks: Uint8Array[] = [];
      for await (const chunk of body) chunks.push(chunk as Uint8Array);
      return new Uint8Array(Buffer.concat(chunks)).buffer;
    },
  };
  return { body, response: response as unknown as Response };
}

describe('a fetch whose body is a Node stream', () => {
  initOnce();

  /** Every `GET` answers with a Node stream; `ranged` says whether by ranges. */
  function nodeFetch(ranged: boolean, errorStatus?: number) {
    const file = sampleFile();
    const rangeAnswers: Readable[] = [];
    const fetch: typeof globalThis.fetch = async (_input, init) => {
      if (init?.method === 'HEAD') {
        return new Response(null, {
          headers: { 'accept-ranges': 'bytes', 'content-length': String(file.byteLength) },
        });
      }
      const range = new Headers(init?.headers).get('range');
      if (range === null) return nodeResponse(200, file).response;
      const [, first, last] = /^bytes=(\d+)-(\d+)$/.exec(range) ?? [];
      const answer =
        errorStatus !== undefined
          ? nodeResponse(errorStatus, new Uint8Array(8))
          : ranged
            ? nodeResponse(206, file.subarray(Number(first), Number(last) + 1))
            : nodeResponse(200, file);
      rangeAnswers.push(answer.body);
      return answer.response;
    };
    return { fetch, rangeAnswers };
  }

  it('reads by ranges from 206 answers', async () => {
    const { fetch } = nodeFetch(true);
    const file = await TensogramFile.fromUrl(URL_UNDER_TEST, { fetch });
    const decoded = await file.messageObject(2, 0);
    expect(decoded.objects[0].data()).toEqual(new Float32Array([0, 1, 2, 3, 4]));
    decoded.close();
    file.close();
  });

  it('destroys the unread 200 of the open and downloads the file', async () => {
    const { fetch, rangeAnswers } = nodeFetch(false);
    const file = await TensogramFile.fromUrl(URL_UNDER_TEST, { fetch });
    expect(file.messageCount).toBe(3);
    expect(rangeAnswers.length).toBeGreaterThan(0);
    expect(rangeAnswers.filter((body) => !body.destroyed)).toEqual([]);
    file.close();
  });

  it('slices a 200 to a payload read', async () => {
    const { fetch, state } = server(sampleFile());
    const file = await TensogramFile.fromUrl(URL_UNDER_TEST, { fetch });
    state.answer = ({ body }) => nodeResponse(200, body).response;
    const decoded = await file.messageObject(2, 0);
    expect(decoded.objects[0].data()).toEqual(new Float32Array([0, 1, 2, 3, 4]));
    decoded.close();
    file.close();
  });

  it('passes an error status on, destroying its body', async () => {
    const { fetch, rangeAnswers } = nodeFetch(true, 500);
    await expect(TensogramFile.fromUrl(URL_UNDER_TEST, { fetch })).rejects.toThrow('HTTP 500');
    expect(rangeAnswers.filter((body) => !body.destroyed)).toEqual([]);
  });

  it('leaves alone an unread body that can be neither cancelled nor destroyed', async () => {
    const { fetch, state } = server(sampleFile());
    state.answer = () =>
      ({ status: 500, statusText: '', headers: new Headers(), body: {} }) as unknown as Response;
    await expect(TensogramFile.fromUrl(URL_UNDER_TEST, { fetch })).rejects.toThrow('HTTP 500');
  });
});

describe('a compressed 200 to a payload read', () => {
  initOnce();

  // Small or incompressible data can grow when coded.  A browser hides
  // `Content-Encoding` across origins unless the server exposes it.
  it.each<[string, Record<string, string>]>([
    ['whose coding is known', { 'content-encoding': 'gzip' }],
    ['whose coding is hidden', {}],
  ])('is judged by its decoded length: one %s', async (_case, coding) => {
    const { fetch, state } = server(sampleFile());
    const file = await TensogramFile.fromUrl(URL_UNDER_TEST, { fetch });
    state.answer = ({ body }) =>
      new Response(body.slice(), {
        status: 200,
        headers: { ...coding, 'content-length': String(body.byteLength + 100) },
      });
    const decoded = await file.messageObject(2, 0);
    expect(decoded.objects[0].data()).toEqual(new Float32Array([0, 1, 2, 3, 4]));
    decoded.close();
    file.close();
  });
});

describe('before the complete download', () => {
  initOnce();

  const abortedDuringHead: ReadonlyArray<[string, () => Response]> = [
    [
      'and HEAD rejects',
      () => {
        throw new DOMException('This operation was aborted', 'AbortError');
      },
    ],
    ['and HEAD answers without Accept-Ranges', () => new Response(null, { status: 200 })],
  ];

  it.each(abortedDuringHead)('no GET follows when the caller aborted %s', async (_case, head) => {
    const controller = new AbortController();
    const methods: string[] = [];
    const fetch: typeof globalThis.fetch = async (_input, init) => {
      methods.push(init?.method ?? 'GET');
      controller.abort();
      return head();
    };
    const opening = TensogramFile.fromUrl(URL_UNDER_TEST, {
      fetch,
      signal: controller.signal,
    });
    await expect(opening).rejects.toThrow(IoError);
    await expect(opening).rejects.toThrow(/abort/i);
    expect(methods).toEqual(['HEAD']);
  });

  it('a HEAD with a coded length is not used for ranges', async () => {
    const debug = vi.spyOn(console, 'debug').mockImplementation(() => {});
    const { fetch, state } = server(sampleFile(), {
      'content-encoding': 'gzip',
      'content-length': '100',
    });
    const file = await TensogramFile.fromUrl(URL_UNDER_TEST, { fetch, debug: true });
    expect(debug).toHaveBeenCalledWith(
      'tensogram:scan:eager-download',
      'unusable-content-length',
    );
    expect(file.messageCount).toBe(3);
    expect(state.fullDownloads).toBe(1);
    file.close();
    debug.mockRestore();
  });
});
