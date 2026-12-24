// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

/**
 * HTTP Range-request helpers used by the lazy TensogramFile backend.
 *
 * `@internal` — not re-exported from `index.ts`.
 */

import { IoError } from '../errors.js';
import { errorMessage, withCause } from './io.js';
import { concatBytes } from './rangePack.js';

export interface FetchRangeContext {
  url: string | URL;
  fetchFn: typeof globalThis.fetch;
  /** Length of the file, as `HEAD` gave it. */
  fileLength: number;
  baseHeaders?: HeadersInit;
  signal?: AbortSignal;
}

/** The server answered a Range request with the complete body. */
export class RangeIgnoredError extends IoError {}

/** The `Content-Encoding` of an answer, unless it has none or `identity`. */
export function contentCoding(headers: Headers): string | undefined {
  const coding = headers.get('content-encoding')?.trim().toLowerCase();
  return coding === '' || coding === 'identity' ? undefined : coding;
}

/** What may stop a body: a web stream or its reader cancels, a Node stream is destroyed. */
interface Stoppable {
  cancel?: () => Promise<void>;
  destroy?: () => void;
}

/**
 * Stop the transfer of a body that will not be read, or not to its end.  A
 * caller's `fetch` may give a Node stream as the body (`node-fetch` does).
 */
function discard(body: unknown): void {
  const stream = body as Stoppable | null | undefined;
  if (typeof stream?.cancel === 'function') {
    // The cancel of a body that already failed, or was aborted, rejects:
    // there is then no transfer left to stop.
    void stream.cancel().catch(() => undefined);
  } else {
    stream?.destroy?.();
  }
}

/**
 * The body of a response, or `null` when it is longer than `limit` bytes.  A
 * web stream is then neither read nor transferred any further; a body without
 * `getReader` is read whole before its length is known.  A broken transfer
 * rejects with the stream's error.
 */
export async function readBody(resp: Response, limit: number): Promise<Uint8Array | null> {
  if (typeof resp.body?.getReader !== 'function') {
    const bytes = new Uint8Array(await resp.arrayBuffer());
    return bytes.byteLength > limit ? null : bytes;
  }
  const reader = resp.body.getReader();
  const chunks: Uint8Array[] = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return concatBytes(chunks);
    received += value.byteLength;
    if (received > limit) {
      discard(reader);
      return null;
    }
    chunks.push(value);
  }
}

/** The URL as error messages give it: without credentials or query, which may hold secrets. */
export function urlInMessages(url: string | URL): string {
  return String(url)
    .replace(/[?#].*$/, '')
    .replace(/\/\/[^/]*@/, '//');
}

/** The error for an answer that is not the range `[start, end)`. */
function wrongAnswer(ctx: FetchRangeContext, start: number, end: number, got: string): IoError {
  return new IoError(
    `Range fetch of ${urlInMessages(ctx.url)}: asked for bytes=${start}-${end - 1} ` +
      `of ${ctx.fileLength}, the server answered ${got}`,
  );
}

/**
 * What the headers of a `206` show to be wrong for the range `[start, end)`
 * of a file of `total` bytes, else `null`.  A browser hides `Content-Range`
 * across origins unless the server exposes it, so a missing one is left to
 * the check of the body's length.
 */
function headerFault(headers: Headers, start: number, end: number, total: number): string | null {
  if (/^\s*multipart\/byteranges/i.test(headers.get('content-type') ?? '')) {
    return '206 multipart/byteranges';
  }
  const coding = contentCoding(headers);
  if (coding !== undefined) {
    return `206 with Content-Encoding "${coding}": a coded file cannot be read by ranges`;
  }
  // Refused before the body is read.  Only here: the declared length of a
  // coded `200` may be larger than the file, and its coding may be hidden.
  const declared = Number(headers.get('content-length') ?? NaN);
  if (declared > end - start) return `206 with Content-Length ${declared}`;
  const contentRange = headers.get('content-range');
  if (contentRange === null) return null;
  const named = /^\s*bytes (\d+)-(\d+)\/(\d+)\s*$/i.exec(contentRange);
  const matches =
    named !== null &&
    Number(named[1]) === start &&
    Number(named[2]) === end - 1 &&
    Number(named[3]) === total;
  return matches ? null : `206 with Content-Range "${contentRange}"`;
}

/** {@link readBody}, with a broken transfer of a range reported as `IoError`. */
async function readRangeBody(resp: Response, limit: number): Promise<Uint8Array | null> {
  try {
    return await readBody(resp, limit);
  } catch (err) {
    throw withCause(new IoError(`Range fetch failed: ${errorMessage(err)}`), err);
  }
}

/**
 * Issue a `Range: bytes=start-end-1` request covering `[start, end)`.
 *
 * The range lies within the file: the answer is exactly `end - start`
 * bytes, or this throws `IoError`.  It does so too for a request that
 * fails, a status other than `206` and `200`, and a `206` whose headers
 * name another range or file length, or a coded or multipart body.
 *
 * A `200` means that the server ignored the Range header:
 *
 * - `requireRange: true` (used during the lazy scan) throws
 *   {@link RangeIgnoredError}, so the caller can download the file once
 *   instead.
 * - `requireRange: false` (the default, used for payload fetches)
 *   slices the complete body, which must have the file's length, on the
 *   client side.
 *
 * A body that is not read is cancelled.
 *
 * `overrideSignal`, when supplied, takes precedence over
 * `ctx.signal` for the underlying `fetch`.  Used by the bidirectional
 * scan loop to drive a per-iteration child {@link AbortController}
 * that cancels the sibling Range fetch when one side fails, without
 * leaking that cancellation into post-open Range requests that still
 * honour the user's top-level signal.
 */
export async function fetchRange(
  ctx: FetchRangeContext,
  start: number,
  end: number,
  requireRange = false,
  overrideSignal?: AbortSignal,
): Promise<Uint8Array> {
  const headers = new Headers(ctx.baseHeaders);
  headers.set('Range', `bytes=${start}-${end - 1}`);
  const init: RequestInit = { method: 'GET', headers };
  const signal = overrideSignal ?? ctx.signal;
  if (signal !== undefined) init.signal = signal;

  let resp: Response;
  try {
    resp = await ctx.fetchFn(ctx.url, init);
  } catch (err) {
    throw withCause(new IoError(`Range fetch failed: ${errorMessage(err)}`), err);
  }

  if (resp.status === 206) {
    const fault = headerFault(resp.headers, start, end, ctx.fileLength);
    if (fault !== null) {
      discard(resp.body);
      throw wrongAnswer(ctx, start, end, fault);
    }
    const bytes = await readRangeBody(resp, end - start);
    if (bytes === null || bytes.byteLength !== end - start) {
      const got = bytes === null ? `more than ${end - start}` : bytes.byteLength;
      throw wrongAnswer(ctx, start, end, `206 with ${got} bytes`);
    }
    return bytes;
  }

  if (resp.status === 200) {
    if (requireRange) {
      discard(resp.body);
      throw new RangeIgnoredError('Range request was answered with the complete body');
    }
    const bytes = await readRangeBody(resp, ctx.fileLength);
    if (bytes === null || bytes.byteLength !== ctx.fileLength) {
      const got = bytes === null ? `more than ${ctx.fileLength}` : bytes.byteLength;
      throw wrongAnswer(ctx, start, end, `200 with ${got} bytes, not the file`);
    }
    return bytes.subarray(start, end);
  }

  discard(resp.body);
  throw new IoError(`Range fetch: HTTP ${resp.status} ${resp.statusText || ''}`.trim());
}
