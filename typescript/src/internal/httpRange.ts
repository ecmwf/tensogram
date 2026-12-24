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

export interface FetchRangeContext {
  url: string | URL;
  fetchFn: typeof globalThis.fetch;
  baseHeaders?: HeadersInit;
  signal?: AbortSignal;
}

/** The server answered a Range request with the complete body. */
export class RangeIgnoredError extends IoError {}

/** The body of a response, with a broken transfer reported as `IoError`. */
async function readBody(resp: Response): Promise<Uint8Array> {
  try {
    return new Uint8Array(await resp.arrayBuffer());
  } catch (err) {
    throw withCause(new IoError(`Range fetch failed: ${errorMessage(err)}`), err);
  }
}

/**
 * Issue a `Range: bytes=start-end-1` request covering `[start, end)`.
 *
 * A request that fails, or a status other than `206` and `200`, throws
 * `IoError`.  A `200` means that the server ignored the Range header:
 *
 * - `requireRange: true` (used during the lazy scan) throws
 *   {@link RangeIgnoredError}, so the caller can download the file once
 *   instead.
 * - `requireRange: false` (the default, used for payload fetches)
 *   slices the complete body on the client side.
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

  if (resp.status === 206) return await readBody(resp);

  if (resp.status === 200) {
    if (requireRange) {
      throw new RangeIgnoredError('Range request was answered with the complete body');
    }
    const bytes = await readBody(resp);
    if (end > bytes.byteLength) {
      throw new IoError(
        `Server returned ${bytes.byteLength} bytes but client asked for range ending at ${end}`,
      );
    }
    return bytes.subarray(start, end);
  }

  throw new IoError(`Range fetch: HTTP ${resp.status} ${resp.statusText || ''}`.trim());
}
