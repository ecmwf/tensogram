// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.

import { beforeAll } from 'vitest';
import { init } from '../src/index.js';
import type { DataObjectDescriptor, Dtype, GlobalMetadata } from '../src/index.js';

/** Ensure WASM is initialised exactly once per worker. */
export function initOnce(): void {
  beforeAll(async () => {
    await init();
  });
}

/**
 * Build a minimal descriptor in little-endian native layout, with row-major
 * strides derived from `shape`.
 */
export function makeDescriptor(shape: readonly number[], dtype: Dtype): DataObjectDescriptor {
  const strides: number[] = new Array(shape.length).fill(1);
  for (let i = shape.length - 2; i >= 0; i--) {
    strides[i] = strides[i + 1] * shape[i + 1];
  }
  return {
    type: 'ntensor',
    ndim: shape.length,
    shape,
    strides,
    dtype,
    byte_order: 'little',
    encoding: 'none',
    filter: 'none',
    compression: 'none',
  };
}

/**
 * A server for `TensogramFile.fromUrl` that answers Range requests.
 * `ranges` lists the `Range` header of every GET, in order.
 */
export function rangeFetch(body: Uint8Array): {
  fetch: typeof globalThis.fetch;
  ranges: string[];
} {
  const ranges: string[] = [];
  const fetch: typeof globalThis.fetch = async (_input, init) => {
    if (init?.method === 'HEAD') {
      return new Response(null, {
        status: 200,
        headers: { 'accept-ranges': 'bytes', 'content-length': String(body.byteLength) },
      });
    }
    const range = new Headers(init?.headers).get('range') ?? '';
    ranges.push(range);
    const [, start, end] = /^bytes=(\d+)-(\d+)$/.exec(range) ?? [];
    return new Response(body.slice(Number(start), Number(end) + 1), {
      status: 206,
      headers: { 'content-range': `bytes ${start}-${end}/${body.byteLength}` },
    });
  };
  return { fetch, ranges };
}

/** Minimal metadata — the CBOR frame is free-form, so an empty
 *  object is valid input.  The wire-format version lives in the
 *  preamble and is supplied automatically by the encoder. */
export function defaultMeta(): GlobalMetadata {
  return {};
}
