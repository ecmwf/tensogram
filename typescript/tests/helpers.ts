// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.

import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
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

/**
 * An empty `float32` tensor whose dimensions `encode()` refuses, written by the
 * Python package:
 * `tensogram.encode({"base": [{"name": "2t"}]}, [({"type": "ntensor", "shape":
 * shape, "strides": strides, "dtype": "float32"}, np.zeros(0, np.float32))])`
 * with
 *
 * | name             | shape        | strides   |
 * |------------------|--------------|-----------|
 * | `huge_dimension` | `[2**60, 0]` | `[0, 1]`  |
 * | `dimension_2_53` | `[2**53, 0]` | `[0, 1]`  |
 * | `huge_stride`    | `[0]`        | `[2**60]` |
 *
 * The viewer's tests read `huge_dimension` too.
 */
export function largeDimensionMessage(
  name: 'huge_dimension' | 'dimension_2_53' | 'huge_stride',
): Uint8Array {
  const url = new URL(`./fixtures/${name}.tgm`, import.meta.url);
  return new Uint8Array(readFileSync(fileURLToPath(url)));
}

/** Minimal metadata — the CBOR frame is free-form, so an empty
 *  object is valid input.  The wire-format version lives in the
 *  preamble and is supplied automatically by the encoder. */
export function defaultMeta(): GlobalMetadata {
  return {};
}
