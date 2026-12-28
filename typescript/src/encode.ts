// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

/**
 * Encode wrapper.
 *
 * Translates the ergonomic TS surface into the positional argument list
 * the wasm-bindgen `encode()` export expects: metadata, the
 * `{descriptor, data}` array, then the option scalars (hash, the
 * NaN / Inf mask knobs, aggregate-hash placement).
 *
 * Option names that the WASM side does not parse itself —
 * `aggregateHash` and the platform-no-op `compressionBackend` — are
 * validated here so a typo surfaces as an {@link InvalidArgumentError}
 * naming the offending option rather than as a generic framing error
 * from across the boundary.
 */

import { rethrowTyped, InvalidArgumentError } from './errors.js';
import { getWbg } from './init.js';
import {
  assertKnownName,
  assertValidAggregateHash,
  assertValidDescriptor,
  assertValidMetadata,
  smallMaskThresholdForWasm,
  toPayloadView,
} from './internal/validation.js';
import type {
  CompressionBackend,
  EncodeInput,
  EncodeOptions,
  GlobalMetadata,
} from './types.js';

/** Accepted {@link CompressionBackend} names.  See above for the shape. */
const COMPRESSION_BACKENDS: Record<CompressionBackend, true> = {
  auto: true,
  ffi: true,
  pure: true,
};

/**
 * Encode global metadata + a list of `(descriptor, data)` pairs into a
 * single Tensogram message.
 *
 * @param metadata - Global metadata (free-form CBOR; only `base`, `_reserved_`, and `_extra_` are library-interpreted)
 * @param objects  - Data objects; each `data` is any `ArrayBufferView`
 *                   (`TypedArray`, `DataView`, ...).  A typed array of wider
 *                   elements must fit the descriptor's dtype and is stored in
 *                   its `byte_order`; `Uint8Array`, `Int8Array` and `DataView`
 *                   bytes fit any dtype and are stored as they are.
 * @param options  - Optional hash selection, strict-finite flags, and
 *                   aggregate-hash placement.  See {@link EncodeOptions}.
 * @returns Wire-format bytes as a `Uint8Array`
 * @throws {MetadataError} if metadata is malformed
 * @throws {EncodingError} if a pipeline stage rejects the input (e.g. NaN in simple_packing)
 *                         or if the strict-finite check catches a NaN/Inf
 * @throws {CompressionError} if a compression codec fails
 * @throws {InvalidArgumentError} if `aggregateHash` or `compressionBackend`
 *                         names an unknown value, `smallMaskThresholdBytes`
 *                         is not a non-negative safe integer, or a typed array
 *                         does not fit the descriptor's dtype (an `Int32Array`
 *                         under `float32`, say)
 */
export function encode(
  metadata: GlobalMetadata,
  objects: readonly EncodeInput[],
  options?: EncodeOptions,
): Uint8Array {
  assertValidMetadata(metadata);
  assertValidObjects(objects);
  assertValidAggregateHash(options?.aggregateHash);
  // Validated but deliberately NOT forwarded: the WASM bundle carries
  // pure-Rust codecs only, so no value can change the bytes produced.
  // See `EncodeOptions.compressionBackend` for the platform-no-op
  // rationale — we still reject typos rather than swallow them.
  assertKnownName(
    options?.compressionBackend,
    COMPRESSION_BACKENDS,
    'compressionBackend',
  );
  const smallMaskThreshold = smallMaskThresholdForWasm(options?.smallMaskThresholdBytes);

  const wbg = getWbg();
  const objArray = objects.map((o) => ({
    descriptor: o.descriptor,
    data: toPayloadView(o.data, o.descriptor),
  }));

  // Default to hashing. Opt out explicitly with `{ hash: false }`.
  const hash = options?.hash !== false;
  return rethrowTyped(() =>
    wbg.encode(
      metadata,
      objArray,
      hash,
      options?.allowNan ?? false,
      options?.allowInf ?? false,
      options?.nanMaskMethod,
      options?.posInfMaskMethod,
      options?.negInfMaskMethod,
      smallMaskThreshold,
      options?.aggregateHash,
    ),
  );
}

function assertValidObjects(objects: readonly EncodeInput[]): void {
  if (!Array.isArray(objects)) {
    throw new InvalidArgumentError(`objects must be an array, got ${typeof objects}`);
  }
  for (let i = 0; i < objects.length; i++) {
    const o = objects[i];
    if (o === null || typeof o !== 'object') {
      throw new InvalidArgumentError(`objects[${i}] must be a { descriptor, data } pair`);
    }
    assertValidDescriptor(o.descriptor, i);
    if (!ArrayBuffer.isView(o.data)) {
      throw new InvalidArgumentError(
        `objects[${i}].data must be an ArrayBufferView (TypedArray, DataView, ...)`,
      );
    }
  }
}
