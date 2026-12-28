// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

/**
 * Shared runtime-validation helpers.
 *
 * Every public TS entrypoint that builds or appends a wire-format
 * message (`encode`, `encodePreEncoded`, `StreamingEncoder`,
 * `TensogramFile#append`) funnels through these helpers so error
 * messages are identical across the surface and the policy for
 * rejecting malformed `metadata` / `descriptor` only lives in one
 * place.
 *
 * `@internal` — not re-exported from `index.ts`.
 */

import { DTYPE_BYTE_WIDTH, SUPPORTED_DTYPES } from '../dtype.js';
import { InvalidArgumentError } from '../errors.js';
import type {
  AggregateHashPolicy,
  DataObjectDescriptor,
  Dtype,
  GlobalMetadata,
  ScanOptions,
} from '../types.js';

/** Whether this JavaScript engine lays out multi-byte elements little-endian. */
const HOST_LITTLE_ENDIAN = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

/**
 * Accepted {@link AggregateHashPolicy} names, for runtime validation of
 * plain-JS callers who bypass the compile-time union.
 *
 * Declared as a `Record` keyed by the union so the compiler rejects
 * this table the moment a policy is added to — or removed from — the
 * type: the runtime mirror cannot drift from `AggregateHashPolicy`.
 */
const AGGREGATE_HASH_POLICIES: Record<AggregateHashPolicy, true> = {
  auto: true,
  none: true,
  header: true,
  footer: true,
  both: true,
};

/**
 * Reject an option value that is not in its accepted-name table.  An
 * `undefined` value means "not supplied" and always passes — the
 * encoder applies its own default.
 */
export function assertKnownName(
  value: string | undefined,
  accepted: Record<string, true>,
  option: string,
): void {
  if (value === undefined) return;
  if (!Object.hasOwn(accepted, value)) {
    throw new InvalidArgumentError(
      `unknown ${option} '${value}', expected one of: ${Object.keys(accepted).join(', ')}`,
    );
  }
}

/** Assert that `policy`, when supplied, is an {@link AggregateHashPolicy}. */
export function assertValidAggregateHash(policy: string | undefined): void {
  assertKnownName(policy, AGGREGATE_HASH_POLICIES, 'aggregateHash');
}

/** Assert that a byte count, when supplied, is a non-negative safe integer. */
function assertByteCount(value: number | undefined, option: string): void {
  if (value !== undefined && !(Number.isSafeInteger(value) && value >= 0)) {
    throw new InvalidArgumentError(
      `${option} must be a non-negative safe integer, got ${String(value)}`,
    );
  }
}

/** Assert that the byte count in `opts` is a non-negative safe integer. */
export function assertValidScanOptions(opts: ScanOptions | undefined): void {
  assertByteCount(opts?.maxMessageSize, 'maxMessageSize');
}

/**
 * Validate `smallMaskThresholdBytes` and give it the width of the WASM
 * `usize`, 32 bits, which would otherwise keep only the low bits.
 *
 * A value above `0xffffffff` is passed as `0xffffffff`.  This is not a
 * loss: no mask in WASM memory can be that large, so both values mean
 * "keep every mask uncompressed".
 */
export function smallMaskThresholdForWasm(bytes: number | undefined): number | undefined {
  assertByteCount(bytes, 'smallMaskThresholdBytes');
  return bytes === undefined ? undefined : Math.min(bytes, 0xffff_ffff);
}

/**
 * Assert that `meta` is shaped like a `GlobalMetadata` the encoder can
 * process: a plain object, no client-written `_reserved_`, and every
 * `base[i]` entry is a plain object with no `_reserved_` key.
 *
 * The CBOR metadata frame is free-form (see
 * `plans/WIRE_FORMAT.md` §6.1) — the only library-enforced invariants
 * are the `_reserved_` protection and the shape of `base`.  Any
 * top-level `version` the caller supplies is carried through as a
 * free-form `_extra_` annotation; the wire-format version itself
 * lives in the preamble (see `plans/WIRE_FORMAT.md` §3) and is
 * accessible at `WIRE_VERSION`.
 */
export function assertValidMetadata(meta: GlobalMetadata): void {
  if (meta === null || typeof meta !== 'object') {
    throw new InvalidArgumentError(
      `metadata must be a plain object, got ${typeof meta}`,
    );
  }
  if ('_reserved_' in meta && meta._reserved_ !== undefined) {
    throw new InvalidArgumentError(
      'metadata._reserved_ is managed by the library; client code must not write it',
    );
  }
  if (meta.base !== undefined) {
    if (!Array.isArray(meta.base)) {
      throw new InvalidArgumentError(
        `metadata.base must be an array, got ${typeof meta.base}`,
      );
    }
    for (let i = 0; i < meta.base.length; i++) {
      const entry = meta.base[i];
      if (entry === null || typeof entry !== 'object') {
        throw new InvalidArgumentError(`metadata.base[${i}] must be a plain object`);
      }
      if ('_reserved_' in entry) {
        throw new InvalidArgumentError(
          `metadata.base[${i}]._reserved_ is managed by the library; client code must not write it`,
        );
      }
    }
  }
}

/**
 * Assert that `values` is an array of sizes: whole numbers from 0 to
 * `Number.MAX_SAFE_INTEGER`.  A `bigint` is not one: the descriptor type
 * allows `number` only.
 */
function assertDimensions(values: unknown, field: string): void {
  if (!Array.isArray(values)) {
    throw new InvalidArgumentError(`${field} must be an array`);
  }
  // `entries()` also visits the holes of a sparse array.
  for (const [i, value] of (values as unknown[]).entries()) {
    if (Number.isSafeInteger(value) && (value as number) >= 0) continue;
    throw new InvalidArgumentError(
      `${field}[${i}] must be a non-negative safe integer, got ${shownValue(value)}`,
    );
  }
}

/** `value` as error messages give it, which tells `2n` and `"2"` from `2`. */
function shownValue(value: unknown): string {
  if (typeof value === 'bigint') return `${value}n`;
  return typeof value === 'string' ? JSON.stringify(value) : String(value);
}

/**
 * Assert that `desc` looks like a valid `DataObjectDescriptor`.  When
 * `index` is supplied, error messages prefix the field paths with
 * `objects[i].descriptor.` for extra context — matching the way the
 * call-site loops over object arrays.
 */
export function assertValidDescriptor(
  desc: DataObjectDescriptor,
  index?: number,
): void {
  const prefix = index === undefined ? 'descriptor' : `objects[${index}].descriptor`;
  if (desc === null || typeof desc !== 'object') {
    throw new InvalidArgumentError(`${prefix} must be a plain object`);
  }
  if (typeof desc.type !== 'string') {
    throw new InvalidArgumentError(`${prefix}.type must be a string`);
  }
  assertDimensions(desc.shape, `${prefix}.shape`);
  assertDimensions(desc.strides, `${prefix}.strides`);
  // The core compares `ndim` in the 32 bits of the WASM `usize`, so it would
  // take a larger one too.  A missing `ndim` is left to the core, which asks
  // for it.
  const rank = desc.shape.length;
  if (desc.ndim !== undefined && desc.ndim !== rank) {
    throw new InvalidArgumentError(
      `${prefix}.ndim must be ${rank}, the length of shape, got ${shownValue(desc.ndim)}`,
    );
  }
  if (!SUPPORTED_DTYPES.has(desc.dtype)) {
    throw new InvalidArgumentError(
      `${prefix}.dtype=${String(desc.dtype)} is not a recognised dtype`,
    );
  }
  if (desc.byte_order !== 'big' && desc.byte_order !== 'little') {
    throw new InvalidArgumentError(`${prefix}.byte_order must be "big" or "little"`);
  }
}

/**
 * Normalise any `ArrayBufferView` into a `Uint8Array` covering exactly
 * the bytes the view refers to.  The WASM encode entry points accept
 * any TypedArray and read `byteOffset` + `byteLength`, but a
 * `DataView` is not a TypedArray on the JS side — so we wrap it into
 * a `Uint8Array` pointing at the same `ArrayBuffer` range.
 */
export function toUint8View(view: ArrayBufferView): Uint8Array {
  if (view instanceof Uint8Array) return view;
  return new Uint8Array(view.buffer, view.byteOffset, view.byteLength);
}

/**
 * The typed arrays a dtype takes besides the views of bytes: those holding its
 * values, the parts of a complex dtype, or the bits of a half-precision one.
 * `advice` says the same in the error that refuses another.
 */
const DTYPE_ARRAYS: Record<Dtype, { names: readonly string[]; advice: string }> = {
  float16: {
    names: ['Float16Array', 'Uint16Array'],
    advice: 'a Float16Array, or a Uint16Array of its bits',
  },
  bfloat16: { names: ['Uint16Array'], advice: 'a Uint16Array of its bits' },
  float32: { names: ['Float32Array'], advice: 'a Float32Array' },
  float64: { names: ['Float64Array'], advice: 'a Float64Array' },
  complex64: { names: ['Float32Array'], advice: 'a Float32Array of its parts' },
  complex128: { names: ['Float64Array'], advice: 'a Float64Array of its parts' },
  int8: { names: [], advice: 'an Int8Array' },
  int16: { names: ['Int16Array'], advice: 'an Int16Array' },
  int32: { names: ['Int32Array'], advice: 'an Int32Array' },
  int64: { names: ['BigInt64Array'], advice: 'a BigInt64Array' },
  uint8: { names: [], advice: 'a Uint8Array' },
  uint16: { names: ['Uint16Array'], advice: 'a Uint16Array' },
  uint32: { names: ['Uint32Array'], advice: 'a Uint32Array' },
  uint64: { names: ['BigUint64Array'], advice: 'a BigUint64Array' },
  bitmask: { names: [], advice: 'a Uint8Array of the packed bits' },
};

/**
 * Called on a view, gives the name of its typed array type (also for a
 * subclass, or an array of another realm), and `undefined` for a `DataView`.
 * A view's own properties, such as `BYTES_PER_ELEMENT`, may say otherwise.
 */
const typedArrayNameOf = Object.getOwnPropertyDescriptor(
  Object.getPrototypeOf(Uint8Array.prototype) as object,
  Symbol.toStringTag,
)!.get!;

/** The typed arrays of one-byte elements, whose bytes any dtype takes. */
const BYTE_ARRAYS: ReadonlySet<string> = new Set([
  'Uint8Array',
  'Int8Array',
  'Uint8ClampedArray',
]);

/**
 * The payload of one object handed to the encoder: the bytes of `data`, those
 * of a typed array of wider elements put in the byte order that `descriptor`
 * declares, which is the order the encoder reads them in.  Such an array must
 * fit the dtype, see {@link DTYPE_ARRAYS}: nothing is converted, and no values
 * are read as another type.  The bytes of a `Uint8Array`, `Int8Array`,
 * `Uint8ClampedArray` or `DataView` are raw: they are taken as they are under
 * any dtype.
 */
export function toPayloadView(
  data: ArrayBufferView,
  descriptor: DataObjectDescriptor,
): Uint8Array {
  const bytes = toUint8View(data);
  const name = typedArrayNameOf.call(data) as string | undefined;
  if (name === undefined || BYTE_ARRAYS.has(name)) return bytes;
  const { dtype } = descriptor;
  const { names, advice } = DTYPE_ARRAYS[dtype];
  if (!names.includes(name)) {
    throw new InvalidArgumentError(
      `${name} does not fit dtype '${dtype}': convert the array or correct the ` +
        `descriptor's dtype. '${dtype}' takes ${advice}; a Uint8Array, Int8Array ` +
        `or DataView is taken as raw bytes`,
    );
  }
  if ((descriptor.byte_order === 'little') === HOST_LITTLE_ENDIAN) return bytes;
  // The elements of an array that the dtype takes are as wide as its own, for a
  // complex dtype as one part.
  const width = DTYPE_BYTE_WIDTH[dtype] / (dtype.startsWith('complex') ? 2 : 1);
  const swapped = bytes.slice();
  for (let start = 0; start < swapped.length; start += width) {
    swapped.subarray(start, start + width).reverse();
  }
  return swapped;
}
