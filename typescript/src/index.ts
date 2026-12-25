// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

/**
 * `@ecmwf.int/tensogram` — TypeScript bindings for Tensogram, ECMWF's binary
 * message format for N-dimensional scientific tensors.
 *
 * Wraps `rust/tensogram-wasm` (built via `wasm-pack`) with a typed API:
 *
 * - {@link init} — one-time WASM initialisation
 * - {@link encode} — encode a `GlobalMetadata` + objects into wire bytes
 * - {@link decode}, {@link decodeMetadata}, {@link decodeObject}, {@link scan},
 *   {@link scanWithOptions} — whole-buffer decoding with dtype-aware payload views
 * - {@link decodeWithMasks} — advanced decode returning raw NaN / Inf masks
 *   alongside the `0.0`-substituted payloads
 * - {@link frames}, {@link messageHeader} — structural introspection of ONE
 *   message: its frame chain and its typed envelope, without decoding
 * - {@link objects}, {@link objectsMetadata} — lazy per-object iterators over
 *   one message (decode on demand / descriptors without payload decode)
 * - {@link dataObjectInlineHashes} — read per-object inline integrity digests
 * - {@link decodeStream} — progressive decode over a `ReadableStream<Uint8Array>`
 * - {@link TensogramFile} — random-access file / URL / in-memory reader
 * - {@link getMetaKey}, {@link hasMetaKey}, {@link getMetaKeyAt},
 *   {@link hasMetaKeyAt}, typed getters ({@link getMetaString},
 *   {@link getMetaInt}, {@link getMetaFloat}, {@link getMetaBool} and their
 *   `*At` per-object variants), {@link computeCommon},
 *   {@link cborValuesEqual} — metadata helpers
 * - {@link typedArrayFor}, {@link payloadByteSize}, {@link shapeElementCount},
 *   {@link DTYPE_BYTE_WIDTH}, {@link SUPPORTED_DTYPES}, {@link isDtype} —
 *   dtype introspection and dispatch
 * - {@link TensogramError} and subclasses — typed error hierarchy
 *
 * See `docs/src/guide/typescript-api.md` for the user guide.
 */

export { init } from './init.js';
export type { InitOptions } from './init.js';

/**
 * Wire-format version emitted and required by this library.
 *
 * The value lives in the tensogram **preamble** (see
 * `plans/WIRE_FORMAT.md` §3) — it is never written to the CBOR
 * metadata frame.  Decoders reject any other preamble version.
 */
export const WIRE_VERSION = 3;

/**
 * Bit of {@link Frame.flags} of a data object frame: the `szip_block_offsets`
 * of its descriptor are exactly where the reference sample intervals of the
 * stream start.  Partial reads of an object without it find the positions in
 * the stream instead (`plans/WIRE_FORMAT.md` §6.5.7).
 */
export const FRAME_FLAG_SZIP_OFFSETS_EXACT = 1 << 2;

export { encode } from './encode.js';
export { decode, decodeMetadata, decodeObject, scan, scanWithOptions } from './decode.js';
export { decodeWithMasks } from './decodeMasks.js';
export { frames, messageHeader } from './frameWalk.js';
export { objects, objectsMetadata } from './iter.js';
export { decodeStream } from './streaming.js';
export { TensogramFile } from './file.js';
export {
  getMetaKey,
  hasMetaKey,
  getMetaKeyAt,
  hasMetaKeyAt,
  getMetaString,
  getMetaInt,
  getMetaFloat,
  getMetaBool,
  getMetaStringAt,
  getMetaIntAt,
  getMetaFloatAt,
  getMetaBoolAt,
  computeCommon,
  cborValuesEqual,
} from './metadata.js';
export { DTYPE_BYTE_WIDTH, payloadByteSize, shapeElementCount, typedArrayFor, isDtype, SUPPORTED_DTYPES } from './dtype.js';

// ── Optional auth helpers ─────────────────────────────────────────────────
export { signAwsV4Request } from './auth/signAwsV4.js';
export type { SigV4Credentials, SigV4Input, SigV4Result } from './auth/signAwsV4.js';
export { createAwsSigV4Fetch } from './auth/awsSigV4Fetch.js';
export type { AwsSigV4FetchOptions } from './auth/awsSigV4Fetch.js';

// ── Scope C.1 — API parity ────────────────────────────────────────────────
export { decodeRange } from './range.js';
export { computeHash, dataObjectInlineHashes } from './hash.js';
export type { HashAlgorithm } from './hash.js';
export { simplePackingComputeParams } from './simplePacking.js';
export { validate, validateBuffer, validateFile } from './validate.js';
export { encodePreEncoded } from './encodePreEncoded.js';
export { StreamingEncoder } from './streamingEncoder.js';
export { doctor } from './doctor.js';
export type {
  BuildInfo,
  BuildProfile,
  DoctorReport,
  FeatureKind,
  FeatureStatus,
  Linkage,
  SelfTestResult,
} from './doctor.js';

// ── Scope C.2 — first-class half-precision / complex dtypes ───────────────
//
// Raw bit-twiddling helpers (`halfBitsToFloat`, `floatToHalfBits`,
// `bfloat16BitsToFloat`, `floatToBfloat16Bits`) and the internal
// `isComplexDtype` guard are deliberately NOT re-exported here — they
// are implementation details of the view classes.  Callers that need
// bits should reach them through a view's `.bits` accessor; callers
// that need to route on dtype should pattern-match on the descriptor's
// `dtype` string directly.
export {
  Float16Polyfill,
  float16FromBytes,
  getFloat16ArrayCtor,
  hasNativeFloat16Array,
} from './float16.js';
export type { Float16ArrayLike, Float16Ctor } from './float16.js';

export { Bfloat16Array, bfloat16FromBytes } from './bfloat16.js';

export { ComplexArray, complexFromBytes } from './complex.js';
export type { ComplexDtype, ComplexPair, ComplexStorage } from './complex.js';

export {
  TensogramError,
  FramingError,
  MetadataError,
  EncodingError,
  CompressionError,
  ObjectError,
  IoError,
  RemoteError,
  IntegrityError,
  HashMismatchError,
  MissingHashError,
  InvalidArgumentError,
  StreamingLimitError,
} from './errors.js';

export type {
  AggregateHashPolicy,
  AppendOptions,
  BaseEntry,
  ByteOrder,
  CborValue,
  Compression,
  CompressionBackend,
  DataObjectDescriptor,
  DecodedFrame,
  DecodedMaskSet,
  DecodedMaskedMessage,
  DecodedMaskedObject,
  DecodedMessage,
  DecodedObject,
  DecodeOptions,
  DecodeRangeOptions,
  DecodeRangeResult,
  DecodeStreamOptions,
  Dtype,
  EncodeInput,
  EncodeOptions,
  EncodePreEncodedOptions,
  Encoding,
  FileIssue,
  FileSource,
  FileValidationReport,
  Filter,
  Frame,
  FrameTypeName,
  FromUrlOptions,
  GlobalMetadata,
  HashDescriptor,
  IssueCode,
  IssueSeverity,
  MaskMethod,
  MessageHeader,
  MessagePosition,
  OpenFileOptions,
  PreEncodedInput,
  RangePair,
  ScanOptions,
  SimplePackingParams,
  StreamDecodeError,
  StreamingEncoderOptions,
  TypedArray,
  ValidateMode,
  ValidateOptions,
  ValidationIssue,
  ValidationLevel,
  ValidationReport,
} from './types.js';
