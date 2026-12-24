// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.

/**
 * The lazy remote reader on damaged and unusual messages.  They are built
 * frame by frame, because the encoders do not write them.
 */

import { describe, expect, it } from 'vitest';
import {
  decodeMetadata,
  encode,
  FramingError,
  MetadataError,
  TensogramFile,
} from '../src/index.js';
import { indexedFrameRange, type MessageLayout } from '../src/internal/layout.js';
import { defaultMeta, initOnce, makeDescriptor, rangeFetch } from './helpers.js';

// ── Message builder (see plans/WIRE_FORMAT.md) ─────────────────────────────

const PREAMBLE = 24;
const POSTAMBLE = 24;
const FRAME_HEADER = 16;

const FRAME = { headerMetadata: 1, headerIndex: 2, footerIndex: 6, footerMetadata: 7, data: 9 };
const FLAG = { headerMetadata: 1, footerMetadata: 2, headerIndex: 4, footerIndex: 8 };

interface Index {
  offsets: bigint[];
  lengths: bigint[];
}

interface Spec {
  headerMetadata?: object;
  footerMetadata?: object;
  /** Where the index frames go. */
  index: ReadonlyArray<'header' | 'footer'>;
  /** Damage the index, which starts out describing the message. */
  editIndex?: (index: Index) => void;
  /** Data-object frames instead of the two of {@link dataFrames}. */
  frames?: DataFrame[];
}

/** A data-object frame: its bytes with padding, and its `total_length`. */
interface DataFrame {
  bytes: Uint8Array;
  length: number;
}

function cborHead(major: number, n: number): number[] {
  if (n < 24) return [(major << 5) | n];
  if (n < 256) return [(major << 5) | 24, n];
  return [(major << 5) | 25, n >> 8, n & 0xff];
}

/** Every integer takes 8 bytes, so a frame's size does not depend on them. */
function cbor(value: unknown): number[] {
  if (typeof value === 'number' || typeof value === 'bigint') {
    const bytes = new Uint8Array(8);
    new DataView(bytes.buffer).setBigUint64(0, BigInt(value));
    return [0x1b, ...bytes];
  }
  if (typeof value === 'string') {
    const bytes = new TextEncoder().encode(value);
    return [...cborHead(3, bytes.length), ...bytes];
  }
  if (Array.isArray(value)) return [...cborHead(4, value.length), ...value.flatMap(cbor)];
  const entries = Object.entries(value as object);
  return [...cborHead(5, entries.length), ...entries.flatMap(([k, v]) => [...cbor(k), ...cbor(v)])];
}

const padded = (length: number): number => Math.ceil(length / 8) * 8;

function frame(type: number, body: number[]): Uint8Array {
  const length = FRAME_HEADER + body.length + 12;
  const out = new Uint8Array(padded(length));
  const view = new DataView(out.buffer);
  out.set(new TextEncoder().encode('FR'), 0);
  view.setUint16(2, type);
  view.setUint16(4, 1);
  view.setBigUint64(8, BigInt(length));
  out.set(body, FRAME_HEADER);
  out.set(new TextEncoder().encode('ENDF'), length - 4);
  return out;
}

/** The data-object frames of a message holding `[1, 2]` and `[3, 4]`. */
function dataFrames(): { template: Uint8Array; frames: DataFrame[] } {
  const template = encode(
    defaultMeta(),
    [
      { descriptor: makeDescriptor([2], 'float32'), data: new Float32Array([1, 2]) },
      { descriptor: makeDescriptor([2], 'float32'), data: new Float32Array([3, 4]) },
    ],
    { hash: false },
  );
  const view = new DataView(template.buffer, template.byteOffset);
  const frames: DataFrame[] = [];
  let pos = PREAMBLE;
  while (pos + FRAME_HEADER <= template.length - POSTAMBLE) {
    const length = Number(view.getBigUint64(pos + 8));
    if (view.getUint16(pos + 2) === FRAME.data) {
      frames.push({ bytes: template.slice(pos, pos + padded(length)), length });
    }
    pos += padded(length);
  }
  return { template, frames };
}

function build(spec: Spec): Uint8Array {
  const { template, frames } = dataFrames();
  const data = spec.frames ?? frames;
  const header: Uint8Array[] = [];
  const footer: Uint8Array[] = [];
  let flags = 0;
  if (spec.headerMetadata) {
    flags |= FLAG.headerMetadata;
    header.push(frame(FRAME.headerMetadata, cbor(spec.headerMetadata)));
  }
  if (spec.footerMetadata) {
    flags |= FLAG.footerMetadata;
    footer.push(frame(FRAME.footerMetadata, cbor(spec.footerMetadata)));
  }

  const index: Index = {
    offsets: data.map(() => 0n),
    lengths: data.map((f) => BigInt(f.length)),
  };
  const indexFrame = (type: number) => frame(type, cbor(index));
  let offset = PREAMBLE + header.reduce((n, f) => n + f.length, 0);
  if (spec.index.includes('header')) offset += indexFrame(FRAME.headerIndex).length;
  data.forEach((f, i) => {
    index.offsets[i] = BigInt(offset);
    offset += f.bytes.length;
  });
  spec.editIndex?.(index);
  if (spec.index.includes('header')) {
    flags |= FLAG.headerIndex;
    header.push(indexFrame(FRAME.headerIndex));
  }
  if (spec.index.includes('footer')) {
    flags |= FLAG.footerIndex;
    footer.push(indexFrame(FRAME.footerIndex));
  }

  const parts = [template.slice(0, PREAMBLE), ...header, ...data.map((f) => f.bytes), ...footer];
  const firstFooter = parts.slice(0, parts.length - footer.length).reduce((n, p) => n + p.length, 0);
  parts.push(template.slice(template.length - POSTAMBLE));
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let pos = 0;
  for (const part of parts) {
    out.set(part, pos);
    pos += part.length;
  }
  const view = new DataView(out.buffer);
  view.setUint16(10, flags);
  view.setBigUint64(16, BigInt(out.length));
  view.setBigUint64(out.length - POSTAMBLE, BigInt(firstFooter));
  view.setBigUint64(out.length - POSTAMBLE + 8, BigInt(out.length));
  return out;
}

/** A message with its metadata and index in one place. */
function indexedIn(
  where: 'header' | 'footer',
  metadata: object,
  editIndex?: Spec['editIndex'],
): Uint8Array {
  const key = where === 'header' ? 'headerMetadata' : 'footerMetadata';
  return build({ [key]: metadata, index: [where], editIndex });
}

// ── Helpers ────────────────────────────────────────────────────────────────

async function open(body: Uint8Array): Promise<{ file: TensogramFile; ranges: string[] }> {
  const { fetch, ranges } = rangeFetch(body);
  const file = await TensogramFile.fromUrl('https://example.invalid/damaged.tgm', { fetch });
  return { file, ranges };
}

function concat(...parts: Uint8Array[]): Uint8Array {
  return new Uint8Array(parts.flatMap((p) => [...p]));
}

const names = { base: [{ name: 'first' }, { name: 'second' }] };

initOnce();

describe.each(['header', 'footer'] as const)('a %s-indexed message', (where) => {
  it('is read with one request for its layout', async () => {
    const bytes = indexedIn(where, names);
    const { file, ranges } = await open(bytes);
    const opened = ranges.length;
    expect((await file.messageMetadata(0)).base).toStrictEqual(names.base);
    expect(ranges.length - opened).toBe(1);

    const object = await file.messageObject(0, 1);
    expect(Array.from(object.objects[0].data() as Float32Array)).toEqual([3, 4]);
    object.close();
    expect(ranges.length - opened).toBe(2);
    file.close();
  });

  const hostile: Array<[string, (index: Index) => void]> = [
    ['starts at the message start', (i) => (i.offsets[1] = 0n)],
    ['starts inside the preamble', (i) => (i.offsets[1] = 23n)],
    ['starts past the message', (i) => (i.offsets[1] = 100_000n)],
    ['runs past the message', (i) => (i.lengths[1] = 100_000n)],
    [
      'runs one byte into the postamble',
      (i) => {
        const bodyEnd = BigInt(indexedIn(where, names).length - POSTAMBLE);
        i.lengths[1] = bodyEnd - i.offsets[1] + 1n;
      },
    ],
    ['is empty', (i) => (i.lengths[1] = 0n)],
    ['is shorter than a data frame', (i) => (i.lengths[1] = 35n)],
    [
      'ends beyond the safe integer range',
      (i) => {
        i.offsets[1] = BigInt(Number.MAX_SAFE_INTEGER);
        i.lengths[1] = BigInt(Number.MAX_SAFE_INTEGER);
      },
    ],
  ];

  it.each(hostile)('requests nothing for a frame that %s', async (_case, edit) => {
    const { file, ranges } = await open(indexedIn(where, names, edit));
    await file.messageMetadata(0);
    const before = ranges.length;
    await expect(file.messageObject(0, 1)).rejects.toThrow(FramingError);
    await expect(file.messageObjectRange(0, 1, [[0, 1]])).rejects.toThrow(FramingError);
    // Every frame is checked before the first descriptor is fetched.
    await expect(file.messageDescriptors(0)).rejects.toThrow(FramingError);
    expect(ranges.length).toBe(before);
    file.close();
  });

  it('rejects an index value that is not a safe integer', async () => {
    const bytes = indexedIn(where, names, (i) => (i.offsets[1] = 2n ** 64n - 1n));
    const { file, ranges } = await open(bytes);
    const opened = ranges.length;
    await expect(file.messageObject(0, 1)).rejects.toThrow(FramingError);
    // Only the layout was read.
    expect(ranges.length - opened).toBe(1);
    file.close();
  });

  it.each([
    ['no base', {}, [{}, {}]],
    ['too few base entries', { base: [{ name: 'first' }] }, [{ name: 'first' }, {}]],
  ])('gives every object a base entry when it has %s', async (_case, metadata, base) => {
    const bytes = indexedIn(where, metadata);
    expect(decodeMetadata(bytes).base).toStrictEqual(base);

    const { file, ranges } = await open(bytes);
    const opened = ranges.length;
    expect((await file.messageMetadata(0)).base).toStrictEqual(base);
    expect(ranges.length - opened).toBe(1);
    const object = await file.messageObject(0, 1);
    expect(object.metadata.base).toStrictEqual(base);
    object.close();
    expect((await file.messageDescriptors(0)).metadata.base).toStrictEqual(base);
    file.close();
  });

  const tooMany = { base: [{}, {}, {}] };
  const tooManyMessage = 'metadata base has 3 entries but message contains 2 objects';

  it('rejects more base entries than objects', async () => {
    const bytes = indexedIn(where, tooMany);
    expect(() => decodeMetadata(bytes)).toThrow(tooManyMessage);

    const { file } = await open(bytes);
    for (const read of [
      () => file.messageMetadata(0),
      () => file.messageObject(0, 0),
      () => file.messageDescriptors(0),
    ]) {
      await expect(read()).rejects.toThrow(MetadataError);
      await expect(read()).rejects.toThrow(tooManyMessage);
    }
    file.close();
  });

});

describe('the bounds of an indexed frame', () => {
  const layout = { offset: 1000, length: 200 } as MessageLayout;
  const range = (offset: number, length: number) =>
    indexedFrameRange(layout, { offsets: [offset], lengths: [length] }, 0);

  it('are the preamble and the postamble of the message', () => {
    expect(range(24, 152)).toStrictEqual({ start: 1024, end: 1176 });
    expect(range(140, 36)).toStrictEqual({ start: 1140, end: 1176 });
    expect(() => range(23, 36)).toThrow(FramingError);
    expect(() => range(24, 153)).toThrow(FramingError);
    expect(() => range(141, 36)).toThrow(FramingError);
    expect(() => range(24, 35)).toThrow(FramingError);
  });
});

/**
 * The bidirectional scan of `open` reads the footer of the last of three
 * messages ahead of its first use.
 */
describe('a footer read while opening the file', () => {
  const lastOfThree = (metadata: object) =>
    concat(
      indexedIn('footer', names),
      indexedIn('footer', names),
      indexedIn('footer', metadata),
    );

  it('gives every object a base entry', async () => {
    const { file, ranges } = await open(lastOfThree({ base: [{ name: 'first' }] }));
    const opened = ranges.length;
    expect((await file.messageMetadata(2)).base).toStrictEqual([{ name: 'first' }, {}]);
    expect(ranges.length).toBe(opened);
    file.close();
  });

  it('is not used when it has more base entries than objects', async () => {
    const { file } = await open(lastOfThree({ base: [{}, {}, {}] }));
    await expect(file.messageMetadata(2)).rejects.toThrow(MetadataError);
    expect((await file.messageMetadata(1)).base).toStrictEqual(names.base);
    file.close();
  });
});

/**
 * `messageDescriptors` reads the descriptor of a large frame by prefixes when
 * it comes before the payload.  A longer prefix only helps when the CBOR was
 * cut off.
 */
describe('a descriptor stored before the payload', () => {
  const KIB = 1024;

  const descriptor = {
    type: 'ntensor',
    ndim: 1,
    shape: [4],
    strides: [1],
    dtype: 'float32',
    byte_order: 'little',
    encoding: 'none',
    filter: 'none',
    compression: 'none',
  };
  /** A parameter that takes a descriptor past the first 8 KiB prefix. */
  const note = 'x'.repeat(20_000);
  const unsafe = { ...descriptor, ndim: 2, shape: [2n ** 60n, 0], strides: [0, 1] };
  const unsafeMessage = `descriptor field 'shape[0]' is ${2n ** 60n},`;

  /**
   * Run `messageDescriptors` on a message with one data frame, holding `cbor`
   * and then `payload` zero bytes.  Returns the outcome and the requests made
   * for the frame, as `[start, end)` within its CBOR region.
   */
  async function read(cbor: number[], payload: number) {
    const length = FRAME_HEADER + cbor.length + payload + 20;
    const bytes = new Uint8Array(padded(length));
    const view = new DataView(bytes.buffer);
    bytes.set(new TextEncoder().encode('FR'), 0);
    view.setUint16(2, FRAME.data);
    view.setUint16(4, 1);
    view.setBigUint64(8, BigInt(length));
    bytes.set(cbor, FRAME_HEADER);
    view.setBigUint64(length - 20, BigInt(FRAME_HEADER));
    bytes.set(new TextEncoder().encode('ENDF'), length - 4);

    const message = build({
      headerMetadata: {},
      index: ['header'],
      frames: [{ bytes, length }],
    });
    const { file, ranges } = await open(message);
    await file.messageMetadata(0);
    const before = ranges.length;
    const [outcome] = await Promise.allSettled([file.messageDescriptors(0)]);
    file.close();

    const cborStart = message.length - POSTAMBLE - bytes.length + FRAME_HEADER;
    const requests = ranges.slice(before).map((range) => {
      const [, start, end] = /^bytes=(\d+)-(\d+)$/.exec(range) ?? [];
      return [Number(start) - cborStart, Number(end) + 1 - cborStart];
    });
    // A large frame is read as its header, its footer and then the CBOR.
    const large = length > 64 * KIB;
    return {
      outcome,
      prefixes: large ? requests.slice(2) : requests,
      regionLength: cbor.length + payload,
    };
  }

  function expectRejected(outcome: PromiseSettledResult<unknown>, message: string): void {
    expect(outcome.status).toBe('rejected');
    const { reason } = outcome as PromiseRejectedResult;
    expect(reason).toBeInstanceOf(MetadataError);
    expect((reason as Error).message).toContain(message);
  }

  it('is read with one prefix when it fits', async () => {
    const { outcome, prefixes } = await read(cbor(descriptor), 100_000);
    expect(outcome.status).toBe('fulfilled');
    expect(prefixes).toStrictEqual([[0, 8 * KIB]]);
  });

  it('is read with growing prefixes when it is longer than the first', async () => {
    const { outcome, prefixes } = await read(cbor({ ...descriptor, note }), 100_000);
    expect(outcome.status).toBe('fulfilled');
    const { value } = outcome as PromiseFulfilledResult<{ descriptors: object[] }>;
    expect(value.descriptors[0]).toMatchObject({ shape: [4], note });
    expect(prefixes).toStrictEqual([
      [0, 8 * KIB],
      [0, 16 * KIB],
      [0, 32 * KIB],
    ]);
  });

  it.each([
    ['has a dimension beyond the safe range', cbor(unsafe), unsafeMessage],
    ['is not well-formed CBOR', [0xa1, 0x1c], 'failed to parse descriptor CBOR'],
    ['is not a descriptor', cbor({ type: 'ntensor' }), 'missing field'],
  ])('is rejected after the first prefix when it %s', async (_case, bytes, message) => {
    const { outcome, prefixes } = await read(bytes, 100_000);
    expectRejected(outcome, message);
    expect(prefixes).toStrictEqual([[0, 8 * KIB]]);
  });

  it('is never read past the end of its region', async () => {
    // A map of one entry whose text declares 100 000 bytes, more than follow.
    const cut = [0xa1, 0x61, 0x78, 0x7a, 0x00, 0x01, 0x86, 0xa0];
    const { outcome, prefixes, regionLength } = await read(cut, 70_000);
    expectRejected(outcome, 'failed to parse descriptor CBOR');
    expect(prefixes).toStrictEqual([
      [0, 8 * KIB],
      [0, 16 * KIB],
      [0, 32 * KIB],
      [0, 64 * KIB],
      [0, regionLength],
    ]);
  });

  it('keeps its own error in a small frame read whole', async () => {
    const { outcome, prefixes } = await read(cbor({ ...unsafe, note }), 0);
    expectRejected(outcome, unsafeMessage);
    expect(prefixes).toHaveLength(1);
  });
});

/** The specification allows only one metadata frame; no encoder writes two. */
describe('a header-indexed message that also has a footer metadata frame', () => {
  it.each([
    ['', ['header']],
    [' and a footer index', ['header', 'footer']],
  ] as const)('is read from the header%s with one request', async (_case, index) => {
    const header = { base: [{ name: 'header' }, { name: 'header' }] };
    const footer = { base: [{ name: 'footer' }, { name: 'footer' }] };
    const bytes = build({ headerMetadata: header, footerMetadata: footer, index });

    const { file, ranges } = await open(bytes);
    const opened = ranges.length;
    expect((await file.messageMetadata(0)).base).toStrictEqual(header.base);
    expect(ranges.length - opened).toBe(1);
    file.close();
  });
});
