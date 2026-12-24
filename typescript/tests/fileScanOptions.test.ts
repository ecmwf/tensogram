// (C) Copyright 2026- ECMWF and individual contributors.
//
// This software is licensed under the terms of the Apache Licence Version 2.0
// which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
// In applying this licence, ECMWF does not waive the privileges and immunities
// granted to it by virtue of its status as an intergovernmental organisation nor
// does it submit to any jurisdiction.

/** Scan options of the file factories, and the paths `open` / `create` accept. */

import { existsSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import {
  encode,
  InvalidArgumentError,
  scanWithOptions,
  TensogramFile,
} from '../src/index.js';
import type { ScanOptions } from '../src/index.js';
import { defaultMeta, initOnce, makeDescriptor } from './helpers.js';

initOnce();

let directory: string;
beforeAll(() => {
  directory = mkdtempSync(join(tmpdir(), 'tensogram-ts-scan-'));
});
afterAll(() => {
  rmSync(directory, { recursive: true, force: true });
});

function message(): Uint8Array {
  return encode(defaultMeta(), [
    { descriptor: makeDescriptor([2], 'float32'), data: new Float32Array([1, 2]) },
  ]);
}

/**
 * Two messages, the second with a wrong `total_length` in its preamble.  Only
 * the walker that reads postambles from the end can still locate it.
 */
function damagedSecondMessage(): Uint8Array {
  const one = message();
  const out = new Uint8Array(2 * one.length);
  out.set(one, 0);
  out.set(one, one.length);
  new DataView(out.buffer).setBigUint64(one.length + 16, BigInt(one.length + 8));
  return out;
}

/**
 * {@link damagedSecondMessage} behind one more intact message.  Appending to it
 * tells the walkers apart: the message is added after the damaged one, and the
 * backward walker takes its second step only after the forward walker took its
 * second one.
 */
function damagedBeforeAppend(): Uint8Array {
  return new Uint8Array([...message(), ...damagedSecondMessage()]);
}

/** Append to a file holding {@link damagedBeforeAppend} and count its messages. */
async function countAfterAppend(file: TensogramFile): Promise<number> {
  await file.append(defaultMeta(), []);
  return file.messageCount;
}

const FORWARD_ONLY: Array<[string, ScanOptions]> = [
  ['bidirectional: false', { bidirectional: false }],
  ['a small maxMessageSize', { maxMessageSize: 32 }],
];

const INVALID_SIZES = [-1, 1.5, Number.NaN, Number.POSITIVE_INFINITY, 2 ** 53];

describe('scan options of the file factories', () => {
  it('locates the damaged message with the default options', async () => {
    const path = join(directory, 'default.tgm');
    writeFileSync(path, damagedSecondMessage());
    expect((await TensogramFile.open(path)).messageCount).toBe(2);
    expect(TensogramFile.fromBytes(damagedSecondMessage()).messageCount).toBe(2);
  });

  it.each(FORWARD_ONLY)('open and fromBytes apply %s', async (_name, options) => {
    const path = join(directory, 'options.tgm');
    writeFileSync(path, damagedSecondMessage());
    expect((await TensogramFile.open(path, options)).messageCount).toBe(1);
    expect(TensogramFile.fromBytes(damagedSecondMessage(), options).messageCount).toBe(1);
  });

  it('keeps the options for the scan that follows an append', async () => {
    const path = join(directory, 'append.tgm');
    writeFileSync(path, damagedBeforeAppend());
    expect(await countAfterAppend(await TensogramFile.open(path))).toBe(4);

    writeFileSync(path, damagedBeforeAppend());
    const file = await TensogramFile.open(path, { bidirectional: false });
    // Forward only: the damaged message stays hidden, the new one is found.
    expect(await countAfterAppend(file)).toBe(3);
  });

  it('takes the options given to create, not later changes to them', async () => {
    const path = join(directory, 'changed.tgm');
    const options = { bidirectional: false };
    const pending = TensogramFile.create(path, options);
    options.bidirectional = true;
    const file = await pending;

    writeFileSync(path, damagedBeforeAppend());
    expect(await countAfterAppend(file)).toBe(3);
  });

  it.each(INVALID_SIZES)('refuses maxMessageSize %s everywhere', async (maxMessageSize) => {
    const path = join(directory, 'invalid.tgm');
    writeFileSync(path, message());
    expect(() => scanWithOptions(message(), { maxMessageSize })).toThrow(InvalidArgumentError);
    expect(() => TensogramFile.fromBytes(message(), { maxMessageSize })).toThrow(
      InvalidArgumentError,
    );
    await expect(TensogramFile.open(path, { maxMessageSize })).rejects.toThrow(
      InvalidArgumentError,
    );
    const untouched = join(directory, 'never-created.tgm');
    await expect(TensogramFile.create(untouched, { maxMessageSize })).rejects.toThrow(
      InvalidArgumentError,
    );
    expect(existsSync(untouched)).toBe(false);
  });

  it('accepts the largest safe integer', () => {
    const options = { maxMessageSize: Number.MAX_SAFE_INTEGER };
    expect(scanWithOptions(message(), options)).toHaveLength(1);
  });
});

describe('URL paths', () => {
  const NOT_FILE_URLS = [
    'https://example.invalid/a.tgm',
    'http://example.invalid/a.tgm',
    'data:,abc',
  ];

  it.each(NOT_FILE_URLS)('open and create refuse %s', async (href) => {
    await expect(TensogramFile.open(new URL(href))).rejects.toThrow(InvalidArgumentError);
    await expect(TensogramFile.create(new URL(href))).rejects.toThrow(InvalidArgumentError);
  });

  it('open and create accept a file: URL', async () => {
    const url = pathToFileURL(join(directory, 'nested', 'url.tgm'));
    const created = await TensogramFile.create(url);
    await created.append(defaultMeta(), []);
    expect((await TensogramFile.open(url)).messageCount).toBe(1);
  });
});
