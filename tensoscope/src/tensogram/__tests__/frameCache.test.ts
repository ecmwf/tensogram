import { describe, expect, it, vi } from 'vitest';
import { FrameCache, type CachedFrame, type FrameRef } from '../frameCache';

const frameOf = (value: number): CachedFrame => ({
  data: new Float32Array([value]),
  coordinates: null,
  stats: { min: value, max: value, mean: value, std: 0 },
  shape: [1],
});

const atLevel = (level: number) => (msgIdx: number): FrameRef => ({ msgIdx, objIdx: 0, dim: null, level });
const frameAt = atLevel(0);
const settle = () => new Promise<void>((resolve) => setTimeout(resolve, 0));

describe('FrameCache', () => {
  it('prefetches a frame again for another level', async () => {
    const cache = new FrameCache(false);
    const decode = vi.fn(async (ref: FrameRef) => frameOf(ref.dim === null ? ref.level! : ref.idx));

    cache.prefetch([0, 1], 0, atLevel(0), decode);
    await settle();
    cache.prefetch([0, 1], 0, atLevel(2), decode);
    await settle();

    expect(decode).toHaveBeenCalledTimes(2);
    expect(cache.get(atLevel(2)(1))?.data[0]).toBe(2);
    expect(cache.get(atLevel(1)(1))).toBeUndefined();
  });

  it('keeps a failed prefetch to itself and tries again', async () => {
    const cache = new FrameCache(false);
    const decode = vi.fn(async (): Promise<CachedFrame> => { throw new Error('closed'); });

    cache.prefetch([0, 1], 0, atLevel(0), decode);
    await settle();
    cache.prefetch([0, 1], 0, atLevel(0), decode);
    await settle();

    expect(decode).toHaveBeenCalledTimes(2);
  });

  /** How many of the frames of messages 0 to `count - 1` are cached. */
  const heldOf = (cache: FrameCache, count: number) => (
    Array.from({ length: count }, (_, i) => cache.get(frameAt(i))).filter(Boolean).length
  );

  it('holds no more than its capacity, dropping the frames unused the longest', () => {
    const cache = new FrameCache(false);
    for (let i = 0; i < 10_000; i++) {
      cache.put(frameAt(i), frameOf(i));
      cache.get(frameAt(0));
    }

    expect(heldOf(cache, 10_000)).toBe(cache.capacity);
    expect(cache.get(frameAt(0))).toBeDefined();
    expect(cache.get(frameAt(9999))).toBeDefined();
    expect(cache.get(frameAt(1))).toBeUndefined();
  });

  it('never drops the frame on screen, for new frames or for a prefetch', async () => {
    const cache = new FrameCache(false);
    cache.put(frameAt(500), frameOf(500));
    cache.show(frameAt(500));
    for (let i = 0; i < 100; i++) cache.put(frameAt(i), frameOf(i));
    cache.prefetch([0, 1, 2], 0, frameAt, async () => frameOf(1));
    await settle();

    expect(cache.get(frameAt(500))).toBeDefined();
  });

  it('keeps to its capacity when prefetched frames arrive', async () => {
    const cache = new FrameCache(false);
    const arrive: Array<() => void> = [];
    const window = Array.from({ length: 9 }, (_, i) => 1000 + i);
    cache.prefetch(window, 0, frameAt, () => new Promise((resolve) => {
      arrive.push(() => resolve(frameOf(1)));
    }));
    for (let i = 0; i < cache.capacity; i++) cache.put(frameAt(i), frameOf(i));

    while (arrive.length > 0) {
      arrive.shift()!();
      await settle();
    }

    expect(heldOf(cache, 1100)).toBe(cache.capacity);
    expect(cache.get(frameAt(1008))).toBeDefined();
  });
});
