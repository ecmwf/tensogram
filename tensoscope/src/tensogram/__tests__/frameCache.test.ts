import { describe, expect, it, vi } from 'vitest';
import { FrameCache, type CachedFrame, type FrameRef } from '../frameCache';

const frameOf = (value: number): CachedFrame => ({
  data: new Float32Array([value]),
  coordinates: null,
  stats: { min: value, max: value, mean: value, std: 0 },
  shape: [1],
});

const atLevel = (idx: number) => (msgIdx: number): FrameRef => ({ msgIdx, objIdx: 0, dim: null, idx });
const settle = () => new Promise<void>((resolve) => setTimeout(resolve, 0));

describe('FrameCache', () => {
  it('prefetches a frame again for another level', async () => {
    const cache = new FrameCache(false);
    const decode = vi.fn(async (ref: FrameRef) => frameOf(ref.idx));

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
});
