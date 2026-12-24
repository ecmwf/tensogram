import type { CoordinateData, FieldStats } from './index';

export interface CachedFrame {
  data: Float32Array;
  coordinates: CoordinateData | null;
  stats: FieldStats;
  shape: number[];
}

/** What a frame is decoded from, apart from the file: a cache is for one file. */
export interface FrameRef {
  msgIdx: number;
  objIdx: number;
  /** The dimension to slice; null: the level dimension, if the object has one. */
  dim: number | null;
  /** The index along that dimension. */
  idx: number;
}

type FrameKey = string;

function makeKey({ msgIdx, objIdx, dim, idx }: FrameRef): FrameKey {
  return `${msgIdx}:${objIdx}:${dim ?? 'level'}:${idx}`;
}

export class FrameCache {
  private readonly cache = new Map<FrameKey, CachedFrame>();
  private readonly inflight = new Set<FrameKey>();
  private readonly queue: Array<() => Promise<void>> = [];
  private active = 0;
  private generation = 0;

  readonly lookAhead: number;
  readonly maxConcurrent: number;
  private readonly keepBehind = 2;

  constructor(isRemote: boolean) {
    this.lookAhead = isRemote ? 3 : 8;
    this.maxConcurrent = isRemote ? 2 : 4;
  }

  get(ref: FrameRef): CachedFrame | undefined {
    return this.cache.get(makeKey(ref));
  }

  put(ref: FrameRef, frame: CachedFrame): void {
    this.cache.set(makeKey(ref), frame);
  }

  prefetch<F>(
    frames: ReadonlyArray<F>,
    currentIndex: number,
    refOf: (frame: F) => FrameRef,
    decode: (ref: FrameRef) => Promise<CachedFrame>,
  ): void {
    const gen = this.generation;
    const end = Math.min(frames.length - 1, currentIndex + this.lookAhead);
    for (let i = currentIndex + 1; i <= end; i++) {
      const ref = refOf(frames[i]);
      const k = makeKey(ref);
      if (this.cache.has(k) || this.inflight.has(k)) continue;
      this.inflight.add(k);
      this.queue.push(async () => {
        try {
          const result = await decode(ref);
          if (this.generation === gen) this.cache.set(k, result);
        } catch {
          // Not an error to report: the frame may never be shown, and selecting
          // it decodes it again and reports what goes wrong then.
        } finally {
          this.inflight.delete(k);
        }
      });
    }
    this.drain();
    this.evict(frames, currentIndex, refOf);
  }

  private drain(): void {
    while (this.active < this.maxConcurrent && this.queue.length > 0) {
      const task = this.queue.shift()!;
      this.active++;
      task().finally(() => {
        this.active--;
        this.drain();
      });
    }
  }

  private evict<F>(
    frames: ReadonlyArray<F>,
    currentIndex: number,
    refOf: (frame: F) => FrameRef,
  ): void {
    const keep = new Set<FrameKey>();
    const lo = Math.max(0, currentIndex - this.keepBehind);
    const hi = Math.min(frames.length - 1, currentIndex + this.lookAhead);
    for (let i = lo; i <= hi; i++) {
      keep.add(makeKey(refOf(frames[i])));
    }
    for (const k of this.cache.keys()) {
      if (!keep.has(k)) this.cache.delete(k);
    }
  }

  flush(): void {
    this.generation++;
    // Do not reset `active` — in-flight tasks from the previous generation
    // still hold references and will decrement it when they finish. Zeroing
    // it here would let those decrements drive the counter negative, causing
    // drain() to exceed maxConcurrent. Let them complete naturally; they will
    // not pollute the cache because the generation guard above fires first.
    this.cache.clear();
    this.inflight.clear();
    this.queue.length = 0;
  }
}

let _instance: FrameCache | null = null;

export function initFrameCache(isRemote: boolean): FrameCache {
  if (_instance) _instance.flush();
  _instance = new FrameCache(isRemote);
  return _instance;
}

export function getFrameCache(): FrameCache | null {
  return _instance;
}
