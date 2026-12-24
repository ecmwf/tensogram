import type { CoordinateData, FieldStats } from './index';

export interface CachedFrame {
  data: Float32Array;
  coordinates: CoordinateData | null;
  stats: FieldStats;
  shape: number[];
}

/**
 * What a frame is decoded from, apart from the file (a cache is for one file):
 * an object, and either an index along one dimension, or the selected level.
 */
export type FrameRef = { msgIdx: number; objIdx: number } & (
  | { dim: number; idx: number }
  | { dim: null; level: number | null }
);

type FrameKey = string;

function makeKey(ref: FrameRef): FrameKey {
  const slice = ref.dim === null ? `level:${ref.level}` : `${ref.dim}:${ref.idx}`;
  return `${ref.msgIdx}:${ref.objIdx}:${slice}`;
}

export class FrameCache {
  private readonly cache = new Map<FrameKey, CachedFrame>();
  private readonly inflight = new Set<FrameKey>();
  private readonly queue: Array<() => Promise<void>> = [];
  private active = 0;
  private generation = 0;
  private onScreen: FrameKey | null = null;

  /** Frames held at most; the prefetch window is smaller. */
  readonly capacity = 32;
  readonly lookAhead: number;
  readonly maxConcurrent: number;
  private readonly keepBehind = 2;

  constructor(isRemote: boolean) {
    this.lookAhead = isRemote ? 3 : 8;
    this.maxConcurrent = isRemote ? 2 : 4;
  }

  get(ref: FrameRef): CachedFrame | undefined {
    const key = makeKey(ref);
    const frame = this.cache.get(key);
    if (frame) this.insert(key, frame);
    return frame;
  }

  put(ref: FrameRef, frame: CachedFrame): void {
    this.insert(makeKey(ref), frame);
  }

  /** The frame on screen, which is not dropped until another one is shown. */
  show(ref: FrameRef): void {
    this.onScreen = makeKey(ref);
  }

  /** The map holds the frames in the order of their last use. */
  private insert(key: FrameKey, frame: CachedFrame): void {
    this.cache.delete(key);
    this.cache.set(key, frame);
    for (const oldest of this.cache.keys()) {
      if (this.cache.size <= this.capacity) break;
      if (oldest !== this.onScreen) this.cache.delete(oldest);
    }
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
          if (this.generation === gen) this.insert(k, result);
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
      if (!keep.has(k) && k !== this.onScreen) this.cache.delete(k);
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
