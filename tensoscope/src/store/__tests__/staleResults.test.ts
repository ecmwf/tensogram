/**
 * Decodes and file opens that end in another order than they started: only the
 * result of what is selected now may reach the store.
 */

import { beforeEach, describe, expect, it, vi } from 'vitest';

interface Job {
  file: string;
  msgIdx: number;
  dim: number | null;
  idx: number | null;
  finish: () => void;
  fail: (message: string) => void;
}

const mocks = vi.hoisted(() => ({ fromFile: vi.fn(), fromUrl: vi.fn() }));

vi.mock('../../tensogram', () => ({
  Tensoscope: { fromFile: mocks.fromFile, fromUrl: mocks.fromUrl },
}));

import { levelFrame, useAppStore } from '../useAppStore';
import { getFrameCache } from '../../tensogram/frameCache';

/** Decodes waiting to be answered; empty while decodes answer at once. */
const jobs: Job[] = [];
let held = false;

const COORDS = {
  lat: new Float32Array([10, 20, 30, 40]),
  lon: new Float32Array([0, 10, 20, 30]),
};

const variable = (msgIndex: number, shape: number[], metadata: Record<string, unknown> = {}) => (
  { msgIndex, objIndex: 0, name: `v${msgIndex}`, shape, dtype: 'f32', encoding: '', compression: '', metadata }
);

/** Flat fields, a field with named levels, and one with numbered levels. */
const VARIABLES = [
  variable(0, [4]),
  variable(1, [4]),
  variable(2, [3, 4], { anemoi: { levels: [1000, 850, 500] } }),
  variable(3, [2, 4]),
];

/** The value every element of a decoded field has: it names what was decoded. */
function valueOf(file: string, msgIdx: number, idx: number | null): number {
  return (file === 'a' ? 0 : 1000) + msgIdx * 100 + (idx ?? 0);
}

function fieldOf(value: number) {
  return { data: new Float32Array(4).fill(value), shape: [4], stats: { min: value, max: value, mean: value, std: 0 } };
}

function viewerOf(file: string) {
  const decode = (msgIdx: number, dim: number | null, idx: number | null) => {
    const field = fieldOf(valueOf(file, msgIdx, idx));
    if (!held) return Promise.resolve(field);
    return new Promise((resolve, reject) => {
      jobs.push({
        file, msgIdx, dim, idx,
        finish: () => resolve(field),
        fail: (message) => reject(new Error(message)),
      });
    });
  };
  return {
    buildIndex: vi.fn(async () => ({ source: file, messageCount: VARIABLES.length, variables: VARIABLES, coordinates: [] })),
    fetchCoordinates: vi.fn(async () => COORDS),
    decodeField: (msgIdx: number) => decode(msgIdx, null, null),
    decodeFieldSlice: (msgIdx: number, _objIdx: number, dim: number, idx: number) => decode(msgIdx, dim, idx),
    close: vi.fn(),
  };
}

const store = () => useAppStore.getState();
const shown = () => store().fieldData?.[0];
/** Let every started selection reach its decode, and every answer arrive. */
const settle = () => new Promise<void>((resolve) => setTimeout(resolve, 0));

async function open(file: string): Promise<ReturnType<typeof viewerOf>> {
  const viewer = viewerOf(file);
  mocks.fromFile.mockResolvedValueOnce(viewer);
  await store().openLocalFile(new File([], `${file}.tgm`));
  return viewer;
}

/** An open that waits until the returned functions end it. */
function slowOpen() {
  let resolve!: (viewer: ReturnType<typeof viewerOf>) => void;
  let reject!: (error: Error) => void;
  mocks.fromFile.mockImplementationOnce(() => new Promise((ok, no) => { resolve = ok; reject = no; }));
  const done = store().openLocalFile(new File([], 'slow.tgm'));
  return { done, resolve, reject };
}

async function select(msgIdx: number) {
  void store().selectField(msgIdx, 0);
  await settle();
}

async function slice(idx: number) {
  void store().fetchSlice(0, idx);
  await settle();
}

async function answer(job: number) {
  jobs[job].finish();
  await settle();
}

async function refuse(job: number, message: string) {
  jobs[job].fail(message);
  await settle();
}

beforeEach(async () => {
  held = false;
  jobs.length = 0;
  useAppStore.setState({ viewer: null, fileIndex: null, selectedObject: null, selectedLevel: null, error: null });
  await open('a');
  held = true;
});

describe('selectField', () => {
  it('does not let an older decode replace a newer selection', async () => {
    await select(2);
    await select(1);

    await answer(1);
    await answer(0);

    expect(store().selectedObject).toEqual({ msgIdx: 1, objIdx: 0 });
    expect(shown()).toBe(100);
    expect(store().colorScale.max).toBe(100);
    expect(store().frameLoading).toBe(false);
  });

  it('does not show the error of an older selection', async () => {
    await select(2);
    await select(1);

    await refuse(0, 'old failure');

    expect(store().error).toBeNull();
    expect(store().frameLoading).toBe(true);
    await answer(1);
    expect(shown()).toBe(100);
  });

  it('shows the error of the current selection', async () => {
    await select(1);

    await refuse(0, 'broken');

    expect(store().error).toContain('broken');
    expect(store().frameLoading).toBe(false);
  });

  it('shows the selected level although another level of the field is cached', async () => {
    held = false;
    store().setSelectedLevel(850);
    await store().selectField(2, 0);
    expect(shown()).toBe(201);

    store().setSelectedLevel(500);
    await store().selectField(2, 0);

    expect(shown()).toBe(202);
  });

  it('uses the chosen numbered level when a packed field has no named levels', async () => {
    held = false;
    await store().selectField(3, 0);
    expect(shown()).toBe(300);

    store().setSelectedLevel(1);
    await store().selectField(3, 0);

    expect(shown()).toBe(301);
  });
});

describe('fetchSlice', () => {
  beforeEach(async () => {
    held = false;
    await store().selectField(2, 0);
    held = true;
  });

  it('does not let an older slice replace a newer one', async () => {
    await slice(1);
    await slice(2);

    await answer(1);
    await answer(0);

    expect(shown()).toBe(202);
    expect(store().loading).toBe(false);
  });

  it('stays loading until the newest slice is there, and hides older errors', async () => {
    await slice(1);
    await slice(2);

    await refuse(0, 'old failure');

    expect(store().error).toBeNull();
    expect(store().loading).toBe(true);
  });

  it('is dropped when another field is selected', async () => {
    await slice(1);
    await select(1);

    expect(store().loading).toBe(false);
    await answer(1);
    await answer(0);

    expect(shown()).toBe(100);
    expect(store().loading).toBe(false);
  });

  it('of a field still being decoded shows that field, with its grid and colours', async () => {
    held = false;
    await store().selectField(1, 0);
    held = true;
    useAppStore.setState({ coordinates: null });
    // Another level of the field, which is not in the frame cache.
    store().setSelectedLevel(850);
    await select(2);

    await slice(2);
    for (let job = jobs.length - 1; job >= 0; job--) await answer(job);

    expect(shown()).toBe(202);
    expect(store().coordinates).toBe(COORDS);
    expect(store().colorScale.max).toBe(202);
    expect(store().loading).toBe(false);
    expect(store().frameLoading).toBe(false);
  });
});

describe('opening another file', () => {
  it('drops the decode of the previous file', async () => {
    await select(1);

    held = false;
    await open('b');
    await answer(0);

    expect(store().selectedObject).toEqual({ msgIdx: 0, objIdx: 0 });
    expect(shown()).toBe(1000);
  });

  it('hides the error of the previous file\'s decode', async () => {
    await select(1);

    held = false;
    await open('b');
    await refuse(0, 'TensogramFile has been closed');

    expect(store().error).toBeNull();
  });

  it('closes the previous file once the new one replaces it, not before', async () => {
    const viewer = store().viewer as unknown as ReturnType<typeof viewerOf>;
    const next = slowOpen();
    expect(viewer.close).not.toHaveBeenCalled();

    held = false;
    next.resolve(viewerOf('b'));
    await next.done;

    expect(viewer.close).toHaveBeenCalledOnce();
  });

  it('keeps the previous file usable when the new one cannot be opened', async () => {
    const viewer = store().viewer as unknown as ReturnType<typeof viewerOf>;
    const next = slowOpen();

    next.reject(new Error('corrupt file'));
    await next.done;

    expect(store().error).toContain('corrupt file');
    expect(store().loading).toBe(false);
    expect(viewer.close).not.toHaveBeenCalled();
  });

  it('keeps the previous file usable when the new index loads but the first field fails', async () => {
    const previous = store().viewer;
    const next = viewerOf('b');
    mocks.fromFile.mockResolvedValueOnce(next);
    const opening = store().openLocalFile(new File([], 'b.tgm'));
    await settle();
    await refuse(0, 'field data unavailable');
    await opening;

    expect(store().error).toContain('field data unavailable');
    expect(store().viewer).toBe(previous);
    expect(shown()).toBe(0);
  });

  it('reports an empty replacement index without closing the current file', async () => {
    const previous = store().viewer;
    const next = viewerOf('b');
    next.buildIndex.mockResolvedValueOnce({ source: 'b', messageCount: 0, variables: [], coordinates: [] });
    mocks.fromFile.mockResolvedValueOnce(next);

    await store().openLocalFile(new File([], 'empty.tgm'));

    expect(store().error).not.toBeNull();
    expect(store().viewer).toBe(previous);
    expect(shown()).toBe(0);
  });

  it('keeps the newer file when an older open ends later', async () => {
    const older = slowOpen();
    held = false;
    await open('b');
    const late = viewerOf('a');

    older.resolve(late);
    await older.done;

    expect(store().fileIndex?.source).toBe('b');
    expect(shown()).toBe(1000);
    expect(late.close).toHaveBeenCalledOnce();
  });

  it('stays loading, without error, when an older open fails', async () => {
    const older = slowOpen();
    const newer = slowOpen();

    older.reject(new Error('old failure'));
    await older.done;

    expect(store().error).toBeNull();
    expect(store().loading).toBe(true);
    held = false;
    newer.resolve(viewerOf('b'));
    await newer.done;
    expect(store().loading).toBe(false);
  });

  it('does not take frames decoded from the previous file for its own', async () => {
    let finishIndex = () => {};
    const next = viewerOf('b');
    const index = await next.buildIndex();
    next.buildIndex.mockImplementationOnce(
      () => new Promise((resolve) => { finishIndex = () => resolve(index); }),
    );
    mocks.fromFile.mockResolvedValueOnce(next);
    held = false;
    const opening = store().openLocalFile(new File([], 'b.tgm'));
    await settle();

    // The previous file is still shown: select its first field once more.
    await store().selectField(1, 0);
    finishIndex();
    await opening;
    await store().selectField(1, 0);

    expect(shown()).toBe(1100);
  });
});

describe('a file that does not replace the shown one', () => {
  /** A viewer whose index cannot be built. */
  function unindexable() {
    const viewer = viewerOf('b');
    viewer.buildIndex.mockRejectedValueOnce(new Error('bad index'));
    return viewer;
  }

  it('is closed when its index fails, and the shown file is not', async () => {
    const previous = store().viewer as unknown as ReturnType<typeof viewerOf>;
    const next = unindexable();
    mocks.fromFile.mockResolvedValueOnce(next);

    await store().openLocalFile(new File([], 'b.tgm'));

    expect(store().error).toContain('bad index');
    expect(next.close).toHaveBeenCalledOnce();
    expect(previous.close).not.toHaveBeenCalled();
  });

  it('is closed without a word when its index fails after a newer open', async () => {
    const older = slowOpen();
    held = false;
    await open('b');
    const late = unindexable();

    older.resolve(late);
    await older.done;

    expect(store().error).toBeNull();
    expect(late.close).toHaveBeenCalledOnce();
  });

  it('is closed when its first field fails', async () => {
    const next = viewerOf('b');
    mocks.fromFile.mockResolvedValueOnce(next);
    const opening = store().openLocalFile(new File([], 'b.tgm'));
    await settle();

    await refuse(0, 'damaged');
    await opening;

    expect(next.close).toHaveBeenCalledOnce();
  });

  it('is shown only once its first field is there', async () => {
    const previous = store().viewer;
    const next = viewerOf('b');
    mocks.fromFile.mockResolvedValueOnce(next);
    const opening = store().openLocalFile(new File([], 'b.tgm'));
    await settle();

    expect(store().viewer).toBe(previous);
    expect(shown()).toBe(0);
    await answer(0);
    await opening;
    expect(store().viewer).toBe(next);
    expect(shown()).toBe(1000);
    expect(store().colorScale.max).toBe(1000);
  });

  it('still opens with its error when no file is shown', async () => {
    useAppStore.setState({ viewer: null, fileIndex: null, selectedObject: null, fieldData: null });
    const next = viewerOf('b');
    mocks.fromFile.mockResolvedValueOnce(next);
    const opening = store().openLocalFile(new File([], 'b.tgm'));
    await settle();

    await refuse(0, 'damaged');
    await opening;

    expect(store().viewer).toBe(next);
    expect(store().error).toContain('damaged');
    expect(store().frameLoading).toBe(false);
    expect(next.close).not.toHaveBeenCalled();
  });
});

describe('the frame on screen', () => {
  it('stays cached however many frames follow it', async () => {
    held = false;
    await store().selectField(1, 0);
    const cache = getFrameCache()!;
    const onScreen = levelFrame(store().fileIndex!, 1, 0, null);

    for (let i = 10; i < 10_010; i++) {
      cache.put({ msgIdx: i, objIdx: 0, dim: null, level: null }, cache.get(onScreen)!);
    }

    expect(cache.get(onScreen)).toBeDefined();
  });
});

