import { act } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { __test, useFieldImage } from '../FieldOverlay';
import type { FieldOverlayProps } from '../FieldOverlay';
import { setArraySource } from '../../../tensogram/arrayIdentity';
import { renderHook } from './renderHook';

interface Job {
  id: number;
  width: number;
  height: number;
}

const worker = vi.hoisted(() => ({
  jobs: [] as Job[],
  onmessage: null as ((e: { data: unknown }) => void) | null,
}));

vi.mock('../regrid.worker?worker', () => ({
  default: class {
    set onmessage(handler: (e: { data: unknown }) => void) { worker.onmessage = handler; }
    postMessage(job: Job) { worker.jobs.push(job); }
  },
}));

/** Answer a worker job with an opaque image whose red channel is `tag`. */
async function finish(job: number, tag: number): Promise<void> {
  const { id, width, height } = worker.jobs[job];
  const rgba = new Uint8ClampedArray(width * height * 4).fill(255);
  for (let i = 0; i < rgba.length; i += 4) rgba[i] = tag;
  await act(async () => { worker.onmessage?.({ data: { id, rgba, width, height } }); });
}

const canvas = vi.hoisted(() => ({ encodings: 0 }));

/** A canvas whose "data URL" names the image's tag and its masked pixels. */
function fakeCanvas() {
  let pixels = new Uint8ClampedArray();
  return {
    width: 0,
    height: 0,
    getContext: () => ({ putImageData: (img: { data: Uint8ClampedArray }) => { pixels = img.data; } }),
    toDataURL: () => {
      canvas.encodings++;
      let masked = 0;
      for (let i = 3; i < pixels.length; i += 4) if (pixels[i] === 0) masked++;
      return `tag=${pixels[0]} masked=${masked > 0 ? 'some' : 'none'}`;
    },
  };
}

const data = new Float32Array([1, 2, 3, 4]);
const lat = new Float32Array([0, 1, 2, 3]);
const lon = new Float32Array([0, 1, 2, 3]);

function propsFor(colorMax: number, extra: Partial<FieldOverlayProps> = {}): FieldOverlayProps {
  return {
    data, lat, lon, colorMin: 0, colorMax, palette: 'viridis',
    renderMode: 'heatmap', viewportWidth: 64, viewportHeight: 64, ...extra,
  };
}

const render = (props: FieldOverlayProps | null) => renderHook(useFieldImage, props);

beforeEach(() => {
  __test.clearCache();
  worker.jobs.length = 0;
  canvas.encodings = 0;
  vi.stubGlobal('document', { createElement: fakeCanvas });
  vi.stubGlobal('ImageData', class {
    data: Uint8ClampedArray;
    constructor(width: number, height: number) { this.data = new Uint8ClampedArray(width * height * 4); }
  });
});

afterEach(() => { vi.unstubAllGlobals(); });

describe('useFieldImage', () => {
  it('shows the finished render', async () => {
    const hook = await render(propsFor(1));
    expect(hook.current()).toEqual({ image: null, isRendering: true });

    await finish(0, 10);

    expect(hook.current().isRendering).toBe(false);
    expect(hook.current().image?.dataUrl).toBe('tag=10 masked=none');
    await hook.unmount();
  });

  it('keeps the previous image on screen while the next one renders', async () => {
    const hook = await render(propsFor(1));
    await finish(0, 10);

    await hook.rerender(propsFor(2));

    expect(hook.current().isRendering).toBe(true);
    expect(hook.current().image?.dataUrl).toBe('tag=10 masked=none');
    await hook.unmount();
  });

  it('serves a cached render without the worker and without a spinner', async () => {
    const hook = await render(propsFor(1));
    await finish(0, 10);
    await hook.rerender(propsFor(2));
    await finish(1, 20);
    const before = hook.values.length;

    await hook.rerender(propsFor(1));

    expect(worker.jobs).toHaveLength(2);
    expect(hook.current().image?.dataUrl).toBe('tag=10 masked=none');
    expect(hook.values.slice(before).some((v) => v.isRendering)).toBe(false);
    await hook.unmount();
  });

  it('stays empty when the layer is removed while a render is running', async () => {
    const hook = await render(propsFor(1));

    await hook.rerender(null);
    await finish(0, 10);

    expect(hook.current()).toEqual({ image: null, isRendering: false });
    await hook.unmount();
  });

  it('does not let a late render replace a newer cached one', async () => {
    const hook = await render(propsFor(1));
    await finish(0, 10);
    await hook.rerender(propsFor(2));

    await hook.rerender(propsFor(1));
    await finish(1, 20);

    expect(hook.current().image?.dataUrl).toBe('tag=10 masked=none');
    expect(hook.current().isRendering).toBe(false);
    await hook.unmount();
  });

  it('does not show the removed layer again before the next render is done', async () => {
    const hook = await render(propsFor(1));
    await finish(0, 10);
    await hook.rerender(null);
    const before = hook.values.length;

    await hook.rerender(propsFor(2));

    expect(hook.values.slice(before).every((v) => v.image === null)).toBe(true);
    await hook.unmount();
  });

  it('masks a finished render with the exclude bounds current at that time', async () => {
    const hook = await render(propsFor(1));

    await hook.rerender(propsFor(1, { excludeBounds: { west: -10, east: 10, south: -10, north: 10 } }));
    await finish(0, 10);

    expect(worker.jobs).toHaveLength(1);
    expect(hook.current().image?.dataUrl).toBe('tag=10 masked=some');
    await hook.unmount();
  });
});

describe('useFieldImage cache', () => {
  // Equal in length and in the values at the start, quarter, half and end.
  const first = new Float32Array([1, 2, 3, 4, 5, 6, 7, 8]);
  const second = new Float32Array([1, 20, 3, 40, 5, 60, 70, 8]);
  const grid = () => new Float32Array([0, 1, 2, 3, 4, 5, 6, 7]);
  const on = { data: first, lat: grid(), lon: grid() };

  /** Render `a`, then `b`, and report what `b` shows. */
  async function renderBoth(a: Partial<FieldOverlayProps>, b: Partial<FieldOverlayProps>) {
    const hook = await render(propsFor(1, a));
    await finish(0, 10);
    await hook.rerender(propsFor(1, b));
    if (worker.jobs.length > 1) await finish(1, 20);
    const shown = hook.current().image?.dataUrl;
    await hook.unmount();
    return { renders: worker.jobs.length, shown };
  }

  const two = { renders: 2, shown: 'tag=20 masked=none' };
  const one = { renders: 1, shown: 'tag=10 masked=none' };

  it('tells apart two fields with the same length and samples', async () => {
    expect(await renderBoth(on, { ...on, data: second })).toEqual(two);
  });

  it('tells apart two latitude grids under the same values', async () => {
    expect(await renderBoth(on, { ...on, lat: new Float32Array([7, 6, 5, 4, 3, 2, 1, 0]) })).toEqual(two);
  });

  it('tells apart two longitude grids under the same values', async () => {
    expect(await renderBoth(on, { ...on, lon: new Float32Array([7, 6, 5, 4, 3, 2, 1, 0]) })).toEqual(two);
  });

  it('finds the same field on the same grid again', async () => {
    expect(await renderBoth(on, { ...on })).toEqual(one);
  });

  it('finds a field that was decoded again from the same source into a new array', async () => {
    const decode = () => {
      const array = first.slice();
      setArraySource(array, 'file 1 message 2 object 0');
      return array;
    };

    expect(await renderBoth({ ...on, data: decode() }, { ...on, data: decode() })).toEqual(one);
  });

  const view = (west: number, size: number) => ({
    ...on, bounds: { west, east: west + size, south: 10, north: 10 + size },
  });

  it('does not reuse a picture for another window of a close zoom', async () => {
    expect(await renderBoth(view(10, 0.1), view(10.13, 0.1))).toEqual(two);
  });

  it('reuses a picture after a pan that is small against the window', async () => {
    expect(await renderBoth(view(10, 40), view(10.1, 40))).toEqual(one);
  });
});

describe('useFieldImage work per animation step', () => {
  const steps = [1, 2, 3].map((n) => new Float32Array([n, n, n, n]));

  for (const strict of [false, true]) {
    it(`draws once and encodes once per new step, then only encodes${strict ? ' (StrictMode)' : ''}`, async () => {
      const hook = await renderHook(useFieldImage, propsFor(1, { data: steps[0] }), { strict });
      // StrictMode runs the mount effects twice, so answer every job.
      const answer = async () => {
        for (let job = 0; job < worker.jobs.length; job++) await finish(job, 10);
      };
      await answer();
      const work: Array<[number, number]> = [];
      const step = async (data: Float32Array) => {
        const before = [worker.jobs.length, canvas.encodings];
        await hook.rerender(propsFor(1, { data }));
        await answer();
        work.push([worker.jobs.length - before[0], canvas.encodings - before[1]]);
      };

      await step(steps[1]);
      await step(steps[2]);
      await step(steps[0]);
      await step(steps[1]);

      expect(work).toEqual([[1, 1], [1, 1], [0, 1], [0, 1]]);
      await hook.unmount();
    });
  }
});
