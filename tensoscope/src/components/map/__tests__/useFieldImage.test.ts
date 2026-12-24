import { act } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { __test, useFieldImage } from '../FieldOverlay';
import type { FieldOverlayProps } from '../FieldOverlay';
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

/** A canvas whose "data URL" names the image's tag and its masked pixels. */
function fakeCanvas() {
  let pixels = new Uint8ClampedArray();
  return {
    width: 0,
    height: 0,
    getContext: () => ({ putImageData: (img: { data: Uint8ClampedArray }) => { pixels = img.data; } }),
    toDataURL: () => {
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
