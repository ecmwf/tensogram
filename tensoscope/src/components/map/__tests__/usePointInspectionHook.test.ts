import { act } from 'react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { usePointInspection } from '../usePointInspection';
import type { UsePointInspectionParams } from '../usePointInspection';
import type { Tensoscope } from '../../../tensogram';
import { renderHook } from './renderHook';

const coordinates = { lat: new Float32Array([0, 10]), lon: new Float32Array([0, 350]) };
const frames = [
  { msgIdx: 0, objIdx: 0, step: 0, label: 'T+0h' },
  { msgIdx: 0, objIdx: 1, step: 6, label: 'T+6h' },
];

const decodeField = vi.fn(async (_msgIdx: number, objIdx: number) => ({
  data: new Float32Array([objIdx + 1, objIdx + 11]),
}));

const params: UsePointInspectionParams = {
  point: { lat: 0, lon: 0, screenX: 0, screenY: 0 },
  coordinates,
  fieldData: new Float32Array([5, 6]),
  viewer: { decodeField } as unknown as Tensoscope,
  fileIndex: { variables: [] } as unknown as UsePointInspectionParams['fileIndex'],
  frames,
  selectedLevel: null,
};

const elsewhere = { lat: 10, lon: -10, screenX: 0, screenY: 0 };

afterEach(() => {
  decodeField.mockClear();
  vi.unstubAllGlobals();
});

describe('usePointInspection', () => {
  it('reads the single value from the displayed field', async () => {
    const hook = await renderHook(usePointInspection, { ...params, frames: [] });
    expect(hook.current()).toEqual({
      pointLat: 0, pointLon: 0, entries: [], singleValue: 5, loading: false,
    });

    await hook.rerender({ ...params, frames: [], fieldData: new Float32Array([NaN, 6]) });
    expect(hook.current()?.singleValue).toBeNull();
    await hook.unmount();
  });

  it('decodes the time series at the clicked point', async () => {
    const hook = await renderHook(usePointInspection, params);

    expect(hook.current()?.loading).toBe(false);
    expect(hook.current()?.entries.map((e) => e.value)).toEqual([1, 2]);
    await hook.unmount();
  });

  it('does not decode the series again when only the displayed field changes', async () => {
    const hook = await renderHook(usePointInspection, params);
    const before = hook.values.length;

    await hook.rerender({ ...params, fieldData: new Float32Array([7, 8]) });

    expect(decodeField).toHaveBeenCalledTimes(frames.length);
    expect(hook.values.slice(before).some((v) => v?.loading)).toBe(false);
    await hook.unmount();
  });

  it('never shows the previous point\'s values for a new point', async () => {
    const hook = await renderHook(usePointInspection, params);
    const before = hook.values.length;

    await hook.rerender({ ...params, point: elsewhere });

    const after = hook.values.slice(before);
    expect(after.every((v) => v?.pointLat === 10 && v.pointLon === -10)).toBe(true);
    expect(hook.current()?.entries.map((e) => e.value)).toEqual([11, 12]);
    await hook.unmount();
  });

  it('returns nothing as soon as the point is cleared', async () => {
    const hook = await renderHook(usePointInspection, params);
    const before = hook.values.length;

    await hook.rerender({ ...params, point: null });

    expect(hook.values.slice(before).every((v) => v === null)).toBe(true);
    await hook.unmount();
  });

  it('ignores a series that arrives after the point has moved', async () => {
    let release = () => {};
    decodeField.mockImplementationOnce(() => new Promise((resolve) => {
      release = () => resolve({ data: new Float32Array([100, 200]) });
    }));
    const hook = await renderHook(usePointInspection, params);
    expect(hook.current()?.loading).toBe(true);

    await hook.rerender({ ...params, point: elsewhere });
    await act(async () => { release(); });

    expect(hook.current()?.pointLat).toBe(10);
    expect(hook.current()?.entries.map((e) => e.value)).toEqual([11, 12]);
    await hook.unmount();
  });

  /** Make the next decode wait; the returned function lets it finish. */
  function deferNextDecode() {
    let release = () => {};
    decodeField.mockImplementationOnce(() => new Promise((resolve) => {
      release = () => resolve({ data: new Float32Array([100, 200]) });
    }));
    return () => act(async () => { release(); });
  }

  it('decodes no further frame of a series once the point has moved', async () => {
    const finishFirst = deferNextDecode();
    const hook = await renderHook(usePointInspection, params);
    await hook.rerender({ ...params, point: elsewhere });
    const decoded = decodeField.mock.calls.length;

    await finishFirst();

    expect(decodeField).toHaveBeenCalledTimes(decoded);
    await hook.unmount();
  });

  it('decodes no further frame of a series after unmount', async () => {
    const finishFirst = deferNextDecode();
    const hook = await renderHook(usePointInspection, params);
    await hook.unmount();

    await finishFirst();

    expect(decodeField).toHaveBeenCalledTimes(1);
  });
});
