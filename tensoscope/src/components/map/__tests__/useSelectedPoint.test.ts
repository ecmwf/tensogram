import { useEffect, useState } from 'react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { useSelectedPoint } from '../usePointInspection';
import { renderHook } from './renderHook';

afterEach(() => { vi.unstubAllGlobals(); });

describe('useSelectedPoint', () => {
  it('lets the map report the marker position without rendering for ever', async () => {
    const hook = await renderHook(() => {
      // The inspection result is a new object after every change of the app.
      const point = useSelectedPoint({ pointLat: 1, pointLon: 2 });
      const [, setScreen] = useState({ x: 0, y: 0 });
      // As the flat map does: report where the marker is whenever it changes.
      useEffect(() => { setScreen({ x: 3, y: 4 }); }, [point]);
      return point;
    }, null);

    expect(hook.current()).toEqual({ lat: 1, lon: 2 });
    expect(hook.values.length).toBeLessThan(5);
    await hook.unmount();
  });
});
