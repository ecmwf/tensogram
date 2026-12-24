import { act } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { useAnimationPlayer } from '../useAnimationPlayer';
import { renderHook } from '../../map/__tests__/renderHook';

beforeEach(() => { vi.useFakeTimers(); });
afterEach(() => { vi.useRealTimers(); vi.unstubAllGlobals(); });

/** Let the player run for a number of its ticks, with React rendering between them. */
async function run(ticks: number) {
  for (let i = 0; i < ticks; i++) await act(async () => { vi.advanceTimersByTime(500); });
}

describe('useAnimationPlayer', () => {
  it('stays on a frame for as long as it is loading', async () => {
    let loading = false;
    const isLoading = () => loading;
    const asked: number[] = [];
    const onFrame = (index: number) => { asked.push(index); loading = true; };
    const hook = await renderHook(
      (current: number) => useAnimationPlayer(5, current, onFrame, isLoading), 0,
    );
    await act(async () => { hook.current().play(); });

    await run(4);
    expect(asked).toEqual([1]);

    await hook.rerender(1);
    loading = false;
    await run(1);
    expect(asked).toEqual([1, 2]);
    await hook.unmount();
  });
});
