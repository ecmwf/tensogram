import { act } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { useAnimation } from '../useAnimation';
import { useAppStore } from '../../../store/useAppStore';
import { openFake } from '../../../store/__tests__/fakeViewer';
import { renderHook } from '../../map/__tests__/renderHook';

beforeEach(() => { vi.useFakeTimers(); });
afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const store = () => useAppStore.getState();
const pass = (ms: number) => act(async () => { await vi.advanceTimersByTimeAsync(ms); });

/** Select as the sidebar does, and wait for the field. */
async function select(msgIdx: number) {
  await act(async () => { void store().selectField(msgIdx, 0); });
  await pass(1);
}

const packed = [0, 1, 2, 3].map((step) => ({ step, shape: [2, 4], levels: [500, 850] }));

describe('useAnimation', () => {
  it('stands at the step selected elsewhere, and goes on from there', async () => {
    openFake(packed);
    await select(0);
    const hook = await renderHook(useAnimation, null);

    await select(2);
    expect(hook.current().player.currentFrameIndex).toBe(2);

    await act(async () => { hook.current().player.play(); });
    await pass(500);
    expect(store().selectedObject?.msgIdx).toBe(3);
    expect(hook.current().player.currentFrameIndex).toBe(3);
    await hook.unmount();
  });

  it('keeps the selected level from step to step', async () => {
    openFake(packed);
    store().setSelectedLevel(850);
    await select(0);
    const hook = await renderHook(useAnimation, null);

    await act(async () => { hook.current().player.setFrame(3); });
    await pass(1);

    expect(store().fieldData?.[0]).toBe(301);
    await hook.unmount();
  });

  it('animates the level of the selected object when no level was chosen', async () => {
    openFake([
      { step: 0, levelist: 850 }, { step: 1, levelist: 850 },
      { step: 0, levelist: 500 }, { step: 1, levelist: 500 },
    ]);
    await select(0);
    const hook = await renderHook(useAnimation, null);

    await act(async () => { hook.current().player.setFrame(1); });
    await pass(1);

    expect(store().selectedObject?.msgIdx).toBe(1);
    await hook.unmount();
  });

  it('plays without updating another component while one renders', async () => {
    openFake(packed);
    await select(0);
    const errors = vi.spyOn(console, 'error').mockImplementation(() => {});
    function Sidebar() { useAppStore((s) => s.selectedObject); return null; }
    const hook = await renderHook(useAnimation, null, { sibling: Sidebar });

    await act(async () => { hook.current().player.play(); });
    for (let tick = 0; tick < 3; tick++) await pass(500);

    expect(store().selectedObject?.msgIdx).toBe(3);
    expect(errors).not.toHaveBeenCalled();
    await hook.unmount();
  });
});
