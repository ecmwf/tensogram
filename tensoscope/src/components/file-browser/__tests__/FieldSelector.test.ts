import { act, isValidElement, type ReactElement, type ReactNode } from 'react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { FieldSelector } from '../FieldSelector';
import { useAppStore } from '../../../store/useAppStore';
import { openFake, settle } from '../../../store/__tests__/fakeViewer';
import { renderHook } from '../../map/__tests__/renderHook';

afterEach(() => { vi.unstubAllGlobals(); });

type Element = ReactElement<{ className?: string; children?: ReactNode; onClick?: (event?: unknown) => void }>;

const expandClick = { stopPropagation: () => {} };

/** All elements of what a component returned with the given class. */
function withClass(node: ReactNode, name: string): Element[] {
  if (Array.isArray(node)) return node.flatMap((child) => withClass(child, name));
  if (!isValidElement(node)) return [];
  const element = node as Element;
  const own = element.props.className?.split(' ').includes(name) ? [element] : [];
  return [...own, ...withClass(element.props.children, name)];
}

describe('FieldSelector', () => {
  it('selects the level under which a step is clicked', async () => {
    openFake([0, 1, 2].map((step) => ({ step, shape: [2, 4], levels: [500, 850] })));
    useAppStore.getState().setSelectedLevel(500);
    await useAppStore.getState().selectField(0, 0);
    // The component's elements are read and clicked directly: no DOM is needed.
    const hook = await renderHook(() => FieldSelector(), null);
    await act(async () => { withClass(hook.current(), 'level-chevron-btn')[1].props.onClick!(); });

    await act(async () => {
      withClass(hook.current(), 'field-row-nested')[2].props.onClick!();
      await settle();
    });

    expect(useAppStore.getState().selectedLevel).toBe(850);
    expect(useAppStore.getState().fieldData?.[0]).toBe(201);
    expect(withClass(hook.current(), 'level-row-selected')).toHaveLength(1);
    await hook.unmount();
  });

  it.each(['step-header-main', 'field-row'])('selects no level with a surface field (%s)', async (target) => {
    openFake([{ step: 0, shape: [2, 4], levels: [500, 850] }, { step: 0, surface: '2t' }]);
    useAppStore.getState().setSelectedLevel(850);
    await useAppStore.getState().selectField(0, 0);
    const hook = await renderHook(() => FieldSelector(), null);
    const header = (param: string) => withClass(hook.current(), 'step-group')
      .find((group) => group.key === param)!;
    if (target === 'field-row') {
      await act(async () => { withClass(header('2t'), 'step-chevron-btn')[0].props.onClick!(expandClick); });
    }

    await act(async () => {
      withClass(header('2t'), target)[0].props.onClick!();
      await settle();
    });

    expect(useAppStore.getState().selectedObject).toEqual({ msgIdx: 1, objIdx: 0 });
    expect(useAppStore.getState().selectedLevel).toBeNull();
    await hook.unmount();
  });
});
