/**
 * Runs a React hook under the real reconciler without a DOM library.
 *
 * The probe component draws nothing, so react-dom never creates or changes a
 * node: an object that passes its container check is all it needs.
 */

import { act, createElement, Fragment, StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { vi } from 'vitest';

export interface RenderedHook<P, R> {
  /** The hook's value from every render, oldest first. */
  values: R[];
  current: () => R;
  rerender: (props: P) => Promise<void>;
  unmount: () => Promise<void>;
}

export async function renderHook<P, R>(
  hook: (props: P) => R,
  initial: P,
  { strict = false, sibling }: { strict?: boolean; sibling?: () => null } = {},
): Promise<RenderedHook<P, R>> {
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
  vi.stubGlobal('window', { HTMLIFrameElement: class {} });
  const listeners = { addEventListener: () => {}, removeEventListener: () => {} };
  const container = {
    nodeType: 1,
    nodeName: 'DIV',
    tagName: 'DIV',
    namespaceURI: 'http://www.w3.org/1999/xhtml',
    ownerDocument: { nodeType: 9, ...listeners },
    ...listeners,
  };

  const values: R[] = [];
  function Probe({ props }: { props: P }) {
    values.push(hook(props));
    return null;
  }

  const root = createRoot(container as unknown as Element);
  const Wrapper = strict ? StrictMode : Fragment;
  const rerender = (props: P) => act(async () => {
    root.render(createElement(
      Wrapper,
      null,
      sibling ? createElement(sibling, { key: 'sibling' }) : null,
      createElement(Probe, { key: 'probe', props }),
    ));
  });
  await rerender(initial);

  return {
    values,
    current: () => values[values.length - 1],
    rerender,
    unmount: () => act(async () => { root.unmount(); }),
  };
}
