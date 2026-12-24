/**
 * An opened file for tests that put it into the store themselves: one parameter
 * on a 4-point grid. Every decoded value is `message * 100 + slice index`.
 */

import type { FileIndex, Tensoscope } from '../../tensogram';
import { initFrameCache } from '../../tensogram/frameCache';
import { useAppStore } from '../useAppStore';

const coordinates = {
  lat: new Float32Array([10, 20, 30, 40]),
  lon: new Float32Array([0, 10, 20, 30]),
};

function field(value: number) {
  return { data: new Float32Array(4).fill(value), shape: [4], stats: { min: value, max: value, mean: value, std: 0 } };
}

const viewer = {
  fetchCoordinates: async () => coordinates,
  decodeField: async (msgIdx: number) => field(msgIdx * 100),
  decodeFieldSlice: async (msgIdx: number, _objIdx: number, _dim: number, idx: number) => field(msgIdx * 100 + idx),
  close: () => {},
} as unknown as Tensoscope;

/** One message for each entry: its shape, step and level metadata. */
export interface FakeMessage {
  step: number;
  shape?: number[];
  levelist?: number;
  levels?: number[];
}

export function openFake(messages: FakeMessage[]): void {
  const variables = messages.map(({ step, shape = [4], levelist, levels }, msgIndex) => ({
    msgIndex, objIndex: 0, name: 't', shape, dtype: 'float32', encoding: '', compression: '',
    metadata: {
      mars: { param: 't', levtype: 'pl', step, ...(levelist === undefined ? {} : { levelist }) },
      ...(levels ? { anemoi: { levels } } : {}),
    },
  }));
  initFrameCache(false);
  useAppStore.setState({
    viewer,
    fileIndex: { source: 'fake', messageCount: messages.length, variables, coordinates: [] } as FileIndex,
    selectedObject: null,
    selectedLevel: null,
    fieldData: null,
    coordinates,
    frameLoading: false,
    loading: false,
    error: null,
  });
}

/** Let a started selection decode and publish. */
export const settle = () => new Promise<void>((resolve) => setTimeout(resolve, 0));
