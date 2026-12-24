import { encode, type DataObjectDescriptor } from '@ecmwf.int/tensogram';
import { beforeAll, describe, expect, it } from 'vitest';
import { ensureInit, Tensoscope } from '..';
import { arrayIdentity } from '../arrayIdentity';

const descriptor: DataObjectDescriptor = {
  type: 'ntensor', ndim: 2, shape: [2, 3], strides: [3, 1], dtype: 'float32',
  byte_order: 'little', encoding: 'none', filter: 'none', compression: 'none',
};

/** Open a message of two equal two-level objects. */
async function open(): Promise<Tensoscope> {
  const data = new Float32Array([0, 1, 2, 3, 4, 5]);
  const message = encode(
    { base: [{ name: '2t' }, { name: '10u' }] },
    [{ descriptor, data }, { descriptor, data }],
  );
  return Tensoscope.fromFile(new File([new Uint8Array(message)], 'test.tgm'));
}

beforeAll(ensureInit);

describe('arrayIdentity', () => {
  it('numbers an array without a source once', () => {
    const array = new Float32Array([1]);

    expect(arrayIdentity(array)).toBe(arrayIdentity(array));
    expect(arrayIdentity(array)).not.toBe(arrayIdentity(array.slice()));
  });

  it('is the same for a field decoded again into a new array', async () => {
    const viewer = await open();
    const once = (await viewer.decodeField(0, 0)).data;
    const again = (await viewer.decodeField(0, 0)).data;

    expect(again).not.toBe(once);
    expect(arrayIdentity(again)).toBe(arrayIdentity(once));

    const slice = (await viewer.decodeFieldSlice(0, 0, 0, 1)).data;
    const sliceAgain = (await viewer.decodeFieldSlice(0, 0, 0, 1)).data;
    expect(arrayIdentity(sliceAgain)).toBe(arrayIdentity(slice));
    viewer.close();
  });

  it('differs between objects, slices and opened files', async () => {
    const viewer = await open();
    const other = await open();
    const arrays = [
      await viewer.decodeField(0, 0),
      await viewer.decodeField(0, 1),
      await viewer.decodeFieldSlice(0, 0, 0, 0),
      await viewer.decodeFieldSlice(0, 0, 0, 1),
      await viewer.decodeFieldSlice(0, 0, 1, 0),
      await other.decodeField(0, 0),
    ].map((field) => arrayIdentity(field.data));

    expect(new Set(arrays).size).toBe(arrays.length);
    viewer.close();
    other.close();
  });

  it('is the same for a grid that two decodes at once built separately', async () => {
    const axis = (length: number): DataObjectDescriptor => ({
      ...descriptor, ndim: 1, shape: [length], strides: [1],
    });
    const message = encode(
      { base: [{ name: 'latitude' }, { name: 'longitude' }, { name: '2t' }] },
      [
        { descriptor: axis(2), data: new Float32Array([50, 40]) },
        { descriptor: axis(3), data: new Float32Array([0, 10, 20]) },
        { descriptor, data: new Float32Array(6) },
      ],
    );
    const viewer = await Tensoscope.fromFile(new File([new Uint8Array(message)], 'test.tgm'));

    const [once, again] = await Promise.all([viewer.fetchCoordinates(0), viewer.fetchCoordinates(0)]);

    expect(again!.lat).not.toBe(once!.lat);
    expect(arrayIdentity(again!.lat)).toBe(arrayIdentity(once!.lat));
    expect(arrayIdentity(again!.lon)).toBe(arrayIdentity(once!.lon));
    expect(arrayIdentity(once!.lat)).not.toBe(arrayIdentity(once!.lon));
    viewer.close();
  });
});
