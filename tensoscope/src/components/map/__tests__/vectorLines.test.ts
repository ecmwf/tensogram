import { GeoJsonDataSource, type Viewer } from 'cesium';
import { describe, expect, it, vi } from 'vitest';
import { addLines } from '../vectorLines';

vi.mock('cesium', () => ({
  Color: { WHITE: { withAlpha: () => ({}) } },
  GeoJsonDataSource: { load: vi.fn() },
}));

/** Start loading lines for a globe that may be closed before they arrive. */
async function load(closed: boolean) {
  const source = {} as GeoJsonDataSource;
  vi.mocked(GeoJsonDataSource.load).mockResolvedValueOnce(source);
  const viewer = {
    isDestroyed: () => closed,
    dataSources: { add: vi.fn() },
    scene: { requestRender: vi.fn() },
  };
  const onLoad = vi.fn();
  await addLines(viewer as unknown as Viewer, 'lines.geojson', onLoad);
  return { source, viewer, onLoad };
}

describe('addLines', () => {
  it('adds the loaded lines to the globe', async () => {
    const { source, viewer, onLoad } = await load(false);

    expect(onLoad).toHaveBeenCalledWith(source);
    expect(viewer.dataSources.add).toHaveBeenCalledWith(source);
  });

  it('drops lines that arrive after the globe was closed', async () => {
    const { viewer, onLoad } = await load(true);

    expect(onLoad).not.toHaveBeenCalled();
    expect(viewer.dataSources.add).not.toHaveBeenCalled();
  });
});
