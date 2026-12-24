import { Color, GeoJsonDataSource, type Viewer } from 'cesium';

/**
 * Load ground-clamped GeoJSON polylines onto the globe. `onLoad` gets them
 * before they are added. Lines that arrive after the viewer was destroyed are
 * dropped: whatever `onLoad` would set belongs to the viewer that replaced it.
 */
export function addLines(
  viewer: Viewer,
  url: string,
  onLoad: (lines: GeoJsonDataSource) => void,
): Promise<void> {
  return GeoJsonDataSource.load(url, {
    stroke: Color.WHITE.withAlpha(0.55),
    strokeWidth: 1,
    clampToGround: true,
  }).then((lines) => {
    if (viewer.isDestroyed()) return;
    onLoad(lines);
    viewer.dataSources.add(lines);
    viewer.scene.requestRender();
  }).catch(() => { /* network error — degrade silently */ });
}
