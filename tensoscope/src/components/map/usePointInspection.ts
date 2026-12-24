import { useState, useEffect, useMemo } from 'react';
import type { CoordinateData, DecodedField, FileIndex, Tensoscope } from '../../tensogram';
import type { AnimationFrame } from '../animation/useAnimationSequence';
import { buildLevelSliceIndex, decideSliceDim, levelSliceIndex } from '../../store/useAppStore';

// ── Types ────────────────────────────────────────────────────────────────────

export interface TimeSeriesEntry {
  step: number;
  label: string;
  value: number;
}

export interface InspectionData {
  pointLat: number;
  pointLon: number;
  /** Non-empty when animation frames exist. */
  entries: TimeSeriesEntry[];
  /** Set when no time series (entries will be empty). NaN if lookup failed. */
  singleValue: number | null;
  loading: boolean;
}

export interface ClickPoint {
  lat: number;
  lon: number;
  screenX: number;
  screenY: number;
}

export { buildLevelSliceIndex };

// ── Nearest point ────────────────────────────────────────────────────────────

/**
 * Returns the index of the closest point in `lat`/`lon` to the click
 * coordinates using squared distance in degrees. Longitude distance is
 * computed as the minimum of the direct and wrap-around paths so grids
 * stored in [0, 360] match clicks returned in [-180, 180].
 * Exported for testing.
 */
export function findNearestPointIndex(
  lat: Float32Array,
  lon: Float32Array,
  clickLat: number,
  clickLon: number,
): number {
  let best = 0;
  let bestDist = Infinity;
  for (let i = 0; i < lat.length; i++) {
    const dlat = lat[i] - clickLat;
    const dlon = ((lon[i] - clickLon + 540) % 360) - 180;
    const dist = dlat * dlat + dlon * dlon;
    if (dist < bestDist) {
      bestDist = dist;
      best = i;
    }
  }
  return best;
}

// ── Time series fetch ────────────────────────────────────────────────────────

/**
 * Decodes each animation frame at `pointIndex` and returns the value series.
 * Frames are decoded sequentially to respect remote concurrency limits.
 * Once `signal` is aborted, no further frame is decoded.
 */
export async function fetchTimeSeries(
  viewer: Tensoscope,
  fileIndex: FileIndex,
  coordinates: CoordinateData,
  frames: AnimationFrame[],
  pointIndex: number,
  selectedLevel: number | null,
  signal?: AbortSignal,
): Promise<TimeSeriesEntry[]> {
  const results: TimeSeriesEntry[] = [];
  const coordLength = coordinates.lat.length;

  for (const frame of frames) {
    if (signal?.aborted) break;
    const varInfo = fileIndex.variables.find(
      (v) => v.msgIndex === frame.msgIdx && v.objIndex === frame.objIdx,
    );
    const shape = varInfo?.shape ?? [];
    const sliceDim = decideSliceDim(shape, coordLength);

    let field: DecodedField;
    if (sliceDim >= 0) {
      const sliceIdx = varInfo ? levelSliceIndex(varInfo, coordLength, selectedLevel) : 0;
      field = await viewer.decodeFieldSlice(frame.msgIdx, frame.objIdx, sliceDim, sliceIdx);
    } else {
      field = await viewer.decodeField(frame.msgIdx, frame.objIdx);
    }

    const value = field.data[pointIndex];
    if (!Number.isNaN(value)) {
      results.push({ step: frame.step, label: frame.label, value });
    }
  }
  return results;
}

// ── Hook ─────────────────────────────────────────────────────────────────────

export interface UsePointInspectionParams {
  point: ClickPoint | null;
  coordinates: CoordinateData | null;
  fieldData: Float32Array | null;
  viewer: Tensoscope | null;
  fileIndex: FileIndex | null;
  frames: AnimationFrame[];
  selectedLevel: number | null;
}

export function usePointInspection(params: UsePointInspectionParams): InspectionData | null {
  const { point, coordinates, fieldData, viewer, fileIndex, frames, selectedLevel } = params;

  const nearest = useMemo(() => {
    if (!point || !coordinates || coordinates.lat.length === 0) return null;
    const pointIndex = findNearestPointIndex(
      coordinates.lat,
      coordinates.lon,
      point.lat,
      point.lon,
    );
    const rawLon = coordinates.lon[pointIndex];
    return {
      pointIndex,
      pointLat: coordinates.lat[pointIndex],
      pointLon: rawLon > 180 ? rawLon - 360 : rawLon < -180 ? rawLon + 360 : rawLon,
    };
  }, [point, coordinates]);

  const hasSeries = frames.length > 1;

  // What the time series is decoded from. The displayed field is not part of
  // it: each animation step changes that field but not the series.
  const request = useMemo(() => {
    if (!hasSeries || !nearest || !coordinates || !viewer || !fileIndex) return null;
    return { nearest, coordinates, viewer, fileIndex, frames, selectedLevel };
  }, [hasSeries, nearest, coordinates, viewer, fileIndex, frames, selectedLevel]);

  const [series, setSeries] = useState<
    { request: typeof request; entries: TimeSeriesEntry[] } | null
  >(null);

  useEffect(() => {
    if (!request) return;
    const abort = new AbortController();
    const finish = (entries: TimeSeriesEntry[]) => {
      if (!abort.signal.aborted) setSeries({ request, entries });
    };
    fetchTimeSeries(
      request.viewer,
      request.fileIndex,
      request.coordinates,
      request.frames,
      request.nearest.pointIndex,
      request.selectedLevel,
      abort.signal,
    )
      .then(finish)
      .catch(() => finish([]));
    return () => { abort.abort(); };
  }, [request]);

  return useMemo(() => {
    if (!nearest) return null;
    const { pointIndex, pointLat, pointLon } = nearest;
    if (!hasSeries) {
      const raw = fieldData ? fieldData[pointIndex] : NaN;
      const singleValue = Number.isNaN(raw) ? null : raw;
      return { pointLat, pointLon, entries: [], singleValue, loading: false };
    }
    if (!request) return null;
    // A series decoded for an earlier request is never shown for this one.
    const current = series?.request === request;
    return {
      pointLat,
      pointLon,
      entries: current ? series.entries : [],
      singleValue: null,
      loading: !current,
    };
  }, [nearest, hasSeries, fieldData, request, series]);
}

/**
 * Where the inspected point is, for the map's marker. The same object until the
 * point moves: the map reports the marker's screen position whenever it gets a
 * new one, and that report renders the app again.
 */
export function useSelectedPoint(
  result: Pick<InspectionData, 'pointLat' | 'pointLon'> | null,
): { lat: number; lon: number } | null {
  const lat = result?.pointLat;
  const lon = result?.pointLon;
  return useMemo(
    () => (lat === undefined || lon === undefined ? null : { lat, lon }),
    [lat, lon],
  );
}
