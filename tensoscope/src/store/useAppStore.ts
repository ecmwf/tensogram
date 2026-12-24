/** Global application state managed via Zustand. */

import { create } from 'zustand';
import { Tensoscope } from '../tensogram';
import type { FileIndex, CoordinateData } from '../tensogram';
import { getAutoStyle } from '../components/map/autoStyles';
import type { CustomStop } from '../components/map/colormaps';
import { getFrameCache, initFrameCache } from '../tensogram/frameCache';
import type { CachedFrame, FrameRef } from '../tensogram/frameCache';
import { latest } from './latest';

/**
 * Decide which axis of a field to slice down to 2-D before rendering.
 *
 * `coordLength` is the length of the per-point (meshgridded) lat array
 * Tensoscope caches; it equals the flattened spatial grid size.
 *
 * Three cases, in order:
 *
 *  - `total === coordLength` — the field IS the spatial grid (e.g.
 *    `[nLat, nLon]` meshed, or `[nSpatial]` already flattened).  No
 *    slicing; the renderer consumes the full tensor.
 *  - `total` is a positive integer multiple of `coordLength` — one
 *    or more leading "level-like" dims stack the spatial grid.  Slice
 *    dim 0 (matches both `[N_lev, nLat, nLon]` and `[N_lev, nSpatial]`).
 *  - Otherwise — shape and coords do not fit together.  Decode the
 *    full tensor as best-effort; rendering will fail further
 *    downstream if the mismatch is real.
 *
 * Exported for unit testing.  @internal
 */
export function decideSliceDim(shape: readonly number[], coordLength: number): number {
  if (coordLength <= 0 || shape.length === 0) return -1;
  let total = 1;
  for (const s of shape) total *= s;
  if (total === coordLength) return -1;
  if (total > coordLength && total % coordLength === 0) return 0;
  return -1;
}

/**
 * The index along the level dimension that `selectedLevel` asks for, from the
 * `anemoi.levels` metadata when available; 0 otherwise.  Exported for testing.
 */
export function buildLevelSliceIndex(
  selectedLevel: number | null,
  anemoiLevels: number[] | undefined,
): number {
  if (selectedLevel == null || !anemoiLevels) return 0;
  const idx = anemoiLevels.indexOf(selectedLevel);
  return idx >= 0 ? idx : 0;
}

function findVariable(fileIndex: FileIndex, msgIdx: number, objIdx: number) {
  return fileIndex.variables.find((v) => v.msgIndex === msgIdx && v.objIndex === objIdx);
}

/** What to decode to show an object at the selected level. */
export function levelFrame(
  fileIndex: FileIndex,
  msgIdx: number,
  objIdx: number,
  selectedLevel: number | null,
): FrameRef {
  const anemoi = findVariable(fileIndex, msgIdx, objIdx)?.metadata?.anemoi as
    Record<string, unknown> | undefined;
  const levels = anemoi?.levels as number[] | undefined;
  return { msgIdx, objIdx, dim: null, idx: buildLevelSliceIndex(selectedLevel, levels) };
}

/** Decode a frame and the coordinates that go with it. */
export async function decodeFrame(
  viewer: Tensoscope,
  fileIndex: FileIndex,
  ref: FrameRef,
): Promise<CachedFrame> {
  const coordinates = await viewer.fetchCoordinates(ref.msgIdx);
  const shape = findVariable(fileIndex, ref.msgIdx, ref.objIdx)?.shape ?? [];
  const dim = ref.dim ?? decideSliceDim(shape, coordinates?.lat.length ?? 0);
  const result = dim >= 0
    ? await viewer.decodeFieldSlice(ref.msgIdx, ref.objIdx, dim, ref.idx)
    : await viewer.decodeField(ref.msgIdx, ref.objIdx);
  return { data: result.data, coordinates, stats: result.stats, shape };
}

export interface FieldStats {
  min: number;
  max: number;
  mean: number;
  std: number;
}

export interface ColorScaleConfig {
  min: number;
  max: number;
  palette: string;
  logScale: boolean;
  paletteReversed: boolean;
  customStops: CustomStop[];
  nativeUnits: string;
  displayUnit: string;
}

interface AppState {
  viewer: Tensoscope | null;
  fileIndex: FileIndex | null;
  selectedObject: { msgIdx: number; objIdx: number } | null;
  selectedLevel: number | null;
  fieldData: Float32Array | null;
  fieldShape: number[];
  fieldStats: FieldStats | null;
  coordinates: CoordinateData | null;
  colorScale: ColorScaleConfig;
  colorScaleLocked: boolean;
  colorScaleParam: string | number | undefined;
  loading: boolean;
  frameLoading: boolean;
  error: string | null;

  openLocalFile: (file: File) => Promise<void>;
  openUrl: (url: string) => Promise<void>;
  /** `slice` picks an index along one dimension instead of the selected level. */
  selectField: (msgIdx: number, objIdx: number, slice?: { dim: number; idx: number }) => Promise<void>;
  setSelectedLevel: (level: number | null) => void;
  fetchSlice: (dim: number, idx: number) => Promise<void>;
  setColorScale: (config: Partial<ColorScaleConfig>) => void;
}

const DEFAULT_COLOR_SCALE: ColorScaleConfig = {
  min: 0,
  max: 1,
  palette: 'viridis',
  logScale: false,
  paletteReversed: false,
  customStops: [{ pos: 0, color: '#000000' }, { pos: 1, color: '#ffffff' }],
  nativeUnits: '',
  displayUnit: '',
};

// Selections (`selectField`, `fetchSlice`) and file opens end in any order.
// Only the latest of each may publish, and a newly opened file also drops the
// selections of the previous one.
const startSelection = latest();
const startOpening = latest();
let opening = false;
/** The selection whose field is on screen. */
let shownSelection: AppState['selectedObject'] = null;

/**
 * Open a file and show its first field.
 *
 * The previous file stays usable until the new one is ready.  `coordinates` is
 * left null here — `selectField` fetches the coords for the specific message it
 * is decoding and sets them atomically with `fieldData`, so the store's
 * coordinates slot consistently means "coords for the currently-decoded field".
 * Heterogeneous multi-message files (different grids per message) would
 * otherwise keep msg-0's coords forever.
 */
async function openFile(
  create: () => Promise<Tensoscope>,
  isRemote: boolean,
  set: (partial: Partial<AppState>) => void,
  get: () => AppState,
) {
  const isCurrent = startOpening();
  opening = true;
  set({ loading: true, error: null });
  try {
    const viewer = await create();
    const index = await viewer.buildIndex();
    if (!isCurrent()) {
      viewer.close();
      return;
    }
    startSelection();
    get().viewer?.close();
    initFrameCache(isRemote);
    set({
      viewer,
      fileIndex: index,
      coordinates: null,
      selectedObject: null,
      selectedLevel: null,
      fieldData: null,
      fieldShape: [],
      fieldStats: null,
      colorScaleLocked: false,
      colorScaleParam: undefined,
      frameLoading: false,
      error: null,
    });
    const first = index.variables[0];
    if (first) await get().selectField(first.msgIndex, first.objIndex);
  } catch (err) {
    if (isCurrent()) set({ error: String(err) });
  } finally {
    if (isCurrent()) {
      opening = false;
      set({ loading: false });
    }
  }
}

export const useAppStore = create<AppState>((set, get) => ({
  viewer: null,
  fileIndex: null,
  selectedObject: null,
  selectedLevel: null,
  fieldData: null,
  fieldShape: [],
  fieldStats: null,
  coordinates: null,
  colorScale: DEFAULT_COLOR_SCALE,
  colorScaleLocked: false,
  colorScaleParam: undefined,
  loading: false,
  frameLoading: false,
  error: null,

  openLocalFile: (file: File) => openFile(() => Tensoscope.fromFile(file), false, set, get),

  openUrl: (url: string) => openFile(() => Tensoscope.fromUrl(url), true, set, get),

  selectField: async (msgIdx, objIdx, slice) => {
    const { viewer, fileIndex, selectedLevel } = get();
    if (!viewer || !fileIndex) return;

    const isCurrent = startSelection();
    const selection = { msgIdx, objIdx };
    // `loading` is also released here for a slice this selection drops.
    set({ error: null, selectedObject: selection, loading: opening });

    try {
      const varInfo = findVariable(fileIndex, msgIdx, objIdx);
      const mars = varInfo?.metadata?.mars as Record<string, unknown> | undefined;
      const marsParam = (mars?.param as string | number | undefined) ?? varInfo?.name;
      const style = getAutoStyle(marsParam);

      const ref = slice
        ? { msgIdx, objIdx, ...slice }
        : levelFrame(fileIndex, msgIdx, objIdx, selectedLevel);
      const frameCache = getFrameCache();
      let frame = frameCache?.get(ref);

      if (!frame) {
        set({ frameLoading: true });
        // Yield to prevent WASM from blocking the main thread during decode.
        await new Promise<void>((resolve) => setTimeout(resolve, 0));
        if (!isCurrent()) return;

        frame = await decodeFrame(viewer, fileIndex, ref);
        frameCache?.put(ref, frame);
        if (!isCurrent()) return;
      }

      // Re-read lock state after the async decode — user may have changed it.
      const { colorScaleLocked, colorScaleParam } = get();
      const paramChanged = marsParam !== colorScaleParam;

      let newColorScale: ColorScaleConfig;
      let nextLocked: boolean;

      if (paramChanged) {
        // New param: apply auto-style and clear any user lock.
        newColorScale = style
          ? { ...DEFAULT_COLOR_SCALE, palette: style.palette, min: style.min, max: style.max, logScale: false, nativeUnits: style.units, displayUnit: style.units }
          : { ...get().colorScale, min: frame.stats.min, max: frame.stats.max, nativeUnits: '', displayUnit: '' };
        nextLocked = false;
      } else if (colorScaleLocked) {
        // Same param, user has customised: preserve their settings.
        newColorScale = get().colorScale;
        nextLocked = true;
      } else {
        // Same param, auto mode: keep fixed auto-style range or auto-scale data range.
        newColorScale = style
          ? get().colorScale
          : { ...get().colorScale, min: frame.stats.min, max: frame.stats.max };
        nextLocked = false;
      }

      // Commit data and coords together so consumers never see a field
      // decoded against one message paired with coords from another.
      shownSelection = selection;
      set({
        frameLoading: false,
        fieldData: frame.data,
        fieldShape: frame.shape,
        fieldStats: frame.stats,
        coordinates: frame.coordinates,
        colorScale: newColorScale,
        colorScaleLocked: nextLocked,
        colorScaleParam: marsParam,
      });
    } catch (err) {
      if (isCurrent()) set({ frameLoading: false, error: String(err) });
    }
  },

  setSelectedLevel: (level: number | null) => {
    set({ selectedLevel: level });
  },

  fetchSlice: async (dim: number, idx: number) => {
    const { viewer, selectedObject } = get();
    if (!viewer || !selectedObject) return;
    // The selected object is not on screen yet, so its grid and colours are not
    // either: load all of it, with this slice.
    if (selectedObject !== shownSelection) {
      return get().selectField(selectedObject.msgIdx, selectedObject.objIdx, { dim, idx });
    }
    const isCurrent = startSelection();
    set({ loading: true, error: null });
    await new Promise<void>((resolve) => setTimeout(resolve, 0));
    if (!isCurrent()) return;
    try {
      const result = await viewer.decodeFieldSlice(
        selectedObject.msgIdx,
        selectedObject.objIdx,
        dim,
        idx,
      );
      if (!isCurrent()) return;
      set({
        fieldData: result.data,
        // Keep original fieldShape so DimensionBrowser stays visible
        fieldStats: result.stats,
        loading: opening,
      });
    } catch (err) {
      if (isCurrent()) set({ loading: opening, error: String(err) });
    }
  },

  setColorScale: (config: Partial<ColorScaleConfig>) => {
    set((state) => ({
      colorScale: { ...state.colorScale, ...config },
      colorScaleLocked: true,
    }));
  },
}));
