/** Global application state managed via Zustand. */

import { create } from 'zustand';
import { Tensoscope } from '../tensogram';
import type { FileIndex, CoordinateData, ObjectInfo } from '../tensogram';
import { getAutoStyle } from '../components/map/autoStyles';
import type { CustomStop } from '../components/map/colormaps';
import { getFrameCache, initFrameCache } from '../tensogram/frameCache';
import type { CachedFrame, FrameRef } from '../tensogram/frameCache';
import { latest } from './latest';
import { getPackedLevels } from '../components/file-browser/groupByParam';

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

/** The position of `selectedLevel` in `levels`; 0 when it is not in them. */
export function buildLevelSliceIndex(
  selectedLevel: number | null,
  levels: number[] | undefined,
): number {
  if (selectedLevel == null || !levels) return 0;
  const idx = levels.indexOf(selectedLevel);
  return idx >= 0 ? idx : 0;
}

/**
 * The slice of a packed field that shows `selectedLevel`, among the levels the
 * sidebar offers for it: named ones (`anemoi.levels`) or else numbers.
 */
export function levelSliceIndex(
  variable: ObjectInfo,
  coordLength: number,
  selectedLevel: number | null,
): number {
  return buildLevelSliceIndex(selectedLevel, getPackedLevels(variable, coordLength) ?? undefined);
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
  // A field with one dimension looks the same at every level.
  const packed = (findVariable(fileIndex, msgIdx, objIdx)?.shape.length ?? 0) > 1;
  return { msgIdx, objIdx, dim: null, level: packed ? selectedLevel : null };
}

/** Decode a frame and the coordinates that go with it. */
export async function decodeFrame(
  viewer: Tensoscope,
  fileIndex: FileIndex,
  ref: FrameRef,
): Promise<CachedFrame> {
  const coordinates = await viewer.fetchCoordinates(ref.msgIdx);
  const variable = findVariable(fileIndex, ref.msgIdx, ref.objIdx);
  const shape = variable?.shape ?? [];
  const coordLength = coordinates?.lat.length ?? 0;
  const dim = ref.dim ?? decideSliceDim(shape, coordLength);
  let idx = 0;
  if (ref.dim !== null) idx = ref.idx;
  else if (variable) idx = levelSliceIndex(variable, coordLength, ref.level);
  const result = dim >= 0
    ? await viewer.decodeFieldSlice(ref.msgIdx, ref.objIdx, dim, idx)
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

function parameterOf(variable: ObjectInfo | undefined) {
  const mars = variable?.metadata?.mars as Record<string, unknown> | undefined;
  return (mars?.param as string | number | undefined) ?? variable?.name;
}

/** The store's state for a decoded frame of a parameter, with its colours. */
function frameState(
  frame: CachedFrame,
  marsParam: string | number | undefined,
  previous: Pick<AppState, 'colorScale' | 'colorScaleLocked' | 'colorScaleParam'>,
): Partial<AppState> {
  const { colorScale, colorScaleLocked, colorScaleParam } = previous;
  const style = getAutoStyle(marsParam);

  let newColorScale: ColorScaleConfig;
  let nextLocked: boolean;

  if (marsParam !== colorScaleParam) {
    // New param: apply auto-style and clear any user lock.
    newColorScale = style
      ? { ...DEFAULT_COLOR_SCALE, palette: style.palette, min: style.min, max: style.max, logScale: false, nativeUnits: style.units, displayUnit: style.units }
      : { ...colorScale, min: frame.stats.min, max: frame.stats.max, nativeUnits: '', displayUnit: '' };
    nextLocked = false;
  } else if (colorScaleLocked) {
    // Same param, user has customised: preserve their settings.
    newColorScale = colorScale;
    nextLocked = true;
  } else {
    // Same param, auto mode: keep fixed auto-style range or auto-scale data range.
    newColorScale = style
      ? colorScale
      : { ...colorScale, min: frame.stats.min, max: frame.stats.max };
    nextLocked = false;
  }

  // Data and coords go together so consumers never see a field decoded against
  // one message paired with coords from another.
  return {
    frameLoading: false,
    fieldData: frame.data,
    fieldShape: frame.shape,
    fieldStats: frame.stats,
    coordinates: frame.coordinates,
    colorScale: newColorScale,
    colorScaleLocked: nextLocked,
    colorScaleParam: marsParam,
  };
}

/**
 * Open a file and show its first field.
 *
 * The file and its first field replace the shown ones together. A file without
 * a field, or whose first field cannot be read, is refused and closed, and the
 * shown file stays. With no file shown, a file with a damaged first field is
 * opened all the same, so that its other fields can be selected.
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
  // The file being opened, until it replaces the shown one.
  let candidate: Tensoscope | null = null;
  try {
    candidate = await create();
    const index = await candidate.buildIndex();
    const first = index.variables[0];
    if (!first) throw new Error('No field to show: the file is empty or not a Tensogram file');

    const ref = levelFrame(index, first.msgIndex, first.objIndex, null);
    let frame: CachedFrame | null = null;
    let failure: string | null = null;
    try {
      frame = await decodeFrame(candidate, index, ref);
    } catch (err) {
      if (get().viewer) throw err;
      failure = String(err);
    }
    if (!isCurrent()) return;

    startSelection();
    get().viewer?.close();
    const frameCache = initFrameCache(isRemote);
    const selection = { msgIdx: first.msgIndex, objIdx: first.objIndex };
    shownSelection = null;
    let shown: Partial<AppState> = {
      coordinates: null,
      fieldData: null,
      fieldShape: [],
      fieldStats: null,
      frameLoading: false,
      colorScaleLocked: false,
      colorScaleParam: undefined,
    };
    if (frame) {
      frameCache.put(ref, frame);
      frameCache.show(ref);
      shownSelection = selection;
      shown = frameState(frame, parameterOf(first), {
        colorScale: get().colorScale,
        colorScaleLocked: false,
        colorScaleParam: undefined,
      });
    }
    set({
      ...shown,
      viewer: candidate,
      fileIndex: index,
      selectedObject: selection,
      selectedLevel: null,
      error: failure,
    });
    candidate = null;
  } catch (err) {
    if (isCurrent()) set({ error: String(err) });
  } finally {
    candidate?.close();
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
      const ref: FrameRef = slice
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

      shownSelection = selection;
      frameCache?.show(ref);
      // The colour settings are read now: the user may have changed them
      // while the frame was decoding.
      set(frameState(frame, parameterOf(findVariable(fileIndex, msgIdx, objIdx)), get()));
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
