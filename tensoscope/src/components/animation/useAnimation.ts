/**
 * The animation of the selected parameter. Which step it stands at is not kept
 * here: it is that of the object selected in the store, however it was selected.
 */

import { useAppStore, decodeFrame, levelFrame } from '../../store/useAppStore';
import { getFrameCache } from '../../tensogram/frameCache';
import { getMars, getMarsLevel } from '../file-browser/groupByParam';
import { useAnimationPlayer } from './useAnimationPlayer';
import { frameIndexOf, useAnimationSequence } from './useAnimationSequence';

const frameIsLoading = () => useAppStore.getState().frameLoading;

export function useAnimation() {
  const fileIndex = useAppStore((s) => s.fileIndex);
  const selectedObject = useAppStore((s) => s.selectedObject);
  const selectedLevel = useAppStore((s) => s.selectedLevel);
  const selectField = useAppStore((s) => s.selectField);

  const selectedVar = fileIndex?.variables.find(
    (v) => v.msgIndex === selectedObject?.msgIdx && v.objIndex === selectedObject.objIdx,
  );
  const mars = selectedVar ? getMars(selectedVar) : undefined;

  // `mars.param` is a string or a GRIB integer code; it is compared as it is.
  // Without a chosen level, the animation stays on that of the selected object.
  const frames = useAnimationSequence(
    fileIndex,
    mars?.param ?? null,
    selectedLevel ?? (mars ? getMarsLevel(mars) : null),
  );

  const handleFrameChange = (index: number) => {
    const frame = frames[index];
    if (!frame) return;
    selectField(frame.msgIdx, frame.objIdx);
    // The prefetch decodes from the file and at the level of this moment.
    const { viewer, fileIndex, selectedLevel } = useAppStore.getState();
    if (!viewer || !fileIndex) return;
    getFrameCache()?.prefetch(
      frames,
      index,
      (next) => levelFrame(fileIndex, next.msgIdx, next.objIdx, selectedLevel),
      (ref) => decodeFrame(viewer, fileIndex, ref),
    );
  };

  const player = useAnimationPlayer(
    frames.length,
    frameIndexOf(frames, fileIndex, selectedObject),
    handleFrameChange,
    frameIsLoading,
  );

  return { frames, player };
}
