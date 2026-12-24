import { useCallback, useEffect, useRef, useState } from 'react';

export interface AnimationPlayerState {
  isPlaying: boolean;
  currentFrameIndex: number;
  speed: number;
  play: () => void;
  pause: () => void;
  stop: () => void;
  setSpeed: (fps: number) => void;
  setFrame: (index: number) => void;
}

const neverLoading = () => false;

/**
 * Manages play/pause/stop state and a setInterval-based timer.
 *
 * The player keeps no current frame: the parent says which one it is at, and
 * `onFrameChange` asks the parent to go to another. Playback loops back to
 * frame 0 when the end is reached.
 *
 * While `isLoading` says that the current frame is still on its way, playback
 * stays on it: a frame that the next tick replaces is never shown.
 */
export function useAnimationPlayer(
  totalFrames: number,
  currentFrameIndex: number,
  onFrameChange: (index: number) => void,
  isLoading: () => boolean = neverLoading,
): AnimationPlayerState {
  const [isPlaying, setIsPlaying] = useState(false);
  const [speed, setSpeedState] = useState(2); // fps

  // Refs so that the interval sees the latest values without restarting.
  const onFrameChangeRef = useRef(onFrameChange);
  const currentRef = useRef(currentFrameIndex);
  useEffect(() => {
    onFrameChangeRef.current = onFrameChange;
    currentRef.current = currentFrameIndex;
  }, [onFrameChange, currentFrameIndex]);

  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const clearTimer = () => {
    if (intervalRef.current !== null) {
      clearInterval(intervalRef.current);
      intervalRef.current = null;
    }
  };

  // Start/restart the interval whenever isPlaying or speed changes
  useEffect(() => {
    if (!isPlaying || totalFrames === 0) {
      clearTimer();
      return;
    }

    intervalRef.current = setInterval(() => {
      if (isLoading()) return;
      onFrameChangeRef.current((currentRef.current + 1) % totalFrames);
    }, 1000 / speed);

    return clearTimer;
  }, [isPlaying, speed, totalFrames, isLoading]);

  const play = useCallback(() => {
    if (totalFrames > 0) setIsPlaying(true);
  }, [totalFrames]);

  const pause = useCallback(() => {
    setIsPlaying(false);
  }, []);

  const stop = useCallback(() => {
    setIsPlaying(false);
    onFrameChangeRef.current(0);
  }, []);

  const setSpeed = useCallback((fps: number) => {
    setSpeedState(fps);
  }, []);

  const setFrame = useCallback((index: number) => {
    onFrameChangeRef.current(index);
  }, []);

  return { isPlaying, currentFrameIndex, speed, play, pause, stop, setSpeed, setFrame };
}
