/**
 * Unit tests for MikroFun's 5-step capture/model status HUD, always-visible Live Status Pill,
 * background preload & parallel Lyrics+Capture steps, circular accuracy/pitch cues,
 * Apple Music Sing 60 fps word fill math, and GitHub Pages relative asset resolution.
 */

import { describe, expect, it } from 'vitest';
import type { FrameScoreResult, LyricLine, LyricWord, ModelLoadProgress, SessionScoreState } from '../types/karaoke';
import {
  classifyLineVisualState,
  computeWordFillPercent,
  resolveLyricsWindowState,
} from './lyricsOverlay';
import {
  buildPipelineSteps,
  computeSessionAccuracyPercent,
  deriveCaptureHudViewModel,
  deriveLiveStatusPill,
  derivePitchCue,
  formatModelLoadStats,
  resolveCaptureStageStep,
  type CaptureStatusViewInput,
} from './statusFormatter';

function makeSnapshot(overrides: Partial<CaptureStatusViewInput> = {}): CaptureStatusViewInput {
  return {
    active: true,
    status: 'buffering-initial',
    message: '',
    capturedSec: 6.4,
    separatedSec: 0,
    bufferAheadSec: 0,
    targetInitialBufferSec: 10.0,
    pendingChunks: 0,
    modelId: 'mdx-voc-ft-webgpu',
    isPreviewDsp: false,
    ...overrides,
  };
}

describe('Model loading progress display (downloading, compiling, ready)', () => {
  it('formats known-size download MB, percent, and execution provider cleanly', () => {
    const progress: ModelLoadProgress = {
      phase: 'downloading',
      loadedBytes: Math.round(24.3 * 1024 * 1024),
      totalBytes: Math.round(63.7 * 1024 * 1024),
      percent: 38,
      executionProvider: 'webgpu',
      message: 'Downloading vocal-removal model… 24.3 / 63.7 MB (38%)',
    };

    expect(formatModelLoadStats(progress)).toBe('Downloaded 24.3 / 63.7 MB (38%) · WebGPU');

    const hud = deriveCaptureHudViewModel(
      makeSnapshot({
        status: 'loading-model',
        stageStep: 2,
        modelProgress: progress,
      }),
    );
    expect(hud.visible).toBe(true);
    expect(hud.progressPercent).toBe(38);
    expect(hud.indeterminate).toBe(false);
    expect(hud.modelBadgeText).toBe('mdx-voc-ft-webgpu · WebGPU');
    expect(hud.modelBadgeTone).toBe('emerald');
    expect(hud.steps[0]?.state).toBe('done');
    expect(hud.steps[1]?.state).toBe('active');
    expect(hud.steps[2]?.state).toBe('pending');
  });

  it('uses indeterminate pulse when totalBytes is unknown or while compiling WebGPU', () => {
    const unknownSize: ModelLoadProgress = {
      phase: 'downloading',
      loadedBytes: Math.round(12.5 * 1024 * 1024),
      message: 'Downloading vocal-removal model… 12.5 MB',
    };
    const dlHud = deriveCaptureHudViewModel(
      makeSnapshot({ status: 'loading-model', modelProgress: unknownSize }),
    );
    expect(dlHud.indeterminate).toBe(true);
    expect(dlHud.statsText).toBe('Downloaded 12.5 MB');

    const compiling: ModelLoadProgress = {
      phase: 'compiling',
      loadedBytes: Math.round(63.7 * 1024 * 1024),
      totalBytes: Math.round(63.7 * 1024 * 1024),
      percent: 100,
      executionProvider: 'webgpu',
      message: 'Compiling WebGPU shaders…',
    };
    const compileHud = deriveCaptureHudViewModel(
      makeSnapshot({ status: 'loading-model', modelProgress: compiling }),
    );
    expect(compileHud.indeterminate).toBe(true);
    expect(compileHud.progressPercent).toBe(100);
    expect(compileHud.statsText).toBe('Compiling model session · WebGPU');
  });
});

describe('5-step rolling capture progression, preloaded model & parallel Lyrics + Capture', () => {
  it('resolves all 5 steps honestly across Lyrics, AI Model, Capture, Separate, and Sync / Live', () => {
    expect(resolveCaptureStageStep('requesting-tab', 1)).toBe(1);
    expect(resolveCaptureStageStep('loading-model')).toBe(2);
    expect(resolveCaptureStageStep('buffering-initial', undefined, { pendingChunks: 0, separatedSec: 0 })).toBe(3);
    expect(resolveCaptureStageStep('buffering-initial', undefined, { pendingChunks: 1, separatedSec: 0 })).toBe(4);
    expect(resolveCaptureStageStep('buffering-initial', undefined, { pendingChunks: 0, separatedSec: 8.0 })).toBe(4);
    expect(resolveCaptureStageStep('streaming')).toBe(5);
  });

  it('marks AI Model done when preloaded while Lyrics and Capture run in parallel', () => {
    const steps = buildPipelineSteps(3, { modelReady: true, lyricsReady: false });
    expect(steps.map((s) => `${s.label}:${s.state}`)).toEqual([
      '1. Lyrics:active',
      '2. AI Model:done',
      '3. Capture:active',
      '4. Separate:pending',
      '5. Sync / Live:pending',
    ]);

    const hud = deriveCaptureHudViewModel(
      makeSnapshot({
        status: 'requesting-tab',
        stageStep: 3,
        modelReady: true,
        lyricsReady: false,
      }),
    );
    expect(hud.steps[0]?.state).toBe('active');
    expect(hud.steps[1]?.state).toBe('done');
    expect(hud.steps[2]?.state).toBe('active');
    expect(hud.steps[3]?.state).toBe('pending');
    expect(hud.steps[4]?.state).toBe('pending');
  });

  it('transitions cleanly through Step 4 Separate to Step 5 Sync / Live', () => {
    const sepHud = deriveCaptureHudViewModel(
      makeSnapshot({
        status: 'buffering-initial',
        capturedSec: 8.2,
        separatedSec: 4.0,
        pendingChunks: 1,
        modelReady: true,
        lyricsReady: true,
      }),
    );
    expect(sepHud.stageStep).toBe(4);
    expect(sepHud.steps[3]?.state).toBe('active');
    expect(sepHud.message).toContain('Separating vocals');

    const liveHud = deriveCaptureHudViewModel(
      makeSnapshot({
        status: 'streaming',
        capturedSec: 22.0,
        separatedSec: 18.5,
        bufferAheadSec: 9.2,
        pendingChunks: 0,
        modelReady: true,
        lyricsReady: true,
      }),
    );
    expect(liveHud.stageStep).toBe(5);
    expect(liveHud.steps[4]?.state).toBe('active');
    expect(liveHud.progressPercent).toBe(100);
    expect(liveHud.message).toBe('YouTube playing · Live karaoke (18.5s separated · 9.2s ahead)');
  });
});

describe('Always-visible Live Status Pill states', () => {
  it('reflects background model preload quietly when idle without blocking playback', () => {
    const preloading = deriveLiveStatusPill({
      capture: null,
      isPlaying: false,
      isLoadingTrack: false,
      hasStartedPlayback: false,
      ytStatus: 'idle',
      backgroundModel: {
        progress: {
          phase: 'downloading',
          loadedBytes: 26 * 1024 * 1024,
          totalBytes: 62 * 1024 * 1024,
          percent: 42,
          executionProvider: 'webgpu',
          message: 'Downloading…',
        },
        ready: false,
        provider: 'webgpu',
        isPreviewDsp: false,
      },
    });
    expect(preloading).toEqual({ label: 'Preloading AI Model · 42%', tone: 'amber', pulse: true });

    const readyGpu = deriveLiveStatusPill({
      capture: null,
      isPlaying: false,
      isLoadingTrack: false,
      hasStartedPlayback: false,
      ytStatus: 'idle',
      backgroundModel: {
        progress: null,
        ready: true,
        provider: 'webgpu',
        isPreviewDsp: false,
      },
    });
    expect(readyGpu).toEqual({ label: 'AI Ready · WebGPU', tone: 'emerald', pulse: false });

    const readyDsp = deriveLiveStatusPill({
      capture: null,
      isPlaying: false,
      isLoadingTrack: false,
      hasStartedPlayback: false,
      ytStatus: 'idle',
      backgroundModel: {
        progress: null,
        ready: true,
        provider: 'dsp',
        isPreviewDsp: true,
      },
    });
    expect(readyDsp).toEqual({ label: 'Preview DSP Ready', tone: 'emerald', pulse: false });
  });

  it('reflects active model loading, compiling, buffering, and live rolling capture', () => {
    expect(
      deriveLiveStatusPill({
        capture: makeSnapshot({
          status: 'loading-model',
          modelProgress: { phase: 'downloading', loadedBytes: 100, percent: 38, message: '' },
        }),
        isPlaying: false,
        isLoadingTrack: false,
        hasStartedPlayback: false,
        ytStatus: 'idle',
      }),
    ).toEqual({ label: 'Loading AI Model · 38%', tone: 'amber', pulse: true });

    expect(
      deriveLiveStatusPill({
        capture: makeSnapshot({
          status: 'loading-model',
          modelProgress: { phase: 'compiling', loadedBytes: 100, executionProvider: 'webgpu', message: '' },
        }),
        isPlaying: false,
        isLoadingTrack: false,
        hasStartedPlayback: false,
        ytStatus: 'idle',
      }),
    ).toEqual({ label: 'Compiling WebGPU…', tone: 'amber', pulse: true });

    expect(
      deriveLiveStatusPill({
        capture: makeSnapshot({ status: 'buffering-initial', capturedSec: 6.4, targetInitialBufferSec: 10 }),
        isPlaying: false,
        isLoadingTrack: false,
        hasStartedPlayback: false,
        ytStatus: 'idle',
      }),
    ).toEqual({ label: 'YouTube Playing · Buffering 6.4s / 10s', tone: 'violet', pulse: true });

    expect(
      deriveLiveStatusPill({
        capture: makeSnapshot({ status: 'streaming', separatedSec: 42.1, bufferAheadSec: 9.2 }),
        isPlaying: true,
        isLoadingTrack: false,
        hasStartedPlayback: true,
        ytStatus: 'playing',
      }),
    ).toEqual({ label: 'YouTube Playing · AI Live · 9.2s ahead', tone: 'emerald', pulse: true });

    const singleTabRecording = makeSnapshot({
      status: 'buffering-initial',
      capturedSec: 24,
      separatedSec: 16,
      pendingChunks: 1,
      totalDurationSec: 110,
      ytRecordingStatus: 'playing',
    });
    expect(
      deriveLiveStatusPill({
        capture: singleTabRecording,
        isPlaying: false,
        isLoadingTrack: false,
        hasStartedPlayback: false,
        ytStatus: 'playing',
      }),
    ).toEqual({
      label: 'Recording YouTube · 0:24 / 1:50 · Separating Vocals…',
      tone: 'sky',
      pulse: true,
    });
    const recHud = deriveCaptureHudViewModel(singleTabRecording);
    expect(recHud.progressPercent).toBe(22);
    expect(recHud.message).toBe('Recording YouTube · 0:24 / 1:50 · Separating Vocals…');

    expect(
      deriveLiveStatusPill({
        capture: makeSnapshot({
          status: 'paused',
          capturedSec: 24,
          totalDurationSec: 110,
          ytRecordingStatus: 'buffering',
        }),
        isPlaying: false,
        isLoadingTrack: false,
        hasStartedPlayback: false,
        ytStatus: 'buffering',
      }),
    ).toEqual({ label: 'YouTube Buffering…', tone: 'amber', pulse: true });

    expect(
      deriveLiveStatusPill({
        capture: makeSnapshot({
          status: 'paused',
          capturedSec: 24,
          totalDurationSec: 110,
          ytRecordingStatus: 'paused',
        }),
        isPlaying: false,
        isLoadingTrack: false,
        hasStartedPlayback: false,
        ytStatus: 'paused',
      }),
    ).toEqual({ label: 'YouTube Paused — Recording Held', tone: 'amber', pulse: false });
  });

  it('reflects YouTube playback backdrop states (buffering, playing, ambient fallback, paused, ready)', () => {
    expect(
      deriveLiveStatusPill({
        capture: null,
        isPlaying: true,
        isLoadingTrack: false,
        hasStartedPlayback: true,
        ytStatus: 'buffering',
      }),
    ).toEqual({ label: 'YouTube Buffering…', tone: 'amber', pulse: true });

    expect(
      deriveLiveStatusPill({
        capture: null,
        isPlaying: true,
        isLoadingTrack: false,
        hasStartedPlayback: true,
        ytStatus: 'playing',
      }),
    ).toEqual({ label: 'YouTube Video Playing', tone: 'emerald', pulse: true });

    expect(
      deriveLiveStatusPill({
        capture: null,
        isPlaying: true,
        isLoadingTrack: false,
        hasStartedPlayback: true,
        ytStatus: 'ambient-fallback',
      }),
    ).toEqual({ label: 'Playing · Ambient Stage', tone: 'violet', pulse: true });

    expect(
      deriveLiveStatusPill({
        capture: null,
        isPlaying: false,
        isLoadingTrack: false,
        hasStartedPlayback: true,
        ytStatus: 'paused',
      }),
    ).toEqual({ label: 'Paused', tone: 'zinc', pulse: false });

    expect(
      deriveLiveStatusPill({
        capture: null,
        isPlaying: false,
        isLoadingTrack: false,
        hasStartedPlayback: false,
        ytStatus: 'idle',
      }),
    ).toEqual({ label: 'Ready', tone: 'emerald', pulse: false });
  });
});

describe('Apple Music Sing 60 fps word fill, scrolling focus & pitch accuracy helpers', () => {
  it('interpolates progressive left-to-right word fill smoothly from 0% to 100%', () => {
    const word: LyricWord = { word: 'Adana', start: 1.0, end: 2.0 };
    expect(computeWordFillPercent(word, 0.5)).toBe(0);
    expect(computeWordFillPercent(word, 1.0)).toBe(0);
    expect(computeWordFillPercent(word, 1.38)).toBe(38);
    expect(computeWordFillPercent(word, 2.0)).toBe(100);
    expect(computeWordFillPercent(word, 2.8)).toBe(100);
  });

  it('detects >= 3.0s instrumental breaks and classifies visible multi-line slots', () => {
    const lines: readonly LyricLine[] = [
      { start: 4.5, end: 7.0, text: 'Line 1', words: [] },
      { start: 7.4, end: 10.0, text: 'Line 2', words: [] },
      { start: 14.5, end: 17.0, text: 'Line 3', words: [] },
    ];

    const intro = resolveLyricsWindowState(lines, 1.0);
    expect(intro.currentLineIndex).toBe(-1);
    expect(intro.nextLineIndex).toBe(0);
    expect(intro.breakCountdownSec).toBeCloseTo(3.5, 2);

    const active = resolveLyricsWindowState(lines, 8.0);
    expect(active.currentLineIndex).toBe(1);
    expect(active.focusLineIndex).toBe(1);
    expect(active.nextLineIndex).toBe(2);
    expect(active.breakCountdownSec).toBeNull();

    expect(classifyLineVisualState(0, 1, 1)).toBe('past');
    expect(classifyLineVisualState(1, 1, 1)).toBe('active');
    expect(classifyLineVisualState(2, 1, 1)).toBe('next');

    const interlude = resolveLyricsWindowState(lines, 11.5);
    expect(interlude.currentLineIndex).toBe(-1);
    expect(interlude.focusLineIndex).toBe(2);
    expect(interlude.breakCountdownSec).toBeCloseTo(3.0, 2);
  });

  it('computes circular accuracy ring percentage and inline pitch cues', () => {
    const score: SessionScoreState = {
      totalScore: 8600,
      pitchScore: 7000,
      phraseBonus: 800,
      prosodyBonus: 800,
      streak: 18,
      maxStreak: 22,
      counts: { perfect: 80, good: 15, ok: 5, miss: 0 },
      rank: 'A',
    };
    expect(computeSessionAccuracyPercent(score)).toBe(94);

    const flatFrame: FrameScoreResult = {
      activeNoteId: 1,
      grade: 'ok',
      accuracy: 0.45,
      semitoneError: -0.9,
      isRap: false,
    };
    expect(derivePitchCue(flatFrame)).toEqual({ label: 'Slightly Flat', tone: 'amber' });
    expect(derivePitchCue({ ...flatFrame, grade: 'perfect', semitoneError: 0.05 })).toEqual({
      label: 'On Pitch',
      tone: 'emerald',
    });
  });
});
