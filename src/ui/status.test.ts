/**
 * Unit tests for MikroFun's 5-step capture/model status HUD
 * (`1. AI Model -> 2. Lyrics -> 3. Capture -> 4. Separate -> 5. Sync / Live`),
 * always-visible Live Status Pill (with spinning & Ready to Sing states),
 * jargon-free consumer labels, circular accuracy/pitch cues, and Apple Music Sing
 * 60 fps word fill math.
 */

import { describe, expect, it, vi } from 'vitest';
import { IOS_SAFE_MODE_DIAGNOSTIC } from '../audio';
import type {
  FrameScoreResult,
  LyricLine,
  LyricsTrack,
  LyricWord,
  ModelLoadProgress,
  SessionScoreState,
} from '../types/karaoke';
import {
  IOS_HIGH_MEMORY_GUARDRAIL_MESSAGE,
  getAiPrecisionSyncChunkSec,
  getHighMemoryModeBlockReason,
  isMobileDevice,
  isYouTubeEntrySupported,
  loadSavedPitchBackend,
  repairOvershiftedLyricsTrack,
  savePitchBackend,
} from './appController';
import {
  classifyLineVisualState,
  computeWordFillPercent,
  resolveLyricsWindowState,
} from './lyricsOverlay';
import { formatMicErrorMessage } from './micControls';
import { computeMedianMidi, resolvePopupLabel } from './pitchCanvas';
import { shouldConnectSilkMelodyNotes, shouldConnectTrailPoints } from './pitchCanvasDraw';
import { buildStageScrimBackground } from './stageTemplate';
import { formatSignedSecText } from './stageView';
import {
  buildPipelineSteps,
  computeSessionAccuracyPercent,
  deriveCaptureHudViewModel,
  deriveLiveStatusPill,
  derivePitchCue,
  formatHardwareAccelerationStatus,
  formatModelLoadStats,
  resolveCaptureStageStep,
  type CaptureStatusViewInput,
} from './statusFormatter';
import { acquireScreenWakeLock } from './wakeLock';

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
  it('formats known-size download MB, percent, and consumer model badge cleanly', () => {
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
        stageStep: 1,
        modelProgress: progress,
      }),
    );
    expect(hud.visible).toBe(true);
    expect(hud.spinning).toBe(true);
    expect(hud.progressPercent).toBe(38);
    expect(hud.indeterminate).toBe(false);
    expect(hud.canStopAndSing).toBe(false);
    expect(hud.steps[0]?.label).toBe('AI Model');
    expect(hud.steps[0]?.state).toBe('active');
    expect(hud.steps[1]?.label).toBe('Capture');
    expect(hud.steps[1]?.state).toBe('pending');

    // Inactive capture or 0 seconds separated must keep Stop & Sing Now disabled
    expect(deriveCaptureHudViewModel(makeSnapshot({ active: false, separatedSec: 20 })).canStopAndSing).toBe(false);
    expect(
      deriveCaptureHudViewModel(makeSnapshot({ active: true, capturedSec: 0, separatedSec: 0 })).canStopAndSing,
    ).toBe(false);
    expect(
      deriveCaptureHudViewModel(makeSnapshot({ active: true, capturedSec: 12.5, separatedSec: 0 })).canStopAndSing,
    ).toBe(false);
    expect(
      deriveCaptureHudViewModel(makeSnapshot({ active: true, capturedSec: 12.5, separatedSec: 6.0 })).canStopAndSing,
    ).toBe(true);
  });

  it('uses indeterminate shimmer when totalBytes is unknown or while compiling WebGPU', () => {
    const unknownSize: ModelLoadProgress = {
      phase: 'downloading',
      loadedBytes: Math.round(12.5 * 1024 * 1024),
      message: 'Downloading vocal-removal model… 12.5 MB',
    };
    const dlHud = deriveCaptureHudViewModel(
      makeSnapshot({ status: 'loading-model', modelProgress: unknownSize }),
    );
    expect(dlHud.indeterminate).toBe(true);
    expect(dlHud.spinning).toBe(true);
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

describe('Unnumbered cause-and-effect pipeline (AI Model -> [Capture] -> Separate -> Lyrics Lookup -> Melody -> Lyrics Alignment)', () => {
  it('resolves all pipeline steps in true execution order', () => {
    expect(resolveCaptureStageStep('loading-model')).toBe(1);
    expect(resolveCaptureStageStep('requesting-tab', 2)).toBe(2);
    expect(resolveCaptureStageStep('buffering-initial', undefined, { pendingChunks: 0, separatedSec: 0 })).toBe(3);
    expect(resolveCaptureStageStep('buffering-initial', undefined, { pendingChunks: 1, separatedSec: 0 })).toBe(4);
    expect(resolveCaptureStageStep('buffering-initial', undefined, { pendingChunks: 0, separatedSec: 8.0 })).toBe(4);
    expect(resolveCaptureStageStep('buffering-initial', 5)).toBe(5);
    expect(resolveCaptureStageStep('streaming')).toBe(6);
  });

  it('orders pills as AI Model › Capture › Separate › Lyrics Lookup › Melody › Lyrics Alignment, hides Capture on MP3, and marks failed Lyrics Lookup crimson', () => {
    const ytSteps = buildPipelineSteps(3, { modelReady: true, lyricsReady: false });
    expect(ytSteps.map((s) => `${s.label}:${s.state}${s.hidden ? ':hidden' : ''}`)).toEqual([
      'AI Model:done',
      'Capture:active',
      'Separate:pending',
      'Lyrics Lookup:active',
      'Melody:pending',
      'Lyrics Alignment:pending',
    ]);

    const localFailedSteps = buildPipelineSteps(5, {
      modelReady: true,
      lyricsReady: true,
      lyricsFailed: true,
      isLocalFile: true,
    });
    expect(localFailedSteps.map((s) => `${s.label}:${s.state}${s.hidden ? ':hidden' : ''}`)).toEqual([
      'AI Model:done',
      'Capture:done:hidden',
      'Separate:done',
      'Lyrics Lookup:failed',
      'Melody:active',
      'Lyrics Alignment:pending',
    ]);

    const hud = deriveCaptureHudViewModel(
      makeSnapshot({
        status: 'requesting-tab',
        stageStep: 3,
        modelReady: true,
        lyricsReady: false,
      }),
    );
    expect(hud.steps.map((s) => `${s.label}:${s.state}`)).toEqual([
      'AI Model:done',
      'Capture:active',
      'Separate:pending',
      'Lyrics Lookup:active',
      'Melody:pending',
      'Lyrics Alignment:pending',
    ]);
  });

  it('keeps Capture active while recording, transitions to Melody (Generating melody guide…), then Lyrics Alignment', () => {
    const recordingHud = deriveCaptureHudViewModel(
      makeSnapshot({
        status: 'buffering-initial',
        capturedSec: 121,
        separatedSec: 112.5,
        pendingChunks: 1,
        totalDurationSec: 265,
        isRecording: true,
        modelReady: true,
        lyricsReady: true,
        isPreviewDsp: true,
      }),
    );
    expect(recordingHud.stageStep).toBe(4);
    expect(recordingHud.spinning).toBe(true);
    expect(recordingHud.canStopAndSing).toBe(true);
    expect(recordingHud.statsText).toBe('Recorded 2:01 / 4:25 · Separated 112.5s');
    expect(recordingHud.steps.map((s) => `${s.label}:${s.state}`)).toEqual([
      'AI Model:done',
      'Capture:active',
      'Separate:active',
      'Lyrics Lookup:done',
      'Melody:pending',
      'Lyrics Alignment:pending',
    ]);

    // Melody active on local MP3: Capture hidden, AI Model/Separate/Lyrics Lookup done, Melody active, Lyrics Alignment pending
    const melodySnap = makeSnapshot({
      status: 'buffering-initial',
      stageStep: 5,
      message: 'Generating melody guide…',
      capturedSec: 265,
      separatedSec: 265,
      pendingChunks: 0,
      totalDurationSec: 265,
      isRecording: false,
      isLocalFile: true,
      modelReady: true,
      lyricsReady: true,
    });
    const melodyHud = deriveCaptureHudViewModel(melodySnap);
    expect(melodyHud.stageStep).toBe(5);
    expect(melodyHud.message).toBe('Generating melody guide…');
    expect(melodyHud.statsText).toBe('Analyzing vocal pitch contour');
    expect(melodyHud.showStopAndSing).toBe(false);
    expect(melodyHud.canStopAndSing).toBe(false);
    expect(melodyHud.spinning).toBe(true);
    expect(melodyHud.steps.map((s) => `${s.label}:${s.state}${s.hidden ? ':hidden' : ''}`)).toEqual([
      'AI Model:done',
      'Capture:done:hidden',
      'Separate:done',
      'Lyrics Lookup:done',
      'Melody:active',
      'Lyrics Alignment:pending',
    ]);

    const melodyPill = deriveLiveStatusPill({
      capture: melodySnap,
      isPlaying: false,
      isLoadingTrack: false,
      hasStartedPlayback: false,
      ytStatus: 'idle',
    });
    expect(melodyPill.label).toBe('Generating Melody…');
    expect(melodyPill.spinning).toBe(true);

    // Live A/B melody re-extraction pill on a loaded song also shows spinning Generating Melody…
    const liveReextractPill = deriveLiveStatusPill({
      capture: null,
      isPlaying: false,
      isLoadingTrack: false,
      hasStartedPlayback: false,
      hasLoadedTrack: true,
      ytStatus: 'idle',
      melodyGenLabel: 'Generating Melody…',
    });
    expect(liveReextractPill.label).toBe('Generating Melody…');
    expect(liveReextractPill.spinning).toBe(true);

    // Lyrics Alignment: Melody turns done and Lyrics Alignment becomes active!
    const finalizingHud = deriveCaptureHudViewModel(
      makeSnapshot({
        status: 'buffering-initial',
        stageStep: 6,
        capturedSec: 265,
        separatedSec: 265,
        pendingChunks: 0,
        totalDurationSec: 265,
        isRecording: false,
        modelReady: true,
        lyricsReady: true,
      }),
    );
    expect(finalizingHud.steps.map((s) => `${s.label}:${s.state}`)).toEqual([
      'AI Model:done',
      'Capture:done',
      'Separate:done',
      'Lyrics Lookup:done',
      'Melody:done',
      'Lyrics Alignment:active',
    ]);
    expect(finalizingHud.showStopAndSing).toBe(false);
  });
});

describe('Always-visible Live Status Pill states', () => {
  it('reflects background MDX AI & RoFormer AI preload cleanly', () => {
    const preloading = deriveLiveStatusPill({
      capture: null,
      isPlaying: false,
      isLoadingTrack: false,
      hasStartedPlayback: false,
      ytStatus: 'idle',
      backgroundModel: {
        progress: {
          phase: 'downloading',
          loadedBytes: Math.round(24.3 * 1024 * 1024),
          totalBytes: Math.round(63.7 * 1024 * 1024),
          percent: 38,
          executionProvider: 'webgpu',
          message: 'Downloading…',
        },
        ready: false,
        provider: 'webgpu',
        isPreviewDsp: false,
        modelId: 'mdx-voc-ft-webgpu',
      },
    });
    expect(preloading).toEqual({
      label: 'Downloading AI Model · 24.3 / 63.7 MB (38%)',
      tone: 'amber',
      pulse: true,
      spinning: true,
    });

    const readyMdx = deriveLiveStatusPill({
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
        modelId: 'mdx-voc-ft-webgpu',
      },
    });
    expect(readyMdx).toEqual({
      label: 'AI Ready',
      tone: 'emerald',
      pulse: false,
      spinning: false,
    });

    const readyRoformer = deriveLiveStatusPill({
      capture: null,
      isPlaying: false,
      isLoadingTrack: false,
      hasStartedPlayback: false,
      ytStatus: 'idle',
      backgroundModel: {
        progress: null,
        ready: true,
        provider: 'wasm',
        isPreviewDsp: false,
        modelId: 'roformer-webgpu',
      },
    });
    expect(readyRoformer).toEqual({
      label: 'RoFormer Ready',
      tone: 'emerald',
      pulse: false,
      spinning: false,
    });

    const readyFast = deriveLiveStatusPill({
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
        modelId: 'dsp-midside',
      },
    });
    expect(readyFast).toEqual({
      label: 'Fast Mode',
      tone: 'emerald',
      pulse: false,
      spinning: false,
    });
  });

  it('reflects active model loading, single-tab recording, buffering, and paused hold with spinner flags', () => {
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
    ).toEqual({ label: 'Loading AI Model · 38%', tone: 'amber', pulse: true, spinning: true });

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
    ).toEqual({ label: 'Compiling WebGPU…', tone: 'amber', pulse: true, spinning: true });

    const singleTabRecording = makeSnapshot({
      status: 'buffering-initial',
      capturedSec: 24,
      separatedSec: 16,
      pendingChunks: 1,
      totalDurationSec: 110,
      isRecording: true,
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
      spinning: true,
    });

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
    ).toEqual({ label: 'YouTube Buffering…', tone: 'amber', pulse: true, spinning: true });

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
    ).toEqual({ label: 'YouTube Paused — Recording Held', tone: 'amber', pulse: false, spinning: false });
  });

  it('reflects Ready to Sing (paused loaded song) and YouTube backdrop playback states', () => {
    expect(
      deriveLiveStatusPill({
        capture: null,
        isPlaying: false,
        isLoadingTrack: false,
        hasStartedPlayback: false,
        hasLoadedTrack: true,
        ytStatus: 'paused',
      }),
    ).toEqual({ label: 'Ready to Sing', tone: 'emerald', pulse: false, spinning: false });

    expect(
      deriveLiveStatusPill({
        capture: null,
        isPlaying: true,
        isLoadingTrack: false,
        hasStartedPlayback: true,
        ytStatus: 'buffering',
      }),
    ).toEqual({ label: 'YouTube Buffering…', tone: 'amber', pulse: true, spinning: true });

    expect(
      deriveLiveStatusPill({
        capture: null,
        isPlaying: true,
        isLoadingTrack: false,
        hasStartedPlayback: true,
        ytStatus: 'playing',
      }),
    ).toEqual({ label: 'YouTube Video Playing', tone: 'emerald', pulse: true, spinning: false });

    expect(
      deriveLiveStatusPill({
        capture: null,
        isPlaying: true,
        isLoadingTrack: false,
        hasStartedPlayback: true,
        ytStatus: 'ambient-fallback',
      }),
    ).toEqual({ label: 'Playing · Ambient Stage', tone: 'violet', pulse: true, spinning: false });

    expect(
      deriveLiveStatusPill({
        capture: null,
        isPlaying: false,
        isLoadingTrack: false,
        hasStartedPlayback: true,
        ytStatus: 'paused',
      }),
    ).toEqual({ label: 'Paused', tone: 'zinc', pulse: false, spinning: false });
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

  it('computes true-alpha stage scrim backgrounds converging to solid opaque rgb(7, 7, 11) at 100%', () => {
    expect(buildStageScrimBackground(1.0)).toBe('rgb(7, 7, 11)');
    expect(buildStageScrimBackground(0.9995)).toBe('rgb(7, 7, 11)');
    expect(buildStageScrimBackground(1.5)).toBe('rgb(7, 7, 11)');

    expect(buildStageScrimBackground(0.9)).toBe(
      'radial-gradient(ellipse at 50% 42%, rgba(7,7,11,0.900) 0%, rgba(7,7,11,0.935) 68%, rgba(6,6,10,0.965) 100%)',
    );
    expect(buildStageScrimBackground(0.4)).toBe(
      'radial-gradient(ellipse at 50% 42%, rgba(7,7,11,0.400) 0%, rgba(7,7,11,0.610) 68%, rgba(6,6,10,0.790) 100%)',
    );
    expect(buildStageScrimBackground(-0.2)).toBe(
      'radial-gradient(ellipse at 50% 42%, rgba(7,7,11,0.000) 0%, rgba(7,7,11,0.350) 68%, rgba(6,6,10,0.650) 100%)',
    );
  });

  it('prevents vertical pill/slash trail artifacts via shouldConnectTrailPoints', () => {
    const base = { timeSec: 10.0, displayMidi: 60, grade: 'perfect' as const, createdAtMs: 1000 };
    // Smooth singing frame (16 ms later, +0.4 semitone) -> connect
    expect(
      shouldConnectTrailPoints(base, { timeSec: 10.016, displayMidi: 60.4, grade: 'perfect', createdAtMs: 1016 }),
    ).toBe(true);
    // Boundary: 6-semitone leap within 0.14 s -> connect
    expect(
      shouldConnectTrailPoints(base, { timeSec: 10.14, displayMidi: 66, grade: 'good', createdAtMs: 1140 }),
    ).toBe(true);
    // Frozen / duplicate timestamp (dt === 0 or dt <= 0.004) -> reject (prevents vertical pill!)
    expect(
      shouldConnectTrailPoints(base, { timeSec: 10.0, displayMidi: 62, grade: 'inactive', createdAtMs: 1016 }),
    ).toBe(false);
    expect(
      shouldConnectTrailPoints(base, { timeSec: 10.003, displayMidi: 61, grade: 'perfect', createdAtMs: 1003 }),
    ).toBe(false);
    // Backward / negative dt -> reject
    expect(
      shouldConnectTrailPoints(base, { timeSec: 9.95, displayMidi: 60, grade: 'perfect', createdAtMs: 1016 }),
    ).toBe(false);
    // Gap > 0.14 s -> reject
    expect(
      shouldConnectTrailPoints(base, { timeSec: 10.2, displayMidi: 60, grade: 'perfect', createdAtMs: 1200 }),
    ).toBe(false);
    // Sudden octave / noise pitch spike (> 6 semitones) -> reject (prevents vertical slash!)
    expect(
      shouldConnectTrailPoints(base, { timeSec: 10.02, displayMidi: 67.2, grade: 'miss', createdAtMs: 1020 }),
    ).toBe(false);
    expect(
      shouldConnectTrailPoints(base, { timeSec: 10.02, displayMidi: 52.0, grade: 'inactive', createdAtMs: 1020 }),
    ).toBe(false);
  });

  it('auto-repairs already-saved lyrics overshifted past track duration while keeping valid shifts intact', () => {
    // Stale Adana Merkez saved track: +15992 ms offset pushed last line to 124.68 s on a 110.52 s track
    const overshifted: LyricsTrack = {
      source: 'lrclib',
      isSynced: true,
      hasWordSync: false,
      offsetMs: 15992,
      plainLyrics: '(Mesele çakal olmakta değil, yeğen)\nAdana merkez',
      lines: [
        { start: 16.732, end: 20.0, text: '(Mesele çakal olmakta değil, yeğen)', words: [] },
        { start: 120.0, end: 124.682, text: 'Adana merkez', words: [] },
      ],
    };
    const repaired = repairOvershiftedLyricsTrack(overshifted, 110.521);
    expect(repaired.offsetMs).toBe(0);
    expect(repaired.lines[0]?.start).toBeCloseTo(0.74, 2);
    expect(repaired.lines[1]?.end).toBeCloseTo(108.69, 2);

    // Legitimate +15 s MV intro shift that fits inside a 225 s video stays untouched
    const validMv: LyricsTrack = {
      ...overshifted,
      offsetMs: 15000,
      lines: [
        { start: 20.0, end: 25.0, text: 'Line 1', words: [] },
        { start: 215.0, end: 222.0, text: 'Line 2', words: [] },
      ],
    };
    expect(repairOvershiftedLyricsTrack(validMv, 225)).toBe(validMv);
  });

  it('formats signed millisecond lyric offsets into human-friendly seconds', () => {
    expect(formatSignedSecText(0)).toBe('0.0 s');
    expect(formatSignedSecText(-1500)).toBe('-1.5 s');
    expect(formatSignedSecText(2400)).toBe('+2.4 s');
    expect(formatSignedSecText(100)).toBe('+0.1 s');
    expect(formatSignedSecText(-100)).toBe('-0.1 s');
    expect(formatSignedSecText(Number.NaN)).toBe('0.0 s');
  });

  it('renders AI Precision Sync cleanly inside unified unnumbered capture-hud with Stop & Sing hidden', () => {
    const step6Snap = makeSnapshot({
      active: true,
      status: 'streaming',
      stageStep: 6,
      modelReady: true,
      lyricsReady: true,
      isRecording: false,
      aiSyncProgress: {
        message: 'Aligning lyrics to vocals (42%)…',
        percent: 42,
        indeterminate: false,
      },
    });
    const hud = deriveCaptureHudViewModel(step6Snap);
    expect(hud.visible).toBe(true);
    expect(hud.stageStep).toBe(6);
    expect(hud.spinning).toBe(true);
    expect(hud.showStopAndSing).toBe(false);
    expect(hud.canStopAndSing).toBe(false);
    expect(hud.progressPercent).toBe(42);
    expect(hud.statsText).toBe('Word-by-word lyric alignment');
    expect(hud.steps.map((s) => `${s.label}:${s.state}`)).toEqual([
      'AI Model:done',
      'Capture:done',
      'Separate:done',
      'Lyrics Lookup:done',
      'Melody:done',
      'Lyrics Alignment:active',
    ]);

    const pill = deriveLiveStatusPill({
      capture: step6Snap,
      isPlaying: false,
      isLoadingTrack: false,
      hasStartedPlayback: false,
      ytStatus: 'idle',
    });
    expect(pill.label).toBe('Syncing lyrics (42%)…');
    expect(pill.spinning).toBe(true);
  });

  it('shows Download Model → Generate Lyrics right after crimson Lyrics Lookup and before Melody & Lyrics Alignment with Capture hidden on MP3', () => {
    // 1. Normal song capture hides the 2 lyric generation steps
    const normalHud = deriveCaptureHudViewModel(
      makeSnapshot({
        active: true,
        status: 'buffering-initial',
        stageStep: 4,
        capturedSec: 12,
        separatedSec: 6,
      }),
    );
    expect(normalHud.lyricGenSteps).toBeNull();
    expect(normalHud.showStopAndSing).toBe(true);

    // 2. Auto fallback on local MP3: AI Model & Separate done, Capture hidden, Lyrics Lookup FAILED, Download Model active, Melody & Lyrics Alignment pending
    const dlSnap = makeSnapshot({
      active: true,
      status: 'streaming',
      stageStep: 4,
      isLocalFile: true,
      lyricsFailed: true,
      lyricGenProgress: {
        phase: 'downloading',
        percent: 45,
        indeterminate: false,
        loadedBytes: 107 * 1048576,
        totalBytes: 238 * 1048576,
        message: 'Downloading lyric model…',
      },
    });
    const dlHud = deriveCaptureHudViewModel(dlSnap);
    expect(dlHud.lyricGenSteps).toEqual({
      downloadState: 'active',
      generateState: 'pending',
      downloadLabel: 'Download Model (45%)',
      generateLabel: 'Generate Lyrics',
    });
    expect(dlHud.showStopAndSing).toBe(false);
    expect(dlHud.statsText).toBe('Downloaded 107 / 238 MB (saved in browser)');
    expect(dlHud.steps.map((s) => `${s.label}:${s.state}${s.hidden ? ':hidden' : ''}`)).toEqual([
      'AI Model:done',
      'Capture:done:hidden',
      'Separate:done',
      'Lyrics Lookup:failed',
      'Melody:pending',
      'Lyrics Alignment:pending',
    ]);
    expect(
      deriveLiveStatusPill({
        capture: dlSnap,
        isPlaying: false,
        isLoadingTrack: false,
        hasStartedPlayback: false,
        ytStatus: 'idle',
      }).label,
    ).toBe('Downloading Lyric Model (45%)…');

    // 3. Transcribing: Download Model done, Generate Lyrics active with %
    const trSnap = makeSnapshot({
      active: true,
      status: 'streaming',
      stageStep: 4,
      isLocalFile: true,
      lyricsFailed: true,
      lyricGenProgress: {
        phase: 'transcribing',
        percent: 60,
        indeterminate: false,
        windowIndex: 3,
        totalWindows: 5,
        message: 'Generating lyrics from isolated vocals…',
      },
    });
    const trHud = deriveCaptureHudViewModel(trSnap);
    expect(trHud.lyricGenSteps).toEqual({
      downloadState: 'done',
      generateState: 'active',
      downloadLabel: 'Download Model',
      generateLabel: 'Generate Lyrics (60%)',
    });
    expect(trHud.showStopAndSing).toBe(false);
    expect(trHud.statsText).toBe('Listening to isolated vocals (section 3 of 5)…');
    expect(
      deriveLiveStatusPill({
        capture: trSnap,
        isPlaying: false,
        isLoadingTrack: false,
        hasStartedPlayback: false,
        ytStatus: 'idle',
      }).label,
    ).toBe('Generating Lyrics (60%)…');
  });

  it('formats zero-jargon Hardware Acceleration badge labels and optional GPU fallback notes', () => {
    expect(formatHardwareAccelerationStatus(null)).toEqual({
      label: 'Processing: Checking…',
      tone: 'zinc',
      note: null,
    });
    expect(
      formatHardwareAccelerationStatus({
        progress: null,
        ready: false,
        provider: 'webgpu',
        isPreviewDsp: false,
      }),
    ).toEqual({
      label: 'Processing: Checking…',
      tone: 'zinc',
      note: null,
    });
    expect(
      formatHardwareAccelerationStatus({
        progress: null,
        ready: true,
        provider: 'webgpu',
        gpuEngine: 'builtin-wgsl',
        gpuPrecision: 'f16',
        isPreviewDsp: false,
        webgpuStftActive: false,
        webgpuDiagnostic: 'ignored when builtin-wgsl webgpu is active',
      }),
    ).toEqual({
      label: 'GPU Acceleration: Active (Custom GPU Engine)',
      tone: 'emerald',
      note: null,
    });
    expect(
      formatHardwareAccelerationStatus({
        progress: null,
        ready: true,
        provider: 'webgpu',
        gpuEngine: 'onnxruntime',
        isPreviewDsp: false,
        webgpuStftActive: true,
        webgpuDiagnostic: 'ignored when webgpu is active',
      }),
    ).toEqual({
      label: 'GPU Acceleration: Active (Fast Audio Engine)',
      tone: 'emerald',
      note: null,
    });
    expect(
      formatHardwareAccelerationStatus({
        progress: null,
        ready: true,
        provider: 'webgpu',
        isPreviewDsp: false,
        webgpuStftActive: false,
      }),
    ).toEqual({
      label: 'GPU Acceleration: Active',
      tone: 'emerald',
      note: null,
    });
    expect(
      formatHardwareAccelerationStatus({
        progress: null,
        ready: true,
        provider: 'wasm',
        isPreviewDsp: false,
        webgpuDiagnostic: 'No GPU adapter returned',
      }),
    ).toEqual({
      label: 'Processing: Standard CPU',
      tone: 'sky',
      note: 'GPU fallback: No GPU adapter returned',
    });
    expect(
      formatHardwareAccelerationStatus({
        progress: null,
        ready: true,
        provider: 'wasm',
        isPreviewDsp: false,
        webgpuDiagnostic: IOS_SAFE_MODE_DIAGNOSTIC,
      }),
    ).toEqual({
      label: 'Processing: Standard CPU',
      tone: 'sky',
      note: 'iOS safe mode (prevents Safari GPU crash)',
    });
    expect(
      formatHardwareAccelerationStatus({
        progress: null,
        ready: true,
        provider: 'dsp',
        isPreviewDsp: true,
      }),
    ).toEqual({
      label: 'Processing: Preview Mode',
      tone: 'amber',
      note: null,
    });
  });

  it('detects mobile/iOS/iPadOS devices to skip eager ONNX preload while keeping desktop eager preload', () => {
    expect(isMobileDevice('Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X)', 5)).toBe(true);
    expect(isMobileDevice('Mozilla/5.0 (Linux; Android 15; Pixel 9)', 5)).toBe(true);
    // iPadOS Safari reports Macintosh UA with maxTouchPoints > 1
    expect(isMobileDevice('Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15', 5)).toBe(true);
    // Desktop Chrome / Safari
    expect(isMobileDevice('Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) Chrome/131.0.0.0', 0)).toBe(false);
    expect(isMobileDevice('Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/131.0.0.0', 0)).toBe(false);
  });

  it('guards desktop-only RoFormer on iOS while configuring 12 s mobile / 28 s desktop chunks for iOS-unlocked AI Precision Sync', () => {
    expect(
      getHighMemoryModeBlockReason('Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X)', 5),
    ).toBe(IOS_HIGH_MEMORY_GUARDRAIL_MESSAGE);
    expect(
      getHighMemoryModeBlockReason('Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15', 5),
    ).toBe(IOS_HIGH_MEMORY_GUARDRAIL_MESSAGE);
    expect(IOS_HIGH_MEMORY_GUARDRAIL_MESSAGE).toBe('This high-memory mode requires Desktop Chrome.');
    expect(
      getHighMemoryModeBlockReason('Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) Chrome/131.0.0.0', 0),
    ).toBeNull();
    expect(
      getHighMemoryModeBlockReason('Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/131.0.0.0', 0),
    ).toBeNull();
    expect(
      getHighMemoryModeBlockReason('Mozilla/5.0 (Linux; Android 15; Pixel 9) Chrome/131.0.0.0', 5),
    ).toBeNull();

    // AI Precision Sync is unlocked on iOS/mobile using compact 12 s chunks (28 s on desktop)
    expect(getAiPrecisionSyncChunkSec('Mozilla/5.0 (iPhone; CPU iPhone OS 18_4 like Mac OS X)', 5)).toBe(12);
    expect(getAiPrecisionSyncChunkSec('Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15', 5)).toBe(12);
    expect(getAiPrecisionSyncChunkSec('Mozilla/5.0 (Linux; Android 15; Pixel 9) Chrome/131.0.0.0', 5)).toBe(12);
    expect(getAiPrecisionSyncChunkSec('Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) Chrome/131.0.0.0', 0)).toBe(28);
    expect(getAiPrecisionSyncChunkSec('Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/131.0.0.0', 0)).toBe(28);
  });

  it('formats microphone errors with clean jargon-free iOS Safari guidance', () => {
    const denied = new DOMException('Permission denied by user', 'NotAllowedError');
    const iosMsg = formatMicErrorMessage(denied, true);
    expect(iosMsg).toMatch(/Safari.*Website Settings.*Microphone.*Allow/i);
    expect(iosMsg).not.toMatch(/NotAllowedError|getUserMedia|DOMException/i);

    const desktopMsg = formatMicErrorMessage(denied, false);
    expect(desktopMsg).toMatch(/microphone permission/i);
    expect(desktopMsg).not.toMatch(/NotAllowedError|getUserMedia/i);

    const missing = formatMicErrorMessage(new TypeError('navigator.mediaDevices is undefined'), true);
    expect(missing).toMatch(/Safari/i);
    expect(missing).not.toMatch(/mediaDevices|undefined|TypeError/i);
  });

  it('acquires, re-acquires on visibilitychange, and cleanly releases screen wake lock (no-op when unsupported)', async () => {
    // 1. Safe no-op when navigator.wakeLock is unavailable
    const origWakeLock = (globalThis.navigator as { wakeLock?: unknown }).wakeLock;
    Object.defineProperty(globalThis.navigator, 'wakeLock', {
      configurable: true,
      value: undefined,
    });
    const noopRelease = await acquireScreenWakeLock();
    expect(() => noopRelease()).not.toThrow();

    // 2. Full acquire -> visibilitychange re-acquire -> release lifecycle
    const origDocument = (globalThis as { document?: unknown }).document;
    const listeners = new Map<string, Set<() => void>>();
    let visState: 'visible' | 'hidden' = 'visible';
    (globalThis as { document?: unknown }).document = {
      get visibilityState() {
        return visState;
      },
      addEventListener: (type: string, fn: () => void) => {
        const set = listeners.get(type) ?? new Set<() => void>();
        set.add(fn);
        listeners.set(type, set);
      },
      removeEventListener: (type: string, fn: () => void) => {
        listeners.get(type)?.delete(fn);
      },
    };

    const sentinels: Array<{ released: boolean; release: ReturnType<typeof vi.fn> }> = [];
    const requestMock = vi.fn(async () => {
      const sentinel = {
        released: false,
        release: vi.fn(async () => {
          sentinel.released = true;
        }),
      };
      sentinels.push(sentinel);
      return sentinel;
    });
    Object.defineProperty(globalThis.navigator, 'wakeLock', {
      configurable: true,
      value: { request: requestMock },
    });

    try {
      const release = await acquireScreenWakeLock();
      expect(requestMock).toHaveBeenCalledTimes(1);
      expect(requestMock).toHaveBeenCalledWith('screen');
      expect(listeners.get('visibilitychange')?.size).toBe(1);

      // Simulate iOS releasing the sentinel when backgrounded, then returning to foreground
      if (sentinels[0]) {
        sentinels[0].released = true;
      }
      visState = 'visible';
      for (const fn of listeners.get('visibilitychange') ?? []) {
        fn();
      }
      await Promise.resolve();
      expect(requestMock).toHaveBeenCalledTimes(2);

      // Cleanup releases active sentinel and detaches visibilitychange listener
      release();
      expect(sentinels[1]?.release).toHaveBeenCalledTimes(1);
      expect(listeners.get('visibilitychange')?.size ?? 0).toBe(0);
      // Idempotent second call
      release();
      expect(sentinels[1]?.release).toHaveBeenCalledTimes(1);
    } finally {
      Object.defineProperty(globalThis.navigator, 'wakeLock', {
        configurable: true,
        value: origWakeLock,
      });
      (globalThis as { document?: unknown }).document = origDocument;
    }
  });

  it('keeps pitch camera centered on median register, skips >12 st silk-thread cliffs, and gates VIBRATO popup strictly on hasVibrato', () => {
    // Median pitch camera ignores single-bar A5 (81) / G#2 (44) outliers
    expect(computeMedianMidi([])).toBeNull();
    expect(computeMedianMidi([57, 59, 60, 58, 81])).toBe(59);
    expect(computeMedianMidi([44, 57, 59, 60, 58, 81])).toBe(58.5);

    // Silk melody thread connects normal phrase steps (<= 12 st, <= 0.85 s) and skips vertical cliffs
    expect(shouldConnectSilkMelodyNotes(1.0, 1.2, 57, 60)).toBe(true);
    expect(shouldConnectSilkMelodyNotes(1.0, 1.84, 57, 69)).toBe(true);
    expect(shouldConnectSilkMelodyNotes(1.0, 1.05, 81, 44)).toBe(false); // 37 st cliff skipped!
    expect(shouldConnectSilkMelodyNotes(1.0, 1.1, 57, 70)).toBe(false); // 13 st jump skipped!
    expect(shouldConnectSilkMelodyNotes(1.0, 2.0, 57, 59)).toBe(false); // > 0.85 s silence skipped!

    // VIBRATO popup requires grade === 'perfect' && hasVibrato === true
    const baseFrame: FrameScoreResult = {
      activeNoteId: 1,
      grade: 'perfect',
      accuracy: 0.98,
      semitoneError: 0.05,
      isRap: false,
      hasVibrato: false,
    };
    const withoutVibrato: FrameScoreResult = {
      activeNoteId: 1,
      grade: 'perfect',
      accuracy: 0.98,
      semitoneError: 0.05,
      isRap: false,
    };
    expect(resolvePopupLabel(baseFrame)).toBe('PERFECT');
    expect(resolvePopupLabel(withoutVibrato)).toBe('PERFECT');
    expect(resolvePopupLabel({ ...baseFrame, hasVibrato: true })).toBe('VIBRATO');
    expect(resolvePopupLabel({ ...baseFrame, grade: 'good', hasVibrato: true })).toBe('GOOD');
    expect(resolvePopupLabel({ ...baseFrame, grade: 'ok', hasVibrato: true })).toBeNull();
    expect(resolvePopupLabel({ ...baseFrame, grade: 'miss', hasVibrato: true })).toBeNull();
  });

  it('defaults offline pitch detection backend to swiftf0 and persists mpm/swiftf0 cleanly', () => {
    const store = new Map<string, string>();
    const origWindow = (globalThis as { window?: unknown }).window;
    (globalThis as { window?: unknown }).window = {
      localStorage: {
        getItem: (k: string) => store.get(k) ?? null,
        setItem: (k: string, v: string) => {
          store.set(k, v);
        },
        removeItem: (k: string) => {
          store.delete(k);
        },
      },
    };
    try {
      expect(loadSavedPitchBackend()).toBe('swiftf0');
      savePitchBackend('mpm');
      expect(store.get('mikrofun:pitchBackend:v1')).toBe('mpm');
      expect(loadSavedPitchBackend()).toBe('mpm');
      savePitchBackend('swiftf0');
      expect(loadSavedPitchBackend()).toBe('swiftf0');
      store.set('mikrofun:pitchBackend:v1', 'unknown-value');
      expect(loadSavedPitchBackend()).toBe('swiftf0');
    } finally {
      (globalThis as { window?: unknown }).window = origWindow;
    }
  });

  it('disables YouTube entry on iPhone, iPadOS, Mac Safari, Android, or browsers without getDisplayMedia while preserving Desktop Chrome', () => {
    const iphoneUa =
      'Mozilla/5.0 (iPhone; CPU iPhone OS 18_4 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.4 Mobile/15E148 Safari/604.1';
    const ipadOsUa =
      'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.4 Safari/605.1.15';
    const macSafariUa =
      'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.4 Safari/605.1.15';
    const androidChromeUa =
      'Mozilla/5.0 (Linux; Android 15; Pixel 9) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36';
    const desktopMacChromeUa =
      'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36';
    const desktopWinEdgeUa =
      'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 Edg/131.0.0.0';

    expect(isYouTubeEntrySupported(iphoneUa, 5, true)).toBe(false);
    expect(isYouTubeEntrySupported(iphoneUa, 5, false)).toBe(false);
    expect(isYouTubeEntrySupported(ipadOsUa, 5, true)).toBe(false);
    expect(isYouTubeEntrySupported(macSafariUa, 0, true)).toBe(false);
    expect(isYouTubeEntrySupported(androidChromeUa, 5, true)).toBe(false);
    expect(isYouTubeEntrySupported(desktopMacChromeUa, 0, false)).toBe(false);
    expect(isYouTubeEntrySupported(desktopMacChromeUa, 0, true)).toBe(true);
    expect(isYouTubeEntrySupported(desktopWinEdgeUa, 0, true)).toBe(true);
  });
});
