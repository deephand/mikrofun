/**
 * Pure status formatting and view-model derivation for MikroFun's 5-step Capture/Loading HUD,
 * always-visible Live Status Pill, circular Accuracy Ring, and inline Pitch Cue readout.
 *
 * Step order reflects true runtime execution:
 *   1. AI Model -> 2. Lyrics -> 3. Capture -> 4. Separate -> 5. Sync / Live
 *
 * Kept strictly DOM-free so both runtime views (`stageView.ts`, `captureFlow.ts`,
 * `appController.ts`) and Vitest unit tests share one canonical source of truth.
 */

import type { SeparationGpuEngine, SeparationGpuPrecision } from '../audio';
import type {
  CaptureStatus,
  FrameScoreResult,
  ModelLoadProgress,
  SeparationModelId,
  SessionScoreState,
  YouTubePlaybackStatus,
} from '../types/karaoke';
import { formatTime } from './formatters';

/** Ordered 6-step pipeline stages displayed inside the Capture/Loading HUD. */
export type CaptureStageStep = 1 | 2 | 3 | 4 | 5 | 6;

/** Visual state for each step badge inside the Capture/Loading HUD pipeline. */
export type PipelineStepState = 'pending' | 'active' | 'done' | 'failed';

/** Semantic visual tone shared by status pills, dots, spinners, pitch cues, and HUD badges. */
export type LiveStatusTone = 'amber' | 'emerald' | 'violet' | 'sky' | 'rose' | 'zinc';

/** Minimal snapshot fields needed by pure HUD and status pill formatters. */
export interface CaptureStatusViewInput {
  readonly active: boolean;
  readonly status: CaptureStatus;
  readonly message: string;
  readonly capturedSec: number;
  readonly separatedSec: number;
  readonly bufferAheadSec: number;
  readonly targetInitialBufferSec: number;
  readonly pendingChunks: number;
  readonly modelId: SeparationModelId;
  readonly isPreviewDsp: boolean;
  readonly modelProgress?: ModelLoadProgress;
  readonly stageStep?: CaptureStageStep;
  readonly modelReady?: boolean;
  readonly lyricsReady?: boolean;
  /** True when Lyrics Lookup returned 0 lines from API (renders crimson `✕ Lyrics Lookup`). */
  readonly lyricsFailed?: boolean;
  /** True while single-tab YouTube recording is still actively capturing audio (prevents premature ✓ on Capture). */
  readonly isRecording?: boolean;
  readonly totalDurationSec?: number;
  readonly ytRecordingStatus?: YouTubePlaybackStatus;
  readonly advancedSeparation?: boolean;
  readonly isLocalFile?: boolean;
  readonly errorMessage?: string;
  /** Optional word-by-word lyric alignment progress rendered inside the unified Capture HUD. */
  readonly aiSyncProgress?: {
    readonly message: string;
    readonly percent: number;
    readonly indeterminate: boolean;
  } | null;
  /** Optional 2-step lyric generation progress (`Download Model` → `Generate Lyrics`) rendered after `Lyrics Lookup`. */
  readonly lyricGenProgress?: {
    readonly phase: 'downloading' | 'compiling' | 'transcribing' | 'ready';
    readonly message: string;
    readonly percent: number;
    readonly indeterminate: boolean;
    readonly loadedBytes?: number;
    readonly totalBytes?: number;
    readonly windowIndex?: number;
    readonly totalWindows?: number;
  } | null;
}

/** Optional parallel completion flags for the Capture/Loading HUD pipeline. */
export interface PipelineStepFlags {
  readonly modelReady?: boolean;
  readonly lyricsReady?: boolean;
  readonly lyricsFailed?: boolean;
  readonly isModelLoading?: boolean;
  readonly isRecording?: boolean;
  readonly isLocalFile?: boolean;
}

/** Single step item rendered inside the Capture/Loading HUD indicator. */
export interface PipelineStepItem {
  readonly step: CaptureStageStep;
  readonly label: string;
  readonly state: PipelineStepState;
  readonly hidden?: boolean;
}

/** State of the 2 conditional lyric-generation steps shown after `4. Separate`. */
export interface LyricGenHudSteps {
  readonly downloadState: PipelineStepState;
  readonly generateState: PipelineStepState;
  readonly downloadLabel: string;
  readonly generateLabel: string;
}

/** Complete stateless view model for `[data-testid="capture-hud"]`. */
export interface CaptureHudViewModel {
  readonly visible: boolean;
  readonly stageStep: CaptureStageStep;
  readonly steps: readonly PipelineStepItem[];
  readonly lyricGenSteps: LyricGenHudSteps | null;
  readonly message: string;
  readonly statsText: string;
  readonly progressPercent: number;
  readonly indeterminate: boolean;
  readonly indicatorTone: LiveStatusTone;
  readonly indicatorPulse: boolean;
  readonly spinning: boolean;
  readonly showStopAndSing: boolean;
  readonly canStopAndSing: boolean;
}

/** Background model preload status surfaced quietly before any YouTube URL is entered. */
export interface BackgroundModelStatus {
  readonly progress: ModelLoadProgress | null;
  readonly ready: boolean;
  readonly provider: 'webgpu' | 'wasm' | 'dsp';
  readonly gpuEngine?: SeparationGpuEngine;
  readonly gpuPrecision?: SeparationGpuPrecision;
  readonly isPreviewDsp: boolean;
  readonly modelId?: SeparationModelId;
  readonly webgpuStftActive?: boolean;
  readonly webgpuDiagnostic?: string;
}

/** Inputs required to derive the always-visible `[data-testid="live-status-pill"]`. */
export interface LiveStatusPillInput {
  readonly capture: CaptureStatusViewInput | null;
  readonly isPlaying: boolean;
  readonly isLoadingTrack: boolean;
  readonly hasStartedPlayback: boolean;
  readonly hasLoadedTrack?: boolean;
  readonly ytStatus: YouTubePlaybackStatus;
  readonly backgroundModel?: BackgroundModelStatus | null;
  readonly aiSyncLabel?: string | null;
  readonly melodyGenLabel?: string | null;
}

/** Resolved display state for `[data-testid="live-status-pill"]`. */
export interface LiveStatusPillState {
  readonly label: string;
  readonly tone: LiveStatusTone;
  readonly pulse: boolean;
  readonly spinning: boolean;
}

/** Compact inline pitch cue displayed next to the Melody Ribbon. */
export interface PitchCueState {
  readonly label: string;
  readonly tone: LiveStatusTone;
}

const PIPELINE_STEP_LABELS: readonly { readonly step: CaptureStageStep; readonly label: string }[] = [
  { step: 1, label: 'AI Model' },
  { step: 3, label: 'Capture' },
  { step: 4, label: 'Separate' },
  { step: 2, label: 'Lyrics Lookup' },
  { step: 5, label: 'Melody' },
  { step: 6, label: 'Lyrics Alignment' },
];

/** Format a byte count into megabytes with one decimal digit (`14.2`). */
export function formatMegabytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) {
    return '0.0';
  }
  return (bytes / (1024 * 1024)).toFixed(1);
}

/** Format a typed execution provider tag for user-facing HUD labels. */
export function formatExecutionProvider(provider: 'webgpu' | 'wasm' | 'dsp'): string {
  switch (provider) {
    case 'webgpu':
      return 'WebGPU';
    case 'wasm':
      return 'WASM';
    case 'dsp':
      return 'Fast Mode';
  }
}

/** Resolve which pipeline stage is currently active for a capture snapshot. */
export function resolveCaptureStageStep(
  status: CaptureStatus,
  explicitStep?: CaptureStageStep,
  context?: { readonly pendingChunks?: number; readonly separatedSec?: number },
): CaptureStageStep {
  if (explicitStep !== undefined) {
    return explicitStep;
  }
  switch (status) {
    case 'loading-model':
      return 1;
    case 'requesting-tab':
      return 3;
    case 'buffering-initial':
      return (context?.pendingChunks ?? 0) > 0 || (context?.separatedSec ?? 0) > 0 ? 4 : 3;
    case 'streaming':
    case 'paused':
      return 6;
    case 'idle':
    case 'stopped':
    case 'error':
      return 1;
  }
}

/**
 * Compute `done` / `active` / `pending` / `failed` states for the unnumbered cause-and-effect pipeline:
 *   AI Model -> [Capture] -> Separate -> Lyrics Lookup -> [Download Model -> Generate Lyrics] -> Melody -> Lyrics Alignment
 *
 * Hides `Capture` completely on local audio uploads (`isLocalFile: true`), marks `Lyrics Lookup`
 * crimson `failed` when API lookup returns 0 lines (`lyricsFailed: true`), and keeps `Capture`
 * active while `isRecording` is true.
 */
export function buildPipelineSteps(
  activeStep: CaptureStageStep,
  flags?: PipelineStepFlags,
): readonly PipelineStepItem[] {
  const isLocalFile = flags?.isLocalFile === true;

  return PIPELINE_STEP_LABELS.map(({ step, label }) => {
    if (step === 1) {
      let state: PipelineStepState = activeStep > 1 ? 'done' : 'active';
      if (flags?.modelReady === true) {
        state = 'done';
      } else if (flags?.isModelLoading === true || flags?.modelReady === false) {
        state = 'active';
      }
      return { step, label, state };
    }

    if (step === 3) {
      if (isLocalFile) {
        return { step, label, state: 'done', hidden: true };
      }
      let state: PipelineStepState =
        activeStep >= 4 ? 'done' : activeStep === 3 ? 'active' : 'pending';
      if (flags?.isRecording === true) {
        state = 'active';
      }
      return { step, label, state, hidden: false };
    }

    if (step === 4) {
      const state: PipelineStepState =
        activeStep >= 5 ? 'done' : activeStep === 4 ? 'active' : 'pending';
      return { step, label, state };
    }

    if (step === 2) {
      let state: PipelineStepState;
      if (flags?.lyricsFailed === true) {
        state = 'failed';
      } else if (flags?.lyricsReady === true) {
        state = 'done';
      } else if (flags?.lyricsReady === false) {
        state = 'active';
      } else {
        state = activeStep >= 5 ? 'done' : activeStep === 2 ? 'active' : 'pending';
      }
      return { step, label, state };
    }

    if (step === 5) {
      const state: PipelineStepState =
        activeStep > 5 ? 'done' : activeStep === 5 ? 'active' : 'pending';
      return { step, label, state };
    }

    // step === 6 (Lyrics Alignment)
    const state: PipelineStepState = activeStep === 6 ? 'active' : 'pending';
    return { step, label, state };
  });
}

/** Format structured `ModelLoadProgress` into a compact MB / % / provider readout. */
export function formatModelLoadStats(progress: ModelLoadProgress): string {
  const providerSuffix = progress.executionProvider
    ? ` · ${formatExecutionProvider(progress.executionProvider)}`
    : '';

  if (progress.phase === 'downloading') {
    if (progress.totalBytes !== undefined && progress.totalBytes > 0) {
      const pct =
        progress.percent !== undefined
          ? Math.max(0, Math.min(100, Math.round(progress.percent)))
          : Math.min(100, Math.round((progress.loadedBytes / progress.totalBytes) * 100));
      return `Downloaded ${formatMegabytes(progress.loadedBytes)} / ${formatMegabytes(progress.totalBytes)} MB (${pct}%)${providerSuffix}`;
    }
    if (progress.loadedBytes > 0) {
      return `Downloaded ${formatMegabytes(progress.loadedBytes)} MB${providerSuffix}`;
    }
    return `Connecting to model host…${providerSuffix}`;
  }

  if (progress.phase === 'compiling') {
    return `Compiling model session${providerSuffix || ' · Initializing runtime'}`;
  }

  return `Model ready${providerSuffix}`;
}

/** Build the primary status headline for `RollingCaptureController` snapshots. */
export function describeCaptureFlowMessage(params: {
  readonly status: CaptureStatus;
  readonly capturedSec: number;
  readonly separatedSec: number;
  readonly bufferAheadSec: number;
  readonly targetInitialBufferSec: number;
  readonly pendingChunks?: number;
  readonly stageStep?: CaptureStageStep;
  readonly modelProgress?: ModelLoadProgress;
  readonly isRecording?: boolean;
  readonly totalDurationSec?: number;
  readonly ytRecordingStatus?: YouTubePlaybackStatus;
  readonly errorMessage?: string;
}): string {
  const step = resolveCaptureStageStep(params.status, params.stageStep, {
    pendingChunks: params.pendingChunks ?? 0,
    separatedSec: params.separatedSec,
  });

  switch (params.status) {
    case 'loading-model':
      return params.modelProgress?.message || 'Loading vocal-removal AI model…';
    case 'requesting-tab':
      return step === 2
        ? 'Fetching YouTube metadata & synced lyrics…'
        : 'Click Share on this MikroFun tab (keep "Also share tab audio" checked)…';
    case 'buffering-initial': {
      if (params.totalDurationSec !== undefined && params.totalDurationSec > 0) {
        const progressLabel = `${formatTime(params.capturedSec)} / ${formatTime(params.totalDurationSec)}`;
        return step === 4
          ? `Recording YouTube · ${progressLabel} · Separating Vocals…`
          : `Recording YouTube · ${progressLabel} · Capturing Audio…`;
      }
      if (step === 4) {
        const queued = params.pendingChunks ?? 0;
        return `Separating vocals · ${params.separatedSec.toFixed(1)}s separated · ${queued} queued (${params.capturedSec.toFixed(1)}s / ${params.targetInitialBufferSec.toFixed(1)}s)`;
      }
      return `Buffering YouTube audio (${params.capturedSec.toFixed(1)}s / ${params.targetInitialBufferSec.toFixed(1)}s)…`;
    }
    case 'streaming':
      if (
        (params.isRecording || params.bufferAheadSec <= 0.05) &&
        params.totalDurationSec !== undefined &&
        params.totalDurationSec > 0
      ) {
        return `Recording YouTube · ${formatTime(params.capturedSec)} / ${formatTime(params.totalDurationSec)} · Separating Vocals…`;
      }
      return `YouTube playing · Live karaoke (${params.separatedSec.toFixed(1)}s separated · ${params.bufferAheadSec.toFixed(1)}s ahead)`;
    case 'paused':
      if (params.ytRecordingStatus === 'buffering' || params.ytRecordingStatus === 'loading') {
        return 'Buffering YouTube audio — recording starts automatically…';
      }
      if (params.ytRecordingStatus === 'paused') {
        return 'YouTube paused — recording held (zero silent gaps)';
      }
      return 'Live capture paused.';
    case 'error':
      return params.errorMessage || 'Tab capture encountered an error.';
    default:
      return '';
  }
}

/** Derive the complete view model for `[data-testid="capture-hud"]`. */
export function deriveCaptureHudViewModel(snap: CaptureStatusViewInput): CaptureHudViewModel {
  const stageStep = resolveCaptureStageStep(snap.status, snap.stageStep, {
    pendingChunks: snap.pendingChunks,
    separatedSec: snap.separatedSec,
  });
  const steps = buildPipelineSteps(stageStep, {
    ...(snap.modelReady !== undefined ? { modelReady: snap.modelReady } : {}),
    ...(snap.lyricsReady !== undefined ? { lyricsReady: snap.lyricsReady } : {}),
    ...(snap.lyricsFailed !== undefined ? { lyricsFailed: snap.lyricsFailed } : {}),
    ...(snap.status === 'loading-model' ? { isModelLoading: true } : {}),
    ...(snap.isRecording !== undefined ? { isRecording: snap.isRecording } : {}),
    ...(snap.isLocalFile !== undefined ? { isLocalFile: snap.isLocalFile } : {}),
  });

  if (!snap.active) {
    return {
      visible: false,
      stageStep,
      steps,
      lyricGenSteps: null,
      message: '',
      statsText: '',
      progressPercent: 0,
      indeterminate: false,
      indicatorTone: 'zinc',
      indicatorPulse: false,
      spinning: false,
      showStopAndSing: false,
      canStopAndSing: false,
    };
  }

  if (snap.lyricGenProgress) {
    const gen = snap.lyricGenProgress;
    const pct = Math.max(0, Math.min(100, Math.round(gen.percent)));
    const isDownloadingPhase = gen.phase === 'downloading' || gen.phase === 'compiling';
    const downloadState: PipelineStepState = isDownloadingPhase ? 'active' : 'done';
    const generateState: PipelineStepState =
      gen.phase === 'transcribing' ? 'active' : gen.phase === 'ready' ? 'done' : 'pending';
    const downloadLabel =
      gen.phase === 'downloading' && !gen.indeterminate && pct > 0
        ? `Download Model (${pct}%)`
        : 'Download Model';
    const generateLabel =
      gen.phase === 'transcribing' && !gen.indeterminate && pct > 0
        ? `Generate Lyrics (${pct}%)`
        : 'Generate Lyrics';

    let genStats = 'Preparing lyric model…';
    if (gen.phase === 'downloading') {
      if (gen.totalBytes && gen.totalBytes > 0) {
        const loadedMb = ((gen.loadedBytes ?? 0) / 1048576).toFixed(0);
        const totalMb = (gen.totalBytes / 1048576).toFixed(0);
        genStats = `Downloaded ${loadedMb} / ${totalMb} MB (saved in browser)`;
      } else {
        genStats = 'Downloading lyric model (saved in browser)…';
      }
    } else if (gen.phase === 'compiling') {
      genStats = 'Preparing lyric model in browser…';
    } else if (gen.phase === 'transcribing') {
      genStats =
        gen.windowIndex && gen.totalWindows
          ? `Listening to isolated vocals (section ${gen.windowIndex} of ${gen.totalWindows})…`
          : 'Listening to isolated vocals…';
    } else {
      genStats = 'Timed lyrics ready!';
    }

    const melodyAlreadyDone = snap.stageStep !== undefined && snap.stageStep >= 5;
    const genSteps: readonly PipelineStepItem[] = [
      { step: 1, label: 'AI Model', state: 'done' },
      { step: 3, label: 'Capture', state: 'done', hidden: snap.isLocalFile === true },
      { step: 4, label: 'Separate', state: 'done' },
      { step: 2, label: 'Lyrics Lookup', state: snap.lyricsFailed ? 'failed' : 'done' },
      { step: 5, label: 'Melody', state: melodyAlreadyDone ? 'done' : 'pending' },
      { step: 6, label: 'Lyrics Alignment', state: gen.phase === 'ready' && melodyAlreadyDone ? 'done' : 'pending' },
    ];

    return {
      visible: true,
      stageStep: melodyAlreadyDone ? 5 : 4,
      steps: genSteps,
      lyricGenSteps: {
        downloadState,
        generateState,
        downloadLabel,
        generateLabel,
      },
      message: gen.message,
      statsText: genStats,
      progressPercent: gen.indeterminate ? 100 : Math.max(4, pct),
      indeterminate: gen.indeterminate,
      indicatorTone: isDownloadingPhase ? 'amber' : 'emerald',
      indicatorPulse: gen.phase !== 'ready',
      spinning: gen.phase !== 'ready',
      showStopAndSing: false,
      canStopAndSing: false,
    };
  }

  if (snap.aiSyncProgress) {
    const pct = Math.max(4, Math.min(100, Math.round(snap.aiSyncProgress.percent)));
    return {
      visible: true,
      stageStep: 6,
      steps: buildPipelineSteps(6, {
        modelReady: true,
        lyricsReady: true,
        ...(snap.lyricsFailed !== undefined ? { lyricsFailed: snap.lyricsFailed } : {}),
        isRecording: false,
        ...(snap.isLocalFile !== undefined ? { isLocalFile: snap.isLocalFile } : {}),
      }),
      lyricGenSteps: null,
      message: snap.aiSyncProgress.message,
      statsText: 'Word-by-word lyric alignment',
      progressPercent: snap.aiSyncProgress.indeterminate ? 100 : pct,
      indeterminate: snap.aiSyncProgress.indeterminate,
      indicatorTone: 'emerald',
      indicatorPulse: true,
      spinning: true,
      showStopAndSing: false,
      canStopAndSing: false,
    };
  }

  if (stageStep === 5 && snap.status !== 'error') {
    const melodySteps = buildPipelineSteps(5, {
      modelReady: true,
      lyricsReady: snap.lyricsReady ?? true,
      ...(snap.lyricsFailed !== undefined ? { lyricsFailed: snap.lyricsFailed } : {}),
      isRecording: false,
      ...(snap.isLocalFile !== undefined ? { isLocalFile: snap.isLocalFile } : {}),
    });
    return {
      visible: true,
      stageStep: 5,
      steps: melodySteps,
      lyricGenSteps: null,
      message: snap.message || 'Generating melody guide…',
      statsText: 'Analyzing vocal pitch contour',
      progressPercent: 100,
      indeterminate: true,
      indicatorTone: 'violet',
      indicatorPulse: true,
      spinning: true,
      showStopAndSing: false,
      canStopAndSing: false,
    };
  }

  const message =
    snap.message ||
    describeCaptureFlowMessage({
      status: snap.status,
      capturedSec: snap.capturedSec,
      separatedSec: snap.separatedSec,
      bufferAheadSec: snap.bufferAheadSec,
      targetInitialBufferSec: snap.targetInitialBufferSec,
      pendingChunks: snap.pendingChunks,
      stageStep,
      ...(snap.modelProgress ? { modelProgress: snap.modelProgress } : {}),
      ...(snap.isRecording !== undefined ? { isRecording: snap.isRecording } : {}),
      ...(snap.totalDurationSec !== undefined ? { totalDurationSec: snap.totalDurationSec } : {}),
      ...(snap.ytRecordingStatus !== undefined ? { ytRecordingStatus: snap.ytRecordingStatus } : {}),
      ...(snap.errorMessage ? { errorMessage: snap.errorMessage } : {}),
    });

  let progressPercent = 10;
  let indeterminate = false;
  let statsText =
    snap.isLocalFile && snap.totalDurationSec !== undefined && snap.totalDurationSec > 0
      ? `Separated ${formatTime(snap.separatedSec)} / ${formatTime(snap.totalDurationSec)}`
      : snap.totalDurationSec !== undefined && snap.totalDurationSec > 0
        ? `Recorded ${formatTime(snap.capturedSec)} / ${formatTime(snap.totalDurationSec)} · Separated ${snap.separatedSec.toFixed(1)}s`
        : `Captured ${snap.capturedSec.toFixed(1)}s · Separated ${snap.separatedSec.toFixed(1)}s`;
  let indicatorTone: LiveStatusTone = 'violet';
  let indicatorPulse = true;
  let spinning = true;

  if (snap.status === 'loading-model') {
    indicatorTone = 'amber';
    spinning = true;
    const mp = snap.modelProgress;
    if (mp) {
      statsText = formatModelLoadStats(mp);
      if (mp.phase === 'downloading') {
        if (mp.percent !== undefined) {
          progressPercent = Math.max(2, Math.min(100, Math.round(mp.percent)));
          indeterminate = false;
        } else {
          progressPercent = 100;
          indeterminate = true;
        }
      } else if (mp.phase === 'compiling') {
        progressPercent = 100;
        indeterminate = true;
      } else {
        progressPercent = 100;
        indeterminate = false;
        spinning = false;
      }
    } else {
      progressPercent = 100;
      indeterminate = true;
      statsText = 'Preparing vocal removal…';
    }
  } else if (snap.status === 'requesting-tab') {
    indicatorTone = stageStep === 2 ? 'sky' : 'amber';
    progressPercent = 100;
    indeterminate = true;
    spinning = true;
    statsText = snap.isLocalFile
      ? 'Decoding audio file…'
      : stageStep === 2
        ? 'Looking up song title & synced lyrics…'
        : 'Confirm tab audio share on this MikroFun tab (speakers auto-muted during capture)…';
  } else if (snap.status === 'buffering-initial') {
    indicatorTone = stageStep === 4 ? 'sky' : 'violet';
    spinning = true;
    const hasDuration = snap.totalDurationSec !== undefined && snap.totalDurationSec > 0;
    const denom = hasDuration ? (snap.totalDurationSec ?? 1) : Math.max(1, snap.targetInitialBufferSec);
    const fillSec = snap.isLocalFile ? snap.separatedSec : Math.max(snap.capturedSec, snap.separatedSec);
    if (fillSec < 0.25) {
      progressPercent = 100;
      indeterminate = true;
    } else {
      progressPercent = Math.max(4, Math.min(100, Math.round((fillSec / denom) * 100)));
      indeterminate = false;
    }
  } else if (snap.status === 'streaming') {
    indicatorTone = snap.isRecording ? 'sky' : 'emerald';
    spinning = Boolean(snap.isRecording || snap.pendingChunks > 0 || snap.isLocalFile);
    if (
      (snap.isRecording || snap.isLocalFile || snap.bufferAheadSec <= 0.05) &&
      snap.totalDurationSec !== undefined &&
      snap.totalDurationSec > 0
    ) {
      const doneSec = snap.isLocalFile ? snap.separatedSec : snap.capturedSec;
      progressPercent = Math.max(
        4,
        Math.min(100, Math.round((doneSec / snap.totalDurationSec) * 100)),
      );
      indeterminate = doneSec < 0.25;
    } else {
      progressPercent = 100;
      indeterminate = false;
    }
  } else if (snap.status === 'error') {
    indicatorTone = 'rose';
    indicatorPulse = false;
    spinning = false;
    progressPercent = 100;
    indeterminate = false;
    statsText = snap.errorMessage || (snap.isLocalFile ? 'Unable to read this audio file.' : 'Capture stopped due to an error.');
  } else if (snap.status === 'paused') {
    const isBuffering =
      snap.ytRecordingStatus === 'buffering' || snap.ytRecordingStatus === 'loading';
    indicatorTone = 'amber';
    indicatorPulse = isBuffering;
    spinning = isBuffering;
    const hasDuration = snap.totalDurationSec !== undefined && snap.totalDurationSec > 0;
    const denom = hasDuration ? (snap.totalDurationSec ?? 1) : Math.max(1, snap.targetInitialBufferSec);
    if (isBuffering && snap.capturedSec < 0.25) {
      progressPercent = 100;
      indeterminate = true;
    } else {
      progressPercent =
        snap.capturedSec > 0
          ? Math.max(4, Math.min(100, Math.round((snap.capturedSec / denom) * 100)))
          : 100;
      indeterminate = isBuffering;
    }
  }

  const showStopAndSing = stageStep < 5 || Boolean(snap.isRecording);
  return {
    visible: true,
    stageStep,
    steps,
    lyricGenSteps: null,
    message,
    statsText,
    progressPercent,
    indeterminate,
    indicatorTone,
    indicatorPulse,
    spinning,
    showStopAndSing,
    canStopAndSing: showStopAndSing && snap.active && snap.separatedSec > 0,
  };
}

/** Derive the compact, always-visible status pill state from capture + playback + YouTube status. */
export function deriveLiveStatusPill(input: LiveStatusPillInput): LiveStatusPillState {
  const { capture, isPlaying, isLoadingTrack, hasStartedPlayback, ytStatus, backgroundModel } = input;

  if (capture?.active) {
    if (capture.lyricGenProgress) {
      const gen = capture.lyricGenProgress;
      const pct = Math.max(0, Math.min(100, Math.round(gen.percent)));
      if (gen.phase === 'downloading') {
        return {
          label: !gen.indeterminate && pct > 0 ? `Downloading Lyric Model (${pct}%)…` : 'Downloading Lyric Model…',
          tone: 'amber',
          pulse: true,
          spinning: true,
        };
      }
      if (gen.phase === 'compiling') {
        return { label: 'Preparing Lyric Model…', tone: 'amber', pulse: true, spinning: true };
      }
      return {
        label: !gen.indeterminate && pct > 0 ? `Generating Lyrics (${pct}%)…` : 'Generating Lyrics…',
        tone: 'emerald',
        pulse: true,
        spinning: true,
      };
    }
    if (capture.aiSyncProgress) {
      const pct = Math.max(0, Math.min(100, Math.round(capture.aiSyncProgress.percent)));
      return {
        label: capture.aiSyncProgress.indeterminate ? 'Syncing lyrics…' : `Syncing lyrics (${pct}%)…`,
        tone: 'amber',
        pulse: true,
        spinning: true,
      };
    }
    if (capture.stageStep === 5 && capture.status !== 'error') {
      return { label: 'Generating Melody…', tone: 'violet', pulse: true, spinning: true };
    }
    if (capture.isLocalFile && capture.status !== 'loading-model') {
      if (capture.status === 'error') {
        return { label: 'Upload Error', tone: 'rose', pulse: false, spinning: false };
      }
      if (capture.status === 'requesting-tab') {
        return { label: 'Reading Audio…', tone: 'sky', pulse: true, spinning: true };
      }
      if (capture.totalDurationSec && capture.totalDurationSec > 0 && capture.separatedSec > 0) {
        const pct = Math.min(99, Math.max(1, Math.round((capture.separatedSec / capture.totalDurationSec) * 100)));
        return { label: `Separating Vocals (${pct}%)…`, tone: 'sky', pulse: true, spinning: true };
      }
      return { label: 'Separating Vocals…', tone: 'sky', pulse: true, spinning: true };
    }
    const step = resolveCaptureStageStep(capture.status, capture.stageStep, {
      pendingChunks: capture.pendingChunks,
      separatedSec: capture.separatedSec,
    });
    switch (capture.status) {
      case 'loading-model': {
        const mp = capture.modelProgress;
        if (mp?.phase === 'compiling') {
          const compileLabel =
            mp.executionProvider === 'webgpu'
              ? 'Compiling WebGPU…'
              : mp.executionProvider === 'wasm'
                ? 'Preparing AI Model…'
                : mp.executionProvider === 'dsp'
                  ? 'Preparing Fast Mode…'
                  : 'Compiling AI Model…';
          return { label: compileLabel, tone: 'amber', pulse: true, spinning: true };
        }
        if (mp?.phase === 'downloading') {
          if (mp.percent !== undefined) {
            return {
              label: `Loading AI Model · ${Math.max(0, Math.min(100, Math.round(mp.percent)))}%`,
              tone: 'amber',
              pulse: true,
              spinning: true,
            };
          }
          if (mp.loadedBytes > 0) {
            return {
              label: `Loading AI Model · ${formatMegabytes(mp.loadedBytes)} MB`,
              tone: 'amber',
              pulse: true,
              spinning: true,
            };
          }
          return { label: 'Loading AI Model…', tone: 'amber', pulse: true, spinning: true };
        }
        if (mp?.phase === 'ready') {
          return { label: 'AI Model Ready', tone: 'emerald', pulse: false, spinning: false };
        }
        return { label: 'Loading AI Model…', tone: 'amber', pulse: true, spinning: true };
      }
      case 'requesting-tab':
        return step === 2
          ? { label: 'Fetching Lyrics & Metadata…', tone: 'sky', pulse: true, spinning: true }
          : { label: 'Confirm Tab Share…', tone: 'amber', pulse: true, spinning: true };
      case 'buffering-initial':
        if (capture.totalDurationSec !== undefined && capture.totalDurationSec > 0) {
          const clock = `${formatTime(capture.capturedSec)} / ${formatTime(capture.totalDurationSec)}`;
          return {
            label:
              step === 4
                ? `Recording YouTube · ${clock} · Separating Vocals…`
                : `Recording YouTube · ${clock}`,
            tone: step === 4 ? 'sky' : 'violet',
            pulse: true,
            spinning: true,
          };
        }
        if (step === 4) {
          return {
            label: `Separating Vocals · ${capture.separatedSec.toFixed(1)}s (${capture.pendingChunks} queued)`,
            tone: 'sky',
            pulse: true,
            spinning: true,
          };
        }
        return {
          label: `YouTube Playing · Buffering ${capture.capturedSec.toFixed(1)}s / ${Math.round(capture.targetInitialBufferSec)}s`,
          tone: 'violet',
          pulse: true,
          spinning: true,
        };
      case 'streaming':
        if (
          (capture.isRecording || capture.bufferAheadSec <= 0.05) &&
          capture.totalDurationSec !== undefined &&
          capture.totalDurationSec > 0
        ) {
          const clock = `${formatTime(capture.capturedSec)} / ${formatTime(capture.totalDurationSec)}`;
          return {
            label: `Recording YouTube · ${clock} · Separating Vocals…`,
            tone: 'sky',
            pulse: true,
            spinning: true,
          };
        }
        if (capture.bufferAheadSec > 0.05) {
          return {
            label: `YouTube Playing · AI Live · ${capture.bufferAheadSec.toFixed(1)}s ahead`,
            tone: 'emerald',
            pulse: true,
            spinning: false,
          };
        }
        return {
          label: `YouTube Playing · Live Separation (${Math.round(capture.separatedSec)}s)`,
          tone: 'emerald',
          pulse: true,
          spinning: true,
        };
      case 'error':
        return { label: 'Capture Error', tone: 'rose', pulse: false, spinning: false };
      case 'paused':
        if (capture.ytRecordingStatus === 'buffering' || capture.ytRecordingStatus === 'loading') {
          return { label: 'YouTube Buffering…', tone: 'amber', pulse: true, spinning: true };
        }
        if (capture.ytRecordingStatus === 'paused') {
          return { label: 'YouTube Paused — Recording Held', tone: 'amber', pulse: false, spinning: false };
        }
        return { label: 'Paused', tone: 'zinc', pulse: false, spinning: false };
      default:
        break;
    }
  }

  if (input.aiSyncLabel && input.aiSyncLabel.trim()) {
    return {
      label: input.aiSyncLabel.trim(),
      tone: 'amber',
      pulse: true,
      spinning: true,
    };
  }

  if (input.melodyGenLabel && input.melodyGenLabel.trim()) {
    return {
      label: input.melodyGenLabel.trim(),
      tone: 'violet',
      pulse: true,
      spinning: true,
    };
  }

  if (isLoadingTrack) {
    return { label: 'Loading Track…', tone: 'sky', pulse: true, spinning: true };
  }

  if (ytStatus === 'buffering') {
    return { label: 'YouTube Buffering…', tone: 'amber', pulse: true, spinning: true };
  }

  if (isPlaying) {
    if (ytStatus === 'playing') {
      return { label: 'YouTube Video Playing', tone: 'emerald', pulse: true, spinning: false };
    }
    if (ytStatus === 'loading') {
      return { label: 'YouTube Buffering…', tone: 'amber', pulse: true, spinning: true };
    }
    return { label: 'Playing · Ambient Stage', tone: 'violet', pulse: true, spinning: false };
  }

  if (hasStartedPlayback || ytStatus === 'paused') {
    if (!hasStartedPlayback && input.hasLoadedTrack) {
      return { label: 'Ready to Sing', tone: 'emerald', pulse: false, spinning: false };
    }
    return { label: 'Paused', tone: 'zinc', pulse: false, spinning: false };
  }

  if (input.hasLoadedTrack) {
    return { label: 'Ready to Sing', tone: 'emerald', pulse: false, spinning: false };
  }

  if (backgroundModel) {
    const mp = backgroundModel.progress;
    const isRoformer = backgroundModel.modelId === 'roformer-webgpu';
    const labelNoun = isRoformer ? 'RoFormer' : 'AI Model';
    if (!backgroundModel.ready && mp) {
      if (mp.phase === 'compiling') {
        return { label: `Compiling ${labelNoun}…`, tone: 'amber', pulse: true, spinning: true };
      }
      if (mp.phase === 'downloading') {
        if (mp.totalBytes !== undefined && mp.totalBytes > 0 && mp.percent !== undefined) {
          const pct = Math.max(0, Math.min(100, Math.round(mp.percent)));
          return {
            label: `Downloading ${labelNoun} · ${formatMegabytes(mp.loadedBytes)} / ${formatMegabytes(mp.totalBytes)} MB (${pct}%)`,
            tone: 'amber',
            pulse: true,
            spinning: true,
          };
        }
        if (mp.percent !== undefined) {
          return {
            label: `Downloading ${labelNoun} · ${Math.max(0, Math.min(100, Math.round(mp.percent)))}%`,
            tone: 'amber',
            pulse: true,
            spinning: true,
          };
        }
        if (mp.loadedBytes > 0) {
          return {
            label: `Downloading ${labelNoun} · ${formatMegabytes(mp.loadedBytes)} MB`,
            tone: 'amber',
            pulse: true,
            spinning: true,
          };
        }
        return { label: `Downloading ${labelNoun}…`, tone: 'amber', pulse: true, spinning: true };
      }
    }
    if (backgroundModel.ready) {
      if (backgroundModel.isPreviewDsp || backgroundModel.provider === 'dsp') {
        return { label: 'Fast Mode', tone: 'emerald', pulse: false, spinning: false };
      }
      return {
        label: isRoformer ? 'RoFormer Ready' : 'AI Ready',
        tone: 'emerald',
        pulse: false,
        spinning: false,
      };
    }
  }

  return { label: 'Ready', tone: 'emerald', pulse: false, spinning: false };
}

/** Derive an inline human-readable pitch cue (`On Pitch`, `Slightly Flat`, `Slightly Sharp`, `Rap Hit`). */
export function derivePitchCue(result: FrameScoreResult | null): PitchCueState {
  if (!result || result.grade === 'inactive') {
    return { label: 'Listening', tone: 'zinc' };
  }
  if (result.grade === 'rap-hit') {
    return { label: 'Rap Hit', tone: 'violet' };
  }
  if (result.grade === 'perfect') {
    return { label: 'On Pitch', tone: 'emerald' };
  }
  if (result.semitoneError !== null) {
    const absErr = Math.abs(result.semitoneError);
    if (result.semitoneError < -0.35) {
      return {
        label: absErr >= 1.5 ? `Flat ${result.semitoneError.toFixed(1)} st` : 'Slightly Flat',
        tone: result.grade === 'miss' ? 'rose' : 'amber',
      };
    }
    if (result.semitoneError > 0.35) {
      return {
        label: absErr >= 1.5 ? `Sharp +${result.semitoneError.toFixed(1)} st` : 'Slightly Sharp',
        tone: result.grade === 'miss' ? 'rose' : 'amber',
      };
    }
  }
  if (result.grade === 'good') {
    return { label: 'On Pitch', tone: 'sky' };
  }
  if (result.grade === 'ok') {
    return { label: 'Close', tone: 'amber' };
  }
  return { label: 'Off Pitch', tone: 'rose' };
}

/** Compute an integer 0..100 accuracy percentage for the circular SVG Accuracy Ring (`null` before any scored frames). */
export function computeSessionAccuracyPercent(score: SessionScoreState): number | null {
  const { perfect, good, ok, miss } = score.counts;
  const total = perfect + good + ok + miss;
  if (total === 0) {
    return null;
  }
  const weighted = perfect * 1.0 + good * 0.8 + ok * 0.45;
  return Math.max(0, Math.min(100, Math.round((weighted / total) * 100)));
}

/** Consumer-friendly Hardware Acceleration status badge for `Settings → Advanced`. */
export function formatHardwareAccelerationStatus(
  status: BackgroundModelStatus | null,
): { readonly label: string; readonly tone: LiveStatusTone; readonly note: string | null } {
  if (!status || !status.ready) {
    return { label: 'Processing: Checking…', tone: 'zinc', note: null };
  }
  if (status.provider === 'webgpu') {
    const label =
      status.gpuEngine === 'builtin-wgsl'
        ? 'GPU Acceleration: Active (Custom GPU Engine)'
        : status.webgpuStftActive
          ? 'GPU Acceleration: Active (Fast Audio Engine)'
          : 'GPU Acceleration: Active';
    return {
      label,
      tone: 'emerald',
      note: null,
    };
  }
  const diag = status.webgpuDiagnostic?.trim();
  const note = diag
    ? /^iOS\b/i.test(diag)
      ? 'iOS safe mode (prevents Safari GPU crash)'
      : `GPU fallback: ${diag}`
    : null;
  if (status.provider === 'wasm') {
    return { label: 'Processing: Standard CPU', tone: 'sky', note };
  }
  return { label: 'Processing: Preview Mode', tone: 'amber', note };
}
