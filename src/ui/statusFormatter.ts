/**
 * Pure status formatting and view-model derivation for MikroFun's 5-step Capture/Loading HUD,
 * always-visible Live Status Pill, circular Accuracy Ring, and inline Pitch Cue readout.
 *
 * Kept strictly DOM-free so both runtime views (`stageView.ts`, `captureFlow.ts`,
 * `appController.ts`) and Vitest unit tests share one canonical source of truth.
 */

import type {
  CaptureStatus,
  FrameScoreResult,
  ModelLoadProgress,
  SeparationModelId,
  SessionScoreState,
  YouTubePlaybackStatus,
} from '../types/karaoke';
import { formatTime } from './formatters';

/** Ordered 5-step pipeline stages displayed inside the Capture/Loading HUD. */
export type CaptureStageStep = 1 | 2 | 3 | 4 | 5;

/** Visual state for each step badge inside the 5-step Capture/Loading HUD pipeline. */
export type PipelineStepState = 'pending' | 'active' | 'done';

/** Semantic visual tone shared by status pills, dots, pitch cues, and HUD badges. */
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
  readonly totalDurationSec?: number;
  readonly ytRecordingStatus?: YouTubePlaybackStatus;
  readonly advancedSeparation?: boolean;
  readonly errorMessage?: string;
}

/** Optional parallel completion flags for the 5-step Capture/Loading HUD pipeline. */
export interface PipelineStepFlags {
  readonly modelReady?: boolean;
  readonly lyricsReady?: boolean;
  readonly isModelLoading?: boolean;
}

/** Single step item rendered inside the 5-step Capture/Loading HUD indicator. */
export interface PipelineStepItem {
  readonly step: CaptureStageStep;
  readonly label: string;
  readonly state: PipelineStepState;
}

/** Complete stateless view model for `[data-testid="capture-hud"]`. */
export interface CaptureHudViewModel {
  readonly visible: boolean;
  readonly stageStep: CaptureStageStep;
  readonly steps: readonly PipelineStepItem[];
  readonly message: string;
  readonly statsText: string;
  readonly progressPercent: number;
  readonly indeterminate: boolean;
  readonly modelBadgeText: string;
  readonly modelBadgeTone: 'amber' | 'emerald' | 'sky';
  readonly indicatorTone: LiveStatusTone;
  readonly indicatorPulse: boolean;
}

/** Background model preload status surfaced quietly before any YouTube URL is entered. */
export interface BackgroundModelStatus {
  readonly progress: ModelLoadProgress | null;
  readonly ready: boolean;
  readonly provider: 'webgpu' | 'wasm' | 'dsp';
  readonly isPreviewDsp: boolean;
}

/** Inputs required to derive the always-visible `[data-testid="live-status-pill"]`. */
export interface LiveStatusPillInput {
  readonly capture: CaptureStatusViewInput | null;
  readonly isPlaying: boolean;
  readonly isLoadingTrack: boolean;
  readonly hasStartedPlayback: boolean;
  readonly ytStatus: YouTubePlaybackStatus;
  readonly backgroundModel?: BackgroundModelStatus | null;
}

/** Resolved display state for `[data-testid="live-status-pill"]`. */
export interface LiveStatusPillState {
  readonly label: string;
  readonly tone: LiveStatusTone;
  readonly pulse: boolean;
}

/** Compact inline pitch cue displayed next to the hugging Editorial pitch ribbon. */
export interface PitchCueState {
  readonly label: string;
  readonly tone: LiveStatusTone;
}

const PIPELINE_STEP_LABELS: readonly { readonly step: CaptureStageStep; readonly label: string }[] = [
  { step: 1, label: '1. Lyrics' },
  { step: 2, label: '2. AI Model' },
  { step: 3, label: '3. Capture' },
  { step: 4, label: '4. Separate' },
  { step: 5, label: '5. Sync / Live' },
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
      return 'Mid/Side DSP';
  }
}

/** Resolve which of the 5 pipeline stages is currently active for a capture snapshot. */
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
      return 2;
    case 'requesting-tab':
      return 3;
    case 'buffering-initial':
      return (context?.pendingChunks ?? 0) > 0 || (context?.separatedSec ?? 0) > 0 ? 4 : 3;
    case 'streaming':
    case 'paused':
      return 5;
    case 'idle':
    case 'stopped':
    case 'error':
      return 1;
  }
}

/**
 * Compute `done` / `active` / `pending` states for all 5 pipeline steps.
 * Supports background-preloaded Step 2 (`modelReady: true`) and parallel Step 1 + Step 3 execution.
 */
export function buildPipelineSteps(
  activeStep: CaptureStageStep,
  flags?: PipelineStepFlags,
): readonly PipelineStepItem[] {
  return PIPELINE_STEP_LABELS.map(({ step, label }) => {
    let state: PipelineStepState =
      step < activeStep ? 'done' : step === activeStep ? 'active' : 'pending';

    if (step === 1 && flags?.lyricsReady !== undefined) {
      state = flags.lyricsReady ? 'done' : 'active';
    } else if (step === 2) {
      if (flags?.modelReady === true) {
        state = 'done';
      } else if (flags?.isModelLoading === true || flags?.modelReady === false) {
        state = 'active';
      }
    }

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
      return step === 1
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
      return `YouTube playing · Capturing tab audio (${params.capturedSec.toFixed(1)}s / ${params.targetInitialBufferSec.toFixed(1)}s)`;
    }
    case 'streaming':
      if (params.totalDurationSec !== undefined && params.totalDurationSec > 0 && params.bufferAheadSec <= 0.05) {
        return `Recording YouTube · ${formatTime(params.capturedSec)} / ${formatTime(params.totalDurationSec)} · Separating Vocals…`;
      }
      return `YouTube playing · Live karaoke (${params.separatedSec.toFixed(1)}s separated · ${params.bufferAheadSec.toFixed(1)}s ahead)`;
    case 'paused':
      if (params.ytRecordingStatus === 'buffering' || params.ytRecordingStatus === 'loading') {
        return 'YouTube buffering — recording paused cleanly (zero silent gaps)…';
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
    ...(snap.status === 'loading-model' ? { isModelLoading: true } : {}),
  });

  if (!snap.active) {
    return {
      visible: false,
      stageStep,
      steps,
      message: '',
      statsText: '',
      progressPercent: 0,
      indeterminate: false,
      modelBadgeText: 'Preview DSP · Mid/Side',
      modelBadgeTone: 'amber',
      indicatorTone: 'zinc',
      indicatorPulse: false,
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
      ...(snap.totalDurationSec !== undefined ? { totalDurationSec: snap.totalDurationSec } : {}),
      ...(snap.ytRecordingStatus !== undefined ? { ytRecordingStatus: snap.ytRecordingStatus } : {}),
      ...(snap.errorMessage ? { errorMessage: snap.errorMessage } : {}),
    });

  let progressPercent = 10;
  let indeterminate = false;
  let statsText =
    snap.totalDurationSec !== undefined && snap.totalDurationSec > 0
      ? `Recorded ${formatTime(snap.capturedSec)} / ${formatTime(snap.totalDurationSec)} · Separated ${snap.separatedSec.toFixed(1)}s · Queue ${snap.pendingChunks}`
      : `Captured ${snap.capturedSec.toFixed(1)}s · Separated ${snap.separatedSec.toFixed(1)}s · Ahead ${snap.bufferAheadSec.toFixed(1)}s · Queue ${snap.pendingChunks}`;
  let indicatorTone: LiveStatusTone = 'violet';
  let indicatorPulse = true;

  if (snap.status === 'loading-model') {
    indicatorTone = 'amber';
    const mp = snap.modelProgress;
    if (mp) {
      statsText = formatModelLoadStats(mp);
      if (mp.phase === 'downloading') {
        if (mp.percent !== undefined) {
          progressPercent = Math.max(2, Math.min(100, Math.round(mp.percent)));
          indeterminate = false;
        } else {
          progressPercent = 45;
          indeterminate = true;
        }
      } else if (mp.phase === 'compiling') {
        progressPercent = 100;
        indeterminate = true;
      } else {
        progressPercent = 100;
        indeterminate = false;
      }
    } else {
      progressPercent = 20;
      indeterminate = true;
      statsText = 'Preparing separation engine…';
    }
  } else if (snap.status === 'requesting-tab') {
    indicatorTone = stageStep === 1 ? 'sky' : 'amber';
    progressPercent = stageStep === 1 ? 25 : 18;
    indeterminate = true;
    statsText =
      stageStep === 1
        ? 'Looking up YouTube title, SponsorBlock intro & synced lyrics…'
        : 'Confirm tab audio share on this MikroFun tab (speakers auto-muted during capture)…';
  } else if (snap.status === 'buffering-initial') {
    indicatorTone = stageStep === 4 ? 'sky' : 'violet';
    const denom =
      snap.totalDurationSec !== undefined && snap.totalDurationSec > 0
        ? snap.totalDurationSec
        : Math.max(1, snap.targetInitialBufferSec);
    const fillSec = Math.max(snap.capturedSec, snap.separatedSec);
    progressPercent = Math.max(4, Math.min(100, Math.round((fillSec / denom) * 100)));
    indeterminate = false;
  } else if (snap.status === 'streaming') {
    indicatorTone = 'emerald';
    if (snap.totalDurationSec !== undefined && snap.totalDurationSec > 0 && snap.bufferAheadSec <= 0.05) {
      progressPercent = Math.max(
        4,
        Math.min(100, Math.round((snap.capturedSec / snap.totalDurationSec) * 100)),
      );
    } else {
      progressPercent = 100;
    }
    indeterminate = false;
  } else if (snap.status === 'error') {
    indicatorTone = 'rose';
    indicatorPulse = false;
    progressPercent = 100;
    indeterminate = false;
    statsText = snap.errorMessage || 'Capture stopped due to an error.';
  } else if (snap.status === 'paused') {
    const isBuffering =
      snap.ytRecordingStatus === 'buffering' || snap.ytRecordingStatus === 'loading';
    indicatorTone = isBuffering ? 'amber' : 'amber';
    indicatorPulse = isBuffering;
    const denom =
      snap.totalDurationSec !== undefined && snap.totalDurationSec > 0
        ? snap.totalDurationSec
        : Math.max(1, snap.targetInitialBufferSec);
    progressPercent =
      snap.capturedSec > 0
        ? Math.max(4, Math.min(100, Math.round((snap.capturedSec / denom) * 100)))
        : 12;
    indeterminate = isBuffering && snap.capturedSec === 0;
  }

  const provider = snap.modelProgress?.executionProvider;
  const advPrefix = snap.advancedSeparation ? 'Advanced · ' : '';
  let modelBadgeText: string;
  let modelBadgeTone: 'amber' | 'emerald' | 'sky';
  if (snap.isPreviewDsp || provider === 'dsp') {
    modelBadgeText = snap.advancedSeparation
      ? 'Advanced Mode · Preview DSP'
      : 'Preview DSP · Mid/Side';
    modelBadgeTone = 'amber';
  } else if (provider === 'wasm') {
    modelBadgeText = `${advPrefix}${snap.modelId} · WASM`;
    modelBadgeTone = 'sky';
  } else if (provider === 'webgpu') {
    modelBadgeText = `${advPrefix}${snap.modelId} · WebGPU`;
    modelBadgeTone = 'emerald';
  } else if (snap.status === 'loading-model') {
    modelBadgeText = `${advPrefix}${snap.modelId} · Loading`;
    modelBadgeTone = 'amber';
  } else {
    modelBadgeText = `${advPrefix}${snap.modelId} (WebGPU)`;
    modelBadgeTone = 'emerald';
  }

  return {
    visible: true,
    stageStep,
    steps,
    message,
    statsText,
    progressPercent,
    indeterminate,
    modelBadgeText,
    modelBadgeTone,
    indicatorTone,
    indicatorPulse,
  };
}

/** Derive the compact, always-visible status pill state from capture + playback + YouTube status. */
export function deriveLiveStatusPill(input: LiveStatusPillInput): LiveStatusPillState {
  const { capture, isPlaying, isLoadingTrack, hasStartedPlayback, ytStatus, backgroundModel } = input;

  if (capture?.active) {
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
                ? 'Compiling WASM…'
                : mp.executionProvider === 'dsp'
                  ? 'Preparing Preview DSP…'
                  : 'Compiling AI Model…';
          return { label: compileLabel, tone: 'amber', pulse: true };
        }
        if (mp?.phase === 'downloading') {
          if (mp.percent !== undefined) {
            return {
              label: `Loading AI Model · ${Math.max(0, Math.min(100, Math.round(mp.percent)))}%`,
              tone: 'amber',
              pulse: true,
            };
          }
          if (mp.loadedBytes > 0) {
            return {
              label: `Loading AI Model · ${formatMegabytes(mp.loadedBytes)} MB`,
              tone: 'amber',
              pulse: true,
            };
          }
          return { label: 'Loading AI Model…', tone: 'amber', pulse: true };
        }
        if (mp?.phase === 'ready') {
          return { label: 'AI Model Ready', tone: 'emerald', pulse: false };
        }
        return { label: 'Loading AI Model…', tone: 'amber', pulse: true };
      }
      case 'requesting-tab':
        return step === 1
          ? { label: 'Fetching Lyrics & Metadata…', tone: 'sky', pulse: true }
          : { label: 'Confirm Tab Share…', tone: 'amber', pulse: true };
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
          };
        }
        if (step === 4) {
          return {
            label: `Separating Vocals · ${capture.separatedSec.toFixed(1)}s (${capture.pendingChunks} queued)`,
            tone: 'sky',
            pulse: true,
          };
        }
        return {
          label: `YouTube Playing · Buffering ${capture.capturedSec.toFixed(1)}s / ${Math.round(capture.targetInitialBufferSec)}s`,
          tone: 'violet',
          pulse: true,
        };
      case 'streaming':
        if (capture.totalDurationSec !== undefined && capture.totalDurationSec > 0 && capture.bufferAheadSec <= 0.05) {
          const clock = `${formatTime(capture.capturedSec)} / ${formatTime(capture.totalDurationSec)}`;
          return {
            label: `Recording YouTube · ${clock} · Separating Vocals…`,
            tone: 'sky',
            pulse: true,
          };
        }
        if (capture.bufferAheadSec > 0.05) {
          return {
            label: `YouTube Playing · AI Live · ${capture.bufferAheadSec.toFixed(1)}s ahead`,
            tone: 'emerald',
            pulse: true,
          };
        }
        return {
          label: `YouTube Playing · Live Separation (${Math.round(capture.separatedSec)}s)`,
          tone: 'emerald',
          pulse: true,
        };
      case 'error':
        return { label: 'Capture Error', tone: 'rose', pulse: false };
      case 'paused':
        if (capture.ytRecordingStatus === 'buffering' || capture.ytRecordingStatus === 'loading') {
          return { label: 'YouTube Buffering…', tone: 'amber', pulse: true };
        }
        if (capture.ytRecordingStatus === 'paused') {
          return { label: 'YouTube Paused — Recording Held', tone: 'amber', pulse: false };
        }
        return { label: 'Paused', tone: 'zinc', pulse: false };
      default:
        break;
    }
  }

  if (isLoadingTrack) {
    return { label: 'Loading Track…', tone: 'sky', pulse: true };
  }

  if (ytStatus === 'buffering') {
    return { label: 'YouTube Buffering…', tone: 'amber', pulse: true };
  }

  if (isPlaying) {
    if (ytStatus === 'playing') {
      return { label: 'YouTube Video Playing', tone: 'emerald', pulse: true };
    }
    if (ytStatus === 'loading') {
      return { label: 'YouTube Buffering…', tone: 'amber', pulse: true };
    }
    return { label: 'Playing · Ambient Stage', tone: 'violet', pulse: true };
  }

  if (hasStartedPlayback || ytStatus === 'paused') {
    return { label: 'Paused', tone: 'zinc', pulse: false };
  }

  if (backgroundModel) {
    const mp = backgroundModel.progress;
    if (!backgroundModel.ready && mp) {
      if (mp.phase === 'compiling') {
        const compileLabel =
          mp.executionProvider === 'webgpu'
            ? 'Preloading WebGPU…'
            : mp.executionProvider === 'wasm'
              ? 'Preloading WASM…'
              : 'Preloading AI Model…';
        return { label: compileLabel, tone: 'amber', pulse: true };
      }
      if (mp.phase === 'downloading') {
        if (mp.percent !== undefined) {
          return {
            label: `Preloading AI Model · ${Math.max(0, Math.min(100, Math.round(mp.percent)))}%`,
            tone: 'amber',
            pulse: true,
          };
        }
        if (mp.loadedBytes > 0) {
          return {
            label: `Preloading AI Model · ${formatMegabytes(mp.loadedBytes)} MB`,
            tone: 'amber',
            pulse: true,
          };
        }
        return { label: 'Preloading AI Model…', tone: 'amber', pulse: true };
      }
    }
    if (backgroundModel.ready) {
      if (backgroundModel.isPreviewDsp || backgroundModel.provider === 'dsp') {
        return { label: 'Preview DSP Ready', tone: 'emerald', pulse: false };
      }
      if (backgroundModel.provider === 'webgpu') {
        return { label: 'AI Ready · WebGPU', tone: 'emerald', pulse: false };
      }
      return { label: 'AI Ready · WASM', tone: 'emerald', pulse: false };
    }
  }

  return { label: 'Ready', tone: 'emerald', pulse: false };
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
