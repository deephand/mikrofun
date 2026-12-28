/**
 * Chrome `getDisplayMedia()` rolling tab-audio capture pipeline.
 *
 * Why `suppressLocalAudioPlayback: true`:
 * When capturing a YouTube browser tab, Chrome would otherwise play the raw
 * unseparated YouTube audio out of the user's speakers at the same time our
 * Web Audio engine plays the karaoke instrumental ~10 seconds later. Enabling
 * `suppressLocalAudioPlayback` mutes the shared tab locally while still routing
 * full-fidelity stereo PCM into our `AudioWorkletNode`.
 */

import type {
  AudioChunk,
  CaptureState,
  CaptureStatus,
  SeparationModelId,
} from '../types/karaoke';

const DEFAULT_CHUNK_DURATION_SEC = 8.0;
const DEFAULT_OVERLAP_SEC = 1.5;
const MIN_FINAL_CHUNK_SEC = 0.5;
const WORKLET_URL = './worklets/capture-processor.js';
const WORKLET_NAME = 'tab-capture-processor';

/** Tab-capture target mode (`current-tab` for single-tab embedded capture, `external-tab` for companion tab). */
export type TabCaptureMode = 'current-tab' | 'external-tab';

/** Chrome-specific audio constraints accepted by `navigator.mediaDevices.getDisplayMedia`. */
interface ChromeTabAudioConstraints extends MediaTrackConstraints {
  suppressLocalAudioPlayback?: boolean;
}

interface ChromeDisplayMediaOptions extends DisplayMediaStreamOptions {
  audio: boolean | ChromeTabAudioConstraints;
  preferCurrentTab?: boolean;
  selfBrowserSurface?: 'include' | 'exclude';
}

interface WorkletPcmMessage {
  readonly type: 'pcm';
  readonly left: Float32Array;
  readonly right: Float32Array;
  readonly sampleRate: number;
}

export interface RollingTabCaptureOptions {
  /** Sliding chunk window duration in seconds (default: `8.0`). */
  readonly chunkDurationSec?: number;
  /** Overlap between adjacent chunks in seconds (default: `1.5`, giving a `6.5 s` hop). */
  readonly overlapSec?: number;
  /** Capture this tab (`current-tab`, default) or an external browser tab (`external-tab`). */
  readonly captureMode?: TabCaptureMode;
  /** Start capture paused until `setPaused(false)` is called (default: `false`). */
  readonly startPaused?: boolean;
  /** Active separation model reported in `CaptureState`. */
  readonly modelId?: SeparationModelId;
  /** Whether WebGPU is available in the current browser. */
  readonly webgpuAvailable?: boolean;
  /** Optional override for the AudioWorklet module URL. */
  readonly workletUrl?: string;
  /** Called whenever a complete `AudioChunk` is ready for separation. */
  readonly onChunk?: (chunk: AudioChunk) => void;
  /** Called whenever observable `CaptureState` changes. */
  readonly onStateChange?: (state: CaptureState) => void;
}

/**
 * Open a companion YouTube window/tab so the user can pick it immediately in Chrome's
 * tab-share picker without hunting through dozens of browser tabs.
 */
export function openYouTubeCapturePopup(videoId: string, startSeconds?: number): Window | null {
  if (typeof window === 'undefined') {
    return null;
  }
  const timeParam =
    startSeconds !== undefined && startSeconds > 0 ? `&t=${Math.floor(startSeconds)}s` : '';
  const url = `https://www.youtube.com/watch?v=${encodeURIComponent(videoId)}${timeParam}`;
  return window.open(url, 'karaoke-youtube-source', 'width=960,height=600');
}

/** Check whether the current browser exposes `navigator.mediaDevices.getDisplayMedia`. */
export function isTabAudioCaptureSupported(): boolean {
  return (
    typeof navigator !== 'undefined' &&
    typeof navigator.mediaDevices !== 'undefined' &&
    typeof navigator.mediaDevices.getDisplayMedia === 'function'
  );
}

/**
 * Captures stereo PCM from a Chrome browser tab and emits overlapping `AudioChunk`s
 * (`8.0 s` window, `1.5 s` overlap -> `6.5 s` hop) for rolling vocal separation.
 */
export class RollingTabCapture {
  private readonly chunkDurationSec: number;
  private readonly overlapSec: number;
  private readonly captureMode: TabCaptureMode;
  private readonly startPaused: boolean;
  private readonly workletUrl: string;
  private readonly onChunk?: (chunk: AudioChunk) => void;
  private readonly onStateChange?: (state: CaptureState) => void;

  private state: CaptureState;
  private mediaStream: MediaStream | null = null;
  private audioCtx: AudioContext | null = null;
  private sourceNode: MediaStreamAudioSourceNode | null = null;
  private workletNode: AudioWorkletNode | null = null;
  private silentGain: GainNode | null = null;

  private paused: boolean;
  private statusBeforePause: CaptureStatus = 'buffering-initial';

  private pendingLeft: Float32Array[] = [];
  private pendingRight: Float32Array[] = [];
  private bufferedSamples = 0;
  private totalCapturedSamples = 0;
  private emittedSampleCursor = 0;
  private nextChunkIndex = 0;
  private sampleRate = 44100;

  constructor(options: RollingTabCaptureOptions = {}) {
    this.chunkDurationSec = options.chunkDurationSec ?? DEFAULT_CHUNK_DURATION_SEC;
    this.overlapSec = options.overlapSec ?? DEFAULT_OVERLAP_SEC;
    if (this.overlapSec >= this.chunkDurationSec) {
      throw new Error('overlapSec must be strictly less than chunkDurationSec.');
    }
    this.captureMode = options.captureMode ?? 'current-tab';
    this.startPaused = options.startPaused ?? false;
    this.paused = this.startPaused;
    this.workletUrl = options.workletUrl ?? WORKLET_URL;
    this.onChunk = options.onChunk;
    this.onStateChange = options.onStateChange;

    this.state = {
      status: 'idle',
      chunkDurationSec: this.chunkDurationSec,
      capturedDurationSec: 0,
      separatedDurationSec: 0,
      bufferAheadSec: 0,
      modelId: options.modelId ?? 'dsp-midside',
      webgpuAvailable: options.webgpuAvailable ?? false,
      pendingChunks: 0,
    };
  }

  getState(): CaptureState {
    return this.state;
  }

  /** Return `true` while incoming PCM capture is paused (e.g. YouTube buffering or paused). */
  isPaused(): boolean {
    return this.paused;
  }

  /**
   * Pause or resume PCM ingestion cleanly without injecting silent gaps into the timeline.
   * Transitions `status` to `'paused'` while paused and restores `'buffering-initial'` or
   * `'streaming'` when resumed.
   */
  setPaused(paused: boolean): void {
    this.paused = paused;

    if (
      this.state.status === 'stopped' ||
      this.state.status === 'error' ||
      this.state.status === 'requesting-tab'
    ) {
      return;
    }

    if (paused) {
      if (this.state.status === 'buffering-initial' || this.state.status === 'streaming') {
        this.statusBeforePause = this.state.status;
      } else if (this.state.status === 'idle') {
        this.statusBeforePause =
          this.state.separatedDurationSec >= this.chunkDurationSec
            ? 'streaming'
            : 'buffering-initial';
      }
      if (this.state.status !== 'paused') {
        this.patchState({ status: 'paused' });
      }
      return;
    }

    if (this.state.status === 'paused') {
      const restored: CaptureStatus =
        this.statusBeforePause === 'streaming' ||
        this.state.separatedDurationSec >= this.chunkDurationSec
          ? 'streaming'
          : 'buffering-initial';
      this.patchState({ status: restored });
    }
  }

  /** Update downstream separation progress so UI meters reflect real buffer health. */
  updateSeparationProgress(
    separatedDurationSec: number,
    bufferAheadSec: number,
    pendingChunks: number
  ): void {
    if (
      this.state.status === 'paused' &&
      this.statusBeforePause === 'buffering-initial' &&
      separatedDurationSec >= this.chunkDurationSec
    ) {
      this.statusBeforePause = 'streaming';
    }

    const nextStatus: CaptureStatus =
      this.state.status === 'buffering-initial' && separatedDurationSec >= this.chunkDurationSec
        ? 'streaming'
        : this.state.status;
    if (nextStatus === 'streaming') {
      this.statusBeforePause = 'streaming';
    }
    this.patchState({
      status: nextStatus,
      separatedDurationSec,
      bufferAheadSec,
      pendingChunks,
    });
  }

  /**
   * Prompt the user to share browser tab audio and begin streaming overlapping chunks.
   * Defaults to single-tab `'current-tab'` capture (`preferCurrentTab: true`,
   * `selfBrowserSurface: 'include'`, `suppressLocalAudioPlayback: true`).
   */
  async start(): Promise<void> {
    if (!isTabAudioCaptureSupported()) {
      const msg =
        'Tab audio capture requires desktop Chrome or Edge (`getDisplayMedia` with tab audio). ' +
        'Safari, Firefox, and mobile browsers do not support browser-tab audio capture.';
      this.patchState({ status: 'error', errorMessage: msg });
      throw new Error(msg);
    }

    this.stop();
    this.resetBuffers();
    this.paused = this.startPaused;
    this.statusBeforePause = 'buffering-initial';
    this.patchState({ status: 'requesting-tab', errorMessage: undefined });

    let stream: MediaStream;
    try {
      const audioConstraints: ChromeTabAudioConstraints = {
        suppressLocalAudioPlayback: true,
        autoGainControl: false,
        noiseSuppression: false,
        echoCancellation: false,
      };
      const options: ChromeDisplayMediaOptions =
        this.captureMode === 'current-tab'
          ? {
              video: true,
              audio: audioConstraints,
              preferCurrentTab: true,
              selfBrowserSurface: 'include',
            }
          : {
              video: true,
              audio: audioConstraints,
              selfBrowserSurface: 'exclude',
            };
      stream = await navigator.mediaDevices.getDisplayMedia(options);
    } catch (error) {
      const msg = classifyCaptureError(error);
      this.patchState({ status: 'error', errorMessage: msg });
      throw new Error(msg);
    }

    if (stream.getAudioTracks().length === 0) {
      stopAllTracks(stream);
      const msg =
        'No tab audio track was shared. Please choose a Chrome Tab and keep "Also share tab audio" checked.';
      this.patchState({ status: 'error', errorMessage: msg });
      throw new Error(msg);
    }

    // Keep the video track alive (Chrome ends the share session if the video track is stopped)
    // and clean up cleanly if the user stops tab sharing from Chrome's banner.
    this.mediaStream = stream;
    const audioTrack = stream.getAudioTracks()[0];
    audioTrack?.addEventListener('ended', () => {
      if (
        this.state.status === 'buffering-initial' ||
        this.state.status === 'streaming' ||
        this.state.status === 'paused'
      ) {
        this.stop();
      }
    });

    await this.attachWorkletGraph(stream);
    this.patchState({
      status: this.paused ? 'paused' : 'buffering-initial',
      errorMessage: undefined,
    });
  }

  private async attachWorkletGraph(stream: MediaStream): Promise<void> {
    const ctx = new AudioContext({ latencyHint: 'interactive' });
    this.audioCtx = ctx;
    this.sampleRate = ctx.sampleRate;

    await ctx.audioWorklet.addModule(this.workletUrl);

    const source = ctx.createMediaStreamSource(stream);
    const worklet = new AudioWorkletNode(ctx, WORKLET_NAME, {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      outputChannelCount: [2],
    });
    // Route through a zero-gain sink so Chromium's audio graph always pulls `process()`.
    const silent = ctx.createGain();
    silent.gain.value = 0;

    worklet.port.onmessage = (event: MessageEvent<WorkletPcmMessage>) => {
      if (event.data && event.data.type === 'pcm') {
        this.handleIncomingPcm(event.data.left, event.data.right, event.data.sampleRate);
      }
    };

    source.connect(worklet);
    worklet.connect(silent);
    silent.connect(ctx.destination);

    if (ctx.state === 'suspended') {
      await ctx.resume();
    }

    this.sourceNode = source;
    this.workletNode = worklet;
    this.silentGain = silent;
  }

  /**
   * Append incoming stereo PCM from the worklet and emit complete overlapping `AudioChunk`s.
   * Kept public-safe via `pushPcm` so unit tests can drive chunking deterministically
   * without mocking Chrome's screen-share picker.
   */
  pushPcm(left: Float32Array, right: Float32Array, sampleRate: number): void {
    this.handleIncomingPcm(left, right, sampleRate);
  }

  /**
   * Emit any remaining buffered song tail (`>= 0.5 s` of new unemitted audio) as a final
   * chunk so the end of the song is never truncated when YouTube finishes or capture stops.
   */
  flushFinalChunk(): void {
    if (this.bufferedSamples === 0 || this.sampleRate <= 0) {
      return;
    }

    const minFinalSamples = Math.round(MIN_FINAL_CHUNK_SEC * this.sampleRate);
    const overlapSamples = Math.round(this.overlapSec * this.sampleRate);
    const unemittedSamples =
      this.nextChunkIndex === 0
        ? this.bufferedSamples
        : Math.max(0, this.bufferedSamples - overlapSamples);

    if (unemittedSamples < minFinalSamples) {
      return;
    }

    const merged = flattenQueues(this.pendingLeft, this.pendingRight, this.bufferedSamples);
    const chunk: AudioChunk = {
      index: this.nextChunkIndex,
      startSec: this.emittedSampleCursor / this.sampleRate,
      durationSec: this.bufferedSamples / this.sampleRate,
      sampleRate: this.sampleRate,
      left: merged.left,
      right: merged.right,
    };

    this.pendingLeft = [];
    this.pendingRight = [];
    this.emittedSampleCursor += this.bufferedSamples;
    this.bufferedSamples = 0;
    this.nextChunkIndex += 1;

    this.onChunk?.(chunk);
  }

  private handleIncomingPcm(left: Float32Array, right: Float32Array, sampleRate: number): void {
    if (this.paused || left.length === 0) {
      return;
    }
    this.sampleRate = sampleRate;
    this.pendingLeft.push(left);
    this.pendingRight.push(right);
    this.bufferedSamples += left.length;
    this.totalCapturedSamples += left.length;

    const windowSamples = Math.round(this.chunkDurationSec * this.sampleRate);
    const overlapSamples = Math.round(this.overlapSec * this.sampleRate);
    const hopSamples = Math.max(1, windowSamples - overlapSamples);

    while (this.bufferedSamples >= windowSamples) {
      const merged = flattenQueues(this.pendingLeft, this.pendingRight, this.bufferedSamples);
      const chunkLeft = merged.left.slice(0, windowSamples);
      const chunkRight = merged.right.slice(0, windowSamples);

      const chunk: AudioChunk = {
        index: this.nextChunkIndex,
        startSec: this.emittedSampleCursor / this.sampleRate,
        durationSec: windowSamples / this.sampleRate,
        sampleRate: this.sampleRate,
        left: chunkLeft,
        right: chunkRight,
      };

      // Retain the overlap tail for the next window by advancing by `hopSamples`.
      const tailLeft = merged.left.slice(hopSamples);
      const tailRight = merged.right.slice(hopSamples);
      this.pendingLeft = tailLeft.length > 0 ? [tailLeft] : [];
      this.pendingRight = tailRight.length > 0 ? [tailRight] : [];
      this.bufferedSamples = tailLeft.length;
      this.emittedSampleCursor += hopSamples;
      this.nextChunkIndex += 1;

      this.onChunk?.(chunk);
    }

    this.patchState({
      capturedDurationSec: this.totalCapturedSamples / this.sampleRate,
    });
  }

  /** Stop tab capture, disconnect AudioWorklet nodes, and release MediaStream tracks. */
  stop(): void {
    if (this.workletNode) {
      try {
        this.workletNode.port.postMessage({ type: 'stop' });
        this.workletNode.disconnect();
      } catch {
        // Ignore teardown errors if context was already closed.
      }
      this.workletNode = null;
    }
    this.sourceNode?.disconnect();
    this.sourceNode = null;
    this.silentGain?.disconnect();
    this.silentGain = null;

    if (this.mediaStream) {
      stopAllTracks(this.mediaStream);
      this.mediaStream = null;
    }
    if (this.audioCtx) {
      void this.audioCtx.close().catch(() => undefined);
      this.audioCtx = null;
    }

    if (this.state.status !== 'idle' && this.state.status !== 'error') {
      this.patchState({ status: 'stopped', pendingChunks: 0 });
    }
  }

  private resetBuffers(): void {
    this.pendingLeft = [];
    this.pendingRight = [];
    this.bufferedSamples = 0;
    this.totalCapturedSamples = 0;
    this.emittedSampleCursor = 0;
    this.nextChunkIndex = 0;
  }

  private patchState(partial: Partial<CaptureState>): void {
    this.state = { ...this.state, ...partial };
    this.onStateChange?.(this.state);
  }
}

function flattenQueues(
  leftQueue: readonly Float32Array[],
  rightQueue: readonly Float32Array[],
  totalSamples: number
): { left: Float32Array; right: Float32Array } {
  const left = new Float32Array(totalSamples);
  const right = new Float32Array(totalSamples);
  let offset = 0;
  for (let i = 0; i < leftQueue.length; i++) {
    const lBlock = leftQueue[i];
    const rBlock = rightQueue[i];
    if (!lBlock || !rBlock) {
      continue;
    }
    left.set(lBlock, offset);
    right.set(rBlock, offset);
    offset += lBlock.length;
  }
  return { left, right };
}

function stopAllTracks(stream: MediaStream): void {
  for (const track of stream.getTracks()) {
    track.stop();
  }
}

function classifyCaptureError(error: unknown): string {
  if (error instanceof DOMException) {
    if (error.name === 'NotAllowedError') {
      return 'Tab capture was cancelled or blocked. Click Start Capture again and select the YouTube tab.';
    }
    if (error.name === 'NotSupportedError') {
      return 'This browser does not support tab audio capture. Please use desktop Chrome or Edge.';
    }
  }
  return error instanceof Error ? error.message : 'Failed to start tab audio capture.';
}
