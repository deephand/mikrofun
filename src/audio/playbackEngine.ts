/**
 * Sample-accurate Web Audio master clock and dual-mode karaoke playback engine.
 *
 * Supports two playback modes under one unified API:
 *  1. **Full-track seekable mode** (1-click Demo tracks & OPFS-cached songs):
 *     Decodes complete instrumental, isolated vocal, and optional original mix buffers
 *     with lockstep start/pause/seek and 15 ms click-free gain crossfades.
 *  2. **Streaming rolling-chunk mode** (live Chrome tab-capture karaoke):
 *     Schedules Hann-windowed `SeparatedChunk`s sample-accurately onto the Web Audio
 *     timeline as they emerge from `separation.worker.ts`, holding playback until the
 *     initial ~10-second lookahead buffer is filled.
 */

import type { SeparatedChunk } from '../types/karaoke';
import { createCrossfadeWindow } from './overlapAdd';

const CROSSFADE_SEC = 0.015;
const MAX_GUIDE_VOCAL_LEVEL = 0.4;
const DEFAULT_INITIAL_STREAM_BUFFER_SEC = 10.0;

/** Active audio monitoring mode for instant A/B listening on the karaoke stage. */
export type PlaybackMonitorMode = 'karaoke' | 'original' | 'vocals-only';

/** URLs for loading a pre-separated Demo or remote track in full-track mode. */
export interface TrackAudioUrls {
  readonly instrumentalUrl: string;
  readonly vocalsUrl: string;
  readonly originalUrl?: string;
}

/** Pre-decoded Web Audio buffers for full-track mode (e.g. restored from OPFS). */
export interface TrackAudioBuffers {
  readonly instrumental: AudioBuffer;
  readonly vocals: AudioBuffer;
  readonly original?: AudioBuffer;
}

export interface StreamingModeOptions {
  readonly sampleRate: number;
  readonly overlapSec: number;
  /** Seconds of separated audio to buffer before starting playback (default: `10.0`). */
  readonly initialBufferSec?: number;
  /** Fired once the initial buffer threshold is met and streaming playback starts. */
  readonly onStreamReady?: () => void;
}

interface NavigatorWithAudioSession {
  readonly audioSession?: {
    type: string;
  };
}

interface GlobalWithAudioCtors {
  readonly AudioContext?: new (options?: AudioContextOptions) => AudioContext;
  readonly webkitAudioContext?: new (options?: AudioContextOptions) => AudioContext;
}

let microphoneInUse = false;

const WAKE_RESUME_TIMEOUT_MS = 400;

/**
 * Configure iOS Safari's AudioSession:
 * - `'play-and-record'` while live microphone capture is active (so mic + playback coexist),
 * - `'playback'` otherwise (so the hardware mute switch does not silence Web Audio).
 */
function configureIosAudioSession(): void {
  if (typeof navigator === 'undefined') {
    return;
  }
  const desiredType = microphoneInUse ? 'play-and-record' : 'playback';
  try {
    const nav = navigator as unknown as NavigatorWithAudioSession;
    if (nav.audioSession && nav.audioSession.type !== desiredType) {
      nav.audioSession.type = desiredType;
    }
  } catch {
    // Ignore unsupported or read-only audioSession implementations.
  }
}

/**
 * Switch iOS Safari's `navigator.audioSession.type` between `'play-and-record'` (when live
 * microphone capture is active) and `'playback'` (playback-only).
 */
export function setMicrophoneInUse(active: boolean): void {
  microphoneInUse = active;
  configureIosAudioSession();
}

/**
 * Construct a stereo `AudioBuffer` directly via `new AudioBuffer(...)` so callers avoid
 * creating throwaway `AudioContext` instances (important on iOS Safari's strict context cap).
 * Falls back to a short-lived `AudioContext` only when the `AudioBuffer` constructor is unavailable.
 */
export function createStereoAudioBuffer(
  left: Float32Array,
  right: Float32Array,
  sampleRate: number
): AudioBuffer {
  const sampleCount = Math.min(left.length, right.length);
  const length = Math.max(1, sampleCount);
  const safeSampleRate = Number.isFinite(sampleRate) && sampleRate > 0 ? sampleRate : 44100;

  if (typeof AudioBuffer === 'function') {
    try {
      const buffer = new AudioBuffer({
        numberOfChannels: 2,
        length,
        sampleRate: safeSampleRate,
      });
      if (sampleCount > 0) {
        buffer.getChannelData(0).set(left.subarray(0, sampleCount));
        buffer.getChannelData(1).set(right.subarray(0, sampleCount));
      }
      return buffer;
    } catch {
      // Fall through to AudioContext factory fallback.
    }
  }

  const globalAudio = globalThis as unknown as GlobalWithAudioCtors;
  const AudioCtxCtor = globalAudio.AudioContext ?? globalAudio.webkitAudioContext;
  if (!AudioCtxCtor) {
    throw new Error('Web Audio AudioBuffer creation is unavailable in this environment.');
  }
  const ctx = new AudioCtxCtor();
  try {
    const buffer = ctx.createBuffer(2, length, safeSampleRate);
    if (sampleCount > 0) {
      buffer.getChannelData(0).set(left.subarray(0, sampleCount));
      buffer.getChannelData(1).set(right.subarray(0, sampleCount));
    }
    return buffer;
  } finally {
    void ctx.close().catch(() => undefined);
  }
}

/**
 * Web Audio master clock & multi-stem mixer for karaoke playback.
 */
export class KaraokePlaybackEngine {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private instrumentalGain: GainNode | null = null;
  private vocalGain: GainNode | null = null;
  private originalGain: GainNode | null = null;

  // Full-track mode state
  private fullBuffers: TrackAudioBuffers | null = null;
  private activeSources: AudioBufferSourceNode[] = [];
  private isPlaying = false;
  private playStartCtxTime = 0;
  private pausedOffsetSec = 0;

  // Streaming rolling-chunk mode state
  private streamingActive = false;
  private streamOverlapSec = 1.5;
  private streamInitialBufferSec = DEFAULT_INITIAL_STREAM_BUFFER_SEC;
  private streamOnReady?: () => void;
  private streamOriginCtxTime: number | null = null;
  private streamBufferedDurationSec = 0;
  private pendingStreamChunks: SeparatedChunk[] = [];
  private scheduledStreamCount = 0;

  // Mixer parameters
  private masterVolume = 0.9;
  private guideVocalLevel = 0.0;
  private monitorMode: PlaybackMonitorMode = 'karaoke';

  /**
   * Synchronously warm/unlock the Web Audio context and configure iOS `audioSession.type`
   * inside a user tap handler so audio plays reliably after async separation or with mute switch on.
   */
  unlockFromUserGesture(): void {
    configureIosAudioSession();
    try {
      const ctx = this.ensureAudioGraph();
      if ((ctx.state as string) !== 'running') {
        void ctx.resume().catch(() => undefined);
      }
    } catch {
      // Ignore environments without Web Audio (e.g. Node unit tests).
    }
  }

  /**
   * Re-apply the iOS AudioSession mode and resume the Web Audio context if suspended or
   * interrupted (e.g. returning from background/lock screen or toggling live mic).
   * Safely bounded with a timeout so it never hangs or rejects if Safari defers `ctx.resume()`.
   */
  async wake(): Promise<void> {
    configureIosAudioSession();
    let ctx: AudioContext;
    try {
      ctx = this.ensureAudioGraph();
    } catch {
      return;
    }
    if ((ctx.state as string) === 'running') {
      return;
    }
    let timerId: ReturnType<typeof setTimeout> | undefined;
    try {
      await Promise.race([
        ctx.resume().catch(() => undefined),
        new Promise<void>((resolve) => {
          timerId = setTimeout(resolve, WAKE_RESUME_TIMEOUT_MS);
        }),
      ]);
    } catch {
      // Ignore resume errors (e.g. autoplay restriction outside user gesture).
    } finally {
      if (timerId !== undefined) {
        clearTimeout(timerId);
      }
    }
  }

  private ensureAudioGraph(): AudioContext {
    configureIosAudioSession();
    if (this.ctx && this.ctx.state !== 'closed') {
      return this.ctx;
    }
    const globalAudio = globalThis as unknown as GlobalWithAudioCtors;
    const AudioCtxCtor = globalAudio.AudioContext ?? globalAudio.webkitAudioContext;
    if (!AudioCtxCtor) {
      throw new Error('Web Audio AudioContext is unavailable in this environment.');
    }
    const ctx = new AudioCtxCtor({ latencyHint: 'interactive' });
    const master = ctx.createGain();
    const inst = ctx.createGain();
    const voc = ctx.createGain();
    const orig = ctx.createGain();

    master.gain.value = this.masterVolume;
    inst.connect(master);
    voc.connect(master);
    orig.connect(master);
    master.connect(ctx.destination);

    this.ctx = ctx;
    this.masterGain = master;
    this.instrumentalGain = inst;
    this.vocalGain = voc;
    this.originalGain = orig;
    this.applyMixerGains(true);
    return ctx;
  }

  /** Load full-track stereo stems by fetching and decoding MP3/WAV URLs in parallel. */
  async loadFromUrls(urls: TrackAudioUrls): Promise<number> {
    this.stopAllSources();
    this.clearStreamingState();

    const ctx = this.ensureAudioGraph();
    const [instrumental, vocals, original] = await Promise.all([
      fetchAndDecode(ctx, urls.instrumentalUrl),
      fetchAndDecode(ctx, urls.vocalsUrl),
      urls.originalUrl ? fetchAndDecode(ctx, urls.originalUrl) : Promise.resolve(undefined),
    ]);

    this.fullBuffers = {
      instrumental,
      vocals,
      ...(original ? { original } : {}),
    };
    this.pausedOffsetSec = 0;
    this.isPlaying = false;
    this.applyMixerGains(true);
    return instrumental.duration;
  }

  /** Load full-track stereo stems directly from decoded `AudioBuffer`s (e.g. OPFS cache). */
  loadFromBuffers(buffers: TrackAudioBuffers): number {
    this.stopAllSources();
    this.clearStreamingState();
    this.ensureAudioGraph();

    this.fullBuffers = buffers;
    this.pausedOffsetSec = 0;
    this.isPlaying = false;
    this.applyMixerGains(true);
    return buffers.instrumental.duration;
  }

  /**
   * Prepare the engine for streaming rolling-chunk playback from live tab capture.
   * Audio begins playing automatically once `initialBufferSec` has been enqueued.
   */
  startStreamingMode(options: StreamingModeOptions): void {
    this.stopAllSources();
    this.fullBuffers = null;
    this.clearStreamingState();
    this.ensureAudioGraph();

    this.streamingActive = true;
    this.streamOverlapSec = options.overlapSec;
    this.streamInitialBufferSec = options.initialBufferSec ?? DEFAULT_INITIAL_STREAM_BUFFER_SEC;
    this.streamOnReady = options.onStreamReady;
  }

  /**
   * Schedule a newly separated chunk onto the Web Audio streaming timeline.
   * Applies a COLA Hann crossfade window so adjacent scheduled `AudioBufferSourceNode`s
   * sum cleanly in Web Audio's mixer with zero boundary clicks.
   */
  async enqueueSeparatedChunk(chunk: SeparatedChunk): Promise<void> {
    if (!this.streamingActive) {
      throw new Error('Call startStreamingMode() before enqueuing separated chunks.');
    }
    const ctx = this.ensureAudioGraph();
    this.streamBufferedDurationSec = Math.max(
      this.streamBufferedDurationSec,
      chunk.startSec + chunk.durationSec
    );

    if (this.streamOriginCtxTime === null) {
      this.pendingStreamChunks.push(chunk);
      if (this.streamBufferedDurationSec < this.streamInitialBufferSec) {
        return;
      }
      if ((ctx.state as string) !== 'running') {
        await ctx.resume();
      }
      // Schedule 60 ms ahead of `ctx.currentTime` so the audio render thread never drops frame 0.
      this.streamOriginCtxTime = ctx.currentTime + 0.06;
      this.isPlaying = true;
      this.applyMixerGains(true);

      const queued = this.pendingStreamChunks;
      this.pendingStreamChunks = [];
      for (const item of queued) {
        this.scheduleWindowedChunk(ctx, item);
      }
      this.streamOnReady?.();
      return;
    }

    this.scheduleWindowedChunk(ctx, chunk);
  }

  private scheduleWindowedChunk(ctx: AudioContext, chunk: SeparatedChunk): void {
    if (this.streamOriginCtxTime === null || !this.instrumentalGain || !this.vocalGain) {
      return;
    }
    const length = Math.min(
      chunk.instrumentalLeft.length,
      chunk.instrumentalRight.length,
      chunk.vocalLeft.length,
      chunk.vocalRight.length
    );
    if (length === 0) {
      return;
    }

    const overlapSamples = Math.round(this.streamOverlapSec * chunk.sampleRate);
    const isFirst = this.scheduledStreamCount === 0 && chunk.startSec === 0;
    const win = createCrossfadeWindow(length, overlapSamples, isFirst, false);

    const instBuf = buildWindowedStereoBuffer(
      ctx,
      chunk.instrumentalLeft,
      chunk.instrumentalRight,
      win,
      chunk.sampleRate
    );
    const vocBuf = buildWindowedStereoBuffer(
      ctx,
      chunk.vocalLeft,
      chunk.vocalRight,
      win,
      chunk.sampleRate
    );

    const when = this.streamOriginCtxTime + chunk.startSec;
    const now = ctx.currentTime;
    const startOffset = when < now ? now - when : 0;
    const startAt = Math.max(now, when);
    if (startOffset >= instBuf.duration) {
      this.scheduledStreamCount += 1;
      return;
    }

    const instNode = ctx.createBufferSource();
    instNode.buffer = instBuf;
    instNode.connect(this.instrumentalGain);

    const vocNode = ctx.createBufferSource();
    vocNode.buffer = vocBuf;
    vocNode.connect(this.vocalGain);

    instNode.start(startAt, startOffset);
    vocNode.start(startAt, startOffset);
    this.activeSources.push(instNode, vocNode);
    this.scheduledStreamCount += 1;

    instNode.onended = () => {
      this.pruneEndedSource(instNode);
    };
    vocNode.onended = () => {
      this.pruneEndedSource(vocNode);
    };
  }

  /** Start or resume playback (must be called inside a user gesture on first play). */
  async play(): Promise<void> {
    configureIosAudioSession();
    const ctx = this.ensureAudioGraph();
    if ((ctx.state as string) !== 'running') {
      await ctx.resume();
    }

    if (this.streamingActive) {
      this.isPlaying = this.streamOriginCtxTime !== null;
      return;
    }
    if (!this.fullBuffers || this.isPlaying) {
      return;
    }
    this.startFullTrackAt(this.pausedOffsetSec);
  }

  /** Pause playback while preserving the exact song playhead position. */
  async pause(): Promise<void> {
    if (!this.ctx) {
      return;
    }
    if (this.streamingActive) {
      await this.ctx.suspend();
      this.isPlaying = false;
      return;
    }
    if (!this.isPlaying) {
      return;
    }
    this.pausedOffsetSec = this.getCurrentTime();
    this.stopAllSources();
    this.isPlaying = false;
  }

  /** Seek to `timeSec` in full-track mode (ignored during live rolling streaming). */
  seek(timeSec: number): void {
    if (this.streamingActive || !this.fullBuffers) {
      return;
    }
    const clamped = Math.max(0, Math.min(timeSec, this.fullBuffers.instrumental.duration));
    this.pausedOffsetSec = clamped;
    if (this.isPlaying) {
      this.startFullTrackAt(clamped);
    }
  }

  /** Sample-accurate song playhead in seconds driven by `AudioContext.currentTime`. */
  getCurrentTime(): number {
    if (!this.ctx) {
      return this.pausedOffsetSec;
    }
    if (this.streamingActive) {
      if (this.streamOriginCtxTime === null) {
        return 0;
      }
      return Math.max(0, this.ctx.currentTime - this.streamOriginCtxTime);
    }
    if (!this.isPlaying) {
      return this.pausedOffsetSec;
    }
    const elapsed = this.ctx.currentTime - this.playStartCtxTime;
    const duration = this.fullBuffers?.instrumental.duration ?? elapsed;
    return Math.max(0, Math.min(this.pausedOffsetSec + elapsed, duration));
  }

  getDuration(): number {
    if (this.streamingActive) {
      return this.streamBufferedDurationSec;
    }
    return this.fullBuffers?.instrumental.duration ?? 0;
  }

  getBufferAheadSec(): number {
    if (!this.streamingActive) {
      return Math.max(0, this.getDuration() - this.getCurrentTime());
    }
    return Math.max(0, this.streamBufferedDurationSec - this.getCurrentTime());
  }

  getIsPlaying(): boolean {
    return this.isPlaying;
  }

  /** Return Web Audio `baseLatency + outputLatency` in seconds for live mic sync calibration. */
  getLatencyCompensationSec(): number {
    if (!this.ctx) {
      return 0;
    }
    const base = typeof this.ctx.baseLatency === 'number' ? this.ctx.baseLatency : 0;
    const output = typeof this.ctx.outputLatency === 'number' ? this.ctx.outputLatency : 0;
    return Math.max(0, base + output);
  }

  /** Set guide vocal blend level in `[0, 0.4]` (40% max so lead stays a subtle pitch guide). */
  setGuideVocalLevel(level: number): void {
    this.guideVocalLevel = Math.max(0, Math.min(MAX_GUIDE_VOCAL_LEVEL, level));
    this.applyMixerGains(false);
  }

  /** Switch between `'karaoke'` (inst + guide vocal), `'original'` (A/B), and `'vocals-only'`. */
  setPlaybackMode(mode: PlaybackMonitorMode): void {
    this.monitorMode = mode;
    this.applyMixerGains(false);
  }

  setMasterVolume(volume: number): void {
    this.masterVolume = Math.max(0, Math.min(1, volume));
    if (this.ctx && this.masterGain) {
      rampGain(this.masterGain.gain, this.masterVolume, this.ctx.currentTime, CROSSFADE_SEC);
    }
  }

  /**
   * Stop active playback and release all loaded full-track and streaming `AudioBuffer`s
   * while keeping the unlocked `AudioContext` and gain graph alive for the next song
   * (saves ~180 MB RAM when switching songs on iPhone without losing iOS Safari audio unlock).
   */
  clearTrack(): void {
    this.stopAllSources();
    this.clearStreamingState();
    this.fullBuffers = null;
    this.isPlaying = false;
    this.playStartCtxTime = 0;
    this.pausedOffsetSec = 0;
  }

  /** Stop playback, release all audio nodes, and close the AudioContext. */
  async destroy(): Promise<void> {
    this.clearTrack();

    if (this.ctx && this.ctx.state !== 'closed') {
      await this.ctx.close().catch(() => undefined);
    }
    this.ctx = null;
    this.masterGain = null;
    this.instrumentalGain = null;
    this.vocalGain = null;
    this.originalGain = null;
  }

  private startFullTrackAt(offsetSec: number): void {
    if (!this.ctx || !this.fullBuffers || !this.instrumentalGain || !this.vocalGain || !this.originalGain) {
      return;
    }
    this.stopAllSources();

    const startAt = this.ctx.currentTime + 0.02;
    const instNode = this.ctx.createBufferSource();
    instNode.buffer = this.fullBuffers.instrumental;
    instNode.connect(this.instrumentalGain);

    const vocNode = this.ctx.createBufferSource();
    vocNode.buffer = this.fullBuffers.vocals;
    vocNode.connect(this.vocalGain);

    const nodes: AudioBufferSourceNode[] = [instNode, vocNode];
    if (this.fullBuffers.original) {
      const origNode = this.ctx.createBufferSource();
      origNode.buffer = this.fullBuffers.original;
      origNode.connect(this.originalGain);
      nodes.push(origNode);
    }

    for (const node of nodes) {
      node.start(startAt, offsetSec);
    }

    this.activeSources = nodes;
    this.playStartCtxTime = startAt;
    this.pausedOffsetSec = offsetSec;
    this.isPlaying = true;

    instNode.onended = () => {
      if (this.isPlaying && this.getCurrentTime() >= (this.fullBuffers?.instrumental.duration ?? 0) - 0.05) {
        this.isPlaying = false;
        this.pausedOffsetSec = 0;
      }
    };
  }

  private applyMixerGains(immediate: boolean): void {
    if (!this.ctx || !this.instrumentalGain || !this.vocalGain || !this.originalGain) {
      return;
    }
    const hasOriginal = Boolean(this.fullBuffers?.original);
    let instTarget = 1.0;
    let vocTarget = this.guideVocalLevel;
    let origTarget = 0.0;

    if (this.monitorMode === 'vocals-only') {
      instTarget = 0.0;
      vocTarget = 1.0;
      origTarget = 0.0;
    } else if (this.monitorMode === 'original') {
      if (hasOriginal) {
        instTarget = 0.0;
        vocTarget = 0.0;
        origTarget = 1.0;
      } else {
        // Fallback A/B when no separate original buffer is loaded: re-sum `inst + vocals`.
        instTarget = 1.0;
        vocTarget = 1.0;
        origTarget = 0.0;
      }
    }

    const now = this.ctx.currentTime;
    const ramp = immediate ? 0 : CROSSFADE_SEC;
    rampGain(this.instrumentalGain.gain, instTarget, now, ramp);
    rampGain(this.vocalGain.gain, vocTarget, now, ramp);
    rampGain(this.originalGain.gain, origTarget, now, ramp);
  }

  private stopAllSources(): void {
    for (const node of this.activeSources) {
      node.onended = null;
      try {
        node.stop();
        node.disconnect();
      } catch {
        // Ignore sources that already finished naturally.
      }
    }
    this.activeSources = [];
  }

  private pruneEndedSource(target: AudioBufferSourceNode): void {
    const idx = this.activeSources.indexOf(target);
    if (idx >= 0) {
      this.activeSources.splice(idx, 1);
    }
  }

  private clearStreamingState(): void {
    this.streamingActive = false;
    this.streamOriginCtxTime = null;
    this.streamBufferedDurationSec = 0;
    this.pendingStreamChunks = [];
    this.scheduledStreamCount = 0;
    this.streamOnReady = undefined;
  }
}

function rampGain(param: AudioParam, target: number, now: number, rampSec: number): void {
  param.cancelScheduledValues(now);
  if (rampSec <= 0) {
    param.setValueAtTime(target, now);
    return;
  }
  param.setValueAtTime(param.value, now);
  param.linearRampToValueAtTime(target, now + rampSec);
}

async function fetchAndDecode(ctx: AudioContext, url: string): Promise<AudioBuffer> {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Failed to fetch audio asset (${response.status}): ${url}`);
  }
  const arrayBuffer = await response.arrayBuffer();
  return ctx.decodeAudioData(arrayBuffer);
}

function buildWindowedStereoBuffer(
  ctx: AudioContext,
  left: Float32Array,
  right: Float32Array,
  win: Float32Array,
  sampleRate: number
): AudioBuffer {
  const len = Math.min(left.length, right.length, win.length);
  const buffer = ctx.createBuffer(2, len, sampleRate);
  const outL = buffer.getChannelData(0);
  const outR = buffer.getChannelData(1);
  for (let i = 0; i < len; i++) {
    const w = win[i] ?? 1.0;
    outL[i] = (left[i] ?? 0) * w;
    outR[i] = (right[i] ?? 0) * w;
  }
  return buffer;
}
