/**
 * Dedicated Web Worker for offline neural vocal F0 extraction using **SwiftF0**.
 *
 * Upstream model: `lars76/swift-f0` (`swift_f0/model.onnx`, 135 KB, MIT License,
 * Copyright (c) 2025-2026 Lars Nieradzik), served same-origin at `./models/swiftf0.onnx`.
 *
 * Uses lean single-threaded `onnxruntime-web/wasm` (`numThreads = 1`, `simd = true`,
 * `enableCpuMemArena = false`, `enableMemPattern = false`) — zero WebGPU overhead,
 * zero `.jsep.wasm` bloat, ~20 MB RAM, running cleanly on Desktop, iPhone, and Android.
 */

import type { PitchFrame } from '../types/karaoke';
import { DEFAULT_MAX_SINGING_HZ, DEFAULT_MIN_SINGING_HZ, hzToMidi } from './mpm';

/** Native SwiftF0 sample rate (16 kHz mono). */
export const SWIFTF0_SAMPLE_RATE = 16000;
/** Native SwiftF0 STFT hop size (256 samples = 16 ms @ 16 kHz). */
export const SWIFTF0_HOP_SAMPLES = 256;
/** Native SwiftF0 frame period in seconds (`0.016 s`). */
export const SWIFTF0_FRAME_PERIOD_SEC = SWIFTF0_HOP_SAMPLES / SWIFTF0_SAMPLE_RATE;
/** Left context frames prepended to each chunk to match full-file batch receptive field. */
export const SWIFTF0_LEFT_CONTEXT_FRAMES = 11;
/** Future lookahead frames appended to each chunk to match full-file batch receptive field. */
export const SWIFTF0_LOOKAHEAD_FRAMES = 10;
/** Desktop chunk window (`1875` frames = `30.0 s` @ 16 kHz). */
export const SWIFTF0_DESKTOP_WINDOW_FRAMES = 1875;
/** Mobile chunk window (`937` frames ≈ `15.0 s` @ 16 kHz) for tight iOS/Android RAM. */
export const SWIFTF0_MOBILE_WINDOW_FRAMES = 937;
/** Digital-silence peak floor from upstream `swift_f0/core.py` (prevents log-floor hallucinations). */
export const SWIFTF0_SILENCE_PEAK = 1e-3;
/** Model minimum frequency supported by SwiftF0 ONNX graph (`46.875 Hz`). */
export const SWIFTF0_MODEL_MIN_HZ = 46.875;
/** Model maximum frequency supported by SwiftF0 ONNX graph (`2093.75 Hz`). */
export const SWIFTF0_MODEL_MAX_HZ = 2093.75;

const MODEL_CACHE_NAME = 'mikrofun-models-v1';

/** Requests posted from `swiftF0Client.ts` to this worker. */
export type SwiftF0WorkerRequest =
  | {
      readonly type: 'extract';
      readonly requestId: number;
      readonly modelUrl: string;
      readonly audio: Float32Array;
      readonly sampleRate: number;
      readonly startTimeSec: number;
      readonly fmin: number;
      readonly fmax: number;
      readonly windowFrames: number;
      readonly clarityMin: number;
    }
  | {
      readonly type: 'dispose';
      readonly requestId: number;
    };

/** Responses posted back to `swiftF0Client.ts` on the main thread. */
export type SwiftF0WorkerResponse =
  | {
      readonly type: 'frames';
      readonly requestId: number;
      readonly frames: PitchFrame[];
    }
  | {
      readonly type: 'disposed';
      readonly requestId: number;
    }
  | {
      readonly type: 'error';
      readonly requestId: number;
      readonly message: string;
    };

interface MinimalWorkerScope {
  onmessage: ((event: MessageEvent<SwiftF0WorkerRequest>) => void) | null;
  postMessage(message: SwiftF0WorkerResponse, transfer?: Transferable[]): void;
}

interface OrtTensorLike {
  readonly data: Float32Array | Float64Array | ArrayLike<number>;
  readonly dims: readonly number[];
  dispose?(): void;
}

interface OrtTensorCtorLike {
  new (type: 'float32', data: Float32Array, dims: readonly number[]): OrtTensorLike;
}

interface OrtSessionLike {
  run(feeds: Record<string, OrtTensorLike>): Promise<Record<string, OrtTensorLike>>;
  release(): Promise<void>;
}

/** Raw output of one SwiftF0 ONNX window invocation. */
export interface SwiftF0WindowOutput {
  readonly pitchHz: ArrayLike<number>;
  readonly confidence: ArrayLike<number>;
}

/** Options controlling chunked SwiftF0 inference and frame conversion. */
export interface SwiftF0ChunkedOptions {
  readonly startTimeSec?: number;
  readonly fmin?: number;
  readonly fmax?: number;
  readonly windowFrames?: number;
  readonly clarityMin?: number;
}

const workerScope = globalThis as unknown as MinimalWorkerScope;

let cachedSession: OrtSessionLike | null = null;
let cachedTensorCtor: OrtTensorCtorLike | null = null;
let cachedModelUrl: string | null = null;

/** Fast linear mono resampler for converting non-16 kHz audio to SwiftF0's native 16 kHz rate. */
export function resampleMonoTo16k(src: Float32Array, fromRate: number): Float32Array {
  if (fromRate === SWIFTF0_SAMPLE_RATE || src.length === 0 || fromRate <= 0) {
    return src;
  }
  const outLen = Math.max(1, Math.round((src.length * SWIFTF0_SAMPLE_RATE) / fromRate));
  const out = new Float32Array(outLen);
  const ratio = fromRate / SWIFTF0_SAMPLE_RATE;
  const lastIdx = src.length - 1;
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const i0 = Math.min(lastIdx, Math.floor(pos));
    const i1 = Math.min(lastIdx, i0 + 1);
    const frac = pos - i0;
    const v0 = src[i0] ?? 0;
    const v1 = src[i1] ?? 0;
    out[i] = v0 + (v1 - v0) * frac;
  }
  return out;
}

/**
 * Compute per-frame peak amplitude and 32 ms (`512`-sample) centered RMS matching
 * `swift_f0/core.py` (`hops` of 256 samples, silence peak guard `1e-3`, power over prev+curr hop).
 */
function measureFramePeakAndRms(
  audio16k: Float32Array,
  frameIdx: number,
): { readonly peak: number; readonly rms: number } {
  const hopStart = frameIdx * SWIFTF0_HOP_SAMPLES;
  const hopEnd = Math.min(audio16k.length, hopStart + SWIFTF0_HOP_SAMPLES);
  let peak = 0;
  let currSumSq = 0;
  for (let j = hopStart; j < hopEnd; j++) {
    const v = audio16k[j] ?? 0;
    const av = v < 0 ? -v : v;
    if (av > peak) peak = av;
    currSumSq += v * v;
  }

  let prevSumSq = 0;
  if (frameIdx > 0) {
    const prevStart = (frameIdx - 1) * SWIFTF0_HOP_SAMPLES;
    const prevEnd = Math.min(audio16k.length, prevStart + SWIFTF0_HOP_SAMPLES);
    for (let j = prevStart; j < prevEnd; j++) {
      const v = audio16k[j] ?? 0;
      prevSumSq += v * v;
    }
  }
  const rms = Math.sqrt((prevSumSq + currSumSq) / (2 * SWIFTF0_HOP_SAMPLES));
  return { peak, rms };
}

/**
 * Run SwiftF0 inference across an arbitrary-length 16 kHz mono buffer in memory-safe chunks
 * with exact upstream receptive-field context (`LEFT_CONTEXT = 11`, `LOOKAHEAD = 10` frames)
 * and convert results into `PitchFrame[]`.
 */
export async function runSwiftF0Chunked(
  audio16k: Float32Array,
  runWindow: (window: Float32Array, fmin: number, fmax: number) => Promise<SwiftF0WindowOutput>,
  options?: SwiftF0ChunkedOptions,
): Promise<PitchFrame[]> {
  if (audio16k.length === 0) {
    return [];
  }

  const startTimeSec = options?.startTimeSec ?? 0;
  const fmin = Math.max(
    SWIFTF0_MODEL_MIN_HZ,
    Math.min(SWIFTF0_MODEL_MAX_HZ - 10, options?.fmin ?? DEFAULT_MIN_SINGING_HZ),
  );
  const fmax = Math.max(
    fmin * 1.1,
    Math.min(SWIFTF0_MODEL_MAX_HZ, options?.fmax ?? DEFAULT_MAX_SINGING_HZ),
  );
  const windowFrames = Math.max(
    64,
    Math.floor(options?.windowFrames ?? SWIFTF0_DESKTOP_WINDOW_FRAMES),
  );
  const clarityMin = options?.clarityMin ?? 0.55;

  const totalFrames = Math.max(1, Math.floor(audio16k.length / SWIFTF0_HOP_SAMPLES));
  const pitchOut = new Float64Array(totalFrames);
  const confOut = new Float32Array(totalFrames);

  for (let start = 0; start < totalFrames; start += windowFrames) {
    const end = Math.min(start + windowFrames, totalFrames);
    const left = Math.max(0, start - SWIFTF0_LEFT_CONTEXT_FRAMES);
    const sampleStart = left * SWIFTF0_HOP_SAMPLES;
    const sampleEnd =
      end < totalFrames
        ? Math.min(audio16k.length, (end + SWIFTF0_LOOKAHEAD_FRAMES) * SWIFTF0_HOP_SAMPLES)
        : audio16k.length;

    const windowView = audio16k.subarray(sampleStart, sampleEnd);
    const windowInput =
      windowView.byteOffset === 0 && windowView.byteLength === windowView.buffer.byteLength
        ? windowView
        : windowView.slice();

    const out = await runWindow(windowInput, fmin, fmax);
    const trimLeft = start - left;
    const trimCount = end - start;
    const availFrames = Math.min(out.pitchHz.length, out.confidence.length);

    for (let k = 0; k < trimCount; k++) {
      const srcIdx = trimLeft + k;
      if (srcIdx < availFrames) {
        pitchOut[start + k] = out.pitchHz[srcIdx] ?? 0;
        confOut[start + k] = out.confidence[srcIdx] ?? 0;
      }
    }
  }

  const frames: PitchFrame[] = new Array<PitchFrame>(totalFrames);
  for (let i = 0; i < totalFrames; i++) {
    const { peak, rms } = measureFramePeakAndRms(audio16k, i);
    const rawConf = confOut[i] ?? 0;
    const confidence = peak < SWIFTF0_SILENCE_PEAK ? 0 : rawConf;
    const rawHz = pitchOut[i] ?? 0;
    const inRange = Number.isFinite(rawHz) && rawHz >= fmin && rawHz <= fmax;
    const voiced = inRange && confidence >= clarityMin;

    frames[i] = {
      timeSec: startTimeSec + i * SWIFTF0_FRAME_PERIOD_SEC,
      frequencyHz: voiced ? rawHz : 0,
      midi: voiced ? hzToMidi(rawHz) : 0,
      confidence,
      rms,
      voiced,
    };
  }

  return frames;
}

async function fetchSwiftF0ModelBytes(modelUrl: string): Promise<Uint8Array> {
  let cache: Cache | null = null;
  if (typeof caches !== 'undefined') {
    try {
      cache = await caches.open(MODEL_CACHE_NAME);
      const hit = await cache.match(modelUrl);
      if (hit && hit.ok) {
        const buf = await hit.arrayBuffer();
        if (buf.byteLength > 0) {
          return new Uint8Array(buf);
        }
      }
    } catch {
      // Ignore unavailable Cache API and fetch directly.
    }
  }

  const response = await fetch(modelUrl);
  if (!response.ok) {
    throw new Error(`Failed to fetch SwiftF0 ONNX model from ${modelUrl} (HTTP ${response.status}).`);
  }
  const arrayBuffer = await response.arrayBuffer();
  const bytes = new Uint8Array(arrayBuffer);
  if (bytes.byteLength === 0) {
    throw new Error(`SwiftF0 ONNX model at ${modelUrl} is empty.`);
  }

  if (cache) {
    try {
      await cache.put(
        modelUrl,
        new Response(bytes.slice().buffer, {
          status: 200,
          headers: {
            'Content-Type': 'application/octet-stream',
            'Content-Length': String(bytes.byteLength),
          },
        }),
      );
    } catch {
      // Ignore Cache API quota errors.
    }
  }

  return bytes;
}

async function ensureSwiftF0Session(modelUrl: string): Promise<{
  readonly session: OrtSessionLike;
  readonly TensorCtor: OrtTensorCtorLike;
}> {
  if (cachedSession && cachedTensorCtor && cachedModelUrl === modelUrl) {
    return { session: cachedSession, TensorCtor: cachedTensorCtor };
  }

  await releaseSwiftF0Session();

  const modelBytes = await fetchSwiftF0ModelBytes(modelUrl);
  const ort = await import('onnxruntime-web/wasm');
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.simd = true;

  const session = (await ort.InferenceSession.create(modelBytes, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'extended',
    enableCpuMemArena: false,
    enableMemPattern: false,
  })) as unknown as OrtSessionLike;

  cachedSession = session;
  cachedTensorCtor = ort.Tensor as unknown as OrtTensorCtorLike;
  cachedModelUrl = modelUrl;
  return { session, TensorCtor: cachedTensorCtor };
}

async function releaseSwiftF0Session(): Promise<void> {
  const session = cachedSession;
  cachedSession = null;
  cachedTensorCtor = null;
  cachedModelUrl = null;
  if (session) {
    try {
      await session.release();
    } catch {
      // Ignore release errors during teardown.
    }
  }
}

if (typeof workerScope.postMessage === 'function') {
  workerScope.onmessage = (event: MessageEvent<SwiftF0WorkerRequest>) => {
    const msg = event.data;
    void (async () => {
      try {
        if (msg.type === 'dispose') {
          await releaseSwiftF0Session();
          workerScope.postMessage({ type: 'disposed', requestId: msg.requestId });
          return;
        }

        const { session, TensorCtor } = await ensureSwiftF0Session(msg.modelUrl);
        const audio16k = resampleMonoTo16k(msg.audio, msg.sampleRate);

        const frames = await runSwiftF0Chunked(
          audio16k,
          async (windowAudio, fmin, fmax) => {
            const audioTensor = new TensorCtor('float32', windowAudio, [1, windowAudio.length]);
            const fminTensor = new TensorCtor('float32', new Float32Array([fmin]), []);
            const fmaxTensor = new TensorCtor('float32', new Float32Array([fmax]), []);
            let pitchTensor: OrtTensorLike | undefined;
            let confTensor: OrtTensorLike | undefined;
            try {
              const outputs = await session.run({
                audio: audioTensor,
                fmin: fminTensor,
                fmax: fmaxTensor,
              });
              pitchTensor = outputs.pitch;
              confTensor = outputs.confidence;
              if (!pitchTensor || !confTensor) {
                throw new Error('SwiftF0 ONNX model returned missing pitch/confidence outputs.');
              }
              return {
                pitchHz: Float64Array.from(pitchTensor.data),
                confidence: Float32Array.from(confTensor.data),
              };
            } finally {
              audioTensor.dispose?.();
              fminTensor.dispose?.();
              fmaxTensor.dispose?.();
              pitchTensor?.dispose?.();
              confTensor?.dispose?.();
            }
          },
          {
            startTimeSec: msg.startTimeSec,
            fmin: msg.fmin,
            fmax: msg.fmax,
            windowFrames: msg.windowFrames,
            clarityMin: msg.clarityMin,
          },
        );

        workerScope.postMessage({ type: 'frames', requestId: msg.requestId, frames });
      } catch (err) {
        const message = err instanceof Error ? err.message : 'Unknown SwiftF0 worker error.';
        workerScope.postMessage({ type: 'error', requestId: msg.requestId, message });
      }
    })();
  };
}
