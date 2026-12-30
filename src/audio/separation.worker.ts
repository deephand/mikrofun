/**
 * Dedicated Web Worker for non-blocking vocal separation.
 *
 * Why separation runs in a Worker:
 * Both ONNX Runtime Web (WebGPU/WASM) and even heavy DSP math can stall the
 * 60 fps canvas / mic AudioWorklet loop if executed on the main UI thread.
 * Running inside a Worker keeps UI animations silky-smooth and lets `dispose()`
 * explicitly call `await session.release()` before `worker.terminate()` so
 * large WebGPU buffers and WASM heaps are promptly reclaimed.
 */

import type {
  AudioChunk,
  ModelLoadProgress,
  SeparatedChunk,
  SeparationModelId,
} from '../types/karaoke';
import {
  createGpuUnetFromNavigator,
  type GpuUnetEngine,
} from './gpuUnet';
import type { GpuUnetPrecision } from './gpuUnetShaders';
import { setMdxModelFrames } from './mdxModelPatch';
import {
  DEFAULT_MDX_VOC_FT_URLS,
  MDX_COMPENSATE,
  MDX_DEFAULT_OVERLAP,
  MDX_DIM_F,
  MDX_DIM_T,
  MDX_SAMPLE_RATE,
  MDX_SHORT_DIM_T,
  mdxStftForward,
  mdxStftInverse,
  mdxWindowSamples,
  resampleStereo,
  runMdxSegmented,
} from './mdxStft';
import { downsampleStereoTo16kMono } from './overlapAdd';
import {
  ROFORMER_DEFAULT_OVERLAP,
  ROFORMER_DIM_T,
  ROFORMER_FEATURES,
  ROFORMER_SAMPLE_RATE,
  roformerApplyComplexMaskAndIstft,
  roformerStftForward,
  runRoformerSegmented,
} from './roformerStft';
import {
  createWebGpuMdxStft,
  type WebGpuBufferLike,
  type WebGpuDeviceLike,
  type WebGpuMdxStftEngine,
} from './webgpuMdxStft';

const DOWNLOAD_PROGRESS_THROTTLE_MS = 100;
const MODEL_CACHE_NAME = 'mikrofun-models-v1';

/** Requests posted from `ChunkSeparator` to this worker. */
export type SeparationWorkerRequest =
  | {
      readonly type: 'init';
      readonly requestId: number;
      readonly modelId: SeparationModelId;
      readonly modelUrl?: string;
      readonly preferWebGpu: boolean;
      readonly gpuEngine?: 'builtin-wgsl' | 'onnxruntime';
      readonly mdxFrames?: number;
    }
  | {
      readonly type: 'separate';
      readonly requestId: number;
      readonly chunk: AudioChunk;
    }
  | {
      readonly type: 'dispose';
      readonly requestId: number;
    };

/** Responses posted back to `ChunkSeparator` on the main thread. */
export type SeparationWorkerResponse =
  | {
      readonly type: 'init-progress';
      readonly requestId: number;
      readonly progress: ModelLoadProgress;
    }
  | {
      readonly type: 'init-ok';
      readonly requestId: number;
      readonly activeModelId: SeparationModelId;
      readonly executionProvider: 'webgpu' | 'wasm' | 'dsp';
      readonly gpuEngine?: 'builtin-wgsl' | 'onnxruntime' | 'wasm' | 'dsp';
      readonly gpuPrecision?: GpuUnetPrecision;
      readonly isPreviewDsp: boolean;
      readonly webgpuStftActive?: boolean;
      readonly mdxFrames?: number;
      readonly webgpuDiagnostic?: string;
      readonly note?: string;
    }
  | {
      readonly type: 'webgpu-failed';
      readonly requestId: number;
      readonly webgpuDiagnostic: string;
    }
  | {
      readonly type: 'separated';
      readonly requestId: number;
      readonly result: SeparatedChunk;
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
  onmessage: ((event: MessageEvent<SeparationWorkerRequest>) => void) | null;
  postMessage(message: SeparationWorkerResponse, transfer?: Transferable[]): void;
}

interface OrtTensorLike {
  readonly data: Float32Array | ArrayLike<number>;
  readonly dims: readonly number[];
  readonly location?: string;
  readonly gpuBuffer?: WebGpuBufferLike;
  dispose?(): void;
}

interface OrtTensorCtorLike {
  new (type: 'float32', data: Float32Array, dims: readonly number[]): OrtTensorLike;
  fromGpuBuffer?(
    buffer: WebGpuBufferLike,
    options: { readonly dataType: 'float32'; readonly dims: readonly number[] }
  ): OrtTensorLike;
}

interface OrtValueMetadataLike {
  readonly name?: string;
  readonly isTensor?: boolean;
  readonly shape?: readonly (number | string)[];
}

interface OrtSessionLike {
  readonly inputNames: readonly string[];
  readonly outputNames: readonly string[];
  readonly inputMetadata?: readonly OrtValueMetadataLike[] | Record<string, OrtValueMetadataLike>;
  run(feeds: Record<string, OrtTensorLike>): Promise<Record<string, OrtTensorLike>>;
  release(): Promise<void>;
}

type OnnxModelArch = 'mdx-4d' | 'roformer-stft' | 'waveform-3d';

const workerScope = globalThis as unknown as MinimalWorkerScope;

let activeModelId: SeparationModelId = 'dsp-midside';
let activeModelUrl: string | null = null;
let activeOnnxArch: OnnxModelArch = 'waveform-3d';
let activeMdxDimT: number = MDX_DIM_T;
let ortSession: OrtSessionLike | null = null;
let ortTensorCtor: OrtTensorCtorLike | null = null;
let webGpuStft: WebGpuMdxStftEngine | null = null;
let gpuUnet: GpuUnetEngine | null = null;
let gpuUnetRebuildAttempted = false;

function formatMegabytes(bytes: number): string {
  return (bytes / (1024 * 1024)).toFixed(1);
}

function buildDownloadMessage(loadedBytes: number, totalBytes?: number, percent?: number): string {
  if (totalBytes !== undefined && percent !== undefined) {
    return `Downloading vocal-removal model… ${formatMegabytes(loadedBytes)} / ${formatMegabytes(totalBytes)} MB (${percent}%)`;
  }
  if (loadedBytes > 0) {
    return `Downloading vocal-removal model… ${formatMegabytes(loadedBytes)} MB`;
  }
  return 'Downloading vocal-removal model…';
}

function postInitProgress(requestId: number, progress: ModelLoadProgress): void {
  workerScope.postMessage({
    type: 'init-progress',
    requestId,
    progress,
  });
}

function resolveCandidateUrls(primaryUrl: string): readonly string[] {
  if (DEFAULT_MDX_VOC_FT_URLS.includes(primaryUrl)) {
    return [primaryUrl, ...DEFAULT_MDX_VOC_FT_URLS.filter((u) => u !== primaryUrl)];
  }
  return [primaryUrl];
}

async function openModelCache(): Promise<Cache | null> {
  if (typeof caches === 'undefined') {
    return null;
  }
  try {
    return await caches.open(MODEL_CACHE_NAME);
  } catch {
    return null;
  }
}

async function tryReadFromModelCache(
  cache: Cache | null,
  urls: readonly string[]
): Promise<Uint8Array | null> {
  if (!cache) {
    return null;
  }
  for (const url of urls) {
    try {
      const hit = await cache.match(url);
      if (hit && hit.ok) {
        const buffer = await hit.arrayBuffer();
        if (buffer.byteLength > 0) {
          return new Uint8Array(buffer);
        }
      }
    } catch {
      // Ignore corrupt or inaccessible cache entries and fall back to network.
    }
  }
  return null;
}

async function tryStoreInModelCache(
  cache: Cache | null,
  cacheKeyUrl: string,
  modelBytes: Uint8Array
): Promise<void> {
  if (!cache) {
    return;
  }
  try {
    const standaloneBuffer = modelBytes.slice().buffer;
    const response = new Response(standaloneBuffer, {
      status: 200,
      headers: {
        'Content-Type': 'application/octet-stream',
        'Content-Length': String(modelBytes.byteLength),
      },
    });
    await cache.put(cacheKeyUrl, response);
  } catch {
    // Cache API quota exceeded or opaque origin — keep running from in-memory bytes.
  }
}

async function fetchSingleUrlWithProgress(
  requestId: number,
  modelUrl: string
): Promise<Uint8Array> {
  const response = await fetch(modelUrl);
  if (!response.ok) {
    throw new Error(`Failed to download ONNX model from ${modelUrl} (HTTP ${response.status}).`);
  }

  const contentLengthHeader = response.headers.get('content-length');
  const parsedTotal = contentLengthHeader ? Number.parseInt(contentLengthHeader, 10) : Number.NaN;
  const totalBytes = Number.isFinite(parsedTotal) && parsedTotal > 0 ? parsedTotal : undefined;

  postInitProgress(requestId, {
    phase: 'downloading',
    loadedBytes: 0,
    ...(totalBytes !== undefined ? { totalBytes, percent: 0 } : {}),
    message: buildDownloadMessage(0, totalBytes, totalBytes !== undefined ? 0 : undefined),
  });

  if (!response.body) {
    const arrayBuffer = await response.arrayBuffer();
    const modelBytes = new Uint8Array(arrayBuffer);
    const resolvedTotal = totalBytes ?? modelBytes.byteLength;
    postInitProgress(requestId, {
      phase: 'downloading',
      loadedBytes: modelBytes.byteLength,
      totalBytes: resolvedTotal,
      percent: 100,
      message: buildDownloadMessage(modelBytes.byteLength, resolvedTotal, 100),
    });
    return modelBytes;
  }

  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let loadedBytes = 0;
  let lastEmitMs = performance.now();
  let lastEmittedBytes = 0;

  for (;;) {
    const { done, value } = await reader.read();
    if (done) {
      break;
    }
    if (!value || value.byteLength === 0) {
      continue;
    }
    chunks.push(value);
    loadedBytes += value.byteLength;

    const now = performance.now();
    if (now - lastEmitMs >= DOWNLOAD_PROGRESS_THROTTLE_MS) {
      const percent =
        totalBytes !== undefined ? Math.min(100, Math.round((loadedBytes / totalBytes) * 100)) : undefined;
      postInitProgress(requestId, {
        phase: 'downloading',
        loadedBytes,
        ...(totalBytes !== undefined ? { totalBytes } : {}),
        ...(percent !== undefined ? { percent } : {}),
        message: buildDownloadMessage(loadedBytes, totalBytes, percent),
      });
      lastEmitMs = now;
      lastEmittedBytes = loadedBytes;
    }
  }

  if (loadedBytes > lastEmittedBytes) {
    const resolvedTotal = totalBytes ?? loadedBytes;
    const percent =
      resolvedTotal > 0 ? Math.min(100, Math.round((loadedBytes / resolvedTotal) * 100)) : 100;
    postInitProgress(requestId, {
      phase: 'downloading',
      loadedBytes,
      totalBytes: resolvedTotal,
      percent,
      message: buildDownloadMessage(loadedBytes, resolvedTotal, percent),
    });
  }

  const modelBytes = new Uint8Array(loadedBytes);
  let offset = 0;
  for (const part of chunks) {
    modelBytes.set(part, offset);
    offset += part.byteLength;
  }
  return modelBytes;
}

/**
 * Load ONNX model bytes from local Cache API (`mikrofun-models-v1`) on hit, or
 * stream-download with progress across primary + mirror fallback URLs and persist to Cache API.
 */
async function loadModelBytesWithCacheAndMirrors(
  requestId: number,
  primaryUrl: string
): Promise<Uint8Array> {
  const candidates = resolveCandidateUrls(primaryUrl);
  const cache = await openModelCache();
  const cachedBytes = await tryReadFromModelCache(cache, candidates);

  if (cachedBytes) {
    postInitProgress(requestId, {
      phase: 'downloading',
      loadedBytes: cachedBytes.byteLength,
      totalBytes: cachedBytes.byteLength,
      percent: 100,
      message: `Loaded vocal-removal model from local cache (${formatMegabytes(cachedBytes.byteLength)} MB)`,
    });
    return cachedBytes;
  }

  let lastError: Error | null = null;
  for (const url of candidates) {
    try {
      const downloaded = await fetchSingleUrlWithProgress(requestId, url);
      await tryStoreInModelCache(cache, primaryUrl, downloaded);
      return downloaded;
    } catch (error) {
      lastError = error instanceof Error ? error : new Error(`Failed to fetch model from ${url}.`);
    }
  }

  throw lastError ?? new Error(`Failed to download ONNX model from ${primaryUrl}.`);
}

function getFirstInputShape(session: OrtSessionLike): readonly (number | string)[] | undefined {
  const meta = session.inputMetadata;
  if (!meta) {
    return undefined;
  }
  if (Array.isArray(meta)) {
    const first = meta[0] as OrtValueMetadataLike | undefined;
    return first?.shape;
  }
  const inputName = session.inputNames[0];
  if (!inputName) {
    return undefined;
  }
  const entry = (meta as Record<string, OrtValueMetadataLike | undefined>)[inputName];
  return entry?.shape;
}

function detectOnnxArchitecture(
  session: OrtSessionLike,
  modelId: SeparationModelId,
  expectedMdxDimT: number = MDX_DIM_T
): OnnxModelArch {
  const shape = getFirstInputShape(session);
  if (shape) {
    if (
      shape.length === 4 &&
      shape[1] === 4 &&
      shape[2] === MDX_DIM_F &&
      (shape[3] === expectedMdxDimT || shape[3] === MDX_DIM_T || shape[3] === MDX_SHORT_DIM_T)
    ) {
      return 'mdx-4d';
    }
    if (
      shape.length === 3 &&
      shape[1] === ROFORMER_DIM_T &&
      shape[2] === ROFORMER_FEATURES
    ) {
      return 'roformer-stft';
    }
  }
  if (modelId === 'roformer-webgpu') {
    return 'roformer-stft';
  }
  if (modelId === 'mdx-voc-ft-webgpu' || modelId === 'mdx-karaoke-webgpu') {
    return 'mdx-4d';
  }
  return 'waveform-3d';
}

/**
 * Instant Mid/Side stereo DSP separation (`mid = (L+R)/2`, `side = (L-R)/2`).
 * Used as a zero-download preview fallback when no ONNX model URL is attached.
 */
function runMidSideDsp(chunk: AudioChunk, modelId: SeparationModelId): SeparatedChunk {
  const startMs = performance.now();
  const n = Math.min(chunk.left.length, chunk.right.length);
  const instrumentalLeft = new Float32Array(n);
  const instrumentalRight = new Float32Array(n);
  const vocalLeft = new Float32Array(n);
  const vocalRight = new Float32Array(n);

  for (let i = 0; i < n; i++) {
    const l = chunk.left[i] ?? 0;
    const r = chunk.right[i] ?? 0;
    const mid = 0.5 * (l + r);
    const side = 0.5 * (l - r);
    vocalLeft[i] = mid;
    vocalRight[i] = mid;
    instrumentalLeft[i] = side;
    instrumentalRight[i] = -side;
  }

  const vocalMono16k = downsampleStereoTo16kMono(vocalLeft, vocalRight, chunk.sampleRate);
  return {
    index: chunk.index,
    startSec: chunk.startSec,
    durationSec: chunk.durationSec,
    sampleRate: chunk.sampleRate,
    instrumentalLeft,
    instrumentalRight,
    vocalLeft,
    vocalRight,
    vocalMono16k,
    modelId,
    inferenceMs: performance.now() - startMs,
  };
}

async function releaseSession(): Promise<void> {
  if (gpuUnet) {
    gpuUnet.dispose();
    gpuUnet = null;
  }
  if (webGpuStft) {
    webGpuStft.dispose();
    webGpuStft = null;
  }
  activeMdxDimT = MDX_DIM_T;
  activeModelUrl = null;
  gpuUnetRebuildAttempted = false;
  if (!ortSession) {
    return;
  }
  try {
    await ortSession.release();
  } finally {
    ortSession = null;
    ortTensorCtor = null;
    activeOnnxArch = 'waveform-3d';
  }
}

/** Options passed to `ort.InferenceSession.create` during single-attempt worker initialization. */
export interface OnnxSessionCreateOptions {
  readonly executionProviders: readonly ('webgpu' | 'wasm')[];
  readonly graphOptimizationLevel?: 'disabled' | 'basic' | 'extended' | 'layout' | 'all';
  readonly preferredOutputLocation?: 'gpu-buffer' | 'cpu';
  readonly enableCpuMemArena?: boolean;
  readonly enableMemPattern?: boolean;
}

/** Result of `createOnnxSessionWithFallback` (either an active session or a `webgpu-failed` respawn signal). */
export type OnnxSessionFallbackResult<TSession> =
  | {
      readonly status: 'ok';
      readonly session: TSession;
      readonly provider: 'webgpu' | 'wasm';
      readonly webgpuDiagnostic?: string;
    }
  | {
      readonly status: 'webgpu-failed';
      readonly webgpuDiagnostic: string;
    };

interface NavigatorGpuProbe {
  readonly gpu?: {
    requestAdapter(options?: {
      readonly powerPreference?: 'low-power' | 'high-performance';
    }): Promise<unknown | null>;
  };
}

function formatShortDiagnostic(prefix: string, err: unknown): string {
  const raw = err instanceof Error ? err.message : typeof err === 'string' ? err : '';
  const singleLine = raw.replace(/\s+/g, ' ').trim();
  const combined = singleLine ? `${prefix}: ${singleLine}` : prefix;
  return combined.length > 120 ? `${combined.slice(0, 117)}…` : combined;
}

async function probeWorkerWebGpu(
  nav: NavigatorGpuProbe | undefined
): Promise<{ readonly available: boolean; readonly diagnostic?: string }> {
  if (!nav?.gpu || typeof nav.gpu.requestAdapter !== 'function') {
    return { available: false, diagnostic: 'WebGPU API unavailable in worker' };
  }
  try {
    const adapter =
      (await nav.gpu.requestAdapter({ powerPreference: 'high-performance' })) ??
      (await nav.gpu.requestAdapter());
    if (!adapter) {
      return { available: false, diagnostic: 'No GPU adapter returned' };
    }
    return { available: true };
  } catch (err) {
    return { available: false, diagnostic: formatShortDiagnostic('GPU adapter error', err) };
  }
}

/**
 * Memory-safe ONNX session initializer for mobile Safari & desktop:
 *  - Probes `navigator.gpu.requestAdapter()` BEFORE creating any ONNX session.
 *  - When WebGPU is available, executes **AT MOST ONE** `InferenceSession.create` call
 *    (`['webgpu']` + `preferredOutputLocation: 'gpu-buffer'`). If it fails, returns
 *    `{ status: 'webgpu-failed', webgpuDiagnostic }` WITHOUT creating a second session in
 *    this worker so `ChunkSeparator` can `worker.terminate()` and reclaim 100% of Emscripten
 *    `WebAssembly.Memory` before spawning a clean WASM worker.
 *  - When WebGPU is unavailable (no session created yet) or `preferWebGpu === false`, creates
 *    a single low-RAM WASM session (`enableCpuMemArena: false`, `enableMemPattern: false`).
 */
export async function createOnnxSessionWithFallback<TSession>(
  createSession: (options: OnnxSessionCreateOptions) => Promise<TSession>,
  options: {
    readonly preferWebGpu: boolean;
    readonly navigatorOverride?: NavigatorGpuProbe | undefined;
    readonly onAttemptProvider?: (provider: 'webgpu' | 'wasm') => void;
  }
): Promise<OnnxSessionFallbackResult<TSession>> {
  let webgpuDiagnostic: string | undefined;

  if (options.preferWebGpu) {
    const nav =
      options.navigatorOverride !== undefined
        ? options.navigatorOverride
        : (globalThis as unknown as { readonly navigator?: NavigatorGpuProbe }).navigator;
    const probe = await probeWorkerWebGpu(nav);

    if (!probe.available) {
      webgpuDiagnostic = probe.diagnostic ?? 'WebGPU API unavailable in worker';
      console.warn(`[MikroFun] Skipping WebGPU (${webgpuDiagnostic}); using low-RAM WASM.`);
    } else {
      options.onAttemptProvider?.('webgpu');
      try {
        const session = await createSession({
          executionProviders: ['webgpu'],
          preferredOutputLocation: 'gpu-buffer',
        });
        return { status: 'ok', session, provider: 'webgpu' };
      } catch (err) {
        const diag = formatShortDiagnostic('WebGPU init failed', err);
        console.warn(`[MikroFun] WebGPU session failed (${diag}); signaling worker respawn for clean WASM:`, err);
        return { status: 'webgpu-failed', webgpuDiagnostic: diag };
      }
    }
  }

  options.onAttemptProvider?.('wasm');
  const wasmSession = await createSession({
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'extended',
    enableCpuMemArena: false,
    enableMemPattern: false,
  });
  return {
    status: 'ok',
    session: wasmSession,
    provider: 'wasm',
    ...(webgpuDiagnostic !== undefined ? { webgpuDiagnostic } : {}),
  };
}

async function handleInit(
  requestId: number,
  modelId: SeparationModelId,
  modelUrl: string | undefined,
  preferWebGpu: boolean,
  requestedMdxFrames: number = MDX_DIM_T,
  requestedGpuEngine: 'builtin-wgsl' | 'onnxruntime' = 'onnxruntime'
): Promise<void> {
  await releaseSession();

  if (modelId === 'dsp-midside' || modelId === 'preseparated-demo' || !modelUrl) {
    activeModelId = 'dsp-midside';
    postInitProgress(requestId, {
      phase: 'ready',
      loadedBytes: 0,
      percent: 100,
      executionProvider: 'dsp',
      message: 'Mid/Side preview DSP ready.',
    });
    workerScope.postMessage({
      type: 'init-ok',
      requestId,
      activeModelId,
      executionProvider: 'dsp',
      gpuEngine: 'dsp',
      isPreviewDsp: true,
      webgpuStftActive: false,
      note: modelUrl
        ? undefined
        : 'Preview-only Mid/Side DSP active (attach an ONNX model URL for neural WebGPU separation).',
    });
    return;
  }

  let modelBytes: Uint8Array | null = await loadModelBytesWithCacheAndMirrors(requestId, modelUrl);
  const modelByteLength = modelBytes.byteLength;
  const isMdxModel = modelId === 'mdx-voc-ft-webgpu' || modelId === 'mdx-karaoke-webgpu';

  // Pure-WebGPU WGSL U-Net path (iPhone/iPad Safari iOS 26+, Android WebGPU, Mac Safari):
  // Loads ZERO ONNX Runtime JS or WASM, reads weights directly from `modelBytes`, and runs
  // native f16/f32 WGSL compute shaders with pooled buffers & split command-buffer submits.
  if (isMdxModel && preferWebGpu && requestedGpuEngine === 'builtin-wgsl') {
    postInitProgress(requestId, {
      phase: 'compiling',
      loadedBytes: modelByteLength,
      totalBytes: modelByteLength,
      percent: 100,
      executionProvider: 'webgpu',
      message: 'Compiling WebGPU vocal-removal model…',
    });

    try {
      const unetRes = await createGpuUnetFromNavigator(modelBytes, requestedMdxFrames);
      if (unetRes.status !== 'ok') {
        console.warn(
          `[MikroFun] Built-in GPU engine unavailable (${unetRes.diagnostic}); signaling worker respawn for lean WASM.`
        );
        workerScope.postMessage({
          type: 'webgpu-failed',
          requestId,
          webgpuDiagnostic: unetRes.diagnostic,
        });
        return;
      }

      gpuUnet = unetRes.engine;
      activeModelId = modelId;
      activeModelUrl = modelUrl;
      activeMdxDimT = requestedMdxFrames;
      activeOnnxArch = 'mdx-4d';
      gpuUnetRebuildAttempted = false;

      postInitProgress(requestId, {
        phase: 'ready',
        loadedBytes: modelByteLength,
        totalBytes: modelByteLength,
        percent: 100,
        executionProvider: 'webgpu',
        message: 'WebGPU vocal-removal model ready.',
      });

      workerScope.postMessage({
        type: 'init-ok',
        requestId,
        activeModelId,
        executionProvider: 'webgpu',
        gpuEngine: 'builtin-wgsl',
        gpuPrecision: unetRes.precision,
        isPreviewDsp: false,
        webgpuStftActive: false,
        mdxFrames: activeMdxDimT,
      });
      return;
    } finally {
      // Release the ~67 MB model byte buffer immediately so mobile browsers reclaim RAM.
      modelBytes = null;
    }
  }

  // On mobile/WASM fallback, patch MDX ONNX time-axis dims from 256 -> 64/128 frames in-place
  // AFTER Cache API storage so cached bytes stay original while UNet activation RAM drops ~4x.
  const patchedMdxDimT = isMdxModel
    ? setMdxModelFrames(modelBytes, requestedMdxFrames)
    : MDX_DIM_T;

  // Probe worker WebGPU BEFORE importing ONNX Runtime so respawned WASM workers
  // and non-WebGPU devices load lean 15 MB `onnxruntime-web/wasm` instead of 28 MB Asyncify WebGPU.
  let useWebGpuRuntime = preferWebGpu;
  let preProbeDiagnostic: string | undefined;
  if (preferWebGpu) {
    const preProbe = await probeWorkerWebGpu(
      (globalThis as unknown as { readonly navigator?: NavigatorGpuProbe }).navigator
    );
    if (!preProbe.available) {
      useWebGpuRuntime = false;
      preProbeDiagnostic = preProbe.diagnostic ?? 'WebGPU API unavailable in worker';
      console.warn(`[MikroFun] Skipping WebGPU (${preProbeDiagnostic}); loading lean WASM runtime.`);
    }
  }

  const ort = useWebGpuRuntime
    ? await import('onnxruntime-web/webgpu')
    : await import('onnxruntime-web/wasm');
  // Single-threaded WASM avoids SharedArrayBuffer errors on static hosts without COOP/COEP headers (e.g. GitHub Pages).
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.simd = true;
  if (useWebGpuRuntime) {
    try {
      ort.env.webgpu.powerPreference = 'high-performance';
    } catch {
      // Ignore read-only or unavailable webgpu flags.
    }
  }

  let chosenProvider: 'webgpu' | 'wasm' = 'wasm';
  let webgpuDiagnostic: string | undefined = preProbeDiagnostic;

  try {
    const result = await createOnnxSessionWithFallback(
      async (sessionOpts) => {
        if (!modelBytes) {
          throw new Error('Model buffer unavailable.');
        }
        return ort.InferenceSession.create(modelBytes, sessionOpts);
      },
      {
        preferWebGpu: useWebGpuRuntime,
        onAttemptProvider: (provider) => {
          postInitProgress(requestId, {
            phase: 'compiling',
            loadedBytes: modelByteLength,
            totalBytes: modelByteLength,
            percent: 100,
            executionProvider: provider,
            message:
              provider === 'webgpu'
                ? 'Compiling WebGPU vocal-removal model…'
                : 'Initializing WASM vocal-removal model…',
          });
        },
      }
    );

    if (result.status === 'webgpu-failed') {
      workerScope.postMessage({
        type: 'webgpu-failed',
        requestId,
        webgpuDiagnostic: result.webgpuDiagnostic,
      });
      return;
    }

    ortSession = result.session as unknown as OrtSessionLike;
    ortTensorCtor = ort.Tensor as unknown as OrtTensorCtorLike;
    activeModelId = modelId;
    activeModelUrl = modelUrl;
    activeMdxDimT = patchedMdxDimT;
    activeOnnxArch = detectOnnxArchitecture(ortSession, modelId, activeMdxDimT);
    chosenProvider = result.provider;
    webgpuDiagnostic = preProbeDiagnostic ?? result.webgpuDiagnostic;
  } catch (wasmErr) {
    console.warn('[MikroFun] WASM session initialization failed:', wasmErr);
    throw new Error(`Failed to initialize ONNX model '${modelId}' from ${modelUrl}.`);
  } finally {
    // Release the ~67 MB model byte buffer immediately after session creation so mobile browsers can reclaim RAM.
    modelBytes = null;
  }

  // Initialize custom WebGPU WGSL MDX STFT/iSTFT on ORT's WebGPU device (only for full 256-frame WebGPU).
  if (chosenProvider === 'webgpu' && activeOnnxArch === 'mdx-4d' && activeMdxDimT === MDX_DIM_T) {
    const gpuDevice = (ort.env.webgpu as { readonly device?: unknown } | undefined)
      ?.device as WebGpuDeviceLike | undefined;
    if (gpuDevice && typeof gpuDevice.createShaderModule === 'function') {
      webGpuStft = await createWebGpuMdxStft(gpuDevice);
    } else {
      console.warn('[MikroFun] ort.env.webgpu.device unavailable after WebGPU init — using CPU STFT.');
    }
  }

  postInitProgress(requestId, {
    phase: 'ready',
    loadedBytes: modelByteLength,
    totalBytes: modelByteLength,
    percent: 100,
    executionProvider: chosenProvider,
    message:
      chosenProvider === 'webgpu'
        ? 'WebGPU vocal-removal model ready.'
        : 'WASM vocal-removal model ready.',
  });

  workerScope.postMessage({
    type: 'init-ok',
    requestId,
    activeModelId,
    executionProvider: chosenProvider,
    gpuEngine: chosenProvider === 'webgpu' ? 'onnxruntime' : 'wasm',
    isPreviewDsp: false,
    webgpuStftActive: webGpuStft !== null,
    ...(activeOnnxArch === 'mdx-4d' ? { mdxFrames: activeMdxDimT } : {}),
    ...(webgpuDiagnostic !== undefined ? { webgpuDiagnostic } : {}),
  });
}

async function runMdxChunk(
  session: OrtSessionLike,
  TensorCtor: OrtTensorCtorLike,
  chunk: AudioChunk,
  n: number,
  inputName: string,
  firstOutputName: string
): Promise<{ readonly vocalLeft: Float32Array; readonly vocalRight: Float32Array }> {
  const srcLeft = chunk.left.subarray(0, n);
  const srcRight = chunk.right.subarray(0, n);
  const stereo44k =
    chunk.sampleRate === MDX_SAMPLE_RATE
      ? { left: srcLeft, right: srcRight }
      : resampleStereo(srcLeft, srcRight, chunk.sampleRate, MDX_SAMPLE_RATE);

  const dimT = activeMdxDimT;
  const windowSamples = mdxWindowSamples(dimT);

  const voc44k = await runMdxSegmented(
    stereo44k.left,
    stereo44k.right,
    async (segLeft, segRight) => {
      // Fast path: custom WebGPU WGSL STFT/iSTFT + zero-copy GPU IO Binding (full 256-frame Desktop WebGPU)
      if (dimT === MDX_DIM_T && webGpuStft && typeof TensorCtor.fromGpuBuffer === 'function') {
        let inputTensor: OrtTensorLike | undefined;
        let rawOut: OrtTensorLike | undefined;
        try {
          const specGpuBuf = webGpuStft.encodeForward(segLeft, segRight);
          inputTensor = TensorCtor.fromGpuBuffer(specGpuBuf, {
            dataType: 'float32',
            dims: [1, 4, MDX_DIM_F, MDX_DIM_T],
          });
          const outputs = await session.run({ [inputName]: inputTensor });
          rawOut = outputs[firstOutputName];
          if (!rawOut) {
            throw new Error('MDX ONNX separation model returned an empty output map.');
          }
          if (rawOut.location === 'gpu-buffer' && rawOut.gpuBuffer) {
            return await webGpuStft.decodeInverseFromGpuBuffer(rawOut.gpuBuffer, 1.0);
          }
          const outFloat =
            rawOut.data instanceof Float32Array ? rawOut.data : Float32Array.from(rawOut.data);
          return await webGpuStft.decodeInverseFromCpu(outFloat, 1.0);
        } catch (gpuErr) {
          console.warn('[MikroFun] WebGPU MDX STFT runtime error — falling back to CPU STFT:', gpuErr);
          webGpuStft.dispose();
          webGpuStft = null;
        } finally {
          inputTensor?.dispose?.();
          rawOut?.dispose?.();
        }
      }

      // Standard CPU stereo-packed STFT/iSTFT (supports both 256-frame desktop and 64-frame mobile MDX)
      const specIn = mdxStftForward(segLeft, segRight, true, dimT);
      const inputTensor = new TensorCtor('float32', specIn, [1, 4, MDX_DIM_F, dimT]);
      let rawOut: OrtTensorLike | undefined;
      try {
        const outputs = await session.run({ [inputName]: inputTensor });
        rawOut = outputs[firstOutputName];
        if (!rawOut) {
          throw new Error('MDX ONNX separation model returned an empty output map.');
        }
        const outFloat =
          rawOut.data instanceof Float32Array ? rawOut.data : Float32Array.from(rawOut.data);
        return mdxStftInverse(outFloat, dimT);
      } finally {
        inputTensor.dispose?.();
        rawOut?.dispose?.();
      }
    },
    MDX_DEFAULT_OVERLAP,
    MDX_COMPENSATE,
    windowSamples
  );

  if (chunk.sampleRate === MDX_SAMPLE_RATE && voc44k.left.length === n) {
    return { vocalLeft: voc44k.left, vocalRight: voc44k.right };
  }
  const back = resampleStereo(voc44k.left, voc44k.right, MDX_SAMPLE_RATE, chunk.sampleRate, n);
  return { vocalLeft: back.left, vocalRight: back.right };
}

async function runRoformerChunk(
  session: OrtSessionLike,
  TensorCtor: new (type: 'float32', data: Float32Array, dims: readonly number[]) => OrtTensorLike,
  chunk: AudioChunk,
  n: number,
  inputName: string,
  firstOutputName: string
): Promise<{ readonly vocalLeft: Float32Array; readonly vocalRight: Float32Array }> {
  const srcLeft = chunk.left.subarray(0, n);
  const srcRight = chunk.right.subarray(0, n);
  const stereo44k =
    chunk.sampleRate === ROFORMER_SAMPLE_RATE
      ? { left: srcLeft, right: srcRight }
      : resampleStereo(srcLeft, srcRight, chunk.sampleRate, ROFORMER_SAMPLE_RATE);

  const voc44k = await runRoformerSegmented(
    stereo44k.left,
    stereo44k.right,
    async (segLeft, segRight) => {
      const stftIn = roformerStftForward(segLeft, segRight);
      const inputTensor = new TensorCtor('float32', stftIn, [1, ROFORMER_DIM_T, ROFORMER_FEATURES]);
      let rawOut: OrtTensorLike | undefined;
      try {
        const outputs = await session.run({ [inputName]: inputTensor });
        rawOut = outputs[firstOutputName];
        if (!rawOut) {
          throw new Error('BS-RoFormer ONNX separation model returned an empty output map.');
        }
        const maskFloat =
          rawOut.data instanceof Float32Array ? rawOut.data : Float32Array.from(rawOut.data);
        return roformerApplyComplexMaskAndIstft(stftIn, maskFloat);
      } finally {
        inputTensor.dispose?.();
        rawOut?.dispose?.();
      }
    },
    ROFORMER_DEFAULT_OVERLAP
  );

  if (chunk.sampleRate === ROFORMER_SAMPLE_RATE && voc44k.left.length === n) {
    return { vocalLeft: voc44k.left, vocalRight: voc44k.right };
  }
  const back = resampleStereo(voc44k.left, voc44k.right, ROFORMER_SAMPLE_RATE, chunk.sampleRate, n);
  return { vocalLeft: back.left, vocalRight: back.right };
}

async function runOnnxChunk(chunk: AudioChunk): Promise<SeparatedChunk> {
  if (!ortSession || !ortTensorCtor) {
    return runMidSideDsp(chunk, 'dsp-midside');
  }

  const startMs = performance.now();
  const n = Math.min(chunk.left.length, chunk.right.length);
  const inputName = ortSession.inputNames[0];
  const firstOutputName = ortSession.outputNames[0];
  if (!inputName || !firstOutputName) {
    throw new Error('Loaded ONNX separation model exposes missing input/output tensor names.');
  }

  let vocalLeft: Float32Array;
  let vocalRight: Float32Array;

  if (activeOnnxArch === 'mdx-4d') {
    const res = await runMdxChunk(ortSession, ortTensorCtor, chunk, n, inputName, firstOutputName);
    vocalLeft = res.vocalLeft;
    vocalRight = res.vocalRight;
  } else if (activeOnnxArch === 'roformer-stft') {
    const res = await runRoformerChunk(ortSession, ortTensorCtor, chunk, n, inputName, firstOutputName);
    vocalLeft = res.vocalLeft;
    vocalRight = res.vocalRight;
  } else {
    const inputData = new Float32Array(2 * n);
    inputData.set(chunk.left.subarray(0, n), 0);
    inputData.set(chunk.right.subarray(0, n), n);

    const inputTensor = new ortTensorCtor('float32', inputData, [1, 2, n]);
    let rawOut: OrtTensorLike | undefined;
    try {
      const outputs = await ortSession.run({ [inputName]: inputTensor });
      rawOut = outputs[firstOutputName];
      if (!rawOut) {
        throw new Error('ONNX separation model returned an empty output map.');
      }
      const outFloat =
        rawOut.data instanceof Float32Array ? rawOut.data : Float32Array.from(rawOut.data);
      vocalLeft = outFloat.slice(0, n);
      vocalRight = outFloat.length >= 2 * n ? outFloat.slice(n, 2 * n) : vocalLeft.slice();
    } finally {
      inputTensor.dispose?.();
      rawOut?.dispose?.();
    }
  }

  // Derive instrumental by phase-coherent subtraction (`mix - vocals`).
  const instrumentalLeft = new Float32Array(n);
  const instrumentalRight = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    instrumentalLeft[i] = (chunk.left[i] ?? 0) - (vocalLeft[i] ?? 0);
    instrumentalRight[i] = (chunk.right[i] ?? 0) - (vocalRight[i] ?? 0);
  }

  const vocalMono16k = downsampleStereoTo16kMono(vocalLeft, vocalRight, chunk.sampleRate);
  return {
    index: chunk.index,
    startSec: chunk.startSec,
    durationSec: chunk.durationSec,
    sampleRate: chunk.sampleRate,
    instrumentalLeft,
    instrumentalRight,
    vocalLeft,
    vocalRight,
    vocalMono16k,
    modelId: activeModelId,
    inferenceMs: performance.now() - startMs,
  };
}

/**
 * Rebuild `GpuUnet` once from the local Cache API when WebGPU reports `device.lost`
 * (e.g. after a mobile background/foreground cycle) without retaining the 67 MB model in RAM.
 */
async function tryRebuildGpuUnetOnce(requestId: number): Promise<GpuUnetEngine | null> {
  if (gpuUnetRebuildAttempted || !activeModelUrl) {
    return null;
  }
  gpuUnetRebuildAttempted = true;
  if (gpuUnet) {
    gpuUnet.dispose();
    gpuUnet = null;
  }
  let modelBytes: Uint8Array | null = null;
  try {
    modelBytes = await loadModelBytesWithCacheAndMirrors(requestId, activeModelUrl);
    const rebuilt = await createGpuUnetFromNavigator(modelBytes, activeMdxDimT);
    if (rebuilt.status === 'ok') {
      gpuUnet = rebuilt.engine;
      return gpuUnet;
    }
    return null;
  } catch {
    return null;
  } finally {
    modelBytes = null;
  }
}

async function runGpuUnetSeparatedChunk(requestId: number, chunk: AudioChunk): Promise<SeparatedChunk> {
  if (!gpuUnet) {
    return runMidSideDsp(chunk, 'dsp-midside');
  }

  const startMs = performance.now();
  const n = Math.min(chunk.left.length, chunk.right.length);
  const srcLeft = chunk.left.subarray(0, n);
  const srcRight = chunk.right.subarray(0, n);
  const stereo44k =
    chunk.sampleRate === MDX_SAMPLE_RATE
      ? { left: srcLeft, right: srcRight }
      : resampleStereo(srcLeft, srcRight, chunk.sampleRate, MDX_SAMPLE_RATE);

  const dimT = activeMdxDimT;
  const windowSamples = mdxWindowSamples(dimT);

  const runWithRecovery = async (specIn: Float32Array): Promise<Float32Array> => {
    if (gpuUnet && gpuUnet.isDeviceLost()) {
      const rebuilt = await tryRebuildGpuUnetOnce(requestId);
      if (!rebuilt) {
        throw new Error(`WebGPU device lost: ${gpuUnet?.getDeviceLostMessage() ?? 'unrecoverable'}`);
      }
    }
    if (!gpuUnet) {
      throw new Error('GpuUnet engine unavailable.');
    }
    try {
      return await gpuUnet.run(specIn);
    } catch (err) {
      const rebuilt = await tryRebuildGpuUnetOnce(requestId);
      if (!rebuilt) {
        throw err;
      }
      return await rebuilt.run(specIn);
    }
  };

  // maxInFlight = 2 overlaps CPU STFT/iSTFT for the next window with GPU execution on the current window.
  const voc44k = await runMdxSegmented(
    stereo44k.left,
    stereo44k.right,
    async (segLeft, segRight) => {
      const specIn = mdxStftForward(segLeft, segRight, true, dimT);
      const specOut = await runWithRecovery(specIn);
      return mdxStftInverse(specOut, dimT);
    },
    MDX_DEFAULT_OVERLAP,
    MDX_COMPENSATE,
    windowSamples,
    2
  );

  const resampledVoc =
    chunk.sampleRate === MDX_SAMPLE_RATE && voc44k.left.length === n
      ? { left: voc44k.left, right: voc44k.right }
      : resampleStereo(voc44k.left, voc44k.right, MDX_SAMPLE_RATE, chunk.sampleRate, n);

  const vocalLeft = resampledVoc.left;
  const vocalRight = resampledVoc.right;
  const instrumentalLeft = new Float32Array(n);
  const instrumentalRight = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    instrumentalLeft[i] = (chunk.left[i] ?? 0) - (vocalLeft[i] ?? 0);
    instrumentalRight[i] = (chunk.right[i] ?? 0) - (vocalRight[i] ?? 0);
  }

  const vocalMono16k = downsampleStereoTo16kMono(vocalLeft, vocalRight, chunk.sampleRate);
  return {
    index: chunk.index,
    startSec: chunk.startSec,
    durationSec: chunk.durationSec,
    sampleRate: chunk.sampleRate,
    instrumentalLeft,
    instrumentalRight,
    vocalLeft,
    vocalRight,
    vocalMono16k,
    modelId: activeModelId,
    inferenceMs: performance.now() - startMs,
  };
}

if (typeof workerScope.postMessage === 'function') {
  workerScope.onmessage = (event: MessageEvent<SeparationWorkerRequest>) => {
    const msg = event.data;
    void (async () => {
      try {
        if (msg.type === 'init') {
          await handleInit(
            msg.requestId,
            msg.modelId,
            msg.modelUrl,
            msg.preferWebGpu,
            msg.mdxFrames,
            msg.gpuEngine
          );
        } else if (msg.type === 'separate') {
          const result = gpuUnet
            ? await runGpuUnetSeparatedChunk(msg.requestId, msg.chunk)
            : ortSession
              ? await runOnnxChunk(msg.chunk)
              : runMidSideDsp(msg.chunk, activeModelId);
          workerScope.postMessage(
            { type: 'separated', requestId: msg.requestId, result },
            [
              result.instrumentalLeft.buffer,
              result.instrumentalRight.buffer,
              result.vocalLeft.buffer,
              result.vocalRight.buffer,
              result.vocalMono16k.buffer,
            ]
          );
        } else if (msg.type === 'dispose') {
          await releaseSession();
          workerScope.postMessage({ type: 'disposed', requestId: msg.requestId });
        }
      } catch (error) {
        const message = error instanceof Error ? error.message : 'Unknown worker separation error.';
        workerScope.postMessage({ type: 'error', requestId: msg.requestId, message });
      }
    })();
  };
}
