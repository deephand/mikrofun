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
import { downsampleStereoTo16kMono } from './overlapAdd';

const DOWNLOAD_PROGRESS_THROTTLE_MS = 100;

/** Requests posted from `ChunkSeparator` to this worker. */
export type SeparationWorkerRequest =
  | {
      readonly type: 'init';
      readonly requestId: number;
      readonly modelId: SeparationModelId;
      readonly modelUrl?: string;
      readonly preferWebGpu: boolean;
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
      readonly isPreviewDsp: boolean;
      readonly note?: string;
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
}

interface OrtSessionLike {
  readonly inputNames: readonly string[];
  readonly outputNames: readonly string[];
  run(feeds: Record<string, OrtTensorLike>): Promise<Record<string, OrtTensorLike>>;
  release(): Promise<void>;
}

const workerScope = globalThis as unknown as MinimalWorkerScope;

let activeModelId: SeparationModelId = 'dsp-midside';
let ortSession: OrtSessionLike | null = null;
let ortTensorCtor: (new (type: 'float32', data: Float32Array, dims: readonly number[]) => OrtTensorLike) | null = null;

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

async function fetchModelBytesWithProgress(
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
  if (!ortSession) {
    return;
  }
  try {
    await ortSession.release();
  } finally {
    ortSession = null;
    ortTensorCtor = null;
  }
}

async function handleInit(
  requestId: number,
  modelId: SeparationModelId,
  modelUrl: string | undefined,
  preferWebGpu: boolean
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
      isPreviewDsp: true,
      note: modelUrl
        ? undefined
        : 'Preview-only Mid/Side DSP active (attach an ONNX model URL for neural WebGPU separation).',
    });
    return;
  }

  const modelBytes = await fetchModelBytesWithProgress(requestId, modelUrl);
  const ort = await import('onnxruntime-web');
  const providers: ('webgpu' | 'wasm')[] = preferWebGpu ? ['webgpu', 'wasm'] : ['wasm'];
  let chosenProvider: 'webgpu' | 'wasm' = 'wasm';

  for (const provider of providers) {
    postInitProgress(requestId, {
      phase: 'compiling',
      loadedBytes: modelBytes.byteLength,
      totalBytes: modelBytes.byteLength,
      percent: 100,
      executionProvider: provider,
      message:
        provider === 'webgpu'
          ? 'Compiling WebGPU vocal-removal model…'
          : 'Initializing WASM vocal-removal model…',
    });

    try {
      const session = await ort.InferenceSession.create(modelBytes, {
        executionProviders: [provider],
      });
      ortSession = session as unknown as OrtSessionLike;
      ortTensorCtor = ort.Tensor as unknown as typeof ortTensorCtor;
      activeModelId = modelId;
      chosenProvider = provider;
      break;
    } catch {
      if (provider === 'wasm') {
        throw new Error(`Failed to initialize ONNX model '${modelId}' from ${modelUrl}.`);
      }
    }
  }

  postInitProgress(requestId, {
    phase: 'ready',
    loadedBytes: modelBytes.byteLength,
    totalBytes: modelBytes.byteLength,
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
    isPreviewDsp: false,
  });
}

async function runOnnxChunk(chunk: AudioChunk): Promise<SeparatedChunk> {
  if (!ortSession || !ortTensorCtor) {
    return runMidSideDsp(chunk, 'dsp-midside');
  }

  const startMs = performance.now();
  const n = Math.min(chunk.left.length, chunk.right.length);
  const inputData = new Float32Array(2 * n);
  inputData.set(chunk.left.subarray(0, n), 0);
  inputData.set(chunk.right.subarray(0, n), n);

  const inputName = ortSession.inputNames[0];
  if (!inputName) {
    throw new Error('Loaded ONNX separation model exposes no input tensor.');
  }
  const inputTensor = new ortTensorCtor('float32', inputData, [1, 2, n]);
  const outputs = await ortSession.run({ [inputName]: inputTensor });

  const firstOutputName = ortSession.outputNames[0];
  const rawOut = firstOutputName ? outputs[firstOutputName] : undefined;
  if (!rawOut) {
    throw new Error('ONNX separation model returned an empty output map.');
  }

  const outFloat =
    rawOut.data instanceof Float32Array ? rawOut.data : Float32Array.from(rawOut.data);
  const vocalLeft = outFloat.slice(0, n);
  const vocalRight = outFloat.length >= 2 * n ? outFloat.slice(n, 2 * n) : vocalLeft.slice();

  // Derive instrumental by phase-coherent subtraction (`mix - vocals`) when a single vocal tensor is output.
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

workerScope.onmessage = (event: MessageEvent<SeparationWorkerRequest>) => {
  const msg = event.data;
  void (async () => {
    try {
      if (msg.type === 'init') {
        await handleInit(msg.requestId, msg.modelId, msg.modelUrl, msg.preferWebGpu);
      } else if (msg.type === 'separate') {
        const result = ortSession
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
