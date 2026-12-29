/**
 * Main-thread facade for chunked in-browser vocal separation.
 *
 * Supports:
 *  - Neural WebGPU/WASM separation (`'mdx-voc-ft-webgpu'`, `'mdx-karaoke-webgpu'`, `'scnet-webgpu'`)
 *    inside `separation.worker.ts` when a user-configured or cached ONNX model URL is supplied.
 *  - Instant zero-download `'dsp-midside'` preview fallback (explicitly surfaced via
 *    `getStatus().isPreviewDsp === true` so the UI always labels preview DSP honestly).
 *
 * Lifecycle hygiene:
 * Calling `dispose()` requests `await session.release()` inside the worker and then
 * terminates the Worker thread so WebGPU/WASM allocations cannot leak across songs.
 */

import type {
  AudioChunk,
  ModelLoadProgress,
  SeparatedChunk,
  SeparationModelId,
} from '../types/karaoke';
import { MDX_DIM_T, MDX_SHORT_DIM_T } from './mdxStft';
import { downsampleStereoTo16kMono } from './overlapAdd';
import type { SeparationWorkerRequest, SeparationWorkerResponse } from './separation.worker';

interface NavigatorWithGpu {
  readonly gpu?: {
    requestAdapter(options?: { readonly powerPreference?: 'low-power' | 'high-performance' }): Promise<unknown | null>;
  };
}

/** Diagnostic message reported when iOS Safari bypasses WebGPU to avoid WebKit Bug 304810 GPU memory crash. */
export const IOS_SAFE_MODE_DIAGNOSTIC = 'iOS safe mode (avoids mobile GPU memory crash)';

/**
 * Detect iOS / iPadOS devices (including desktop-UA iPads reporting Macintosh + multi-touch).
 * Used to route iOS straight to lean 15 MB WASM without triggering WebKit's mobile GPU memory crash.
 */
export function isIosDevice(userAgent?: string, maxTouchPoints?: number): boolean {
  const ua = userAgent ?? (typeof navigator !== 'undefined' ? navigator.userAgent || '' : '');
  const touchPoints =
    maxTouchPoints ?? (typeof navigator !== 'undefined' ? (navigator.maxTouchPoints ?? 0) : 0);
  if (/iPhone|iPad|iPod/i.test(ua)) {
    return true;
  }
  return touchPoints > 1 && /Macintosh/i.test(ua);
}

/**
 * Detect Android devices so MDX separation uses compact 64-frame windows to stay within mobile RAM budgets.
 */
export function isAndroidDevice(userAgent?: string): boolean {
  const ua = userAgent ?? (typeof navigator !== 'undefined' ? navigator.userAgent || '' : '');
  return /Android/i.test(ua);
}

/** Detect whether the current browser exposes a working WebGPU adapter. */
export async function isWebGpuAvailable(): Promise<boolean> {
  if (typeof navigator === 'undefined') {
    return false;
  }
  const nav = navigator as unknown as NavigatorWithGpu;
  if (!nav.gpu || typeof nav.gpu.requestAdapter !== 'function') {
    return false;
  }
  try {
    const adapter =
      (await nav.gpu.requestAdapter({ powerPreference: 'high-performance' })) ??
      (await nav.gpu.requestAdapter());
    return adapter !== null;
  } catch {
    return false;
  }
}

/**
 * Pure Mid/Side stereo DSP separation helper (`mid = (L+R)/2`, `side = (L-R)/2`).
 * Guarantees exact additive reconstruction (`instrumental + vocals === mix`) and produces
 * the 16 kHz mono vocal buffer for downstream pitch/alignment pipelines.
 */
export function separateMidSideChunk(chunk: AudioChunk): SeparatedChunk {
  const startMs = typeof performance !== 'undefined' ? performance.now() : Date.now();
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
  const endMs = typeof performance !== 'undefined' ? performance.now() : Date.now();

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
    modelId: 'dsp-midside',
    inferenceMs: Math.max(0, endMs - startMs),
  };
}

export interface SeparatorInitOptions {
  readonly modelId: SeparationModelId;
  /** Optional URL (HTTPS or Blob/OPFS URL) to an ONNX model for neural separation. */
  readonly modelUrl?: string;
  /** Prefer WebGPU over WASM when available (default: `true` on desktop/Android, `false` on iOS safe mode). */
  readonly preferWebGpu?: boolean;
  /** Optional MDX frame window override (`64` on iOS/Android mobile, `256` on desktop by default). */
  readonly mdxFrames?: number;
  /** Optional progress callback invoked while downloading, compiling, or finalizing the model. */
  readonly onProgress?: (progress: ModelLoadProgress) => void;
}

export interface SeparatorStatus {
  readonly initialized: boolean;
  readonly activeModelId: SeparationModelId;
  readonly executionProvider: 'webgpu' | 'wasm' | 'dsp';
  /** True whenever the zero-download Mid/Side preview fallback is active instead of neural ONNX. */
  readonly isPreviewDsp: boolean;
  readonly webgpuAvailable: boolean;
  /** True when the custom WebGPU WGSL MDX STFT/iSTFT + IO-binding engine is active. */
  readonly webgpuStftActive: boolean;
  /** Active MDX time-axis frame count (`64` on mobile patched mode, `256` on desktop). */
  readonly mdxFrames?: number;
  /** Concise reason why WebGPU fell back to CPU/WASM (omitted when WebGPU is active). */
  readonly webgpuDiagnostic?: string;
  readonly note?: string;
}

interface PendingRequest {
  readonly resolve: (response: SeparationWorkerResponse) => void;
  readonly reject: (error: Error) => void;
  readonly onProgress?: (progress: ModelLoadProgress) => void;
}

/**
 * Managed worker facade for separating rolling `AudioChunk`s into stereo karaoke stems.
 */
export class ChunkSeparator {
  private worker: Worker | null = null;
  private nextRequestId = 1;
  private readonly pending = new Map<number, PendingRequest>();
  private status: SeparatorStatus = {
    initialized: false,
    activeModelId: 'dsp-midside',
    executionProvider: 'dsp',
    isPreviewDsp: true,
    webgpuAvailable: false,
    webgpuStftActive: false,
  };

  getStatus(): SeparatorStatus {
    return this.status;
  }

  /**
   * Initialize the separation backend. Spawns `separation.worker.ts` in browser environments
   * and falls back cleanly to inline `dsp-midside` when `Worker` is unavailable (e.g. unit tests).
   */
  async init(options: SeparatorInitOptions): Promise<SeparatorStatus> {
    await this.dispose();
    const isNeuralModel =
      options.modelId !== 'dsp-midside' &&
      options.modelId !== 'preseparated-demo' &&
      Boolean(options.modelUrl);
    // On iOS/iPadOS Safari, route directly to lean 15 MB WASM unless caller explicitly overrides `preferWebGpu`
    // so we never wake `com.apple.WebKit.GPU` or hit WebKit Bug 304810 GPU memory crashes.
    const iosSafeMode = options.preferWebGpu === undefined && isIosDevice();
    const webgpuAvailable = iosSafeMode ? false : await isWebGpuAvailable();
    const preferWebGpu = iosSafeMode ? false : (options.preferWebGpu ?? true);
    const mdxFrames =
      options.mdxFrames ?? (isIosDevice() || isAndroidDevice() ? MDX_SHORT_DIM_T : MDX_DIM_T);

    if (typeof Worker === 'undefined') {
      if (options.modelId !== 'dsp-midside' && options.modelUrl) {
        throw new Error('Neural ONNX worker separation requires a browser Web Worker environment.');
      }
      options.onProgress?.({
        phase: 'ready',
        loadedBytes: 0,
        percent: 100,
        executionProvider: 'dsp',
        message: 'Mid/Side preview DSP ready.',
      });
      this.status = {
        initialized: true,
        activeModelId: 'dsp-midside',
        executionProvider: 'dsp',
        isPreviewDsp: true,
        webgpuAvailable: false,
        webgpuStftActive: false,
        note: 'Preview-only Mid/Side DSP active (inline non-Worker environment).',
      };
      return this.status;
    }

    const spawnAndInitWorker = async (
      workerPreferWebGpu: boolean
    ): Promise<SeparationWorkerResponse> => {
      const worker = new Worker(new URL('./separation.worker.ts', import.meta.url), {
        type: 'module',
      });
      worker.onmessage = (event: MessageEvent<SeparationWorkerResponse>) => {
        this.handleWorkerResponse(event.data);
      };
      worker.onerror = (event: ErrorEvent) => {
        const err = new Error(event.message || 'Separation worker crashed.');
        this.rejectAllPending(err);
      };
      this.worker = worker;

      return this.sendRequest(
        {
          type: 'init',
          requestId: this.allocateRequestId(),
          modelId: options.modelId,
          modelUrl: options.modelUrl,
          preferWebGpu: workerPreferWebGpu,
          mdxFrames,
        },
        undefined,
        options.onProgress
      );
    };

    let response = await spawnAndInitWorker(preferWebGpu);
    let carriedWebGpuDiagnostic: string | undefined =
      iosSafeMode && isNeuralModel ? IOS_SAFE_MODE_DIAGNOSTIC : undefined;

    // CRITICAL iOS MEMORY FIX: If WebGPU session creation failed, terminate the worker immediately
    // so 100% of its Emscripten WebAssembly.Memory & GPU allocations are freed before spawning a
    // brand-new clean WASM worker (WASM memory never shrinks inside a surviving worker).
    if (response.type === 'webgpu-failed') {
      carriedWebGpuDiagnostic = response.webgpuDiagnostic;
      const failedWorker = this.worker;
      this.worker = null;
      this.rejectAllPending(new Error('Respawning clean WASM worker after WebGPU failure.'));
      failedWorker?.terminate();
      response = await spawnAndInitWorker(false);
    }

    if (response.type !== 'init-ok') {
      throw new Error('Unexpected worker response during separator initialization.');
    }

    const finalDiagnostic = carriedWebGpuDiagnostic ?? response.webgpuDiagnostic;
    this.status = {
      initialized: true,
      activeModelId: response.activeModelId,
      executionProvider: response.executionProvider,
      isPreviewDsp: response.isPreviewDsp,
      webgpuAvailable: webgpuAvailable || response.executionProvider === 'webgpu',
      webgpuStftActive: Boolean(response.webgpuStftActive),
      ...(response.mdxFrames !== undefined ? { mdxFrames: response.mdxFrames } : {}),
      ...(finalDiagnostic !== undefined ? { webgpuDiagnostic: finalDiagnostic } : {}),
      ...(response.note !== undefined ? { note: response.note } : {}),
    };
    return this.status;
  }

  /**
   * Separate one stereo `AudioChunk` into instrumental + isolated vocal + 16 kHz mono stems.
   */
  async separate(chunk: AudioChunk): Promise<SeparatedChunk> {
    if (!this.status.initialized) {
      await this.init({ modelId: 'dsp-midside' });
    }
    if (!this.worker) {
      return separateMidSideChunk(chunk);
    }

    // Clone buffers before transferring so callers retain safe access to the original chunk.
    const leftCopy = chunk.left.slice();
    const rightCopy = chunk.right.slice();
    const response = await this.sendRequest(
      {
        type: 'separate',
        requestId: this.allocateRequestId(),
        chunk: { ...chunk, left: leftCopy, right: rightCopy },
      },
      [leftCopy.buffer, rightCopy.buffer]
    );

    if (response.type !== 'separated') {
      throw new Error('Unexpected worker response during chunk separation.');
    }
    return response.result;
  }

  /**
   * Release any loaded ONNX session inside the worker and terminate the worker thread.
   */
  async dispose(): Promise<void> {
    const worker = this.worker;
    this.worker = null;
    if (worker) {
      try {
        await Promise.race([
          this.sendRequestOnWorker(worker, {
            type: 'dispose',
            requestId: this.allocateRequestId(),
          }),
          new Promise<void>((resolve) => {
            setTimeout(resolve, 1000);
          }),
        ]);
      } catch {
        // Always terminate the worker even if disposal timed out or errored.
      } finally {
        worker.terminate();
      }
    }
    this.rejectAllPending(new Error('ChunkSeparator disposed.'));
    this.status = {
      initialized: false,
      activeModelId: 'dsp-midside',
      executionProvider: 'dsp',
      isPreviewDsp: true,
      webgpuAvailable: this.status.webgpuAvailable,
      webgpuStftActive: false,
    };
  }

  private allocateRequestId(): number {
    const id = this.nextRequestId;
    this.nextRequestId += 1;
    return id;
  }

  private sendRequest(
    request: SeparationWorkerRequest,
    transfer?: Transferable[],
    onProgress?: (progress: ModelLoadProgress) => void
  ): Promise<SeparationWorkerResponse> {
    if (!this.worker) {
      return Promise.reject(new Error('Separation worker is not running.'));
    }
    return this.sendRequestOnWorker(this.worker, request, transfer, onProgress);
  }

  private sendRequestOnWorker(
    worker: Worker,
    request: SeparationWorkerRequest,
    transfer?: Transferable[],
    onProgress?: (progress: ModelLoadProgress) => void
  ): Promise<SeparationWorkerResponse> {
    return new Promise<SeparationWorkerResponse>((resolve, reject) => {
      this.pending.set(request.requestId, {
        resolve,
        reject,
        ...(onProgress ? { onProgress } : {}),
      });
      worker.postMessage(request, transfer ?? []);
    });
  }

  private handleWorkerResponse(response: SeparationWorkerResponse): void {
    const entry = this.pending.get(response.requestId);
    if (!entry) {
      return;
    }
    if (response.type === 'init-progress') {
      entry.onProgress?.(response.progress);
      return;
    }
    this.pending.delete(response.requestId);
    if (response.type === 'error') {
      entry.reject(new Error(response.message));
      return;
    }
    entry.resolve(response);
  }

  private rejectAllPending(error: Error): void {
    for (const entry of this.pending.values()) {
      entry.reject(error);
    }
    this.pending.clear();
  }
}
