/**
 * Main-thread client facade for the dedicated SwiftF0 neural pitch extraction Web Worker.
 *
 * Uses `./models/swiftf0.onnx` (135 KB, MIT License, `lars76/swift-f0`) served same-origin
 * with Cache API persistence (`mikrofun-models-v1`) and automatic mobile worker disposal
 * on iOS so RAM stays spotless during playback and live mic singing.
 */

import { isAndroidDevice, isIosDevice } from '../audio/separator';
import type { PitchFrame } from '../types/karaoke';
import { DEFAULT_MAX_SINGING_HZ, DEFAULT_MIN_SINGING_HZ } from './mpm';
import {
  SWIFTF0_DESKTOP_WINDOW_FRAMES,
  SWIFTF0_MOBILE_WINDOW_FRAMES,
  type SwiftF0WorkerRequest,
  type SwiftF0WorkerResponse,
} from './swiftF0.worker';

/** Default same-origin relative path to the bundled MIT-licensed SwiftF0 ONNX model (135 KB). */
export const DEFAULT_SWIFTF0_MODEL_PATH = './models/swiftf0.onnx';

/** Options for `extractMelodyFramesSwiftF0`. */
export interface SwiftF0ClientOptions {
  /** Time offset in seconds added to every emitted `PitchFrame.timeSec`. */
  readonly startTimeSec?: number;
  /** Minimum voicing confidence in `[0, 1]` (default `0.55`). */
  readonly clarityMin?: number;
  /** Minimum singing F0 in Hz (default `65 Hz`). */
  readonly fmin?: number;
  /** Maximum singing F0 in Hz (default `1050 Hz`). */
  readonly fmax?: number;
  /** Optional custom model URL (defaults to same-origin `./models/swiftf0.onnx`). */
  readonly modelUrl?: string;
  /** Optional chunk size override in frames (`1875` desktop / `937` mobile). */
  readonly windowFrames?: number;
  /** Automatically dispose & terminate the worker after extraction on iOS (default: `true`). */
  readonly autoDisposeOnIos?: boolean;
}

interface PendingSwiftF0Request {
  readonly resolve: (response: SwiftF0WorkerResponse) => void;
  readonly reject: (error: Error) => void;
}

let activeWorker: Worker | null = null;
let nextRequestId = 1;
const pendingRequests = new Map<number, PendingSwiftF0Request>();

/** Resolve `./models/swiftf0.onnx` to an absolute URL safe for nested Web Worker `fetch()`. */
export function resolveSwiftF0ModelUrl(overrideUrl?: string): string {
  if (overrideUrl) {
    return overrideUrl;
  }
  if (typeof window !== 'undefined' && window.location?.href) {
    try {
      return new URL(DEFAULT_SWIFTF0_MODEL_PATH, window.location.href).href;
    } catch {
      return DEFAULT_SWIFTF0_MODEL_PATH;
    }
  }
  return DEFAULT_SWIFTF0_MODEL_PATH;
}

function rejectAllPending(err: Error): void {
  for (const entry of pendingRequests.values()) {
    entry.reject(err);
  }
  pendingRequests.clear();
}

function ensureWorker(): Worker {
  if (activeWorker) {
    return activeWorker;
  }
  if (typeof Worker === 'undefined') {
    throw new Error('SwiftF0 worker extraction requires a browser Web Worker environment.');
  }
  const worker = new Worker(new URL('./swiftF0.worker.ts', import.meta.url), {
    type: 'module',
  });
  worker.onmessage = (event: MessageEvent<SwiftF0WorkerResponse>) => {
    const response = event.data;
    const entry = pendingRequests.get(response.requestId);
    if (!entry) return;
    pendingRequests.delete(response.requestId);
    if (response.type === 'error') {
      entry.reject(new Error(response.message));
      return;
    }
    entry.resolve(response);
  };
  worker.onerror = (event: ErrorEvent) => {
    const err = new Error(event.message || 'SwiftF0 pitch worker crashed.');
    activeWorker = null;
    rejectAllPending(err);
  };
  activeWorker = worker;
  return worker;
}

function sendWorkerRequest(
  worker: Worker,
  request: SwiftF0WorkerRequest,
  transfer?: Transferable[],
): Promise<SwiftF0WorkerResponse> {
  return new Promise<SwiftF0WorkerResponse>((resolve, reject) => {
    pendingRequests.set(request.requestId, { resolve, reject });
    worker.postMessage(request, transfer ?? []);
  });
}

/**
 * Extract frame-wise vocal pitch (`16 ms` hop) via the dedicated SwiftF0 ONNX WASM worker.
 *
 * Uses memory-safe chunking (`<= 30 s` desktop / `<= 15 s` mobile) and automatically
 * disposes the worker after extraction on iOS (`isIosDevice()`) to keep mobile RAM lean.
 */
export async function extractMelodyFramesSwiftF0(
  vocalMono16k: Float32Array,
  sampleRate: number = 16000,
  options?: SwiftF0ClientOptions,
): Promise<PitchFrame[]> {
  if (vocalMono16k.length === 0 || sampleRate <= 0) {
    return [];
  }

  const worker = ensureWorker();
  const isMobile = isIosDevice() || isAndroidDevice();
  const windowFrames =
    options?.windowFrames ??
    (isMobile ? SWIFTF0_MOBILE_WINDOW_FRAMES : SWIFTF0_DESKTOP_WINDOW_FRAMES);
  const audioCopy = vocalMono16k.slice();
  const requestId = nextRequestId++;

  try {
    const response = await sendWorkerRequest(
      worker,
      {
        type: 'extract',
        requestId,
        modelUrl: resolveSwiftF0ModelUrl(options?.modelUrl),
        audio: audioCopy,
        sampleRate,
        startTimeSec: options?.startTimeSec ?? 0,
        fmin: options?.fmin ?? DEFAULT_MIN_SINGING_HZ,
        fmax: options?.fmax ?? DEFAULT_MAX_SINGING_HZ,
        windowFrames,
        clarityMin: options?.clarityMin ?? 0.55,
      },
      [audioCopy.buffer],
    );

    if (response.type !== 'frames') {
      throw new Error('Unexpected SwiftF0 worker response.');
    }
    return response.frames;
  } finally {
    if ((options?.autoDisposeOnIos ?? true) && isIosDevice()) {
      await disposeSwiftF0Worker();
    }
  }
}

/**
 * Release the ONNX Runtime WASM session inside the SwiftF0 worker and terminate the thread.
 */
export async function disposeSwiftF0Worker(): Promise<void> {
  const worker = activeWorker;
  activeWorker = null;
  if (worker) {
    const requestId = nextRequestId++;
    let timerId: ReturnType<typeof setTimeout> | undefined;
    try {
      await Promise.race([
        sendWorkerRequest(worker, { type: 'dispose', requestId }),
        new Promise<void>((resolve) => {
          timerId = setTimeout(resolve, 500);
        }),
      ]);
    } catch {
      // Always terminate worker even if dispose timed out or errored.
    } finally {
      if (timerId !== undefined) {
        clearTimeout(timerId);
      }
      worker.terminate();
    }
  }
  rejectAllPending(new Error('SwiftF0 worker disposed.'));
}
