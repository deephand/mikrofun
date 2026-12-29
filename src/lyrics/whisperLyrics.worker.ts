/**
 * Dedicated ES Web Worker for in-browser lyric generation from isolated vocals
 * using `@huggingface/transformers` (`onnx-community/whisper-small`, quantized `q8`).
 *
 * - Dynamically imports `@huggingface/transformers` ONLY inside this worker so 0 bytes
 *   are added to the main bundle (`index-*.js`).
 * - Configures single-threaded WASM (`numThreads = 1`) + browser Cache API persistence
 *   (`transformers-cache`) so it runs cleanly on GitHub Pages with zero COOP/COEP headers.
 * - Transcribes VAD-gated vocal windows sequentially with consumer-friendly progress and
 *   clean cancellation/disposal.
 */

import type {
  LyricGenerationProgress,
  VocalTranscriptionWindow,
  WhisperTimestampChunk,
  WhisperWorkerRequest,
  WhisperWorkerResponse,
} from './whisperPostProcess';

const PROGRESS_THROTTLE_MS = 100;

interface MinimalWorkerScope {
  onmessage: ((event: MessageEvent<WhisperWorkerRequest>) => void) | null;
  postMessage(message: WhisperWorkerResponse, transfer?: Transferable[]): void;
}

interface RawAsrChunk {
  readonly text?: string;
  readonly timestamp?: readonly [number | null, number | null];
}

interface RawAsrOutput {
  readonly text?: string;
  readonly chunks?: readonly RawAsrChunk[];
}

interface AsrPipelineLike {
  (
    audio: Float32Array,
    options?: {
      readonly task?: string;
      readonly return_timestamps?: boolean | 'word';
      readonly chunk_length_s?: number;
      readonly stride_length_s?: number;
    },
  ): Promise<RawAsrOutput>;
  dispose?: () => Promise<void>;
}

interface RawProgressEvent {
  readonly status?: string;
  readonly file?: string;
  readonly loaded?: number;
  readonly total?: number;
  readonly progress?: number;
}

const workerScope = globalThis as unknown as MinimalWorkerScope;

let activePipeline: AsrPipelineLike | null = null;
let loadedModelId: string | null = null;
const abortedRequests = new Set<number>();

function formatMegabytes(bytes: number): string {
  return (bytes / (1024 * 1024)).toFixed(1);
}

function postProgress(requestId: number, progress: LyricGenerationProgress): void {
  workerScope.postMessage({
    type: 'progress',
    requestId,
    progress,
  });
}

function throwIfAborted(requestId: number): void {
  if (abortedRequests.has(requestId)) {
    throw new DOMException('Lyric generation canceled.', 'AbortError');
  }
}

async function releasePipeline(): Promise<void> {
  if (!activePipeline) {
    return;
  }
  const toDispose = activePipeline;
  activePipeline = null;
  loadedModelId = null;
  try {
    await toDispose.dispose?.();
  } catch {
    // Ignore disposal errors during cleanup.
  }
}

async function ensurePipeline(requestId: number, modelId: string): Promise<AsrPipelineLike> {
  if (activePipeline && loadedModelId === modelId) {
    return activePipeline;
  }
  await releasePipeline();
  throwIfAborted(requestId);

  const transformers = await import('@huggingface/transformers');
  transformers.env.allowLocalModels = false;
  transformers.env.useBrowserCache = true;
  if (transformers.env.backends?.onnx?.wasm) {
    // Single-threaded WASM avoids SharedArrayBuffer / COOP-COEP errors on GitHub Pages.
    transformers.env.backends.onnx.wasm.numThreads = 1;
  }

  const fileBytes = new Map<string, { loaded: number; total: number }>();
  let lastEmitMs = 0;
  let emittedCompiling = false;

  const emitDownloadProgress = (force: boolean): void => {
    const now = performance.now();
    if (!force && now - lastEmitMs < PROGRESS_THROTTLE_MS) {
      return;
    }
    lastEmitMs = now;

    let loadedBytes = 0;
    let totalBytes = 0;
    for (const entry of fileBytes.values()) {
      loadedBytes += entry.loaded;
      totalBytes += entry.total;
    }
    const percent =
      totalBytes > 0 ? Math.min(100, Math.round((loadedBytes / totalBytes) * 100)) : 0;

    postProgress(requestId, {
      phase: 'downloading',
      loadedBytes,
      ...(totalBytes > 0 ? { totalBytes } : {}),
      percent,
      indeterminate: totalBytes <= 0,
      message:
        totalBytes > 0
          ? `Downloading lyric model… ${formatMegabytes(loadedBytes)} / ${formatMegabytes(totalBytes)} MB (${percent}%)`
          : 'Downloading lyric model…',
    });
  };

  postProgress(requestId, {
    phase: 'downloading',
    loadedBytes: 0,
    percent: 0,
    indeterminate: true,
    message: 'Checking lyric model…',
  });

  const progressCallback = (rawInfo: RawProgressEvent): void => {
    if (abortedRequests.has(requestId)) {
      return;
    }
    const status = rawInfo.status ?? '';
    const fileKey = rawInfo.file ?? 'model';

    if (status === 'initiate') {
      if (!fileBytes.has(fileKey)) {
        fileBytes.set(fileKey, { loaded: 0, total: 0 });
      }
      return;
    }

    if (status === 'download' || status === 'progress') {
      const prev = fileBytes.get(fileKey) ?? { loaded: 0, total: 0 };
      const total =
        typeof rawInfo.total === 'number' && rawInfo.total > 0 ? rawInfo.total : prev.total;
      const loaded =
        typeof rawInfo.loaded === 'number' && rawInfo.loaded >= 0
          ? rawInfo.loaded
          : typeof rawInfo.progress === 'number' && total > 0
            ? Math.round((rawInfo.progress / 100) * total)
            : prev.loaded;
      fileBytes.set(fileKey, {
        loaded: total > 0 ? Math.min(total, loaded) : loaded,
        total,
      });
      emitDownloadProgress(false);
      return;
    }

    if (status === 'done') {
      const prev = fileBytes.get(fileKey);
      if (prev && prev.total > 0) {
        fileBytes.set(fileKey, { loaded: prev.total, total: prev.total });
      }
      emitDownloadProgress(true);
      return;
    }

    if (status === 'ready' && !emittedCompiling) {
      emittedCompiling = true;
      postProgress(requestId, {
        phase: 'compiling',
        percent: 100,
        indeterminate: true,
        message: 'Preparing lyric model…',
      });
    }
  };

  const created = await transformers.pipeline('automatic-speech-recognition', modelId, {
    dtype: {
      encoder_model: 'q8',
      decoder_model_merged: 'q8',
    },
    device: 'wasm',
    progress_callback: progressCallback,
  });

  throwIfAborted(requestId);

  if (!emittedCompiling) {
    postProgress(requestId, {
      phase: 'compiling',
      percent: 100,
      indeterminate: true,
      message: 'Preparing lyric model…',
    });
  }

  activePipeline = created as unknown as AsrPipelineLike;
  loadedModelId = modelId;
  return activePipeline;
}

async function handleTranscribe(
  requestId: number,
  modelId: string,
  vocalMono16k: Float32Array,
  windows: readonly VocalTranscriptionWindow[],
): Promise<void> {
  const transcriber = await ensurePipeline(requestId, modelId);
  const allChunks: WhisperTimestampChunk[] = [];
  const totalWindows = windows.length;

  for (let i = 0; i < totalWindows; i++) {
    throwIfAborted(requestId);
    const win = windows[i];
    if (!win) continue;

    const percent = Math.round((i / Math.max(1, totalWindows)) * 100);
    postProgress(requestId, {
      phase: 'transcribing',
      percent,
      indeterminate: false,
      windowIndex: i + 1,
      totalWindows,
      message: `Generating lyrics from isolated vocals (${percent}%)…`,
    });

    const slice = vocalMono16k.slice(win.startSample, win.endSample);
    const output = await transcriber(slice, {
      task: 'transcribe',
      return_timestamps: true,
      chunk_length_s: 30,
      stride_length_s: 5,
    });

    throwIfAborted(requestId);

    const rawChunks = Array.isArray(output.chunks) ? output.chunks : [];
    if (rawChunks.length > 0) {
      for (const ch of rawChunks) {
        const text = (ch.text ?? '').trim();
        if (!text) continue;
        const t0 = ch.timestamp?.[0];
        const t1 = ch.timestamp?.[1];
        const absStart =
          t0 !== null && t0 !== undefined && Number.isFinite(t0)
            ? Math.min(win.endSec, Math.max(win.startSec, win.startSec + t0))
            : win.startSec;
        const absEnd =
          t1 !== null && t1 !== undefined && Number.isFinite(t1)
            ? Math.min(win.endSec, Math.max(absStart, win.startSec + t1))
            : null;
        allChunks.push({ text, timestamp: [absStart, absEnd] });
      }
    } else if (output.text?.trim()) {
      allChunks.push({
        text: output.text.trim(),
        timestamp: [win.startSec, win.endSec],
      });
    }
  }

  throwIfAborted(requestId);

  postProgress(requestId, {
    phase: 'ready',
    percent: 100,
    indeterminate: false,
    windowIndex: totalWindows,
    totalWindows,
    message: 'Lyrics generated from vocals!',
  });

  workerScope.postMessage({
    type: 'result',
    requestId,
    chunks: allChunks,
  });
}

workerScope.onmessage = (event: MessageEvent<WhisperWorkerRequest>): void => {
  const msg = event.data;

  if (msg.type === 'abort') {
    abortedRequests.add(msg.requestId);
    return;
  }

  if (msg.type === 'dispose') {
    void releasePipeline()
      .then(() => {
        workerScope.postMessage({ type: 'disposed', requestId: msg.requestId });
      })
      .catch((err: unknown) => {
        workerScope.postMessage({
          type: 'error',
          requestId: msg.requestId,
          message: err instanceof Error ? err.message : String(err),
        });
      });
    return;
  }

  if (msg.type === 'transcribe') {
    abortedRequests.delete(msg.requestId);
    void handleTranscribe(msg.requestId, msg.modelId, msg.vocalMono16k, msg.windows).catch(
      (err: unknown) => {
        const isAbort =
          abortedRequests.has(msg.requestId) ||
          (err instanceof DOMException && err.name === 'AbortError');
        workerScope.postMessage({
          type: 'error',
          requestId: msg.requestId,
          message: isAbort
            ? 'Lyric generation canceled.'
            : err instanceof Error
              ? err.message
              : String(err),
          ...(isAbort ? { aborted: true } : {}),
        });
      },
    );
  }
};
