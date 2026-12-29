/**
 * Main-thread client for in-browser **Generate Lyrics from Audio** (`onnx-community/whisper-small`).
 *
 * - Keeps `@huggingface/transformers` strictly inside `whisperLyrics.worker.ts` (0 bytes in main bundle).
 * - Checks browser Cache API (`transformers-cache`) via `isWhisperModelCached()` for Smart Fallback.
 * - Uses VAD-gated transcription windows (`buildVocalTranscriptionWindows`), terminates the worker
 *   immediately on abort or completion to reclaim WASM memory, and enriches Japanese Kanji Romaji.
 */

import { enrichLyricsTrackWithJapaneseRomaji } from './japaneseRomaji';
import { containsJapaneseScript, containsKanji } from './romanize';
import {
  WHISPER_CACHE_NAME,
  WHISPER_MODEL_ID,
  buildLyricsTrackFromWhisperChunks,
  buildVocalTranscriptionWindows,
  type GeneratedLyricsResult,
  type LyricGenerationProgress,
  type VocalTranscriptionWindow,
  type WhisperTimestampChunk,
  type WhisperWorkerRequest,
  type WhisperWorkerResponse,
} from './whisperPostProcess';

export { WHISPER_CACHE_NAME, WHISPER_MODEL_ID, type LyricGenerationProgress };

const TARGET_SAMPLE_RATE = 16000;
const ENCODER_QUANTIZED_FILE = 'encoder_model_quantized.onnx';
const DECODER_QUANTIZED_FILE = 'decoder_model_merged_quantized.onnx';

/** Parameters for `generateLyricsFromVocals`. */
export interface GenerateLyricsFromVocalsParams {
  readonly vocalMono16k: Float32Array;
  readonly sampleRate: number;
  readonly durationSec: number;
  readonly modelId?: string;
  readonly onProgress?: (progress: LyricGenerationProgress) => void;
  readonly signal?: AbortSignal;
}

let nextWhisperRequestId = 1;

/**
 * Check whether both quantized encoder & decoder weights for `onnx-community/whisper-small`
 * are already saved in the browser Cache API (`transformers-cache`).
 *
 * Returns `false` safely when the Cache API is unavailable or blocked.
 */
export async function isWhisperModelCached(modelId = WHISPER_MODEL_ID): Promise<boolean> {
  if (typeof caches === 'undefined') {
    return false;
  }
  try {
    const cache = await caches.open(WHISPER_CACHE_NAME);
    const keys = await cache.keys();
    let hasEncoder = false;
    let hasDecoder = false;
    for (const req of keys) {
      const url = req.url;
      if (!url.includes(modelId)) {
        continue;
      }
      if (url.includes(ENCODER_QUANTIZED_FILE)) {
        hasEncoder = true;
      } else if (url.includes(DECODER_QUANTIZED_FILE)) {
        hasDecoder = true;
      }
      if (hasEncoder && hasDecoder) {
        return true;
      }
    }
    return false;
  } catch {
    return false;
  }
}

function resampleLinearMono(
  samples: Float32Array,
  srcRate: number,
  dstRate: number,
): Float32Array {
  if (srcRate === dstRate || samples.length === 0) {
    return samples;
  }
  const outLen = Math.max(1, Math.round((samples.length * dstRate) / srcRate));
  const out = new Float32Array(outLen);
  const ratio = (samples.length - 1) / Math.max(1, outLen - 1);
  const lastIdx = samples.length - 1;
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    if (idx >= lastIdx) {
      out[i] = samples[lastIdx] ?? 0;
    } else {
      out[i] = (samples[idx] ?? 0) * (1 - frac) + (samples[idx + 1] ?? 0) * frac;
    }
  }
  return out;
}

async function runWhisperWorker(params: {
  readonly modelId: string;
  readonly vocalMono16k: Float32Array;
  readonly windows: readonly VocalTranscriptionWindow[];
  readonly onProgress?: (progress: LyricGenerationProgress) => void;
  readonly signal?: AbortSignal;
}): Promise<readonly WhisperTimestampChunk[]> {
  if (params.signal?.aborted) {
    throw new DOMException('Lyric generation canceled.', 'AbortError');
  }
  if (typeof Worker === 'undefined') {
    throw new Error('Lyric generation requires a modern desktop browser.');
  }

  const worker = new Worker(new URL('./whisperLyrics.worker.ts', import.meta.url), {
    type: 'module',
  });
  const requestId = nextWhisperRequestId++;
  let terminated = false;

  const terminateNow = (): void => {
    if (!terminated) {
      terminated = true;
      worker.terminate();
    }
  };

  const cleanupGracefully = async (): Promise<void> => {
    if (terminated) {
      return;
    }
    try {
      await new Promise<void>((resolve) => {
        const timer = setTimeout(resolve, 1200);
        const onMsg = (ev: MessageEvent<WhisperWorkerResponse>): void => {
          if (ev.data.type === 'disposed' || ev.data.type === 'error') {
            clearTimeout(timer);
            worker.removeEventListener('message', onMsg);
            resolve();
          }
        };
        worker.addEventListener('message', onMsg);
        const disposeReq: WhisperWorkerRequest = { type: 'dispose', requestId: nextWhisperRequestId++ };
        worker.postMessage(disposeReq);
      });
    } catch {
      // Ignore worker shutdown errors.
    } finally {
      terminateNow();
    }
  };

  try {
    return await new Promise<readonly WhisperTimestampChunk[]>((resolve, reject) => {
      const onAbort = (): void => {
        const abortReq: WhisperWorkerRequest = { type: 'abort', requestId };
        try {
          worker.postMessage(abortReq);
        } catch {
          // Ignore postMessage failures when tearing down.
        }
        worker.removeEventListener('message', onMessage);
        worker.removeEventListener('error', onError);
        // Terminate immediately so ongoing download or inference stops & frees memory right away.
        terminateNow();
        reject(new DOMException('Lyric generation canceled.', 'AbortError'));
      };

      const onMessage = (ev: MessageEvent<WhisperWorkerResponse>): void => {
        const msg = ev.data;
        if (msg.requestId !== requestId) {
          return;
        }
        if (msg.type === 'progress') {
          params.onProgress?.(msg.progress);
          return;
        }
        if (msg.type === 'result') {
          params.signal?.removeEventListener('abort', onAbort);
          worker.removeEventListener('message', onMessage);
          worker.removeEventListener('error', onError);
          resolve(msg.chunks);
          return;
        }
        if (msg.type === 'error') {
          params.signal?.removeEventListener('abort', onAbort);
          worker.removeEventListener('message', onMessage);
          worker.removeEventListener('error', onError);
          reject(
            msg.aborted
              ? new DOMException(msg.message, 'AbortError')
              : new Error(msg.message),
          );
        }
      };

      const onError = (err: ErrorEvent): void => {
        params.signal?.removeEventListener('abort', onAbort);
        worker.removeEventListener('message', onMessage);
        worker.removeEventListener('error', onError);
        reject(new Error(err.message || 'Could not generate lyrics from the vocals.'));
      };

      worker.addEventListener('message', onMessage);
      worker.addEventListener('error', onError);
      params.signal?.addEventListener('abort', onAbort, { once: true });

      // Transfer a standalone copy so the caller's vocal buffer remains usable on the main thread.
      const transferableAudio = new Float32Array(params.vocalMono16k);
      const req: WhisperWorkerRequest = {
        type: 'transcribe',
        requestId,
        modelId: params.modelId,
        vocalMono16k: transferableAudio,
        windows: params.windows,
      };
      worker.postMessage(req, [transferableAudio.buffer]);
    });
  } finally {
    await cleanupGracefully();
  }
}

/**
 * Generate timed karaoke lyrics directly from a separated mono vocal stem in the browser.
 *
 * Runs VAD-gated transcription inside `whisperLyrics.worker.ts`, terminates the worker afterward
 * to reclaim memory, filters hallucinations, trims trailing vocal tails, enriches Japanese Kanji
 * Romaji when present, and returns `{ track, lrcText }`.
 */
export async function generateLyricsFromVocals(
  params: GenerateLyricsFromVocalsParams,
): Promise<GeneratedLyricsResult> {
  if (params.signal?.aborted) {
    throw new DOMException('Lyric generation canceled.', 'AbortError');
  }
  if (
    params.vocalMono16k.length === 0 ||
    !Number.isFinite(params.sampleRate) ||
    params.sampleRate <= 0
  ) {
    throw new Error('Isolated vocal audio is required to generate lyrics.');
  }

  const mono16k =
    params.sampleRate === TARGET_SAMPLE_RATE
      ? params.vocalMono16k
      : resampleLinearMono(params.vocalMono16k, params.sampleRate, TARGET_SAMPLE_RATE);

  const effectiveDurationSec =
    Number.isFinite(params.durationSec) && params.durationSec > 0
      ? params.durationSec
      : mono16k.length / TARGET_SAMPLE_RATE;

  const windows = buildVocalTranscriptionWindows(mono16k, TARGET_SAMPLE_RATE, effectiveDurationSec);
  if (windows.length === 0) {
    return {
      track: {
        source: 'user-pasted',
        isSynced: false,
        hasWordSync: false,
        offsetMs: 0,
        lines: [],
        plainLyrics: '',
      },
      lrcText: '',
    };
  }

  const chunks = await runWhisperWorker({
    modelId: params.modelId ?? WHISPER_MODEL_ID,
    vocalMono16k: mono16k,
    windows,
    ...(params.onProgress ? { onProgress: params.onProgress } : {}),
    ...(params.signal ? { signal: params.signal } : {}),
  });

  if (params.signal?.aborted) {
    throw new DOMException('Lyric generation canceled.', 'AbortError');
  }

  let { track, lrcText } = buildLyricsTrackFromWhisperChunks(chunks, effectiveDurationSec, mono16k);

  if (
    track.lines.length > 0 &&
    containsJapaneseScript(track.plainLyrics) &&
    containsKanji(track.plainLyrics)
  ) {
    try {
      track = await enrichLyricsTrackWithJapaneseRomaji(track);
    } catch {
      // Keep Tier-1 Kana romaji cleanly if the Japanese dictionary is offline.
    }
  }

  return { track, lrcText };
}
