/**
 * Main-thread client for opt-in in-browser AI Precision Sync (`mms_fa_uint8.onnx`).
 *
 * Prepares multilingual lyrics (stripping LRC timestamps & section headers, pre-romanizing
 * Japanese Kanji via `@patdx/kuromoji` when present), runs memory-safe chunked WASM inference
 * inside `ctcAlignment.worker.ts`, aligns every word via exact CTC Viterbi, reconstructs clean
 * monotonic `LyricLine[]`, and terminates the worker afterward so the ~303 MB WASM heap is
 * promptly reclaimed.
 */

import type { LyricsTrack } from '../types/karaoke';
import {
  MMS_FA_BLANK_ID,
  MMS_FA_VOCAB,
  alignPreparedLinesWithCtc,
  type PreparedCtcLine,
  type PreparedCtcWord,
} from './ctcAligner';
import {
  CTC_MODEL_CACHE_NAME,
  DEFAULT_CTC_MODEL_URL,
  type CtcAlignProgress,
  type CtcWorkerRequest,
  type CtcWorkerResponse,
} from './ctcAlignment.worker';
import { groupTokensIntoJapanesePhrases, loadJapaneseTokenizer } from './japaneseRomaji';
import { parsePlainLyricLines } from './plainAutoSync';
import { containsJapaneseScript, containsKanji } from './romanize';

export { CTC_MODEL_CACHE_NAME, DEFAULT_CTC_MODEL_URL, type CtcAlignProgress };

/** Input parameters for `alignLyricsTrackWithCtcModel`. */
export interface AlignLyricsWithCtcParams {
  readonly plainOrRawText: string;
  readonly vocalMono16k: Float32Array;
  readonly sampleRate: number;
  readonly durationSec: number;
  readonly chunkSec?: number;
  readonly modelUrl?: string;
  readonly onProgress?: (progress: CtcAlignProgress) => void;
  readonly signal?: AbortSignal;
}

const LRC_LINE_TAG_RE = /\[\d{1,3}:\d{2}(?:[.:]\d{1,3})?\]/g;
const LRC_WORD_TAG_RE = /<\d{1,3}:\d{2}(?:[.:]\d{1,3})?>/g;
const LRC_META_TAG_RE = /^\[[a-zA-Z]+\s*:[^\]]*\]\s*$/;

let nextRequestId = 1;

/**
 * Strip LRC/ELRC timestamps, LRC metadata headers (`[ti:...]`, `[ar:...]`), and section
 * markers (`[Verse 1]`, `[Chorus]`, `[Nakarat]`), returning clean display lines.
 */
export function extractCleanLinesForCtc(plainOrRawText: string): string[] {
  const strippedLines: string[] = [];
  for (const raw of plainOrRawText.split(/\r?\n/)) {
    const trimmed = raw.trim();
    if (!trimmed || LRC_META_TAG_RE.test(trimmed)) {
      continue;
    }
    const withoutTags = trimmed
      .replace(LRC_LINE_TAG_RE, ' ')
      .replace(LRC_WORD_TAG_RE, ' ')
      .replace(/\s+/g, ' ')
      .trim();
    if (withoutTags) {
      strippedLines.push(withoutTags);
    }
  }
  return parsePlainLyricLines(strippedLines.join('\n'));
}

/**
 * Prepare multilingual lines & words for CTC forced alignment.
 *
 * When Japanese Kanji is detected (`containsJapaneseScript && containsKanji`), pre-tokenizes
 * via `@patdx/kuromoji` so Kanji words align phonetically using their Hepburn Romaji readings
 * while preserving original Japanese display phrases and `romanized` subtitles.
 */
export async function prepareLyricsLinesForCtc(
  plainOrRawText: string,
): Promise<PreparedCtcLine[]> {
  const cleanLines = extractCleanLinesForCtc(plainOrRawText);
  if (cleanLines.length === 0) {
    return [];
  }

  const joined = cleanLines.join('\n');
  const needsJapaneseKanji = containsJapaneseScript(joined) && containsKanji(joined);
  const jpTokenizer = needsJapaneseKanji ? await loadJapaneseTokenizer() : null;

  const prepared: PreparedCtcLine[] = [];
  for (const lineText of cleanLines) {
    if (jpTokenizer && (containsJapaneseScript(lineText) || containsKanji(lineText))) {
      const phrases = groupTokensIntoJapanesePhrases(jpTokenizer.tokenize(lineText));
      const words: PreparedCtcWord[] = phrases
        .filter((p) => p.surface.length > 0)
        .map((p) => ({
          displayWord: p.surface,
          ...(p.romaji ? { romanized: p.romaji } : {}),
        }));
      if (words.length > 0) {
        prepared.push({ text: lineText, words });
        continue;
      }
    }

    const tokens = lineText.split(/\s+/).filter((tok) => tok.length > 0);
    if (tokens.length === 0) {
      continue;
    }
    prepared.push({
      text: lineText,
      words: tokens.map((tok) => ({ displayWord: tok })),
    });
  }

  return prepared;
}

/**
 * Check whether `mms_fa_uint8.onnx` is already persisted in local Cache API (`mikrofun-models-v1`)
 * so the UI can tell the user whether alignment will run offline immediately or download ~303 MB.
 */
export async function isCtcModelCached(modelUrl = DEFAULT_CTC_MODEL_URL): Promise<boolean> {
  if (typeof caches === 'undefined') {
    return false;
  }
  try {
    const cache = await caches.open(CTC_MODEL_CACHE_NAME);
    const match = await cache.match(modelUrl);
    return Boolean(match && match.ok);
  } catch {
    return false;
  }
}

function unpackFlatLogProbs(
  flat: Float32Array,
  numFrames: number,
  vocabSize: number,
): Float32Array[] {
  const rows: Float32Array[] = new Array<Float32Array>(numFrames);
  for (let f = 0; f < numFrames; f++) {
    const start = f * vocabSize;
    rows[f] = flat.subarray(start, start + vocabSize);
  }
  return rows;
}

async function runWorkerEmissions(
  params: {
    readonly modelUrl: string;
    readonly vocalMono16k: Float32Array;
    readonly sampleRate: number;
    readonly durationSec: number;
    readonly chunkSec?: number;
    readonly onProgress?: (progress: CtcAlignProgress) => void;
    readonly signal?: AbortSignal;
  },
): Promise<{
  readonly frames: Float32Array[];
  readonly frameDurationSec: number;
}> {
  if (params.signal?.aborted) {
    throw new DOMException('AI Precision Sync cancelled.', 'AbortError');
  }
  if (typeof Worker === 'undefined') {
    throw new Error('Web Workers are unavailable in this runtime.');
  }

  const worker = new Worker(new URL('./ctcAlignment.worker.ts', import.meta.url), {
    type: 'module',
  });
  const requestId = nextRequestId++;

  const cleanupWorker = async (): Promise<void> => {
    try {
      await new Promise<void>((resolve) => {
        const timer = setTimeout(resolve, 1500);
        const onMsg = (ev: MessageEvent<CtcWorkerResponse>): void => {
          if (ev.data.type === 'disposed' || ev.data.type === 'error') {
            clearTimeout(timer);
            worker.removeEventListener('message', onMsg);
            resolve();
          }
        };
        worker.addEventListener('message', onMsg);
        const disposeReq: CtcWorkerRequest = { type: 'dispose', requestId: nextRequestId++ };
        worker.postMessage(disposeReq);
      });
    } catch {
      // Ignore worker shutdown errors.
    } finally {
      worker.terminate();
    }
  };

  try {
    return await new Promise<{ frames: Float32Array[]; frameDurationSec: number }>(
      (resolve, reject) => {
        const onAbort = (): void => {
          const abortReq: CtcWorkerRequest = { type: 'abort', requestId };
          worker.postMessage(abortReq);
          worker.removeEventListener('message', onMessage);
          worker.removeEventListener('error', onError);
          reject(new DOMException('AI Precision Sync cancelled.', 'AbortError'));
        };

        const onMessage = (ev: MessageEvent<CtcWorkerResponse>): void => {
          const msg = ev.data;
          if (msg.requestId !== requestId) {
            return;
          }
          if (msg.type === 'progress') {
            params.onProgress?.(msg.progress);
            return;
          }
          if (msg.type === 'emissions') {
            params.signal?.removeEventListener('abort', onAbort);
            worker.removeEventListener('message', onMessage);
            worker.removeEventListener('error', onError);
            resolve({
              frames: unpackFlatLogProbs(msg.flatLogProbs, msg.numFrames, msg.vocabSize),
              frameDurationSec: msg.frameDurationSec,
            });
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
          reject(new Error(err.message || 'AI Precision Sync worker crashed.'));
        };

        worker.addEventListener('message', onMessage);
        worker.addEventListener('error', onError);
        params.signal?.addEventListener('abort', onAbort, { once: true });

        // Transfer a standalone copy so the caller's vocal buffer stays usable on the main thread.
        const transferableAudio = new Float32Array(params.vocalMono16k);
        const alignReq: CtcWorkerRequest = {
          type: 'align',
          requestId,
          modelUrl: params.modelUrl,
          vocalMono16k: transferableAudio,
          sampleRate: params.sampleRate,
          durationSec: params.durationSec,
          ...(params.chunkSec !== undefined ? { chunkSec: params.chunkSec } : {}),
        };
        worker.postMessage(alignReq, [transferableAudio.buffer]);
      },
    );
  } finally {
    await cleanupWorker();
  }
}

/**
 * Run opt-in in-browser CTC forced alignment (`mms_fa_uint8.onnx`) on a separated mono vocal
 * stem and plain or raw LRC lyrics, returning a word-synced `LyricsTrack`.
 */
export async function alignLyricsTrackWithCtcModel(
  params: AlignLyricsWithCtcParams,
): Promise<LyricsTrack> {
  if (params.signal?.aborted) {
    throw new DOMException('AI Precision Sync cancelled.', 'AbortError');
  }

  const preparedLines = await prepareLyricsLinesForCtc(params.plainOrRawText);
  if (preparedLines.length === 0) {
    return {
      source: 'user-pasted',
      isSynced: false,
      hasWordSync: false,
      offsetMs: 0,
      lines: [],
      plainLyrics: '',
    };
  }

  if (params.vocalMono16k.length === 0 || !Number.isFinite(params.sampleRate) || params.sampleRate <= 0) {
    throw new Error('A separated vocal stem is required for AI Precision Sync.');
  }

  const effectiveDurationSec =
    Number.isFinite(params.durationSec) && params.durationSec > 0
      ? params.durationSec
      : params.vocalMono16k.length / params.sampleRate;

  const { frames, frameDurationSec } = await runWorkerEmissions({
    modelUrl: params.modelUrl ?? DEFAULT_CTC_MODEL_URL,
    vocalMono16k: params.vocalMono16k,
    sampleRate: params.sampleRate,
    durationSec: effectiveDurationSec,
    ...(params.chunkSec !== undefined ? { chunkSec: params.chunkSec } : {}),
    ...(params.onProgress ? { onProgress: params.onProgress } : {}),
    ...(params.signal ? { signal: params.signal } : {}),
  });

  if (params.signal?.aborted) {
    throw new DOMException('AI Precision Sync cancelled.', 'AbortError');
  }

  const alignedLines = alignPreparedLinesWithCtc(
    frames,
    preparedLines,
    MMS_FA_VOCAB,
    frameDurationSec,
    MMS_FA_BLANK_ID,
    effectiveDurationSec,
  );

  params.onProgress?.({
    phase: 'ready',
    percent: 100,
    message: `AI Precision Sync aligned ${alignedLines.length} lines.`,
  });

  return {
    source: 'user-pasted',
    isSynced: alignedLines.length > 0,
    hasWordSync: alignedLines.some((ln) => ln.words.length > 0),
    offsetMs: 0,
    lines: alignedLines,
    plainLyrics: preparedLines.map((ln) => ln.text).join('\n'),
  };
}
