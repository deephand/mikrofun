/**
 * Pure, DOM-free post-processing for in-browser lyric generation from isolated vocals.
 *
 * - Builds VAD-gated transcription windows (`<= 25 s`) using `detectVocalSpans` to skip
 *   long instrumental intros/solos and prevent transcription hallucinations.
 * - Strips known subtitle/music hallucination boilerplate and 4x+ word stutter loops.
 * - Splits overly long segments into balanced singable karaoke lines, applies
 *   `interpolateLineWords` + `trimTrailingWordTailsToVocalActivity`, and serializes `.lrc`.
 */

import type { LyricLine, LyricsTrack } from '../types/karaoke';
import {
  computeVocalActivityMask,
  trimTrailingWordTailsToVocalActivity,
} from './ctcAligner';
import { interpolateLineWords } from './lrcParser';
import { detectVocalSpans } from './plainAutoSync';

/** Default Hugging Face Whisper model ID used for in-browser lyric generation. */
export const WHISPER_MODEL_ID = 'onnx-community/whisper-small';

/** Browser Cache API store used by `@huggingface/transformers`. */
export const WHISPER_CACHE_NAME = 'transformers-cache';

/** Consumer-friendly progress payload emitted during lyric generation. */
export interface LyricGenerationProgress {
  readonly phase: 'downloading' | 'compiling' | 'transcribing' | 'ready';
  readonly loadedBytes?: number;
  readonly totalBytes?: number;
  readonly percent: number;
  readonly indeterminate: boolean;
  readonly message: string;
  readonly windowIndex?: number;
  readonly totalWindows?: number;
}

/** A voiced slice of the 16 kHz mono vocal stem scheduled for transcription. */
export interface VocalTranscriptionWindow {
  readonly index: number;
  readonly startSec: number;
  readonly endSec: number;
  readonly startSample: number;
  readonly endSample: number;
}

/** Single timestamped segment returned by the speech-recognition pipeline. */
export interface WhisperTimestampChunk {
  readonly text: string;
  readonly timestamp: readonly [number | null, number | null];
}

/** Final synced karaoke track plus editable `.lrc` text produced from audio. */
export interface GeneratedLyricsResult {
  readonly track: LyricsTrack;
  readonly lrcText: string;
}

/** Messages sent from `whisperClient.ts` into `whisperLyrics.worker.ts`. */
export type WhisperWorkerRequest =
  | {
      readonly type: 'transcribe';
      readonly requestId: number;
      readonly modelId: string;
      readonly vocalMono16k: Float32Array;
      readonly windows: readonly VocalTranscriptionWindow[];
    }
  | {
      readonly type: 'abort';
      readonly requestId: number;
    }
  | {
      readonly type: 'dispose';
      readonly requestId: number;
    };

/** Messages sent back from `whisperLyrics.worker.ts` to `whisperClient.ts`. */
export type WhisperWorkerResponse =
  | {
      readonly type: 'progress';
      readonly requestId: number;
      readonly progress: LyricGenerationProgress;
    }
  | {
      readonly type: 'result';
      readonly requestId: number;
      readonly chunks: readonly WhisperTimestampChunk[];
    }
  | {
      readonly type: 'disposed';
      readonly requestId: number;
    }
  | {
      readonly type: 'error';
      readonly requestId: number;
      readonly message: string;
      readonly aborted?: boolean;
    };

const MAX_MERGE_GAP_SEC = 3.0;
const MAX_LINE_WORDS = 10;
const MAX_LINE_DURATION_SEC = 6.0;
const MAX_UNSPACED_LINE_CHARS = 26;

const BRACKET_SOUND_TAG_RE =
  /[\(\[\{【（]\s*(?:music|instrumental|singing|applause|laughter|cheering|silence|noise|blank_audio|inaudible|vocalizing|humming|sighs?|laughs?|clapping|音楽|拍手|笑い|無音|음악|박수|웃음|müzik|alkış)\s*[\)\]\}】）]/gi;

const MUSIC_SYMBOL_RE = /[♪♫♬♩🎵🎶]+/g;

const HALLUCINATION_PHRASE_RES: readonly RegExp[] = [
  /\bthanks?\s+(?:you\s+)?(?:so\s+much\s+)?for\s+watching[!.,\s]*/gi,
  /\bthank\s+you\s+(?:so\s+much\s+)?for\s+(?:watching|listening)[!.,\s]*/gi,
  /\bplease\s+(?:like\s+and\s+)?subscribe[!.,\s]*/gi,
  /\blike\s+and\s+subscribe[!.,\s]*/gi,
  /\bsubtitles?\s+by\b[^!?\n]*/gi,
  /\bcaptions?\s+by\b[^!?\n]*/gi,
  /\btranslated\s+by\b[^!?\n]*/gi,
  /\bamara\.org\b[^!?\n]*/gi,
  /\bmbc\s*뉴스\b[^.!?\n]*/gi,
  /ご視聴ありがとう(?:ございました|ございます)[。！!]*/g,
  /チャンネル登録(?:お願いします|よろしくお願?いします)[。！!]*/g,
  /시청\s*해\s*주셔서\s*감사합니다[.!。]*/g,
  /구독과\s*좋아요[.!。]*/g,
  /\b(?:altyazı\s*m\.?k\.?|abone\s+olmayı\s+unutmayın)[.!,\s]*/gi,
];

const WORD_STUTTER_RE = /(?:^|\s)([\p{L}\p{N}']{1,24})(?:[\s,]+(\1)){3,}(?=$|[\s,.!?])/giu;
const CHAR_STUTTER_RE = /([\p{L}])\1{5,}/gu;

function roundSec(sec: number): number {
  return Math.round(sec * 10000) / 10000;
}

function splitIntervalIntoWindows(
  startSec: number,
  endSec: number,
  maxWindowSec: number,
): Array<{ startSec: number; endSec: number }> {
  const dur = endSec - startSec;
  if (dur <= maxWindowSec) {
    return [{ startSec, endSec }];
  }
  const count = Math.ceil(dur / maxWindowSec);
  const step = dur / count;
  const out: Array<{ startSec: number; endSec: number }> = [];
  for (let i = 0; i < count; i++) {
    const s = startSec + i * step;
    const e = i === count - 1 ? endSec : startSec + (i + 1) * step;
    out.push({ startSec: s, endSec: e });
  }
  return out;
}

/**
 * Partition an isolated mono vocal stem into voiced transcription windows (`<= maxWindowSec`)
 * using `detectVocalSpans`, skipping long instrumental intros/breaks to avoid hallucinations.
 * Falls back to full-song contiguous `<= maxWindowSec` windows if no vocal spans are detected.
 */
export function buildVocalTranscriptionWindows(
  vocalMono16k: Float32Array,
  sampleRate: number,
  durationSec: number,
  maxWindowSec = 25,
  padSec = 0.25,
): VocalTranscriptionWindow[] {
  const n = vocalMono16k.length;
  if (n === 0 || !Number.isFinite(sampleRate) || sampleRate <= 0) {
    return [];
  }

  const audioDur = n / sampleRate;
  const effectiveDur =
    Number.isFinite(durationSec) && durationSec > 0 ? Math.min(durationSec, audioDur) : audioDur;
  const safeMaxWin = Math.max(4, maxWindowSec);
  const safePad = Math.max(0, padSec);

  const spans = detectVocalSpans(vocalMono16k, sampleRate, effectiveDur);
  const intervals: Array<{ startSec: number; endSec: number }> = [];

  if (spans.length === 0) {
    intervals.push(...splitIntervalIntoWindows(0, effectiveDur, safeMaxWin));
  } else {
    const padded = spans.map((sp) => ({
      startSec: Math.max(0, sp.start - safePad),
      endSec: Math.min(effectiveDur, sp.end + safePad),
    }));

    let curStart = padded[0]?.startSec ?? 0;
    let curEnd = padded[0]?.endSec ?? 0;

    for (let i = 1; i < padded.length; i++) {
      const next = padded[i];
      if (!next) continue;
      const gap = next.startSec - curEnd;
      const mergedDur = next.endSec - curStart;
      if (gap <= MAX_MERGE_GAP_SEC && mergedDur <= safeMaxWin) {
        curEnd = Math.max(curEnd, next.endSec);
      } else {
        intervals.push(...splitIntervalIntoWindows(curStart, curEnd, safeMaxWin));
        curStart = next.startSec;
        curEnd = next.endSec;
      }
    }
    intervals.push(...splitIntervalIntoWindows(curStart, curEnd, safeMaxWin));
  }

  const windows: VocalTranscriptionWindow[] = [];
  for (const iv of intervals) {
    const startSec = roundSec(Math.max(0, Math.min(effectiveDur, iv.startSec)));
    const endSec = roundSec(Math.max(startSec, Math.min(effectiveDur, iv.endSec)));
    const startSample = Math.max(0, Math.min(n, Math.floor(startSec * sampleRate)));
    const endSample = Math.max(startSample, Math.min(n, Math.ceil(endSec * sampleRate)));
    if (endSample > startSample && endSec > startSec) {
      windows.push({
        index: windows.length,
        startSec,
        endSec,
        startSample,
        endSample,
      });
    }
  }
  return windows;
}

/**
 * Strip common music-video / subtitle hallucination boilerplate (`[Music]`, `♪`,
 * `"Thank you for watching"`, `"Please subscribe"`, `"Subtitles by..."`, `"Amara.org"`)
 * and collapse 4x+ identical word stutter loops while preserving real multilingual lyrics.
 */
export function filterHallucinatedSegmentText(text: string): string {
  if (!text) {
    return '';
  }

  let cleaned = text
    .replace(BRACKET_SOUND_TAG_RE, ' ')
    .replace(MUSIC_SYMBOL_RE, ' ');

  for (const re of HALLUCINATION_PHRASE_RES) {
    cleaned = cleaned.replace(re, ' ');
  }

  cleaned = cleaned.replace(/\s+/g, ' ').trim();
  if (!cleaned) {
    return '';
  }

  // If the entire segment is just one token repeated 4+ times (classic Whisper loop), drop it.
  const tokens = cleaned
    .split(/\s+/)
    .map((t) => t.replace(/^[^\p{L}\p{N}']+|[^\p{L}\p{N}']+$/gu, '').toLowerCase())
    .filter((t) => t.length > 0);
  if (tokens.length >= 4 && new Set(tokens).size === 1) {
    return '';
  }

  // Otherwise collapse inline 4x+ identical word stutters and 6x+ character stutters.
  cleaned = cleaned
    .replace(WORD_STUTTER_RE, ' $1')
    .replace(CHAR_STUTTER_RE, '$1$1')
    .replace(/\s+([,.!?;:])/g, '$1')
    .replace(/\s+/g, ' ')
    .trim();

  // Drop segments that contain no letters or digits (pure punctuation leftovers).
  if (!/[\p{L}\p{N}]/u.test(cleaned)) {
    return '';
  }

  return cleaned;
}

function splitLongLineText(text: string, targetParts: number): string[] {
  const words = text.split(/\s+/).filter((w) => w.length > 0);

  // Unspaced CJK / Japanese text fallback: split near Japanese punctuation or balanced char count.
  if (words.length <= 1) {
    const chars = Array.from(text);
    if (chars.length <= MAX_UNSPACED_LINE_CHARS || targetParts <= 1) {
      return [text];
    }
    const parts: string[] = [];
    const chunkLen = Math.ceil(chars.length / targetParts);
    let cursor = 0;
    while (cursor < chars.length) {
      let end = Math.min(chars.length, cursor + chunkLen);
      if (end < chars.length) {
        // Look ±4 chars around ideal cut for Japanese/CJK punctuation.
        for (let probe = Math.max(cursor + 4, end - 4); probe <= Math.min(chars.length - 2, end + 4); probe++) {
          const ch = chars[probe];
          if (ch === '、' || ch === '。' || ch === '！' || ch === '？' || ch === ',' || ch === '.') {
            end = probe + 1;
            break;
          }
        }
      }
      const piece = chars.slice(cursor, end).join('').trim();
      if (piece) {
        parts.push(piece);
      }
      cursor = end;
    }
    return parts.length > 0 ? parts : [text];
  }

  if (words.length < 4 || targetParts <= 1) {
    return [text];
  }

  const parts: string[] = [];
  const remainingWords = [...words];
  for (let remainingParts = targetParts; remainingParts > 1; remainingParts--) {
    if (remainingWords.length <= remainingParts) {
      break;
    }
    const ideal = Math.round(remainingWords.length / remainingParts);
    let splitIdx = ideal;
    // Prefer splitting right after clause punctuation within ±2 words of the midpoint.
    const lo = Math.max(2, ideal - 2);
    const hi = Math.min(remainingWords.length - 2, ideal + 2);
    for (let k = lo; k <= hi; k++) {
      const candidateWord = remainingWords[k - 1] ?? '';
      if (/[,;:.!?、。！？]$/.test(candidateWord)) {
        splitIdx = k;
        break;
      }
    }
    parts.push(remainingWords.splice(0, splitIdx).join(' '));
  }
  if (remainingWords.length > 0) {
    parts.push(remainingWords.join(' '));
  }
  return parts;
}

/** Format seconds into canonical LRC `[mm:ss.xx]` tag. */
export function formatLrcTimestamp(sec: number): string {
  const clamped = Math.max(0, Number.isFinite(sec) ? sec : 0);
  const totalCentis = Math.round(clamped * 100);
  const mins = Math.floor(totalCentis / 6000);
  const secs = Math.floor((totalCentis % 6000) / 100);
  const centis = totalCentis % 100;
  return `[${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}.${String(centis).padStart(2, '0')}]`;
}

/** Serialize a `LyricsTrack`'s synced lines into clean editable `.lrc` text. */
export function serializeTrackToLrc(track: LyricsTrack): string {
  return track.lines
    .map((line) => `${formatLrcTimestamp(line.start)} ${line.text}`)
    .join('\n');
}

/**
 * Convert timestamped Whisper transcription chunks into a clean, monotonic karaoke `LyricsTrack`
 * and matching `.lrc` text:
 * - Filters out hallucinated boilerplate and stutter loops.
 * - Splits long segments (`> 10` words or `> 6 s`) into balanced singable lines.
 * - Interpolates word timings via `interpolateLineWords` and trims stretched vocal tails via
 *   `trimTrailingWordTailsToVocalActivity` when `vocalMono16k` is provided.
 */
export function buildLyricsTrackFromWhisperChunks(
  chunks: readonly WhisperTimestampChunk[],
  durationSec: number,
  vocalMono16k?: Float32Array,
): GeneratedLyricsResult {
  const maxDur = Number.isFinite(durationSec) && durationSec > 0 ? durationSec : 0;

  interface CleanSeg {
    readonly start: number;
    readonly end: number;
    readonly text: string;
  }

  const rawValid: Array<{ start: number; end: number | null; text: string }> = [];
  for (const chunk of chunks) {
    const text = filterHallucinatedSegmentText(chunk.text);
    if (!text) continue;
    const rawStart = chunk.timestamp[0];
    const rawEnd = chunk.timestamp[1];
    const start =
      rawStart !== null && Number.isFinite(rawStart) ? Math.max(0, rawStart) : 0;
    const end =
      rawEnd !== null && Number.isFinite(rawEnd) ? Math.max(start, rawEnd) : null;
    rawValid.push({ start, end, text });
  }

  rawValid.sort((a, b) => a.start - b.start);

  const vad =
    vocalMono16k && vocalMono16k.length > 0 ? computeVocalActivityMask(vocalMono16k) : null;
  const trimSegmentEndToVoice = (startSec: number, endSec: number): number => {
    if (!vad || vad.mask.length === 0 || vad.frameSec <= 0 || vad.activeRatio <= 0) {
      return endSec;
    }
    const minEnd = Math.min(endSec, startSec + 0.25);
    const fStart = Math.max(0, Math.floor(minEnd / vad.frameSec));
    const fEnd = Math.min(vad.mask.length - 1, Math.floor((endSec - 0.03) / vad.frameSec));
    let lastVoiced = -1;
    for (let f = fEnd; f >= fStart; f--) {
      if (vad.mask[f] === 1) {
        lastVoiced = f;
        break;
      }
    }
    if (lastVoiced < 0) {
      return endSec;
    }
    const release = roundSec(Math.min(endSec, Math.max(minEnd, (lastVoiced + 1) * vad.frameSec)));
    return release < endSec - 0.05 ? release : endSec;
  };

  const segments: CleanSeg[] = [];
  for (let i = 0; i < rawValid.length; i++) {
    const item = rawValid[i];
    if (!item) continue;
    const next = rawValid[i + 1];
    const fallbackEnd = next ? Math.max(item.start + 0.25, next.start) : item.start + 3.0;
    const resolvedEnd = item.end !== null && item.end > item.start ? item.end : fallbackEnd;
    const clampedStart = maxDur > 0 ? Math.min(maxDur, item.start) : item.start;
    const clampedEnd = maxDur > 0 ? Math.min(maxDur, resolvedEnd) : resolvedEnd;

    // Skip near-simultaneous duplicate boundary emissions.
    const prev = segments[segments.length - 1];
    if (
      prev &&
      prev.text.toLowerCase() === item.text.toLowerCase() &&
      Math.abs(clampedStart - prev.start) < 0.25
    ) {
      continue;
    }

    if (clampedEnd > clampedStart) {
      const trimmedEnd = trimSegmentEndToVoice(clampedStart, clampedEnd);
      segments.push({ start: clampedStart, end: trimmedEnd, text: item.text });
    }
  }

  const lines: LyricLine[] = [];
  let prevEnd = 0;

  for (const seg of segments) {
    const wordCount = seg.text.split(/\s+/).filter((w) => w.length > 0).length;
    const segDur = seg.end - seg.start;
    const charCount = Array.from(seg.text).length;

    let partsCount = 1;
    if (wordCount > MAX_LINE_WORDS) {
      partsCount = Math.ceil(wordCount / MAX_LINE_WORDS);
    } else if (segDur > MAX_LINE_DURATION_SEC && wordCount >= 4) {
      partsCount = Math.max(2, Math.ceil(segDur / MAX_LINE_DURATION_SEC));
    } else if (wordCount <= 1 && charCount > MAX_UNSPACED_LINE_CHARS) {
      partsCount = Math.ceil(charCount / MAX_UNSPACED_LINE_CHARS);
    }

    const subTexts = splitLongLineText(seg.text, partsCount);
    const weights = subTexts.map((t) => Math.max(1, Array.from(t).length));
    const totalWeight = weights.reduce((sum, w) => sum + w, 0);

    let cursor = Math.max(prevEnd, seg.start);
    const effectiveEnd = Math.max(cursor + 0.15, seg.end);
    const span = effectiveEnd - cursor;

    for (let j = 0; j < subTexts.length; j++) {
      const subText = subTexts[j];
      if (!subText) continue;
      const w = weights[j] ?? 1;
      const subStart = roundSec(cursor);
      const rawSubEnd = j === subTexts.length - 1 ? effectiveEnd : cursor + (span * w) / totalWeight;
      const subEnd = roundSec(
        maxDur > 0 ? Math.min(maxDur, Math.max(subStart + 0.1, rawSubEnd)) : Math.max(subStart + 0.1, rawSubEnd),
      );
      if (subEnd > subStart) {
        lines.push(interpolateLineWords({ start: subStart, end: subEnd, text: subText, words: [] }));
        prevEnd = subEnd;
      }
      cursor = rawSubEnd;
    }
  }

  let track: LyricsTrack = {
    source: 'user-pasted',
    isSynced: lines.length > 0,
    hasWordSync: lines.some((ln) => ln.words.length > 0),
    offsetMs: 0,
    lines,
    plainLyrics: lines.map((ln) => ln.text).join('\n'),
  };

  if (vocalMono16k && vocalMono16k.length > 0 && track.lines.length > 0) {
    track = trimTrailingWordTailsToVocalActivity(track, vocalMono16k);
  }

  return {
    track,
    lrcText: serializeTrackToLrc(track),
  };
}
