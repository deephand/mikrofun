/**
 * 0 MB Vocal-Activity (VAD) Auto-Sync for user-pasted plain-text lyrics.
 *
 * Computes a bleed-adaptive short-window RMS vocal activity mask (`20 ms` frames,
 * `p5` bleed floor, `420 ms` hangover bridging) to extract contiguous singing spans,
 * then maps plain-text lyric lines proportionally by syllable/character weight across
 * those active spans—skipping silent intros and instrumental interludes cleanly—and
 * interpolates per-word timings via `interpolateLineWords()` for smooth 60 fps sweeps.
 */

import type { LyricLine, LyricsTrack } from '../types/karaoke';
import { interpolateLineWords } from './lrcParser';

const FRAME_MS = 20;
const HOP_MS = 10;
const HANGOVER_MS = 420;
const MIN_ACTIVE_MS = 120;
const MIN_ABS_RMS = 0.005;
const REL_DB_BELOW_P95 = 26;
const ISOLATED_GAP_SEC = 1.5;
const MIN_ISOLATED_SPAN_SEC = 0.45;
const FAINT_SPAN_RATIO_OF_P95 = 0.28;
const MAX_LEADING_BLIP_SEC = 0.55;
const LEADING_BLIP_FOLLOW_GAP_SEC = 2.5;

/** Contiguous detected vocal singing span in seconds. */
export interface VocalSpan {
  readonly start: number;
  readonly end: number;
}

interface RawVocalSpan extends VocalSpan {
  readonly meanRms: number;
}

/** Matches standalone bracketed section markers such as `[Verse 1]`, `[Chorus]`, `[Nakarat]`. */
const BRACKET_SECTION_RE = /^\[[^\]]+\]$/;

/** Matches common unbracketed standalone section headers with trailing colon (e.g. `Nakarat:`). */
const COLON_SECTION_RE =
  /^(?:verse|chorus|pre-?chorus|post-?chorus|bridge|intro|outro|hook|refrain|interlude|instrumental|solo|nakarat|giriş|köprü|bölüm|kıta)(?:\s+\d+)?\s*:$/i;

function roundSec(sec: number): number {
  return Math.round(sec * 10000) / 10000;
}

function percentile(values: Float32Array, q: number): number {
  if (values.length === 0) {
    return 0;
  }
  const sorted = Float32Array.from(values).sort();
  const idx = (sorted.length - 1) * Math.max(0, Math.min(1, q / 100));
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  const vLo = sorted[lo] ?? 0;
  const vHi = sorted[hi] ?? vLo;
  return lo === hi ? vLo : vLo * (hi - idx) + vHi * (idx - lo);
}

/**
 * Parse clean displayable lyric lines from plain text, stripping empty lines and
 * standalone section headers such as `[Verse 1]`, `[Chorus]`, `[Nakarat]`.
 */
export function parsePlainLyricLines(plainText: string): string[] {
  const result: string[] = [];
  for (const raw of plainText.split(/\r?\n/)) {
    const trimmed = raw.trim();
    if (!trimmed) {
      continue;
    }
    if (BRACKET_SECTION_RE.test(trimmed) || COLON_SECTION_RE.test(trimmed)) {
      continue;
    }
    result.push(trimmed);
  }
  return result;
}

function estimateLineWeight(text: string): number {
  const words = text.trim().split(/\s+/).filter((w) => w.length > 0);
  let charWeight = 0;
  for (const ch of text) {
    const code = ch.charCodeAt(0);
    if (code >= 0xac00 && code <= 0xd7a3) {
      // Hangul syllable block carries a full syllable.
      charWeight += 2.2;
    } else if (/[\p{L}\p{N}]/u.test(ch)) {
      charWeight += 1.0;
    }
  }
  return Math.max(4, charWeight + words.length * 1.5);
}

/**
 * Detect contiguous active singing spans `[{ start, end }]` from a mono vocal stem.
 *
 * Uses `20 ms` RMS windows (`10 ms` hop), `p5` bleed-floor adaptation, `420 ms`
 * hangover bridging (keeping emotional/comma breaths inside a ballad line glued),
 * and isolated short/faint bleed-blip filtering so piano intros and guitar solos
 * never steal lyric lines.
 */
export function detectVocalSpans(
  vocalMono: Float32Array,
  sampleRate: number,
  durationSec?: number,
): VocalSpan[] {
  const n = vocalMono.length;
  if (n === 0 || !Number.isFinite(sampleRate) || sampleRate <= 0) {
    return [];
  }

  const audioDurationSec = n / sampleRate;
  const maxDur =
    durationSec !== undefined && Number.isFinite(durationSec) && durationSec > 0
      ? durationSec
      : audioDurationSec;

  const frameLen = Math.max(1, Math.round((sampleRate * FRAME_MS) / 1000));
  const hopLen = Math.max(1, Math.round((sampleRate * HOP_MS) / 1000));
  const nFrames = Math.max(1, 1 + Math.floor(Math.max(0, n - frameLen) / hopLen));

  // O(N) sliding-window RMS via Float64 prefix sum of squared samples.
  const prefix = new Float64Array(n + 1);
  let acc = 0;
  for (let i = 0; i < n; i++) {
    const x = vocalMono[i] ?? 0;
    acc += x * x;
    prefix[i + 1] = acc;
  }

  const rms = new Float32Array(nFrames);
  for (let f = 0; f < nFrames; f++) {
    const start = f * hopLen;
    const end = Math.min(n, start + frameLen);
    const count = Math.max(1, end - start);
    const sumSq = (prefix[end] ?? 0) - (prefix[start] ?? 0);
    rms[f] = Math.sqrt(Math.max(0, sumSq / count));
  }

  const p95 = percentile(rms, 95);
  if (p95 < MIN_ABS_RMS) {
    return [];
  }

  const p5 = percentile(rms, 5);
  const relThresh = p95 * Math.pow(10, -REL_DB_BELOW_P95 / 20);
  let threshold = Math.max(MIN_ABS_RMS, relThresh);

  // Bleed-adaptive noise floor: prevents continuous backing bleed from collapsing VAD
  // while keeping dense rap stems (75–88% voiced) from falsely raising the floor.
  if (p5 > relThresh && p95 > p5 * 1.35) {
    const bleedThresh = Math.min(0.65 * p95, p5 + 0.3 * (p95 - p5));
    threshold = Math.max(threshold, bleedThresh);
  }

  const mask = new Uint8Array(nFrames);
  for (let f = 0; f < nFrames; f++) {
    mask[f] = (rms[f] ?? 0) >= threshold ? 1 : 0;
  }

  // Smooth hangover (~420 ms) bridges brief comma/emotional breaths inside ballad lines.
  const hangFrames = Math.max(0, Math.round(HANGOVER_MS / HOP_MS));
  let i = 0;
  while (i < nFrames) {
    if (mask[i] === 1) {
      i++;
      continue;
    }
    let j = i;
    while (j < nFrames && mask[j] === 0) {
      j++;
    }
    if (i > 0 && j < nFrames && j - i <= hangFrames) {
      for (let k = i; k < j; k++) {
        mask[k] = 1;
      }
    }
    i = j;
  }

  // Extract contiguous active spans with mean RMS, dropping tiny blips shorter than MIN_ACTIVE_MS.
  const minActiveFrames = Math.max(1, Math.round(MIN_ACTIVE_MS / HOP_MS));
  const frameSec = HOP_MS / 1000;
  const rawSpans: RawVocalSpan[] = [];
  i = 0;
  while (i < nFrames) {
    if (mask[i] === 0) {
      i++;
      continue;
    }
    let j = i;
    let rmsSum = 0;
    while (j < nFrames && mask[j] === 1) {
      rmsSum += rms[j] ?? 0;
      j++;
    }
    if (j - i >= minActiveFrames) {
      const start = roundSec(Math.max(0, Math.min(maxDur, i * frameSec)));
      const end = roundSec(Math.max(start, Math.min(maxDur, j * frameSec)));
      if (end > start) {
        rawSpans.push({ start, end, meanRms: rmsSum / (j - i) });
      }
    }
    i = j;
  }

  if (rawSpans.length <= 1) {
    return rawSpans.map(({ start, end }) => ({ start, end }));
  }

  // Drop isolated short (< 0.45 s) or faint (< 0.28 * p95) instrumental bleed blips,
  // preserving rawSpans if filtering would otherwise eliminate every span.
  const faintThreshold = p95 * FAINT_SPAN_RATIO_OF_P95;
  const strongSpans: RawVocalSpan[] = [];
  for (let idx = 0; idx < rawSpans.length; idx++) {
    const span = rawSpans[idx];
    if (!span) continue;
    const prev = rawSpans[idx - 1];
    const next = rawSpans[idx + 1];
    const gapBefore = prev ? span.start - prev.end : Number.POSITIVE_INFINITY;
    const gapAfter = next ? next.start - span.end : Number.POSITIVE_INFINITY;
    const dur = span.end - span.start;
    const isIsolated = gapBefore > ISOLATED_GAP_SEC && gapAfter > ISOLATED_GAP_SEC;
    if (isIsolated && (dur < MIN_ISOLATED_SPAN_SEC || span.meanRms < faintThreshold)) {
      continue;
    }
    strongSpans.push(span);
  }

  const kept = strongSpans.length > 0 ? strongSpans : rawSpans;

  // Also strip any short leading intro blip (< 0.55 s) followed by > 2.5 s of silence.
  while (kept.length > 1) {
    const first = kept[0];
    const second = kept[1];
    if (
      first &&
      second &&
      first.end - first.start < MAX_LEADING_BLIP_SEC &&
      second.start - first.end > LEADING_BLIP_FOLLOW_GAP_SEC
    ) {
      kept.shift();
      continue;
    }
    break;
  }

  return kept.map(({ start, end }) => ({ start, end }));
}

function reduceSpansToAtMost(spans: readonly VocalSpan[], maxCount: number): VocalSpan[] {
  if (spans.length <= maxCount) {
    return [...spans];
  }
  if (maxCount <= 1) {
    // Pick the single longest active singing span so one line never straddles a silent break.
    let longest: VocalSpan | undefined;
    let bestDur = -1;
    for (const s of spans) {
      const d = s.end - s.start;
      if (d > bestDur) {
        bestDur = d;
        longest = s;
      }
    }
    return longest ? [longest] : [];
  }

  const working: VocalSpan[] = [...spans];
  while (working.length > maxCount) {
    let bestIdx = 0;
    let smallestGap = Number.POSITIVE_INFINITY;
    for (let j = 0; j < working.length - 1; j++) {
      const curr = working[j];
      const next = working[j + 1];
      if (!curr || !next) continue;
      const gap = next.start - curr.end;
      if (gap < smallestGap) {
        smallestGap = gap;
        bestIdx = j;
      }
    }
    const left = working[bestIdx];
    const right = working[bestIdx + 1];
    if (!left || !right) {
      break;
    }
    working.splice(bestIdx, 2, { start: left.start, end: right.end });
  }
  return working;
}

function distributeLinesAcrossSpans(
  lineTexts: readonly string[],
  spans: readonly VocalSpan[],
): LyricLine[] {
  const nLines = lineTexts.length;
  if (nLines === 0 || spans.length === 0) {
    return [];
  }

  const activeSpans = reduceSpansToAtMost(spans, nLines);
  const mSpans = activeSpans.length;
  if (mSpans === 0) {
    return [];
  }

  const weights = lineTexts.map(estimateLineWeight);
  const cumWeights = new Float64Array(nLines + 1);
  for (let i = 0; i < nLines; i++) {
    cumWeights[i + 1] = (cumWeights[i] ?? 0) + (weights[i] ?? 1);
  }
  const totalWeight = Math.max(1, cumWeights[nLines] ?? 1);

  const cumActive = new Float64Array(mSpans + 1);
  for (let j = 0; j < mSpans; j++) {
    const sp = activeSpans[j];
    const dur = sp ? Math.max(0.05, sp.end - sp.start) : 0.05;
    cumActive[j + 1] = (cumActive[j] ?? 0) + dur;
  }
  const totalActive = Math.max(0.05, cumActive[mSpans] ?? 0.05);

  // Partition line indices [0..nLines] into mSpans non-empty monotonic groups so no
  // individual lyric line ever straddles a silent instrumental interlude.
  const cuts: number[] = [0];
  for (let j = 1; j < mSpans; j++) {
    const prevCut = cuts[j - 1] ?? 0;
    const minCut = prevCut + 1;
    const maxCut = nLines - (mSpans - j);
    const targetFrac = (cumActive[j] ?? 0) / totalActive;

    let bestCut = minCut;
    let bestErr = Number.POSITIVE_INFINITY;
    for (let idx = minCut; idx <= maxCut; idx++) {
      const frac = (cumWeights[idx] ?? 0) / totalWeight;
      const err = Math.abs(frac - targetFrac);
      if (err < bestErr) {
        bestErr = err;
        bestCut = idx;
      }
    }
    cuts.push(bestCut);
  }
  cuts.push(nLines);

  const result: LyricLine[] = [];
  for (let j = 0; j < mSpans; j++) {
    const span = activeSpans[j];
    const startIdx = cuts[j] ?? 0;
    const endIdx = cuts[j + 1] ?? startIdx;
    if (!span || endIdx <= startIdx) {
      continue;
    }

    const spanDur = Math.max(0.05 * (endIdx - startIdx), span.end - span.start);
    let groupWeight = 0;
    for (let i = startIdx; i < endIdx; i++) {
      groupWeight += weights[i] ?? 1;
    }
    const denom = Math.max(1, groupWeight);

    let cursor = span.start;
    for (let i = startIdx; i < endIdx; i++) {
      const text = lineTexts[i];
      if (!text) continue;
      const isLastInSpan = i === endIdx - 1;
      const lineDur = (spanDur * (weights[i] ?? 1)) / denom;
      const start = roundSec(cursor);
      const end = roundSec(
        isLastInSpan ? Math.max(start + 0.05, span.end) : Math.max(start + 0.05, cursor + lineDur),
      );
      result.push(interpolateLineWords({ start, end, text, words: [] }));
      cursor = end;
    }
  }

  return result;
}

/**
 * Auto-sync pasted plain-text lyrics to a separated mono vocal stem using 0 MB RMS VAD.
 *
 * - Strips blank lines and section headers (`[Verse 1]`, `[Chorus]`, `[Nakarat]`, etc.).
 * - Detects active vocal spans with `p5` bleed-floor adaptation and `250 ms` hangover.
 * - Maps lines proportionally by character/word weight across active spans, skipping
 *   silent intros and instrumental interludes cleanly.
 * - Falls back to weighted uniform pacing across `[0.05 * dur, 0.95 * dur]` if the
 *   vocal stem is empty or silent.
 * - Populates word-level sweep timings via `interpolateLineWords()`.
 */
export function autoSyncPlainLyricsToVocals(
  plainText: string,
  vocalMono16k: Float32Array,
  sampleRate: number,
  durationSec: number,
): LyricsTrack {
  const lineTexts = parsePlainLyricLines(plainText);
  if (lineTexts.length === 0) {
    return {
      source: 'user-pasted',
      isSynced: false,
      hasWordSync: false,
      offsetMs: 0,
      lines: [],
      plainLyrics: '',
    };
  }

  const audioDurationSec =
    Number.isFinite(sampleRate) && sampleRate > 0 && vocalMono16k.length > 0
      ? vocalMono16k.length / sampleRate
      : 0;
  const effectiveDuration =
    Number.isFinite(durationSec) && durationSec > 0
      ? durationSec
      : audioDurationSec > 0
        ? audioDurationSec
        : Math.max(10, lineTexts.length * 3);

  const detectedSpans = detectVocalSpans(vocalMono16k, sampleRate, effectiveDuration);
  const totalActiveSec = detectedSpans.reduce((sum, s) => sum + (s.end - s.start), 0);
  const minUsableActive = Math.min(0.4, effectiveDuration * 0.02);

  const spansToUse: readonly VocalSpan[] =
    detectedSpans.length > 0 && totalActiveSec >= minUsableActive
      ? detectedSpans
      : [
          {
            start: roundSec(effectiveDuration * 0.05),
            end: roundSec(Math.max(effectiveDuration * 0.05 + 0.5, effectiveDuration * 0.95)),
          },
        ];

  const syncedLines = distributeLinesAcrossSpans(lineTexts, spansToUse);

  return {
    source: 'user-pasted',
    isSynced: syncedLines.length > 0,
    hasWordSync: syncedLines.some((ln) => ln.words.length > 0),
    offsetMs: 0,
    lines: syncedLines,
    plainLyrics: lineTexts.join('\n'),
  };
}
