/**
 * Offline vocal-stem melody & prosody extractor.
 *
 * Runs fast frame-wise pitch, RMS, and onset-flux analysis (20 ms hop via MPM)
 * directly on a 16 kHz mono vocal stem (~80–150 ms for a 30 s clip in pure TS),
 * gates out breaths and reverb tails, quantizes sung phrases into SingStar/UltraStar
 * `NoteBar[]` with continuous vibrato contours, and automatically tags unpitched
 * rhythmic speech/rap regions (`isRap: true`).
 *
 * Also exposes a clean `NeuralPitchBackend` hook so an optional `SwiftF0` ONNX
 * Runtime Web session can feed raw `PitchFrame[]` into the exact same quantization
 * and rap-detection pipeline.
 */

import type { LyricLine, NoteBar, PitchBackendId, PitchFrame } from '../types/karaoke';
import {
  DEFAULT_MAX_SINGING_HZ,
  DEFAULT_MIN_SINGING_HZ,
  detectPitchCandidatesMpm,
  effectiveClarityMinForHz,
  midiToNoteName,
  type MpmPitchCandidate,
} from './mpm';
import { extractMelodyFramesSwiftF0 } from './swiftF0Client';

/** 20 ms hop between offline melody frames (50 Hz frame rate). */
const HOP_SEC = 0.02;

/** 40 ms analysis window (~2.6 full cycles at C2 = 65 Hz). */
const WINDOW_SEC = 0.04;

/** Default voicing clarity threshold for offline vocal stems (captures choruses & expressive vocals cleanly). */
export const DEFAULT_OFFLINE_CLARITY_MIN = 0.55;

/** Internal alias for default offline voicing clarity threshold. */
const OFFLINE_CLARITY_MIN = DEFAULT_OFFLINE_CLARITY_MIN;

/** Absolute acoustic silence floor in dBFS — gates out reverb tails and breath pauses. */
const SILENCE_FLOOR_DBFS = -48;

/**
 * Linear RMS floor (~ -49.1 dBFS) passed to `detectPitchMpm` for offline vocal stems so
 * `SILENCE_FLOOR_DBFS` (-48 dBFS) and `LOCAL_PEAK_DROP_DB` genuinely govern soft phrase tails
 * (leaving live-mic `DEFAULT_MPM_MIN_RMS = 0.008` unchanged).
 */
const OFFLINE_MPM_MIN_RMS = 0.0035;

/** Relative drop below local phrase peak (±1 s window) to reject quiet tail bleed. */
const LOCAL_PEAK_DROP_DB = 28;

/** Minimum duration of a quantized melodic note bar (80 ms = 4 frames). */
const MIN_NOTE_DURATION_SEC = 0.08;

/** Visual gap preserved between adjacent touching note bars (~45 ms). */
const ADJACENT_NOTE_GAP_SEC = 0.045;

/** Minimum energy threshold (dBFS) to consider an unvoiced span as rhythmic speech/rap. */
const RAP_MIN_DBFS = -28;

/** Minimum zero-crossing rate for speech/rap articulation (~480 Hz @ 16 kHz, rejects low drum rumble). */
const RAP_MIN_ZCR = 0.06;

/** Minimum first-difference high-band energy ratio to reject low-frequency percussion/bass rumble. */
const RAP_MIN_HIGH_BAND_RATIO = 0.12;

/** Minimum syllable energy onset (dB) required for a rap/spoken bar to reject flat instrumental pads. */
const RAP_MIN_ONSET_DB = 4.0;

/** Minimum duration for a rap/spoken bar (140 ms). */
const MIN_RAP_DURATION_SEC = 0.14;

/** Default visual pitch (C4 = MIDI 60) used for rap bars if a track has no melodic bars. */
const DEFAULT_RAP_MIDI = 60;

/** Padding (seconds) added around each `activeIntervals` lyric window to retain phrase attacks/tails. */
const ACTIVE_INTERVAL_PAD_SEC = 0.35;

/** Time interval (seconds) where singing is active (structurally compatible with `LyricLine`). */
export interface ActiveTimeInterval {
  readonly start: number;
  readonly end: number;
}

/** Optional plug-in interface for a neural pitch tracker such as SwiftF0 ONNX. */
export interface NeuralPitchBackend {
  readonly name: string;
  extractFrames(
    mono16k: Float32Array,
    sampleRate: number,
    startTimeSec: number,
  ): Promise<PitchFrame[]>;
}

/** Optional configuration flags for offline melody & rap-bar extraction. */
export interface MelodyExtractionOptions {
  /**
   * Offline melody extraction backend for `extractMelodyFromVocalStemAsync`:
   * `'swiftf0'` (neural default, robust to reverb/bleed) or `'mpm'` (classic waveform).
   */
  readonly backend?: PitchBackendId;
  /** Optional custom URL for `swiftf0.onnx` (defaults to same-origin `./models/swiftf0.onnx`). */
  readonly modelUrl?: string;
  /** Optional chunk window size in frames for SwiftF0 inference. */
  readonly windowFrames?: number;
  /**
   * Whether to detect and emit unpitched rhythmic speech/rap bars (`isRap: true`).
   * Defaults to `true`; pass `false` for preview Mid/Side DSP stems where centered
   * drums/instruments remain in the vocal channel.
   */
  readonly includeRapBars?: boolean;
  /**
   * Minimum voicing clarity/confidence threshold in `[0, 1]` required for a frame to be voiced.
   * Defaults to `0.55` (`DEFAULT_OFFLINE_CLARITY_MIN`).
   */
  readonly clarityMin?: number;
  /**
   * Optional active vocal/lyric time intervals (`[start, end]` in seconds).
   * When provided, only frames and bars falling within `[interval.start - 0.35, interval.end + 0.35]`
   * are kept, cleanly suppressing instrumental intro/interlude bleed.
   */
  readonly activeIntervals?: readonly ActiveTimeInterval[];
}

/** Combined offline melody analysis output. */
export interface MelodyExtractionResult {
  readonly frames: PitchFrame[];
  readonly bars: NoteBar[];
  /** Backend that actually produced the frames (`'swiftf0'` or `'mpm'`, including automatic fallback). */
  readonly backendUsed?: PitchBackendId;
}

/** Return `true` when no intervals are specified or `timeSec` lies within any padded interval. */
function isWithinActiveIntervals(
  timeSec: number,
  intervals?: readonly ActiveTimeInterval[],
): boolean {
  if (intervals === undefined) {
    return true;
  }
  for (let i = 0; i < intervals.length; i++) {
    const iv = intervals[i];
    if (iv && timeSec >= iv.start - ACTIVE_INTERVAL_PAD_SEC && timeSec <= iv.end + ACTIVE_INTERVAL_PAD_SEC) {
      return true;
    }
  }
  return false;
}

/** Convert linear RMS amplitude `[0, 1]` to dBFS (clamped at `-100 dBFS`). */
function rmsToDbfs(rms: number): number {
  if (rms <= 1e-5) return -100;
  return 20 * Math.log10(rms);
}

/** Return the median of a non-empty numeric array without mutating the input. */
function median(values: readonly number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  if (sorted.length % 2 === 1) return sorted[mid] ?? 0;
  return ((sorted[mid - 1] ?? 0) + (sorted[mid] ?? 0)) * 0.5;
}

/** Compute sliding-window local peak dBFS (±1.0 s = ±50 frames) for relative silence gating. */
function computeLocalPeakDbfs(rmsDb: readonly number[], halfWindowFrames: number): number[] {
  const n = rmsDb.length;
  const peaks = new Array<number>(n).fill(-100);
  for (let i = 0; i < n; i++) {
    const start = Math.max(0, i - halfWindowFrames);
    const end = Math.min(n - 1, i + halfWindowFrames);
    let best = -100;
    for (let j = start; j <= end; j++) {
      const val = rmsDb[j] ?? -100;
      if (val > best) best = val;
    }
    peaks[i] = best;
  }
  return peaks;
}

/**
 * Suppress isolated single-frame ±12 semitone octave jumps and smooth micro-jitter
 * with a 3-frame median filter on continuous MIDI values.
 */
function smoothOctaveContinuity(frames: readonly PitchFrame[]): PitchFrame[] {
  const n = frames.length;
  const repairedMidi = frames.map((f) => (f.voiced ? f.midi : 0));

  // Pass 1: Repair isolated 1-frame octave glitches where both neighbors agree.
  for (let i = 1; i < n - 1; i++) {
    const curr = repairedMidi[i] ?? 0;
    const prev = repairedMidi[i - 1] ?? 0;
    const next = repairedMidi[i + 1] ?? 0;
    if (curr <= 0 || prev <= 0 || next <= 0) continue;
    if (Math.abs(prev - next) > 2.5) continue;

    const neighborAvg = (prev + next) * 0.5;
    const diff = curr - neighborAvg;
    if (Math.abs(Math.abs(diff) - 12) <= 1.5) {
      repairedMidi[i] = curr - Math.sign(diff) * 12;
    }
  }

  // Pass 2: 3-frame median filter over consecutive voiced frames.
  return frames.map((frame, i) => {
    const curr = repairedMidi[i] ?? 0;
    if (!frame.voiced || curr <= 0) return frame;

    const prev = i > 0 ? (repairedMidi[i - 1] ?? 0) : 0;
    const next = i + 1 < n ? (repairedMidi[i + 1] ?? 0) : 0;
    let smoothed = curr;
    if (prev > 0 && next > 0) {
      smoothed = Math.max(Math.min(prev, curr), Math.min(Math.max(prev, curr), next));
    }

    return {
      ...frame,
      midi: smoothed,
      frequencyHz: smoothed > 0 ? 440 * 2 ** ((smoothed - 69) / 12) : 0,
    };
  });
}

/** Compute zero-crossing rate for a window — high ZCR + high RMS distinguishes speech/rap bursts. */
function computeZeroCrossingRate(samples: Float32Array): number {
  let crossings = 0;
  for (let i = 1; i < samples.length; i++) {
    const prev = samples[i - 1] ?? 0;
    const curr = samples[i] ?? 0;
    if ((prev >= 0 && curr < 0) || (prev < 0 && curr >= 0)) {
      crossings++;
    }
  }
  return samples.length > 1 ? crossings / (samples.length - 1) : 0;
}

/**
 * Compute normalized first-order difference energy (`sum((x[i]-x[i-1])^2) / sum(x[i]^2)`).
 * Acts as a zero-overhead high-pass spectral tilt probe: low-frequency kick/darbuka/bass
 * rumble produces tiny ratios (< 0.05), whereas speech consonants and upper formants are >= 0.12.
 */
function computeHighBandEnergyRatio(samples: Float32Array): number {
  let totalEnergy = 0;
  let diffEnergy = 0;
  for (let i = 0; i < samples.length; i++) {
    const curr = samples[i] ?? 0;
    totalEnergy += curr * curr;
    if (i > 0) {
      const diff = curr - (samples[i - 1] ?? 0);
      diffEnergy += diff * diff;
    }
  }
  return totalEnergy > 1e-10 ? diffEnergy / totalEnergy : 0;
}

interface DraftBar {
  startSec: number;
  endSec: number;
  midi: number;
  isRap: boolean;
  contour?: Array<{ readonly timeSec: number; readonly midi: number }>;
}

/** Compute duration-weighted median MIDI across melodic draft bars so short bleed spikes cannot skew register. */
function durationWeightedMedianMidi(bars: readonly DraftBar[]): number {
  if (bars.length === 0) return DEFAULT_RAP_MIDI;
  const sorted = [...bars].sort((a, b) => a.midi - b.midi);
  let totalDur = 0;
  for (const b of sorted) {
    totalDur += Math.max(0.02, b.endSec - b.startSec);
  }
  const half = totalDur * 0.5;
  let acc = 0;
  for (const b of sorted) {
    acc += Math.max(0.02, b.endSec - b.startSec);
    if (acc >= half) return b.midi;
  }
  return sorted[sorted.length - 1]?.midi ?? DEFAULT_RAP_MIDI;
}

/**
 * Post-quantization vocal-register guard:
 *  1. Estimates core song vocal register from sustained melodic bars (preferring MIDI 46..78).
 *  2. Folds bars displaced by ±12 or ±24 semitones back into the true octave when folding
 *     lands within <= 6 st of neighboring bars / local phrase and <= 12 st of core register
 *     (shifting `bar.contour` by the identical octave offset).
 *  3. Drops isolated extreme harmonic/bass bleed bars (> 16 st outside core register with
 *     no smooth melodic bridge within <= 7 st of an adjacent bar).
 */
function normalizeBarRegisterAndOutliers(drafts: readonly DraftBar[]): DraftBar[] {
  if (drafts.length < 2) {
    return [...drafts];
  }

  const totalDurAll = drafts.reduce((sum, b) => sum + Math.max(0.02, b.endSec - b.startSec), 0);
  const sustainedInVocalBand = drafts.filter(
    (b) => b.endSec - b.startSec >= 0.12 && b.midi >= 46 && b.midi <= 78,
  );
  const bandDur = sustainedInVocalBand.reduce(
    (sum, b) => sum + Math.max(0.02, b.endSec - b.startSec),
    0,
  );
  const coreMedianMidi =
    sustainedInVocalBand.length >= 2 && bandDur >= totalDurAll * 0.4
      ? durationWeightedMedianMidi(sustainedInVocalBand)
      : durationWeightedMedianMidi(drafts);

  // Pass 1: Octave-fold bars displaced ±12 / ±24 st off local phrase & core register.
  const folded: DraftBar[] = drafts.map((b) => ({
    ...b,
    ...(b.contour ? { contour: b.contour.map((pt) => ({ ...pt })) } : {}),
  }));

  const octaveShifts = [-24, -12, 12, 24] as const;
  for (let i = 0; i < folded.length; i++) {
    const bar = folded[i];
    if (!bar) continue;

    const neighborMidis: number[] = [];
    for (let j = Math.max(0, i - 2); j <= Math.min(folded.length - 1, i + 2); j++) {
      if (j === i) continue;
      const nb = folded[j];
      if (!nb) continue;
      const timeGap = nb.startSec > bar.endSec ? nb.startSec - bar.endSec : bar.startSec - nb.endSec;
      if (timeGap <= 3.0 && Math.abs(nb.midi - coreMedianMidi) <= 14) {
        neighborMidis.push(nb.midi);
      }
    }
    const localRefMidi = neighborMidis.length > 0 ? median(neighborMidis) : coreMedianMidi;

    if (Math.abs(bar.midi - coreMedianMidi) > 10 || Math.abs(bar.midi - localRefMidi) > 11) {
      let bestShift = 0;
      let bestDist = Math.abs(bar.midi - localRefMidi);
      for (const shift of octaveShifts) {
        const candidate = bar.midi + shift;
        const dist = Math.abs(candidate - localRefMidi);
        if (dist < bestDist) {
          bestDist = dist;
          bestShift = shift;
        }
      }
      if (
        bestShift !== 0 &&
        bestDist <= 6 &&
        Math.abs(bar.midi + bestShift - coreMedianMidi) <= 12
      ) {
        bar.midi += bestShift;
        if (bar.contour) {
          bar.contour = bar.contour.map((pt) => ({
            timeSec: pt.timeSec,
            midi: pt.midi + bestShift,
          }));
        }
      }
    }
  }

  // Pass 2: Reject isolated extreme harmonic/bass bleed outliers (> 16 st off core register with no bridge).
  return folded.filter((bar, idx) => {
    const distCore = Math.abs(bar.midi - coreMedianMidi);
    if (distCore <= 16) return true;

    const prev = idx > 0 ? folded[idx - 1] : undefined;
    const next = idx + 1 < folded.length ? folded[idx + 1] : undefined;
    const hasBridge = (nb: DraftBar | undefined): boolean => {
      if (!nb) return false;
      const gap = nb.startSec > bar.endSec ? nb.startSec - bar.endSec : bar.startSec - nb.endSec;
      return (
        gap <= 1.5 &&
        Math.abs(nb.midi - bar.midi) <= 7 &&
        Math.abs(nb.midi - coreMedianMidi) < distCore
      );
    };
    return hasBridge(prev) || hasBridge(next);
  });
}

/**
 * Quantize smoothed `PitchFrame[]` into SingStar/UltraStar-style `NoteBar[]`,
 * preserving ~45 ms visual separation gaps between touching notes and optionally
 * tagging unpitched high-energy speech/rap segments (`isRap: true`).
 */
export function quantizeFramesToBars(
  frames: readonly PitchFrame[],
  zcrPerFrame?: readonly number[],
  options?: MelodyExtractionOptions,
  highBandRatioPerFrame?: readonly number[],
): NoteBar[] {
  if (frames.length === 0) return [];

  const includeRapBars = options?.includeRapBars ?? true;
  const activeIntervals = options?.activeIntervals;
  const frameStepSec =
    frames.length >= 2
      ? Math.max(0.005, (frames[1]?.timeSec ?? HOP_SEC) - (frames[0]?.timeSec ?? 0))
      : HOP_SEC;

  const melodicDrafts: DraftBar[] = [];
  let spanIndices: number[] = [];
  let pendingShiftFrames = 0;
  let pendingShiftDir = 0;

  // 5-frame (~100 ms) moving-average MIDI envelope across active voiced frames so wide
  // soprano/TSM vibrato (±1.2 st @ 6–8 Hz) averages near the center pitch without splitting bars,
  // while raw unsmoothed `f.midi` is preserved in `bar.contour` for expressive rendering.
  const smoothedMidis = new Float32Array(frames.length);
  for (let i = 0; i < frames.length; i++) {
    const f = frames[i];
    if (!f || !f.voiced || f.midi <= 0 || !isWithinActiveIntervals(f.timeSec, activeIntervals)) {
      continue;
    }
    let sum = 0;
    let count = 0;
    const lo = Math.max(0, i - 2);
    const hi = Math.min(frames.length - 1, i + 2);
    for (let j = lo; j <= hi; j++) {
      const nb = frames[j];
      if (nb && nb.voiced && nb.midi > 0 && isWithinActiveIntervals(nb.timeSec, activeIntervals)) {
        sum += nb.midi;
        count++;
      }
    }
    smoothedMidis[i] = count > 0 ? sum / count : f.midi;
  }

  const flushMelodicSpan = (): void => {
    if (spanIndices.length === 0) return;
    const first = frames[spanIndices[0] ?? 0];
    const last = frames[spanIndices[spanIndices.length - 1] ?? 0];
    if (!first || !last) {
      spanIndices = [];
      pendingShiftFrames = 0;
      pendingShiftDir = 0;
      return;
    }
    const startSec = Math.max(0, first.timeSec - frameStepSec * 0.5);
    const endSec = last.timeSec + frameStepSec * 0.5;
    if (endSec - startSec >= MIN_NOTE_DURATION_SEC) {
      const midis = spanIndices.map((idx) => frames[idx]?.midi ?? 0).filter((m) => m > 0);
      const quantizedMidi = Math.round(median(midis));
      const contour = spanIndices
        .map((idx) => frames[idx])
        .filter((f): f is PitchFrame => Boolean(f && f.voiced && f.midi > 0 && Math.abs(f.midi - quantizedMidi) <= 4))
        .map((f) => ({ timeSec: f.timeSec, midi: f.midi }));
      melodicDrafts.push({ startSec, endSec, midi: quantizedMidi, isRap: false, contour });
    }
    spanIndices = [];
    pendingShiftFrames = 0;
    pendingShiftDir = 0;
  };

  let unvoicedGapCount = 0;
  // ~110 ms tolerance (5–6 frames at 20 ms hop) bridges brief voiceless consonant clusters
  // (e.g. "h+t", "k", "ç") without merging real inter-phrase breaths (>= 150 ms).
  const maxGapFrames = Math.max(1, Math.round(0.11 / frameStepSec));

  for (let i = 0; i < frames.length; i++) {
    const f = frames[i];
    if (!f) continue;

    if (!f.voiced || f.midi <= 0 || !isWithinActiveIntervals(f.timeSec, activeIntervals)) {
      unvoicedGapCount++;
      if (spanIndices.length > 0 && unvoicedGapCount >= maxGapFrames) {
        flushMelodicSpan();
      }
      continue;
    }

    unvoicedGapCount = 0;
    if (spanIndices.length === 0) {
      spanIndices.push(i);
      continue;
    }

    // Compare the 5-frame vibrato-smoothed pitch against the current span's running median.
    const currentMidis = spanIndices.map((idx) => smoothedMidis[idx] ?? frames[idx]?.midi ?? 0);
    const spanMedian = median(currentMidis);
    const currSmoothed = smoothedMidis[i] ?? f.midi;
    const signedDelta = currSmoothed - spanMedian;
    const pitchDelta = Math.abs(signedDelta);
    const dir = Math.sign(signedDelta);

    if (pitchDelta >= 0.85) {
      if (pendingShiftDir !== 0 && dir !== pendingShiftDir) {
        // Direction flipped across the center pitch (vibrato oscillation) — do not accumulate.
        pendingShiftFrames = 1;
        pendingShiftDir = dir;
        spanIndices.push(i);
        continue;
      }
      pendingShiftFrames++;
      pendingShiftDir = dir;
      // Fast 2-frame (40 ms) split for clear melodic leaps (>= 1.5 st); require 4 consecutive
      // frames (80 ms) for moderate deviations (0.85..1.5 st) so wide vibrato never shatters a bar.
      const requiredFrames = pitchDelta >= 1.5 ? 2 : 4;
      if (pendingShiftFrames >= requiredFrames) {
        const carryCount = Math.min(pendingShiftFrames - 1, Math.max(0, spanIndices.length - 1));
        const carried = carryCount > 0 ? spanIndices.splice(spanIndices.length - carryCount, carryCount) : [];
        flushMelodicSpan();
        for (const idx of carried) {
          spanIndices.push(idx);
        }
        spanIndices.push(i);
      } else {
        spanIndices.push(i);
      }
    } else {
      pendingShiftFrames = 0;
      pendingShiftDir = 0;
      spanIndices.push(i);
    }
  }
  flushMelodicSpan();

  // Fold ±12/±24 st octave-error bars back into the song's vocal register and drop isolated
  // extreme harmonic/bass bleed outliers (> 16 st off register with no smooth melodic bridge).
  const normalizedMelodicDrafts = normalizeBarRegisterAndOutliers(melodicDrafts);
  melodicDrafts.length = 0;
  for (const draft of normalizedMelodicDrafts) {
    melodicDrafts.push(draft);
  }

  // Compute song's median vocal pitch so rap bars sit naturally in the visual center of the lane.
  const songMedianMidi =
    melodicDrafts.length > 0
      ? Math.round(median(melodicDrafts.map((b) => b.midi)))
      : DEFAULT_RAP_MIDI;

  // Detect unvoiced, high-energy rhythmic speech/rap regions outside melodic bars when enabled.
  const rapDrafts: DraftBar[] = [];
  if (includeRapBars) {
    const rmsDb = frames.map((f) => rmsToDbfs(f.rms));
    const localPeakDb = computeLocalPeakDbfs(rmsDb, Math.round(1.0 / frameStepSec));
    let rapStartIdx = -1;
    let rapLastActiveIdx = -1;
    let rapGapCount = 0;
    let rapMaxOnsetDb = 0;

    const isInsideMelodic = (timeSec: number): boolean =>
      melodicDrafts.some((b) => timeSec >= b.startSec - 0.02 && timeSec <= b.endSec + 0.02);

    const flushRapSpan = (): void => {
      if (rapStartIdx < 0 || rapLastActiveIdx < rapStartIdx) {
        rapStartIdx = -1;
        rapLastActiveIdx = -1;
        rapGapCount = 0;
        rapMaxOnsetDb = 0;
        return;
      }
      const first = frames[rapStartIdx];
      const last = frames[rapLastActiveIdx];
      if (first && last) {
        const startSec = Math.max(0, first.timeSec - frameStepSec * 0.5);
        const endSec = last.timeSec + frameStepSec * 0.5;
        // Require genuine speech articulation (duration >= 140 ms + crisp energy onset >= 4 dB).
        if (endSec - startSec >= MIN_RAP_DURATION_SEC && rapMaxOnsetDb >= RAP_MIN_ONSET_DB) {
          rapDrafts.push({
            startSec,
            endSec,
            midi: songMedianMidi,
            isRap: true,
          });
        }
      }
      rapStartIdx = -1;
      rapLastActiveIdx = -1;
      rapGapCount = 0;
      rapMaxOnsetDb = 0;
    };

    const maxRapGapFrames = Math.max(1, Math.round(0.08 / frameStepSec));

    for (let i = 0; i < frames.length; i++) {
      const f = frames[i];
      if (!f) continue;
      const inActive = isWithinActiveIntervals(f.timeSec, activeIntervals);
      const db = rmsDb[i] ?? -100;
      const prevDb = i >= 2 ? (rmsDb[i - 2] ?? -100) : -100;
      const peakDb = localPeakDb[i] ?? -100;
      const zcr = zcrPerFrame ? (zcrPerFrame[i] ?? 0.1) : 0.1;
      const highBandRatio = highBandRatioPerFrame
        ? (highBandRatioPerFrame[i] ?? RAP_MIN_HIGH_BAND_RATIO)
        : RAP_MIN_HIGH_BAND_RATIO;

      // Unvoiced high-energy speech/rap criterion: loud enough (> -28 dBFS), low pitch periodicity,
      // not already claimed by a melodic note, and speech-like upper-band articulation.
      const isRapFrame =
        inActive &&
        !f.voiced &&
        !isInsideMelodic(f.timeSec) &&
        f.confidence < 0.65 &&
        db > RAP_MIN_DBFS &&
        db > peakDb - 20 &&
        zcr >= RAP_MIN_ZCR &&
        highBandRatio >= RAP_MIN_HIGH_BAND_RATIO;

      if (isRapFrame) {
        if (rapStartIdx < 0) rapStartIdx = i;
        rapLastActiveIdx = i;
        rapGapCount = 0;
        const onsetDb = db - prevDb;
        if (onsetDb > rapMaxOnsetDb) rapMaxOnsetDb = onsetDb;
      } else if (rapStartIdx >= 0) {
        if (!inActive || f.voiced || isInsideMelodic(f.timeSec)) {
          flushRapSpan();
        } else {
          rapGapCount++;
          if (rapGapCount > maxRapGapFrames) {
            flushRapSpan();
          }
        }
      }
    }
    if (rapStartIdx >= 0) {
      flushRapSpan();
    }
  }

  // Merge melodic and rap bars chronologically and enforce ~45 ms gap between touching bars.
  const combined = [...melodicDrafts, ...rapDrafts].sort((a, b) => a.startSec - b.startSec);
  const finalBars: NoteBar[] = [];

  for (let i = 0; i < combined.length; i++) {
    const curr = combined[i];
    if (!curr) continue;
    const next = combined[i + 1];

    let endSec = curr.endSec;
    if (next && next.startSec - endSec < ADJACENT_NOTE_GAP_SEC) {
      const trimmedEnd = next.startSec - ADJACENT_NOTE_GAP_SEC;
      // Preserve minimum readable bar length; never shift the next note's onset.
      if (trimmedEnd - curr.startSec >= MIN_NOTE_DURATION_SEC) {
        endSec = trimmedEnd;
      } else if (endSec > next.startSec) {
        endSec = next.startSec;
      }
    }

    finalBars.push({
      id: i,
      startSec: curr.startSec,
      endSec,
      midi: curr.midi,
      noteName: curr.isRap ? 'RAP' : midiToNoteName(curr.midi),
      isRap: curr.isRap,
      ...(curr.contour ? { contour: curr.contour } : {}),
    });
  }

  return finalBars;
}

/**
 * Register-guided Viterbi / DP candidate selector across per-frame NSDF key maxima.
 * Anchors frames with competing harmonic/sub-harmonic peaks to the song's core vocal
 * register and local phrase continuity, eliminating 2–3 octave harmonic/bass cliffs.
 */
function selectRegisterGuidedCandidates(
  validCandidatesPerFrame: readonly (readonly MpmPitchCandidate[])[],
  coreRegisterMidi: number | null,
): Array<MpmPitchCandidate | null> {
  const n = validCandidatesPerFrame.length;
  const chosen = new Array<MpmPitchCandidate | null>(n).fill(null);

  const emissionScore = (c: MpmPitchCandidate): number => {
    let score = 2.2 * c.clarity + (c.isPrimaryMpm ? 0.15 : 0);
    if (coreRegisterMidi !== null) {
      const dist = Math.abs(c.midi - coreRegisterMidi);
      if (dist > 10) {
        score -= 0.08 * (dist - 10);
      }
    }
    return score;
  };

  const transitionCost = (prevMidi: number, currMidi: number): number => {
    const jump = Math.abs(currMidi - prevMidi);
    return jump <= 7 ? -0.02 * jump : -0.14 - 0.12 * (jump - 7);
  };

  // Run Viterbi over contiguous voiced phrase chains (bridging short gaps <= 15 frames = 300 ms).
  const maxChainGapFrames = 15;
  let chainIndices: number[] = [];
  let gapSinceLast = 0;

  const solveChain = (indices: readonly number[]): void => {
    if (indices.length === 0) return;
    const len = indices.length;
    const dpScores: Float64Array[] = [];
    const backPtrs: Int32Array[] = [];

    for (let step = 0; step < len; step++) {
      const frameIdx = indices[step]!;
      const cands = validCandidatesPerFrame[frameIdx]!;
      const scores = new Float64Array(cands.length);
      const ptrs = new Int32Array(cands.length).fill(-1);

      if (step === 0) {
        for (let c = 0; c < cands.length; c++) {
          scores[c] = emissionScore(cands[c]!);
        }
      } else {
        const prevFrameIdx = indices[step - 1]!;
        const prevCands = validCandidatesPerFrame[prevFrameIdx]!;
        const prevScores = dpScores[step - 1]!;
        for (let c = 0; c < cands.length; c++) {
          const emit = emissionScore(cands[c]!);
          let bestVal = -Infinity;
          let bestPrev = 0;
          for (let p = 0; p < prevCands.length; p++) {
            const val = (prevScores[p] ?? -Infinity) + transitionCost(prevCands[p]!.midi, cands[c]!.midi) + emit;
            if (val > bestVal) {
              bestVal = val;
              bestPrev = p;
            }
          }
          scores[c] = bestVal;
          ptrs[c] = bestPrev;
        }
      }

      dpScores.push(scores);
      backPtrs.push(ptrs);
    }

    const lastScores = dpScores[len - 1]!;
    let bestIdx = 0;
    let bestFinal = -Infinity;
    for (let c = 0; c < lastScores.length; c++) {
      if ((lastScores[c] ?? -Infinity) > bestFinal) {
        bestFinal = lastScores[c]!;
        bestIdx = c;
      }
    }

    for (let step = len - 1; step >= 0; step--) {
      const frameIdx = indices[step]!;
      chosen[frameIdx] = validCandidatesPerFrame[frameIdx]![bestIdx] ?? null;
      bestIdx = backPtrs[step]![bestIdx] ?? 0;
    }
  };

  for (let i = 0; i < n; i++) {
    const cands = validCandidatesPerFrame[i];
    if (cands && cands.length > 0) {
      if (chainIndices.length > 0 && gapSinceLast > maxChainGapFrames) {
        solveChain(chainIndices);
        chainIndices = [];
      }
      chainIndices.push(i);
      gapSinceLast = 0;
    } else if (chainIndices.length > 0) {
      gapSinceLast++;
    }
  }
  solveChain(chainIndices);

  return chosen;
}

/**
 * Extract frame-wise vocal pitch + SingStar/UltraStar `NoteBar[]` from a 16 kHz mono vocal stem.
 *
 * Uses multi-candidate MPM with 20 ms hop (~80–150 ms for a 30 s clip), frequency-tiered
 * low-end clarity gating, register-guided Viterbi pitch tracking, acoustic silence gating
 * (`-48 dBFS` absolute and `-28 dB` relative to local phrase peak), octave-continuity smoothing,
 * ~45 ms visual separation gaps, and optional `isRap` tagging (`options.includeRapBars`, default `true`).
 */
export function extractMelodyFromVocalStem(
  mono16k: Float32Array,
  sampleRate: number = 16000,
  startTimeSec: number = 0,
  options?: MelodyExtractionOptions,
): MelodyExtractionResult {
  if (mono16k.length === 0 || sampleRate <= 0) {
    return { frames: [], bars: [] };
  }

  const clarityMin = options?.clarityMin ?? OFFLINE_CLARITY_MIN;
  const activeIntervals = options?.activeIntervals;
  const windowSamples = Math.max(256, Math.round(WINDOW_SEC * sampleRate));
  const hopSamples = Math.max(64, Math.round(HOP_SEC * sampleRate));
  const numFrames =
    mono16k.length < windowSamples
      ? 1
      : Math.floor((mono16k.length - windowSamples) / hopSamples) + 1;

  const frameTimes: number[] = [];
  const rawRms: number[] = [];
  const rawRmsDb: number[] = [];
  const rawMaxClarity: number[] = [];
  const rawCandidatesPerFrame: Array<readonly MpmPitchCandidate[]> = [];
  const zcrPerFrame: number[] = [];
  const highBandRatioPerFrame: number[] = [];
  const sliceBuf = new Float32Array(windowSamples);

  for (let i = 0; i < numFrames; i++) {
    const offset = i * hopSamples;
    const avail = Math.min(windowSamples, mono16k.length - offset);
    sliceBuf.fill(0);
    sliceBuf.set(mono16k.subarray(offset, offset + avail), 0);

    const timeSec = startTimeSec + (offset + windowSamples * 0.5) / sampleRate;
    const res = detectPitchCandidatesMpm(
      sliceBuf,
      sampleRate,
      DEFAULT_MIN_SINGING_HZ,
      DEFAULT_MAX_SINGING_HZ,
      OFFLINE_MPM_MIN_RMS,
      6,
    );
    const db = rmsToDbfs(res.rms);
    frameTimes.push(timeSec);
    rawRms.push(res.rms);
    rawRmsDb.push(db);
    rawMaxClarity.push(res.globalMax);
    rawCandidatesPerFrame.push(res.candidates);
    zcrPerFrame.push(computeZeroCrossingRate(sliceBuf));
    highBandRatioPerFrame.push(computeHighBandEnergyRatio(sliceBuf));
  }

  // Apply local phrase peak silence gating (-28 dB below ±1 s local peak) and
  // frequency-tiered low-end clarity gating (`>= 0.78` below 130 Hz, `>= 0.70` in 130–180 Hz).
  const localPeaks = computeLocalPeakDbfs(rawRmsDb, Math.round(1.0 / HOP_SEC));
  const validCandidatesPerFrame: Array<readonly MpmPitchCandidate[]> = [];
  const highConfRegisterMidis: number[] = [];
  const fallbackRegisterMidis: number[] = [];

  for (let i = 0; i < numFrames; i++) {
    const timeSec = frameTimes[i] ?? 0;
    const db = rawRmsDb[i] ?? -100;
    const peak = localPeaks[i] ?? -100;
    const passesEnergy =
      isWithinActiveIntervals(timeSec, activeIntervals) &&
      db > SILENCE_FLOOR_DBFS &&
      db > peak - LOCAL_PEAK_DROP_DB;

    if (!passesEnergy) {
      validCandidatesPerFrame.push([]);
      continue;
    }

    const cands = (rawCandidatesPerFrame[i] ?? []).filter(
      (c) => c.clarity >= effectiveClarityMinForHz(c.f0Hz, clarityMin),
    );
    validCandidatesPerFrame.push(cands);

    const primary = cands.find((c) => c.isPrimaryMpm) ?? cands[0];
    if (primary && primary.f0Hz >= 120 && primary.f0Hz <= 750) {
      fallbackRegisterMidis.push(primary.midi);
      if (primary.clarity >= 0.78) {
        highConfRegisterMidis.push(primary.midi);
      }
    }
  }

  const coreRegisterMidi =
    highConfRegisterMidis.length >= 5
      ? median(highConfRegisterMidis)
      : fallbackRegisterMidis.length >= 3
        ? median(fallbackRegisterMidis)
        : null;

  const selectedCandidates = selectRegisterGuidedCandidates(
    validCandidatesPerFrame,
    coreRegisterMidi,
  );

  const gatedFrames: PitchFrame[] = selectedCandidates.map((cand, i) => {
    const timeSec = frameTimes[i] ?? 0;
    const rms = rawRms[i] ?? 0;
    if (!cand) {
      return {
        timeSec,
        frequencyHz: 0,
        midi: 0,
        confidence: rawMaxClarity[i] ?? 0,
        rms,
        voiced: false,
      };
    }
    return {
      timeSec,
      frequencyHz: cand.f0Hz,
      midi: cand.midi,
      confidence: cand.clarity,
      rms,
      voiced: true,
    };
  });

  const frames = smoothOctaveContinuity(gatedFrames);
  const bars = quantizeFramesToBars(frames, zcrPerFrame, options, highBandRatioPerFrame);

  return { frames, bars, backendUsed: 'mpm' };
}

/**
 * Apply our full acoustic silence gate (`-48 dBFS` absolute, `-28 dB` relative to ±1 s peak),
 * `clarityMin` voicing gate, `activeIntervals` windowing, octave-continuity smoothing,
 * register/outlier-safe bar quantization, and ZCR/high-band rap-bar tagging to pitch frames
 * produced by an external neural backend (such as SwiftF0).
 */
export function postProcessPitchFramesToBars(
  rawFrames: readonly PitchFrame[],
  mono16k: Float32Array,
  sampleRate: number = 16000,
  startTimeSec: number = 0,
  options?: MelodyExtractionOptions,
  backendUsed?: PitchBackendId,
): MelodyExtractionResult {
  if (rawFrames.length === 0) {
    return {
      frames: [],
      bars: [],
      ...(backendUsed ? { backendUsed } : {}),
    };
  }

  const clarityMin = options?.clarityMin ?? OFFLINE_CLARITY_MIN;
  const activeIntervals = options?.activeIntervals;
  const frameStepSec =
    rawFrames.length >= 2
      ? Math.max(0.005, (rawFrames[1]?.timeSec ?? 0.016) - (rawFrames[0]?.timeSec ?? 0))
      : 0.016;

  const rmsDb = rawFrames.map((f) => rmsToDbfs(f.rms));
  const localPeaks = computeLocalPeakDbfs(rmsDb, Math.max(1, Math.round(1.0 / frameStepSec)));

  // Compute ZCR & high-band ratio per frame from `mono16k` for identical rap-bar detection.
  const windowSamples = Math.max(256, Math.round(WINDOW_SEC * sampleRate));
  const halfWin = Math.floor(windowSamples / 2);
  const sliceBuf = new Float32Array(windowSamples);
  const zcrPerFrame: number[] = new Array<number>(rawFrames.length);
  const highBandRatioPerFrame: number[] = new Array<number>(rawFrames.length);

  for (let i = 0; i < rawFrames.length; i++) {
    const f = rawFrames[i]!;
    const centerSample = Math.round((f.timeSec - startTimeSec) * sampleRate);
    const startSample = Math.max(0, centerSample - halfWin);
    const avail = Math.max(0, Math.min(windowSamples, mono16k.length - startSample));
    sliceBuf.fill(0);
    if (avail > 0) {
      sliceBuf.set(mono16k.subarray(startSample, startSample + avail), 0);
    }
    zcrPerFrame[i] = computeZeroCrossingRate(sliceBuf);
    highBandRatioPerFrame[i] = computeHighBandEnergyRatio(sliceBuf);
  }

  const gatedFrames: PitchFrame[] = rawFrames.map((f, i) => {
    const db = rmsDb[i] ?? -100;
    const peak = localPeaks[i] ?? -100;
    const voiced =
      f.voiced &&
      f.frequencyHz > 0 &&
      f.midi > 0 &&
      f.confidence >= clarityMin &&
      db > SILENCE_FLOOR_DBFS &&
      db > peak - LOCAL_PEAK_DROP_DB &&
      isWithinActiveIntervals(f.timeSec, activeIntervals);

    return voiced ? f : { ...f, voiced: false, frequencyHz: 0, midi: 0 };
  });

  const frames = smoothOctaveContinuity(gatedFrames);
  const bars = quantizeFramesToBars(frames, zcrPerFrame, options, highBandRatioPerFrame);

  return {
    frames,
    bars,
    ...(backendUsed ? { backendUsed } : {}),
  };
}

/**
 * Async offline vocal-stem melody extractor supporting **SwiftF0** (neural default,
 * `'swiftf0'`) and **Classic MPM** (`'mpm'`).
 *
 * When `backend === 'swiftf0'` (default), runs `swiftF0.worker.ts` on lean ONNX Runtime WASM
 * and feeds the resulting 16 ms frames through the exact same silence gating, vibrato-tolerant
 * quantization, register normalization, and rap-bar tagging pipeline. Automatically falls back
 * cleanly to MPM (`backendUsed: 'mpm'`) without throwing if SwiftF0/Worker is unavailable.
 */
export async function extractMelodyFromVocalStemAsync(
  mono16k: Float32Array,
  sampleRate: number = 16000,
  startTimeSec: number = 0,
  options?: MelodyExtractionOptions,
): Promise<MelodyExtractionResult> {
  const requestedBackend: PitchBackendId = options?.backend ?? 'swiftf0';
  if (mono16k.length === 0 || sampleRate <= 0) {
    return { frames: [], bars: [], backendUsed: requestedBackend };
  }

  if (requestedBackend === 'mpm') {
    return extractMelodyFromVocalStem(mono16k, sampleRate, startTimeSec, options);
  }

  const clarityMin = options?.clarityMin ?? OFFLINE_CLARITY_MIN;
  try {
    const rawFrames = await extractMelodyFramesSwiftF0(mono16k, sampleRate, {
      startTimeSec,
      clarityMin,
      ...(options?.modelUrl !== undefined ? { modelUrl: options.modelUrl } : {}),
      ...(options?.windowFrames !== undefined ? { windowFrames: options.windowFrames } : {}),
    });
    return postProcessPitchFramesToBars(
      rawFrames,
      mono16k,
      sampleRate,
      startTimeSec,
      options,
      'swiftf0',
    );
  } catch (err) {
    console.warn('[MikroFun] SwiftF0 unavailable — falling back to MPM:', err);
    return extractMelodyFromVocalStem(mono16k, sampleRate, startTimeSec, options);
  }
}

/**
 * Optional async entry point allowing a neural F0 backend (e.g. SwiftF0 ONNX) to supply
 * raw pitch frames while reusing the identical smoothing, note quantization, and rap-tagging pipeline.
 */
export async function extractMelodyWithBackend(
  mono16k: Float32Array,
  backend: NeuralPitchBackend,
  sampleRate: number = 16000,
  startTimeSec: number = 0,
  options?: MelodyExtractionOptions,
): Promise<MelodyExtractionResult> {
  const rawFrames = await backend.extractFrames(mono16k, sampleRate, startTimeSec);
  return postProcessPitchFramesToBars(rawFrames, mono16k, sampleRate, startTimeSec, options);
}

/** Default boundary padding (seconds) preserved around lyric lines when filtering phantom instrumental bars. */
const DEFAULT_LYRIC_WINDOW_PAD_SEC = 0.65;

/**
 * Filter extracted `NoteBar[]` non-destructively to windows covered by synchronized lyric lines,
 * removing phantom solo-instrument bleed during instrumental intros, interludes, and outros while
 * preserving breathy phrase attacks and trailing melismas within `±padSec` (default `0.65 s`).
 *
 * - Returns `bars` unchanged when `lines` is empty.
 * - Shifts each lyric window by `userOffsetMs / 1000`:
 *   `[line.start + offsetSec - padSec, line.end + offsetSec + padSec]`.
 * - Keeps any bar overlapping any padded lyric window, preserving original IDs and contours.
 */
export function filterBarsToLyricWindows(
  bars: readonly NoteBar[],
  lines: readonly LyricLine[],
  userOffsetMs: number = 0,
  padSec: number = DEFAULT_LYRIC_WINDOW_PAD_SEC,
): readonly NoteBar[] {
  if (lines.length === 0 || bars.length === 0) {
    return bars;
  }

  const offsetSec = Number.isFinite(userOffsetMs) ? userOffsetMs / 1000 : 0;
  const safePad = Number.isFinite(padSec) && padSec >= 0 ? padSec : DEFAULT_LYRIC_WINDOW_PAD_SEC;

  return bars.filter((bar) => {
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      if (!line) continue;
      const winStart = line.start + offsetSec - safePad;
      const winEnd = line.end + offsetSec + safePad;
      if (bar.endSec >= winStart && bar.startSec <= winEnd) {
        return true;
      }
    }
    return false;
  });
}
