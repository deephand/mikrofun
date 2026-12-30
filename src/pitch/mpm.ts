/**
 * McLeod Pitch Method (MPM) and pitch conversion utilities for real-time and offline
 * monophonic singing pitch detection.
 *
 * Reference: P. McLeod & G. Wyvill, "A Smarter Way to Find Pitch" (ICMC 2005).
 */

/** Lowest vocal fundamental tracked (C2 ≈ 65.4 Hz) — rejects mic rumble & handling noise. */
export const DEFAULT_MIN_SINGING_HZ = 65;

/** Highest vocal fundamental tracked (C6 ≈ 1046.5 Hz) — rejects upper harmonics & scream spikes. */
export const DEFAULT_MAX_SINGING_HZ = 1050;

/** Silence gate in linear RMS (~ -42 dBFS) below which frames are marked unvoiced. */
export const DEFAULT_MPM_MIN_RMS = 0.008;

/**
 * Relative peak-picking threshold `k` from McLeod & Wyvill (2005).
 * Choosing the *first* key maximum >= `0.93 * globalMax` prevents sub-octave locking
 * while resisting octave-up jumps on harmonically rich pop vocals.
 */
const MPM_KEY_MAX_CUTOFF = 0.93;

const NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'] as const;

/** Result of a single-frame McLeod Pitch Method evaluation. */
export interface MpmPitchResult {
  /** Detected fundamental frequency in Hz (`0` when unvoiced or silent). */
  readonly f0Hz: number;
  /** Normalized Square Difference Function (NSDF) peak clarity in `[0, 1]`. */
  readonly clarity: number;
  /** DC-removed linear RMS energy in `[0, 1]`. */
  readonly rms: number;
  /** True when frequency, clarity, and RMS all pass vocal gating thresholds. */
  readonly voiced: boolean;
}

/** Convert fundamental frequency in Hz to continuous MIDI note number (A4 = 440 Hz -> 69.0). */
export function hzToMidi(hz: number): number {
  if (!Number.isFinite(hz) || hz <= 0) return 0;
  return 69 + 12 * Math.log2(hz / 440);
}

/** Convert continuous MIDI note number to frequency in Hz (69 -> 440 Hz). */
export function midiToHz(midi: number): number {
  if (!Number.isFinite(midi) || midi <= 0) return 0;
  return 440 * 2 ** ((midi - 69) / 12);
}

/** Format a MIDI note number to scientific pitch notation (e.g. `69 -> "A4"`, `60 -> "C4"`). */
export function midiToNoteName(midi: number): string {
  if (!Number.isFinite(midi) || midi <= 0) return '—';
  const rounded = Math.round(midi);
  const noteIdx = ((rounded % 12) + 12) % 12;
  const octave = Math.floor(rounded / 12) - 1;
  const name = NOTE_NAMES[noteIdx] ?? 'C';
  return `${name}${octave}`;
}

/** Single refined NSDF key-maximum candidate for multi-candidate / Viterbi pitch tracking. */
export interface MpmPitchCandidate {
  readonly f0Hz: number;
  readonly midi: number;
  readonly clarity: number;
  /** True when this peak is the first key maximum clearing `0.93 * globalMax`. */
  readonly isPrimaryMpm: boolean;
}

/** Multi-candidate MPM analysis result for one audio frame. */
export interface MpmCandidatesResult {
  readonly candidates: readonly MpmPitchCandidate[];
  readonly globalMax: number;
  readonly rms: number;
}

/**
 * Frequency-tiered NSDF clarity threshold for human singing.
 * Low chest/bass tones require a stricter periodicity threshold (`0.88` below 200 Hz)
 * to reject room hum, while breathier high head-voice/falsetto tones naturally yield
 * slightly lower NSDF peaks (`0.78` above 500 Hz).
 */
export function clarityThresholdForHz(hz: number): number {
  if (hz <= 200) return 0.88;
  if (hz >= 500) return 0.78;
  const ratio = (hz - 200) / (500 - 200);
  return 0.88 - ratio * 0.1;
}

/**
 * Resolve the effective NSDF clarity minimum for `hz` when an offline `clarityMinOverride`
 * is provided: always enforces a frequency-aware low-end clarity floor below `180 Hz`
 * (`>= 0.78` below `130 Hz`, `>= 0.70` in `130–180 Hz`) so bass/sub-harmonic bleed cannot
 * slip through at a flat `0.55` threshold.
 */
export function effectiveClarityMinForHz(hz: number, clarityMinOverride?: number): number {
  if (clarityMinOverride === undefined) {
    return clarityThresholdForHz(hz);
  }
  if (hz < 130) {
    return Math.max(clarityMinOverride, 0.78);
  }
  if (hz < 180) {
    return Math.max(clarityMinOverride, 0.70);
  }
  return clarityMinOverride;
}

/** Compute DC-removed signal copy and RMS energy so microphone DC bias cannot skew NSDF. */
function removeDcAndMeasureRms(samples: Float32Array): { centered: Float32Array; rms: number } {
  const n = samples.length;
  let mean = 0;
  for (let i = 0; i < n; i++) {
    mean += samples[i] ?? 0;
  }
  mean /= n;

  const centered = new Float32Array(n);
  let sumSq = 0;
  for (let i = 0; i < n; i++) {
    const val = (samples[i] ?? 0) - mean;
    centered[i] = val;
    sumSq += val * val;
  }
  return { centered, rms: Math.sqrt(sumSq / n) };
}

/**
 * Compute Normalized Square Difference Function (NSDF) for lags `[0..maxLag]`.
 * Uses incremental suffix/prefix energy updates for O(N * maxLag) clarity with zero drift.
 */
function computeNsdf(centered: Float32Array, maxLag: number): Float32Array {
  const n = centered.length;
  const nsdf = new Float32Array(maxLag + 1);

  let energySum = 0;
  for (let i = 0; i < n; i++) {
    const v = centered[i] ?? 0;
    energySum += v * v;
  }
  if (energySum <= 1e-12) return nsdf;

  // m(tau) = sum_{j=0}^{n-1-tau} (x[j]^2 + x[j+tau]^2), starting at 2 * energySum for tau = 0.
  let mTau = 2 * energySum;
  nsdf[0] = 1;

  for (let tau = 1; tau <= maxLag; tau++) {
    const dropRight = centered[n - tau] ?? 0;
    const dropLeft = centered[tau - 1] ?? 0;
    mTau -= dropRight * dropRight + dropLeft * dropLeft;
    if (mTau <= 1e-12) {
      nsdf[tau] = 0;
      continue;
    }

    let acf = 0;
    const limit = n - tau;
    for (let j = 0; j < limit; j++) {
      acf += (centered[j] ?? 0) * (centered[j + tau] ?? 0);
    }
    nsdf[tau] = (2 * acf) / mTau;
  }

  return nsdf;
}

/** Parabolic interpolation around a discrete peak `tau` for sub-sample frequency precision. */
function parabolicInterpolate(nsdf: Float32Array, tau: number): { lag: number; value: number } {
  const prev = nsdf[tau - 1] ?? 0;
  const curr = nsdf[tau] ?? 0;
  const next = nsdf[tau + 1] ?? 0;
  const denom = prev - 2 * curr + next;
  if (Math.abs(denom) < 1e-12) {
    return { lag: tau, value: curr };
  }
  const delta = 0.5 * ((prev - next) / denom);
  const clampedDelta = Math.max(-0.5, Math.min(0.5, delta));
  const value = curr - 0.25 * (prev - next) * clampedDelta;
  return { lag: tau + clampedDelta, value: Math.max(0, Math.min(1, value)) };
}

/**
 * Extract multiple refined NSDF key-maximum pitch candidates for one frame so offline
 * melody extraction can resolve competing octave / harmonic / sub-harmonic peaks using
 * song-level vocal register and phrase continuity (Viterbi tracking).
 */
export function detectPitchCandidatesMpm(
  samples: Float32Array,
  sampleRate: number,
  minHz: number = DEFAULT_MIN_SINGING_HZ,
  maxHz: number = DEFAULT_MAX_SINGING_HZ,
  minRmsOverride?: number,
  maxCandidates: number = 6,
): MpmCandidatesResult {
  const n = samples.length;
  if (n < 32 || sampleRate <= 0) {
    return { candidates: [], globalMax: 0, rms: 0 };
  }

  const { centered, rms } = removeDcAndMeasureRms(samples);
  const minRms = minRmsOverride ?? DEFAULT_MPM_MIN_RMS;
  if (rms < minRms) {
    return { candidates: [], globalMax: 0, rms };
  }

  const minLag = Math.max(2, Math.floor(sampleRate / maxHz));
  // Keep 1 extra sample past maxLag so parabolic interpolation always has a valid right neighbor.
  const maxLag = Math.min(Math.floor(n / 2) - 1, Math.ceil(sampleRate / minHz) + 1);
  if (maxLag <= minLag + 1) {
    return { candidates: [], globalMax: 0, rms };
  }

  const nsdf = computeNsdf(centered, maxLag);

  // Skip the initial positive lobe around lag 0 by advancing past the first non-positive crossing.
  let tau = 1;
  while (tau < maxLag && (nsdf[tau] ?? 0) > 0) {
    tau++;
  }

  const keyMaxima: Array<{ tau: number; value: number }> = [];
  let globalMax = 0;

  while (tau < maxLag) {
    while (tau < maxLag && (nsdf[tau] ?? 0) <= 0) {
      tau++;
    }
    let lobeBestTau = -1;
    let lobeBestVal = 0;
    while (tau < maxLag && (nsdf[tau] ?? 0) > 0) {
      const val = nsdf[tau] ?? 0;
      if (val > lobeBestVal) {
        lobeBestVal = val;
        lobeBestTau = tau;
      }
      tau++;
    }
    if (lobeBestTau >= minLag && lobeBestTau < maxLag) {
      keyMaxima.push({ tau: lobeBestTau, value: lobeBestVal });
      if (lobeBestVal > globalMax) globalMax = lobeBestVal;
    }
  }

  if (keyMaxima.length === 0 || globalMax <= 0) {
    return { candidates: [], globalMax: 0, rms };
  }

  const primaryThreshold = MPM_KEY_MAX_CUTOFF * globalMax;
  const primaryPeak = keyMaxima.find((peak) => peak.value >= primaryThreshold) ?? keyMaxima[0];
  const candidateFloor = Math.max(0.4, 0.72 * globalMax);

  const refinedAll: MpmPitchCandidate[] = [];
  for (const peak of keyMaxima) {
    if (peak !== primaryPeak && peak.value < candidateFloor) continue;
    const refined = parabolicInterpolate(nsdf, peak.tau);
    const f0Hz = refined.lag > 0 ? sampleRate / refined.lag : 0;
    if (f0Hz < minHz || f0Hz > maxHz) continue;
    refinedAll.push({
      f0Hz,
      midi: hzToMidi(f0Hz),
      clarity: refined.value,
      isPrimaryMpm: peak === primaryPeak,
    });
  }

  if (refinedAll.length <= maxCandidates) {
    return { candidates: refinedAll, globalMax, rms };
  }

  // Always retain the primary MPM peak plus the highest-clarity remaining candidates.
  const primary = refinedAll.find((c) => c.isPrimaryMpm);
  const others = refinedAll
    .filter((c) => !c.isPrimaryMpm)
    .sort((a, b) => b.clarity - a.clarity)
    .slice(0, primary ? maxCandidates - 1 : maxCandidates);

  return {
    candidates: primary ? [primary, ...others] : others,
    globalMax,
    rms,
  };
}

/**
 * Estimate monophonic singing pitch using the McLeod Pitch Method (MPM).
 *
 * Clamped by default to C2–C6 (`65–1050 Hz`) with frequency-tiered clarity gating
 * (`0.88` below 200 Hz -> `0.78` above 500 Hz, and a low-end clarity floor below 180 Hz
 * even when an offline `clarityMinOverride` is supplied).
 */
export function detectPitchMpm(
  samples: Float32Array,
  sampleRate: number,
  minHz: number = DEFAULT_MIN_SINGING_HZ,
  maxHz: number = DEFAULT_MAX_SINGING_HZ,
  clarityMinOverride?: number,
  minRmsOverride?: number,
): MpmPitchResult {
  const { candidates, rms } = detectPitchCandidatesMpm(
    samples,
    sampleRate,
    minHz,
    maxHz,
    minRmsOverride,
    4,
  );
  const chosen = candidates.find((c) => c.isPrimaryMpm) ?? candidates[0];
  if (!chosen) {
    return { f0Hz: 0, clarity: 0, rms, voiced: false };
  }

  const minClarity = effectiveClarityMinForHz(chosen.f0Hz, clarityMinOverride);
  const voiced = chosen.clarity >= minClarity;

  return {
    f0Hz: voiced ? chosen.f0Hz : 0,
    clarity: chosen.clarity,
    rms,
    voiced,
  };
}

/**
 * Lightweight 3-frame median pitch smoother that suppresses single-frame octave flips
 * without adding sluggish lag to live vocal feedback.
 */
export class MedianPitchSmoother {
  private readonly history: number[] = [];
  private consecutiveUnvoiced = 0;

  /** Push a new detected pitch (Hz or MIDI; `<= 0` for unvoiced) and return the smoothed value. */
  public push(value: number): number {
    if (!Number.isFinite(value) || value <= 0) {
      this.consecutiveUnvoiced++;
      // Clear history after 2 unvoiced frames so silence never bleeds into the next phrase.
      if (this.consecutiveUnvoiced >= 2) {
        this.history.length = 0;
      }
      return 0;
    }

    this.consecutiveUnvoiced = 0;
    this.history.push(value);
    if (this.history.length > 3) {
      this.history.shift();
    }

    if (this.history.length === 1) return this.history[0] ?? 0;
    if (this.history.length === 2) {
      return ((this.history[0] ?? 0) + (this.history[1] ?? 0)) * 0.5;
    }

    const a = this.history[0] ?? 0;
    const b = this.history[1] ?? 0;
    const c = this.history[2] ?? 0;
    // Branchless-style 3-element median (avoids sorting/allocation).
    return Math.max(Math.min(a, b), Math.min(Math.max(a, b), c));
  }

  /** Clear buffered pitch history (call on seek, pause, or mic restart). */
  public reset(): void {
    this.history.length = 0;
    this.consecutiveUnvoiced = 0;
  }
}
