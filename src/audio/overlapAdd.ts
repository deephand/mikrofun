/**
 * COLA-compliant Hann overlap-add stitching and anti-aliased 16 kHz mono downsampling.
 *
 * Why symmetric half-sample-shifted Hann crossfade ramps:
 * For any sample index `j` in `[0, overlapSamples)`, setting:
 *   fadeIn(j)  = 0.5 * (1 - cos(pi * (j + 0.5) / overlapSamples))
 *   fadeOut(j) = 0.5 * (1 + cos(pi * (j + 0.5) / overlapSamples))
 * guarantees `fadeIn(j) + fadeOut(j) === 1.0` to IEEE-754 float precision at every
 * single overlapping sample. Consecutive chunks stitch with zero clicks or amplitude dips.
 */

import type { SeparatedChunk } from '../types/karaoke';

const TARGET_ANALYSIS_SR = 16000;

/**
 * Create a COLA-compliant raised-cosine (Hann) crossfade window of `length` samples.
 *
 * - `[0, overlapSamples)` ramps smoothly from 0 -> 1 (or stays 1.0 when `skipFadeIn` is true).
 * - `[overlapSamples, length - overlapSamples)` stays flat at 1.0.
 * - `[length - overlapSamples, length)` ramps smoothly from 1 -> 0 (or stays 1.0 when `skipFadeOut` is true).
 */
export function createCrossfadeWindow(
  length: number,
  overlapSamples: number,
  skipFadeIn = false,
  skipFadeOut = false
): Float32Array {
  if (length <= 0) {
    return new Float32Array(0);
  }
  const clampedOverlap = Math.max(0, Math.min(overlapSamples, Math.floor(length / 2)));
  const window = new Float32Array(length);
  window.fill(1.0);

  if (clampedOverlap === 0) {
    return window;
  }

  for (let i = 0; i < clampedOverlap; i++) {
    const theta = (Math.PI * (i + 0.5)) / clampedOverlap;
    if (!skipFadeIn) {
      window[i] = 0.5 * (1.0 - Math.cos(theta));
    }
    if (!skipFadeOut) {
      window[length - clampedOverlap + i] = 0.5 * (1.0 + Math.cos(theta));
    }
  }

  return window;
}

/** Stitched stereo buffers returned by `OverlapAddStitcher.sliceRange`. */
export interface StitchedStereoSlice {
  readonly sampleRate: number;
  readonly instrumentalLeft: Float32Array;
  readonly instrumentalRight: Float32Array;
  readonly vocalLeft: Float32Array;
  readonly vocalRight: Float32Array;
}

/**
 * Incrementally stitches overlapping `SeparatedChunk`s into continuous stereo
 * instrumental and vocal timelines using Hann overlap-add crossfading.
 */
export class OverlapAddStitcher {
  private readonly sampleRate: number;
  private readonly overlapSamples: number;
  private capacity: number;
  private totalSamples = 0;
  private chunkCount = 0;

  private instLeft: Float32Array;
  private instRight: Float32Array;
  private vocLeft: Float32Array;
  private vocRight: Float32Array;

  constructor(sampleRate: number, overlapSec: number, initialDurationSec = 60) {
    this.sampleRate = sampleRate;
    this.overlapSamples = Math.max(0, Math.round(overlapSec * sampleRate));
    this.capacity = Math.max(sampleRate, Math.round(initialDurationSec * sampleRate));

    this.instLeft = new Float32Array(this.capacity);
    this.instRight = new Float32Array(this.capacity);
    this.vocLeft = new Float32Array(this.capacity);
    this.vocRight = new Float32Array(this.capacity);
  }

  /** Ensure internal backing arrays can hold at least `requiredLength` samples. */
  private ensureCapacity(requiredLength: number): void {
    if (requiredLength <= this.capacity) {
      return;
    }
    let nextCapacity = this.capacity;
    while (nextCapacity < requiredLength) {
      nextCapacity *= 2;
    }
    this.instLeft = growBuffer(this.instLeft, nextCapacity);
    this.instRight = growBuffer(this.instRight, nextCapacity);
    this.vocLeft = growBuffer(this.vocLeft, nextCapacity);
    this.vocRight = growBuffer(this.vocRight, nextCapacity);
    this.capacity = nextCapacity;
  }

  /**
   * Append a separated chunk at its `startSec` offset using Hann overlap-add.
   * The first chunk skips fade-in so the song opening preserves full attack energy.
   */
  appendChunk(chunk: SeparatedChunk, isLastChunk = false): void {
    const chunkLen = Math.min(
      chunk.instrumentalLeft.length,
      chunk.instrumentalRight.length,
      chunk.vocalLeft.length,
      chunk.vocalRight.length
    );
    if (chunkLen === 0) {
      return;
    }

    const startSample = Math.max(0, Math.round(chunk.startSec * this.sampleRate));
    const endSample = startSample + chunkLen;
    this.ensureCapacity(endSample);

    const isFirstChunk = this.chunkCount === 0 && startSample === 0;
    const win = createCrossfadeWindow(chunkLen, this.overlapSamples, isFirstChunk, isLastChunk);

    for (let i = 0; i < chunkLen; i++) {
      const w = win[i] ?? 1.0;
      const dst = startSample + i;
      this.instLeft[dst] = (this.instLeft[dst] ?? 0) + (chunk.instrumentalLeft[i] ?? 0) * w;
      this.instRight[dst] = (this.instRight[dst] ?? 0) + (chunk.instrumentalRight[i] ?? 0) * w;
      this.vocLeft[dst] = (this.vocLeft[dst] ?? 0) + (chunk.vocalLeft[i] ?? 0) * w;
      this.vocRight[dst] = (this.vocRight[dst] ?? 0) + (chunk.vocalRight[i] ?? 0) * w;
    }

    this.totalSamples = Math.max(this.totalSamples, endSample);
    this.chunkCount += 1;
  }

  /** Total written samples across all appended chunks (including trailing overlap tail). */
  getStitchedLength(): number {
    return this.totalSamples;
  }

  /** Number of samples whose overlap-add window is complete (excludes trailing fade-out). */
  getStableLength(): number {
    return Math.max(0, this.totalSamples - this.overlapSamples);
  }

  getSampleRate(): number {
    return this.sampleRate;
  }

  /** Extract a copied `[startSample, endSample)` slice of both stereo stems. */
  sliceRange(startSample: number, endSample: number): StitchedStereoSlice {
    const clampedStart = Math.max(0, Math.min(startSample, this.totalSamples));
    const clampedEnd = Math.max(clampedStart, Math.min(endSample, this.totalSamples));

    return {
      sampleRate: this.sampleRate,
      instrumentalLeft: this.instLeft.slice(clampedStart, clampedEnd),
      instrumentalRight: this.instRight.slice(clampedStart, clampedEnd),
      vocalLeft: this.vocLeft.slice(clampedStart, clampedEnd),
      vocalRight: this.vocRight.slice(clampedStart, clampedEnd),
    };
  }

  /** Materialize the full stitched instrumental and vocal stems as Web Audio `AudioBuffer`s. */
  toAudioBuffers(ctx: BaseAudioContext): { instrumental: AudioBuffer; vocals: AudioBuffer } {
    const length = Math.max(1, this.totalSamples);
    const instrumental = ctx.createBuffer(2, length, this.sampleRate);
    const vocals = ctx.createBuffer(2, length, this.sampleRate);

    if (this.totalSamples > 0) {
      instrumental.getChannelData(0).set(this.instLeft.subarray(0, this.totalSamples));
      instrumental.getChannelData(1).set(this.instRight.subarray(0, this.totalSamples));
      vocals.getChannelData(0).set(this.vocLeft.subarray(0, this.totalSamples));
      vocals.getChannelData(1).set(this.vocRight.subarray(0, this.totalSamples));
    }

    return { instrumental, vocals };
  }

  reset(): void {
    this.instLeft.fill(0);
    this.instRight.fill(0);
    this.vocLeft.fill(0);
    this.vocRight.fill(0);
    this.totalSamples = 0;
    this.chunkCount = 0;
  }
}

function growBuffer(src: Float32Array, newLength: number): Float32Array {
  const next = new Float32Array(newLength);
  next.set(src);
  return next;
}

/**
 * Downmix stereo PCM to mono and downsample to 16 kHz for SwiftF0 & CTC alignment.
 *
 * Applies a lightweight symmetric triangular anti-aliasing filter matched to the
 * decimation ratio before resampling so frequencies above 8 kHz (Nyquist at 16 kHz)
 * do not fold back into the singing pitch / speech formant band.
 */
export function downsampleStereoTo16kMono(
  left: Float32Array,
  right: Float32Array,
  sourceRate: number
): Float32Array {
  const srcLen = Math.min(left.length, right.length);
  if (srcLen === 0 || sourceRate <= 0) {
    return new Float32Array(0);
  }

  const mono = new Float32Array(srcLen);
  for (let i = 0; i < srcLen; i++) {
    mono[i] = 0.5 * ((left[i] ?? 0) + (right[i] ?? 0));
  }

  if (sourceRate === TARGET_ANALYSIS_SR) {
    return mono;
  }

  const ratio = sourceRate / TARGET_ANALYSIS_SR;
  const outLen = Math.max(1, Math.round(srcLen / ratio));
  const out = new Float32Array(outLen);

  // Use triangular window support equal to the decimation ratio (anti-aliasing when ratio > 1)
  const halfSupport = Math.max(1.0, ratio);

  for (let o = 0; o < outLen; o++) {
    const center = (o + 0.5) * ratio - 0.5;
    const start = Math.max(0, Math.ceil(center - halfSupport));
    const end = Math.min(srcLen - 1, Math.floor(center + halfSupport));

    let weightedSum = 0;
    let weightTotal = 0;
    for (let s = start; s <= end; s++) {
      const dist = Math.abs(s - center) / halfSupport;
      const weight = 1.0 - dist;
      if (weight > 0) {
        weightedSum += (mono[s] ?? 0) * weight;
        weightTotal += weight;
      }
    }
    out[o] = weightTotal > 0 ? weightedSum / weightTotal : 0;
  }

  return out;
}
