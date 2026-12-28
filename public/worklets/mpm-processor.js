/**
 * Zero-allocation AudioWorkletProcessor implementing the McLeod Pitch Method (MPM)
 * for low-latency live singing pitch detection (~5.3 ms hop at 48 kHz).
 *
 * Uses a 1024-sample ring buffer and 256-sample hop, posting compact pitch objects
 * over `MessagePort` so the app requires NO SharedArrayBuffer / COOP / COEP headers
 * (preserving YouTube IFrame embedding).
 */

const WINDOW_SIZE = 1024;
const HOP_SIZE = 256;
const MIN_SINGING_HZ = 65;   // C2: suppress mic rumble
const MAX_SINGING_HZ = 1050; // C6: suppress upper harmonics / scream spikes
const MIN_RMS = 0.008;       // ~ -42 dBFS silence floor
const KEY_MAX_CUTOFF = 0.93; // McLeod & Wyvill first-key-maximum ratio

/** Frequency-tiered clarity gate matching `src/pitch/mpm.ts`. */
function clarityThresholdForHz(hz) {
  if (hz <= 200) return 0.88;
  if (hz >= 500) return 0.78;
  return 0.88 - ((hz - 200) / 300) * 0.1;
}

class MpmPitchProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._ring = new Float32Array(WINDOW_SIZE);
    this._frame = new Float32Array(WINDOW_SIZE);
    this._nsdf = new Float32Array(WINDOW_SIZE >> 1);
    this._peakTaus = new Int32Array(64);
    this._peakVals = new Float32Array(64);
    this._writeIdx = 0;
    this._filled = 0;
    this._sinceHop = 0;
  }

  /** Run DC-removed NSDF + key-maxima MPM strictly in pre-allocated typed arrays. */
  _detectInPlace() {
    const n = WINDOW_SIZE;
    const ring = this._ring;
    const frame = this._frame;
    const start = this._writeIdx;

    // Linearize ring buffer & measure DC mean in a single pass.
    let mean = 0;
    for (let i = 0; i < n; i++) {
      const sample = ring[(start + i) & (WINDOW_SIZE - 1)];
      frame[i] = sample;
      mean += sample;
    }
    mean /= n;

    let energySum = 0;
    for (let i = 0; i < n; i++) {
      const centered = frame[i] - mean;
      frame[i] = centered;
      energySum += centered * centered;
    }

    const rms = Math.sqrt(energySum / n);
    if (rms < MIN_RMS || energySum <= 1e-12) {
      return { f0Hz: 0, clarity: 0, rms };
    }

    const minLag = Math.max(2, Math.floor(sampleRate / MAX_SINGING_HZ));
    const maxLag = Math.min((n >> 1) - 1, Math.ceil(sampleRate / MIN_SINGING_HZ) + 1);
    if (maxLag <= minLag + 1) {
      return { f0Hz: 0, clarity: 0, rms };
    }

    const nsdf = this._nsdf;
    let mTau = 2 * energySum;
    nsdf[0] = 1;

    for (let tau = 1; tau <= maxLag; tau++) {
      const dropRight = frame[n - tau];
      const dropLeft = frame[tau - 1];
      mTau -= dropRight * dropRight + dropLeft * dropLeft;
      if (mTau <= 1e-12) {
        nsdf[tau] = 0;
        continue;
      }
      let acf = 0;
      const limit = n - tau;
      for (let j = 0; j < limit; j++) {
        acf += frame[j] * frame[j + tau];
      }
      nsdf[tau] = (2 * acf) / mTau;
    }

    // Advance past the initial positive lobe near lag 0.
    let tau = 1;
    while (tau < maxLag && nsdf[tau] > 0) tau++;

    let peakCount = 0;
    let globalMax = 0;
    const peakTaus = this._peakTaus;
    const peakVals = this._peakVals;

    while (tau < maxLag && peakCount < peakTaus.length) {
      while (tau < maxLag && nsdf[tau] <= 0) tau++;
      let bestTau = -1;
      let bestVal = 0;
      while (tau < maxLag && nsdf[tau] > 0) {
        const val = nsdf[tau];
        if (val > bestVal) {
          bestVal = val;
          bestTau = tau;
        }
        tau++;
      }
      if (bestTau >= minLag && bestTau < maxLag) {
        peakTaus[peakCount] = bestTau;
        peakVals[peakCount] = bestVal;
        peakCount++;
        if (bestVal > globalMax) globalMax = bestVal;
      }
    }

    if (peakCount === 0 || globalMax <= 0) {
      return { f0Hz: 0, clarity: 0, rms };
    }

    const cutoff = KEY_MAX_CUTOFF * globalMax;
    let chosenTau = peakTaus[0];
    for (let i = 0; i < peakCount; i++) {
      if (peakVals[i] >= cutoff) {
        chosenTau = peakTaus[i];
        break;
      }
    }

    // Parabolic interpolation around chosenTau.
    const prev = nsdf[chosenTau - 1];
    const curr = nsdf[chosenTau];
    const next = nsdf[chosenTau + 1];
    const denom = prev - 2 * curr + next;
    let lag = chosenTau;
    let clarity = curr;
    if (Math.abs(denom) > 1e-12) {
      let delta = 0.5 * ((prev - next) / denom);
      if (delta > 0.5) delta = 0.5;
      else if (delta < -0.5) delta = -0.5;
      lag = chosenTau + delta;
      clarity = curr - 0.25 * (prev - next) * delta;
      if (clarity < 0) clarity = 0;
      else if (clarity > 1) clarity = 1;
    }

    const f0Hz = lag > 0 ? sampleRate / lag : 0;
    const voiced =
      f0Hz >= MIN_SINGING_HZ &&
      f0Hz <= MAX_SINGING_HZ &&
      clarity >= clarityThresholdForHz(f0Hz);

    return { f0Hz: voiced ? f0Hz : 0, clarity, rms };
  }

  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (!channel || channel.length === 0) return true;

    const ring = this._ring;
    const len = channel.length;
    for (let i = 0; i < len; i++) {
      ring[this._writeIdx] = channel[i];
      this._writeIdx = (this._writeIdx + 1) & (WINDOW_SIZE - 1);
    }

    if (this._filled < WINDOW_SIZE) {
      this._filled += len;
    }
    this._sinceHop += len;

    if (this._filled >= WINDOW_SIZE && this._sinceHop >= HOP_SIZE) {
      this._sinceHop -= HOP_SIZE;
      const res = this._detectInPlace();
      this.port.postMessage({
        f0Hz: res.f0Hz,
        clarity: res.clarity,
        rms: res.rms,
        timestampSec: currentTime,
      });
    }

    return true;
  }
}

registerProcessor('mpm-pitch-processor', MpmPitchProcessor);
