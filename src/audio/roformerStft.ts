/**
 * Pure-TypeScript Float32Array STFT, complex-mask multiplication, and iSTFT matching
 * BS-RoFormer ONNX (`bs_roformer_ep317_sdr12.9755_quantized_uint8.onnx` /
 * `ZFTurbo/MSS_ONNX_TensorRT` `BS_roformer_processor`).
 *
 * Exact BS-RoFormer ViperX specs:
 *  - `sampleRate = 44100`, `n_fft = 2048` (radix-2 `2^11`), `hop_length = 441`
 *  - `chunk_size = 352,800` samples (exact `8.0 s @ 44.1 kHz`), `dim_f = 1025`, `dim_t = 801`
 *  - Periodic Hann window, `center = true` reflect padding (`1024` each side -> `801` frames)
 *  - Forward STFT input tensor: `[1, 801, 4100]` (`float32`), layout `b t (f s c)`
 *    where `idx = t * 4100 + (f * 2 + s) * 2 + c` (`s = 0:L, 1:R`; `c = 0:Re, 1:Im`)
 *  - ONNX output complex mask: `[1, 1, 2050, 801, 2]` (or `[1, 2050, 801, 2]`),
 *    where `2050 = (f * 2 + s)`, multiplied complex-wise with `stft_repr` before iSTFT.
 */

export const ROFORMER_SAMPLE_RATE = 44100;
export const ROFORMER_N_FFT = 2048;
export const ROFORMER_HOP_LENGTH = 441;
export const ROFORMER_DIM_F = ROFORMER_N_FFT / 2 + 1; // 1025
export const ROFORMER_DIM_T = 801;
export const ROFORMER_TRIM = ROFORMER_N_FFT / 2; // 1024
export const ROFORMER_CHUNK_SIZE = 352800; // 8.0 s @ 44100 Hz
export const ROFORMER_FEATURES = ROFORMER_DIM_F * 2 * 2; // 4100
export const ROFORMER_MASK_FREQ_STEREO = ROFORMER_DIM_F * 2; // 2050
export const ROFORMER_DEFAULT_OVERLAP = 0.25;

/** Verified MIT-licensed, CORS-enabled HuggingFace URL for BS-RoFormer ViperX ONNX (~165.8 MB). */
export const DEFAULT_ROFORMER_URL: string =
  'https://huggingface.co/xycld/BS-RoFormer-ONNX/resolve/main/bs_roformer_ep317_sdr12.9755_quantized_uint8.onnx';

const PADDED_LEN = ROFORMER_CHUNK_SIZE + 2 * ROFORMER_TRIM; // 354_848
const INPUT_ELEMENTS = ROFORMER_DIM_T * ROFORMER_FEATURES; // 3_284_100
export const ROFORMER_MASK_ELEMENTS = ROFORMER_MASK_FREQ_STEREO * ROFORMER_DIM_T * 2; // 3_284_100

// ---------------------------------------------------------------------------
// Precomputed Tables & Reusable Workspace for Radix-2 N = 2048 FFT
// ---------------------------------------------------------------------------

/** Periodic Hann window (`torch.hann_window(2048, periodic=True)`). */
const HANN_WINDOW_2048 = (() => {
  const w = new Float32Array(ROFORMER_N_FFT);
  const factor = (2 * Math.PI) / ROFORMER_N_FFT;
  for (let n = 0; n < ROFORMER_N_FFT; n++) {
    w[n] = 0.5 * (1 - Math.cos(factor * n));
  }
  return w;
})();

/** Precomputed overlap-add squared-window denominator for 801 frames (length 354,848). */
const ISTFT_WIN_SQ_SUM_2048 = (() => {
  const denom = new Float32Array(PADDED_LEN);
  for (let t = 0; t < ROFORMER_DIM_T; t++) {
    const base = t * ROFORMER_HOP_LENGTH;
    for (let n = 0; n < ROFORMER_N_FFT; n++) {
      const wn = HANN_WINDOW_2048[n] ?? 0;
      denom[base + n] = (denom[base + n] ?? 0) + wn * wn;
    }
  }
  return denom;
})();

/** Bit-reversal permutation for 2048-point (`2^11`) radix-2 FFT. */
const BIT_REV_2048 = (() => {
  const rev = new Uint16Array(ROFORMER_N_FFT);
  for (let i = 0; i < ROFORMER_N_FFT; i++) {
    let x = i;
    let r = 0;
    for (let b = 0; b < 11; b++) {
      r = (r << 1) | (x & 1);
      x >>= 1;
    }
    rev[i] = r;
  }
  return rev;
})();

/** Twiddle factors `exp(-2j * pi * k / 2048)` for `k = 0..1023`. */
const TWIDDLE_2048_RE = new Float32Array(ROFORMER_N_FFT / 2);
const TWIDDLE_2048_IM = new Float32Array(ROFORMER_N_FFT / 2);
for (let k = 0; k < ROFORMER_N_FFT / 2; k++) {
  const angle = (-2 * Math.PI * k) / ROFORMER_N_FFT;
  TWIDDLE_2048_RE[k] = Math.cos(angle);
  TWIDDLE_2048_IM[k] = Math.sin(angle);
}

class RoformerFftScratch {
  readonly re = new Float32Array(ROFORMER_N_FFT);
  readonly im = new Float32Array(ROFORMER_N_FFT);
  readonly srcRe = new Float32Array(ROFORMER_N_FFT);
  readonly srcIm = new Float32Array(ROFORMER_N_FFT);
  readonly padded = new Float32Array(PADDED_LEN);
}

const SHARED_SCRATCH = new RoformerFftScratch();

/** In-place 2048-point radix-2 Cooley-Tukey forward FFT on bit-reversed arrays. */
function fft2048InPlace(re: Float32Array, im: Float32Array): void {
  for (let size = 2; size <= ROFORMER_N_FFT; size <<= 1) {
    const half = size >> 1;
    const step = ROFORMER_N_FFT / size;
    for (let i = 0; i < ROFORMER_N_FFT; i += size) {
      for (let j = 0; j < half; j++) {
        const twIdx = j * step;
        const wr = TWIDDLE_2048_RE[twIdx] ?? 1;
        const wi = TWIDDLE_2048_IM[twIdx] ?? 0;

        const evenIdx = i + j;
        const oddIdx = evenIdx + half;
        const or = re[oddIdx] ?? 0;
        const oi = im[oddIdx] ?? 0;

        const tr = wr * or - wi * oi;
        const ti = wr * oi + wi * or;
        const er = re[evenIdx] ?? 0;
        const ei = im[evenIdx] ?? 0;

        re[evenIdx] = er + tr;
        im[evenIdx] = ei + ti;
        re[oddIdx] = er - tr;
        im[oddIdx] = ei - ti;
      }
    }
  }
}

/** Reflect-pad a `352,800`-sample channel by `1024` on each side (matching PyTorch `mode='reflect'`). */
function reflectPadChannel(src: Float32Array, dst: Float32Array): void {
  const len = ROFORMER_CHUNK_SIZE;
  const copyLen = Math.min(len, src.length);

  dst.fill(0, ROFORMER_TRIM, ROFORMER_TRIM + len);
  dst.set(src.subarray(0, copyLen), ROFORMER_TRIM);

  for (let i = 0; i < ROFORMER_TRIM; i++) {
    dst[i] = dst[ROFORMER_TRIM + (ROFORMER_TRIM - i)] ?? 0;
  }

  const rightBase = ROFORMER_TRIM + len;
  for (let j = 0; j < ROFORMER_TRIM; j++) {
    dst[rightBase + j] = dst[ROFORMER_TRIM + (len - 2 - j)] ?? 0;
  }
}

/**
 * Forward BS-RoFormer STFT (`n_fft = 2048`, `hop = 441`, `center = true`).
 *
 * Accepts a `352,800`-sample stereo chunk at `44100 Hz` and returns a flat `Float32Array`
 * representing tensor `[1, 801, 4100]` with layout `idx = t * 4100 + (f * 2 + s) * 2 + c`
 * (`s = 0:L, 1:R`; `c = 0:Re, 1:Im`).
 */
export function roformerStftForward(left: Float32Array, right: Float32Array): Float32Array {
  const out = new Float32Array(INPUT_ELEMENTS);
  const { re, im, padded } = SHARED_SCRATCH;
  const channels: readonly [Float32Array, Float32Array] = [left, right];

  for (let s = 0; s < 2; s++) {
    const src = channels[s];
    if (!src) continue;
    reflectPadChannel(src, padded);

    for (let t = 0; t < ROFORMER_DIM_T; t++) {
      const frameStart = t * ROFORMER_HOP_LENGTH;
      for (let n = 0; n < ROFORMER_N_FFT; n++) {
        const dstIdx = BIT_REV_2048[n] ?? 0;
        re[dstIdx] = (padded[frameStart + n] ?? 0) * (HANN_WINDOW_2048[n] ?? 0);
        im[dstIdx] = 0;
      }

      fft2048InPlace(re, im);

      const tBase = t * ROFORMER_FEATURES;
      for (let f = 0; f < ROFORMER_DIM_F; f++) {
        const idx = tBase + (f * 2 + s) * 2;
        out[idx] = re[f] ?? 0;
        out[idx + 1] = im[f] ?? 0;
      }
    }
  }

  return out;
}

/**
 * Multiply BS-RoFormer STFT tensor `[1, 801, 4100]` by the ONNX complex mask
 * (`[1, 1, 2050, 801, 2]` or `[1, 2050, 801, 2]`) and run inverse STFT (`center = true`)
 * to recover exact `352,800`-sample stereo vocals.
 */
export function roformerApplyComplexMaskAndIstft(
  stftInput: Float32Array,
  mask: Float32Array,
): { readonly left: Float32Array; readonly right: Float32Array } {
  const { re, im, srcRe, srcIm, padded } = SHARED_SCRATCH;
  const left = new Float32Array(ROFORMER_CHUNK_SIZE);
  const right = new Float32Array(ROFORMER_CHUNK_SIZE);
  const outputs: readonly [Float32Array, Float32Array] = [left, right];
  const invN = 1 / ROFORMER_N_FFT;

  for (let s = 0; s < 2; s++) {
    const outChannel = outputs[s];
    if (!outChannel) continue;
    padded.fill(0);

    for (let t = 0; t < ROFORMER_DIM_T; t++) {
      const tBase = t * ROFORMER_FEATURES;

      // Build conjugate of Hermitian-symmetric 2048-point masked spectrum:
      // Y[k] = conj(Z[k] * M[k]), Y[N-k] = Z[k] * M[k]
      // so forward fft2048(Y) yields `N * realTimeSignal` in `re`.
      for (let f = 0; f < ROFORMER_DIM_F; f++) {
        const fs = f * 2 + s;
        const stftIdx = tBase + fs * 2;
        const maskIdx = (fs * ROFORMER_DIM_T + t) * 2;

        const zr = stftInput[stftIdx] ?? 0;
        const zi = stftInput[stftIdx + 1] ?? 0;
        const mr = mask[maskIdx] ?? 0;
        const mi = mask[maskIdx + 1] ?? 0;

        // Complex product V = Z * M
        const vr = zr * mr - zi * mi;
        const vi = zr * mi + zi * mr;

        if (f === 0 || f === ROFORMER_TRIM) {
          srcRe[f] = vr;
          srcIm[f] = 0;
        } else {
          srcRe[f] = vr;
          srcIm[f] = -vi;
          const mirror = ROFORMER_N_FFT - f;
          srcRe[mirror] = vr;
          srcIm[mirror] = vi;
        }
      }

      // Copy into bit-reversed order for in-place radix-2 FFT
      for (let k = 0; k < ROFORMER_N_FFT; k++) {
        const dstIdx = BIT_REV_2048[k] ?? 0;
        re[dstIdx] = srcRe[k] ?? 0;
        im[dstIdx] = srcIm[k] ?? 0;
      }

      fft2048InPlace(re, im);

      const frameStart = t * ROFORMER_HOP_LENGTH;
      for (let n = 0; n < ROFORMER_N_FFT; n++) {
        const sample = (re[n] ?? 0) * invN * (HANN_WINDOW_2048[n] ?? 0);
        padded[frameStart + n] = (padded[frameStart + n] ?? 0) + sample;
      }
    }

    for (let i = 0; i < ROFORMER_CHUNK_SIZE; i++) {
      const idx = ROFORMER_TRIM + i;
      const denom = ISTFT_WIN_SQ_SUM_2048[idx] ?? 1;
      outChannel[i] = denom > 1e-8 ? (padded[idx] ?? 0) / denom : 0;
    }
  }

  return { left, right };
}

function createSymmetricHann(length: number): Float32Array {
  const win = new Float32Array(length);
  if (length <= 1) {
    win.fill(1);
    return win;
  }
  const factor = (2 * Math.PI) / (length - 1);
  for (let i = 0; i < length; i++) {
    win[i] = 0.5 * (1 - Math.cos(factor * i));
  }
  return win;
}

/**
 * Multi-window overlap-add segmenter for BS-RoFormer (`352,800`-sample = `8.0 s` windows).
 * Standard `8.0 s` rolling chunks fit cleanly in a single ONNX forward pass; longer clips
 * slide with Hann crossfade blending.
 */
export async function runRoformerSegmented(
  left44k: Float32Array,
  right44k: Float32Array,
  runSegment: (
    segLeft: Float32Array,
    segRight: Float32Array,
  ) => Promise<{ readonly left: Float32Array; readonly right: Float32Array }>,
  overlap: number = ROFORMER_DEFAULT_OVERLAP,
): Promise<{ readonly left: Float32Array; readonly right: Float32Array }> {
  const mixLen = Math.min(left44k.length, right44k.length);
  if (mixLen === 0) {
    return { left: new Float32Array(0), right: new Float32Array(0) };
  }

  // Exact single-segment fast path for rolling chunks <= 8.0 s (352,800 samples).
  if (mixLen <= ROFORMER_CHUNK_SIZE) {
    const segL = new Float32Array(ROFORMER_CHUNK_SIZE);
    const segR = new Float32Array(ROFORMER_CHUNK_SIZE);
    segL.set(left44k.subarray(0, mixLen), 0);
    segR.set(right44k.subarray(0, mixLen), 0);
    const out = await runSegment(segL, segR);
    return {
      left: out.left.slice(0, mixLen),
      right: out.right.slice(0, mixLen),
    };
  }

  const paddedTotal = ROFORMER_TRIM + mixLen + ROFORMER_TRIM;
  const mixL = new Float32Array(paddedTotal);
  const mixR = new Float32Array(paddedTotal);
  mixL.set(left44k.subarray(0, mixLen), ROFORMER_TRIM);
  mixR.set(right44k.subarray(0, mixLen), ROFORMER_TRIM);

  const step = Math.max(1, Math.floor((1 - overlap) * ROFORMER_CHUNK_SIZE));
  const resultL = new Float32Array(paddedTotal);
  const resultR = new Float32Array(paddedTotal);
  const divider = new Float32Array(paddedTotal);
  const fullWindow = createSymmetricHann(ROFORMER_CHUNK_SIZE);

  const starts: number[] = [];
  for (let start = 0; start + ROFORMER_CHUNK_SIZE < paddedTotal; start += step) {
    starts.push(start);
  }
  const lastStart = paddedTotal - ROFORMER_CHUNK_SIZE;
  if (starts.length === 0 || starts[starts.length - 1] !== lastStart) {
    starts.push(lastStart);
  }

  for (const start of starts) {
    const segL = mixL.subarray(start, start + ROFORMER_CHUNK_SIZE);
    const segR = mixR.subarray(start, start + ROFORMER_CHUNK_SIZE);
    const out = await runSegment(segL, segR);

    for (let j = 0; j < ROFORMER_CHUNK_SIZE; j++) {
      const w = fullWindow[j] ?? 1;
      const dst = start + j;
      resultL[dst] = (resultL[dst] ?? 0) + (out.left[j] ?? 0) * w;
      resultR[dst] = (resultR[dst] ?? 0) + (out.right[j] ?? 0) * w;
      divider[dst] = (divider[dst] ?? 0) + w;
    }
  }

  const vocL = new Float32Array(mixLen);
  const vocR = new Float32Array(mixLen);
  for (let i = 0; i < mixLen; i++) {
    const idx = ROFORMER_TRIM + i;
    const d = divider[idx] ?? 0;
    if (d > 1e-8) {
      vocL[i] = (resultL[idx] ?? 0) / d;
      vocR[i] = (resultR[idx] ?? 0) / d;
    }
  }

  return { left: vocL, right: vocR };
}
