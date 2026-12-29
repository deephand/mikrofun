/**
 * Custom WebGPU WGSL Compute Shader STFT / iSTFT engine for `UVR-MDX-NET-Voc_FT.onnx`
 * (`N_FFT = 7680 = 15 * 512`, `HOP = 1024`, `DIM_F = 3072`, `DIM_T = 256`, `CHUNK = 261,120`).
 *
 * Designed for strict WebGPU base limits (including iOS Safari WebGPU):
 *  - `workgroup_size <= 256`
 *  - `workgroup` shared memory `<= 4096 B` (`array<vec2<f32>, 512>`)
 *  - `<= 3` storage buffers per shader stage
 *  - Pure `f32` arithmetic (zero `shader-f16` requirement)
 *  - Zero atomic ops (deterministic gather Overlap-Add)
 *  - Zero per-chunk GPU buffer allocations (all buffers reused and `.destroy()`ed on `dispose()`)
 *
 * Enables zero-copy WebGPU IO Binding with `onnxruntime-web`:
 *  1. Upload 2 MB stereo PCM (`261,120` `vec2<f32>`) -> `encodeForward()` produces reusable `12 MB` `GPUBuffer` `[1, 4, 3072, 256]`.
 *  2. Wrap `specGpuBuf` via `ort.Tensor.fromGpuBuffer` (zero GPU<->CPU copy).
 *  3. Pass ONNX's output `GPUBuffer` straight into `decodeInverseFromGpuBuffer(outGpuBuf, 1.021)` -> read back only `2 MB` stereo PCM.
 */

import {
  MDX_CHUNK_SIZE,
  MDX_DIM_F,
  MDX_DIM_T,
  MDX_HOP_LENGTH,
  MDX_N_FFT,
  MDX_TRIM,
} from './mdxStft';

const TWO_PI = 2 * Math.PI;
const FFT_N1 = 512;
const FFT_N2 = 15;
const SPEC_ELEMENTS = 4 * MDX_DIM_F * MDX_DIM_T; // 3,145,728 floats (12,582,912 bytes)
const PCM_VEC2_BYTES = MDX_CHUNK_SIZE * 2 * 4; // 2,088,960 bytes
const STAGE_VEC2_BYTES = MDX_DIM_T * MDX_N_FFT * 2 * 4; // 15,728,640 bytes
const SPEC_BYTES = SPEC_ELEMENTS * 4; // 12,582,912 bytes
const UNIFORM_BYTES = 16;

// Standard WebGPU GPUBufferUsage & GPUMapMode constants (avoids external @webgpu/types dependency)
const GPU_BUFFER_USAGE_MAP_READ = 0x0001;
const GPU_BUFFER_USAGE_COPY_SRC = 0x0004;
const GPU_BUFFER_USAGE_COPY_DST = 0x0008;
const GPU_BUFFER_USAGE_UNIFORM = 0x0040;
const GPU_BUFFER_USAGE_STORAGE = 0x0080;
const GPU_MAP_MODE_READ = 0x0001;

/** Narrow WebGPU GPUBuffer surface required by `WebGpuMdxStft` (strict TS, zero `@webgpu/types` dep). */
export interface WebGpuBufferLike {
  readonly size?: number;
  mapAsync(mode: number, offset?: number, size?: number): Promise<void>;
  getMappedRange(offset?: number, size?: number): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}

interface WebGpuBindGroupLike {
  readonly label?: string;
}

interface WebGpuComputePipelineLike {
  getBindGroupLayout(index: number): unknown;
}

interface WebGpuComputePassEncoderLike {
  setPipeline(pipeline: WebGpuComputePipelineLike): void;
  setBindGroup(index: number, bindGroup: WebGpuBindGroupLike): void;
  dispatchWorkgroups(x: number, y?: number, z?: number): void;
  end(): void;
}

interface WebGpuCommandEncoderLike {
  beginComputePass(): WebGpuComputePassEncoderLike;
  copyBufferToBuffer(
    source: WebGpuBufferLike,
    sourceOffset: number,
    destination: WebGpuBufferLike,
    destinationOffset: number,
    size: number
  ): void;
  finish(): unknown;
}

interface WebGpuQueueLike {
  writeBuffer(buffer: WebGpuBufferLike, bufferOffset: number, data: ArrayBufferView | ArrayBuffer): void;
  submit(commandBuffers: readonly unknown[]): void;
  onSubmittedWorkDone?(): Promise<void>;
}

/** Narrow WebGPU GPUDevice surface compatible with `ort.env.webgpu.device` and browser WebGPU. */
export interface WebGpuDeviceLike {
  readonly queue: WebGpuQueueLike;
  createShaderModule(descriptor: { readonly code: string; readonly label?: string }): unknown;
  createComputePipeline(descriptor: {
    readonly layout: 'auto';
    readonly compute: { readonly module: unknown; readonly entryPoint: string };
    readonly label?: string;
  }): WebGpuComputePipelineLike;
  createBuffer(descriptor: {
    readonly size: number;
    readonly usage: number;
    readonly label?: string;
  }): WebGpuBufferLike;
  createBindGroup(descriptor: {
    readonly layout: unknown;
    readonly entries: readonly {
      readonly binding: number;
      readonly resource: { readonly buffer: WebGpuBufferLike };
    }[];
  }): WebGpuBindGroupLike;
  createCommandEncoder(): WebGpuCommandEncoderLike;
  pushErrorScope?(filter: 'validation' | 'out-of-memory' | 'internal'): void;
  popErrorScope?(): Promise<{ readonly message?: string } | null>;
}

// ---------------------------------------------------------------------------
// WGSL Shared Math Helpers (Radix-3 x Radix-5 15-pt DFT & 9-bit Bit-Reversal)
// ---------------------------------------------------------------------------

const WGSL_DFT15_HELPER = /* wgsl */ `
const TWO_PI: f32 = 6.283185307179586;
const COS_2PI_5: f32 = 0.30901699437494745;
const SIN_2PI_5: f32 = 0.9510565162951535;
const COS_4PI_5: f32 = -0.8090169943749473;
const SIN_4PI_5: f32 = 0.5877852522924732;
const COS_2PI_3: f32 = -0.5;
const SIN_2PI_3: f32 = 0.8660254037844386;

fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn dft15_forward(x: ptr<function, array<vec2<f32>, 15>>) -> array<vec2<f32>, 15> {
  var mid: array<vec2<f32>, 15>;

  // Three 5-point DFTs (a = 0, 1, 2) + W_15^(a * v) twiddles
  for (var a: u32 = 0u; a < 3u; a = a + 1u) {
    let x0 = (*x)[a];
    let x1 = (*x)[3u + a];
    let x2 = (*x)[6u + a];
    let x3 = (*x)[9u + a];
    let x4 = (*x)[12u + a];

    let s14 = x1 + x4;
    let d14 = x1 - x4;
    let s23 = x2 + x3;
    let d23 = x2 - x3;

    let y0 = x0 + s14 + s23;

    let m1 = x0 + COS_2PI_5 * s14 + COS_4PI_5 * s23;
    let n1 = SIN_2PI_5 * d14 + SIN_4PI_5 * d23;
    let m2 = x0 + COS_4PI_5 * s14 + COS_2PI_5 * s23;
    let n2 = SIN_4PI_5 * d14 - SIN_2PI_5 * d23;

    let y1 = vec2<f32>(m1.x + n1.y, m1.y - n1.x);
    let y4 = vec2<f32>(m1.x - n1.y, m1.y + n1.x);
    let y2 = vec2<f32>(m2.x + n2.y, m2.y - n2.x);
    let y3 = vec2<f32>(m2.x - n2.y, m2.y + n2.x);

    let base = a * 5u;
    mid[base] = y0;
    if (a == 0u) {
      mid[1u] = y1;
      mid[2u] = y2;
      mid[3u] = y3;
      mid[4u] = y4;
    } else {
      let fa = f32(a);
      let ang1 = -TWO_PI * fa / 15.0;
      let ang2 = -TWO_PI * (fa * 2.0) / 15.0;
      let ang3 = -TWO_PI * (fa * 3.0) / 15.0;
      let ang4 = -TWO_PI * (fa * 4.0) / 15.0;
      mid[base + 1u] = cmul(y1, vec2<f32>(cos(ang1), sin(ang1)));
      mid[base + 2u] = cmul(y2, vec2<f32>(cos(ang2), sin(ang2)));
      mid[base + 3u] = cmul(y3, vec2<f32>(cos(ang3), sin(ang3)));
      mid[base + 4u] = cmul(y4, vec2<f32>(cos(ang4), sin(ang4)));
    }
  }

  // Five 3-point DFTs (v = 0..4), output at kp = 5*u + v
  var out: array<vec2<f32>, 15>;
  for (var v: u32 = 0u; v < 5u; v = v + 1u) {
    let z0 = mid[v];
    let z1 = mid[5u + v];
    let z2 = mid[10u + v];

    let s12 = z1 + z2;
    let d12 = z1 - z2;
    let c = z0 + COS_2PI_3 * s12;
    let s = SIN_2PI_3 * d12;

    out[v] = z0 + s12;
    out[5u + v] = vec2<f32>(c.x + s.y, c.y - s.x);
    out[10u + v] = vec2<f32>(c.x - s.y, c.y + s.x);
  }
  return out;
}
`;

// ---------------------------------------------------------------------------
// 6 WGSL Compute Shaders (3 Forward STFT + 3 Inverse iSTFT)
// ---------------------------------------------------------------------------

/** Forward Pass 1: reflect-pad + periodic Hann + 15-pt DFT + W_7680^(k2*n1) twiddle. */
const WGSL_FWD_PASS1 = /* wgsl */ `
${WGSL_DFT15_HELPER}

@group(0) @binding(0) var<storage, read> pcmIn: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> stageOut: array<vec2<f32>>;

fn reflectIndex(pIdx: u32) -> u32 {
  if (pIdx < 3840u) {
    return 3840u - pIdx;
  }
  if (pIdx >= 264960u) {
    return 261118u - (pIdx - 264960u);
  }
  return pIdx - 3840u;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n1 = gid.x;
  let t = gid.y;
  if (n1 >= 512u || t >= 256u) {
    return;
  }

  var x: array<vec2<f32>, 15>;
  let frameBase = t * 1024u;
  for (var n2: u32 = 0u; n2 < 15u; n2 = n2 + 1u) {
    let n = n2 * 512u + n1;
    let srcIdx = reflectIndex(frameBase + n);
    let w = 0.5 * (1.0 - cos(TWO_PI * f32(n) / 7680.0));
    x[n2] = pcmIn[srcIdx] * w;
  }

  let y = dft15_forward(&x);
  let tBase = t * 7680u;
  let fn1 = f32(n1);
  for (var k2: u32 = 0u; k2 < 15u; k2 = k2 + 1u) {
    let ang = -TWO_PI * f32(k2) * fn1 / 7680.0;
    let tw = vec2<f32>(cos(ang), sin(ang));
    stageOut[tBase + k2 * 512u + n1] = cmul(y[k2], tw);
  }
}
`;

/** Forward Pass 2: 512-pt radix-2 FFT in 4096 B workgroup shared memory -> linear bins [0..7679]. */
const WGSL_FWD_PASS2 = /* wgsl */ `
const TWO_PI: f32 = 6.283185307179586;

@group(0) @binding(0) var<storage, read> stageIn: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> fftOut: array<vec2<f32>>;

var<workgroup> smem: array<vec2<f32>, 512>;

fn bitrev9(x: u32) -> u32 {
  return reverseBits(x) >> 23u;
}

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let k2 = wid.x;
  let t = wid.y;
  let tid = lid.x;

  let rowBase = (t * 15u + k2) * 512u;
  let i0 = tid;
  let i1 = tid + 256u;
  smem[bitrev9(i0)] = stageIn[rowBase + i0];
  smem[bitrev9(i1)] = stageIn[rowBase + i1];
  workgroupBarrier();

  for (var s: u32 = 0u; s < 9u; s = s + 1u) {
    let half = 1u << s;
    let size = half << 1u;
    let group = tid >> s;
    let j = tid & (half - 1u);
    let evenIdx = group * size + j;
    let oddIdx = evenIdx + half;

    let ang = -TWO_PI * f32(j) / f32(size);
    let w = vec2<f32>(cos(ang), sin(ang));
    let a = smem[evenIdx];
    let b = smem[oddIdx];
    let bw = vec2<f32>(b.x * w.x - b.y * w.y, b.x * w.y + b.y * w.x);

    smem[evenIdx] = a + bw;
    smem[oddIdx] = a - bw;
    workgroupBarrier();
  }

  let frameBase = t * 7680u;
  fftOut[frameBase + i0 * 15u + k2] = smem[i0];
  fftOut[frameBase + i1 * 15u + k2] = smem[i1];
}
`;

/** Forward Pass 3: stereo Hermitian unpack into [1, 4, 3072, 256] (zeroing low bins 0..2). */
const WGSL_FWD_PASS3 = /* wgsl */ `
@group(0) @binding(0) var<storage, read> fftIn: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> specOut: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let f = gid.x;
  let t = gid.y;
  if (f >= 3072u || t >= 256u) {
    return;
  }

  let planeStride = 786432u; // 3072 * 256
  let ftIdx = f * 256u + t;

  if (f < 3u) {
    specOut[ftIdx] = 0.0;
    specOut[planeStride + ftIdx] = 0.0;
    specOut[2u * planeStride + ftIdx] = 0.0;
    specOut[3u * planeStride + ftIdx] = 0.0;
    return;
  }

  let frameBase = t * 7680u;
  let z = fftIn[frameBase + f];
  let m = fftIn[frameBase + (7680u - f)];

  specOut[ftIdx] = 0.5 * (z.x + m.x);
  specOut[planeStride + ftIdx] = 0.5 * (z.y - m.y);
  specOut[2u * planeStride + ftIdx] = 0.5 * (z.y + m.y);
  specOut[3u * planeStride + ftIdx] = 0.5 * (m.x - z.x);
}
`;

/** Inverse Pass 1: reconstruct conjugated Hermitian packed spectrum Y[k] = conj(L[k] + i*R[k]) + 15-pt DFT + twiddle. */
const WGSL_INV_PASS1 = /* wgsl */ `
${WGSL_DFT15_HELPER}

@group(0) @binding(0) var<storage, read> specIn: array<f32>;
@group(0) @binding(1) var<storage, read_write> stageOut: array<vec2<f32>>;

fn loadPackedSpecConj(k: u32, t: u32) -> vec2<f32> {
  let planeStride = 786432u; // 3072 * 256
  if (k == 0u) {
    let lr0 = specIn[t];
    let rr0 = specIn[2u * planeStride + t];
    return vec2<f32>(lr0, -rr0);
  }
  if (k < 3072u) {
    let ftIdx = k * 256u + t;
    let lr = specIn[ftIdx];
    let li = specIn[planeStride + ftIdx];
    let rr = specIn[2u * planeStride + ftIdx];
    let ri = specIn[3u * planeStride + ftIdx];
    return vec2<f32>(lr - ri, -(li + rr));
  }
  if (k > 4608u) {
    let f = 7680u - k;
    let ftIdx = f * 256u + t;
    let lr = specIn[ftIdx];
    let li = specIn[planeStride + ftIdx];
    let rr = specIn[2u * planeStride + ftIdx];
    let ri = specIn[3u * planeStride + ftIdx];
    return vec2<f32>(lr + ri, li - rr);
  }
  return vec2<f32>(0.0, 0.0);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let k1 = gid.x;
  let t = gid.y;
  if (k1 >= 512u || t >= 256u) {
    return;
  }

  var x: array<vec2<f32>, 15>;
  for (var k2: u32 = 0u; k2 < 15u; k2 = k2 + 1u) {
    let k = k2 * 512u + k1;
    x[k2] = loadPackedSpecConj(k, t);
  }

  let y = dft15_forward(&x);
  let tBase = t * 7680u;
  let fk1 = f32(k1);
  for (var n2: u32 = 0u; n2 < 15u; n2 = n2 + 1u) {
    let ang = -TWO_PI * f32(n2) * fk1 / 7680.0;
    let tw = vec2<f32>(cos(ang), sin(ang));
    stageOut[tBase + n2 * 512u + k1] = cmul(y[n2], tw);
  }
}
`;

/** Inverse Pass 2: 512-pt radix-2 FFT in 4096 B shared memory, scaled by (scale / 7680) * hann[n]. */
const WGSL_INV_PASS2 = /* wgsl */ `
const TWO_PI: f32 = 6.283185307179586;

struct ScaleParams {
  scale: f32,
  _pad0: f32,
  _pad1: f32,
  _pad2: f32,
}

@group(0) @binding(0) var<storage, read> stageIn: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> framesOut: array<vec2<f32>>;
@group(0) @binding(2) var<uniform> params: ScaleParams;

var<workgroup> smem: array<vec2<f32>, 512>;

fn bitrev9(x: u32) -> u32 {
  return reverseBits(x) >> 23u;
}

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let n2 = wid.x;
  let t = wid.y;
  let tid = lid.x;

  let rowBase = (t * 15u + n2) * 512u;
  let i0 = tid;
  let i1 = tid + 256u;
  smem[bitrev9(i0)] = stageIn[rowBase + i0];
  smem[bitrev9(i1)] = stageIn[rowBase + i1];
  workgroupBarrier();

  for (var s: u32 = 0u; s < 9u; s = s + 1u) {
    let half = 1u << s;
    let size = half << 1u;
    let group = tid >> s;
    let j = tid & (half - 1u);
    let evenIdx = group * size + j;
    let oddIdx = evenIdx + half;

    let ang = -TWO_PI * f32(j) / f32(size);
    let w = vec2<f32>(cos(ang), sin(ang));
    let a = smem[evenIdx];
    let b = smem[oddIdx];
    let bw = vec2<f32>(b.x * w.x - b.y * w.y, b.x * w.y + b.y * w.x);

    smem[evenIdx] = a + bw;
    smem[oddIdx] = a - bw;
    workgroupBarrier();
  }

  let frameBase = t * 7680u;
  let invNScale = params.scale / 7680.0;

  let nA = i0 * 15u + n2;
  let wA = 0.5 * (1.0 - cos(TWO_PI * f32(nA) / 7680.0));
  let vA = smem[i0];
  framesOut[frameBase + nA] = vec2<f32>(vA.x * invNScale * wA, -vA.y * invNScale * wA);

  let nB = i1 * 15u + n2;
  let wB = 0.5 * (1.0 - cos(TWO_PI * f32(nB) / 7680.0));
  let vB = smem[i1];
  framesOut[frameBase + nB] = vec2<f32>(vB.x * invNScale * wB, -vB.y * invNScale * wB);
}
`;

/** Inverse Pass 3: deterministic zero-atomic gather Overlap-Add (<= 8 frames/sample, trimming center 3840). */
const WGSL_INV_PASS3 = /* wgsl */ `
const TWO_PI: f32 = 6.283185307179586;

@group(0) @binding(0) var<storage, read> framesIn: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> pcmOut: array<vec2<f32>>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= 261120u) {
    return;
  }

  let p = i + 3840u;
  var tMin: u32 = 0u;
  if (p >= 7680u) {
    tMin = ((p - 7680u) >> 10u) + 1u;
  }
  let tMax = min(255u, p >> 10u);

  var acc = vec2<f32>(0.0, 0.0);
  var winSq: f32 = 0.0;
  for (var t: u32 = tMin; t <= tMax; t = t + 1u) {
    let n = p - (t << 10u);
    let w = 0.5 * (1.0 - cos(TWO_PI * f32(n) / 7680.0));
    acc = acc + framesIn[t * 7680u + n];
    winSq = winSq + w * w;
  }

  if (winSq > 1e-8) {
    pcmOut[i] = acc / winSq;
  } else {
    pcmOut[i] = vec2<f32>(0.0, 0.0);
  }
}
`;

/** Exported WGSL compute shader sources for compilation checks and diagnostics. */
export const WEBGPU_MDX_STFT_SHADERS = {
  fwdPass1: WGSL_FWD_PASS1,
  fwdPass2: WGSL_FWD_PASS2,
  fwdPass3: WGSL_FWD_PASS3,
  invPass1: WGSL_INV_PASS1,
  invPass2: WGSL_INV_PASS2,
  invPass3: WGSL_INV_PASS3,
} as const;

/** Stateful WebGPU MDX STFT/iSTFT engine holding precompiled pipelines and reusable GPU buffers. */
export interface WebGpuMdxStftEngine {
  /** Upload stereo `261,120`-sample PCM and run 3-pass forward STFT into reusable `GPUBuffer` `[1, 4, 3072, 256]`. */
  encodeForward(left: Float32Array, right: Float32Array): WebGpuBufferLike;
  /** Run 3-pass inverse iSTFT directly from a `[1, 4, 3072, 256]` `GPUBuffer` and read back `2 MB` stereo PCM. */
  decodeInverseFromGpuBuffer(
    specGpuBuf: WebGpuBufferLike,
    scale?: number
  ): Promise<{ readonly left: Float32Array; readonly right: Float32Array }>;
  /** Upload a CPU `[1, 4, 3072, 256]` spectrogram and run GPU 3-pass inverse iSTFT. */
  decodeInverseFromCpu(
    spec: Float32Array,
    scale?: number
  ): Promise<{ readonly left: Float32Array; readonly right: Float32Array }>;
  /** Destroy all reusable GPU buffers cleanly to prevent VRAM leaks. */
  dispose(): void;
}

/**
 * Compile all 6 MDX STFT/iSTFT WGSL pipelines and allocate reusable GPU buffers on `device`.
 *
 * Wraps initialization in `device.pushErrorScope('validation')` / `popErrorScope()` so any
 * shader or driver validation failure returns `null` cleanly without breaking audio separation.
 */
export async function createWebGpuMdxStft(
  device: WebGpuDeviceLike
): Promise<WebGpuMdxStftEngine | null> {
  const hasErrorScope =
    typeof device.pushErrorScope === 'function' && typeof device.popErrorScope === 'function';
  if (hasErrorScope) {
    device.pushErrorScope!('validation');
  }

  const createdBuffers: WebGpuBufferLike[] = [];
  const destroyAll = (): void => {
    for (const buf of createdBuffers) {
      try {
        buf.destroy();
      } catch {
        // Ignore teardown errors if the GPU device was already lost.
      }
    }
    createdBuffers.length = 0;
  };

  try {
    const compile = (label: string, code: string): WebGpuComputePipelineLike => {
      const mod = device.createShaderModule({ label, code });
      return device.createComputePipeline({
        label,
        layout: 'auto',
        compute: { module: mod, entryPoint: 'main' },
      });
    };

    const fwdPass1 = compile('mdx-stft-fwd-pass1', WGSL_FWD_PASS1);
    const fwdPass2 = compile('mdx-stft-fwd-pass2', WGSL_FWD_PASS2);
    const fwdPass3 = compile('mdx-stft-fwd-pass3', WGSL_FWD_PASS3);
    const invPass1 = compile('mdx-stft-inv-pass1', WGSL_INV_PASS1);
    const invPass2 = compile('mdx-stft-inv-pass2', WGSL_INV_PASS2);
    const invPass3 = compile('mdx-stft-inv-pass3', WGSL_INV_PASS3);

    const makeBuf = (label: string, size: number, usage: number): WebGpuBufferLike => {
      const buf = device.createBuffer({ label, size, usage });
      createdBuffers.push(buf);
      return buf;
    };

    const pcmBuf = makeBuf(
      'mdx-pcm-io',
      PCM_VEC2_BYTES,
      GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_SRC | GPU_BUFFER_USAGE_COPY_DST
    );
    const stageBuf = makeBuf('mdx-stage', STAGE_VEC2_BYTES, GPU_BUFFER_USAGE_STORAGE);
    const fftBuf = makeBuf('mdx-fft-frames', STAGE_VEC2_BYTES, GPU_BUFFER_USAGE_STORAGE);
    const specBuf = makeBuf(
      'mdx-spec-io',
      SPEC_BYTES,
      GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_SRC | GPU_BUFFER_USAGE_COPY_DST
    );
    const readbackBuf = makeBuf(
      'mdx-pcm-readback',
      PCM_VEC2_BYTES,
      GPU_BUFFER_USAGE_MAP_READ | GPU_BUFFER_USAGE_COPY_DST
    );
    const scaleUniformBuf = makeBuf(
      'mdx-scale-uniform',
      UNIFORM_BYTES,
      GPU_BUFFER_USAGE_UNIFORM | GPU_BUFFER_USAGE_COPY_DST
    );

    const fwdBg1 = device.createBindGroup({
      layout: fwdPass1.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: pcmBuf } },
        { binding: 1, resource: { buffer: stageBuf } },
      ],
    });
    const fwdBg2 = device.createBindGroup({
      layout: fwdPass2.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: stageBuf } },
        { binding: 1, resource: { buffer: fftBuf } },
      ],
    });
    const fwdBg3 = device.createBindGroup({
      layout: fwdPass3.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: fftBuf } },
        { binding: 1, resource: { buffer: specBuf } },
      ],
    });
    const invBg2 = device.createBindGroup({
      layout: invPass2.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: stageBuf } },
        { binding: 1, resource: { buffer: fftBuf } },
        { binding: 2, resource: { buffer: scaleUniformBuf } },
      ],
    });
    const invBg3 = device.createBindGroup({
      layout: invPass3.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: fftBuf } },
        { binding: 1, resource: { buffer: pcmBuf } },
      ],
    });
    const invPass1Layout = invPass1.getBindGroupLayout(0);

    if (hasErrorScope) {
      const validationErr = await device.popErrorScope!();
      if (validationErr) {
        console.warn('[MikroFun] WebGPU MDX STFT validation error — falling back to CPU STFT:', validationErr.message);
        destroyAll();
        return null;
      }
    }

    // Reusable CPU staging array for packing stereo PCM -> interleaved vec2<f32>
    const interleavedPcm = new Float32Array(MDX_CHUNK_SIZE * 2);
    const scaleData = new Float32Array(4);
    let disposed = false;

    const encodeForward = (left: Float32Array, right: Float32Array): WebGpuBufferLike => {
      if (disposed) {
        throw new Error('WebGpuMdxStftEngine has been disposed.');
      }
      interleavedPcm.fill(0);
      const copyLen = Math.min(MDX_CHUNK_SIZE, left.length, right.length);
      for (let i = 0; i < copyLen; i++) {
        interleavedPcm[i * 2] = left[i]!;
        interleavedPcm[i * 2 + 1] = right[i]!;
      }
      device.queue.writeBuffer(pcmBuf, 0, interleavedPcm);

      const encoder = device.createCommandEncoder();

      const p1 = encoder.beginComputePass();
      p1.setPipeline(fwdPass1);
      p1.setBindGroup(0, fwdBg1);
      p1.dispatchWorkgroups(2, MDX_DIM_T, 1);
      p1.end();

      const p2 = encoder.beginComputePass();
      p2.setPipeline(fwdPass2);
      p2.setBindGroup(0, fwdBg2);
      p2.dispatchWorkgroups(FFT_N2, MDX_DIM_T, 1);
      p2.end();

      const p3 = encoder.beginComputePass();
      p3.setPipeline(fwdPass3);
      p3.setBindGroup(0, fwdBg3);
      p3.dispatchWorkgroups(MDX_DIM_F / 256, MDX_DIM_T, 1);
      p3.end();

      device.queue.submit([encoder.finish()]);
      return specBuf;
    };

    const decodeInverseFromGpuBuffer = async (
      specGpuBuf: WebGpuBufferLike,
      scale: number = 1.0
    ): Promise<{ readonly left: Float32Array; readonly right: Float32Array }> => {
      if (disposed) {
        throw new Error('WebGpuMdxStftEngine has been disposed.');
      }
      scaleData[0] = scale;
      device.queue.writeBuffer(scaleUniformBuf, 0, scaleData);

      const invBg1 = device.createBindGroup({
        layout: invPass1Layout,
        entries: [
          { binding: 0, resource: { buffer: specGpuBuf } },
          { binding: 1, resource: { buffer: stageBuf } },
        ],
      });

      const encoder = device.createCommandEncoder();

      const p1 = encoder.beginComputePass();
      p1.setPipeline(invPass1);
      p1.setBindGroup(0, invBg1);
      p1.dispatchWorkgroups(2, MDX_DIM_T, 1);
      p1.end();

      const p2 = encoder.beginComputePass();
      p2.setPipeline(invPass2);
      p2.setBindGroup(0, invBg2);
      p2.dispatchWorkgroups(FFT_N2, MDX_DIM_T, 1);
      p2.end();

      const p3 = encoder.beginComputePass();
      p3.setPipeline(invPass3);
      p3.setBindGroup(0, invBg3);
      p3.dispatchWorkgroups(Math.ceil(MDX_CHUNK_SIZE / 256), 1, 1);
      p3.end();

      encoder.copyBufferToBuffer(pcmBuf, 0, readbackBuf, 0, PCM_VEC2_BYTES);
      device.queue.submit([encoder.finish()]);

      await readbackBuf.mapAsync(GPU_MAP_MODE_READ, 0, PCM_VEC2_BYTES);
      try {
        const mapped = new Float32Array(readbackBuf.getMappedRange(0, PCM_VEC2_BYTES));
        const left = new Float32Array(MDX_CHUNK_SIZE);
        const right = new Float32Array(MDX_CHUNK_SIZE);
        for (let i = 0; i < MDX_CHUNK_SIZE; i++) {
          left[i] = mapped[i * 2] ?? 0;
          right[i] = mapped[i * 2 + 1] ?? 0;
        }
        return { left, right };
      } finally {
        readbackBuf.unmap();
      }
    };

    const decodeInverseFromCpu = async (
      spec: Float32Array,
      scale: number = 1.0
    ): Promise<{ readonly left: Float32Array; readonly right: Float32Array }> => {
      device.queue.writeBuffer(specBuf, 0, spec);
      return decodeInverseFromGpuBuffer(specBuf, scale);
    };

    const dispose = (): void => {
      if (disposed) {
        return;
      }
      disposed = true;
      destroyAll();
    };

    return {
      encodeForward,
      decodeInverseFromGpuBuffer,
      decodeInverseFromCpu,
      dispose,
    };
  } catch (err) {
    if (hasErrorScope) {
      await device.popErrorScope!().catch(() => null);
    }
    console.warn('[MikroFun] WebGPU MDX STFT init failed — falling back to CPU STFT:', err);
    destroyAll();
    return null;
  }
}

// ---------------------------------------------------------------------------
// Pure-TS Exact Reference of the 15 x 512 WGSL Factorization + Gather OLA
// (Verifies mathematical bit-parity < 1e-5 in Node Vitest without a GPU!)
// ---------------------------------------------------------------------------

const COS_2PI_5 = Math.cos((2 * Math.PI) / 5);
const SIN_2PI_5 = Math.sin((2 * Math.PI) / 5);
const COS_4PI_5 = Math.cos((4 * Math.PI) / 5);
const SIN_4PI_5 = Math.sin((4 * Math.PI) / 5);
const COS_2PI_3 = -0.5;
const SIN_2PI_3 = Math.sqrt(3) / 2;

function bitrev9Ref(x: number): number {
  let r = 0;
  let v = x;
  for (let b = 0; b < 9; b++) {
    r = (r << 1) | (v & 1);
    v >>= 1;
  }
  return r;
}

function dft15Ref(inRe: Float32Array, inIm: Float32Array, outRe: Float32Array, outIm: Float32Array): void {
  const midRe = new Float32Array(15);
  const midIm = new Float32Array(15);
  for (let a = 0; a < 3; a++) {
    const x0r = inRe[a]!;
    const x0i = inIm[a]!;
    const x1r = inRe[3 + a]!;
    const x1i = inIm[3 + a]!;
    const x2r = inRe[6 + a]!;
    const x2i = inIm[6 + a]!;
    const x3r = inRe[9 + a]!;
    const x3i = inIm[9 + a]!;
    const x4r = inRe[12 + a]!;
    const x4i = inIm[12 + a]!;

    const s14r = x1r + x4r;
    const s14i = x1i + x4i;
    const d14r = x1r - x4r;
    const d14i = x1i - x4i;
    const s23r = x2r + x3r;
    const s23i = x2i + x3i;
    const d23r = x2r - x3r;
    const d23i = x2i - x3i;

    const y0r = x0r + s14r + s23r;
    const y0i = x0i + s14i + s23i;
    const m1r = x0r + COS_2PI_5 * s14r + COS_4PI_5 * s23r;
    const m1i = x0i + COS_2PI_5 * s14i + COS_4PI_5 * s23i;
    const n1r = SIN_2PI_5 * d14r + SIN_4PI_5 * d23r;
    const n1i = SIN_2PI_5 * d14i + SIN_4PI_5 * d23i;
    const m2r = x0r + COS_4PI_5 * s14r + COS_2PI_5 * s23r;
    const m2i = x0i + COS_4PI_5 * s14i + COS_2PI_5 * s23i;
    const n2r = SIN_4PI_5 * d14r - SIN_2PI_5 * d23r;
    const n2i = SIN_4PI_5 * d14i - SIN_2PI_5 * d23i;

    const ys: readonly [number, number][] = [
      [y0r, y0i],
      [m1r + n1i, m1i - n1r],
      [m2r + n2i, m2i - n2r],
      [m2r - n2i, m2i + n2r],
      [m1r - n1i, m1i + n1r],
    ];
    const base = a * 5;
    for (let v = 0; v < 5; v++) {
      const [yr, yi] = ys[v]!;
      if (a === 0 || v === 0) {
        midRe[base + v] = yr;
        midIm[base + v] = yi;
      } else {
        const ang = (-TWO_PI * a * v) / 15;
        const wr = Math.cos(ang);
        const wi = Math.sin(ang);
        midRe[base + v] = yr * wr - yi * wi;
        midIm[base + v] = yr * wi + yi * wr;
      }
    }
  }
  for (let v = 0; v < 5; v++) {
    const z0r = midRe[v]!;
    const z0i = midIm[v]!;
    const z1r = midRe[5 + v]!;
    const z1i = midIm[5 + v]!;
    const z2r = midRe[10 + v]!;
    const z2i = midIm[10 + v]!;
    const s12r = z1r + z2r;
    const s12i = z1i + z2i;
    const d12r = z1r - z2r;
    const d12i = z1i - z2i;
    const cr = z0r + COS_2PI_3 * s12r;
    const ci = z0i + COS_2PI_3 * s12i;
    const sr = SIN_2PI_3 * d12r;
    const si = SIN_2PI_3 * d12i;
    outRe[v] = z0r + s12r;
    outIm[v] = z0i + s12i;
    outRe[5 + v] = cr + si;
    outIm[5 + v] = ci - sr;
    outRe[10 + v] = cr - si;
    outIm[10 + v] = ci + sr;
  }
}

function fft512Ref(re: Float32Array, im: Float32Array): void {
  for (let s = 0; s < 9; s++) {
    const half = 1 << s;
    const size = half << 1;
    for (let group = 0; group < FFT_N1; group += size) {
      for (let j = 0; j < half; j++) {
        const ang = (-TWO_PI * j) / size;
        const wr = Math.cos(ang);
        const wi = Math.sin(ang);
        const evenIdx = group + j;
        const oddIdx = evenIdx + half;
        const er = re[evenIdx]!;
        const ei = im[evenIdx]!;
        const or = re[oddIdx]!;
        const oi = im[oddIdx]!;
        const tr = or * wr - oi * wi;
        const ti = or * wi + oi * wr;
        re[evenIdx] = er + tr;
        im[evenIdx] = ei + ti;
        re[oddIdx] = er - tr;
        im[oddIdx] = ei - ti;
      }
    }
  }
}

function reflectIndexRef(pIdx: number): number {
  if (pIdx < MDX_TRIM) {
    return MDX_TRIM - pIdx;
  }
  if (pIdx >= MDX_TRIM + MDX_CHUNK_SIZE) {
    return MDX_CHUNK_SIZE - 2 - (pIdx - (MDX_TRIM + MDX_CHUNK_SIZE));
  }
  return pIdx - MDX_TRIM;
}

/**
 * Pure-TS reference execution of the exact 3-pass `15 x 512` WGSL forward STFT algorithm
 * (for deterministic parity verification in Vitest against `mdxStftForward`).
 */
export function mdxStftForward15x512Ref(
  left: Float32Array,
  right: Float32Array,
  frameCount: number = MDX_DIM_T
): Float32Array {
  const spec = new Float32Array(SPEC_ELEMENTS);
  const planeStride = MDX_DIM_F * MDX_DIM_T;
  const stageRe = new Float32Array(MDX_N_FFT);
  const stageIm = new Float32Array(MDX_N_FFT);
  const fftRe = new Float32Array(MDX_N_FFT);
  const fftIm = new Float32Array(MDX_N_FFT);
  const xRe = new Float32Array(FFT_N2);
  const xIm = new Float32Array(FFT_N2);
  const yRe = new Float32Array(FFT_N2);
  const yIm = new Float32Array(FFT_N2);
  const smemRe = new Float32Array(FFT_N1);
  const smemIm = new Float32Array(FFT_N1);

  for (let t = 0; t < frameCount; t++) {
    const frameBase = t * MDX_HOP_LENGTH;
    // Pass 1: 15-pt DFT + twiddle
    for (let n1 = 0; n1 < FFT_N1; n1++) {
      for (let n2 = 0; n2 < FFT_N2; n2++) {
        const n = n2 * FFT_N1 + n1;
        const srcIdx = reflectIndexRef(frameBase + n);
        const w = 0.5 * (1 - Math.cos((TWO_PI * n) / MDX_N_FFT));
        xRe[n2] = (left[srcIdx] ?? 0) * w;
        xIm[n2] = (right[srcIdx] ?? 0) * w;
      }
      dft15Ref(xRe, xIm, yRe, yIm);
      for (let k2 = 0; k2 < FFT_N2; k2++) {
        const ang = (-TWO_PI * k2 * n1) / MDX_N_FFT;
        const wr = Math.cos(ang);
        const wi = Math.sin(ang);
        const yr = yRe[k2]!;
        const yi = yIm[k2]!;
        stageRe[k2 * FFT_N1 + n1] = yr * wr - yi * wi;
        stageIm[k2 * FFT_N1 + n1] = yr * wi + yi * wr;
      }
    }
    // Pass 2: 512-pt FFT
    for (let k2 = 0; k2 < FFT_N2; k2++) {
      const rowBase = k2 * FFT_N1;
      for (let i = 0; i < FFT_N1; i++) {
        const br = bitrev9Ref(i);
        smemRe[br] = stageRe[rowBase + i]!;
        smemIm[br] = stageIm[rowBase + i]!;
      }
      fft512Ref(smemRe, smemIm);
      for (let k1 = 0; k1 < FFT_N1; k1++) {
        const k = k1 * FFT_N2 + k2;
        fftRe[k] = smemRe[k1]!;
        fftIm[k] = smemIm[k1]!;
      }
    }
    // Pass 3: stereo Hermitian unpack (bins 0..2 zeroed)
    for (let f = 3; f < MDX_DIM_F; f++) {
      const m = MDX_N_FFT - f;
      const zr = fftRe[f]!;
      const zi = fftIm[f]!;
      const mr = fftRe[m]!;
      const mi = fftIm[m]!;
      const ftIdx = f * MDX_DIM_T + t;
      spec[ftIdx] = 0.5 * (zr + mr);
      spec[planeStride + ftIdx] = 0.5 * (zi - mi);
      spec[2 * planeStride + ftIdx] = 0.5 * (zi + mi);
      spec[3 * planeStride + ftIdx] = 0.5 * (mr - zr);
    }
  }
  return spec;
}

/**
 * Pure-TS reference execution of the exact 3-pass `15 x 512` WGSL inverse iSTFT + gather OLA
 * (for deterministic parity verification in Vitest against `mdxStftInverse`).
 */
export function mdxStftInverse15x512Ref(
  spec: Float32Array,
  scale: number = 1.0
): { readonly left: Float32Array; readonly right: Float32Array } {
  const planeStride = MDX_DIM_F * MDX_DIM_T;
  const framesL = new Float32Array(MDX_DIM_T * MDX_N_FFT);
  const framesR = new Float32Array(MDX_DIM_T * MDX_N_FFT);
  const stageRe = new Float32Array(MDX_N_FFT);
  const stageIm = new Float32Array(MDX_N_FFT);
  const xRe = new Float32Array(FFT_N2);
  const xIm = new Float32Array(FFT_N2);
  const yRe = new Float32Array(FFT_N2);
  const yIm = new Float32Array(FFT_N2);
  const smemRe = new Float32Array(FFT_N1);
  const smemIm = new Float32Array(FFT_N1);
  const invNScale = scale / MDX_N_FFT;

  for (let t = 0; t < MDX_DIM_T; t++) {
    // iPass 1: conjugated Hermitian packed spectrum + 15-pt DFT + twiddle
    for (let k1 = 0; k1 < FFT_N1; k1++) {
      for (let k2 = 0; k2 < FFT_N2; k2++) {
        const k = k2 * FFT_N1 + k1;
        if (k === 0) {
          xRe[k2] = spec[t]!;
          xIm[k2] = -spec[2 * planeStride + t]!;
        } else if (k < MDX_DIM_F) {
          const ftIdx = k * MDX_DIM_T + t;
          const lr = spec[ftIdx]!;
          const li = spec[planeStride + ftIdx]!;
          const rr = spec[2 * planeStride + ftIdx]!;
          const ri = spec[3 * planeStride + ftIdx]!;
          xRe[k2] = lr - ri;
          xIm[k2] = -(li + rr);
        } else if (k > MDX_N_FFT - MDX_DIM_F) {
          const f = MDX_N_FFT - k;
          const ftIdx = f * MDX_DIM_T + t;
          const lr = spec[ftIdx]!;
          const li = spec[planeStride + ftIdx]!;
          const rr = spec[2 * planeStride + ftIdx]!;
          const ri = spec[3 * planeStride + ftIdx]!;
          xRe[k2] = lr + ri;
          xIm[k2] = li - rr;
        } else {
          xRe[k2] = 0;
          xIm[k2] = 0;
        }
      }
      dft15Ref(xRe, xIm, yRe, yIm);
      for (let n2 = 0; n2 < FFT_N2; n2++) {
        const ang = (-TWO_PI * n2 * k1) / MDX_N_FFT;
        const wr = Math.cos(ang);
        const wi = Math.sin(ang);
        const yr = yRe[n2]!;
        const yi = yIm[n2]!;
        stageRe[n2 * FFT_N1 + k1] = yr * wr - yi * wi;
        stageIm[n2 * FFT_N1 + k1] = yr * wi + yi * wr;
      }
    }
    // iPass 2: 512-pt FFT + window & scale
    const frameBase = t * MDX_N_FFT;
    for (let n2 = 0; n2 < FFT_N2; n2++) {
      const rowBase = n2 * FFT_N1;
      for (let i = 0; i < FFT_N1; i++) {
        const br = bitrev9Ref(i);
        smemRe[br] = stageRe[rowBase + i]!;
        smemIm[br] = stageIm[rowBase + i]!;
      }
      fft512Ref(smemRe, smemIm);
      for (let n1 = 0; n1 < FFT_N1; n1++) {
        const n = n1 * FFT_N2 + n2;
        const w = 0.5 * (1 - Math.cos((TWO_PI * n) / MDX_N_FFT));
        framesL[frameBase + n] = smemRe[n1]! * invNScale * w;
        framesR[frameBase + n] = -smemIm[n1]! * invNScale * w;
      }
    }
  }

  // iPass 3: zero-atomic deterministic gather OLA (trimming center 3840)
  const left = new Float32Array(MDX_CHUNK_SIZE);
  const right = new Float32Array(MDX_CHUNK_SIZE);
  for (let i = 0; i < MDX_CHUNK_SIZE; i++) {
    const p = i + MDX_TRIM;
    const tMin = p >= MDX_N_FFT ? ((p - MDX_N_FFT) >> 10) + 1 : 0;
    const tMax = Math.min(MDX_DIM_T - 1, p >> 10);
    let accL = 0;
    let accR = 0;
    let winSq = 0;
    for (let t = tMin; t <= tMax; t++) {
      const n = p - (t << 10);
      const w = 0.5 * (1 - Math.cos((TWO_PI * n) / MDX_N_FFT));
      const idx = t * MDX_N_FFT + n;
      accL += framesL[idx]!;
      accR += framesR[idx]!;
      winSq += w * w;
    }
    if (winSq > 1e-8) {
      left[i] = accL / winSq;
      right[i] = accR / winSq;
    }
  }

  return { left, right };
}
