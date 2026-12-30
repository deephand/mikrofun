/**
 * Pure-WebGPU WGSL compute shaders for the custom `GpuUnet` (TFC-TDF-UNet / UVR-MDX-NET) engine.
 *
 * Tensor layout across all hidden layers:
 *   `vec4` channel-packed `[C/4, H, W]` (`linear index = (c4 * H + h) * W + w`),
 *   stored as `vec4<f16>` when the adapter supports `shader-f16` (Apple Silicon iPhone/iPad/Mac
 *   & modern Android GPUs — half VRAM & ~2x bandwidth) or `vec4<f32>` automatically otherwise.
 *
 * All inner-loop dot products, accumulations, BatchNormalization affines, and ReLU activations
 * execute in `vec4<f32>` and safely clamp to `[-65504, 65504]` when storing `f16` to prevent
 * overflow/NaN on loud transients.
 *
 * WebGPU base minimum limits strictly respected by every shader:
 *   - `@workgroup_size <= 256` threads
 *   - Shared memory (`var<workgroup>`) `<= 8,192 B` (half the 16 KB base minimum)
 *   - Storage buffers per shader stage `<= 5` (limit: 8)
 */

/** GPU tensor storage precision supported by `GpuUnet`. */
export type GpuUnetPrecision = 'f16' | 'f32';

/** Complete WGSL shader bundle for one precision mode (`'f16'` or `'f32'`). */
export interface GpuUnetShaderSet {
  readonly precision: GpuUnetPrecision;
  readonly packInput: string;
  readonly unpackOutput: string;
  readonly transposeHW: string;
  readonly conv3x3s1p1: string;
  readonly conv2d: string;
  readonly convTranspose2d: string;
  readonly matmulBnRelu: string;
  readonly binaryOp: string;
  readonly batchNorm: string;
}

function buildHeader(precision: GpuUnetPrecision): string {
  if (precision === 'f16') {
    return `enable f16;
alias vec4t = vec4<f16>;

fn toVec4t(v: vec4<f32>) -> vec4t {
  return vec4<f16>(clamp(v, vec4<f32>(-65504.0), vec4<f32>(65504.0)));
}
`;
  }
  return `alias vec4t = vec4<f32>;

fn toVec4t(v: vec4<f32>) -> vec4t {
  return v;
}
`;
}

/**
 * Generate the full WGSL compute shader set for `GpuUnet` in either native `f16`
 * (`enable f16;`) or universal `f32` precision.
 */
export function buildGpuUnetShaders(precision: GpuUnetPrecision): GpuUnetShaderSet {
  const hdr = buildHeader(precision);

  // 1. Pack NCHW f32 [1, C, H, W] -> vec4t [C/4, H, W]
  const packInput = `${hdr}
struct PackParams {
  c4Count: u32,
  H: u32,
  W: u32,
  _pad: u32,
};

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4t>;
@group(0) @binding(2) var<uniform> p: PackParams;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let w = gid.x;
  let h = gid.y;
  let c4 = gid.z;
  if (w >= p.W || h >= p.H || c4 >= p.c4Count) {
    return;
  }
  let hw = p.H * p.W;
  let spatial = h * p.W + w;
  let cBase = c4 * 4u;
  let v = vec4<f32>(
    src[(cBase + 0u) * hw + spatial],
    src[(cBase + 1u) * hw + spatial],
    src[(cBase + 2u) * hw + spatial],
    src[(cBase + 3u) * hw + spatial]
  );
  dst[c4 * hw + spatial] = toVec4t(v);
}
`;

  // 2. Unpack vec4t [C/4, H, W] -> NCHW f32 [1, C, H, W]
  const unpackOutput = `${hdr}
struct PackParams {
  c4Count: u32,
  H: u32,
  W: u32,
  _pad: u32,
};

@group(0) @binding(0) var<storage, read> src: array<vec4t>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> p: PackParams;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let w = gid.x;
  let h = gid.y;
  let c4 = gid.z;
  if (w >= p.W || h >= p.H || c4 >= p.c4Count) {
    return;
  }
  let hw = p.H * p.W;
  let spatial = h * p.W + w;
  let v = vec4<f32>(src[c4 * hw + spatial]);
  let cBase = c4 * 4u;
  dst[(cBase + 0u) * hw + spatial] = v.x;
  dst[(cBase + 1u) * hw + spatial] = v.y;
  dst[(cBase + 2u) * hw + spatial] = v.z;
  dst[(cBase + 3u) * hw + spatial] = v.w;
}
`;

  // 3. Tiled 16x16 shared-memory Transpose [0, 1, 3, 2]: [C/4, H, W] -> [C/4, W, H]
  // Shared memory: 16 * 17 * 16 = 4,352 bytes (padded to avoid bank conflicts).
  const transposeHW = `${hdr}
struct TransposeParams {
  c4Count: u32,
  H: u32,
  W: u32,
  _pad: u32,
};

@group(0) @binding(0) var<storage, read> src: array<vec4t>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4t>;
@group(0) @binding(2) var<uniform> p: TransposeParams;

var<workgroup> tile: array<vec4<f32>, 272>; // 16 * 17

@compute @workgroup_size(16, 16, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let c4 = wid.z;
  let inX = wid.x * 16u + lid.x;
  let inY = wid.y * 16u + lid.y;
  if (c4 < p.c4Count && inX < p.W && inY < p.H) {
    tile[lid.y * 17u + lid.x] = vec4<f32>(src[(c4 * p.H + inY) * p.W + inX]);
  }
  workgroupBarrier();

  let outX = wid.y * 16u + lid.x;
  let outY = wid.x * 16u + lid.y;
  if (c4 < p.c4Count && outX < p.H && outY < p.W) {
    dst[(c4 * p.W + outY) * p.H + outX] = toVec4t(tile[lid.x * 17u + lid.y]);
  }
}
`;

  // 4. Specialized Conv 3x3 stride 1 pad 1 + bias + optional ReLU (4-wide W register blocking).
  // Weight layout: [Cout4, Cin4, 9, 4] of vec4t (4 rows per 4x4 channel block).
  const conv3x3s1p1 = `${hdr}
struct Conv3x3Params {
  cin4: u32,
  cout4: u32,
  H: u32,
  W: u32,
  relu: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
};

@group(0) @binding(0) var<storage, read> src: array<vec4t>;
@group(0) @binding(1) var<storage, read> weight: array<vec4t>;
@group(0) @binding(2) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dst: array<vec4t>;
@group(0) @binding(4) var<uniform> p: Conv3x3Params;

@compute @workgroup_size(16, 4, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ow0 = gid.x * 4u;
  let oh = gid.y;
  let oc4 = gid.z;
  if (ow0 >= p.W || oh >= p.H || oc4 >= p.cout4) {
    return;
  }

  let b = bias[oc4];
  var acc0 = b;
  var acc1 = b;
  var acc2 = b;
  var acc3 = b;

  let wOcBase = oc4 * p.cin4 * 36u;
  let hasLeft = ow0 > 0u;
  let has1 = (ow0 + 1u) < p.W;
  let has2 = (ow0 + 2u) < p.W;
  let has3 = (ow0 + 3u) < p.W;
  let hasRight = (ow0 + 4u) < p.W;

  for (var ic4 = 0u; ic4 < p.cin4; ic4++) {
    let wIcBase = wOcBase + ic4 * 36u;
    let srcIcBase = ic4 * p.H * p.W;

    for (var ky = 0u; ky < 3u; ky++) {
      let iy = i32(oh) + i32(ky) - 1;
      if (iy < 0 || iy >= i32(p.H)) {
        continue;
      }
      let rowBase = srcIcBase + u32(iy) * p.W;
      let i0 = select(rowBase, rowBase + ow0 - 1u, hasLeft);
      let i2 = select(rowBase, rowBase + ow0 + 1u, has1);
      let i3 = select(rowBase, rowBase + ow0 + 2u, has2);
      let i4 = select(rowBase, rowBase + ow0 + 3u, has3);
      let i5 = select(rowBase, rowBase + ow0 + 4u, hasRight);
      let x0 = select(vec4<f32>(0.0), vec4<f32>(src[i0]), hasLeft);
      let x1 = vec4<f32>(src[rowBase + ow0]);
      let x2 = select(vec4<f32>(0.0), vec4<f32>(src[i2]), has1);
      let x3 = select(vec4<f32>(0.0), vec4<f32>(src[i3]), has2);
      let x4 = select(vec4<f32>(0.0), vec4<f32>(src[i4]), has3);
      let x5 = select(vec4<f32>(0.0), vec4<f32>(src[i5]), hasRight);

      // kx = 0 -> (x0, x1, x2, x3)
      let wb0 = wIcBase + (ky * 3u + 0u) * 4u;
      let w00 = vec4<f32>(weight[wb0 + 0u]);
      let w01 = vec4<f32>(weight[wb0 + 1u]);
      let w02 = vec4<f32>(weight[wb0 + 2u]);
      let w03 = vec4<f32>(weight[wb0 + 3u]);
      acc0 += vec4<f32>(dot(x0, w00), dot(x0, w01), dot(x0, w02), dot(x0, w03));
      acc1 += vec4<f32>(dot(x1, w00), dot(x1, w01), dot(x1, w02), dot(x1, w03));
      acc2 += vec4<f32>(dot(x2, w00), dot(x2, w01), dot(x2, w02), dot(x2, w03));
      acc3 += vec4<f32>(dot(x3, w00), dot(x3, w01), dot(x3, w02), dot(x3, w03));

      // kx = 1 -> (x1, x2, x3, x4)
      let wb1 = wb0 + 4u;
      let w10 = vec4<f32>(weight[wb1 + 0u]);
      let w11 = vec4<f32>(weight[wb1 + 1u]);
      let w12 = vec4<f32>(weight[wb1 + 2u]);
      let w13 = vec4<f32>(weight[wb1 + 3u]);
      acc0 += vec4<f32>(dot(x1, w10), dot(x1, w11), dot(x1, w12), dot(x1, w13));
      acc1 += vec4<f32>(dot(x2, w10), dot(x2, w11), dot(x2, w12), dot(x2, w13));
      acc2 += vec4<f32>(dot(x3, w10), dot(x3, w11), dot(x3, w12), dot(x3, w13));
      acc3 += vec4<f32>(dot(x4, w10), dot(x4, w11), dot(x4, w12), dot(x4, w13));

      // kx = 2 -> (x2, x3, x4, x5)
      let wb2 = wb0 + 8u;
      let w20 = vec4<f32>(weight[wb2 + 0u]);
      let w21 = vec4<f32>(weight[wb2 + 1u]);
      let w22 = vec4<f32>(weight[wb2 + 2u]);
      let w23 = vec4<f32>(weight[wb2 + 3u]);
      acc0 += vec4<f32>(dot(x2, w20), dot(x2, w21), dot(x2, w22), dot(x2, w23));
      acc1 += vec4<f32>(dot(x3, w20), dot(x3, w21), dot(x3, w22), dot(x3, w23));
      acc2 += vec4<f32>(dot(x4, w20), dot(x4, w21), dot(x4, w22), dot(x4, w23));
      acc3 += vec4<f32>(dot(x5, w20), dot(x5, w21), dot(x5, w22), dot(x5, w23));
    }
  }

  if (p.relu != 0u) {
    acc0 = max(acc0, vec4<f32>(0.0));
    acc1 = max(acc1, vec4<f32>(0.0));
    acc2 = max(acc2, vec4<f32>(0.0));
    acc3 = max(acc3, vec4<f32>(0.0));
  }

  let dstBase = (oc4 * p.H + oh) * p.W + ow0;
  dst[dstBase] = toVec4t(acc0);
  if (has1) { dst[dstBase + 1u] = toVec4t(acc1); }
  if (has2) { dst[dstBase + 2u] = toVec4t(acc2); }
  if (has3) { dst[dstBase + 3u] = toVec4t(acc3); }
}
`;

  // 5. General Conv2D (1x1, 2x2 stride 2, arbitrary kernel/stride/pad) + bias + optional ReLU.
  const conv2d = `${hdr}
struct Conv2dParams {
  cin4: u32,
  cout4: u32,
  Hin: u32,
  Win: u32,
  Hout: u32,
  Wout: u32,
  kH: u32,
  kW: u32,
  sH: u32,
  sW: u32,
  pT: u32,
  pL: u32,
  relu: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
};

@group(0) @binding(0) var<storage, read> src: array<vec4t>;
@group(0) @binding(1) var<storage, read> weight: array<vec4t>;
@group(0) @binding(2) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dst: array<vec4t>;
@group(0) @binding(4) var<uniform> p: Conv2dParams;

@compute @workgroup_size(16, 4, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ow = gid.x;
  let oh = gid.y;
  let oc4 = gid.z;
  if (ow >= p.Wout || oh >= p.Hout || oc4 >= p.cout4) {
    return;
  }

  var acc = bias[oc4];
  let kArea = p.kH * p.kW;
  let wOcBase = oc4 * p.cin4 * kArea * 4u;

  for (var ic4 = 0u; ic4 < p.cin4; ic4++) {
    let wIcBase = wOcBase + ic4 * kArea * 4u;
    let srcIcBase = ic4 * p.Hin * p.Win;

    for (var kh = 0u; kh < p.kH; kh++) {
      let ih = i32(oh * p.sH + kh) - i32(p.pT);
      if (ih < 0 || ih >= i32(p.Hin)) {
        continue;
      }
      let rowBase = srcIcBase + u32(ih) * p.Win;
      for (var kw = 0u; kw < p.kW; kw++) {
        let iw = i32(ow * p.sW + kw) - i32(p.pL);
        if (iw < 0 || iw >= i32(p.Win)) {
          continue;
        }
        let x = vec4<f32>(src[rowBase + u32(iw)]);
        let wb = wIcBase + (kh * p.kW + kw) * 4u;
        acc.x += dot(x, vec4<f32>(weight[wb + 0u]));
        acc.y += dot(x, vec4<f32>(weight[wb + 1u]));
        acc.z += dot(x, vec4<f32>(weight[wb + 2u]));
        acc.w += dot(x, vec4<f32>(weight[wb + 3u]));
      }
    }
  }

  if (p.relu != 0u) {
    acc = max(acc, vec4<f32>(0.0));
  }
  dst[(oc4 * p.Hout + oh) * p.Wout + ow] = toVec4t(acc);
}
`;

  // 6. General ConvTranspose2D (2x2 stride 2, etc.) with BN folded into weight/bias + optional ReLU.
  const convTranspose2d = `${hdr}
struct Conv2dParams {
  cin4: u32,
  cout4: u32,
  Hin: u32,
  Win: u32,
  Hout: u32,
  Wout: u32,
  kH: u32,
  kW: u32,
  sH: u32,
  sW: u32,
  pT: u32,
  pL: u32,
  relu: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
};

@group(0) @binding(0) var<storage, read> src: array<vec4t>;
@group(0) @binding(1) var<storage, read> weight: array<vec4t>;
@group(0) @binding(2) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dst: array<vec4t>;
@group(0) @binding(4) var<uniform> p: Conv2dParams;

@compute @workgroup_size(16, 4, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ow = gid.x;
  let oh = gid.y;
  let oc4 = gid.z;
  if (ow >= p.Wout || oh >= p.Hout || oc4 >= p.cout4) {
    return;
  }

  var acc = bias[oc4];
  let kArea = p.kH * p.kW;
  let wOcBase = oc4 * p.cin4 * kArea * 4u;

  let khStart = (oh + p.pT) % p.sH;
  let kwStart = (ow + p.pL) % p.sW;

  for (var kh = khStart; kh < p.kH; kh += p.sH) {
    let numH = i32(oh + p.pT) - i32(kh);
    if (numH < 0) {
      continue;
    }
    let ih = u32(numH) / p.sH;
    if (ih >= p.Hin) {
      continue;
    }

    for (var kw = kwStart; kw < p.kW; kw += p.sW) {
      let numW = i32(ow + p.pL) - i32(kw);
      if (numW < 0) {
        continue;
      }
      let iw = u32(numW) / p.sW;
      if (iw >= p.Win) {
        continue;
      }

      let kOff = (kh * p.kW + kw) * 4u;
      let spatial = ih * p.Win + iw;
      let inPlane = p.Hin * p.Win;

      for (var ic4 = 0u; ic4 < p.cin4; ic4++) {
        let x = vec4<f32>(src[ic4 * inPlane + spatial]);
        let wb = wOcBase + ic4 * kArea * 4u + kOff;
        acc.x += dot(x, vec4<f32>(weight[wb + 0u]));
        acc.y += dot(x, vec4<f32>(weight[wb + 1u]));
        acc.z += dot(x, vec4<f32>(weight[wb + 2u]));
        acc.w += dot(x, vec4<f32>(weight[wb + 3u]));
      }
    }
  }

  if (p.relu != 0u) {
    acc = max(acc, vec4<f32>(0.0));
  }
  dst[(oc4 * p.Hout + oh) * p.Wout + ow] = toVec4t(acc);
}
`;

  // 7. Tiled shared-memory MatMul [C/4, H, K] @ [K, N] + fused per-channel BN + optional ReLU.
  // Shared memory: 2 * 16 * 16 * 16 = 8,192 bytes (<= 16 KB base minimum).
  // B is packed as [K, ceil(N / 4)] of vec4t.
  const matmulBnRelu = `${hdr}
struct MatMulParams {
  H: u32,
  K: u32,
  N: u32,
  N4: u32,
  M: u32,
  hasBn: u32,
  relu: u32,
  _pad: u32,
};

@group(0) @binding(0) var<storage, read> srcA: array<vec4t>;
@group(0) @binding(1) var<storage, read> weightB: array<vec4t>;
@group(0) @binding(2) var<storage, read> bnScale: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bnBias: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> dst: array<vec4t>;
@group(0) @binding(5) var<uniform> p: MatMulParams;

var<workgroup> tileA: array<vec4<f32>, 256>;
var<workgroup> tileB: array<vec4<f32>, 256>;

@compute @workgroup_size(16, 16, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let lx = lid.x;
  let ly = lid.y;
  let n4 = wid.x * 16u + lx;
  let m = wid.y * 16u + ly;

  var acc0 = vec4<f32>(0.0);
  var acc1 = vec4<f32>(0.0);
  var acc2 = vec4<f32>(0.0);
  var acc3 = vec4<f32>(0.0);

  let aRowBase = m * p.K;
  let localIdx = ly * 16u + lx;

  for (var kBase = 0u; kBase < p.K; kBase += 16u) {
    let kA = kBase + lx;
    if (m < p.M && kA < p.K) {
      tileA[localIdx] = vec4<f32>(srcA[aRowBase + kA]);
    } else {
      tileA[localIdx] = vec4<f32>(0.0);
    }

    let kB = kBase + ly;
    if (kB < p.K && n4 < p.N4) {
      tileB[localIdx] = vec4<f32>(weightB[kB * p.N4 + n4]);
    } else {
      tileB[localIdx] = vec4<f32>(0.0);
    }

    workgroupBarrier();

    let aBase = ly * 16u;
    for (var k = 0u; k < 16u; k++) {
      let a = tileA[aBase + k];
      let b = tileB[k * 16u + lx];
      acc0 += a * b.x;
      acc1 += a * b.y;
      acc2 += a * b.z;
      acc3 += a * b.w;
    }

    workgroupBarrier();
  }

  if (m >= p.M) {
    return;
  }

  if (p.hasBn != 0u) {
    let c4 = m / p.H;
    let s = bnScale[c4];
    let b = bnBias[c4];
    acc0 = acc0 * s + b;
    acc1 = acc1 * s + b;
    acc2 = acc2 * s + b;
    acc3 = acc3 * s + b;
  }

  if (p.relu != 0u) {
    acc0 = max(acc0, vec4<f32>(0.0));
    acc1 = max(acc1, vec4<f32>(0.0));
    acc2 = max(acc2, vec4<f32>(0.0));
    acc3 = max(acc3, vec4<f32>(0.0));
  }

  let n0 = n4 * 4u;
  let dstBase = m * p.N + n0;
  if (n0 < p.N) { dst[dstBase] = toVec4t(acc0); }
  if (n0 + 1u < p.N) { dst[dstBase + 1u] = toVec4t(acc1); }
  if (n0 + 2u < p.N) { dst[dstBase + 2u] = toVec4t(acc2); }
  if (n0 + 3u < p.N) { dst[dstBase + 3u] = toVec4t(acc3); }
}
`;

  // 8. Elementwise Binary Op (opMode: 0 = Add, 1 = Mul, 2 = Unary ReLU) with optional fused ReLU.
  const binaryOp = `${hdr}
struct BinaryParams {
  totalVec4: u32,
  opMode: u32,
  relu: u32,
  strideY: u32,
};

@group(0) @binding(0) var<storage, read> srcA: array<vec4t>;
@group(0) @binding(1) var<storage, read> srcB: array<vec4t>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4t>;
@group(0) @binding(3) var<uniform> p: BinaryParams;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.y * p.strideY + gid.x;
  if (idx >= p.totalVec4) {
    return;
  }
  let a = vec4<f32>(srcA[idx]);
  var out: vec4<f32>;
  if (p.opMode == 0u) {
    out = a + vec4<f32>(srcB[idx]);
  } else if (p.opMode == 1u) {
    out = a * vec4<f32>(srcB[idx]);
  } else {
    out = max(a, vec4<f32>(0.0));
  }
  if (p.relu != 0u) {
    out = max(out, vec4<f32>(0.0));
  }
  dst[idx] = toVec4t(out);
}
`;

  // 9. Standalone BatchNormalization (+ optional ReLU) fallback for unfused graphs.
  const batchNorm = `${hdr}
struct BnParams {
  totalVec4: u32,
  hw: u32,
  relu: u32,
  strideY: u32,
};

@group(0) @binding(0) var<storage, read> src: array<vec4t>;
@group(0) @binding(1) var<storage, read> bnScale: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> bnBias: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dst: array<vec4t>;
@group(0) @binding(4) var<uniform> p: BnParams;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.y * p.strideY + gid.x;
  if (idx >= p.totalVec4) {
    return;
  }
  let c4 = idx / p.hw;
  var out = vec4<f32>(src[idx]) * bnScale[c4] + bnBias[c4];
  if (p.relu != 0u) {
    out = max(out, vec4<f32>(0.0));
  }
  dst[idx] = toVec4t(out);
}
`;

  return {
    precision,
    packInput,
    unpackOutput,
    transposeHW,
    conv3x3s1p1,
    conv2d,
    convTranspose2d,
    matmulBnRelu,
    binaryOp,
    batchNorm,
  };
}
