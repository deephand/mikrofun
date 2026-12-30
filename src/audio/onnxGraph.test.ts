import { describe, expect, it } from 'vitest';

import {
  ONNX_DTYPE_FLOAT,
  ONNX_DTYPE_FLOAT16,
  buildGpuUnetShaders,
  compileMdxGpuPlan,
  computeBatchNormAffine,
  createGpuUnet,
  createGpuUnetFromNavigator,
  float16BitsToFloat32,
  float32ToFloat16Bits,
  fuseBatchNormIntoConvWeights,
  getTensorFloat32,
  packConvWeightVec4,
  packFloat32ToFloat16Array,
  packMatMulWeightVec4,
  parseOnnxModel,
  type GpuUnetAdapterLike,
  type GpuUnetBufferLike,
  type GpuUnetDeviceLike,
} from './index';

// ---------------------------------------------------------------------------
// Minimal Protobuf Encoder Helpers for Synthetic ONNX ModelProto Tests
// ---------------------------------------------------------------------------

function encodeVarint(value: number): number[] {
  const out: number[] = [];
  let v = value >>> 0;
  while (v >= 0x80) {
    out.push((v & 0x7f) | 0x80);
    v >>>= 7;
  }
  out.push(v);
  return out;
}

function concatBytes(parts: readonly Uint8Array[]): Uint8Array {
  const total = parts.reduce((sum, p) => sum + p.byteLength, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.byteLength;
  }
  return out;
}

function pbVarintField(fieldNumber: number, value: number): Uint8Array {
  return Uint8Array.from([...encodeVarint((fieldNumber << 3) | 0), ...encodeVarint(value)]);
}

function pbBytesField(fieldNumber: number, data: Uint8Array): Uint8Array {
  return concatBytes([
    Uint8Array.from([...encodeVarint((fieldNumber << 3) | 2), ...encodeVarint(data.byteLength)]),
    data,
  ]);
}

function pbStringField(fieldNumber: number, text: string): Uint8Array {
  return pbBytesField(fieldNumber, new TextEncoder().encode(text));
}

function pbFloatField(fieldNumber: number, value: number): Uint8Array {
  const buf = new ArrayBuffer(4);
  new DataView(buf).setFloat32(0, value, true);
  return concatBytes([
    Uint8Array.from(encodeVarint((fieldNumber << 3) | 5)),
    new Uint8Array(buf),
  ]);
}

function pbValueInfo(name: string, dims: readonly number[]): Uint8Array {
  const dimMsgs = dims.map((d) => pbBytesField(1, pbVarintField(1, d)));
  const shape = concatBytes(dimMsgs);
  const tensorType = concatBytes([pbVarintField(1, ONNX_DTYPE_FLOAT), pbBytesField(2, shape)]);
  const typeProto = pbBytesField(1, tensorType);
  return concatBytes([pbStringField(1, name), pbBytesField(2, typeProto)]);
}

function pbFloatTensor(name: string, dims: readonly number[], values: Float32Array): Uint8Array {
  const raw = new Uint8Array(values.buffer, values.byteOffset, values.byteLength);
  return concatBytes([
    ...dims.map((d) => pbVarintField(1, d)),
    pbVarintField(2, ONNX_DTYPE_FLOAT),
    pbStringField(8, name),
    pbBytesField(9, raw),
  ]);
}

function pbAttrInts(name: string, ints: readonly number[]): Uint8Array {
  return concatBytes([
    pbStringField(1, name),
    ...ints.map((v) => pbVarintField(8, v)),
    pbVarintField(20, 7),
  ]);
}

function pbAttrInt(name: string, val: number): Uint8Array {
  return concatBytes([pbStringField(1, name), pbVarintField(3, val), pbVarintField(20, 2)]);
}

function pbAttrFloat(name: string, val: number): Uint8Array {
  return concatBytes([pbStringField(1, name), pbFloatField(2, val), pbVarintField(20, 1)]);
}

function pbNode(
  opType: string,
  inputs: readonly string[],
  outputs: readonly string[],
  attrs: readonly Uint8Array[] = []
): Uint8Array {
  return concatBytes([
    ...inputs.map((i) => pbStringField(1, i)),
    ...outputs.map((o) => pbStringField(2, o)),
    pbStringField(4, opType),
    ...attrs.map((a) => pbBytesField(5, a)),
  ]);
}

/** Build a valid synthetic mini TFC-TDF-UNet ONNX model (`[1, 4, 32, 32]` -> `[1, 4, 32, 32]`). */
function buildSyntheticMiniMdxOnnx(extraUnsupportedOp?: string): Uint8Array {
  const ones = (n: number) => new Float32Array(n).fill(1);
  const zeros = (n: number) => new Float32Array(n);
  const ramp = (n: number) => Float32Array.from({ length: n }, (_, i) => ((i % 7) - 3) * 0.1);

  const initializers: Uint8Array[] = [
    pbFloatTensor('w_in', [8, 4, 1, 1], ramp(8 * 4)),
    pbFloatTensor('b_in', [8], zeros(8)),
    pbFloatTensor('w_c3', [8, 8, 3, 3], ramp(8 * 8 * 9)),
    pbFloatTensor('b_c3', [8], zeros(8)),
    pbFloatTensor('w_mm', [32, 32], ramp(32 * 32)),
    pbFloatTensor('bn_mm_g', [8], ones(8)),
    pbFloatTensor('bn_mm_b', [8], zeros(8)),
    pbFloatTensor('bn_mm_m', [8], zeros(8)),
    pbFloatTensor('bn_mm_v', [8], ones(8)),
    pbFloatTensor('w_down', [8, 8, 2, 2], ramp(8 * 8 * 4)),
    pbFloatTensor('b_down', [8], zeros(8)),
    pbFloatTensor('w_up', [8, 8, 2, 2], ramp(8 * 8 * 4)),
    pbFloatTensor('b_up', [8], zeros(8)),
    pbFloatTensor('bn_up_g', [8], ones(8)),
    pbFloatTensor('bn_up_b', [8], zeros(8)),
    pbFloatTensor('bn_up_m', [8], zeros(8)),
    pbFloatTensor('bn_up_v', [8], ones(8)),
    pbFloatTensor('w_out', [4, 8, 1, 1], ramp(4 * 8)),
    pbFloatTensor('b_out', [4], zeros(4)),
  ];

  const nodes: Uint8Array[] = [
    pbNode('Conv', ['input', 'w_in', 'b_in'], ['t1'], [
      pbAttrInts('strides', [1, 1]),
      pbAttrInts('pads', [0, 0, 0, 0]),
      pbAttrInts('dilations', [1, 1]),
      pbAttrInt('group', 1),
    ]),
    pbNode('Relu', ['t1'], ['t2']),
    pbNode('Transpose', ['t2'], ['t3'], [pbAttrInts('perm', [0, 1, 3, 2])]),
    pbNode('Conv', ['t3', 'w_c3', 'b_c3'], ['t4'], [
      pbAttrInts('strides', [1, 1]),
      pbAttrInts('pads', [1, 1, 1, 1]),
      pbAttrInts('dilations', [1, 1]),
      pbAttrInt('group', 1),
    ]),
    pbNode('Relu', ['t4'], ['t5']),
    pbNode('MatMul', ['t5', 'w_mm'], ['t6']),
    pbNode('BatchNormalization', ['t6', 'bn_mm_g', 'bn_mm_b', 'bn_mm_m', 'bn_mm_v'], ['t7'], [
      pbAttrFloat('epsilon', 1e-5),
    ]),
    pbNode('Relu', ['t7'], ['t8']),
    pbNode('Add', ['t5', 't8'], ['skip0']),
    pbNode('Conv', ['skip0', 'w_down', 'b_down'], ['t9'], [
      pbAttrInts('strides', [2, 2]),
      pbAttrInts('pads', [0, 0, 0, 0]),
      pbAttrInts('dilations', [1, 1]),
      pbAttrInt('group', 1),
    ]),
    pbNode('Relu', ['t9'], ['t10']),
    pbNode('ConvTranspose', ['t10', 'w_up', 'b_up'], ['t11'], [
      pbAttrInts('strides', [2, 2]),
      pbAttrInts('pads', [0, 0, 0, 0]),
      pbAttrInts('dilations', [1, 1]),
      pbAttrInt('group', 1),
    ]),
    pbNode('BatchNormalization', ['t11', 'bn_up_g', 'bn_up_b', 'bn_up_m', 'bn_up_v'], ['t12'], [
      pbAttrFloat('epsilon', 1e-5),
    ]),
    pbNode('Relu', ['t12'], ['t13']),
    pbNode('Mul', ['t13', 'skip0'], ['t14']),
    ...(extraUnsupportedOp ? [pbNode(extraUnsupportedOp, ['t14'], ['t14b'])] : []),
    pbNode('Transpose', [extraUnsupportedOp ? 't14b' : 't14'], ['t15'], [
      pbAttrInts('perm', [0, 1, 3, 2]),
    ]),
    pbNode('Conv', ['t15', 'w_out', 'b_out'], ['output'], [
      pbAttrInts('strides', [1, 1]),
      pbAttrInts('pads', [0, 0, 0, 0]),
      pbAttrInts('dilations', [1, 1]),
      pbAttrInt('group', 1),
    ]),
  ];

  const graphProto = concatBytes([
    ...nodes.map((n) => pbBytesField(1, n)),
    pbStringField(2, 'mini-mdx'),
    ...initializers.map((init) => pbBytesField(5, init)),
    pbBytesField(11, pbValueInfo('input', [1, 4, 32, 32])),
    pbBytesField(12, pbValueInfo('output', [1, 4, 32, 32])),
  ]);

  return concatBytes([
    pbVarintField(1, 7),
    pbStringField(2, 'mikrofun-test'),
    pbBytesField(7, graphProto),
  ]);
}

function createMockUnetDevice(options?: {
  validationError?: string;
  maxStorageBufferBindingSize?: number;
}) {
  interface TrackedBuffer extends GpuUnetBufferLike {
    readonly label: string;
    readonly size: number;
    destroyed: boolean;
    mappedBuf: ArrayBuffer;
    unmapCalls: number;
  }

  const buffers: TrackedBuffer[] = [];
  let shaderModules = 0;
  let pipelines = 0;
  let submits = 0;
  let dispatches = 0;
  let destroyed = false;
  let triggerLost!: (info: { reason: string; message: string }) => void;

  const lostPromise = new Promise<{ reason: string; message: string }>((resolve) => {
    triggerLost = resolve;
  });

  const device: GpuUnetDeviceLike = {
    limits: {
      maxStorageBufferBindingSize: options?.maxStorageBufferBindingSize ?? 128 * 1024 * 1024,
      maxBufferSize: options?.maxStorageBufferBindingSize ?? 128 * 1024 * 1024,
    },
    lost: lostPromise,
    queue: {
      writeBuffer: () => undefined,
      submit: () => {
        submits += 1;
      },
      onSubmittedWorkDone: async () => undefined,
    },
    createShaderModule: () => {
      shaderModules += 1;
      return { id: shaderModules };
    },
    createComputePipeline: () => {
      pipelines += 1;
      return { getBindGroupLayout: () => ({ id: pipelines }) };
    },
    createBuffer: (desc) => {
      const buf: TrackedBuffer = {
        label: desc.label ?? 'buf',
        size: desc.size,
        destroyed: false,
        mappedBuf: new ArrayBuffer(Math.min(desc.size, 4 * 32 * 32 * 4)),
        unmapCalls: 0,
        async mapAsync() {
          const f32 = new Float32Array(this.mappedBuf);
          f32[0] = 0.75;
          f32[1] = -0.25;
        },
        getMappedRange() {
          return this.mappedBuf;
        },
        unmap() {
          this.unmapCalls += 1;
        },
        destroy() {
          this.destroyed = true;
        },
      };
      buffers.push(buf);
      return buf;
    },
    createBindGroup: () => ({ ok: true }),
    createCommandEncoder: () => ({
      beginComputePass: () => ({
        setPipeline: () => undefined,
        setBindGroup: () => undefined,
        dispatchWorkgroups: () => {
          dispatches += 1;
        },
        end: () => undefined,
      }),
      copyBufferToBuffer: () => undefined,
      finish: () => ({ cmd: true }),
    }),
    pushErrorScope: () => undefined,
    popErrorScope: async () =>
      options?.validationError ? { message: options.validationError } : null,
    destroy: () => {
      destroyed = true;
    },
  };

  return {
    device,
    triggerLost,
    getStats: () => ({
      buffers,
      shaderModules,
      pipelines,
      submits,
      dispatches,
      destroyed,
    }),
  };
}

describe('onnxGraph.ts — zero-dep ONNX protobuf parser, BN fusion & IEEE-754 f16 packing', () => {
  it('decodes ONNX ModelProto with zero-copy raw_data slices, attributes, and handles unaligned offsets', () => {
    const modelBytes = buildSyntheticMiniMdxOnnx();
    const graph = parseOnnxModel(modelBytes);

    expect(graph.irVersion).toBe(7);
    expect(graph.producerName).toBe('mikrofun-test');
    expect(graph.name).toBe('mini-mdx');
    expect(graph.inputs).toEqual([{ name: 'input', dims: [1, 4, 32, 32] }]);
    expect(graph.outputs).toEqual([{ name: 'output', dims: [1, 4, 32, 32] }]);
    expect(graph.nodes).toHaveLength(17);
    expect(graph.initializers.size).toBe(19);

    // Zero-copy slice directly into original modelBytes ArrayBuffer
    const wIn = graph.initializers.get('w_in');
    expect(wIn).toBeDefined();
    expect(wIn?.rawBytes.buffer).toBe(modelBytes.buffer);
    expect(wIn?.dims).toEqual([8, 4, 1, 1]);
    expect(getTensorFloat32(wIn!).length).toBe(32);

    // Unaligned byteOffset still decodes cleanly via getTensorFloat32
    const unalignedBacking = new Uint8Array(1 + 16);
    const expectedFloats = new Float32Array([1.25, -2.5, 3.75, 0.5]);
    unalignedBacking.set(new Uint8Array(expectedFloats.buffer), 1);
    const unalignedSlice = unalignedBacking.subarray(1, 17);
    expect(unalignedSlice.byteOffset % 4).toBe(1);
    const decodedUnaligned = getTensorFloat32({
      name: 'unaligned',
      dataType: ONNX_DTYPE_FLOAT,
      dims: [4],
      rawBytes: unalignedSlice,
    });
    expect(decodedUnaligned).toEqual(expectedFloats);

    // FLOAT16 initializer decoding
    const f16Packed = packFloat32ToFloat16Array(expectedFloats);
    const decodedF16 = getTensorFloat32({
      name: 'half',
      dataType: ONNX_DTYPE_FLOAT16,
      dims: [4],
      rawBytes: new Uint8Array(f16Packed.buffer),
    });
    for (let i = 0; i < expectedFloats.length; i++) {
      expect(decodedF16[i]).toBeCloseTo(expectedFloats[i]!, 3);
    }

    // Invalid protobuf missing GraphProto throws cleanly
    expect(() => parseOnnxModel(pbVarintField(1, 7))).toThrow(/missing GraphProto/i);
  });

  it('folds BatchNormalization identically into both Conv and ConvTranspose weights & biases', () => {
    const gamma = new Float32Array([1.5, -0.8, 0.4, 2.0]);
    const beta = new Float32Array([0.1, -0.2, 0.3, -0.4]);
    const mean = new Float32Array([0.5, -0.5, 0.25, 1.0]);
    const variance = new Float32Array([0.24, 0.99, 0.04, 3.99]);
    const eps = 1e-5;
    const bn = computeBatchNormAffine(gamma, beta, mean, variance, eps);

    // Conv: [Cout=4, Cin=4, kH=1, kW=1]
    const wConv = Float32Array.from({ length: 16 }, (_, i) => (i - 7) * 0.2);
    const bConv = new Float32Array([0.1, 0.2, -0.3, 0.4]);
    const foldedConv = fuseBatchNormIntoConvWeights(wConv, bConv, 4, 4, 1, 1, bn, false);

    const x = new Float32Array([0.7, -0.3, 1.1, -0.9]);
    for (let oc = 0; oc < 4; oc++) {
      let raw = bConv[oc]!;
      let fused = foldedConv.bias[oc]!;
      for (let ic = 0; ic < 4; ic++) {
        raw += wConv[oc * 4 + ic]! * x[ic]!;
        fused += foldedConv.weight[oc * 4 + ic]! * x[ic]!;
      }
      const expected = (gamma[oc]! * (raw - mean[oc]!)) / Math.sqrt(variance[oc]! + eps) + beta[oc]!;
      expect(fused).toBeCloseTo(expected, 5);
    }

    // ConvTranspose: [Cin=4, Cout=4, kH=1, kW=1] (oc is axis 1!)
    const wDeconv = Float32Array.from({ length: 16 }, (_, i) => (i - 5) * 0.15);
    const foldedDeconv = fuseBatchNormIntoConvWeights(wDeconv, bConv, 4, 4, 1, 1, bn, true);
    for (let oc = 0; oc < 4; oc++) {
      let raw = bConv[oc]!;
      let fused = foldedDeconv.bias[oc]!;
      for (let ic = 0; ic < 4; ic++) {
        raw += wDeconv[ic * 4 + oc]! * x[ic]!;
        fused += foldedDeconv.weight[ic * 4 + oc]! * x[ic]!;
      }
      const expected = (gamma[oc]! * (raw - mean[oc]!)) / Math.sqrt(variance[oc]! + eps) + beta[oc]!;
      expect(fused).toBeCloseTo(expected, 5);
    }
  });

  it('packs and unpacks IEEE-754 f16 values accurately across normals, subnormals, overflow, and NaN', () => {
    const samples = [0, -0, 1, -1, 0.5, 3.140625, -42.5, 65504, -65504, 1e-5];
    for (const v of samples) {
      const bits = float32ToFloat16Bits(v);
      const back = float16BitsToFloat32(bits);
      expect(Math.abs(back - v)).toBeLessThan(Math.max(1e-3, Math.abs(v) * 1e-3));
    }
    expect(float16BitsToFloat32(float32ToFloat16Bits(1e9))).toBe(65504);
    expect(float16BitsToFloat32(float32ToFloat16Bits(-1e9))).toBe(-65504);
    expect(float16BitsToFloat32(float32ToFloat16Bits(Number.NaN))).toBe(0);

    // Weight packers preserve dimensions cleanly in both f32 and f16
    const convW = new Float32Array(4 * 4 * 9).fill(0.5);
    expect(packConvWeightVec4(convW, 4, 4, 3, 3, false, 'f32')).toBeInstanceOf(Float32Array);
    expect(packConvWeightVec4(convW, 4, 4, 3, 3, false, 'f16')).toBeInstanceOf(Uint16Array);
    const mmW = new Float32Array(16 * 12).fill(0.25);
    expect(packMatMulWeightVec4(mmW, 16, 12, 'f16').length).toBe(16 * 12);
  });
});

describe('gpuUnetShaders.ts & gpuUnet.ts — shader generation, graph fusion, pooling & lifecycle', () => {
  it('generates valid WGSL for both f16 and f32 modes within WebGPU base minimum limits', () => {
    const f16 = buildGpuUnetShaders('f16');
    const f32 = buildGpuUnetShaders('f32');

    expect(f16.precision).toBe('f16');
    expect(f32.precision).toBe('f32');

    for (const [name, code] of Object.entries(f16)) {
      if (name === 'precision') continue;
      expect(code).toContain('enable f16;');
      expect(code).toContain('vec4<f16>');
      expect(code).toContain('65504.0');
    }
    for (const [name, code] of Object.entries(f32)) {
      if (name === 'precision') continue;
      expect(code).not.toContain('enable f16');
      expect(code).not.toContain('vec4<f16>');
    }
  });

  it('compiles MDX graph with BN+Relu fusion & buffer pooling, rejects unknown ops, and cleans up on dispose', async () => {
    const validBytes = buildSyntheticMiniMdxOnnx();
    const graph = parseOnnxModel(validBytes);
    const plan = compileMdxGpuPlan(graph, 32);

    expect(plan).not.toBeNull();
    // 17 ONNX nodes fuse down to 10 GPU ops (Conv+Relu, Transpose, Conv3x3+Relu, MatMul+BN+Relu, Add, Conv+Relu, ConvTranspose+BN+Relu, Mul, Transpose, Conv)
    expect(plan?.ops).toHaveLength(10);
    expect(plan?.ops[2]?.kind).toBe('conv3x3');
    expect(plan?.ops[3]?.kind).toBe('matmul');
    if (plan?.ops[3]?.kind === 'matmul') {
      expect(plan.ops[3].bn).not.toBeNull();
      expect(plan.ops[3].relu).toBe(true);
    }
    expect(plan?.ops[6]?.kind).toBe('convTranspose2d');
    if (plan?.ops[6]?.kind === 'convTranspose2d') {
      expect(plan.ops[6].relu).toBe(true);
    }
    // Buffer pool reuses dead slots cleanly (< number of intermediate tensors)
    expect(plan?.slotElemCounts.length).toBeLessThan(plan!.ops.length);

    // Unknown custom ONNX op returns null cleanly (triggers ONNX Runtime fallback)
    const unknownBytes = buildSyntheticMiniMdxOnnx('LayerNormalization');
    expect(compileMdxGpuPlan(parseOnnxModel(unknownBytes), 32)).toBeNull();

    // Device validation error returns null and destroys allocated buffers
    const badDev = createMockUnetDevice({ validationError: 'WGSL compile error' });
    expect(await createGpuUnet(badDev.device, validBytes, 32, 'f32')).toBeNull();
    expect(badDev.getStats().buffers.every((b) => b.destroyed)).toBe(true);

    // Device storage binding limit too small returns null cleanly
    const tinyLimitDev = createMockUnetDevice({ maxStorageBufferBindingSize: 1024 });
    expect(await createGpuUnet(tinyLimitDev.device, validBytes, 32, 'f32')).toBeNull();

    // Successful init, split command-buffer submits, device-lost detection & clean dispose
    const okDev = createMockUnetDevice();
    const engine = await createGpuUnet(okDev.device, validBytes, 32, 'f16', true);
    expect(engine).not.toBeNull();
    if (!engine) return;

    expect(engine.precision).toBe('f16');
    expect(engine.opCount).toBe(12); // packInput + 10 fused ops + unpackOutput
    expect(okDev.getStats().pipelines).toBe(9);

    const specIn = new Float32Array(4 * 32 * 32);
    const out = await engine.run(specIn);
    expect(out.length).toBe(4 * 32 * 32);
    expect(out[0]).toBeCloseTo(0.75, 5);
    expect(out[1]).toBeCloseTo(-0.25, 5);
    // 12 dispatches split into ceil(12 / 8) = 2 separate command-buffer submits (iOS 3s watchdog protection!)
    expect(okDev.getStats().submits).toBe(2);
    expect(okDev.getStats().dispatches).toBe(12);

    // Device-lost flag flips when device.lost resolves
    expect(engine.isDeviceLost()).toBe(false);
    okDev.triggerLost({ reason: 'destroyed', message: 'GPU reset' });
    await Promise.resolve();
    await Promise.resolve();
    expect(engine.isDeviceLost()).toBe(true);
    expect(engine.getDeviceLostMessage()).toBe('GPU reset');
    await expect(engine.run(specIn)).rejects.toThrow(/device lost/i);

    // dispose() destroys 100% of GPU buffers and the owned device
    engine.dispose();
    expect(okDev.getStats().buffers.every((b) => b.destroyed)).toBe(true);
    expect(okDev.getStats().destroyed).toBe(true);
  });

  it('handles navigator.gpu absence, shader-f16 selection, and automatic f16->f32 fallback in createGpuUnetFromNavigator', async () => {
    const validBytes = buildSyntheticMiniMdxOnnx();

    // 1. Missing navigator.gpu
    const noGpu = await createGpuUnetFromNavigator(validBytes, 32, {});
    expect(noGpu.status).toBe('unsupported');
    if (noGpu.status === 'unsupported') {
      expect(noGpu.diagnostic).toContain('WebGPU API unavailable');
    }

    // 2. Adapter with shader-f16 selects native f16
    const f16Dev = createMockUnetDevice();
    const adapterWithF16: GpuUnetAdapterLike = {
      features: { has: (f) => f === 'shader-f16' },
      limits: { maxStorageBufferBindingSize: 128 * 1024 * 1024, maxBufferSize: 128 * 1024 * 1024 },
      requestDevice: async () => f16Dev.device,
    };
    const f16Res = await createGpuUnetFromNavigator(validBytes, 32, {
      gpu: { requestAdapter: async () => adapterWithF16 },
    });
    expect(f16Res.status).toBe('ok');
    if (f16Res.status === 'ok') {
      expect(f16Res.precision).toBe('f16');
      f16Res.engine.dispose();
    }

    // 3. Adapter whose f16 device fails WGSL validation retries automatically in f32
    let reqCount = 0;
    const f32FallbackDev = createMockUnetDevice();
    const flakyF16Adapter: GpuUnetAdapterLike = {
      features: { has: (f) => f === 'shader-f16' },
      requestDevice: async () => {
        reqCount += 1;
        return reqCount === 1
          ? createMockUnetDevice({ validationError: 'f16 shader rejected' }).device
          : f32FallbackDev.device;
      },
    };
    const fallbackRes = await createGpuUnetFromNavigator(validBytes, 32, {
      gpu: { requestAdapter: async () => flakyF16Adapter },
    });
    expect(fallbackRes.status).toBe('ok');
    if (fallbackRes.status === 'ok') {
      expect(fallbackRes.precision).toBe('f32');
      fallbackRes.engine.dispose();
    }
  });
});
