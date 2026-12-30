/**
 * Custom pure-WebGPU WGSL U-Net (`GpuUnet`) inference engine for `UVR-MDX-NET-Voc_FT.onnx`
 * (and compatible TFC-TDF-UNet MDX models) with **ZERO ONNX Runtime** dependency.
 *
 * Designed for iPhone/iPad Safari (iOS 26+), Android WebGPU browsers, and Mac Safari:
 *  - Reads ONNX weights directly via `onnxGraph.ts` (zero-copy protobuf views).
 *  - Folds `BatchNormalization` into `Conv` / `ConvTranspose` at load time and fuses
 *    `BatchNormalization` + `Relu` into `MatMul` / `Conv` shaders (178 ONNX nodes -> 87 dispatches).
 *  - Uses `vec4<f16>` storage when `shader-f16` is available (~104 MB total VRAM at 64 frames!)
 *    with automatic `vec4<f32>` fallback when `shader-f16` is absent (e.g. SwiftShader).
 *  - Liveness-based activation buffer pooling + split command-buffer submits (every 8 ops) so
 *    iOS Safari's 3-second `MTLCommandBuffer` watchdog never triggers.
 */

import {
  buildGpuUnetShaders,
  type GpuUnetPrecision,
  type GpuUnetShaderSet,
} from './gpuUnetShaders';
import {
  computeBatchNormAffine,
  fuseBatchNormIntoConvWeights,
  getTensorFloat32,
  packFloat32ToFloat16Array,
  parseOnnxModel,
  type BatchNormAffine,
  type OnnxAttributeValue,
  type OnnxGraph,
  type OnnxNode,
  type OnnxTensor,
} from './onnxGraph';

// WebGPU usage/map flags (defined locally so TypeScript compiles without `@webgpu/types`).
const GPUBUFFER_USAGE_MAP_READ = 0x0001;
const GPUBUFFER_USAGE_COPY_SRC = 0x0004;
const GPUBUFFER_USAGE_COPY_DST = 0x0008;
const GPUBUFFER_USAGE_UNIFORM = 0x0040;
const GPUBUFFER_USAGE_STORAGE = 0x0080;
const GPUMAP_MODE_READ = 0x0001;

/** Flush a fresh `GPUCommandEncoder` every 8 dispatches so iOS Safari never hits its 3 s GPU watchdog. */
const OPS_PER_COMMAND_BUFFER = 8;
/** Periodically synchronize queue progress every 32 dispatches to bound in-flight Metal command memory. */
const SYNC_EVERY_DISPATCHES = 32;
/** WebGPU base minimum `maxComputeWorkgroupsPerDimension`. */
const MAX_WORKGROUPS_PER_DIM = 65535;

export interface GpuUnetBufferLike {
  mapAsync(mode: number, offset?: number, size?: number): Promise<void>;
  getMappedRange(offset?: number, size?: number): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}

interface GpuUnetComputePassLike {
  setPipeline(pipeline: unknown): void;
  setBindGroup(index: number, bindGroup: unknown): void;
  dispatchWorkgroups(x: number, y?: number, z?: number): void;
  end(): void;
}

interface GpuUnetCommandEncoderLike {
  beginComputePass(): GpuUnetComputePassLike;
  copyBufferToBuffer(
    source: GpuUnetBufferLike,
    sourceOffset: number,
    destination: GpuUnetBufferLike,
    destinationOffset: number,
    size: number
  ): void;
  finish(): unknown;
}

interface GpuUnetPipelineLike {
  getBindGroupLayout(index: number): unknown;
}

export interface GpuUnetDeviceLike {
  readonly limits?: {
    readonly maxStorageBufferBindingSize?: number;
    readonly maxBufferSize?: number;
  };
  readonly lost?: Promise<{ readonly reason?: string; readonly message?: string }>;
  readonly queue: {
    writeBuffer(
      buffer: GpuUnetBufferLike,
      bufferOffset: number,
      data: ArrayBufferView | ArrayBuffer,
      dataOffset?: number,
      size?: number
    ): void;
    submit(commandBuffers: readonly unknown[]): void;
    onSubmittedWorkDone?(): Promise<void>;
  };
  createShaderModule(descriptor: { readonly code: string; readonly label?: string }): unknown;
  createComputePipeline(descriptor: {
    readonly layout: 'auto';
    readonly compute: { readonly module: unknown; readonly entryPoint: string };
    readonly label?: string;
  }): GpuUnetPipelineLike;
  createBuffer(descriptor: {
    readonly size: number;
    readonly usage: number;
    readonly label?: string;
  }): GpuUnetBufferLike;
  createBindGroup(descriptor: {
    readonly layout: unknown;
    readonly entries: readonly {
      readonly binding: number;
      readonly resource: { readonly buffer: GpuUnetBufferLike };
    }[];
    readonly label?: string;
  }): unknown;
  createCommandEncoder(): GpuUnetCommandEncoderLike;
  pushErrorScope?(filter: 'validation' | 'out-of-memory' | 'internal'): void;
  popErrorScope?(): Promise<{ readonly message: string } | null>;
  destroy?(): void;
}

export interface GpuUnetAdapterLike {
  readonly features?: {
    has(feature: string): boolean;
  };
  readonly limits?: {
    readonly maxStorageBufferBindingSize?: number;
    readonly maxBufferSize?: number;
  };
  requestDevice(descriptor?: {
    readonly requiredFeatures?: readonly string[];
    readonly requiredLimits?: Readonly<Record<string, number>>;
  }): Promise<GpuUnetDeviceLike>;
}

export interface NavigatorGpuForUnet {
  readonly gpu?: {
    requestAdapter(options?: {
      readonly powerPreference?: 'low-power' | 'high-performance';
    }): Promise<GpuUnetAdapterLike | null>;
  };
}

/** Tensor 4D shape `[1, C, H, W]` tracked during graph compilation. */
export interface TensorShape4D {
  readonly c: number;
  readonly h: number;
  readonly w: number;
}

export type CompiledOp =
  | {
      readonly kind: 'conv3x3';
      readonly input: string;
      readonly output: string;
      readonly inShape: TensorShape4D;
      readonly outShape: TensorShape4D;
      readonly weight: Float32Array;
      readonly bias: Float32Array;
      readonly relu: boolean;
    }
  | {
      readonly kind: 'conv2d';
      readonly input: string;
      readonly output: string;
      readonly inShape: TensorShape4D;
      readonly outShape: TensorShape4D;
      readonly kH: number;
      readonly kW: number;
      readonly sH: number;
      readonly sW: number;
      readonly pT: number;
      readonly pL: number;
      readonly weight: Float32Array;
      readonly bias: Float32Array;
      readonly relu: boolean;
    }
  | {
      readonly kind: 'convTranspose2d';
      readonly input: string;
      readonly output: string;
      readonly inShape: TensorShape4D;
      readonly outShape: TensorShape4D;
      readonly kH: number;
      readonly kW: number;
      readonly sH: number;
      readonly sW: number;
      readonly pT: number;
      readonly pL: number;
      readonly weight: Float32Array;
      readonly bias: Float32Array;
      readonly relu: boolean;
    }
  | {
      readonly kind: 'matmul';
      readonly input: string;
      readonly output: string;
      readonly inShape: TensorShape4D;
      readonly outShape: TensorShape4D;
      readonly K: number;
      readonly N: number;
      readonly weightB: Float32Array;
      readonly bn: BatchNormAffine | null;
      readonly relu: boolean;
    }
  | {
      readonly kind: 'transposeHW';
      readonly input: string;
      readonly output: string;
      readonly inShape: TensorShape4D;
      readonly outShape: TensorShape4D;
    }
  | {
      readonly kind: 'binary';
      readonly opMode: 0 | 1 | 2; // 0=Add, 1=Mul, 2=Relu
      readonly inputA: string;
      readonly inputB: string;
      readonly output: string;
      readonly shape: TensorShape4D;
      readonly relu: boolean;
    }
  | {
      readonly kind: 'batchNorm';
      readonly input: string;
      readonly output: string;
      readonly shape: TensorShape4D;
      readonly bn: BatchNormAffine;
      readonly relu: boolean;
    };

/** Compiled execution plan & liveness-pooled buffer layout for an MDX U-Net graph. */
export interface CompiledMdxPlan {
  readonly inputName: string;
  readonly outputName: string;
  readonly dimF: number;
  readonly dimT: number;
  readonly ops: readonly CompiledOp[];
  readonly tensorToSlot: ReadonlyMap<string, number>;
  readonly slotElemCounts: readonly number[];
  readonly totalPoolElements: number;
  readonly maxSingleBufferElements: number;
}

/** Public runtime handle for executing pure-WebGPU MDX U-Net inference. */
export interface GpuUnetEngine {
  readonly precision: GpuUnetPrecision;
  readonly dimF: number;
  readonly dimT: number;
  readonly opCount: number;
  readonly poolSlotCount: number;
  readonly estimatedActivationBytes: number;
  isDeviceLost(): boolean;
  getDeviceLostMessage(): string | undefined;
  run(specIn: Float32Array): Promise<Float32Array>;
  dispose(): void;
}

/** Result of creating a `GpuUnet` directly from `navigator.gpu` (with concise failure diagnostics). */
export type GpuUnetInitResult =
  | {
      readonly status: 'ok';
      readonly engine: GpuUnetEngine;
      readonly precision: GpuUnetPrecision;
    }
  | {
      readonly status: 'unsupported';
      readonly diagnostic: string;
    };

function getIntsAttr(
  attrs: Readonly<Record<string, OnnxAttributeValue>>,
  name: string,
  fallback: readonly number[]
): readonly number[] {
  const val = attrs[name];
  if (Array.isArray(val)) {
    return val;
  }
  return fallback;
}

function getNumberAttr(
  attrs: Readonly<Record<string, OnnxAttributeValue>>,
  name: string,
  fallback: number
): number {
  const val = attrs[name];
  return typeof val === 'number' ? val : fallback;
}

function readInitFloat32(
  initializers: ReadonlyMap<string, OnnxTensor>,
  name: string | undefined
): Float32Array | null {
  if (!name) return null;
  const tensor = initializers.get(name);
  if (!tensor) return null;
  try {
    return getTensorFloat32(tensor);
  } catch {
    return null;
  }
}

function extractBatchNormAffine(
  node: OnnxNode,
  initializers: ReadonlyMap<string, OnnxTensor>,
  expectedChannels: number
): BatchNormAffine | null {
  const gamma = readInitFloat32(initializers, node.inputs[1]);
  const beta = readInitFloat32(initializers, node.inputs[2]);
  const mean = readInitFloat32(initializers, node.inputs[3]);
  const variance = readInitFloat32(initializers, node.inputs[4]);
  if (
    !gamma ||
    !beta ||
    !mean ||
    !variance ||
    gamma.length !== expectedChannels ||
    beta.length !== expectedChannels ||
    mean.length !== expectedChannels ||
    variance.length !== expectedChannels
  ) {
    return null;
  }
  const epsilon = getNumberAttr(node.attributes, 'epsilon', 1e-5);
  return computeBatchNormAffine(gamma, beta, mean, variance, epsilon);
}

function shapeElems(shape: TensorShape4D): number {
  return shape.c * shape.h * shape.w;
}

function shapesEqual(a: TensorShape4D, b: TensorShape4D): boolean {
  return a.c === b.c && a.h === b.h && a.w === b.w;
}

/**
 * Compile and validate an ONNX `TFC-TDF-UNet` / `UVR-MDX-NET` graph into fused GPU ops
 * and liveness-pooled activation buffer slots for an arbitrary time dimension `dimT`.
 *
 * Returns `null` cleanly for non-MDX or unsupported custom ONNX architectures so callers
 * can fall back seamlessly to ONNX Runtime.
 */
export function compileMdxGpuPlan(graph: OnnxGraph, dimT: number): CompiledMdxPlan | null {
  if (!Number.isInteger(dimT) || dimT <= 0 || dimT % 32 !== 0) {
    return null;
  }

  // Filter out graph inputs that are actually initializers (legacy ONNX IR < 4 exports).
  const runtimeInputs = graph.inputs.filter((inp) => !graph.initializers.has(inp.name));
  if (runtimeInputs.length !== 1 || graph.outputs.length !== 1) {
    return null;
  }

  const graphInput = runtimeInputs[0]!;
  const graphOutput = graph.outputs[0]!;
  if (graphInput.dims.length !== 4) {
    return null;
  }
  const inC = typeof graphInput.dims[1] === 'number' ? graphInput.dims[1] : 4;
  const dimF = typeof graphInput.dims[2] === 'number' ? graphInput.dims[2] : 0;
  if (inC !== 4 || dimF <= 0 || dimF % 32 !== 0) {
    return null;
  }

  // Count how many consumers read each tensor (graph output adds +1 so it is never fused away).
  const consumerCount = new Map<string, number>();
  for (const node of graph.nodes) {
    for (const inp of node.inputs) {
      if (inp && !graph.initializers.has(inp)) {
        consumerCount.set(inp, (consumerCount.get(inp) ?? 0) + 1);
      }
    }
  }
  consumerCount.set(graphOutput.name, (consumerCount.get(graphOutput.name) ?? 0) + 1);

  const shapes = new Map<string, TensorShape4D>();
  shapes.set(graphInput.name, { c: 4, h: dimF, w: dimT });

  const ops: CompiledOp[] = [];
  const nodes = graph.nodes;
  let i = 0;

  while (i < nodes.length) {
    const node = nodes[i]!;
    const outName = node.outputs[0];
    if (!outName || node.outputs.length !== 1) {
      return null;
    }

    if (node.opType === 'Conv' || node.opType === 'ConvTranspose') {
      const isTranspose = node.opType === 'ConvTranspose';
      const inName = node.inputs[0];
      const wName = node.inputs[1];
      const bName = node.inputs[2];
      if (!inName || !wName) return null;

      const inShape = shapes.get(inName);
      const wTensor = graph.initializers.get(wName);
      if (!inShape || !wTensor || wTensor.dims.length !== 4) return null;

      const group = getNumberAttr(node.attributes, 'group', 1);
      const dilations = getIntsAttr(node.attributes, 'dilations', [1, 1]);
      if (group !== 1 || dilations[0] !== 1 || dilations[1] !== 1) {
        return null;
      }

      const strides = getIntsAttr(node.attributes, 'strides', [1, 1]);
      const pads = getIntsAttr(node.attributes, 'pads', [0, 0, 0, 0]);
      const outPad = getIntsAttr(node.attributes, 'output_padding', [0, 0]);
      if ((outPad[0] ?? 0) !== 0 || (outPad[1] ?? 0) !== 0) {
        return null;
      }

      const sH = strides[0] ?? 1;
      const sW = strides[1] ?? 1;
      const pT = pads[0] ?? 0;
      const pL = pads[1] ?? 0;
      const pB = pads[2] ?? pT;
      const pR = pads[3] ?? pL;

      const wDim0 = wTensor.dims[0] ?? 0;
      const wDim1 = wTensor.dims[1] ?? 0;
      const kH = wTensor.dims[2] ?? 0;
      const kW = wTensor.dims[3] ?? 0;

      const cin = isTranspose ? wDim0 : wDim1;
      const cout = isTranspose ? wDim1 : wDim0;
      if (cin !== inShape.c || cin % 4 !== 0 || cout % 4 !== 0 || kH <= 0 || kW <= 0) {
        return null;
      }

      let rawWeight: Float32Array;
      try {
        rawWeight = getTensorFloat32(wTensor);
      } catch {
        return null;
      }
      let rawBias: Float32Array | null = bName
        ? readInitFloat32(graph.initializers, bName)
        : null;
      if (bName && (!rawBias || rawBias.length !== cout)) {
        return null;
      }

      const outH = isTranspose
        ? (inShape.h - 1) * sH + kH - pT - pB
        : Math.floor((inShape.h + pT + pB - kH) / sH) + 1;
      const outW = isTranspose
        ? (inShape.w - 1) * sW + kW - pL - pR
        : Math.floor((inShape.w + pL + pR - kW) / sW) + 1;
      if (outH <= 0 || outW <= 0) {
        return null;
      }

      let finalOut = outName;
      let fusedWeight = rawWeight;
      let fusedBias = rawBias ?? new Float32Array(cout);
      let relu = false;

      // Fuse immediately following single-consumer BatchNormalization into Conv/ConvTranspose weights
      const nextAfterConv = nodes[i + 1];
      if (
        nextAfterConv &&
        nextAfterConv.opType === 'BatchNormalization' &&
        nextAfterConv.inputs[0] === finalOut &&
        consumerCount.get(finalOut) === 1 &&
        nextAfterConv.outputs[0]
      ) {
        const bn = extractBatchNormAffine(nextAfterConv, graph.initializers, cout);
        if (!bn) return null;
        const folded = fuseBatchNormIntoConvWeights(
          fusedWeight,
          fusedBias,
          cin,
          cout,
          kH,
          kW,
          bn,
          isTranspose
        );
        fusedWeight = folded.weight;
        fusedBias = folded.bias;
        finalOut = nextAfterConv.outputs[0];
        i += 1;
      }

      // Fuse immediately following single-consumer Relu
      const nextAfterBn = nodes[i + 1];
      if (
        nextAfterBn &&
        nextAfterBn.opType === 'Relu' &&
        nextAfterBn.inputs[0] === finalOut &&
        consumerCount.get(finalOut) === 1 &&
        nextAfterBn.outputs[0]
      ) {
        relu = true;
        finalOut = nextAfterBn.outputs[0];
        i += 1;
      }

      const outShape: TensorShape4D = { c: cout, h: outH, w: outW };
      shapes.set(finalOut, outShape);

      if (
        !isTranspose &&
        kH === 3 &&
        kW === 3 &&
        sH === 1 &&
        sW === 1 &&
        pT === 1 &&
        pL === 1 &&
        pB === 1 &&
        pR === 1
      ) {
        ops.push({
          kind: 'conv3x3',
          input: inName,
          output: finalOut,
          inShape,
          outShape,
          weight: fusedWeight,
          bias: fusedBias,
          relu,
        });
      } else if (!isTranspose) {
        ops.push({
          kind: 'conv2d',
          input: inName,
          output: finalOut,
          inShape,
          outShape,
          kH,
          kW,
          sH,
          sW,
          pT,
          pL,
          weight: fusedWeight,
          bias: fusedBias,
          relu,
        });
      } else {
        ops.push({
          kind: 'convTranspose2d',
          input: inName,
          output: finalOut,
          inShape,
          outShape,
          kH,
          kW,
          sH,
          sW,
          pT,
          pL,
          weight: fusedWeight,
          bias: fusedBias,
          relu,
        });
      }
    } else if (node.opType === 'MatMul') {
      const inName = node.inputs[0];
      const wName = node.inputs[1];
      if (!inName || !wName) return null;

      const inShape = shapes.get(inName);
      const wTensor = graph.initializers.get(wName);
      if (!inShape || !wTensor || wTensor.dims.length !== 2) return null;

      const K = wTensor.dims[0] ?? 0;
      const N = wTensor.dims[1] ?? 0;
      if (K !== inShape.w || N <= 0) return null;

      let weightB: Float32Array;
      try {
        weightB = getTensorFloat32(wTensor);
      } catch {
        return null;
      }

      let finalOut = outName;
      let bn: BatchNormAffine | null = null;
      let relu = false;

      const nextAfterMm = nodes[i + 1];
      if (
        nextAfterMm &&
        nextAfterMm.opType === 'BatchNormalization' &&
        nextAfterMm.inputs[0] === finalOut &&
        consumerCount.get(finalOut) === 1 &&
        nextAfterMm.outputs[0]
      ) {
        bn = extractBatchNormAffine(nextAfterMm, graph.initializers, inShape.c);
        if (!bn) return null;
        finalOut = nextAfterMm.outputs[0];
        i += 1;
      }

      const nextAfterBn = nodes[i + 1];
      if (
        nextAfterBn &&
        nextAfterBn.opType === 'Relu' &&
        nextAfterBn.inputs[0] === finalOut &&
        consumerCount.get(finalOut) === 1 &&
        nextAfterBn.outputs[0]
      ) {
        relu = true;
        finalOut = nextAfterBn.outputs[0];
        i += 1;
      }

      const outShape: TensorShape4D = { c: inShape.c, h: inShape.h, w: N };
      shapes.set(finalOut, outShape);
      ops.push({
        kind: 'matmul',
        input: inName,
        output: finalOut,
        inShape,
        outShape,
        K,
        N,
        weightB,
        bn,
        relu,
      });
    } else if (node.opType === 'Transpose') {
      const inName = node.inputs[0];
      if (!inName) return null;
      const inShape = shapes.get(inName);
      if (!inShape) return null;
      const perm = getIntsAttr(node.attributes, 'perm', []);
      if (
        perm.length !== 4 ||
        perm[0] !== 0 ||
        perm[1] !== 1 ||
        perm[2] !== 3 ||
        perm[3] !== 2
      ) {
        return null;
      }
      const outShape: TensorShape4D = { c: inShape.c, h: inShape.w, w: inShape.h };
      shapes.set(outName, outShape);
      ops.push({
        kind: 'transposeHW',
        input: inName,
        output: outName,
        inShape,
        outShape,
      });
    } else if (node.opType === 'Add' || node.opType === 'Mul') {
      const inA = node.inputs[0];
      const inB = node.inputs[1];
      if (!inA || !inB) return null;
      const shapeA = shapes.get(inA);
      const shapeB = shapes.get(inB);
      if (!shapeA || !shapeB || !shapesEqual(shapeA, shapeB)) return null;

      let finalOut = outName;
      let relu = false;
      const nextNode = nodes[i + 1];
      if (
        nextNode &&
        nextNode.opType === 'Relu' &&
        nextNode.inputs[0] === finalOut &&
        consumerCount.get(finalOut) === 1 &&
        nextNode.outputs[0]
      ) {
        relu = true;
        finalOut = nextNode.outputs[0];
        i += 1;
      }

      shapes.set(finalOut, shapeA);
      ops.push({
        kind: 'binary',
        opMode: node.opType === 'Add' ? 0 : 1,
        inputA: inA,
        inputB: inB,
        output: finalOut,
        shape: shapeA,
        relu,
      });
    } else if (node.opType === 'Relu') {
      const inName = node.inputs[0];
      if (!inName) return null;
      const inShape = shapes.get(inName);
      if (!inShape) return null;
      shapes.set(outName, inShape);
      ops.push({
        kind: 'binary',
        opMode: 2,
        inputA: inName,
        inputB: inName,
        output: outName,
        shape: inShape,
        relu: false,
      });
    } else if (node.opType === 'BatchNormalization') {
      const inName = node.inputs[0];
      if (!inName) return null;
      const inShape = shapes.get(inName);
      if (!inShape) return null;
      const bn = extractBatchNormAffine(node, graph.initializers, inShape.c);
      if (!bn) return null;

      let finalOut = outName;
      let relu = false;
      const nextNode = nodes[i + 1];
      if (
        nextNode &&
        nextNode.opType === 'Relu' &&
        nextNode.inputs[0] === finalOut &&
        consumerCount.get(finalOut) === 1 &&
        nextNode.outputs[0]
      ) {
        relu = true;
        finalOut = nextNode.outputs[0];
        i += 1;
      }

      shapes.set(finalOut, inShape);
      ops.push({
        kind: 'batchNorm',
        input: inName,
        output: finalOut,
        shape: inShape,
        bn,
        relu,
      });
    } else {
      // Unsupported op type (e.g. RoFormer / Demucs / custom model) -> fall back to ORT
      return null;
    }

    i += 1;
  }

  const finalShape = shapes.get(graphOutput.name);
  if (!finalShape || finalShape.c !== 4 || finalShape.h !== dimF || finalShape.w !== dimT) {
    return null;
  }

  // Liveness analysis across fused ops for tight memory pooling.
  const lastUse = new Map<string, number>();
  lastUse.set(graphOutput.name, ops.length);
  for (let opIdx = 0; opIdx < ops.length; opIdx++) {
    const op = ops[opIdx]!;
    if (op.kind === 'binary') {
      lastUse.set(op.inputA, Math.max(lastUse.get(op.inputA) ?? -1, opIdx));
      lastUse.set(op.inputB, Math.max(lastUse.get(op.inputB) ?? -1, opIdx));
    } else {
      lastUse.set(op.input, Math.max(lastUse.get(op.input) ?? -1, opIdx));
    }
  }

  interface PoolSlot {
    maxElems: number;
    inUse: boolean;
  }
  const slots: PoolSlot[] = [];
  const tensorToSlot = new Map<string, number>();

  const acquireSlot = (neededElems: number): number => {
    let bestIdx = -1;
    let bestSize = Infinity;
    for (let s = 0; s < slots.length; s++) {
      const slot = slots[s]!;
      if (!slot.inUse && slot.maxElems >= neededElems && slot.maxElems <= neededElems * 2) {
        if (slot.maxElems < bestSize) {
          bestSize = slot.maxElems;
          bestIdx = s;
        }
      }
    }
    if (bestIdx >= 0) {
      slots[bestIdx]!.inUse = true;
      return bestIdx;
    }
    const idx = slots.length;
    slots.push({ maxElems: neededElems, inUse: true });
    return idx;
  };

  const releaseIfDead = (name: string, opIdx: number): void => {
    if (lastUse.get(name) === opIdx) {
      const slotIdx = tensorToSlot.get(name);
      if (slotIdx !== undefined && slots[slotIdx]) {
        slots[slotIdx]!.inUse = false;
      }
    }
  };

  // Allocate slot for packed graph input
  tensorToSlot.set(graphInput.name, acquireSlot(4 * dimF * dimT));

  for (let opIdx = 0; opIdx < ops.length; opIdx++) {
    const op = ops[opIdx]!;
    const outShape = shapes.get(op.output);
    if (!outShape) return null;

    // Allocate output BEFORE releasing inputs so output never aliases an active input buffer.
    tensorToSlot.set(op.output, acquireSlot(shapeElems(outShape)));

    if (op.kind === 'binary') {
      releaseIfDead(op.inputA, opIdx);
      if (op.inputB !== op.inputA) {
        releaseIfDead(op.inputB, opIdx);
      }
    } else {
      releaseIfDead(op.input, opIdx);
    }
  }

  const slotElemCounts = slots.map((s) => s.maxElems);
  const totalPoolElements = slotElemCounts.reduce((acc, n) => acc + n, 0);
  const maxSingleBufferElements = slotElemCounts.reduce((acc, n) => Math.max(acc, n), 4 * dimF * dimT);

  return {
    inputName: graphInput.name,
    outputName: graphOutput.name,
    dimF,
    dimT,
    ops,
    tensorToSlot,
    slotElemCounts,
    totalPoolElements,
    maxSingleBufferElements,
  };
}

/**
 * Pack Conv (`[Cout, Cin, kH, kW]`) or ConvTranspose (`[Cin, Cout, kH, kW]`) weights into
 * vec4-blocked `[Cout4, Cin4, kH, kW, 4, 4]` storage (f32 or f16).
 */
export function packConvWeightVec4(
  weight: Float32Array,
  cin: number,
  cout: number,
  kH: number,
  kW: number,
  isConvTranspose: boolean,
  precision: GpuUnetPrecision
): Float32Array | Uint16Array {
  const cin4 = cin / 4;
  const cout4 = cout / 4;
  const kArea = kH * kW;
  const packedF32 = new Float32Array(cout4 * cin4 * kArea * 16);

  let dst = 0;
  for (let oc4 = 0; oc4 < cout4; oc4++) {
    const ocBase = oc4 * 4;
    for (let ic4 = 0; ic4 < cin4; ic4++) {
      const icBase = ic4 * 4;
      for (let k = 0; k < kArea; k++) {
        for (let r = 0; r < 4; r++) {
          const oc = ocBase + r;
          for (let c = 0; c < 4; c++) {
            const ic = icBase + c;
            const srcIdx = isConvTranspose
              ? (ic * cout + oc) * kArea + k
              : (oc * cin + ic) * kArea + k;
            packedF32[dst++] = weight[srcIdx] ?? 0;
          }
        }
      }
    }
  }

  return precision === 'f16' ? packFloat32ToFloat16Array(packedF32) : packedF32;
}

/**
 * Pack 2D MatMul weights `[K, N]` into vec4-aligned `[K, ceil(N / 4), 4]` storage (f32 or f16).
 */
export function packMatMulWeightVec4(
  weight: Float32Array,
  K: number,
  N: number,
  precision: GpuUnetPrecision
): Float32Array | Uint16Array {
  const N4 = Math.ceil(N / 4);
  const packedF32 = new Float32Array(K * N4 * 4);

  for (let k = 0; k < K; k++) {
    const srcRow = k * N;
    const dstRow = k * N4 * 4;
    for (let n = 0; n < N; n++) {
      packedF32[dstRow + n] = weight[srcRow + n] ?? 0;
    }
  }

  return precision === 'f16' ? packFloat32ToFloat16Array(packedF32) : packedF32;
}

function alignUp4(bytes: number): number {
  return (bytes + 3) & ~3;
}

function alignUp16(bytes: number): number {
  return (bytes + 15) & ~15;
}

function compute2dGrid(totalVec4: number): {
  readonly gridX: number;
  readonly gridY: number;
  readonly strideY: number;
} {
  const totalGroups = Math.max(1, Math.ceil(totalVec4 / 256));
  if (totalGroups <= MAX_WORKGROUPS_PER_DIM) {
    return { gridX: totalGroups, gridY: 1, strideY: totalGroups * 256 };
  }
  const gridX = MAX_WORKGROUPS_PER_DIM;
  const gridY = Math.ceil(totalGroups / gridX);
  return { gridX, gridY, strideY: gridX * 256 };
}

interface CompiledDispatch {
  readonly pipeline: GpuUnetPipelineLike;
  readonly bindGroup: unknown;
  readonly wgX: number;
  readonly wgY: number;
  readonly wgZ: number;
}

/**
 * Compile and upload a `CompiledMdxPlan` onto a WebGPU `GPUDevice`, returning a reusable
 * `GpuUnetEngine` or `null` cleanly if the model topology, device limits, or WGSL validation fail.
 */
export async function createGpuUnet(
  device: GpuUnetDeviceLike,
  modelBytes: Uint8Array,
  dimT: number,
  precision: GpuUnetPrecision,
  ownsDevice: boolean = false
): Promise<GpuUnetEngine | null> {
  let graph: OnnxGraph;
  try {
    graph = parseOnnxModel(modelBytes);
  } catch {
    return null;
  }

  const plan = compileMdxGpuPlan(graph, dimT);
  if (!plan) {
    return null;
  }

  const bytesPerElem = precision === 'f16' ? 2 : 4;
  const maxSingleBytes = plan.maxSingleBufferElements * bytesPerElem;
  const ioBytes = 4 * plan.dimF * plan.dimT * 4; // raw input/output is always f32 NCHW
  const maxRequiredBytes = Math.max(maxSingleBytes, ioBytes);

  const maxBindLimit = device.limits?.maxStorageBufferBindingSize;
  const maxBufLimit = device.limits?.maxBufferSize;
  if (
    (typeof maxBindLimit === 'number' && maxRequiredBytes > maxBindLimit) ||
    (typeof maxBufLimit === 'number' && maxRequiredBytes > maxBufLimit)
  ) {
    return null;
  }

  const ownedBuffers: GpuUnetBufferLike[] = [];
  const createTrackedBuffer = (size: number, usage: number, label: string): GpuUnetBufferLike => {
    const buf = device.createBuffer({ size: Math.max(16, alignUp4(size)), usage, label });
    ownedBuffers.push(buf);
    return buf;
  };

  const uploadBuffer = (data: ArrayBufferView, usage: number, label: string): GpuUnetBufferLike => {
    const buf = createTrackedBuffer(data.byteLength, usage | GPUBUFFER_USAGE_COPY_DST, label);
    device.queue.writeBuffer(buf, 0, data);
    return buf;
  };

  const uploadUniform = (values: readonly number[], label: string): GpuUnetBufferLike => {
    const paddedLen = alignUp16(values.length * 4) / 4;
    const u32 = new Uint32Array(paddedLen);
    for (let i = 0; i < values.length; i++) {
      u32[i] = (values[i] ?? 0) >>> 0;
    }
    return uploadBuffer(u32, GPUBUFFER_USAGE_UNIFORM, label);
  };

  const destroyAll = (): void => {
    for (const buf of ownedBuffers) {
      try {
        buf.destroy();
      } catch {
        // Ignore already-destroyed buffers.
      }
    }
    ownedBuffers.length = 0;
  };

  const hasErrorScope =
    typeof device.pushErrorScope === 'function' && typeof device.popErrorScope === 'function';
  if (hasErrorScope) {
    device.pushErrorScope!('validation');
  }

  try {
    const shaders: GpuUnetShaderSet = buildGpuUnetShaders(precision);
    const makePipeline = (code: string, label: string): GpuUnetPipelineLike =>
      device.createComputePipeline({
        layout: 'auto',
        compute: {
          module: device.createShaderModule({ code, label: `${label}-mod` }),
          entryPoint: 'main',
        },
        label,
      });

    const pPackInput = makePipeline(shaders.packInput, 'unet-pack-input');
    const pUnpackOutput = makePipeline(shaders.unpackOutput, 'unet-unpack-output');
    const pTransposeHW = makePipeline(shaders.transposeHW, 'unet-transpose-hw');
    const pConv3x3 = makePipeline(shaders.conv3x3s1p1, 'unet-conv3x3');
    const pConv2d = makePipeline(shaders.conv2d, 'unet-conv2d');
    const pConvTranspose2d = makePipeline(shaders.convTranspose2d, 'unet-conv-transpose2d');
    const pMatMul = makePipeline(shaders.matmulBnRelu, 'unet-matmul-bn-relu');
    const pBinary = makePipeline(shaders.binaryOp, 'unet-binary');
    const pBatchNorm = makePipeline(shaders.batchNorm, 'unet-batchnorm');

    // I/O buffers (f32 NCHW) + pooled activation buffers (vec4t)
    const rawInputBuf = createTrackedBuffer(
      ioBytes,
      GPUBUFFER_USAGE_STORAGE | GPUBUFFER_USAGE_COPY_DST,
      'unet-raw-in'
    );
    const rawOutputBuf = createTrackedBuffer(
      ioBytes,
      GPUBUFFER_USAGE_STORAGE | GPUBUFFER_USAGE_COPY_SRC,
      'unet-raw-out'
    );
    const readbackBuf = createTrackedBuffer(
      ioBytes,
      GPUBUFFER_USAGE_MAP_READ | GPUBUFFER_USAGE_COPY_DST,
      'unet-readback'
    );

    const poolBuffers: GpuUnetBufferLike[] = plan.slotElemCounts.map((elems, idx) =>
      createTrackedBuffer(elems * bytesPerElem, GPUBUFFER_USAGE_STORAGE, `unet-pool-${idx}`)
    );
    const getSlotBuf = (tensorName: string): GpuUnetBufferLike => {
      const idx = plan.tensorToSlot.get(tensorName);
      if (idx === undefined || !poolBuffers[idx]) {
        throw new Error(`Missing activation pool slot for tensor '${tensorName}'.`);
      }
      return poolBuffers[idx]!;
    };

    // Shared 16-byte dummy BN scale/bias buffers for MatMul layers without BN
    const dummyBnScale = uploadBuffer(
      new Float32Array([1, 1, 1, 1]),
      GPUBUFFER_USAGE_STORAGE,
      'unet-dummy-bn-scale'
    );
    const dummyBnBias = uploadBuffer(
      new Float32Array([0, 0, 0, 0]),
      GPUBUFFER_USAGE_STORAGE,
      'unet-dummy-bn-bias'
    );

    const dispatches: CompiledDispatch[] = [];

    // 1. Pack raw f32 NCHW input -> vec4t [1, dimF, dimT]
    const packParams = uploadUniform([1, plan.dimF, plan.dimT, 0], 'unet-pack-params');
    dispatches.push({
      pipeline: pPackInput,
      bindGroup: device.createBindGroup({
        layout: pPackInput.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: rawInputBuf } },
          { binding: 1, resource: { buffer: getSlotBuf(plan.inputName) } },
          { binding: 2, resource: { buffer: packParams } },
        ],
        label: 'unet-pack-bg',
      }),
      wgX: Math.ceil(plan.dimT / 16),
      wgY: Math.ceil(plan.dimF / 16),
      wgZ: 1,
    });

    // 2. Compile every fused graph op into pre-bound GPU dispatches
    for (let opIdx = 0; opIdx < plan.ops.length; opIdx++) {
      const op = plan.ops[opIdx]!;

      if (op.kind === 'conv3x3') {
        const cin4 = op.inShape.c / 4;
        const cout4 = op.outShape.c / 4;
        const wBuf = uploadBuffer(
          packConvWeightVec4(op.weight, op.inShape.c, op.outShape.c, 3, 3, false, precision),
          GPUBUFFER_USAGE_STORAGE,
          `unet-w-${opIdx}`
        );
        const bBuf = uploadBuffer(op.bias, GPUBUFFER_USAGE_STORAGE, `unet-b-${opIdx}`);
        const uBuf = uploadUniform(
          [cin4, cout4, op.outShape.h, op.outShape.w, op.relu ? 1 : 0, 0, 0, 0],
          `unet-u-${opIdx}`
        );
        dispatches.push({
          pipeline: pConv3x3,
          bindGroup: device.createBindGroup({
            layout: pConv3x3.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: getSlotBuf(op.input) } },
              { binding: 1, resource: { buffer: wBuf } },
              { binding: 2, resource: { buffer: bBuf } },
              { binding: 3, resource: { buffer: getSlotBuf(op.output) } },
              { binding: 4, resource: { buffer: uBuf } },
            ],
            label: `unet-bg-${opIdx}`,
          }),
          wgX: Math.ceil(op.outShape.w / 64), // 16 threads * 4 pixels per thread
          wgY: Math.ceil(op.outShape.h / 4),
          wgZ: cout4,
        });
      } else if (op.kind === 'conv2d' || op.kind === 'convTranspose2d') {
        const isTranspose = op.kind === 'convTranspose2d';
        const cin4 = op.inShape.c / 4;
        const cout4 = op.outShape.c / 4;
        const pipeline = isTranspose ? pConvTranspose2d : pConv2d;
        const wBuf = uploadBuffer(
          packConvWeightVec4(
            op.weight,
            op.inShape.c,
            op.outShape.c,
            op.kH,
            op.kW,
            isTranspose,
            precision
          ),
          GPUBUFFER_USAGE_STORAGE,
          `unet-w-${opIdx}`
        );
        const bBuf = uploadBuffer(op.bias, GPUBUFFER_USAGE_STORAGE, `unet-b-${opIdx}`);
        const uBuf = uploadUniform(
          [
            cin4,
            cout4,
            op.inShape.h,
            op.inShape.w,
            op.outShape.h,
            op.outShape.w,
            op.kH,
            op.kW,
            op.sH,
            op.sW,
            op.pT,
            op.pL,
            op.relu ? 1 : 0,
            0,
            0,
            0,
          ],
          `unet-u-${opIdx}`
        );
        dispatches.push({
          pipeline,
          bindGroup: device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: getSlotBuf(op.input) } },
              { binding: 1, resource: { buffer: wBuf } },
              { binding: 2, resource: { buffer: bBuf } },
              { binding: 3, resource: { buffer: getSlotBuf(op.output) } },
              { binding: 4, resource: { buffer: uBuf } },
            ],
            label: `unet-bg-${opIdx}`,
          }),
          wgX: Math.ceil(op.outShape.w / 16),
          wgY: Math.ceil(op.outShape.h / 4),
          wgZ: cout4,
        });
      } else if (op.kind === 'matmul') {
        const c4 = op.inShape.c / 4;
        const M = c4 * op.inShape.h;
        const N4 = Math.ceil(op.N / 4);
        const wBuf = uploadBuffer(
          packMatMulWeightVec4(op.weightB, op.K, op.N, precision),
          GPUBUFFER_USAGE_STORAGE,
          `unet-mmw-${opIdx}`
        );
        const bnScaleBuf = op.bn
          ? uploadBuffer(op.bn.scale, GPUBUFFER_USAGE_STORAGE, `unet-bns-${opIdx}`)
          : dummyBnScale;
        const bnBiasBuf = op.bn
          ? uploadBuffer(op.bn.bias, GPUBUFFER_USAGE_STORAGE, `unet-bnb-${opIdx}`)
          : dummyBnBias;
        const uBuf = uploadUniform(
          [op.inShape.h, op.K, op.N, N4, M, op.bn ? 1 : 0, op.relu ? 1 : 0, 0],
          `unet-u-${opIdx}`
        );
        dispatches.push({
          pipeline: pMatMul,
          bindGroup: device.createBindGroup({
            layout: pMatMul.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: getSlotBuf(op.input) } },
              { binding: 1, resource: { buffer: wBuf } },
              { binding: 2, resource: { buffer: bnScaleBuf } },
              { binding: 3, resource: { buffer: bnBiasBuf } },
              { binding: 4, resource: { buffer: getSlotBuf(op.output) } },
              { binding: 5, resource: { buffer: uBuf } },
            ],
            label: `unet-bg-${opIdx}`,
          }),
          wgX: Math.ceil(N4 / 16),
          wgY: Math.ceil(M / 16),
          wgZ: 1,
        });
      } else if (op.kind === 'transposeHW') {
        const c4 = op.inShape.c / 4;
        const uBuf = uploadUniform([c4, op.inShape.h, op.inShape.w, 0], `unet-u-${opIdx}`);
        dispatches.push({
          pipeline: pTransposeHW,
          bindGroup: device.createBindGroup({
            layout: pTransposeHW.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: getSlotBuf(op.input) } },
              { binding: 1, resource: { buffer: getSlotBuf(op.output) } },
              { binding: 2, resource: { buffer: uBuf } },
            ],
            label: `unet-bg-${opIdx}`,
          }),
          wgX: Math.ceil(op.inShape.w / 16),
          wgY: Math.ceil(op.inShape.h / 16),
          wgZ: c4,
        });
      } else if (op.kind === 'binary') {
        const totalVec4 = shapeElems(op.shape) / 4;
        const grid = compute2dGrid(totalVec4);
        const uBuf = uploadUniform(
          [totalVec4, op.opMode, op.relu ? 1 : 0, grid.strideY],
          `unet-u-${opIdx}`
        );
        dispatches.push({
          pipeline: pBinary,
          bindGroup: device.createBindGroup({
            layout: pBinary.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: getSlotBuf(op.inputA) } },
              { binding: 1, resource: { buffer: getSlotBuf(op.inputB) } },
              { binding: 2, resource: { buffer: getSlotBuf(op.output) } },
              { binding: 3, resource: { buffer: uBuf } },
            ],
            label: `unet-bg-${opIdx}`,
          }),
          wgX: grid.gridX,
          wgY: grid.gridY,
          wgZ: 1,
        });
      } else {
        // Standalone BatchNormalization
        const totalVec4 = shapeElems(op.shape) / 4;
        const grid = compute2dGrid(totalVec4);
        const bnScaleBuf = uploadBuffer(op.bn.scale, GPUBUFFER_USAGE_STORAGE, `unet-bns-${opIdx}`);
        const bnBiasBuf = uploadBuffer(op.bn.bias, GPUBUFFER_USAGE_STORAGE, `unet-bnb-${opIdx}`);
        const uBuf = uploadUniform(
          [totalVec4, op.shape.h * op.shape.w, op.relu ? 1 : 0, grid.strideY],
          `unet-u-${opIdx}`
        );
        dispatches.push({
          pipeline: pBatchNorm,
          bindGroup: device.createBindGroup({
            layout: pBatchNorm.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: getSlotBuf(op.input) } },
              { binding: 1, resource: { buffer: bnScaleBuf } },
              { binding: 2, resource: { buffer: bnBiasBuf } },
              { binding: 3, resource: { buffer: getSlotBuf(op.output) } },
              { binding: 4, resource: { buffer: uBuf } },
            ],
            label: `unet-bg-${opIdx}`,
          }),
          wgX: grid.gridX,
          wgY: grid.gridY,
          wgZ: 1,
        });
      }
    }

    // 3. Unpack final vec4t [1, dimF, dimT] -> raw f32 NCHW output
    const unpackParams = uploadUniform([1, plan.dimF, plan.dimT, 0], 'unet-unpack-params');
    dispatches.push({
      pipeline: pUnpackOutput,
      bindGroup: device.createBindGroup({
        layout: pUnpackOutput.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: getSlotBuf(plan.outputName) } },
          { binding: 1, resource: { buffer: rawOutputBuf } },
          { binding: 2, resource: { buffer: unpackParams } },
        ],
        label: 'unet-unpack-bg',
      }),
      wgX: Math.ceil(plan.dimT / 16),
      wgY: Math.ceil(plan.dimF / 16),
      wgZ: 1,
    });

    if (hasErrorScope) {
      const err = await device.popErrorScope!();
      if (err) {
        console.warn('[MikroFun] GpuUnet WebGPU validation error:', err.message);
        destroyAll();
        return null;
      }
    }

    let disposed = false;
    let deviceLost = false;
    let deviceLostMessage: string | undefined;

    if (device.lost) {
      void device.lost
        .then((info) => {
          if (!disposed) {
            deviceLost = true;
            deviceLostMessage = info?.message || info?.reason || 'WebGPU device lost';
          }
        })
        .catch(() => {
          if (!disposed) {
            deviceLost = true;
            deviceLostMessage = 'WebGPU device lost';
          }
        });
    }

    // Internal mutex serializing GPU execution while allowing CPU STFT/iSTFT to overlap (`maxInFlight = 2`).
    let gpuQueueTail: Promise<void> = Promise.resolve();
    const expectedElems = 4 * plan.dimF * plan.dimT;

    const executeOnGpu = async (specIn: Float32Array): Promise<Float32Array> => {
      if (disposed) {
        throw new Error('GpuUnet engine has been disposed.');
      }
      if (deviceLost) {
        throw new Error(`WebGPU device lost: ${deviceLostMessage ?? 'unknown'}`);
      }
      if (specIn.length !== expectedElems) {
        throw new Error(
          `GpuUnet input length mismatch: got ${specIn.length}, expected ${expectedElems}.`
        );
      }

      device.queue.writeBuffer(rawInputBuf, 0, specIn);

      // Submit in small batches (8 ops per command buffer) so iOS Safari's 3-second Metal watchdog
      // never terminates the GPU process on mobile devices.
      for (let start = 0; start < dispatches.length; start += OPS_PER_COMMAND_BUFFER) {
        const end = Math.min(dispatches.length, start + OPS_PER_COMMAND_BUFFER);
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        for (let k = start; k < end; k++) {
          const d = dispatches[k]!;
          pass.setPipeline(d.pipeline);
          pass.setBindGroup(0, d.bindGroup);
          pass.dispatchWorkgroups(d.wgX, d.wgY, d.wgZ);
        }
        pass.end();

        if (end === dispatches.length) {
          encoder.copyBufferToBuffer(rawOutputBuf, 0, readbackBuf, 0, ioBytes);
        }
        device.queue.submit([encoder.finish()]);

        if (
          end < dispatches.length &&
          end % SYNC_EVERY_DISPATCHES === 0 &&
          typeof device.queue.onSubmittedWorkDone === 'function'
        ) {
          await device.queue.onSubmittedWorkDone();
          if (disposed || deviceLost) {
            throw new Error(
              disposed
                ? 'GpuUnet engine disposed during inference.'
                : `WebGPU device lost: ${deviceLostMessage ?? 'unknown'}`
            );
          }
        }
      }

      await readbackBuf.mapAsync(GPUMAP_MODE_READ, 0, ioBytes);
      try {
        const mapped = readbackBuf.getMappedRange(0, ioBytes);
        return new Float32Array(mapped.slice(0));
      } finally {
        readbackBuf.unmap();
      }
    };

    const engine: GpuUnetEngine = {
      precision,
      dimF: plan.dimF,
      dimT: plan.dimT,
      opCount: dispatches.length,
      poolSlotCount: poolBuffers.length,
      estimatedActivationBytes: plan.totalPoolElements * bytesPerElem,
      isDeviceLost: () => deviceLost,
      getDeviceLostMessage: () => deviceLostMessage,
      run(specIn: Float32Array): Promise<Float32Array> {
        const runPromise = gpuQueueTail.then(() => executeOnGpu(specIn));
        gpuQueueTail = runPromise.then(
          () => undefined,
          () => undefined
        );
        return runPromise;
      },
      dispose(): void {
        if (disposed) return;
        disposed = true;
        destroyAll();
        if (ownsDevice) {
          try {
            device.destroy?.();
          } catch {
            // Ignore device destroy errors.
          }
        }
      },
    };

    return engine;
  } catch (err) {
    if (hasErrorScope) {
      await device.popErrorScope!().catch(() => null);
    }
    console.warn('[MikroFun] GpuUnet initialization error:', err);
    destroyAll();
    return null;
  }
}

/**
 * Probe `navigator.gpu`, request a standalone WebGPU device (with native `shader-f16` when
 * advertised by the adapter, falling back automatically to `f32`), and build `GpuUnetEngine`.
 * Loads **ZERO** ONNX Runtime JS or WASM.
 */
export async function createGpuUnetFromNavigator(
  modelBytes: Uint8Array,
  dimT: number,
  navigatorOverride?: NavigatorGpuForUnet
): Promise<GpuUnetInitResult> {
  const nav =
    navigatorOverride ??
    (globalThis as unknown as { readonly navigator?: NavigatorGpuForUnet }).navigator;
  if (!nav?.gpu || typeof nav.gpu.requestAdapter !== 'function') {
    return { status: 'unsupported', diagnostic: 'WebGPU API unavailable in worker' };
  }

  let adapter: GpuUnetAdapterLike | null = null;
  try {
    adapter =
      (await nav.gpu.requestAdapter({ powerPreference: 'high-performance' })) ??
      (await nav.gpu.requestAdapter());
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return { status: 'unsupported', diagnostic: `GPU adapter error: ${msg}`.slice(0, 120) };
  }

  if (!adapter) {
    return { status: 'unsupported', diagnostic: 'No GPU adapter returned' };
  }

  const adapterHasF16 = Boolean(adapter.features?.has('shader-f16'));
  const desiredLimits: Record<string, number> = {};
  if (typeof adapter.limits?.maxStorageBufferBindingSize === 'number') {
    desiredLimits.maxStorageBufferBindingSize = Math.min(
      adapter.limits.maxStorageBufferBindingSize,
      256 * 1024 * 1024
    );
  }
  if (typeof adapter.limits?.maxBufferSize === 'number') {
    desiredLimits.maxBufferSize = Math.min(adapter.limits.maxBufferSize, 256 * 1024 * 1024);
  }

  let device: GpuUnetDeviceLike | null = null;
  let precision: GpuUnetPrecision = 'f32';

  if (adapterHasF16) {
    try {
      device = await adapter.requestDevice({
        requiredFeatures: ['shader-f16'],
        ...(Object.keys(desiredLimits).length > 0 ? { requiredLimits: desiredLimits } : {}),
      });
      precision = 'f16';
    } catch {
      // Fall through to pure f32 device request.
      device = null;
    }
  }

  if (!device) {
    try {
      device = await adapter.requestDevice(
        Object.keys(desiredLimits).length > 0 ? { requiredLimits: desiredLimits } : undefined
      );
      precision = 'f32';
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      return { status: 'unsupported', diagnostic: `WebGPU device request failed: ${msg}`.slice(0, 120) };
    }
  }

  const engine = await createGpuUnet(device, modelBytes, dimT, precision, true);
  if (!engine) {
    // If f16 shader compilation failed on a quirky mobile driver, retry once in pure f32!
    if (precision === 'f16') {
      try {
        device.destroy?.();
      } catch {
        // Ignore cleanup errors.
      }
      try {
        const f32Device = await adapter.requestDevice(
          Object.keys(desiredLimits).length > 0 ? { requiredLimits: desiredLimits } : undefined
        );
        const f32Engine = await createGpuUnet(f32Device, modelBytes, dimT, 'f32', true);
        if (f32Engine) {
          return { status: 'ok', engine: f32Engine, precision: 'f32' };
        }
        f32Device.destroy?.();
      } catch {
        // Fall through to unsupported return.
      }
    } else {
      try {
        device.destroy?.();
      } catch {
        // Ignore cleanup errors.
      }
    }
    return {
      status: 'unsupported',
      diagnostic: 'Custom GPU engine unsupported for this model or driver',
    };
  }

  return { status: 'ok', engine, precision };
}
