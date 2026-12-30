/**
 * Zero-dependency ONNX Protobuf wire decoder, weight extractor, BatchNormalization
 * folding utilities, and IEEE-754 `f32 <-> f16` packing helpers for pure-WebGPU inference.
 *
 * Parses standard ONNX `ModelProto -> GraphProto` directly from a `Uint8Array` using
 * zero-copy `subarray` slices into the source buffer (`raw_data` field 9).
 */

/** ONNX TensorProto.DataType enum constants used by neural audio models. */
export const ONNX_DTYPE_FLOAT = 1;
export const ONNX_DTYPE_INT32 = 6;
export const ONNX_DTYPE_INT64 = 7;
export const ONNX_DTYPE_FLOAT16 = 10;
export const ONNX_DTYPE_DOUBLE = 11;

/** Parsed ONNX tensor initializer (zero-copy byte view when stored in `raw_data`). */
export interface OnnxTensor {
  readonly name: string;
  readonly dataType: number;
  readonly dims: readonly number[];
  readonly rawBytes: Uint8Array;
}

/** Parsed ONNX `AttributeProto` value. */
export type OnnxAttributeValue =
  | number
  | string
  | readonly number[]
  | OnnxTensor;

/** Parsed ONNX `NodeProto`. */
export interface OnnxNode {
  readonly opType: string;
  readonly name: string;
  readonly inputs: readonly string[];
  readonly outputs: readonly string[];
  readonly attributes: Readonly<Record<string, OnnxAttributeValue>>;
}

/** Parsed ONNX `ValueInfoProto` (graph input / output tensor descriptor). */
export interface OnnxValueInfo {
  readonly name: string;
  readonly dims: readonly (number | string)[];
}

/** Parsed ONNX `GraphProto` extracted from an ONNX `ModelProto`. */
export interface OnnxGraph {
  readonly name: string;
  readonly irVersion: number;
  readonly producerName: string;
  readonly inputs: readonly OnnxValueInfo[];
  readonly outputs: readonly OnnxValueInfo[];
  readonly nodes: readonly OnnxNode[];
  readonly initializers: ReadonlyMap<string, OnnxTensor>;
}

/** Affine parameters (`y = scale * x + bias`) equivalent to an ONNX `BatchNormalization` op. */
export interface BatchNormAffine {
  readonly scale: Float32Array;
  readonly bias: Float32Array;
}

const textDecoder = new TextDecoder('utf-8');

function decodeUtf8(bytes: Uint8Array): string {
  return textDecoder.decode(bytes);
}

/** Read a little-endian float32 from `bytes` at `offset` (works regardless of alignment). */
function readFloat32LE(bytes: Uint8Array, offset: number): number {
  const view = new DataView(bytes.buffer, bytes.byteOffset + offset, 4);
  return view.getFloat32(0, true);
}

/**
 * Low-level Protobuf binary wire reader operating on a slice `[start, end)` of `Uint8Array`.
 * Handles all standard protobuf wire types (0=varint, 1=64-bit, 2=length-delimited, 5=32-bit).
 */
class ProtobufReader {
  private readonly buf: Uint8Array;
  private pos: number;
  private readonly end: number;

  constructor(buf: Uint8Array, start: number = 0, end: number = buf.byteLength) {
    this.buf = buf;
    this.pos = start;
    this.end = end;
  }

  hasMore(): boolean {
    return this.pos < this.end;
  }

  readVarint(): number {
    let low = 0;
    let high = 0;
    let shift = 0;

    while (this.pos < this.end) {
      const byte = this.buf[this.pos++] ?? 0;
      const chunk = byte & 0x7f;
      if (shift < 28) {
        low |= chunk << shift;
      } else if (shift === 28) {
        low |= (chunk & 0x0f) << 28;
        high |= chunk >>> 4;
      } else {
        high |= chunk << (shift - 32);
      }
      if ((byte & 0x80) === 0) {
        // Reconstruct signed 64-bit integer when top bit of 64-bit two's complement is set (e.g. -1).
        if (high === 0xffffffff && low < 0) {
          return low;
        }
        return (high >>> 0) * 0x100000000 + (low >>> 0);
      }
      shift += 7;
      if (shift > 63) {
        throw new Error('Malformed protobuf varint (> 10 bytes).');
      }
    }
    throw new Error('Unexpected EOF while reading protobuf varint.');
  }

  readTag(): { readonly fieldNumber: number; readonly wireType: number } {
    const tag = this.readVarint();
    return {
      fieldNumber: tag >>> 3,
      wireType: tag & 7,
    };
  }

  readBytes(): Uint8Array {
    const len = this.readVarint();
    if (len < 0 || this.pos + len > this.end) {
      throw new Error(`Malformed protobuf length-delimited field (${len} bytes).`);
    }
    const slice = this.buf.subarray(this.pos, this.pos + len);
    this.pos += len;
    return slice;
  }

  readFixed32Float(): number {
    if (this.pos + 4 > this.end) {
      throw new Error('Unexpected EOF while reading protobuf fixed32.');
    }
    const val = readFloat32LE(this.buf, this.pos);
    this.pos += 4;
    return val;
  }

  skipField(wireType: number): void {
    if (wireType === 0) {
      this.readVarint();
    } else if (wireType === 1) {
      this.pos += 8;
    } else if (wireType === 2) {
      const len = this.readVarint();
      this.pos += len;
    } else if (wireType === 5) {
      this.pos += 4;
    } else {
      throw new Error(`Unsupported protobuf wire type: ${wireType}.`);
    }
    if (this.pos > this.end) {
      throw new Error('Protobuf skip exceeded message boundary.');
    }
  }
}

function parseTensorProto(bytes: Uint8Array): OnnxTensor {
  const reader = new ProtobufReader(bytes);
  const dims: number[] = [];
  let dataType = 0;
  let name = '';
  let rawBytes: Uint8Array | null = null;
  const floatData: number[] = [];
  const int64Data: number[] = [];

  while (reader.hasMore()) {
    const { fieldNumber, wireType } = reader.readTag();
    if (fieldNumber === 1) {
      // dims (repeated int64, packed or unpacked)
      if (wireType === 2) {
        const sub = new ProtobufReader(reader.readBytes());
        while (sub.hasMore()) {
          dims.push(sub.readVarint());
        }
      } else {
        dims.push(reader.readVarint());
      }
    } else if (fieldNumber === 2 && wireType === 0) {
      dataType = reader.readVarint();
    } else if (fieldNumber === 4) {
      // float_data (repeated float, packed or unpacked)
      if (wireType === 2) {
        const packed = reader.readBytes();
        for (let off = 0; off + 4 <= packed.byteLength; off += 4) {
          floatData.push(readFloat32LE(packed, off));
        }
      } else {
        floatData.push(reader.readFixed32Float());
      }
    } else if (fieldNumber === 7) {
      // int64_data (repeated int64, packed or unpacked)
      if (wireType === 2) {
        const sub = new ProtobufReader(reader.readBytes());
        while (sub.hasMore()) {
          int64Data.push(sub.readVarint());
        }
      } else {
        int64Data.push(reader.readVarint());
      }
    } else if (fieldNumber === 8 && wireType === 2) {
      name = decodeUtf8(reader.readBytes());
    } else if (fieldNumber === 9 && wireType === 2) {
      // Zero-copy subarray into the original model Uint8Array!
      rawBytes = reader.readBytes();
    } else {
      reader.skipField(wireType);
    }
  }

  if (!rawBytes) {
    if (floatData.length > 0) {
      const f32 = Float32Array.from(floatData);
      rawBytes = new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength);
    } else if (int64Data.length > 0) {
      const buf = new ArrayBuffer(int64Data.length * 8);
      const view = new DataView(buf);
      for (let i = 0; i < int64Data.length; i++) {
        view.setBigInt64(i * 8, BigInt(Math.trunc(int64Data[i] ?? 0)), true);
      }
      rawBytes = new Uint8Array(buf);
    } else {
      rawBytes = new Uint8Array(0);
    }
  }

  return { name, dataType, dims, rawBytes };
}

function parseAttributeProto(bytes: Uint8Array): {
  readonly name: string;
  readonly value: OnnxAttributeValue | undefined;
} {
  const reader = new ProtobufReader(bytes);
  let name = '';
  let scalarVal: OnnxAttributeValue | undefined;
  const floats: number[] = [];
  const ints: number[] = [];

  while (reader.hasMore()) {
    const { fieldNumber, wireType } = reader.readTag();
    if (fieldNumber === 1 && wireType === 2) {
      name = decodeUtf8(reader.readBytes());
    } else if (fieldNumber === 2 && wireType === 5) {
      scalarVal = reader.readFixed32Float();
    } else if (fieldNumber === 3 && wireType === 0) {
      scalarVal = reader.readVarint();
    } else if (fieldNumber === 4 && wireType === 2) {
      scalarVal = decodeUtf8(reader.readBytes());
    } else if (fieldNumber === 5 && wireType === 2) {
      scalarVal = parseTensorProto(reader.readBytes());
    } else if (fieldNumber === 7) {
      // floats (repeated float)
      if (wireType === 2) {
        const packed = reader.readBytes();
        for (let off = 0; off + 4 <= packed.byteLength; off += 4) {
          floats.push(readFloat32LE(packed, off));
        }
      } else if (wireType === 5) {
        floats.push(reader.readFixed32Float());
      } else {
        reader.skipField(wireType);
      }
    } else if (fieldNumber === 8) {
      // ints (repeated int64)
      if (wireType === 2) {
        const sub = new ProtobufReader(reader.readBytes());
        while (sub.hasMore()) {
          ints.push(sub.readVarint());
        }
      } else if (wireType === 0) {
        ints.push(reader.readVarint());
      } else {
        reader.skipField(wireType);
      }
    } else {
      reader.skipField(wireType);
    }
  }

  const value: OnnxAttributeValue | undefined =
    ints.length > 0 ? ints : floats.length > 0 ? floats : scalarVal;
  return { name, value };
}

function parseNodeProto(bytes: Uint8Array): OnnxNode {
  const reader = new ProtobufReader(bytes);
  const inputs: string[] = [];
  const outputs: string[] = [];
  let name = '';
  let opType = '';
  const attributes: Record<string, OnnxAttributeValue> = {};

  while (reader.hasMore()) {
    const { fieldNumber, wireType } = reader.readTag();
    if (fieldNumber === 1 && wireType === 2) {
      inputs.push(decodeUtf8(reader.readBytes()));
    } else if (fieldNumber === 2 && wireType === 2) {
      outputs.push(decodeUtf8(reader.readBytes()));
    } else if (fieldNumber === 3 && wireType === 2) {
      name = decodeUtf8(reader.readBytes());
    } else if (fieldNumber === 4 && wireType === 2) {
      opType = decodeUtf8(reader.readBytes());
    } else if (fieldNumber === 5 && wireType === 2) {
      const attr = parseAttributeProto(reader.readBytes());
      if (attr.name && attr.value !== undefined) {
        attributes[attr.name] = attr.value;
      }
    } else {
      reader.skipField(wireType);
    }
  }

  return { opType, name, inputs, outputs, attributes };
}

function parseDimensionProto(bytes: Uint8Array): number | string {
  const reader = new ProtobufReader(bytes);
  while (reader.hasMore()) {
    const { fieldNumber, wireType } = reader.readTag();
    if (fieldNumber === 1 && wireType === 0) {
      return reader.readVarint();
    }
    if (fieldNumber === 2 && wireType === 2) {
      return decodeUtf8(reader.readBytes());
    }
    reader.skipField(wireType);
  }
  return -1;
}

function parseValueInfoProto(bytes: Uint8Array): OnnxValueInfo {
  const reader = new ProtobufReader(bytes);
  let name = '';
  const dims: (number | string)[] = [];

  while (reader.hasMore()) {
    const { fieldNumber, wireType } = reader.readTag();
    if (fieldNumber === 1 && wireType === 2) {
      name = decodeUtf8(reader.readBytes());
    } else if (fieldNumber === 2 && wireType === 2) {
      // TypeProto -> field 1 tensor_type -> field 2 shape -> field 1 dim
      const typeReader = new ProtobufReader(reader.readBytes());
      while (typeReader.hasMore()) {
        const tf = typeReader.readTag();
        if (tf.fieldNumber === 1 && tf.wireType === 2) {
          const tensorTypeReader = new ProtobufReader(typeReader.readBytes());
          while (tensorTypeReader.hasMore()) {
            const ttf = tensorTypeReader.readTag();
            if (ttf.fieldNumber === 2 && ttf.wireType === 2) {
              const shapeReader = new ProtobufReader(tensorTypeReader.readBytes());
              while (shapeReader.hasMore()) {
                const sf = shapeReader.readTag();
                if (sf.fieldNumber === 1 && sf.wireType === 2) {
                  dims.push(parseDimensionProto(shapeReader.readBytes()));
                } else {
                  shapeReader.skipField(sf.wireType);
                }
              }
            } else {
              tensorTypeReader.skipField(ttf.wireType);
            }
          }
        } else {
          typeReader.skipField(tf.wireType);
        }
      }
    } else {
      reader.skipField(wireType);
    }
  }

  return { name, dims };
}

function parseGraphProto(
  bytes: Uint8Array,
  irVersion: number,
  producerName: string
): OnnxGraph {
  const reader = new ProtobufReader(bytes);
  let name = '';
  const nodes: OnnxNode[] = [];
  const initializers = new Map<string, OnnxTensor>();
  const inputs: OnnxValueInfo[] = [];
  const outputs: OnnxValueInfo[] = [];

  while (reader.hasMore()) {
    const { fieldNumber, wireType } = reader.readTag();
    if (fieldNumber === 1 && wireType === 2) {
      nodes.push(parseNodeProto(reader.readBytes()));
    } else if (fieldNumber === 2 && wireType === 2) {
      name = decodeUtf8(reader.readBytes());
    } else if (fieldNumber === 5 && wireType === 2) {
      const tensor = parseTensorProto(reader.readBytes());
      if (tensor.name) {
        initializers.set(tensor.name, tensor);
      }
    } else if (fieldNumber === 11 && wireType === 2) {
      inputs.push(parseValueInfoProto(reader.readBytes()));
    } else if (fieldNumber === 12 && wireType === 2) {
      outputs.push(parseValueInfoProto(reader.readBytes()));
    } else {
      reader.skipField(wireType);
    }
  }

  return {
    name,
    irVersion,
    producerName,
    inputs,
    outputs,
    nodes,
    initializers,
  };
}

/**
 * Decode an ONNX `ModelProto` binary into a structured `OnnxGraph` with zero-copy
 * `Uint8Array` views into `modelBytes` for every `raw_data` initializer.
 */
export function parseOnnxModel(modelBytes: Uint8Array): OnnxGraph {
  const reader = new ProtobufReader(modelBytes);
  let irVersion = 0;
  let producerName = '';
  let graphBytes: Uint8Array | null = null;

  while (reader.hasMore()) {
    const { fieldNumber, wireType } = reader.readTag();
    if (fieldNumber === 1 && wireType === 0) {
      irVersion = reader.readVarint();
    } else if (fieldNumber === 2 && wireType === 2) {
      producerName = decodeUtf8(reader.readBytes());
    } else if (fieldNumber === 7 && wireType === 2) {
      graphBytes = reader.readBytes();
    } else {
      reader.skipField(wireType);
    }
  }

  if (!graphBytes) {
    throw new Error('Invalid ONNX ModelProto: missing GraphProto (field 7).');
  }
  return parseGraphProto(graphBytes, irVersion, producerName);
}

/**
 * Return a `Float32Array` view of an ONNX `FLOAT` (or decoded `FLOAT16`) initializer tensor.
 * Uses a zero-copy typed-array view whenever `rawBytes.byteOffset` is 4-byte aligned,
 * or copies into an aligned buffer otherwise.
 */
export function getTensorFloat32(tensor: OnnxTensor): Float32Array {
  const elemCount = tensor.dims.reduce((acc, d) => acc * d, 1);
  if (tensor.dataType === ONNX_DTYPE_FLOAT) {
    const expectedBytes = elemCount * 4;
    if (tensor.rawBytes.byteLength < expectedBytes) {
      throw new Error(
        `ONNX float32 tensor '${tensor.name}' truncated (${tensor.rawBytes.byteLength} < ${expectedBytes} bytes).`
      );
    }
    if (tensor.rawBytes.byteOffset % 4 === 0) {
      return new Float32Array(tensor.rawBytes.buffer, tensor.rawBytes.byteOffset, elemCount);
    }
    const aligned = new Uint8Array(expectedBytes);
    aligned.set(tensor.rawBytes.subarray(0, expectedBytes));
    return new Float32Array(aligned.buffer);
  }

  if (tensor.dataType === ONNX_DTYPE_FLOAT16) {
    const expectedBytes = elemCount * 2;
    if (tensor.rawBytes.byteLength < expectedBytes) {
      throw new Error(
        `ONNX float16 tensor '${tensor.name}' truncated (${tensor.rawBytes.byteLength} < ${expectedBytes} bytes).`
      );
    }
    const out = new Float32Array(elemCount);
    const view = new DataView(tensor.rawBytes.buffer, tensor.rawBytes.byteOffset, expectedBytes);
    for (let i = 0; i < elemCount; i++) {
      out[i] = float16BitsToFloat32(view.getUint16(i * 2, true));
    }
    return out;
  }

  throw new Error(`Unsupported ONNX tensor dtype (${tensor.dataType}) for '${tensor.name}'.`);
}

/**
 * Convert `BatchNormalization(gamma, beta, mean, variance, epsilon)` into per-channel
 * affine coefficients `y[c] = scale[c] * x[c] + bias[c]`.
 */
export function computeBatchNormAffine(
  gamma: Float32Array,
  beta: Float32Array,
  runningMean: Float32Array,
  runningVar: Float32Array,
  epsilon: number = 1e-5
): BatchNormAffine {
  const channels = gamma.length;
  const scale = new Float32Array(channels);
  const bias = new Float32Array(channels);

  for (let c = 0; c < channels; c++) {
    const g = gamma[c] ?? 1;
    const b = beta[c] ?? 0;
    const mean = runningMean[c] ?? 0;
    const variance = runningVar[c] ?? 1;
    const invStd = g / Math.sqrt(variance + epsilon);
    scale[c] = invStd;
    bias[c] = b - mean * invStd;
  }

  return { scale, bias };
}

/**
 * Fold a following `BatchNormalization` affine transform directly into `Conv` or `ConvTranspose`
 * weights and bias at load time so zero runtime BN pass is needed.
 *
 * - `Conv` weight shape: `[Cout, Cin, kH, kW]`
 * - `ConvTranspose` weight shape: `[Cin, Cout, kH, kW]`
 */
export function fuseBatchNormIntoConvWeights(
  weight: Float32Array,
  bias: Float32Array | null,
  cin: number,
  cout: number,
  kH: number,
  kW: number,
  bn: BatchNormAffine,
  isConvTranspose: boolean
): { readonly weight: Float32Array; readonly bias: Float32Array } {
  const fusedWeight = new Float32Array(weight.length);
  const fusedBias = new Float32Array(cout);
  const kernelArea = kH * kW;

  for (let oc = 0; oc < cout; oc++) {
    const s = bn.scale[oc] ?? 1;
    const b = bn.bias[oc] ?? 0;
    const origBias = bias ? (bias[oc] ?? 0) : 0;
    fusedBias[oc] = origBias * s + b;
  }

  if (!isConvTranspose) {
    // Conv layout: [oc, ic, kh, kw]
    const ocStride = cin * kernelArea;
    for (let oc = 0; oc < cout; oc++) {
      const s = bn.scale[oc] ?? 1;
      const base = oc * ocStride;
      for (let i = 0; i < ocStride; i++) {
        fusedWeight[base + i] = (weight[base + i] ?? 0) * s;
      }
    }
  } else {
    // ConvTranspose layout: [ic, oc, kh, kw]
    const icStride = cout * kernelArea;
    for (let ic = 0; ic < cin; ic++) {
      const icBase = ic * icStride;
      for (let oc = 0; oc < cout; oc++) {
        const s = bn.scale[oc] ?? 1;
        const base = icBase + oc * kernelArea;
        for (let k = 0; k < kernelArea; k++) {
          fusedWeight[base + k] = (weight[base + k] ?? 0) * s;
        }
      }
    }
  }

  return { weight: fusedWeight, bias: fusedBias };
}

const f32Scratch = new Float32Array(1);
const u32Scratch = new Uint32Array(f32Scratch.buffer);

/** Convert a JavaScript number (`f32`) into IEEE-754 binary16 (`u16`) with round-to-nearest-even and overflow clamp. */
export function float32ToFloat16Bits(value: number): number {
  if (!Number.isFinite(value)) {
    if (Number.isNaN(value)) return 0;
    return value < 0 ? 0xfbff : 0x7bff; // clamp +/-Inf to +/-65504
  }
  const clamped = value > 65504 ? 65504 : value < -65504 ? -65504 : value;
  f32Scratch[0] = clamped;
  const bits = u32Scratch[0] ?? 0;

  const sign = (bits >>> 16) & 0x8000;
  const exp = (bits >>> 23) & 0xff;
  const mant = bits & 0x7fffff;

  if (exp === 0) {
    return sign;
  }

  const unbiased = exp - 127;
  if (unbiased < -24) {
    return sign;
  }
  if (unbiased < -14) {
    // Subnormal f16
    const fullMant = 0x800000 | mant;
    const shift = -14 - unbiased + 13;
    const halfMant = fullMant >>> shift;
    const rem = fullMant & ((1 << shift) - 1);
    const half = 1 << (shift - 1);
    const round = rem > half || (rem === half && (halfMant & 1) === 1) ? 1 : 0;
    return sign | (halfMant + round);
  }

  const hExp = unbiased + 15;
  const rem = mant & 0x1fff;
  let hMant = mant >>> 13;
  if (rem > 0x1000 || (rem === 0x1000 && (hMant & 1) === 1)) {
    hMant += 1;
    if (hMant === 0x400) {
      hMant = 0;
      const nextExp = hExp + 1;
      if (nextExp >= 31) {
        return sign | 0x7bff;
      }
      return sign | (nextExp << 10);
    }
  }
  return sign | (hExp << 10) | hMant;
}

/** Decode an IEEE-754 binary16 (`u16`) bit pattern back to an exact JS number (`f32`). */
export function float16BitsToFloat32(bits: number): number {
  const sign = (bits & 0x8000) !== 0 ? -1 : 1;
  const exp = (bits >>> 10) & 0x1f;
  const mant = bits & 0x3ff;

  if (exp === 0) {
    return mant === 0 ? (sign < 0 ? -0 : 0) : sign * Math.pow(2, -24) * mant;
  }
  if (exp === 31) {
    return mant === 0 ? sign * Infinity : Number.NaN;
  }
  return sign * Math.pow(2, exp - 15) * (1 + mant / 1024);
}

/** Pack a `Float32Array` into an IEEE-754 `f16` `Uint16Array` for `shader-f16` WebGPU buffers. */
export function packFloat32ToFloat16Array(src: Float32Array): Uint16Array {
  const out = new Uint16Array(src.length);
  for (let i = 0; i < src.length; i++) {
    out[i] = float32ToFloat16Bits(src[i] ?? 0);
  }
  return out;
}
