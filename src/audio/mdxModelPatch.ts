/**
 * In-place ONNX protobuf dimension patcher for `UVR-MDX-NET-Voc_FT.onnx` /
 * `UVR-MDX-NET-Karaoke` models.
 *
 * The exported MDX-NET ONNX graph is fully convolutional across the time axis (`dim_t`)
 * and stores only two hardcoded `[..., 3072, 256]` `TensorShapeProto` declarations (model
 * input and output ValueInfo). Each `[3072, 256]` pair appears as the 10-byte protobuf
 * sequence:
 *   `0a 03 08 80 18` (`dim_value: 3072`) + `0a 03 08 80 02` (`dim_value: 256`)
 *
 * Rewriting the 2-byte varint at offset `+8` in-place to an overlong 2-byte varint for
 * `frames = 64` (`c0 00`) preserves exact protobuf submessage lengths (zero byte shifts)
 * while cutting ONNX Runtime's UNet activation memory ~4x (~1.18 GB -> ~376 MB on iPhone).
 */

import { MDX_DIM_T } from './mdxStft';

/** Exact 10-byte protobuf signature for `[dim_value: 3072, dim_value: 256]` in MDX ONNX models. */
export const MDX_SHAPE_DIM_PATTERN: readonly number[] = [
  0x0a, 0x03, 0x08, 0x80, 0x18, // TensorShapeProto.Dimension { dim_value: 3072 }
  0x0a, 0x03, 0x08, 0x80, 0x02, // TensorShapeProto.Dimension { dim_value: 256 }
];

const EXPECTED_MATCH_COUNT = 2;
const MAX_TWO_BYTE_VARINT = 16383; // (0x7f << 7) | 0x7f

/**
 * Patch the two `[3072, 256]` protobuf tensor shape declarations in an MDX ONNX model buffer
 * in-place to `[3072, frames]`.
 *
 * Returns `frames` when both expected declarations were found and patched, or `256`
 * (`MDX_DIM_T`) without modifying `modelBytes` if `frames === 256`, `frames` is out of range,
 * or the buffer does not match the expected 2-occurrence MDX-NET model layout.
 */
export function setMdxModelFrames(modelBytes: Uint8Array, frames: number): number {
  if (
    frames === MDX_DIM_T ||
    !Number.isInteger(frames) ||
    frames < 1 ||
    frames > MAX_TWO_BYTE_VARINT
  ) {
    return MDX_DIM_T;
  }

  const patternLen = MDX_SHAPE_DIM_PATTERN.length;
  const limit = modelBytes.byteLength - patternLen;
  if (limit < 0) {
    return MDX_DIM_T;
  }

  const matchOffsets: number[] = [];
  for (let i = 0; i <= limit; i++) {
    if (
      modelBytes[i] === 0x0a &&
      modelBytes[i + 1] === 0x03 &&
      modelBytes[i + 2] === 0x08 &&
      modelBytes[i + 3] === 0x80 &&
      modelBytes[i + 4] === 0x18 &&
      modelBytes[i + 5] === 0x0a &&
      modelBytes[i + 6] === 0x03 &&
      modelBytes[i + 7] === 0x08 &&
      modelBytes[i + 8] === 0x80 &&
      modelBytes[i + 9] === 0x02
    ) {
      matchOffsets.push(i);
      if (matchOffsets.length > EXPECTED_MATCH_COUNT) {
        return MDX_DIM_T;
      }
      i += patternLen - 1;
    }
  }

  if (matchOffsets.length !== EXPECTED_MATCH_COUNT) {
    return MDX_DIM_T;
  }

  // Encode `frames` as an exact 2-byte protobuf varint (overlong when frames < 128, e.g. 64 -> 0xc0 0x00)
  // so enclosing Dimension / TensorShapeProto / GraphProto lengths remain byte-identical.
  const lowByte = (frames & 0x7f) | 0x80;
  const highByte = (frames >> 7) & 0x7f;

  for (const offset of matchOffsets) {
    modelBytes[offset + 8] = lowByte;
    modelBytes[offset + 9] = highByte;
  }

  return frames;
}
