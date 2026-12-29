/**
 * Zero-dependency browser local audio file decoder, ID3v2/v1 metadata parser,
 * deterministic SHA-256 song ID generator, and COLA-compatible chunk slicer.
 *
 * Supports MP3 and all browser-native decoded formats (WAV, M4A, AAC, OGG, FLAC,
 * OPUS, WebM) using built-in `AudioContext.decodeAudioData` with zero extra bundle bloat.
 */

import type { AudioChunk, SeparationModelId } from '../types/karaoke';
import {
  MDX_CHUNK_SIZE,
  MDX_DIM_T,
  MDX_SAMPLE_RATE,
  MDX_SHORT_DIM_T,
  MDX_TRIM,
  resampleStereo,
} from './mdxStft';

/** Maximum embedded cover artwork size (512 KB) kept as a data URL. */
const MAX_ARTWORK_BYTES = 512 * 1024;

/** MDX-native single-pass chunk size (253,440 samples = 5.747 s @ 44.1 kHz so `paddedTotal === MDX_CHUNK_SIZE`). */
const MDX_SINGLE_PASS_CHUNK_SEC = (MDX_CHUNK_SIZE - 2 * MDX_TRIM) / MDX_SAMPLE_RATE;
/** Compact mobile chunk duration (~4.5 s) when running 64-frame patched MDX so per-chunk buffers stay tiny on phones. */
const MDX_SHORT_CHUNK_SEC = 4.5;
const MDX_SINGLE_PASS_OVERLAP_SEC = 0.5;

/** Supported file extensions when `File.type` is empty or generic. */
const SUPPORTED_AUDIO_EXTENSIONS = new Set([
  'mp3',
  'wav',
  'm4a',
  'aac',
  'ogg',
  'flac',
  'opus',
  'webm',
]);

/** Safe raster image MIME types permitted for embedded ID3 artwork data URLs. */
const ALLOWED_ARTWORK_MIMES = new Set([
  'image/jpeg',
  'image/png',
  'image/webp',
  'image/gif',
]);

const BASE64_ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';

/** Metadata extracted from ID3v2 (v2.2 / v2.3 / v2.4) or ID3v1 tags. */
export interface ParsedAudioTags {
  readonly title?: string;
  readonly artist?: string;
  readonly album?: string;
  readonly artworkDataUrl?: string;
}

/** Compact PCM channel buffer (`Int16Array` cuts decoded audio RAM in half vs `Float32Array` at 96 dB CD SNR). */
export type PcmChannelBuffer = Float32Array | Int16Array;

/** Decoded stereo PCM and metadata for a user-uploaded local audio file. */
export interface DecodedLocalAudio {
  readonly songId: string;
  readonly fileName: string;
  readonly sampleRate: number;
  readonly durationSec: number;
  readonly left: PcmChannelBuffer;
  readonly right: PcmChannelBuffer;
  readonly id3: ParsedAudioTags;
}

/** Sample index range for one lazily-extracted local audio chunk. */
export interface LocalChunkRange {
  readonly index: number;
  readonly startSample: number;
  readonly endSample: number;
}

/** Model-aware lazy chunking plan avoiding upfront multi-chunk PCM copies on low-RAM mobile browsers. */
export interface LocalChunkPlan {
  readonly chunkDurationSec: number;
  readonly overlapSec: number;
  readonly targetSampleRate: number;
  readonly ranges: readonly LocalChunkRange[];
  readonly totalChunks: number;
}

interface AudioContextConstructorLike {
  new (options?: AudioContextOptions): AudioContext;
}

interface GlobalWithWebkitAudio {
  readonly AudioContext?: AudioContextConstructorLike;
  readonly webkitAudioContext?: AudioContextConstructorLike;
}

/** Encode arbitrary bytes to Base64 without stack limits (works in browsers & Node). */
function bytesToBase64(bytes: Uint8Array): string {
  const parts: string[] = [];
  const len = bytes.length;
  for (let i = 0; i < len; i += 3) {
    const b0 = bytes[i] ?? 0;
    const hasB1 = i + 1 < len;
    const hasB2 = i + 2 < len;
    const b1 = hasB1 ? (bytes[i + 1] ?? 0) : 0;
    const b2 = hasB2 ? (bytes[i + 2] ?? 0) : 0;

    const triplet = (b0 << 16) | (b1 << 8) | b2;
    parts.push(
      BASE64_ALPHABET[(triplet >>> 18) & 0x3f] ?? '=',
      BASE64_ALPHABET[(triplet >>> 12) & 0x3f] ?? '=',
      hasB1 ? (BASE64_ALPHABET[(triplet >>> 6) & 0x3f] ?? '=') : '=',
      hasB2 ? (BASE64_ALPHABET[triplet & 0x3f] ?? '=') : '='
    );
  }
  return parts.join('');
}

/** Read a 4-byte ID3 synchsafe integer (7 bits per byte). */
function readSynchsafe32(bytes: Uint8Array, offset: number): number {
  const b0 = (bytes[offset] ?? 0) & 0x7f;
  const b1 = (bytes[offset + 1] ?? 0) & 0x7f;
  const b2 = (bytes[offset + 2] ?? 0) & 0x7f;
  const b3 = (bytes[offset + 3] ?? 0) & 0x7f;
  return (b0 << 21) | (b1 << 14) | (b2 << 7) | b3;
}

/** Read an unsigned 32-bit big-endian integer. */
function readUint32BE(bytes: Uint8Array, offset: number): number {
  return (
    (((bytes[offset] ?? 0) << 24) |
      ((bytes[offset + 1] ?? 0) << 16) |
      ((bytes[offset + 2] ?? 0) << 8) |
      (bytes[offset + 3] ?? 0)) >>>
    0
  );
}

/** Read an unsigned 24-bit big-endian integer (used by ID3v2.2 frames). */
function readUint24BE(bytes: Uint8Array, offset: number): number {
  return (
    ((bytes[offset] ?? 0) << 16) |
    ((bytes[offset + 1] ?? 0) << 8) |
    (bytes[offset + 2] ?? 0)
  );
}

/** Decode ASCII/Latin-1 bytes directly into a JS string. */
function decodeLatin1(bytes: Uint8Array): string {
  let out = '';
  const chunkSize = 0x4000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const slice = bytes.subarray(i, Math.min(bytes.length, i + chunkSize));
    out += String.fromCharCode(...slice);
  }
  return out;
}

/** Reverse ID3 unsynchronisation (`0xFF 0x00` -> `0xFF`). */
function undoUnsynchronisation(bytes: Uint8Array): Uint8Array {
  const out = new Uint8Array(bytes.length);
  let writeIdx = 0;
  for (let i = 0; i < bytes.length; i++) {
    const curr = bytes[i] ?? 0;
    out[writeIdx++] = curr;
    if (curr === 0xff && i + 1 < bytes.length && bytes[i + 1] === 0x00) {
      i += 1;
    }
  }
  return out.subarray(0, writeIdx);
}

/** Decode UTF-16 bytes with explicit endianness (using TextDecoder when available). */
function decodeUtf16(bytes: Uint8Array, littleEndian: boolean): string {
  const evenLen = bytes.length - (bytes.length % 2);
  if (evenLen <= 0) {
    return '';
  }
  const view = bytes.subarray(0, evenLen);
  try {
    return new TextDecoder(littleEndian ? 'utf-16le' : 'utf-16be').decode(view);
  } catch {
    let out = '';
    for (let i = 0; i < evenLen; i += 2) {
      const b0 = view[i] ?? 0;
      const b1 = view[i + 1] ?? 0;
      const codeUnit = littleEndian ? b0 | (b1 << 8) : (b0 << 8) | b1;
      out += String.fromCharCode(codeUnit);
    }
    return out;
  }
}

/** Decode an ID3v2 text payload according to its leading encoding byte (`0..3`). */
function decodeId3Text(encoding: number, payload: Uint8Array): string {
  if (payload.length === 0) {
    return '';
  }
  let raw: string;
  if (encoding === 0) {
    raw = decodeLatin1(payload);
  } else if (encoding === 1) {
    // UTF-16 with BOM (`FF FE` = LE, `FE FF` = BE)
    if (payload.length >= 2 && payload[0] === 0xff && payload[1] === 0xfe) {
      raw = decodeUtf16(payload.subarray(2), true);
    } else if (payload.length >= 2 && payload[0] === 0xfe && payload[1] === 0xff) {
      raw = decodeUtf16(payload.subarray(2), false);
    } else {
      raw = decodeUtf16(payload, true);
    }
  } else if (encoding === 2) {
    raw = decodeUtf16(payload, false);
  } else {
    try {
      raw = new TextDecoder('utf-8').decode(payload);
    } catch {
      raw = decodeLatin1(payload);
    }
  }
  // Strip embedded null terminators (e.g. multi-string frames or trailing padding) and trim.
  const nullIdx = raw.indexOf('\0');
  const firstSegment = nullIdx >= 0 ? raw.slice(0, nullIdx) : raw;
  return firstSegment.trim();
}

/** Find end of a null-terminated string starting at `start` according to ID3 encoding. */
function skipNullTerminatedString(bytes: Uint8Array, start: number, encoding: number): number {
  const isUtf16 = encoding === 1 || encoding === 2;
  if (isUtf16) {
    for (let i = start; i + 1 < bytes.length; i += 2) {
      if (bytes[i] === 0x00 && bytes[i + 1] === 0x00) {
        return i + 2;
      }
    }
    return bytes.length;
  }
  for (let i = start; i < bytes.length; i++) {
    if (bytes[i] === 0x00) {
      return i + 1;
    }
  }
  return bytes.length;
}

/** Sniff safe raster image MIME type from magic bytes when header MIME is missing or shorthand. */
function sniffImageMime(data: Uint8Array): string | null {
  if (data.length >= 3 && data[0] === 0xff && data[1] === 0xd8 && data[2] === 0xff) {
    return 'image/jpeg';
  }
  if (
    data.length >= 8 &&
    data[0] === 0x89 &&
    data[1] === 0x50 &&
    data[2] === 0x4e &&
    data[3] === 0x47
  ) {
    return 'image/png';
  }
  if (
    data.length >= 12 &&
    data[0] === 0x52 &&
    data[1] === 0x49 &&
    data[2] === 0x46 &&
    data[3] === 0x46 &&
    data[8] === 0x57 &&
    data[9] === 0x45 &&
    data[10] === 0x42 &&
    data[11] === 0x50
  ) {
    return 'image/webp';
  }
  if (data.length >= 6 && data[0] === 0x47 && data[1] === 0x49 && data[2] === 0x46 && data[3] === 0x38) {
    return 'image/gif';
  }
  return null;
}

function normalizeArtworkMime(rawMime: string, imageBytes: Uint8Array): string | null {
  const lower = rawMime.trim().toLowerCase();
  if (lower === 'image/jpg' || lower === 'jpg' || lower === 'jpeg') {
    return 'image/jpeg';
  }
  if (lower === 'png') {
    return 'image/png';
  }
  if (lower === 'gif') {
    return 'image/gif';
  }
  if (lower === 'webp') {
    return 'image/webp';
  }
  if (ALLOWED_ARTWORK_MIMES.has(lower)) {
    return lower;
  }
  return sniffImageMime(imageBytes);
}

/** Parse ID3v2.3/v2.4 `APIC` or ID3v2.2 `PIC` frame into a safe base64 data URL (<= 512 KB). */
function parseArtworkFrame(payload: Uint8Array, isV22: boolean): string | undefined {
  if (payload.length < 6) {
    return undefined;
  }
  const encoding = payload[0] ?? 0;
  let offset = 1;
  let rawMime = '';

  if (isV22) {
    if (offset + 3 > payload.length) {
      return undefined;
    }
    rawMime = decodeLatin1(payload.subarray(offset, offset + 3));
    offset += 3;
  } else {
    const mimeEnd = skipNullTerminatedString(payload, offset, 0);
    if (mimeEnd <= offset) {
      return undefined;
    }
    rawMime = decodeLatin1(payload.subarray(offset, mimeEnd - 1));
    offset = mimeEnd;
  }

  // Skip 1-byte picture type
  if (offset >= payload.length) {
    return undefined;
  }
  offset += 1;

  // Skip null-terminated description
  offset = skipNullTerminatedString(payload, offset, encoding);
  if (offset >= payload.length) {
    return undefined;
  }

  const imageBytes = payload.subarray(offset);
  if (imageBytes.length === 0 || imageBytes.length > MAX_ARTWORK_BYTES) {
    return undefined;
  }

  const safeMime = normalizeArtworkMime(rawMime, imageBytes);
  if (!safeMime) {
    return undefined;
  }
  return `data:${safeMime};base64,${bytesToBase64(imageBytes)}`;
}

/** Parse ID3v1 128-byte trailer (`TAG` + title/artist/album). */
function parseId3v1Trailer(bytes: Uint8Array): ParsedAudioTags {
  if (bytes.length < 128) {
    return {};
  }
  const base = bytes.length - 128;
  if (bytes[base] !== 0x54 || bytes[base + 1] !== 0x41 || bytes[base + 2] !== 0x47) {
    return {};
  }
  const readField = (start: number, length: number): string | undefined => {
    const raw = decodeLatin1(bytes.subarray(base + start, base + start + length));
    const nullIdx = raw.indexOf('\0');
    const clean = (nullIdx >= 0 ? raw.slice(0, nullIdx) : raw).trim();
    return clean.length > 0 ? clean : undefined;
  };

  const title = readField(3, 30);
  const artist = readField(33, 30);
  const album = readField(63, 30);
  return {
    ...(title !== undefined ? { title } : {}),
    ...(artist !== undefined ? { artist } : {}),
    ...(album !== undefined ? { album } : {}),
  };
}

/**
 * Pure-TypeScript parser for ID3v2.2 / ID3v2.3 / ID3v2.4 (`TIT2`/`TT2`, `TPE1`/`TP1`,
 * `TALB`/`TAL`, `APIC`/`PIC` capped at 512 KB) with ID3v1 fallback.
 *
 * Returns `{}` safely on non-ID3 audio formats (WAV, OGG, M4A, FLAC) or malformed bytes.
 */
export function parseId3Tags(bytes: Uint8Array): ParsedAudioTags {
  let title: string | undefined;
  let artist: string | undefined;
  let album: string | undefined;
  let artworkDataUrl: string | undefined;

  if (
    bytes.length >= 10 &&
    bytes[0] === 0x49 && // 'I'
    bytes[1] === 0x44 && // 'D'
    bytes[2] === 0x33 // '3'
  ) {
    const majorVersion = bytes[3] ?? 0;
    const flags = bytes[5] ?? 0;
    const tagSize = readSynchsafe32(bytes, 6);

    if ((majorVersion === 2 || majorVersion === 3 || majorVersion === 4) && tagSize > 0) {
      const tagEnd = Math.min(bytes.length, 10 + tagSize);
      const tagUnsync = (flags & 0x80) !== 0;
      const rawBody = bytes.subarray(10, tagEnd);
      const body = tagUnsync && majorVersion < 4 ? undoUnsynchronisation(rawBody) : rawBody;

      let offset = 0;

      // Skip optional extended header (ID3v2.3 / ID3v2.4)
      if ((flags & 0x40) !== 0 && majorVersion >= 3 && body.length >= 4) {
        if (majorVersion === 3) {
          const extSize = readUint32BE(body, 0);
          offset = Math.min(body.length, 4 + extSize);
        } else {
          const extSize = readSynchsafe32(body, 0);
          offset = Math.min(body.length, Math.max(4, extSize));
        }
      }

      const headerSize = majorVersion === 2 ? 6 : 10;

      while (offset + headerSize <= body.length) {
        // Padding starts with 0x00
        if (body[offset] === 0x00) {
          break;
        }

        let frameId: string;
        let frameSize: number;
        let frameFlags2 = 0;

        if (majorVersion === 2) {
          frameId = decodeLatin1(body.subarray(offset, offset + 3));
          frameSize = readUint24BE(body, offset + 3);
        } else {
          frameId = decodeLatin1(body.subarray(offset, offset + 4));
          if (majorVersion === 4) {
            const syncSize = readSynchsafe32(body, offset + 4);
            const rawSize = readUint32BE(body, offset + 4);
            // Guard against non-compliant v2.4 writers that store big-endian frame sizes
            const hasHighBit =
              ((body[offset + 4] ?? 0) & 0x80) !== 0 ||
              ((body[offset + 5] ?? 0) & 0x80) !== 0 ||
              ((body[offset + 6] ?? 0) & 0x80) !== 0 ||
              ((body[offset + 7] ?? 0) & 0x80) !== 0;
            frameSize = hasHighBit ? rawSize : syncSize;
          } else {
            frameSize = readUint32BE(body, offset + 4);
          }
          frameFlags2 = body[offset + 9] ?? 0;
        }

        offset += headerSize;

        if (frameSize <= 0 || offset + frameSize > body.length) {
          break;
        }

        let payload = body.subarray(offset, offset + frameSize);
        offset += frameSize;

        // Validate ASCII alphanumeric frame ID
        if (!/^[A-Z0-9]{3,4}$/.test(frameId)) {
          break;
        }

        if (majorVersion === 4) {
          const frameUnsync = (frameFlags2 & 0x02) !== 0 || tagUnsync;
          const hasDataLen = (frameFlags2 & 0x01) !== 0;
          if (hasDataLen && payload.length >= 4) {
            payload = payload.subarray(4);
          }
          if (frameUnsync) {
            payload = undoUnsynchronisation(payload);
          }
        }

        if (frameId === 'TIT2' || frameId === 'TT2') {
          if (!title && payload.length >= 2) {
            const text = decodeId3Text(payload[0] ?? 0, payload.subarray(1));
            if (text.length > 0) title = text;
          }
        } else if (frameId === 'TPE1' || frameId === 'TP1') {
          if (!artist && payload.length >= 2) {
            const text = decodeId3Text(payload[0] ?? 0, payload.subarray(1));
            if (text.length > 0) artist = text;
          }
        } else if (frameId === 'TALB' || frameId === 'TAL') {
          if (!album && payload.length >= 2) {
            const text = decodeId3Text(payload[0] ?? 0, payload.subarray(1));
            if (text.length > 0) album = text;
          }
        } else if ((frameId === 'APIC' || frameId === 'PIC') && !artworkDataUrl) {
          artworkDataUrl = parseArtworkFrame(payload, majorVersion === 2);
        }
      }
    }
  }

  // ID3v1 fallback for any missing text tags
  if (!title || !artist || !album) {
    const v1 = parseId3v1Trailer(bytes);
    if (!title && v1.title) title = v1.title;
    if (!artist && v1.artist) artist = v1.artist;
    if (!album && v1.album) album = v1.album;
  }

  return {
    ...(title !== undefined ? { title } : {}),
    ...(artist !== undefined ? { artist } : {}),
    ...(album !== undefined ? { album } : {}),
    ...(artworkDataUrl !== undefined ? { artworkDataUrl } : {}),
  };
}

/** Deterministic pure-JS FNV-1a 48-bit fallback when `crypto.subtle` is unavailable. */
function computeFnv1aHex12(bytes: Uint8Array): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x050c5d1f;
  for (let i = 0; i < bytes.length; i++) {
    const b = bytes[i] ?? 0;
    h1 ^= b;
    h1 = Math.imul(h1, 0x01000193) >>> 0;
    h2 ^= b ^ (i & 0xff);
    h2 = Math.imul(h2, 0x01000193) >>> 0;
  }
  const hex1 = h1.toString(16).padStart(8, '0');
  const hex2 = (h2 >>> 16).toString(16).padStart(4, '0');
  return `${hex1}${hex2}`;
}

/**
 * Compute a deterministic local song ID (`local-<12hex>`) from raw audio bytes via
 * `crypto.subtle.digest('SHA-256', ...)`, falling back to FNV-1a when `crypto.subtle` is unavailable.
 */
export async function computeLocalAudioSongId(bytes: Uint8Array): Promise<string> {
  const subtle = globalThis.crypto?.subtle;
  if (subtle) {
    try {
      const bufferForHash =
        bytes.buffer instanceof ArrayBuffer &&
        bytes.byteOffset === 0 &&
        bytes.byteLength === bytes.buffer.byteLength
          ? bytes.buffer
          : bytes.slice().buffer;
      const digest = await subtle.digest('SHA-256', bufferForHash);
      const hashBytes = new Uint8Array(digest);
      let hex = '';
      for (let i = 0; i < 6; i++) {
        hex += (hashBytes[i] ?? 0).toString(16).padStart(2, '0');
      }
      return `local-${hex}`;
    } catch {
      // Fall through to deterministic pure-JS FNV-1a fallback
    }
  }
  return `local-${computeFnv1aHex12(bytes)}`;
}

/**
 * Check whether a browser `File` is a supported local audio file by MIME type (`audio/*`)
 * or file extension (`.mp3`, `.wav`, `.m4a`, `.aac`, `.ogg`, `.flac`, `.opus`, `.webm`).
 */
export function isSupportedLocalAudioFile(file: File): boolean {
  const mime = (file.type || '').trim().toLowerCase();
  if (mime.startsWith('audio/')) {
    return true;
  }
  const name = (file.name || '').trim().toLowerCase();
  const dotIdx = name.lastIndexOf('.');
  if (dotIdx < 0 || dotIdx === name.length - 1) {
    return false;
  }
  const ext = name.slice(dotIdx + 1);
  return SUPPORTED_AUDIO_EXTENSIONS.has(ext);
}

/** Quantize normalized `[-1, 1]` Float32 audio into compact CD-quality 16-bit signed PCM (96 dB SNR, 50% RAM). */
function float32ToInt16(src: Float32Array): Int16Array {
  const out = new Int16Array(src.length);
  for (let i = 0; i < src.length; i++) {
    const v = src[i] ?? 0;
    const clamped = v < -1 ? -1 : v > 1 ? 1 : v;
    out[i] = clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);
  }
  return out;
}

/** Materialize a `[start, end)` channel slice as a standalone `Float32Array` (`Int16Array` unpacked at 1/32768). */
function sliceChannelToFloat32(src: PcmChannelBuffer, start: number, end: number): Float32Array {
  if (src instanceof Float32Array) {
    return src.slice(start, end);
  }
  const len = Math.max(0, end - start);
  const out = new Float32Array(len);
  const invScale = 1 / 32768;
  for (let i = 0; i < len; i++) {
    out[i] = (src[start + i] ?? 0) * invScale;
  }
  return out;
}

/**
 * Decode a local audio `File` (MP3, WAV, M4A, AAC, OGG, FLAC, OPUS, WebM) into compact
 * stereo `Int16Array` PCM alongside parsed ID3 tags and a deterministic `local-<12hex>` song ID.
 *
 * Mobile-memory safe (cuts steady decoded RAM in half on iPhone Safari):
 *  - Parses ID3 tags and SHA-256 songId BEFORE passing `arrayBuffer` directly to `decodeAudioData`.
 *  - Uses the browser's default `AudioContext()` (no forced sampleRate option on iOS Safari).
 *  - Converts `audioBuffer.getChannelData(0)/(1)` into compact `Int16Array` (~44 MB vs ~90 MB for
 *    a 4-min stereo song; mono shares `right = left`) so the full `Float32Array` `AudioBuffer` is
 *    eligible for GC immediately before the AI separation model loads.
 *  - Per-chunk unpacking (`Int16 -> Float32`) and optional `48 -> 44.1 kHz` resampling happen
 *    lazily inside `extractAudioChunkAt()` (~1 MB temporary slice).
 */
export async function decodeLocalAudioFile(file: File): Promise<DecodedLocalAudio> {
  if (file.size <= 0) {
    throw new Error('This audio file appears to be empty. Please choose another MP3 or audio file.');
  }

  let arrayBuffer: ArrayBuffer;
  try {
    arrayBuffer = await file.arrayBuffer();
  } catch {
    throw new Error('Could not read the selected audio file. Please try choosing it again.');
  }

  if (arrayBuffer.byteLength === 0) {
    throw new Error('This audio file appears to be empty. Please choose another MP3 or audio file.');
  }

  const bytes = new Uint8Array(arrayBuffer);
  const id3 = parseId3Tags(bytes);
  const songId = await computeLocalAudioSongId(bytes);

  const globalAudio = globalThis as unknown as GlobalWithWebkitAudio;
  const AudioCtxCtor = globalAudio.AudioContext ?? globalAudio.webkitAudioContext;
  if (!AudioCtxCtor) {
    throw new Error('Your browser does not support Web Audio decoding for local audio files.');
  }

  const ctx = new AudioCtxCtor();
  try {
    // Pass `arrayBuffer` directly without `.slice(0)` — ID3 and songId are already computed.
    const audioBuffer = await ctx.decodeAudioData(arrayBuffer);
    if (audioBuffer.length <= 0 || audioBuffer.duration <= 0 || audioBuffer.numberOfChannels <= 0) {
      throw new Error('This audio file contains no playable audio.');
    }

    // Compact into Int16Array (50% RAM, 96 dB CD SNR) so the browser's Float32 AudioBuffer can be GC'd
    // immediately before ONNX loads. Mono shares the single Int16Array reference (`right = left`).
    const left: Int16Array = float32ToInt16(audioBuffer.getChannelData(0));
    const right: Int16Array =
      audioBuffer.numberOfChannels >= 2 ? float32ToInt16(audioBuffer.getChannelData(1)) : left;

    return {
      songId,
      fileName: file.name,
      sampleRate: audioBuffer.sampleRate,
      durationSec: audioBuffer.duration,
      left,
      right,
      id3,
    };
  } catch (err) {
    if (err instanceof Error && err.message.startsWith('This audio file')) {
      throw err;
    }
    throw new Error(
      "Couldn't decode this audio file. Try a standard MP3, WAV, M4A, OGG, or FLAC file."
    );
  } finally {
    await ctx.close().catch(() => undefined);
  }
}

function buildChunkRanges(
  totalSamples: number,
  sampleRate: number,
  chunkDurationSec: number,
  overlapSec: number
): LocalChunkRange[] {
  if (totalSamples <= 0 || sampleRate <= 0) {
    return [];
  }

  const chunkSamples = Math.max(1, Math.round(chunkDurationSec * sampleRate));
  const rawOverlapSamples = Math.max(0, Math.round(overlapSec * sampleRate));
  const overlapSamples = Math.min(rawOverlapSamples, Math.floor(chunkSamples / 2));
  const hopSamples = Math.max(1, chunkSamples - overlapSamples);

  if (totalSamples <= chunkSamples) {
    return [{ index: 0, startSample: 0, endSample: totalSamples }];
  }

  const ranges: LocalChunkRange[] = [];
  let startSample = 0;
  let index = 0;

  while (startSample < totalSamples) {
    let endSample = Math.min(totalSamples, startSample + chunkSamples);

    // If a following chunk starting at `startSample + hopSamples` would be shorter than
    // `2 * overlapSamples`, absorb that tiny tail into this final chunk so OverlapAddStitcher's
    // crossfade window retains full `overlapSamples` support (exact unity gain, zero tail loss).
    if (endSample < totalSamples) {
      const nextStart = startSample + hopSamples;
      const nextLen = totalSamples - nextStart;
      if (overlapSamples > 0 && nextLen < 2 * overlapSamples) {
        endSample = totalSamples;
      }
    }

    ranges.push({ index, startSample, endSample });

    if (endSample >= totalSamples) {
      break;
    }
    startSample += hopSamples;
    index += 1;
  }

  return ranges;
}

/**
 * Compute a model-aware lazy chunking plan for a decoded local audio file.
 *
 * - For MDX-Voc-FT / MDX-Karaoke:
 *   - Full 256-frame desktop mode: MDX-native single-pass chunks (`253,440` samples = `5.747 s`
 *     at `44.1 kHz` with `0.50 s` COLA overlap).
 *   - Compact 64-frame mobile mode (`mdxFrames <= 64`): compact `4.5 s` chunks with `0.50 s`
 *     overlap so per-chunk temp buffers stay tiny on phones.
 *   - Sets `targetSampleRate = 44100` (for real audio `>= 8 kHz`) so `extractAudioChunkAt`
 *     resamples 1 chunk (~1 MB) at a time instead of the whole song.
 * - For BS-RoFormer: uses `8.0 s` (`352,800`-sample single-pass) chunks with `1.0 s` overlap and `44100 Hz`.
 * - For DSP / other models: uses `8.0 s` chunks with `1.5 s` overlap at native `sampleRate`.
 */
export function getLocalChunkPlan(
  totalSamples: number,
  sampleRate: number,
  modelId: SeparationModelId,
  mdxFrames: number = MDX_DIM_T
): LocalChunkPlan {
  let chunkDurationSec = 8.0;
  let overlapSec = 1.5;
  let targetSampleRate = sampleRate;

  if (modelId === 'mdx-voc-ft-webgpu' || modelId === 'mdx-karaoke-webgpu') {
    chunkDurationSec =
      mdxFrames <= MDX_SHORT_DIM_T ? MDX_SHORT_CHUNK_SEC : MDX_SINGLE_PASS_CHUNK_SEC;
    overlapSec = MDX_SINGLE_PASS_OVERLAP_SEC;
    if (sampleRate >= 8000) {
      targetSampleRate = MDX_SAMPLE_RATE;
    }
  } else if (modelId === 'roformer-webgpu') {
    chunkDurationSec = 8.0;
    overlapSec = 1.0;
    if (sampleRate >= 8000) {
      targetSampleRate = MDX_SAMPLE_RATE;
    }
  }

  const ranges = buildChunkRanges(totalSamples, sampleRate, chunkDurationSec, overlapSec);
  return {
    chunkDurationSec,
    overlapSec,
    targetSampleRate,
    ranges,
    totalChunks: ranges.length,
  };
}

/**
 * Lazily extract a single `AudioChunk` from a decoded stereo buffer (`Float32Array` or compact
 * `Int16Array`) using a `LocalChunkPlan`, avoiding upfront multi-chunk duplication on mobile Safari.
 *
 * When `plan.targetSampleRate` differs from `sampleRate` (e.g. `48000 -> 44100 Hz` on iPhone),
 * resamples only this single chunk (~1 MB temp buffer) to exact target-rate sample alignment so
 * MDX/RoFormer run single-pass with zero whole-song resampling overhead.
 */
export function extractAudioChunkAt(
  left: PcmChannelBuffer,
  right: PcmChannelBuffer,
  sampleRate: number,
  plan: LocalChunkPlan,
  index: number
): AudioChunk | null {
  const range = plan.ranges[index];
  if (!range || sampleRate <= 0) {
    return null;
  }
  const clampedStart = Math.max(0, Math.min(range.startSample, left.length, right.length));
  const clampedEnd = Math.max(clampedStart, Math.min(range.endSample, left.length, right.length));
  const len = clampedEnd - clampedStart;
  if (len <= 0) {
    return null;
  }

  const outRate =
    plan.targetSampleRate && plan.targetSampleRate > 0 ? plan.targetSampleRate : sampleRate;

  if (outRate !== sampleRate) {
    const targetStart = Math.round((clampedStart * outRate) / sampleRate);
    const targetEnd = Math.round((clampedEnd * outRate) / sampleRate);
    const targetLen = Math.max(1, targetEnd - targetStart);
    const chunkL =
      left instanceof Float32Array
        ? left.subarray(clampedStart, clampedEnd)
        : sliceChannelToFloat32(left, clampedStart, clampedEnd);
    const chunkR =
      right === left
        ? chunkL
        : right instanceof Float32Array
          ? right.subarray(clampedStart, clampedEnd)
          : sliceChannelToFloat32(right, clampedStart, clampedEnd);
    const resampled = resampleStereo(chunkL, chunkR, sampleRate, outRate, targetLen);
    return {
      index: range.index,
      startSec: targetStart / outRate,
      durationSec: targetLen / outRate,
      sampleRate: outRate,
      left: resampled.left,
      right: resampled.right,
    };
  }

  const outL = sliceChannelToFloat32(left, clampedStart, clampedEnd);
  const outR = right === left ? outL.slice() : sliceChannelToFloat32(right, clampedStart, clampedEnd);
  return {
    index: range.index,
    startSec: clampedStart / sampleRate,
    durationSec: len / sampleRate,
    sampleRate,
    left: outL,
    right: outR,
  };
}

/**
 * Slice a full decoded stereo buffer (`Float32Array` or compact `Int16Array`) into overlapping
 * `AudioChunk` windows with zero sample loss at the song tail and exact COLA compatibility
 * with `OverlapAddStitcher`.
 *
 * - Files `<= chunkDurationSec` emit cleanly as a single chunk `[0, totalSamples)`.
 * - If a trailing remainder past the last full chunk would leave a final chunk shorter
 *   than `2 * overlapSec`, the final chunk absorbs the remainder cleanly so every overlap
 *   boundary preserves exact `fadeOut + fadeIn === 1.0` unity gain.
 */
export function sliceStereoBufferToChunks(
  left: PcmChannelBuffer,
  right: PcmChannelBuffer,
  sampleRate: number,
  chunkDurationSec: number = 8.0,
  overlapSec: number = 1.5
): AudioChunk[] {
  const totalSamples = Math.min(left.length, right.length);
  const ranges = buildChunkRanges(totalSamples, sampleRate, chunkDurationSec, overlapSec);
  const plan: LocalChunkPlan = {
    chunkDurationSec,
    overlapSec,
    targetSampleRate: sampleRate,
    ranges,
    totalChunks: ranges.length,
  };
  const chunks: AudioChunk[] = [];
  for (let i = 0; i < ranges.length; i++) {
    const chunk = extractAudioChunkAt(left, right, sampleRate, plan, i);
    if (chunk) {
      chunks.push(chunk);
    }
  }
  return chunks;
}
