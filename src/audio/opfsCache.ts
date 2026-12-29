/**
 * Origin Private File System (OPFS) cache for separated karaoke stems and metadata.
 *
 * Why OPFS instead of IndexedDB or Cache API:
 * Storing raw Float32 stereo PCM stems (~30-60 MB per 4-minute song) in OPFS avoids
 * structured-clone RAM spikes and lets cached songs reload instantly on subsequent visits.
 * Gracefully degrades to a safe no-op in private browsing or non-OPFS test environments.
 */

import type {
  CachedSongEntry,
  LyricsTrack,
  NoteBar,
  SeparationModelId,
  SongMetadata,
} from '../types/karaoke';

const ROOT_DIR_NAME = 'karaoke-songs-v1';
const META_FILE = 'meta.json';
const INST_FILE = 'instrumental.f32';
const VOC_FILE = 'vocals.f32';

/** Narrow extension covering OPFS directory iteration under standard TS DOM libs. */
interface IterableDirectoryHandle extends FileSystemDirectoryHandle {
  values?(): AsyncIterableIterator<FileSystemHandle>;
}

/** Payload persisted into OPFS for a single separated song. */
export interface CachedSongSaveInput {
  readonly metadata: SongMetadata;
  readonly modelId: SeparationModelId;
  readonly sampleRate: number;
  readonly instrumentalLeft: Float32Array;
  readonly instrumentalRight: Float32Array;
  readonly vocalLeft: Float32Array;
  readonly vocalRight: Float32Array;
  readonly lyrics?: LyricsTrack;
  readonly pitchBars?: readonly NoteBar[];
}

/** Full payload restored from OPFS for instant karaoke playback. */
export interface CachedSongData {
  readonly entry: CachedSongEntry;
  readonly sampleRate: number;
  readonly instrumentalLeft: Float32Array;
  readonly instrumentalRight: Float32Array;
  readonly vocalLeft: Float32Array;
  readonly vocalRight: Float32Array;
  readonly lyrics?: LyricsTrack;
  readonly pitchBars?: readonly NoteBar[];
}

interface StoredMetaEnvelope {
  readonly entry: CachedSongEntry;
  readonly sampleRate: number;
  readonly numSamples: number;
  readonly lyrics?: LyricsTrack;
  readonly pitchBars?: readonly NoteBar[];
}

/** Build a filesystem-safe OPFS directory key from a song/video ID and optional model ID. */
export function buildCacheKey(videoId: string, modelId?: SeparationModelId): string {
  const safeId = videoId.replace(/[^A-Za-z0-9_-]/g, '_');
  if (!modelId) {
    return safeId;
  }
  const safeModel = modelId.replace(/[^A-Za-z0-9_-]/g, '_');
  return `${safeId}__${safeModel}`;
}

function interleaveStereo(left: Float32Array, right: Float32Array): Float32Array {
  const n = Math.min(left.length, right.length);
  const interleaved = new Float32Array(n * 2);
  for (let i = 0; i < n; i++) {
    interleaved[i * 2] = left[i] ?? 0;
    interleaved[i * 2 + 1] = right[i] ?? 0;
  }
  return interleaved;
}

function deinterleaveStereo(interleaved: Float32Array): { left: Float32Array; right: Float32Array } {
  const n = Math.floor(interleaved.length / 2);
  const left = new Float32Array(n);
  const right = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    left[i] = interleaved[i * 2] ?? 0;
    right[i] = interleaved[i * 2 + 1] ?? 0;
  }
  return { left, right };
}

async function writeBinaryFile(
  dir: FileSystemDirectoryHandle,
  name: string,
  data: Uint8Array
): Promise<number | null> {
  const fileHandle = await dir.getFileHandle(name, { create: true });
  if (typeof fileHandle.createWritable !== 'function') {
    return null;
  }
  const writable = await fileHandle.createWritable();
  try {
    // Copy into a standalone ArrayBuffer so TypeScript's strict BufferSource check is satisfied.
    const standalone = new ArrayBuffer(data.byteLength);
    new Uint8Array(standalone).set(data);
    await writable.write(standalone);
  } finally {
    await writable.close();
  }
  return data.byteLength;
}

async function readBinaryFile(dir: FileSystemDirectoryHandle, name: string): Promise<ArrayBuffer> {
  const fileHandle = await dir.getFileHandle(name);
  const file = await fileHandle.getFile();
  return file.arrayBuffer();
}

/**
 * Browser OPFS storage manager for separated stereo stems and companion JSON artifacts.
 */
export class SongOpfsCache {
  private readonly rootName: string;

  constructor(rootName: string = ROOT_DIR_NAME) {
    this.rootName = rootName;
  }

  /** Return `true` when browser OPFS (`navigator.storage.getDirectory`) is available. */
  async isAvailable(): Promise<boolean> {
    return (await this.openRootDir(false)) !== null;
  }

  private async openRootDir(create: boolean): Promise<IterableDirectoryHandle | null> {
    if (
      typeof navigator === 'undefined' ||
      typeof navigator.storage === 'undefined' ||
      typeof navigator.storage.getDirectory !== 'function'
    ) {
      return null;
    }
    try {
      const storageRoot = await navigator.storage.getDirectory();
      const dir = await storageRoot.getDirectoryHandle(this.rootName, { create });
      return dir as IterableDirectoryHandle;
    } catch {
      return null;
    }
  }

  /**
   * Save separated stereo stems + optional lyrics & pitch bars into OPFS.
   * Returns `null` cleanly without throwing on iOS Safari (where `createWritable()` is
   * unsupported on main-thread OPFS handles) or when browser storage quota is exceeded.
   */
  async saveSong(input: CachedSongSaveInput): Promise<CachedSongEntry | null> {
    const root = await this.openRootDir(true);
    if (!root) {
      return null;
    }

    const cacheKey = buildCacheKey(input.metadata.id, input.modelId);
    try {
      const songDir = await root.getDirectoryHandle(cacheKey, { create: true });

      const instInterleaved = interleaveStereo(input.instrumentalLeft, input.instrumentalRight);
      const vocInterleaved = interleaveStereo(input.vocalLeft, input.vocalRight);
      const numSamples = Math.min(input.instrumentalLeft.length, input.vocalLeft.length);

      const instBytes = await writeBinaryFile(
        songDir,
        INST_FILE,
        new Uint8Array(instInterleaved.buffer, instInterleaved.byteOffset, instInterleaved.byteLength)
      );
      if (instBytes === null) {
        await root.removeEntry(cacheKey, { recursive: true }).catch(() => undefined);
        return null;
      }

      const vocBytes = await writeBinaryFile(
        songDir,
        VOC_FILE,
        new Uint8Array(vocInterleaved.buffer, vocInterleaved.byteOffset, vocInterleaved.byteLength)
      );
      if (vocBytes === null) {
        await root.removeEntry(cacheKey, { recursive: true }).catch(() => undefined);
        return null;
      }

      const provisionalEntry: CachedSongEntry = {
        cacheKey,
        metadata: input.metadata,
        modelId: input.modelId,
        cachedAtMs: Date.now(),
        totalBytes: instBytes + vocBytes,
        durationSec: input.sampleRate > 0 ? numSamples / input.sampleRate : input.metadata.durationSec,
        hasPitchBars: Boolean(input.pitchBars && input.pitchBars.length > 0),
        hasLyrics: Boolean(input.lyrics && (input.lyrics.lines.length > 0 || input.lyrics.plainLyrics)),
      };

      const envelope: StoredMetaEnvelope = {
        entry: provisionalEntry,
        sampleRate: input.sampleRate,
        numSamples,
        ...(input.lyrics ? { lyrics: input.lyrics } : {}),
        ...(input.pitchBars ? { pitchBars: input.pitchBars } : {}),
      };
      const metaEncoded = new TextEncoder().encode(JSON.stringify(envelope));
      const metaBytes = await writeBinaryFile(songDir, META_FILE, metaEncoded);
      if (metaBytes === null) {
        await root.removeEntry(cacheKey, { recursive: true }).catch(() => undefined);
        return null;
      }

      const finalEntry: CachedSongEntry = {
        ...provisionalEntry,
        totalBytes: instBytes + vocBytes + metaBytes,
      };
      return finalEntry;
    } catch {
      await root.removeEntry(cacheKey, { recursive: true }).catch(() => undefined);
      return null;
    }
  }

  /** List all cached song entries sorted newest-first. */
  async listCachedSongs(): Promise<CachedSongEntry[]> {
    const root = await this.openRootDir(false);
    if (!root || typeof root.values !== 'function') {
      return [];
    }

    const entries: CachedSongEntry[] = [];
    try {
      for await (const handle of root.values()) {
        if (handle.kind !== 'directory') {
          continue;
        }
        const meta = await this.readMetaEnvelope(handle as FileSystemDirectoryHandle);
        if (meta) {
          entries.push(meta.entry);
        }
      }
    } catch {
      return [];
    }
    return entries.sort((a, b) => b.cachedAtMs - a.cachedAtMs);
  }

  /** Check whether any cached separation entry exists for `videoId` (and optional `modelId`). */
  async hasSong(videoId: string, modelId?: SeparationModelId): Promise<boolean> {
    const key = await this.findMatchingKey(videoId, modelId);
    return key !== null;
  }

  /** Load full stereo stems and metadata for `videoId` (most recent model if `modelId` omitted). */
  async loadSong(videoId: string, modelId?: SeparationModelId): Promise<CachedSongData | null> {
    const root = await this.openRootDir(false);
    if (!root) {
      return null;
    }
    const cacheKey = await this.findMatchingKey(videoId, modelId);
    if (!cacheKey) {
      return null;
    }

    try {
      const songDir = await root.getDirectoryHandle(cacheKey);
      const envelope = await this.readMetaEnvelope(songDir);
      if (!envelope) {
        return null;
      }
      const instBuf = await readBinaryFile(songDir, INST_FILE);
      const vocBuf = await readBinaryFile(songDir, VOC_FILE);
      const inst = deinterleaveStereo(new Float32Array(instBuf));
      const voc = deinterleaveStereo(new Float32Array(vocBuf));

      return {
        entry: envelope.entry,
        sampleRate: envelope.sampleRate,
        instrumentalLeft: inst.left,
        instrumentalRight: inst.right,
        vocalLeft: voc.left,
        vocalRight: voc.right,
        ...(envelope.lyrics ? { lyrics: envelope.lyrics } : {}),
        ...(envelope.pitchBars ? { pitchBars: envelope.pitchBars } : {}),
      };
    } catch {
      return null;
    }
  }

  /** Delete all cached entries matching `videoId` or an exact `cacheKey`. */
  async deleteSong(videoIdOrCacheKey: string): Promise<boolean> {
    const root = await this.openRootDir(false);
    if (!root) {
      return false;
    }
    let deleted = false;
    const entries = await this.listCachedSongs();
    for (const item of entries) {
      if (item.cacheKey === videoIdOrCacheKey || item.metadata.id === videoIdOrCacheKey) {
        try {
          await root.removeEntry(item.cacheKey, { recursive: true });
          deleted = true;
        } catch {
          // Ignore individual removal failures.
        }
      }
    }
    return deleted;
  }

  private async findMatchingKey(
    videoId: string,
    modelId?: SeparationModelId
  ): Promise<string | null> {
    const root = await this.openRootDir(false);
    if (!root) {
      return null;
    }
    if (modelId) {
      const exactKey = buildCacheKey(videoId, modelId);
      try {
        await root.getDirectoryHandle(exactKey);
        return exactKey;
      } catch {
        return null;
      }
    }
    const all = await this.listCachedSongs();
    const found = all.find((item) => item.metadata.id === videoId || item.cacheKey === videoId);
    return found ? found.cacheKey : null;
  }

  private async readMetaEnvelope(
    songDir: FileSystemDirectoryHandle
  ): Promise<StoredMetaEnvelope | null> {
    try {
      const buf = await readBinaryFile(songDir, META_FILE);
      const text = new TextDecoder().decode(buf);
      const parsed: unknown = JSON.parse(text);
      if (typeof parsed !== 'object' || parsed === null) {
        return null;
      }
      return parsed as StoredMetaEnvelope;
    } catch {
      return null;
    }
  }
}
