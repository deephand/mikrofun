/**
 * Regression & feature tests for `RollingCaptureController`:
 *  1. Start button never silently self-aborts after `resetActiveCaptureSync()`.
 *  2. Previous-song `manualLyricsOverride` & `pendingPlainLyrics` never carry over to a new song.
 *  3. Midpoint bar partitioning keeps straddling notes intact.
 *  4. Safari/WebKit/unsupported browser errors map to "MikroFun requires Chrome on Desktop"
 *     and bump `sessionSeq` + keep `capture-hud` closed underneath the toast (#306).
 *  5. Local MP3 / audio upload works WITHOUT `getDisplayMedia`, resolves ID3/filename metadata
 *     (no SponsorBlock), and hits OPFS cache cleanly for instant replay.
 */

import { describe, expect, it, vi } from 'vitest';
import * as audioMod from '../audio';
import type { CachedSongData, KaraokePlaybackEngine, SongOpfsCache, TrackAudioBuffers } from '../audio';
import * as lyricsMod from '../lyrics';
import type { LyricsTrack, NoteBar } from '../types/karaoke';
import {
  CHROME_DESKTOP_REQUIRED_MESSAGE,
  RollingCaptureController,
  formatCaptureErrorMessage,
  mergeIncrementalBarsList,
  type CaptureFlowSnapshot,
} from './captureFlow';
import * as captureLookup from './captureLookup';

function makeMockPlayback(): KaraokePlaybackEngine {
  return {
    getBufferAheadSec: () => 0,
    pause: async () => undefined,
  } as unknown as KaraokePlaybackEngine;
}

function makeMockCache(loadSongImpl: SongOpfsCache['loadSong']): SongOpfsCache {
  return {
    loadSong: loadSongImpl,
    saveSong: vi.fn(async () => null),
  } as unknown as SongOpfsCache;
}

describe('RollingCaptureController regressions & local audio upload', () => {
  it('handles missing getDisplayMedia up front with friendly Chrome Desktop toast and closed HUD', async () => {
    const snapshots: CaptureFlowSnapshot[] = [];
    const toasts: string[] = [];

    const controller = new RollingCaptureController(
      makeMockPlayback(),
      makeMockCache(vi.fn(async () => null)),
      {
        onSnapshot: (snap) => snapshots.push(snap),
        onMetadataAndLyrics: vi.fn(),
        onCachedSongLoaded: vi.fn(),
        onStartEmbeddedYouTubeForCapture: vi.fn(async () => undefined),
        getEmbeddedYouTubeDurationSec: () => 0,
        onFinalizeSingleTabKaraoke: vi.fn(),
        onNoteBarsUpdated: vi.fn(),
        onToast: (msg) => toasts.push(msg),
      },
    );

    await controller.startFromYouTubeUrl('https://www.youtube.com/watch?v=yiOl97ljsLY');

    expect(toasts).toContain(CHROME_DESKTOP_REQUIRED_MESSAGE);
    expect(toasts.some((t) => /Paste a valid YouTube/i.test(t))).toBe(false);
    // Keep capture-hud cleanly closed underneath the Chrome Desktop toast
    expect(snapshots[snapshots.length - 1]?.active).toBe(false);

    await controller.dispose();
  });

  it('clears previous song overrides on new URL, maps Safari gesture error cleanly, and keeps HUD closed (#306)', async () => {
    const snapshots: CaptureFlowSnapshot[] = [];
    const receivedLyrics: LyricsTrack[] = [];
    const song2FreshLyrics: LyricsTrack = {
      source: 'lrclib',
      isSynced: true,
      hasWordSync: false,
      offsetMs: 0,
      plainLyrics: 'Fresh Song 2 Line',
      lines: [{ start: 1.0, end: 4.0, text: 'Fresh Song 2 Line', words: [] }],
    };
    const lookupSpy = vi
      .spyOn(captureLookup, 'resolveYouTubeMetadataAndLyrics')
      .mockResolvedValue({
        metadata: {
          id: 'SongTwoId02',
          title: 'Song Two',
          artist: 'Artist Two',
          durationSec: 180,
          youtubeVideoId: 'SongTwoId02',
        },
        lyrics: song2FreshLyrics,
        lyricConfidence: 'high',
        lyricCandidates: [],
      });

    const originalMediaDevices = globalThis.navigator?.mediaDevices;
    const getDisplayMediaMock = vi.fn(async () => {
      throw new DOMException(
        'getDisplayMedia must be called from a user gesture handler.',
        'InvalidStateError',
      );
    });
    Object.defineProperty(globalThis.navigator, 'mediaDevices', {
      configurable: true,
      value: { getDisplayMedia: getDisplayMediaMock },
    });

    try {
      const toasts: string[] = [];
      const controller = new RollingCaptureController(
        makeMockPlayback(),
        makeMockCache(vi.fn(async () => null)),
        {
          onSnapshot: (snap) => snapshots.push(snap),
          onMetadataAndLyrics: (_meta, lyrics) => receivedLyrics.push(lyrics),
          onCachedSongLoaded: vi.fn(),
          onStartEmbeddedYouTubeForCapture: vi.fn(async () => undefined),
          getEmbeddedYouTubeDurationSec: () => 0,
          onFinalizeSingleTabKaraoke: vi.fn(),
          onNoteBarsUpdated: vi.fn(),
          onToast: (msg) => toasts.push(msg),
        },
      );

      // Simulate Song #1 having both a manual LRC override and pending plain lyrics
      const song1Override: LyricsTrack = {
        source: 'user-pasted',
        isSynced: true,
        hasWordSync: false,
        offsetMs: 0,
        plainLyrics: 'Old Song 1 Line',
        lines: [{ start: 0.5, end: 3.0, text: 'Old Song 1 Line', words: [] }],
      };
      controller.setManualLyricsOverride(song1Override);
      controller.setPendingPlainLyrics('Old Song 1 Plain Text');

      // Start Song #2 -> invokes getDisplayMedia, does NOT self-abort, maps Safari error, closes HUD
      await controller.startFromYouTubeUrl('https://www.youtube.com/watch?v=SongTwoId02');
      await Promise.resolve();
      await Promise.resolve();

      expect(getDisplayMediaMock).toHaveBeenCalledTimes(1);
      expect(toasts).toContain(CHROME_DESKTOP_REQUIRED_MESSAGE);
      expect(toasts.some((t) => /user gesture/i.test(t))).toBe(false);
      // #306 polish: capture-hud must end closed (active === false) and sessionSeq bumped
      expect(snapshots[snapshots.length - 1]?.active).toBe(false);
      // Because sessionSeq bumped on Safari failure, Song #1 lyrics were cleared and never carried over
      expect(receivedLyrics.every((l) => !l.plainLyrics.includes('Old Song 1'))).toBe(true);

      await controller.dispose();
    } finally {
      lookupSpy.mockRestore();
      Object.defineProperty(globalThis.navigator, 'mediaDevices', {
        configurable: true,
        value: originalMediaDevices,
      });
    }
  });

  it('uploads a local MP3 without getDisplayMedia and hits OPFS cache cleanly for instant replay', async () => {
    const snapshots: CaptureFlowSnapshot[] = [];
    const toasts: string[] = [];
    const cachedLoaded = vi.fn();

    const decodeSpy = vi.spyOn(audioMod, 'decodeLocalAudioFile').mockResolvedValue({
      songId: 'local-abc123def456',
      fileName: '01 - Emel Sayin - Mavi Boncuk [320kbps].mp3',
      sampleRate: 44100,
      durationSec: 4.5,
      left: new Float32Array(44100 * 4.5),
      right: new Float32Array(44100 * 4.5),
      id3: {
        title: 'Mavi Boncuk',
        artist: 'Emel Sayın',
        artworkDataUrl: 'data:image/png;base64,iVBORw0KGgo=',
      },
    });
    const fakeBuffers = {} as unknown as TrackAudioBuffers;
    const matSpy = vi.spyOn(captureLookup, 'materializeCachedBuffers').mockResolvedValue(fakeBuffers);

    const cachedSong: CachedSongData = {
      entry: {
        cacheKey: 'local-abc123def456',
        metadata: {
          id: 'local-abc123def456',
          title: 'Mavi Boncuk',
          artist: 'Emel Sayın',
          durationSec: 4.5,
          thumbnailUrl: 'data:image/png;base64,iVBORw0KGgo=',
        },
        modelId: 'mdx-voc-ft-webgpu',
        durationSec: 4.5,
        totalBytes: 123456,
        cachedAtMs: Date.now(),
        hasLyrics: true,
        hasPitchBars: true,
      },
      sampleRate: 44100,
      instrumentalLeft: new Float32Array(100),
      instrumentalRight: new Float32Array(100),
      vocalLeft: new Float32Array(100),
      vocalRight: new Float32Array(100),
      lyrics: {
        source: 'lrclib',
        isSynced: true,
        hasWordSync: false,
        offsetMs: 0,
        plainLyrics: 'Mavi boncuk',
        lines: [{ start: 0.5, end: 2.0, text: 'Mavi boncuk', words: [] }],
      },
      pitchBars: [],
    };

    try {
      const controller = new RollingCaptureController(
        makeMockPlayback(),
        makeMockCache(vi.fn(async () => cachedSong)),
        {
          onSnapshot: (snap) => snapshots.push(snap),
          onMetadataAndLyrics: vi.fn(),
          onCachedSongLoaded: cachedLoaded,
          onStartEmbeddedYouTubeForCapture: vi.fn(async () => undefined),
          getEmbeddedYouTubeDurationSec: () => 0,
          onFinalizeSingleTabKaraoke: vi.fn(),
          onNoteBarsUpdated: vi.fn(),
          onToast: (msg) => toasts.push(msg),
        },
      );

      // Node/Vitest has NO navigator.mediaDevices.getDisplayMedia — local MP3 must succeed anyway!
      const file = new File([new Uint8Array([0x49, 0x44, 0x33, 0x03])], '01 - Emel Sayin - Mavi Boncuk.mp3', {
        type: 'audio/mpeg',
      });
      await controller.startFromLocalAudioFile(file);

      expect(decodeSpy).toHaveBeenCalledTimes(1);
      expect(cachedLoaded).toHaveBeenCalledTimes(1);
      expect(toasts.some((t) => /Instant replay loaded for "Mavi Boncuk"/i.test(t))).toBe(true);
      expect(toasts).not.toContain(CHROME_DESKTOP_REQUIRED_MESSAGE);
      expect(snapshots[snapshots.length - 1]?.active).toBe(false);

      await controller.dispose();
    } finally {
      decodeSpy.mockRestore();
      matSpy.mockRestore();
    }
  });

  it('resolveLocalAudioMetadataAndLyrics prefers ID3 tags, falls back to cleanAudioFilename, and skips SponsorBlock', async () => {
    const lookupSpy = vi.spyOn(lyricsMod, 'lookupLyrics').mockResolvedValue({
      track: {
        source: 'lrclib',
        isSynced: true,
        hasWordSync: false,
        offsetMs: 0,
        plainLyrics: 'Hello world',
        lines: [{ start: 1.0, end: 3.0, text: 'Hello world', words: [] }],
      },
      confidence: 'high',
      candidates: [],
      matchStrategy: 'lrclib_get_exact',
      sponsorBlockIntroOffsetMs: 0,
      hasMidSongSkits: false,
      latencyMs: 5,
      warnings: [],
    });

    try {
      // 1. Prefers ID3 title, artist, and artwork when present
      const withId3 = await captureLookup.resolveLocalAudioMetadataAndLyrics({
        songId: 'local-111111111111',
        fileName: '03_wrong_filename.mp3',
        durationSec: 184,
        id3: {
          title: 'Mavi Boncuk',
          artist: 'Emel Sayın',
          artworkDataUrl: 'data:image/jpeg;base64,/9j/',
        },
      });
      expect(withId3.metadata.title).toBe('Mavi Boncuk');
      expect(withId3.metadata.artist).toBe('Emel Sayın');
      expect(withId3.metadata.thumbnailUrl).toBe('data:image/jpeg;base64,/9j/');
      expect(withId3.metadata.youtubeVideoId).toBeUndefined();
      expect(lookupSpy).toHaveBeenLastCalledWith({
        artist: 'Emel Sayın',
        title: 'Mavi Boncuk',
        durationSec: 184,
      });

      // 2. Falls back to cleanAudioFilename when ID3 tags are empty
      const fromFilename = await captureLookup.resolveLocalAudioMetadataAndLyrics({
        songId: 'local-222222222222',
        fileName: '02 - Tarkan - Simarik [320kbps].mp3',
        durationSec: 192,
        id3: {},
      });
      expect(fromFilename.metadata.artist).toBe('Tarkan');
      expect(fromFilename.metadata.title).toBe('Simarik');
      expect(fromFilename.metadata.thumbnailUrl).toBeUndefined();
      expect(lookupSpy).toHaveBeenLastCalledWith({
        artist: 'Tarkan',
        title: 'Simarik',
        durationSec: 192,
      });
    } finally {
      lookupSpy.mockRestore();
    }
  });

  it('partitions incremental chunk bars by midpoint so held notes straddling the cutoff are never dropped', () => {
    const makeBar = (id: number, startSec: number, endSec: number): NoteBar => ({
      id,
      startSec,
      endSec,
      midi: 67,
      noteName: 'G4',
      isRap: false,
    });

    const existing = [makeBar(0, 31.0, 32.0), makeBar(1, 32.6, 33.4)];
    const incoming = [makeBar(0, 32.8, 33.8), makeBar(1, 34.0, 35.0)];
    const merged = mergeIncrementalBarsList(existing, incoming, 32.5, 1.5);

    expect(merged.map((b) => [b.startSec, b.endSec])).toEqual([
      [31.0, 32.0],
      [32.6, 33.4],
      [32.8, 33.8],
      [34.0, 35.0],
    ]);
  });

  it('maps Safari/WebKit/NotSupportedError/TypeError capture failures to friendly Chrome Desktop copy', () => {
    expect(
      formatCaptureErrorMessage(
        new DOMException('getDisplayMedia must be called from a user gesture handler.', 'InvalidStateError'),
      ),
    ).toBe(CHROME_DESKTOP_REQUIRED_MESSAGE);
    expect(formatCaptureErrorMessage(new DOMException('Unsupported', 'NotSupportedError'))).toBe(
      CHROME_DESKTOP_REQUIRED_MESSAGE,
    );
    expect(formatCaptureErrorMessage(new TypeError('getDisplayMedia is not a function'))).toBe(
      CHROME_DESKTOP_REQUIRED_MESSAGE,
    );
    expect(formatCaptureErrorMessage(new DOMException('Permission denied', 'NotAllowedError'))).toMatch(
      /Tab capture was canceled/i,
    );
  });

  it('rejects invalid URLs and unsupported local files cleanly', async () => {
    const snapshots: CaptureFlowSnapshot[] = [];
    const toasts: string[] = [];

    const controller = new RollingCaptureController(
      makeMockPlayback(),
      makeMockCache(vi.fn(async () => null)),
      {
        onSnapshot: (snap) => snapshots.push(snap),
        onMetadataAndLyrics: vi.fn(),
        onCachedSongLoaded: vi.fn(),
        onStartEmbeddedYouTubeForCapture: vi.fn(async () => undefined),
        getEmbeddedYouTubeDurationSec: () => 0,
        onFinalizeSingleTabKaraoke: vi.fn(),
        onNoteBarsUpdated: vi.fn(),
        onToast: (msg) => toasts.push(msg),
      },
    );

    await controller.startFromYouTubeUrl('not-a-youtube-url');
    expect(toasts.some((t) => /valid YouTube/i.test(t))).toBe(true);
    expect(snapshots[snapshots.length - 1]?.active).toBe(false);

    const badFile = new File(['hello'], 'notes.txt', { type: 'text/plain' });
    await controller.startFromLocalAudioFile(badFile);
    expect(toasts.some((t) => /MP3, WAV, M4A, OGG, or FLAC/i.test(t))).toBe(true);

    await controller.dispose();
  });

  it('Smart Fallback: auto-generates when cached, offers prompt when uncached, and skips when lyrics already exist', async () => {
    const sampleRate = 44100;
    const durSec = 2.0;
    const len = sampleRate * durSec;
    const pcm = new Float32Array(len);
    for (let i = 0; i < len; i++) {
      pcm[i] = Math.sin((2 * Math.PI * 440 * i) / sampleRate) * 0.25;
    }

    const decodeSpy = vi.spyOn(audioMod, 'decodeLocalAudioFile').mockResolvedValue({
      songId: 'local-smartfallback1',
      fileName: 'Unknown Instrumental.mp3',
      sampleRate,
      durationSec: durSec,
      left: pcm,
      right: pcm,
      id3: { title: 'Unknown Song', artist: 'Unknown Artist' },
    });

    const sepInitSpy = vi
      .spyOn(audioMod.ChunkSeparator.prototype, 'init')
      .mockResolvedValue({
        initialized: true,
        activeModelId: 'dsp-midside',
        executionProvider: 'dsp',
        isPreviewDsp: true,
        webgpuAvailable: false,
        webgpuStftActive: false,
      });
    const sepRunSpy = vi
      .spyOn(audioMod.ChunkSeparator.prototype, 'separate')
      .mockImplementation(async (chunk) => ({
        index: chunk.index,
        startSec: chunk.startSec,
        durationSec: chunk.durationSec,
        sampleRate: chunk.sampleRate,
        modelId: 'dsp-midside',
        inferenceMs: 5,
        instrumentalLeft: chunk.left,
        instrumentalRight: chunk.right,
        vocalLeft: chunk.left,
        vocalRight: chunk.right,
        vocalMono16k: new Float32Array(16000 * durSec).fill(0.1),
      }));

    // Stub global AudioContext for stitcher.toAudioBuffers in Node/Vitest
    const originalAudioCtx = (globalThis as { AudioContext?: unknown }).AudioContext;
    class FakeAudioContext {
      createBuffer(channels: number, length: number, sr: number) {
        const ch = Array.from({ length: channels }, () => new Float32Array(length));
        return {
          sampleRate: sr,
          numberOfChannels: channels,
          length,
          duration: length / sr,
          getChannelData: (i: number) => ch[i] ?? new Float32Array(length),
          copyToChannel: (src: Float32Array, i: number) => {
            ch[i]?.set(src);
          },
        };
      }
      async close() {
        return undefined;
      }
    }
    (globalThis as { AudioContext?: unknown }).AudioContext = FakeAudioContext;

    const emptyLyricsTrack: LyricsTrack = {
      source: 'none',
      isSynced: false,
      hasWordSync: false,
      offsetMs: 0,
      plainLyrics: '',
      lines: [],
    };
    const generatedTrack: LyricsTrack = {
      source: 'user-pasted',
      isSynced: true,
      hasWordSync: false,
      offsetMs: 0,
      plainLyrics: 'Generated singing line',
      lines: [{ start: 0.2, end: 1.5, text: 'Generated singing line', words: [] }],
    };

    const lookupLocalSpy = vi
      .spyOn(captureLookup, 'resolveLocalAudioMetadataAndLyrics')
      .mockResolvedValue({
        metadata: {
          id: 'local-smartfallback1',
          title: 'Unknown Song',
          artist: 'Unknown Artist',
          durationSec: durSec,
        },
        lyrics: emptyLyricsTrack,
        lyricConfidence: 'none',
        lyricCandidates: [],
      });
    const isCachedSpy = vi.spyOn(lyricsMod, 'isWhisperModelCached');
    const genSpy = vi.spyOn(lyricsMod, 'generateLyricsFromVocals');

    try {
      const dummyFile = new File([new Uint8Array([1, 2, 3, 4])], 'Unknown Song.mp3', {
        type: 'audio/mpeg',
      });

      // Case A: Uncached lyric model -> finishes immediately without calling generateLyricsFromVocals, sets offerSmartFallbackGenerate: true
      isCachedSpy.mockResolvedValueOnce(false);
      const finalizedA: Parameters<
        ConstructorParameters<typeof RollingCaptureController>[2]['onFinalizeSingleTabKaraoke']
      >[0][] = [];
      const ctrlA = new RollingCaptureController(
        makeMockPlayback(),
        makeMockCache(vi.fn(async () => null)),
        {
          onSnapshot: vi.fn(),
          onMetadataAndLyrics: vi.fn(),
          onCachedSongLoaded: vi.fn(),
          onStartEmbeddedYouTubeForCapture: vi.fn(async () => undefined),
          getEmbeddedYouTubeDurationSec: () => 0,
          onFinalizeSingleTabKaraoke: (r) => finalizedA.push(r),
          onNoteBarsUpdated: vi.fn(),
          onToast: vi.fn(),
        },
      );
      await ctrlA.startFromLocalAudioFile(dummyFile);
      expect(genSpy).not.toHaveBeenCalled();
      expect(finalizedA).toHaveLength(1);
      expect(finalizedA[0]?.offerSmartFallbackGenerate).toBe(true);
      await ctrlA.dispose();

      // Case B: Cached lyric model -> auto-runs generateLyricsFromVocals BEFORE Melody & Lyrics Alignment,
      // marks lyricsFailed: true, hides Capture (isLocalFile: true), and SKIPS redundant post-Whisper CTC!
      isCachedSpy.mockResolvedValueOnce(true);
      const ctcSpyB = vi.spyOn(lyricsMod, 'alignLyricsTrackWithCtcModel');
      genSpy.mockImplementationOnce(async ({ onProgress }) => {
        onProgress?.({
          phase: 'transcribing',
          percent: 50,
          indeterminate: false,
          windowIndex: 1,
          totalWindows: 2,
          message: 'Generating lyrics from isolated vocals…',
        });
        return { track: generatedTrack, lrcText: '[00:00.20] Generated singing line' };
      });
      const snapsB: CaptureFlowSnapshot[] = [];
      const finalizedB: Parameters<
        ConstructorParameters<typeof RollingCaptureController>[2]['onFinalizeSingleTabKaraoke']
      >[0][] = [];
      const ctrlB = new RollingCaptureController(
        makeMockPlayback(),
        makeMockCache(vi.fn(async () => null)),
        {
          onSnapshot: (s) => snapsB.push(s),
          onMetadataAndLyrics: vi.fn(),
          onCachedSongLoaded: vi.fn(),
          onStartEmbeddedYouTubeForCapture: vi.fn(async () => undefined),
          getEmbeddedYouTubeDurationSec: () => 0,
          onFinalizeSingleTabKaraoke: (r) => finalizedB.push(r),
          onNoteBarsUpdated: vi.fn(),
          onToast: vi.fn(),
        },
      );
      ctrlB.setAiPrecisionSyncEnabled(true);
      await ctrlB.startFromLocalAudioFile(dummyFile);
      expect(genSpy).toHaveBeenCalledTimes(1);
      expect(ctcSpyB).not.toHaveBeenCalled();
      const whisperIdx = snapsB.findIndex((s) => s.lyricGenProgress?.phase === 'transcribing');
      const melodyIdx = snapsB.findIndex((s) => s.active && s.stageStep === 5);
      const alignIdx = snapsB.findIndex((s) => s.active && s.stageStep === 6);
      expect(whisperIdx).toBeGreaterThan(-1);
      expect(snapsB[whisperIdx]?.lyricsFailed).toBe(true);
      expect(snapsB[whisperIdx]?.isLocalFile).toBe(true);
      expect(melodyIdx).toBeGreaterThan(whisperIdx);
      expect(alignIdx).toBeGreaterThan(melodyIdx);
      expect(finalizedB[0]?.generatedLyricsLrc).toBe('[00:00.20] Generated singing line');
      expect(finalizedB[0]?.offerSmartFallbackGenerate).toBeUndefined();
      ctcSpyB.mockRestore();
      await ctrlB.dispose();

      // Case C: Song already HAS lyrics -> never calls isWhisperModelCached or generateLyricsFromVocals!
      isCachedSpy.mockClear();
      genSpy.mockClear();
      lookupLocalSpy.mockResolvedValueOnce({
        metadata: {
          id: 'local-smartfallback1',
          title: 'Known Song',
          artist: 'Known Artist',
          durationSec: durSec,
        },
        lyrics: generatedTrack,
        lyricConfidence: 'high',
        lyricCandidates: [],
      });
      const finalizedC: Parameters<
        ConstructorParameters<typeof RollingCaptureController>[2]['onFinalizeSingleTabKaraoke']
      >[0][] = [];
      const ctrlC = new RollingCaptureController(
        makeMockPlayback(),
        makeMockCache(vi.fn(async () => null)),
        {
          onSnapshot: vi.fn(),
          onMetadataAndLyrics: vi.fn(),
          onCachedSongLoaded: vi.fn(),
          onStartEmbeddedYouTubeForCapture: vi.fn(async () => undefined),
          getEmbeddedYouTubeDurationSec: () => 0,
          onFinalizeSingleTabKaraoke: (r) => finalizedC.push(r),
          onNoteBarsUpdated: vi.fn(),
          onToast: vi.fn(),
        },
      );
      await ctrlC.startFromLocalAudioFile(dummyFile);
      expect(isCachedSpy).not.toHaveBeenCalled();
      expect(genSpy).not.toHaveBeenCalled();
      expect(finalizedC[0]?.offerSmartFallbackGenerate).toBeUndefined();
      await ctrlC.dispose();
    } finally {
      decodeSpy.mockRestore();
      sepInitSpy.mockRestore();
      sepRunSpy.mockRestore();
      lookupLocalSpy.mockRestore();
      isCachedSpy.mockRestore();
      genSpy.mockRestore();
      (globalThis as { AudioContext?: unknown }).AudioContext = originalAudioCtx;
    }
  });

  it('iOS Safari resilience: survives OPFS createWritable TypeError on full save, skips OPFS on early stop, and uses MDX single-pass chunks without per-chunk MPM', async () => {
    const sampleRate = 44100;
    const durSec = 12.0; // 3 MDX-native 5.747 s chunks
    const len = sampleRate * durSec;
    const pcm = new Float32Array(len);
    for (let i = 0; i < len; i++) {
      pcm[i] = Math.sin((2 * Math.PI * 440 * i) / sampleRate) * 0.25;
    }

    const decodeSpy = vi.spyOn(audioMod, 'decodeLocalAudioFile').mockResolvedValue({
      songId: 'local-ios-earlystop1',
      fileName: 'iPhone Test Song.mp3',
      sampleRate,
      durationSec: durSec,
      left: pcm,
      right: pcm,
      id3: { title: 'iPhone Test', artist: 'Singer' },
    });
    const sepInitSpy = vi
      .spyOn(audioMod.ChunkSeparator.prototype, 'init')
      .mockResolvedValue({
        initialized: true,
        activeModelId: 'mdx-voc-ft-webgpu',
        executionProvider: 'wasm',
        isPreviewDsp: false,
        webgpuAvailable: false,
        webgpuStftActive: false,
      });

    const pitchMod = await import('../pitch');
    const melodySpy = vi.spyOn(pitchMod, 'extractMelodyFromVocalStemAsync').mockResolvedValue({
      bars: [],
      frames: [],
      backendUsed: 'swiftf0',
    });

    const lookupLocalSpy = vi
      .spyOn(captureLookup, 'resolveLocalAudioMetadataAndLyrics')
      .mockResolvedValue({
        metadata: {
          id: 'local-ios-earlystop1',
          title: 'iPhone Test',
          artist: 'Singer',
          durationSec: durSec,
        },
        lyrics: {
          source: 'lrclib',
          isSynced: true,
          hasWordSync: false,
          offsetMs: 0,
          plainLyrics: 'Hello',
          lines: [{ start: 0.5, end: 3.0, text: 'Hello', words: [] }],
        },
        lyricConfidence: 'high',
        lyricCandidates: [],
      });

    // Stub global AudioBuffer for zero-AudioContext createStereoAudioBuffer in Node/Vitest
    const originalAudioBuf = (globalThis as { AudioBuffer?: unknown }).AudioBuffer;
    class FakeAudioBuffer {
      readonly numberOfChannels: number;
      readonly length: number;
      readonly sampleRate: number;
      readonly duration: number;
      private readonly channels: Float32Array[];
      constructor(opts: { numberOfChannels: number; length: number; sampleRate: number }) {
        this.numberOfChannels = opts.numberOfChannels;
        this.length = opts.length;
        this.sampleRate = opts.sampleRate;
        this.duration = opts.length / opts.sampleRate;
        this.channels = Array.from({ length: opts.numberOfChannels }, () => new Float32Array(opts.length));
      }
      getChannelData(i: number) {
        return this.channels[i] ?? new Float32Array(this.length);
      }
    }
    (globalThis as { AudioBuffer?: unknown }).AudioBuffer = FakeAudioBuffer;

    try {
      const dummyFile = new File([new Uint8Array([0x49, 0x44, 0x33, 0x03])], 'iPhone Test Song.mp3', {
        type: 'audio/mpeg',
      });

      // 1. Early Stop ("Stop & Sing Now") after chunk 0 on iOS Safari:
      //    - Uses MDX-native ~5.747 s chunks (not 8.0 s)
      //    - Skips redundant per-chunk MPM (only 1 full-stem call at finalize)
      //    - Immediately emits "Finishing current section & preparing playback…"
      //    - Does NOT poison full-song OPFS cache with partial clip
      //    - Finalizes valid partial stereo AudioBuffers cleanly!
      const seenChunkDurations: number[] = [];
      const snapshotsEarly: CaptureFlowSnapshot[] = [];
      const finalizedEarly: Parameters<
        ConstructorParameters<typeof RollingCaptureController>[2]['onFinalizeSingleTabKaraoke']
      >[0][] = [];
      const saveSongMock = vi.fn(async () => {
        throw new TypeError('fileHandle.createWritable is not a function');
      });

      let earlyCtrl: RollingCaptureController | null = null;
      const sepRunSpy = vi
        .spyOn(audioMod.ChunkSeparator.prototype, 'separate')
        .mockImplementation(async (chunk) => {
          seenChunkDurations.push(chunk.durationSec);
          if (chunk.index === 0) {
            // Simulate user clicking "Stop & Sing Now" while chunk 0 is finishing
            void earlyCtrl?.stopAndSaveToCache();
          }
          return {
            index: chunk.index,
            startSec: chunk.startSec,
            durationSec: chunk.durationSec,
            sampleRate: chunk.sampleRate,
            modelId: 'mdx-voc-ft-webgpu',
            inferenceMs: 5,
            instrumentalLeft: chunk.left,
            instrumentalRight: chunk.right,
            vocalLeft: chunk.left,
            vocalRight: chunk.right,
            vocalMono16k: new Float32Array(Math.round(16000 * chunk.durationSec)).fill(0.1),
          };
        });

      earlyCtrl = new RollingCaptureController(
        makeMockPlayback(),
        { loadSong: vi.fn(async () => null), saveSong: saveSongMock } as unknown as SongOpfsCache,
        {
          onSnapshot: (s) => snapshotsEarly.push(s),
          onMetadataAndLyrics: vi.fn(),
          onCachedSongLoaded: vi.fn(),
          onStartEmbeddedYouTubeForCapture: vi.fn(async () => undefined),
          getEmbeddedYouTubeDurationSec: () => 0,
          onFinalizeSingleTabKaraoke: (r) => finalizedEarly.push(r),
          onNoteBarsUpdated: vi.fn(),
          onToast: vi.fn(),
        },
      );

      await earlyCtrl.startFromLocalAudioFile(dummyFile);
      expect(seenChunkDurations).toHaveLength(1);
      // MDX-native single-pass chunk size is ~5.747 s (strictly < 6.0 s, NOT 8.0 s)
      expect(seenChunkDurations[0]).toBeLessThan(6.0);
      expect(melodySpy).toHaveBeenCalledTimes(1);
      expect(
        snapshotsEarly.some((s) => /Finishing current section & preparing playback/i.test(s.message)),
      ).toBe(true);
      expect(saveSongMock).not.toHaveBeenCalled();
      expect(finalizedEarly).toHaveLength(1);
      expect(finalizedEarly[0]?.buffers.instrumental.duration).toBeGreaterThan(5.0);
      await earlyCtrl.dispose();

      // 2. Full local separation where OPFS saveSong throws iOS Safari createWritable TypeError:
      //    playback buffers STILL finalize cleanly with savedEntry === null!
      sepRunSpy.mockImplementation(async (chunk) => ({
        index: chunk.index,
        startSec: chunk.startSec,
        durationSec: chunk.durationSec,
        sampleRate: chunk.sampleRate,
        modelId: 'mdx-voc-ft-webgpu',
        inferenceMs: 5,
        instrumentalLeft: chunk.left,
        instrumentalRight: chunk.right,
        vocalLeft: chunk.left,
        vocalRight: chunk.right,
        vocalMono16k: new Float32Array(Math.round(16000 * chunk.durationSec)).fill(0.1),
      }));
      melodySpy.mockClear();
      saveSongMock.mockClear();
      const finalizedFull: Parameters<
        ConstructorParameters<typeof RollingCaptureController>[2]['onFinalizeSingleTabKaraoke']
      >[0][] = [];
      const fullCtrl = new RollingCaptureController(
        makeMockPlayback(),
        { loadSong: vi.fn(async () => null), saveSong: saveSongMock } as unknown as SongOpfsCache,
        {
          onSnapshot: vi.fn(),
          onMetadataAndLyrics: vi.fn(),
          onCachedSongLoaded: vi.fn(),
          onStartEmbeddedYouTubeForCapture: vi.fn(async () => undefined),
          getEmbeddedYouTubeDurationSec: () => 0,
          onFinalizeSingleTabKaraoke: (r) => finalizedFull.push(r),
          onNoteBarsUpdated: vi.fn(),
          onToast: vi.fn(),
        },
      );
      await fullCtrl.startFromLocalAudioFile(dummyFile);
      expect(saveSongMock).toHaveBeenCalledTimes(1);
      expect(melodySpy).toHaveBeenCalledTimes(1);
      expect(finalizedFull).toHaveLength(1);
      expect(finalizedFull[0]?.savedEntry).toBeNull();
      expect(finalizedFull[0]?.buffers.instrumental.duration).toBeCloseTo(durSec, 1);
      await fullCtrl.dispose();
      sepRunSpy.mockRestore();
    } finally {
      decodeSpy.mockRestore();
      sepInitSpy.mockRestore();
      melodySpy.mockRestore();
      lookupLocalSpy.mockRestore();
      (globalThis as { AudioBuffer?: unknown }).AudioBuffer = originalAudioBuf;
    }
  });

  it('on iOS: holds & releases screen wake lock, uses compact 64-frame chunks, and unloads separator after finalize & abort', async () => {
    const sampleRate = 44100;
    const durSec = 10.0;
    const len = sampleRate * durSec;
    const pcm = new Int16Array(len);
    for (let i = 0; i < len; i++) {
      pcm[i] = Math.round(Math.sin((2 * Math.PI * 440 * i) / sampleRate) * 8000);
    }

    const origUaDescriptor = Object.getOwnPropertyDescriptor(globalThis.navigator, 'userAgent');
    const origWakeLock = (globalThis.navigator as { wakeLock?: unknown }).wakeLock;
    const origAudioBuf = (globalThis as { AudioBuffer?: unknown }).AudioBuffer;

    class FakeAudioBuffer {
      readonly numberOfChannels: number;
      readonly length: number;
      readonly sampleRate: number;
      readonly duration: number;
      private readonly channels: Float32Array[];
      constructor(opts: { numberOfChannels: number; length: number; sampleRate: number }) {
        this.numberOfChannels = opts.numberOfChannels;
        this.length = opts.length;
        this.sampleRate = opts.sampleRate;
        this.duration = opts.length / opts.sampleRate;
        this.channels = Array.from({ length: opts.numberOfChannels }, () => new Float32Array(opts.length));
      }
      getChannelData(i: number) {
        return this.channels[i] ?? new Float32Array(this.length);
      }
    }
    (globalThis as { AudioBuffer?: unknown }).AudioBuffer = FakeAudioBuffer;
    Object.defineProperty(globalThis.navigator, 'userAgent', {
      configurable: true,
      value: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_4 like Mac OS X) AppleWebKit/605.1.15 Mobile/15E148 Safari/604.1',
    });

    let activeWakeLocks = 0;
    const releaseMock = vi.fn(async () => {
      activeWakeLocks = Math.max(0, activeWakeLocks - 1);
    });
    const requestWakeLockMock = vi.fn(async () => {
      activeWakeLocks += 1;
      return { released: false, release: releaseMock };
    });
    Object.defineProperty(globalThis.navigator, 'wakeLock', {
      configurable: true,
      value: { request: requestWakeLockMock },
    });

    const decodeSpy = vi.spyOn(audioMod, 'decodeLocalAudioFile').mockResolvedValue({
      songId: 'local-ios-unload1',
      fileName: 'iPhone Unload Song.mp3',
      sampleRate,
      durationSec: durSec,
      left: pcm,
      right: pcm,
      id3: { title: 'iPhone Unload', artist: 'Singer' },
    });
    const sepInitSpy = vi.spyOn(audioMod.ChunkSeparator.prototype, 'init').mockResolvedValue({
      initialized: true,
      activeModelId: 'mdx-voc-ft-webgpu',
      executionProvider: 'webgpu',
      gpuEngine: 'builtin-wgsl',
      gpuPrecision: 'f16',
      isPreviewDsp: false,
      webgpuAvailable: true,
      webgpuStftActive: false,
      mdxFrames: 64,
    });
    const sepDisposeSpy = vi.spyOn(audioMod.ChunkSeparator.prototype, 'dispose').mockResolvedValue(undefined);
    const seenChunkDurations: number[] = [];
    let wakeHeldDuringSeparation = false;
    const sepRunSpy = vi.spyOn(audioMod.ChunkSeparator.prototype, 'separate').mockImplementation(async (chunk) => {
      seenChunkDurations.push(chunk.durationSec);
      if (activeWakeLocks > 0) {
        wakeHeldDuringSeparation = true;
      }
      return {
        index: chunk.index,
        startSec: chunk.startSec,
        durationSec: chunk.durationSec,
        sampleRate: chunk.sampleRate,
        modelId: 'mdx-voc-ft-webgpu',
        inferenceMs: 4,
        instrumentalLeft: chunk.left,
        instrumentalRight: chunk.right,
        vocalLeft: chunk.left,
        vocalRight: chunk.right,
        vocalMono16k: new Float32Array(Math.round(16000 * chunk.durationSec)).fill(0.1),
      };
    });
    const lookupLocalSpy = vi
      .spyOn(captureLookup, 'resolveLocalAudioMetadataAndLyrics')
      .mockResolvedValue({
        metadata: {
          id: 'local-ios-unload1',
          title: 'iPhone Unload',
          artist: 'Singer',
          durationSec: durSec,
        },
        lyrics: {
          source: 'lrclib',
          isSynced: true,
          hasWordSync: false,
          offsetMs: 0,
          plainLyrics: 'Line',
          lines: [{ start: 0.5, end: 2.5, text: 'Line', words: [] }],
        },
        lyricConfidence: 'high',
        lyricCandidates: [],
      });
    const pitchMod = await import('../pitch');
    const melodySpy = vi.spyOn(pitchMod, 'extractMelodyFromVocalStemAsync').mockResolvedValue({
      bars: [],
      frames: [],
      backendUsed: 'swiftf0',
    });
    const disposeSwiftF0Spy = vi.spyOn(pitchMod, 'disposeSwiftF0Worker');

    try {
      const dummyFile = new File([new Uint8Array([0x49, 0x44, 0x33, 0x03])], 'iPhone Unload Song.mp3', {
        type: 'audio/mpeg',
      });
      const finalized: Parameters<
        ConstructorParameters<typeof RollingCaptureController>[2]['onFinalizeSingleTabKaraoke']
      >[0][] = [];
      const bgStatuses: Array<
        Parameters<NonNullable<ConstructorParameters<typeof RollingCaptureController>[2]['onBackgroundModelStatus']>>[0]
      > = [];
      const emittedSnapshots: Array<
        Parameters<ConstructorParameters<typeof RollingCaptureController>[2]['onSnapshot']>[0]
      > = [];
      const controller = new RollingCaptureController(
        makeMockPlayback(),
        makeMockCache(vi.fn(async () => null)),
        {
          onSnapshot: (s) => emittedSnapshots.push(s),
          onBackgroundModelStatus: (s) => bgStatuses.push(s),
          onMetadataAndLyrics: vi.fn(),
          onCachedSongLoaded: vi.fn(),
          onStartEmbeddedYouTubeForCapture: vi.fn(async () => undefined),
          getEmbeddedYouTubeDurationSec: () => 0,
          onFinalizeSingleTabKaraoke: (r) => finalized.push(r),
          onNoteBarsUpdated: vi.fn(),
          onToast: vi.fn(),
        },
      );

      await controller.startFromLocalAudioFile(dummyFile);

      // Wake lock held during separation and released once preparation completed
      expect(requestWakeLockMock).toHaveBeenCalledTimes(1);
      expect(wakeHeldDuringSeparation).toBe(true);
      expect(releaseMock).toHaveBeenCalledTimes(1);
      expect(activeWakeLocks).toBe(0);

      // Delegates platform engine selection to ChunkSeparator.init() / detectSeparationProfile()
      // (never forces preferWebGpu: false on iOS so builtin-wgsl GPU runs first with WASM fallback)
      expect(sepInitSpy).toHaveBeenCalledTimes(1);
      expect(sepInitSpy.mock.calls[0]?.[0]?.preferWebGpu).toBeUndefined();

      // Default offline pitch backend is SwiftF0, and iOS disposes SwiftF0 worker right after extraction
      expect(melodySpy).toHaveBeenCalledTimes(1);
      expect(melodySpy.mock.calls[0]?.[3]?.backend).toBe('swiftf0');
      expect(disposeSwiftF0Spy).toHaveBeenCalledTimes(1);

      // Emits truthful Step 5 (5. Melody) before Step 6 (6. Sync / Live) while preserving isLocalFile
      const step5Idx = emittedSnapshots.findIndex(
        (s) => s.active && s.stageStep === 5 && s.message === 'Generating melody guide…',
      );
      const step6Idx = emittedSnapshots.findIndex((s) => s.active && s.stageStep === 6);
      expect(step5Idx).toBeGreaterThan(-1);
      expect(step6Idx).toBeGreaterThan(step5Idx);
      expect(emittedSnapshots[step5Idx]?.isLocalFile).toBe(true);

      // Threads builtin-wgsl gpuEngine + gpuPrecision into BackgroundModelStatus for Settings -> Advanced
      const readyStatus = bgStatuses.find((s) => s.ready);
      expect(readyStatus?.provider).toBe('webgpu');
      expect(readyStatus?.gpuEngine).toBe('builtin-wgsl');
      expect(readyStatus?.gpuPrecision).toBe('f16');

      // Compact 64-frame mobile chunk plan (~4.5 s chunks, strictly < 4.7 s)
      expect(seenChunkDurations.length).toBeGreaterThanOrEqual(2);
      expect(seenChunkDurations[0]).toBeLessThan(4.7);

      // Separator unloaded automatically after song finalization on iOS
      expect(sepDisposeSpy).toHaveBeenCalledTimes(1);
      expect(finalized).toHaveLength(1);

      // Second upload with MPM selected re-initializes separator and passes backend: 'mpm'
      controller.setPitchBackend('mpm');
      await controller.startFromLocalAudioFile(dummyFile);
      expect(sepInitSpy).toHaveBeenCalledTimes(2);
      expect(sepDisposeSpy).toHaveBeenCalledTimes(2);
      expect(releaseMock).toHaveBeenCalledTimes(2);
      expect(melodySpy.mock.calls[1]?.[3]?.backend).toBe('mpm');

      // Explicit abort on iOS also disposes separator cleanly
      await controller.abortActiveCapture();
      expect(sepDisposeSpy).toHaveBeenCalledTimes(3);

      await controller.dispose();
    } finally {
      decodeSpy.mockRestore();
      sepInitSpy.mockRestore();
      sepDisposeSpy.mockRestore();
      sepRunSpy.mockRestore();
      lookupLocalSpy.mockRestore();
      melodySpy.mockRestore();
      disposeSwiftF0Spy.mockRestore();
      if (origUaDescriptor) {
        Object.defineProperty(globalThis.navigator, 'userAgent', origUaDescriptor);
      }
      Object.defineProperty(globalThis.navigator, 'wakeLock', {
        configurable: true,
        value: origWakeLock,
      });
      (globalThis as { AudioBuffer?: unknown }).AudioBuffer = origAudioBuf;
    }
  });

  it('on iOS with AI Precision Sync: disposes separator strictly BEFORE CTC alignment with 12 s chunks, auto-fixes poor zero-lag synced tracks, and guards tail-trim / early-stop plain sync', async () => {
    const sampleRate = 44100;
    const durSec = 10.0;
    const len = sampleRate * durSec;
    const pcm = new Int16Array(len);
    for (let i = 0; i < len; i++) {
      pcm[i] = Math.round(Math.sin((2 * Math.PI * 440 * i) / sampleRate) * 6000);
    }

    const origUaDescriptor = Object.getOwnPropertyDescriptor(globalThis.navigator, 'userAgent');
    const origAudioBuf = (globalThis as { AudioBuffer?: unknown }).AudioBuffer;
    class FakeAudioBuffer {
      readonly numberOfChannels: number;
      readonly length: number;
      readonly sampleRate: number;
      readonly duration: number;
      private readonly channels: Float32Array[];
      constructor(opts: { numberOfChannels: number; length: number; sampleRate: number }) {
        this.numberOfChannels = opts.numberOfChannels;
        this.length = opts.length;
        this.sampleRate = opts.sampleRate;
        this.duration = opts.length / opts.sampleRate;
        this.channels = Array.from({ length: opts.numberOfChannels }, () => new Float32Array(opts.length));
      }
      getChannelData(i: number) {
        return this.channels[i] ?? new Float32Array(this.length);
      }
    }
    (globalThis as { AudioBuffer?: unknown }).AudioBuffer = FakeAudioBuffer;
    Object.defineProperty(globalThis.navigator, 'userAgent', {
      configurable: true,
      value: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_4 like Mac OS X) AppleWebKit/605.1.15 Mobile/15E148 Safari/604.1',
    });

    const events: string[] = [];
    const ctcChunkSecs: Array<number | undefined> = [];
    const ctcAlignedTrack: LyricsTrack = {
      source: 'user-pasted',
      isSynced: true,
      hasWordSync: true,
      offsetMs: 0,
      plainLyrics: 'Refined line one\nRefined line two',
      lines: [
        { start: 1.0, end: 3.5, text: 'Refined line one', words: [] },
        { start: 4.0, end: 7.5, text: 'Refined line two', words: [] },
      ],
    };

    const decodeSpy = vi.spyOn(audioMod, 'decodeLocalAudioFile').mockResolvedValue({
      songId: 'local-ios-ctc-order',
      fileName: 'Dense Rap Track.mp3',
      sampleRate,
      durationSec: durSec,
      left: pcm,
      right: pcm,
      id3: { title: 'Dense Rap Track', artist: 'Artist' },
    });
    const sepInitSpy = vi.spyOn(audioMod.ChunkSeparator.prototype, 'init').mockResolvedValue({
      initialized: true,
      activeModelId: 'mdx-voc-ft-webgpu',
      executionProvider: 'webgpu',
      gpuEngine: 'builtin-wgsl',
      gpuPrecision: 'f16',
      isPreviewDsp: false,
      webgpuAvailable: true,
      webgpuStftActive: false,
      mdxFrames: 64,
    });
    const sepDisposeSpy = vi.spyOn(audioMod.ChunkSeparator.prototype, 'dispose').mockImplementation(async () => {
      events.push('separator.dispose');
    });
    const sepRunSpy = vi.spyOn(audioMod.ChunkSeparator.prototype, 'separate').mockImplementation(async (chunk) => ({
      index: chunk.index,
      startSec: chunk.startSec,
      durationSec: chunk.durationSec,
      sampleRate: chunk.sampleRate,
      modelId: 'mdx-voc-ft-webgpu',
      inferenceMs: 3,
      instrumentalLeft: chunk.left,
      instrumentalRight: chunk.right,
      vocalLeft: chunk.left,
      vocalRight: chunk.right,
      vocalMono16k: new Float32Array(Math.round(16000 * chunk.durationSec)).fill(0.1),
    }));
    const ctcSpy = vi.spyOn(lyricsMod, 'alignLyricsTrackWithCtcModel').mockImplementation(async (params) => {
      events.push('ctc.align');
      ctcChunkSecs.push(params.chunkSec);
      return ctcAlignedTrack;
    });
    const driftSpy = vi.spyOn(lyricsMod, 'detectLyricsDrift').mockReturnValue({
      estimatedOffsetMs: 0,
      correlationAtZero: 0.14,
      correlationAtBest: 0.18,
      correlationImprovement: 0.04,
      recommendedMode: 'full_stem_ctc',
      reason: 'Poor zero-lag correlation',
    });
    const shouldShiftSpy = vi.spyOn(lyricsMod, 'shouldApplyAutoDriftShift').mockReturnValue(false);
    const trimSpy = vi.spyOn(lyricsMod, 'trimTrailingWordTailsToVocalActivity').mockImplementation((track) => track);
    const plainSyncSpy = vi.spyOn(lyricsMod, 'autoSyncPlainLyricsToVocals');
    const lookupLocalSpy = vi.spyOn(captureLookup, 'resolveLocalAudioMetadataAndLyrics').mockResolvedValue({
      metadata: {
        id: 'local-ios-ctc-order',
        title: 'Dense Rap Track',
        artist: 'Artist',
        durationSec: durSec,
      },
      lyrics: {
        source: 'lrclib',
        isSynced: true,
        hasWordSync: false,
        offsetMs: 0,
        plainLyrics: 'Off-sync line one\nOff-sync line two',
        lines: [
          { start: 0.2, end: 2.0, text: 'Off-sync line one', words: [] },
          { start: 2.2, end: 4.5, text: 'Off-sync line two', words: [] },
        ],
      },
      lyricConfidence: 'high',
      lyricCandidates: [],
    });
    const pitchMod = await import('../pitch');
    const melodySpy = vi.spyOn(pitchMod, 'extractMelodyFromVocalStemAsync').mockResolvedValue({
      bars: [],
      frames: [],
      backendUsed: 'swiftf0',
    });

    try {
      const dummyFile = new File([new Uint8Array([0x49, 0x44, 0x33, 0x03])], 'Dense Rap Track.mp3', {
        type: 'audio/mpeg',
      });

      // Case 1: AI Precision Sync ON + synced track with poor zero-lag correlation (< 0.35):
      // separator.dispose() MUST run strictly BEFORE ctc.align, and chunkSec MUST be 12 on iOS!
      const finalizedOn: Parameters<
        ConstructorParameters<typeof RollingCaptureController>[2]['onFinalizeSingleTabKaraoke']
      >[0][] = [];
      const ctrlOn = new RollingCaptureController(
        makeMockPlayback(),
        makeMockCache(vi.fn(async () => null)),
        {
          onSnapshot: vi.fn(),
          onMetadataAndLyrics: vi.fn(),
          onCachedSongLoaded: vi.fn(),
          onStartEmbeddedYouTubeForCapture: vi.fn(async () => undefined),
          getEmbeddedYouTubeDurationSec: () => 0,
          onFinalizeSingleTabKaraoke: (r) => finalizedOn.push(r),
          onNoteBarsUpdated: vi.fn(),
          onToast: vi.fn(),
        },
      );
      ctrlOn.setAiPrecisionSyncEnabled(true);
      await ctrlOn.startFromLocalAudioFile(dummyFile);

      expect(events).toEqual(['separator.dispose', 'ctc.align']);
      expect(ctcChunkSecs).toEqual([12]);
      expect(finalizedOn[0]?.lyrics?.hasWordSync).toBe(true);
      expect(trimSpy).toHaveBeenCalledTimes(1);

      // Explicit public unloadSeparatorIfLoaded() also disposes cleanly
      await ctrlOn.unloadSeparatorIfLoaded();
      expect(sepDisposeSpy).toHaveBeenCalledTimes(2);
      await ctrlOn.dispose();

      // Case 2: AI Precision Sync OFF + poor zero-lag correlation (< 0.35) without shift:
      // skips trimTrailingWordTailsToVocalActivity so misaligned word ends are not clipped!
      events.length = 0;
      trimSpy.mockClear();
      ctcSpy.mockClear();
      const ctrlOff = new RollingCaptureController(
        makeMockPlayback(),
        makeMockCache(vi.fn(async () => null)),
        {
          onSnapshot: vi.fn(),
          onMetadataAndLyrics: vi.fn(),
          onCachedSongLoaded: vi.fn(),
          onStartEmbeddedYouTubeForCapture: vi.fn(async () => undefined),
          getEmbeddedYouTubeDurationSec: () => 0,
          onFinalizeSingleTabKaraoke: vi.fn(),
          onNoteBarsUpdated: vi.fn(),
          onToast: vi.fn(),
        },
      );
      ctrlOff.setAiPrecisionSyncEnabled(false);
      await ctrlOff.startFromLocalAudioFile(dummyFile);
      expect(ctcSpy).not.toHaveBeenCalled();
      expect(trimSpy).not.toHaveBeenCalled();
      await ctrlOff.dispose();

      // Case 3: Early-stopped partial clip with plain-only lyrics must NOT cram full song into partial audio
      lookupLocalSpy.mockResolvedValueOnce({
        metadata: {
          id: 'local-ios-ctc-order',
          title: 'Dense Rap Track',
          artist: 'Artist',
          durationSec: durSec,
        },
        lyrics: {
          source: 'lrclib',
          isSynced: false,
          hasWordSync: false,
          offsetMs: 0,
          plainLyrics: 'Verse 1\nVerse 2\nChorus\nOutro',
          lines: [],
        },
        lyricConfidence: 'high',
        lyricCandidates: [],
      });
      plainSyncSpy.mockClear();
      let earlyCtrl: RollingCaptureController | null = null;
      sepRunSpy.mockImplementation(async (chunk) => {
        if (chunk.index === 0) {
          void earlyCtrl?.stopAndSaveToCache();
        }
        return {
          index: chunk.index,
          startSec: chunk.startSec,
          durationSec: chunk.durationSec,
          sampleRate: chunk.sampleRate,
          modelId: 'mdx-voc-ft-webgpu',
          inferenceMs: 3,
          instrumentalLeft: chunk.left,
          instrumentalRight: chunk.right,
          vocalLeft: chunk.left,
          vocalRight: chunk.right,
          vocalMono16k: new Float32Array(Math.round(16000 * chunk.durationSec)).fill(0.1),
        };
      });
      earlyCtrl = new RollingCaptureController(
        makeMockPlayback(),
        makeMockCache(vi.fn(async () => null)),
        {
          onSnapshot: vi.fn(),
          onMetadataAndLyrics: vi.fn(),
          onCachedSongLoaded: vi.fn(),
          onStartEmbeddedYouTubeForCapture: vi.fn(async () => undefined),
          getEmbeddedYouTubeDurationSec: () => 0,
          onFinalizeSingleTabKaraoke: vi.fn(),
          onNoteBarsUpdated: vi.fn(),
          onToast: vi.fn(),
        },
      );
      await earlyCtrl.startFromLocalAudioFile(dummyFile);
      expect(plainSyncSpy).not.toHaveBeenCalled();
      await earlyCtrl.dispose();
    } finally {
      decodeSpy.mockRestore();
      sepInitSpy.mockRestore();
      sepDisposeSpy.mockRestore();
      sepRunSpy.mockRestore();
      ctcSpy.mockRestore();
      driftSpy.mockRestore();
      shouldShiftSpy.mockRestore();
      trimSpy.mockRestore();
      plainSyncSpy.mockRestore();
      lookupLocalSpy.mockRestore();
      melodySpy.mockRestore();
      if (origUaDescriptor) {
        Object.defineProperty(globalThis.navigator, 'userAgent', origUaDescriptor);
      }
      (globalThis as { AudioBuffer?: unknown }).AudioBuffer = origAudioBuf;
    }
  });
});
