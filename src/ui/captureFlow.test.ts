/**
 * Regression tests for `RollingCaptureController.startFromYouTubeUrl`:
 *  1. Clicking Start never silently self-aborts after `abortActiveCapture()`.
 *  2. Previous-song `manualLyricsOverride` and `pendingPlainLyrics` are cleared
 *     immediately when starting a new YouTube URL so Song #1 lyrics never carry over to Song #2.
 */

import { describe, expect, it, vi } from 'vitest';
import type { KaraokePlaybackEngine, SongOpfsCache } from '../audio';
import type { LyricsTrack } from '../types/karaoke';
import { RollingCaptureController, type CaptureFlowSnapshot } from './captureFlow';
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
  } as unknown as SongOpfsCache;
}

describe('RollingCaptureController.startFromYouTubeUrl regressions', () => {
  it('progresses past abortActiveCapture() into active capture launch instead of silently aborting', async () => {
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

    const activeSnapshots = snapshots.filter((s) => s.active);
    expect(activeSnapshots.length).toBeGreaterThan(0);
    expect(
      activeSnapshots.some((s) => s.status === 'requesting-tab' || s.status === 'error'),
    ).toBe(true);
    expect(snapshots[snapshots.length - 1]?.status).not.toBe('idle');
    expect(toasts.some((t) => /Paste a valid YouTube/i.test(t))).toBe(false);

    await controller.dispose();
  });

  it('clears previous song manualLyricsOverride and pendingPlainLyrics when starting a new YouTube URL', async () => {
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

    try {
      const controller = new RollingCaptureController(
        makeMockPlayback(),
        makeMockCache(vi.fn(async () => null)),
        {
          onSnapshot: vi.fn(),
          onMetadataAndLyrics: (_meta, lyrics) => receivedLyrics.push(lyrics),
          onCachedSongLoaded: vi.fn(),
          onStartEmbeddedYouTubeForCapture: vi.fn(async () => undefined),
          getEmbeddedYouTubeDurationSec: () => 0,
          onFinalizeSingleTabKaraoke: vi.fn(),
          onNoteBarsUpdated: vi.fn(),
          onToast: vi.fn(),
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

      // Start Song #2 -> must NOT carry over Song #1's lyrics!
      await controller.startFromYouTubeUrl('https://www.youtube.com/watch?v=SongTwoId02');
      // Allow parallel resolveYouTubeMetadataAndLyrics microtask to settle
      await Promise.resolve();
      await Promise.resolve();

      expect(receivedLyrics).toHaveLength(1);
      expect(receivedLyrics[0]?.plainLyrics).toBe('Fresh Song 2 Line');
      expect(receivedLyrics[0]?.plainLyrics).not.toContain('Old Song 1');

      await controller.dispose();
    } finally {
      lookupSpy.mockRestore();
    }
  });

  it('rejects invalid URLs with an error toast and stays idle', async () => {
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

    await controller.dispose();
  });
});
