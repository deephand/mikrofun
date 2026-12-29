/**
 * Regression tests for `RollingCaptureController.startFromYouTubeUrl` ensuring
 * clicking Start on a YouTube URL never silently self-aborts after `abortActiveCapture()`.
 */

import { describe, expect, it, vi } from 'vitest';
import type { KaraokePlaybackEngine, SongOpfsCache } from '../audio';
import { RollingCaptureController, type CaptureFlowSnapshot } from './captureFlow';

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

describe('RollingCaptureController.startFromYouTubeUrl (P0 Start-button regression)', () => {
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

    // Run against an uncached YouTube URL (in Node/Vitest, getDisplayMedia is unavailable so capture emits active requesting-tab / error rather than silently returning idle!)
    await controller.startFromYouTubeUrl('https://www.youtube.com/watch?v=yiOl97ljsLY');

    const activeSnapshots = snapshots.filter((s) => s.active);
    expect(activeSnapshots.length).toBeGreaterThan(0);
    expect(
      activeSnapshots.some((s) => s.status === 'requesting-tab' || s.status === 'error'),
    ).toBe(true);
    // Must not silently stall at idle with zero progression
    expect(snapshots[snapshots.length - 1]?.status).not.toBe('idle');
    expect(toasts.some((t) => /Paste a valid YouTube/i.test(t))).toBe(false);

    await controller.dispose();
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
