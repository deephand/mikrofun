/**
 * Unit tests for MikroFun's 4-step Spotlight Walkthrough Tutorial (`tutorialTour.ts`).
 */

import { describe, expect, it } from 'vitest';
import {
  TUTORIAL_STEPS,
  TUTORIAL_STORAGE_KEY,
  computeTutorialLayout,
  isTutorialSeen,
  markTutorialSeen,
} from './tutorialTour';

describe('MikroFun Spotlight Walkthrough Tutorial (tutorialTour.ts)', () => {
  it('defines exactly 4 warm karaoke-anthem steps with zero Bohemian Rhapsody or dev jargon', () => {
    expect(TUTORIAL_STEPS).toHaveLength(4);
    expect(TUTORIAL_STEPS.map((s) => s.targetSelector)).toEqual([
      '[data-testid="youtube-form"]',
      '[data-testid="open-lyrics-modal"]',
      '[data-testid="open-cache-modal"]',
      '[data-testid="live-status-pill"]',
    ]);

    const combinedText = TUTORIAL_STEPS.map((s) => `${s.badge} ${s.title} ${s.body}`).join(' ');
    expect(combinedText.toLowerCase()).not.toContain('bohemian');
    expect(combinedText).not.toMatch(/\b(OPFS|ONNX|WASM|VAD|LRCLIB)\b/i);
  });

  it('clamps cardLeft and aligns caret cleanly for left-edge, right-edge, and centered targets', () => {
    const vp = { width: 1440, height: 900 };
    const card = { width: 380, height: 220 };

    // Left-edge target (e.g. Track Card Lyrics pill near x=60)
    const leftLayout = computeTutorialLayout({ top: 100, left: 60, width: 70, height: 24 }, vp, card);
    expect(leftLayout.placement).toBe('below');
    expect(leftLayout.cardLeft).toBe(16);
    expect(leftLayout.caretLeft).toBe(79); // target center 95 - cardLeft 16 = 79
    expect(leftLayout.spotlight).toEqual({ top: 94, left: 54, width: 82, height: 36 });

    // Right-edge target (e.g. Saved button near x=1310)
    const rightLayout = computeTutorialLayout({ top: 16, left: 1310, width: 80, height: 32 }, vp, card);
    expect(rightLayout.placement).toBe('below');
    expect(rightLayout.cardLeft).toBe(1440 - 380 - 16);
    expect(rightLayout.caretLeft).toBeGreaterThanOrEqual(24);
    expect(rightLayout.caretLeft).toBeLessThanOrEqual(380 - 24);
    expect(rightLayout.caretLeft).toBe(1350 - rightLayout.cardLeft);

    // Bottom-edge target flips card cleanly above
    const bottomLayout = computeTutorialLayout({ top: 840, left: 600, width: 120, height: 40 }, vp, card);
    expect(bottomLayout.placement).toBe('above');
    expect(bottomLayout.cardTop + card.height).toBeLessThanOrEqual(bottomLayout.spotlight.top);
  });

  it('persists and reads seen state safely and degrades cleanly if storage throws', () => {
    const mem = new Map<string, string>();
    const fakeStorage = {
      getItem: (k: string) => mem.get(k) ?? null,
      setItem: (k: string, v: string) => {
        mem.set(k, v);
      },
    };

    expect(isTutorialSeen(fakeStorage)).toBe(false);
    markTutorialSeen(fakeStorage);
    expect(mem.get(TUTORIAL_STORAGE_KEY)).toBe('1');
    expect(isTutorialSeen(fakeStorage)).toBe(true);

    const brokenStorage = {
      getItem: () => {
        throw new Error('SecurityError');
      },
      setItem: () => {
        throw new Error('QuotaExceededError');
      },
    };
    expect(isTutorialSeen(brokenStorage)).toBe(false);
    expect(() => markTutorialSeen(brokenStorage)).not.toThrow();
  });
});
