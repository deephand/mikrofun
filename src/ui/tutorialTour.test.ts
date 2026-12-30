/**
 * Unit tests for MikroFun's 6-card Spotlight Walkthrough Tutorial (`tutorialTour.ts`).
 */

import { describe, expect, it } from 'vitest';
import {
  TUTORIAL_STEPS,
  TUTORIAL_STORAGE_KEY,
  computeTutorialLayout,
  getTutorialSteps,
  isTutorialSeen,
  markTutorialSeen,
} from './tutorialTour';

describe('MikroFun 6-Card Spotlight Walkthrough Tutorial (tutorialTour.ts)', () => {
  it('defines all 6 locked-in classic-lyric steps with zero banned songs or dev jargon', () => {
    expect(TUTORIAL_STORAGE_KEY).toBe('mikrofun:tutorialSeen:v2');
    expect(TUTORIAL_STEPS).toHaveLength(6);
    expect(TUTORIAL_STEPS.map((s) => s.targetSelector)).toEqual([
      '[data-testid="youtube-form"]',
      '[data-testid="open-lyrics-modal"]',
      '[data-testid="open-cache-modal"]',
      '[data-testid="capture-hud"]',
      '[data-testid="melody-panel"]',
      '[data-testid="mic-toggle-btn"]',
    ]);
    expect(TUTORIAL_STEPS.map((s) => s.badge)).toEqual([
      'Pick a Song',
      'Synced Lyrics',
      'Saved Songs',
      'Take Your Time',
      'Melody Guide',
      'Live Mic',
    ]);

    const combinedLower = TUTORIAL_STEPS.map((s) => `${s.badge} ${s.title} ${s.body}`)
      .join(' ')
      .toLowerCase();
    for (const banned of ['bohemian', 'sweet caroline', 'dancing queen', 'queen', 'shooting star']) {
      expect(combinedLower).not.toContain(banned);
    }
    expect(combinedLower).not.toContain('no uploads');
    expect(combinedLower).not.toContain('on your computer');
    expect(TUTORIAL_STEPS[0]?.body).toContain('Upload MP3');
    expect(TUTORIAL_STEPS[1]?.body).toContain('generate lyrics');
    expect(TUTORIAL_STEPS[2]?.body).toContain('on your device');
    expect(TUTORIAL_STEPS[3]?.body).toContain('laptop fans might go brrr');

    const combinedRaw = TUTORIAL_STEPS.map((s) => `${s.badge} ${s.title} ${s.body}`).join(' ');
    expect(combinedRaw).not.toMatch(/\b(OPFS|ONNX|WASM|VAD|LRCLIB)\b/i);
  });

  it('adapts Step 1 and Step 4 cleanly when YouTube entry is unsupported', () => {
    expect(getTutorialSteps(true)).toBe(TUTORIAL_STEPS);

    const mp3Steps = getTutorialSteps(false);
    expect(mp3Steps).toHaveLength(6);
    expect(mp3Steps[0]?.targetSelector).toBe('[data-testid="upload-mp3-btn"]');
    expect(mp3Steps[0]?.badge).toBe('Upload a Song');
    expect(mp3Steps[0]?.body).toBe(
      'Tap Upload MP3 to pick any audio file and kick off your set — vocals are removed right in your browser, no accounts needed.',
    );
    expect(mp3Steps[2]?.body).toContain('on your device');
    expect(mp3Steps[3]?.body).toBe(
      'Vocal removal runs right in your browser, so preparing a track takes a moment while your device does the heavy lifting. Grab a drink, take your time, and watch your song come together right here.',
    );
    expect(mp3Steps[3]?.body).not.toContain('laptop fans');
    expect(mp3Steps[0]?.body).not.toMatch(/\b(OPFS|ONNX|WASM|VAD|LRCLIB|YouTube)\b/i);
    expect(mp3Steps[1]).toEqual(TUTORIAL_STEPS[1]);
    expect(mp3Steps[2]).toEqual(TUTORIAL_STEPS[2]);
    expect(mp3Steps[4]).toEqual(TUTORIAL_STEPS[4]);
    expect(mp3Steps[5]).toEqual(TUTORIAL_STEPS[5]);
  });

  it('positions top targets below with clamped caret and flips bottom targets (melody-panel & mic-toggle-btn) above', () => {
    const vp = { width: 1440, height: 900 };
    const card = { width: 380, height: 220 };

    // Left-edge top target (Track Card Lyrics pill near x=60)
    const leftLayout = computeTutorialLayout({ top: 100, left: 60, width: 70, height: 24 }, vp, card);
    expect(leftLayout.placement).toBe('below');
    expect(leftLayout.cardLeft).toBe(16);
    expect(leftLayout.caretLeft).toBe(79); // target center 95 - cardLeft 16 = 79
    expect(leftLayout.spotlight).toEqual({ top: 94, left: 54, width: 82, height: 36 });

    // Right-edge top target (Saved button near x=1310)
    const rightLayout = computeTutorialLayout({ top: 16, left: 1310, width: 80, height: 32 }, vp, card);
    expect(rightLayout.placement).toBe('below');
    expect(rightLayout.cardLeft).toBe(1440 - 380 - 16);
    expect(rightLayout.caretLeft).toBe(1350 - rightLayout.cardLeft);

    // Wide bottom target (melody-panel at y=710, h=118) -> card flips ABOVE with centered caret
    const melodyLayout = computeTutorialLayout({ top: 710, left: 80, width: 1280, height: 118 }, vp, card);
    expect(melodyLayout.placement).toBe('above');
    expect(melodyLayout.cardTop + card.height).toBeLessThanOrEqual(melodyLayout.spotlight.top);
    expect(melodyLayout.cardLeft).toBe(Math.round(720 - 380 / 2));
    expect(melodyLayout.caretLeft).toBe(190);

    // Bottom-right target (mic-toggle-btn at x=1285, y=846, w=95, h=38) -> card flips ABOVE & right-clamped with downward caret aligned!
    const micLayout = computeTutorialLayout({ top: 846, left: 1285, width: 95, height: 38 }, vp, card);
    expect(micLayout.placement).toBe('above');
    expect(micLayout.cardTop + card.height).toBeLessThanOrEqual(micLayout.spotlight.top);
    expect(micLayout.cardLeft).toBe(1440 - 380 - 16);
    expect(micLayout.caretLeft).toBeGreaterThanOrEqual(24);
    expect(micLayout.caretLeft).toBeLessThanOrEqual(380 - 24);
    expect(micLayout.caretLeft).toBe(Math.round(1285 + 95 / 2 - micLayout.cardLeft));
  });

  it('persists and reads v2 seen state safely and degrades cleanly if storage throws', () => {
    const mem = new Map<string, string>();
    const fakeStorage = {
      getItem: (k: string) => mem.get(k) ?? null,
      setItem: (k: string, v: string) => {
        mem.set(k, v);
      },
    };

    expect(isTutorialSeen(fakeStorage)).toBe(false);
    markTutorialSeen(fakeStorage);
    expect(mem.get('mikrofun:tutorialSeen:v2')).toBe('1');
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
