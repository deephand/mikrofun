/**
 * Realistic simulated singer pitch generator for mic-free stage previews.
 *
 * When a user toggles **Simulate Singing** (without plugging in a microphone),
 * this generator tracks the active `NoteBar[]` at ~50 Hz with subtle vocal
 * vibrato (~5.6 Hz) and occasional realistic micro-drift so the scrolling pitch
 * cursor, bar hit-fills, grade popups (`PERFECT`, `GOOD`, `VIBRATO`, `RAP`),
 * streak counter, and 10,000-point score animate authentically.
 */

import { midiToHz } from '../pitch';
import type { MicPitchSample, NoteBar } from '../types/karaoke';

const SAMPLE_INTERVAL_SEC = 0.02;

/** Deterministic pseudo-singer producing live `MicPitchSample`s from reference `NoteBar[]`. */
export class SimulatedSinger {
  private enabled = false;
  private bars: readonly NoteBar[] = [];
  private transposeSemitones = 0;
  private lastSampledSongTime = -1;

  public setEnabled(enabled: boolean): void {
    this.enabled = enabled;
    this.lastSampledSongTime = -1;
  }

  public isEnabled(): boolean {
    return this.enabled;
  }

  public setNoteBars(bars: readonly NoteBar[]): void {
    this.bars = bars;
    this.lastSampledSongTime = -1;
  }

  public setTranspose(semitones: number): void {
    this.transposeSemitones = semitones;
  }

  public resetClock(): void {
    this.lastSampledSongTime = -1;
  }

  /**
   * Generate zero or more synthetic `MicPitchSample`s for the current song playhead.
   * Respects a 20 ms hop so scoring frame counts match real AudioWorklet pacing.
   */
  public step(songTimeSec: number): MicPitchSample[] {
    if (!this.enabled || this.bars.length === 0) {
      return [];
    }
    // Handle backward seeks or fresh playback cleanly.
    if (
      this.lastSampledSongTime < 0 ||
      songTimeSec < this.lastSampledSongTime ||
      songTimeSec - this.lastSampledSongTime > 0.25
    ) {
      this.lastSampledSongTime = Math.max(0, songTimeSec - SAMPLE_INTERVAL_SEC);
    }

    const out: MicPitchSample[] = [];
    while (this.lastSampledSongTime + SAMPLE_INTERVAL_SEC <= songTimeSec) {
      this.lastSampledSongTime += SAMPLE_INTERVAL_SEC;
      out.push(this.synthesizeAt(this.lastSampledSongTime));
    }
    return out;
  }

  private synthesizeAt(t: number): MicPitchSample {
    const bar = findBarAt(this.bars, t);
    if (!bar) {
      return {
        songTimeSec: t,
        frequencyHz: 0,
        midi: 0,
        clarity: 0,
        rms: 0.002,
        voiced: false,
      };
    }

    if (bar.isRap) {
      return {
        songTimeSec: t,
        frequencyHz: 0,
        midi: 0,
        clarity: 0.35,
        rms: 0.085,
        voiced: false,
      };
    }

    const barElapsed = t - bar.startSec;
    const barDuration = Math.max(0.05, bar.endSec - bar.startSec);

    // Subtle expressive vibrato (5.6 Hz, ±0.28 st) on sustained notes >= 0.45 s.
    const vibratoDepth = barDuration >= 0.45 && barElapsed >= 0.12 ? 0.28 : 0.06;
    const vibrato = Math.sin(2 * Math.PI * 5.6 * t) * vibratoDepth;

    // Gentle deterministic human pitch drift so most bars hit PERFECT and some hit GOOD.
    const humanDrift = Math.sin(bar.id * 1.9 + t * 0.8) * 0.32;
    const targetMidi = bar.midi + this.transposeSemitones;
    const sungMidi = targetMidi + vibrato + humanDrift;

    return {
      songTimeSec: t,
      frequencyHz: midiToHz(sungMidi),
      midi: sungMidi,
      clarity: 0.94,
      rms: 0.09,
      voiced: true,
    };
  }
}

function findBarAt(bars: readonly NoteBar[], timeSec: number): NoteBar | null {
  for (const bar of bars) {
    if (timeSec >= bar.startSec && timeSec <= bar.endSec) {
      return bar;
    }
    if (bar.startSec > timeSec) {
      break;
    }
  }
  return null;
}
