/**
 * 60 fps DPR-scaled Canvas 2D scrolling SingStar/UltraStar pitch stage.
 *
 * Playhead sits at `25% X` with a `3.8 s` lookahead window and a smoothly
 * auto-panning phrase Y-axis. Delegates Canvas 2D primitives to `pitchCanvasDraw.ts`.
 */

import type { FrameScoreResult, MicPitchSample, NoteBar } from '../types/karaoke';
import { gradeHexColor } from './formatters';
import {
  drawFloatingPopups,
  drawNoteBars,
  drawPlayheadBeam,
  drawSingerTrail,
  drawStaffGrid,
  midiToCanvasY,
  type BarHitProgress,
  type FloatingPopup,
  type PitchDrawViewport,
  type TrailPoint,
} from './pitchCanvasDraw';

const PLAYHEAD_RATIO = 0.25;
const LOOKAHEAD_SEC = 3.8;
const VERTICAL_SPAN_SEMITONES = 18;
const DEFAULT_CENTER_MIDI = 60;
const TRAIL_MAX_AGE_SEC = 2.0;
const POPUP_LIFETIME_MS = 950;
const POPUP_MIN_GAP_MS = 380;

/** High-DPI Canvas 2D controller for scrolling karaoke pitch bars and live singer feedback. */
export class PitchStageCanvas {
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D | null;
  private readonly resizeObserver: ResizeObserver | null;

  private cssWidth = 960;
  private cssHeight = 220;
  private dpr = 1;

  private bars: readonly NoteBar[] = [];
  private transposeSemitones = 0;
  private octaveInvariant = true;
  private centerMidi = DEFAULT_CENTER_MIDI;

  private readonly trail: TrailPoint[] = [];
  private readonly popups: FloatingPopup[] = [];
  private readonly barHits = new Map<number, BarHitProgress>();
  private lastPopupAtMs = 0;
  private lastPopupBarId: number | null = null;
  private recentSignedErrors: number[] = [];

  public constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.syncCanvasSize();

    if (typeof ResizeObserver !== 'undefined') {
      this.resizeObserver = new ResizeObserver(() => this.syncCanvasSize());
      this.resizeObserver.observe(canvas);
    } else {
      this.resizeObserver = null;
    }
  }

  /** Replace the active song's note bars and snap Y-axis toward the opening melody phrase. */
  public setNoteBars(bars: readonly NoteBar[], resetVisualHistory = true): void {
    this.bars = bars;
    if (resetVisualHistory) {
      this.clearLiveState();
      const firstMelodic = bars.find((b) => !b.isRap);
      if (firstMelodic) {
        this.centerMidi = firstMelodic.midi + this.transposeSemitones;
      }
    }
  }

  /** Update transpose and octave-invariance display alignment. */
  public setPitchOptions(options: { octaveInvariant?: boolean; transposeSemitones?: number }): void {
    if (options.octaveInvariant !== undefined) this.octaveInvariant = options.octaveInvariant;
    if (options.transposeSemitones !== undefined) this.transposeSemitones = options.transposeSemitones;
  }

  /** Clear live trail, bar hit fills, and floating popups (e.g. on seek or track switch). */
  public clearLiveState(): void {
    this.trail.length = 0;
    this.popups.length = 0;
    this.barHits.clear();
    this.lastPopupBarId = null;
    this.recentSignedErrors = [];
  }

  /** Record one scored live (or simulated) singer pitch sample onto the stage canvas. */
  public recordSingerFrame(sample: MicPitchSample, result: FrameScoreResult): void {
    const activeBar =
      result.activeNoteId !== null
        ? (this.bars.find((b) => b.id === result.activeNoteId) ?? null)
        : null;

    if (activeBar && result.grade !== 'inactive') {
      const progress = this.barHits.get(activeBar.id) ?? { hits: 0, total: 0, lastHitSec: 0 };
      progress.total += 1;
      if (result.grade === 'perfect' || result.grade === 'good' || result.grade === 'rap-hit') {
        progress.hits += 1;
        progress.lastHitSec = sample.songTimeSec;
      }
      this.barHits.set(activeBar.id, progress);
    }

    let displayMidi: number | null = null;
    if (activeBar?.isRap && result.grade === 'rap-hit') {
      displayMidi = activeBar.midi + this.transposeSemitones;
    } else if (sample.voiced && sample.midi > 0) {
      const anchor = activeBar ? activeBar.midi + this.transposeSemitones : this.centerMidi;
      displayMidi = this.octaveInvariant ? foldMidiNearAnchor(sample.midi, anchor) : sample.midi;
    }

    if (displayMidi !== null) {
      this.trail.push({ timeSec: sample.songTimeSec, displayMidi, grade: result.grade });
      if (this.trail.length > 260) this.trail.splice(0, this.trail.length - 260);
    }

    this.maybeSpawnPopup(result, displayMidi);
  }

  /** Render one 60 fps frame at the given Web Audio `songTimeSec`. */
  public render(songTimeSec: number): void {
    const ctx = this.ctx;
    if (!ctx || this.cssWidth <= 0 || this.cssHeight <= 0) return;

    this.updateSmoothCenterMidi(songTimeSec);
    this.pruneExpired(songTimeSec);

    const playheadX = this.cssWidth * PLAYHEAD_RATIO;
    const pxPerSec = (this.cssWidth * (1 - PLAYHEAD_RATIO)) / LOOKAHEAD_SEC;
    const viewport: PitchDrawViewport = {
      width: this.cssWidth,
      height: this.cssHeight,
      playheadX,
      pxPerSec,
      centerMidi: this.centerMidi,
      verticalSpanSemitones: VERTICAL_SPAN_SEMITONES,
      transposeSemitones: this.transposeSemitones,
      songTimeSec,
      windowStartSec: songTimeSec - playheadX / pxPerSec,
      windowEndSec: songTimeSec + LOOKAHEAD_SEC + 0.25,
    };

    ctx.save();
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, viewport.width, viewport.height);

    drawStaffGrid(ctx, viewport);
    drawPlayheadBeam(ctx, viewport);
    drawNoteBars(ctx, viewport, this.bars, this.barHits);
    drawSingerTrail(ctx, viewport, this.trail, TRAIL_MAX_AGE_SEC);
    drawFloatingPopups(ctx, viewport, this.popups, POPUP_LIFETIME_MS);

    ctx.restore();
  }

  public destroy(): void {
    this.resizeObserver?.disconnect();
    this.clearLiveState();
  }

  private syncCanvasSize(): void {
    const rect = this.canvas.getBoundingClientRect();
    const width = Math.max(220, Math.round(rect.width || this.canvas.clientWidth || 960));
    const height = Math.max(84, Math.round(rect.height || this.canvas.clientHeight || 96));
    const dpr = typeof window !== 'undefined' ? Math.min(2, window.devicePixelRatio || 1) : 1;

    this.cssWidth = width;
    this.cssHeight = height;
    this.dpr = dpr;

    const targetW = Math.round(width * dpr);
    const targetH = Math.round(height * dpr);
    if (this.canvas.width !== targetW || this.canvas.height !== targetH) {
      this.canvas.width = targetW;
      this.canvas.height = targetH;
    }
  }

  private updateSmoothCenterMidi(songTimeSec: number): void {
    let sum = 0;
    let count = 0;
    for (const bar of this.bars) {
      if (bar.endSec < songTimeSec - 0.5) continue;
      if (bar.startSec > songTimeSec + 4.5) break;
      if (bar.isRap) continue;
      sum += bar.midi + this.transposeSemitones;
      count += 1;
    }
    if (count > 0) {
      this.centerMidi += (sum / count - this.centerMidi) * 0.06;
    }
  }

  private maybeSpawnPopup(result: FrameScoreResult, displayMidi: number | null): void {
    if (result.grade === 'inactive' || result.grade === 'miss') return;
    const now = performance.now();
    if (now - this.lastPopupAtMs < POPUP_MIN_GAP_MS && result.activeNoteId === this.lastPopupBarId) {
      return;
    }

    if (result.semitoneError !== null) {
      this.recentSignedErrors.push(result.semitoneError);
      if (this.recentSignedErrors.length > 14) this.recentSignedErrors.shift();
    }

    let label: string | null = null;
    let color = gradeHexColor(result.grade);
    if (result.grade === 'rap-hit') {
      label = 'RAP';
    } else if (result.grade === 'perfect') {
      const vibrato = detectQuickVibrato(this.recentSignedErrors);
      label = vibrato ? 'VIBRATO' : 'PERFECT';
      if (vibrato) color = '#fde047';
    } else if (result.grade === 'good') {
      label = 'GOOD';
    } else if (result.grade === 'ok') {
      label = 'OK';
    }

    if (!label) return;
    this.lastPopupAtMs = now;
    this.lastPopupBarId = result.activeNoteId;

    const yPx =
      displayMidi !== null
        ? midiToCanvasY(displayMidi, this.centerMidi, this.cssHeight, VERTICAL_SPAN_SEMITONES)
        : this.cssHeight * 0.42;
    const startYRatio = Math.max(0.18, Math.min(0.82, yPx / Math.max(1, this.cssHeight)));

    this.popups.push({ label, color, createdAtMs: now, startYRatio });
    if (this.popups.length > 8) this.popups.shift();
  }

  private pruneExpired(songTimeSec: number): void {
    while (this.trail.length > 0 && songTimeSec - (this.trail[0]?.timeSec ?? songTimeSec) > TRAIL_MAX_AGE_SEC) {
      this.trail.shift();
    }
    const now = performance.now();
    while (this.popups.length > 0 && now - (this.popups[0]?.createdAtMs ?? now) > POPUP_LIFETIME_MS) {
      this.popups.shift();
    }
  }
}

function foldMidiNearAnchor(midi: number, anchorMidi: number): number {
  return midi - Math.round((midi - anchorMidi) / 12) * 12;
}

function detectQuickVibrato(errors: readonly number[]): boolean {
  if (errors.length < 10) return false;
  let minVal = Infinity;
  let maxVal = -Infinity;
  let signFlips = 0;
  for (let i = 0; i < errors.length; i++) {
    const v = errors[i] ?? 0;
    if (v < minVal) minVal = v;
    if (v > maxVal) maxVal = v;
    if (i > 0) {
      const prev = errors[i - 1] ?? 0;
      if ((prev < 0 && v >= 0) || (prev > 0 && v <= 0)) signFlips += 1;
    }
  }
  return maxVal - minVal >= 0.28 && signFlips >= 3;
}
