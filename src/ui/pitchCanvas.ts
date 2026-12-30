/**
 * 60 fps DPR-scaled Canvas 2D Aurora Melody Horizon pitch stage.
 *
 * Playhead sits at `25% X` with a `3.8 s` lookahead window, smoothly auto-panning
 * phrase Y-axis, reactive mic-energy aura, zero-GC 24-particle stardust pool, and
 * 1.8 s tapered comet voice trail. Delegates drawing primitives to `pitchCanvasDraw.ts`.
 */

import type { FrameScoreResult, MicPitchSample, NoteBar, ScoreGrade } from '../types/karaoke';
import { gradeHexColor } from './formatters';
import {
  drawFloatingPopups,
  drawNoteBars,
  drawPlayheadBeam,
  drawSingerTrail,
  drawStaffGrid,
  drawStardustSparks,
  midiToCanvasY,
  type BarHitProgress,
  type FloatingPopup,
  type PitchDrawViewport,
  type StardustParticle,
  type TrailPoint,
} from './pitchCanvasDraw';

const PLAYHEAD_RATIO = 0.25;
const LOOKAHEAD_SEC = 3.8;
const VERTICAL_SPAN_SEMITONES = 18;
const DEFAULT_CENTER_MIDI = 60;
const TRAIL_MAX_AGE_SEC = 1.8;
const POPUP_LIFETIME_MS = 900;
const POPUP_MIN_GAP_MS = 420;
const MAX_STARDUST_PARTICLES = 24;
const SPARK_SPAWN_MIN_GAP_MS = 52;
const SPARK_COLORS: readonly string[] = ['#fde68a', '#6ee7b7', '#ffffff', '#bae6fd'];

/** High-DPI Canvas 2D controller for scrolling karaoke pitch bars and live singer feedback. */
export class PitchStageCanvas {
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D | null;
  private readonly resizeObserver: ResizeObserver | null;

  private cssWidth = 960;
  private cssHeight = 118;
  private dpr = 1;

  private bars: readonly NoteBar[] = [];
  private transposeSemitones = 0;
  private octaveInvariant = true;
  private centerMidi = DEFAULT_CENTER_MIDI;

  private readonly trail: TrailPoint[] = [];
  private readonly popups: FloatingPopup[] = [];
  private readonly barHits = new Map<number, BarHitProgress>();
  private readonly sparks: StardustParticle[] = createSparkPool(MAX_STARDUST_PARTICLES);
  private sparkCursor = 0;
  private sparkSeed = 1337;
  private lastSparkAtMs = 0;
  private lastRenderNowMs = 0;

  private liveEnergy = 0;
  private liveGrade: ScoreGrade = 'inactive';
  private liveGradeUntilMs = 0;
  private lastPopupAtMs = 0;
  private lastPopupBarId: number | null = null;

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

  /** Replace the active song's note bars and snap Y-axis toward the median opening melody phrase. */
  public setNoteBars(bars: readonly NoteBar[], resetVisualHistory = true): void {
    this.bars = bars;
    if (resetVisualHistory) {
      this.clearLiveState();
      const openingMidis: number[] = [];
      for (const bar of bars) {
        if (bar.isRap) continue;
        openingMidis.push(bar.midi + this.transposeSemitones);
        if (openingMidis.length >= 8) break;
      }
      const initialMedian = computeMedianMidi(openingMidis);
      if (initialMedian !== null) {
        this.centerMidi = initialMedian;
      }
    }
  }

  /** Update transpose and octave-invariance display alignment. */
  public setPitchOptions(options: { octaveInvariant?: boolean; transposeSemitones?: number }): void {
    if (options.octaveInvariant !== undefined) this.octaveInvariant = options.octaveInvariant;
    if (options.transposeSemitones !== undefined) this.transposeSemitones = options.transposeSemitones;
  }

  /** Clear live trail, stardust sparks, bar hit fills, and floating popups (e.g. on seek or track switch). */
  public clearLiveState(): void {
    this.trail.length = 0;
    this.popups.length = 0;
    this.barHits.clear();
    for (const p of this.sparks) {
      p.active = false;
    }
    this.liveEnergy = 0;
    this.liveGrade = 'inactive';
    this.liveGradeUntilMs = 0;
    this.lastPopupBarId = null;
  }

  /** Record one scored live (or simulated) singer pitch sample onto the stage canvas. */
  public recordSingerFrame(sample: MicPitchSample, result: FrameScoreResult): void {
    const now = performance.now();
    const activeBar =
      result.activeNoteId !== null
        ? (this.bars.find((b) => b.id === result.activeNoteId) ?? null)
        : null;

    // Smoothly track mic RMS energy (`[0, 1]`) with a perceptual curve for the reactive playhead aura
    const normalizedRms = sample.voiced
      ? Math.max(0, Math.min(1, Math.pow(Math.max(0, sample.rms) * 5.5, 0.55)))
      : 0;
    this.liveEnergy = Math.max(this.liveEnergy * 0.72, normalizedRms);

    if (result.grade !== 'inactive') {
      this.liveGrade = result.grade;
      this.liveGradeUntilMs = now + 260;
    }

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
      const point: TrailPoint = {
        timeSec: sample.songTimeSec,
        displayMidi,
        grade: result.grade,
        createdAtMs: now,
      };
      const last = this.trail[this.trail.length - 1];
      if (last && sample.songTimeSec < last.timeSec - 0.05) {
        this.trail.length = 0;
        this.trail.push(point);
      } else if (last && sample.songTimeSec <= last.timeSec + 0.004) {
        this.trail[this.trail.length - 1] = point;
      } else {
        this.trail.push(point);
        if (this.trail.length > 240) this.trail.splice(0, this.trail.length - 240);
      }

      if (result.grade === 'perfect' || result.grade === 'good') {
        this.maybeSpawnStardust(now, displayMidi, result.grade);
      }
    }

    this.maybeSpawnPopup(result, displayMidi);
  }

  /** Render one 60 fps frame at the given Web Audio `songTimeSec`. */
  public render(songTimeSec: number): void {
    const ctx = this.ctx;
    if (!ctx || this.cssWidth <= 0 || this.cssHeight <= 0) return;

    const now = performance.now();
    const dtSec = this.lastRenderNowMs > 0 ? Math.min(0.05, Math.max(0.004, (now - this.lastRenderNowMs) / 1000)) : 0.016;
    this.lastRenderNowMs = now;

    this.updateSmoothCenterMidi(songTimeSec);
    this.pruneExpired(songTimeSec, now);
    this.stepSparks(dtSec);

    // Gently breathe down mic aura energy when silent
    this.liveEnergy *= Math.pow(0.06, dtSec);
    if (this.liveEnergy < 0.005) this.liveEnergy = 0;
    if (now > this.liveGradeUntilMs) {
      this.liveGrade = 'inactive';
    }

    const playheadX = this.cssWidth * PLAYHEAD_RATIO;
    const pxPerSec = (this.cssWidth * (1 - PLAYHEAD_RATIO)) / LOOKAHEAD_SEC;
    const latest = this.trail[this.trail.length - 1];
    const latestWallAgeSec = latest ? (now - latest.createdAtMs) / 1000 : Infinity;
    const liveCursorY =
      latest && Math.abs(songTimeSec - latest.timeSec) <= 0.22 && latestWallAgeSec <= 0.25
        ? midiToCanvasY(latest.displayMidi, this.centerMidi, this.cssHeight, VERTICAL_SPAN_SEMITONES)
        : null;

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
      nowMs: now,
      liveEnergy: this.liveEnergy,
      liveGrade: this.liveGrade,
      liveCursorY,
    };

    ctx.save();
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, viewport.width, viewport.height);

    drawStaffGrid(ctx, viewport);
    drawPlayheadBeam(ctx, viewport);
    drawNoteBars(ctx, viewport, this.bars, this.barHits);
    drawStardustSparks(ctx, this.sparks);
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
    const height = Math.max(96, Math.round(rect.height || this.canvas.clientHeight || 118));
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
    const visibleMidis: number[] = [];
    for (const bar of this.bars) {
      if (bar.endSec < songTimeSec - 0.5) continue;
      if (bar.startSec > songTimeSec + 4.5) break;
      if (bar.isRap) continue;
      visibleMidis.push(bar.midi + this.transposeSemitones);
    }
    const targetMedian = computeMedianMidi(visibleMidis);
    if (targetMedian !== null) {
      this.centerMidi += (targetMedian - this.centerMidi) * 0.06;
    }
  }

  private maybeSpawnStardust(nowMs: number, displayMidi: number, grade: ScoreGrade): void {
    if (nowMs - this.lastSparkAtMs < SPARK_SPAWN_MIN_GAP_MS) return;
    this.lastSparkAtMs = nowMs;

    const slot = this.sparks[this.sparkCursor];
    this.sparkCursor = (this.sparkCursor + 1) % this.sparks.length;
    if (!slot) return;

    const playheadX = this.cssWidth * PLAYHEAD_RATIO;
    const cy = midiToCanvasY(displayMidi, this.centerMidi, this.cssHeight, VERTICAL_SPAN_SEMITONES);

    const r1 = this.nextRand();
    const r2 = this.nextRand();
    const r3 = this.nextRand();
    const colorIdx = grade === 'perfect' ? Math.floor(r3 * 3) : 1 + Math.floor(r3 * 3);

    slot.active = true;
    slot.x = playheadX + (r1 - 0.5) * 6;
    slot.y = cy + (r2 - 0.5) * 8;
    slot.vx = -(24 + r1 * 28);
    slot.vy = -(10 + r2 * 22);
    slot.ageSec = 0;
    slot.maxAgeSec = 0.55 + r3 * 0.2;
    slot.radius = 1.2 + r1 * 1.4;
    slot.color = SPARK_COLORS[colorIdx % SPARK_COLORS.length] ?? '#fde68a';
  }

  private stepSparks(dtSec: number): void {
    for (let i = 0; i < this.sparks.length; i++) {
      const p = this.sparks[i];
      if (!p || !p.active) continue;
      p.ageSec += dtSec;
      if (p.ageSec >= p.maxAgeSec) {
        p.active = false;
        continue;
      }
      p.x += p.vx * dtSec;
      p.y += p.vy * dtSec;
      p.vy *= 0.985;
    }
  }

  private nextRand(): number {
    this.sparkSeed = (this.sparkSeed * 1664525 + 1013904223) >>> 0;
    return this.sparkSeed / 0xffffffff;
  }

  private maybeSpawnPopup(result: FrameScoreResult, displayMidi: number | null): void {
    const label = resolvePopupLabel(result);
    if (!label) return;
    const now = performance.now();
    if (now - this.lastPopupAtMs < POPUP_MIN_GAP_MS && result.activeNoteId === this.lastPopupBarId) {
      return;
    }

    const color = label === 'VIBRATO' ? '#fde047' : gradeHexColor(result.grade);
    this.lastPopupAtMs = now;
    this.lastPopupBarId = result.activeNoteId;

    const yPx =
      displayMidi !== null
        ? midiToCanvasY(displayMidi, this.centerMidi, this.cssHeight, VERTICAL_SPAN_SEMITONES)
        : this.cssHeight * 0.42;
    const startYRatio = Math.max(0.2, Math.min(0.8, yPx / Math.max(1, this.cssHeight)));

    this.popups.push({ label, color, createdAtMs: now, startYRatio });
    if (this.popups.length > 6) this.popups.shift();
  }

  private pruneExpired(songTimeSec: number, now: number): void {
    while (this.trail.length > 0) {
      const oldest = this.trail[0];
      if (!oldest) break;
      const songAgeSec = songTimeSec - oldest.timeSec;
      const wallAgeSec = (now - oldest.createdAtMs) / 1000;
      if (songAgeSec > TRAIL_MAX_AGE_SEC || wallAgeSec > TRAIL_MAX_AGE_SEC) {
        this.trail.shift();
      } else {
        break;
      }
    }
    while (this.popups.length > 0 && now - (this.popups[0]?.createdAtMs ?? now) > POPUP_LIFETIME_MS) {
      this.popups.shift();
    }
  }
}

/** Compute the median of non-empty MIDI pitches so single-bar outliers cannot yank the pitch camera. */
export function computeMedianMidi(values: readonly number[]): number | null {
  if (values.length === 0) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  if (sorted.length % 2 === 1) {
    return sorted[mid] ?? null;
  }
  const lo = sorted[mid - 1];
  const hi = sorted[mid];
  return lo !== undefined && hi !== undefined ? (lo + hi) * 0.5 : null;
}

/** Resolve the floating feedback popup label, gating `VIBRATO` strictly on scoring's same-bar `hasVibrato` flag. */
export function resolvePopupLabel(result: FrameScoreResult): 'VIBRATO' | 'PERFECT' | 'GOOD' | null {
  if (result.grade === 'perfect') {
    return result.hasVibrato === true ? 'VIBRATO' : 'PERFECT';
  }
  if (result.grade === 'good') {
    return 'GOOD';
  }
  return null;
}

function createSparkPool(size: number): StardustParticle[] {
  const pool: StardustParticle[] = [];
  for (let i = 0; i < size; i++) {
    pool.push({
      active: false,
      x: 0,
      y: 0,
      vx: 0,
      vy: 0,
      ageSec: 0,
      maxAgeSec: 0.65,
      radius: 1.6,
      color: '#fde68a',
    });
  }
  return pool;
}

function foldMidiNearAnchor(midi: number, anchorMidi: number): number {
  return midi - Math.round((midi - anchorMidi) / 12) * 12;
}
