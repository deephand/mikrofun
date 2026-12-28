/**
 * Pure Canvas 2D drawing primitives for `PitchStageCanvas`.
 *
 * Keeps geometric rendering (staff grid, playhead beam, SingStar note bars with
 * F0 contour & diagonal rap hatching, live singer trail, and floating grade popups)
 * decoupled from canvas lifecycle and state tracking.
 */

import type { NoteBar, ScoreGrade } from '../types/karaoke';
import { gradeHexColor } from './formatters';

export interface TrailPoint {
  readonly timeSec: number;
  readonly displayMidi: number;
  readonly grade: ScoreGrade;
}

export interface FloatingPopup {
  readonly label: string;
  readonly color: string;
  readonly createdAtMs: number;
  readonly startYRatio: number;
}

export interface BarHitProgress {
  hits: number;
  total: number;
  lastHitSec: number;
}

export interface PitchDrawViewport {
  readonly width: number;
  readonly height: number;
  readonly playheadX: number;
  readonly pxPerSec: number;
  readonly centerMidi: number;
  readonly verticalSpanSemitones: number;
  readonly transposeSemitones: number;
  readonly songTimeSec: number;
  readonly windowStartSec: number;
  readonly windowEndSec: number;
}

/** Map a continuous MIDI note number onto canvas Y pixels inside the padded stage viewport. */
export function midiToCanvasY(
  midi: number,
  centerMidi: number,
  height: number,
  verticalSpanSemitones: number,
): number {
  const paddingY = Math.min(22, Math.max(10, Math.round(height * 0.14)));
  const usableH = Math.max(40, height - paddingY * 2);
  const normalized = (centerMidi + verticalSpanSemitones / 2 - midi) / verticalSpanSemitones;
  return paddingY + Math.max(-0.15, Math.min(1.15, normalized)) * usableH;
}

/** Draw subtle horizontal pitch-lane guide lines (highlighting C octaves). */
export function drawStaffGrid(ctx: CanvasRenderingContext2D, vp: PitchDrawViewport): void {
  const minMidi = Math.floor(vp.centerMidi - vp.verticalSpanSemitones / 2);
  const maxMidi = Math.ceil(vp.centerMidi + vp.verticalSpanSemitones / 2);

  ctx.lineWidth = 1;
  for (let m = minMidi; m <= maxMidi; m++) {
    const y = midiToCanvasY(m, vp.centerMidi, vp.height, vp.verticalSpanSemitones);
    if (y < 6 || y > vp.height - 6) continue;
    const isC = ((m % 12) + 12) % 12 === 0;
    if (!isC && m % 2 !== 0) continue;
    ctx.strokeStyle = isC ? 'rgba(255,255,255,0.11)' : 'rgba(255,255,255,0.045)';
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(vp.width, y);
    ctx.stroke();
  }
}

/** Draw the glowing vertical playhead beam fixed at 25% X. */
export function drawPlayheadBeam(ctx: CanvasRenderingContext2D, vp: PitchDrawViewport): void {
  const glow = ctx.createLinearGradient(vp.playheadX - 24, 0, vp.playheadX + 24, 0);
  glow.addColorStop(0, 'rgba(139, 92, 246, 0)');
  glow.addColorStop(0.5, 'rgba(167, 139, 250, 0.22)');
  glow.addColorStop(1, 'rgba(139, 92, 246, 0)');
  ctx.fillStyle = glow;
  ctx.fillRect(vp.playheadX - 24, 0, 48, vp.height);

  ctx.strokeStyle = 'rgba(244, 244, 245, 0.72)';
  ctx.lineWidth = 1.75;
  ctx.beginPath();
  ctx.moveTo(vp.playheadX, 10);
  ctx.lineTo(vp.playheadX, vp.height - 10);
  ctx.stroke();
}

/** Render visible SingStar note bars, hatched rap bars, F0 contour ribbons, and live hit fills. */
export function drawNoteBars(
  ctx: CanvasRenderingContext2D,
  vp: PitchDrawViewport,
  bars: readonly NoteBar[],
  barHits: ReadonlyMap<number, BarHitProgress>,
): void {
  const barHeight = Math.max(13, Math.min(20, (vp.height / vp.verticalSpanSemitones) * 1.45));

  for (const bar of bars) {
    if (bar.endSec < vp.windowStartSec) continue;
    if (bar.startSec > vp.windowEndSec) break;

    const x = vp.playheadX + (bar.startSec - vp.songTimeSec) * vp.pxPerSec;
    const width = Math.max(8, (bar.endSec - bar.startSec) * vp.pxPerSec);
    const yCenter = midiToCanvasY(
      bar.midi + vp.transposeSemitones,
      vp.centerMidi,
      vp.height,
      vp.verticalSpanSemitones,
    );
    const yTop = yCenter - barHeight / 2;
    const isCurrent = vp.songTimeSec >= bar.startSec && vp.songTimeSec <= bar.endSec;

    const hitProgress = barHits.get(bar.id);
    const hitRatio = hitProgress && hitProgress.total > 0 ? hitProgress.hits / hitProgress.total : 0;

    ctx.save();
    drawRoundedRectPath(ctx, x, yTop, width, barHeight, barHeight / 2);

    if (bar.isRap) {
      ctx.fillStyle = isCurrent ? 'rgba(192, 132, 252, 0.42)' : 'rgba(168, 85, 247, 0.24)';
      ctx.fill();
      ctx.clip();
      drawDiagonalHatch(ctx, x, yTop, width, barHeight, 'rgba(233, 213, 255, 0.38)');
    } else {
      const grad = ctx.createLinearGradient(x, yTop, x + width, yTop + barHeight);
      grad.addColorStop(0, isCurrent ? 'rgba(56, 189, 248, 0.48)' : 'rgba(139, 92, 246, 0.34)');
      grad.addColorStop(1, isCurrent ? 'rgba(167, 139, 250, 0.48)' : 'rgba(56, 189, 248, 0.28)');
      ctx.fillStyle = grad;
      ctx.fill();
      ctx.clip();
    }

    if (hitRatio > 0.05 && vp.songTimeSec > bar.startSec) {
      const fillW = Math.min(width, Math.max(0, vp.playheadX - x));
      if (fillW > 1) {
        const fillGrad = ctx.createLinearGradient(x, yTop, x + fillW, yTop);
        fillGrad.addColorStop(0, bar.isRap ? 'rgba(216, 180, 254, 0.85)' : 'rgba(52, 211, 153, 0.85)');
        fillGrad.addColorStop(1, 'rgba(250, 204, 21, 0.92)');
        ctx.globalAlpha = Math.min(0.95, 0.35 + hitRatio * 0.65);
        ctx.fillStyle = fillGrad;
        ctx.fillRect(x, yTop, fillW, barHeight);
        ctx.globalAlpha = 1;
      }
    }

    if (!bar.isRap && bar.contour && bar.contour.length >= 2) {
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.42)';
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      for (let i = 0; i < bar.contour.length; i++) {
        const pt = bar.contour[i];
        if (!pt) continue;
        const cx = vp.playheadX + (pt.timeSec - vp.songTimeSec) * vp.pxPerSec;
        const cy = midiToCanvasY(
          pt.midi + vp.transposeSemitones,
          vp.centerMidi,
          vp.height,
          vp.verticalSpanSemitones,
        );
        if (i === 0) ctx.moveTo(cx, cy);
        else ctx.lineTo(cx, cy);
      }
      ctx.stroke();
    }
    ctx.restore();

    drawRoundedRectPath(ctx, x, yTop, width, barHeight, barHeight / 2);
    ctx.lineWidth = isCurrent ? 1.8 : 1;
    ctx.strokeStyle = bar.isRap
      ? isCurrent
        ? 'rgba(233, 213, 255, 0.95)'
        : 'rgba(192, 132, 252, 0.55)'
      : isCurrent
        ? 'rgba(125, 211, 252, 0.95)'
        : 'rgba(255, 255, 255, 0.28)';
    ctx.stroke();

    if (!bar.isRap && width >= 44 && bar.noteName) {
      ctx.fillStyle = 'rgba(248, 250, 252, 0.82)';
      ctx.font = '600 10px Inter, system-ui, sans-serif';
      ctx.textBaseline = 'middle';
      ctx.fillText(bar.noteName, x + 8, yCenter + 0.5);
    }
  }
}

/** Render the fading live singer pitch ribbon trail and glowing playhead cursor dot. */
export function drawSingerTrail(
  ctx: CanvasRenderingContext2D,
  vp: PitchDrawViewport,
  trail: readonly TrailPoint[],
  trailMaxAgeSec: number,
): void {
  if (trail.length === 0) return;

  for (let i = 1; i < trail.length; i++) {
    const prev = trail[i - 1];
    const curr = trail[i];
    if (!prev || !curr || curr.timeSec - prev.timeSec > 0.14) continue;

    const alpha = Math.max(0, Math.min(1, 1 - (vp.songTimeSec - curr.timeSec) / trailMaxAgeSec));
    if (alpha <= 0.02) continue;

    ctx.save();
    ctx.globalAlpha = alpha * 0.9;
    ctx.strokeStyle = gradeHexColor(curr.grade);
    ctx.lineWidth = 3.5;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(
      vp.playheadX + (prev.timeSec - vp.songTimeSec) * vp.pxPerSec,
      midiToCanvasY(prev.displayMidi, vp.centerMidi, vp.height, vp.verticalSpanSemitones),
    );
    ctx.lineTo(
      vp.playheadX + (curr.timeSec - vp.songTimeSec) * vp.pxPerSec,
      midiToCanvasY(curr.displayMidi, vp.centerMidi, vp.height, vp.verticalSpanSemitones),
    );
    ctx.stroke();
    ctx.restore();
  }

  const latest = trail[trail.length - 1];
  if (latest && Math.abs(vp.songTimeSec - latest.timeSec) <= 0.18) {
    const cy = midiToCanvasY(latest.displayMidi, vp.centerMidi, vp.height, vp.verticalSpanSemitones);
    const color = gradeHexColor(latest.grade);

    const halo = ctx.createRadialGradient(vp.playheadX, cy, 2, vp.playheadX, cy, 16);
    halo.addColorStop(0, color);
    halo.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = halo;
    ctx.beginPath();
    ctx.arc(vp.playheadX, cy, 16, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = '#ffffff';
    ctx.beginPath();
    ctx.arc(vp.playheadX, cy, 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.stroke();
  }
}

/** Render drifting floating grade popups (`PERFECT`, `GOOD`, `OK`, `VIBRATO`, `RAP`). */
export function drawFloatingPopups(
  ctx: CanvasRenderingContext2D,
  vp: PitchDrawViewport,
  popups: readonly FloatingPopup[],
  lifetimeMs: number,
): void {
  const now = performance.now();
  for (const popup of popups) {
    const progress = (now - popup.createdAtMs) / lifetimeMs;
    if (progress < 0 || progress >= 1) continue;

    const alpha = progress < 0.2 ? progress / 0.2 : 1 - (progress - 0.2) / 0.8;
    const y = popup.startYRatio * vp.height - progress * 34;

    ctx.save();
    ctx.globalAlpha = Math.max(0, Math.min(1, alpha));
    ctx.font = '800 12px Inter, system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.shadowColor = popup.color;
    ctx.shadowBlur = 12;
    ctx.fillStyle = popup.color;
    ctx.fillText(popup.label, vp.playheadX + 26, Math.max(18, y));
    ctx.restore();
  }
}

function drawRoundedRectPath(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  radius: number,
): void {
  const r = Math.min(radius, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

function drawDiagonalHatch(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  color: string,
): void {
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  for (let dx = -h; dx < w + h; dx += 8) {
    ctx.moveTo(x + dx, y + h);
    ctx.lineTo(x + dx + h, y);
  }
  ctx.stroke();
}
