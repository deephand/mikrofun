/**
 * Pure Canvas 2D drawing primitives for `PitchStageCanvas` ("Aurora Melody Horizon").
 *
 * Implements refined Apple Music Sing / Alto's Odyssey cinema-magic primitives:
 *  1. Whisper-faint vertically-faded horizon staff lines (`0.035` alpha).
 *  2. Liquid-glass note capsules with top specular rim, continuous silk melody thread,
 *     and progressive left-to-right emerald-to-gold hit glow.
 *  3. Reactive vertically-tapered light-prism playhead with breathing mic-energy aura.
 *  4. Delicate pre-allocated 24-particle stardust motes on Perfect/Good hits.
 *  5. Smooth quadratic-curve tapered comet voice trail + double-halo head dot.
 */

import type { NoteBar, ScoreGrade } from '../types/karaoke';
import { gradeHexColor } from './formatters';

export interface TrailPoint {
  readonly timeSec: number;
  readonly displayMidi: number;
  readonly grade: ScoreGrade;
  readonly createdAtMs: number;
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

/** Pre-allocated mutable particle slot inside the zero-GC stardust pool. */
export interface StardustParticle {
  active: boolean;
  x: number;
  y: number;
  vx: number;
  vy: number;
  ageSec: number;
  maxAgeSec: number;
  radius: number;
  color: string;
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
  /** Wall-clock `performance.now()` timestamp so trails dissolve smoothly even when playback is paused. */
  readonly nowMs: number;
  /** Smoothed live microphone RMS energy normalized into `[0, 1]`. */
  readonly liveEnergy: number;
  /** Latest active singing grade for reactive prism tinting. */
  readonly liveGrade: ScoreGrade;
  /** Optional Y pixel of the active singer pitch at the playhead. */
  readonly liveCursorY: number | null;
}

/** Map a continuous MIDI note number onto canvas Y pixels inside the padded stage viewport. */
export function midiToCanvasY(
  midi: number,
  centerMidi: number,
  height: number,
  verticalSpanSemitones: number,
): number {
  const paddingY = Math.min(20, Math.max(10, Math.round(height * 0.13)));
  const usableH = Math.max(44, height - paddingY * 2);
  const normalized = (centerMidi + verticalSpanSemitones / 2 - midi) / verticalSpanSemitones;
  return paddingY + Math.max(-0.14, Math.min(1.14, normalized)) * usableH;
}

/** 1. Draw whisper-faint vertically-faded horizon staff lines (`~0.035` alpha). */
export function drawStaffGrid(ctx: CanvasRenderingContext2D, vp: PitchDrawViewport): void {
  const minMidi = Math.floor(vp.centerMidi - vp.verticalSpanSemitones / 2);
  const maxMidi = Math.ceil(vp.centerMidi + vp.verticalSpanSemitones / 2);

  ctx.lineWidth = 1;
  for (let m = minMidi; m <= maxMidi; m++) {
    const y = midiToCanvasY(m, vp.centerMidi, vp.height, vp.verticalSpanSemitones);
    if (y < 6 || y > vp.height - 6) continue;
    const isC = ((m % 12) + 12) % 12 === 0;
    if (!isC && m % 2 !== 0) continue;

    // Soft vertical mist fade toward top and bottom edges
    const edgeFade = Math.sin(Math.PI * Math.max(0.05, Math.min(0.95, y / Math.max(1, vp.height))));
    const baseAlpha = isC ? 0.068 : 0.035;
    ctx.strokeStyle = `rgba(255, 255, 255, ${(baseAlpha * edgeFade).toFixed(4)})`;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(vp.width, y);
    ctx.stroke();
  }
}

/** 3. Draw the reactive vertically-tapered light-prism playhead + breathing mic-energy aura. */
export function drawPlayheadBeam(ctx: CanvasRenderingContext2D, vp: PitchDrawViewport): void {
  const tint = prismTintRgb(vp.liveGrade);
  const energy = Math.max(0, Math.min(1, vp.liveEnergy));
  const auraCenterY = vp.liveCursorY ?? vp.height * 0.5;

  // Breathing radial aura reacting to live mic RMS volume & accuracy tint
  const auraRadius = 26 + energy * 32;
  const auraAlpha = 0.1 + energy * 0.24;
  const aura = ctx.createRadialGradient(
    vp.playheadX,
    auraCenterY,
    2,
    vp.playheadX,
    auraCenterY,
    auraRadius,
  );
  aura.addColorStop(0, `rgba(${tint}, ${auraAlpha.toFixed(3)})`);
  aura.addColorStop(0.55, `rgba(${tint}, ${(auraAlpha * 0.32).toFixed(3)})`);
  aura.addColorStop(1, `rgba(${tint}, 0)`);
  ctx.fillStyle = aura;
  ctx.beginPath();
  ctx.arc(vp.playheadX, auraCenterY, auraRadius, 0, Math.PI * 2);
  ctx.fill();

  // Wide soft prism ribbon tapering smoothly to 0 at top & bottom
  const ribbonW = 16 + energy * 10;
  const hGlow = ctx.createLinearGradient(vp.playheadX - ribbonW, 0, vp.playheadX + ribbonW, 0);
  hGlow.addColorStop(0, `rgba(${tint}, 0)`);
  hGlow.addColorStop(0.5, `rgba(${tint}, ${(0.12 + energy * 0.12).toFixed(3)})`);
  hGlow.addColorStop(1, `rgba(${tint}, 0)`);
  ctx.fillStyle = hGlow;
  ctx.fillRect(vp.playheadX - ribbonW, 4, ribbonW * 2, vp.height - 8);

  // Vertically tapered luminous core filament
  const vCore = ctx.createLinearGradient(0, 4, 0, vp.height - 4);
  vCore.addColorStop(0, `rgba(${tint}, 0)`);
  vCore.addColorStop(0.2, `rgba(255, 255, 255, ${(0.45 + energy * 0.25).toFixed(3)})`);
  vCore.addColorStop(0.5, `rgba(255, 255, 255, ${(0.75 + energy * 0.22).toFixed(3)})`);
  vCore.addColorStop(0.8, `rgba(255, 255, 255, ${(0.45 + energy * 0.25).toFixed(3)})`);
  vCore.addColorStop(1, `rgba(${tint}, 0)`);
  ctx.strokeStyle = vCore;
  ctx.lineWidth = 1.6 + energy * 0.6;
  ctx.beginPath();
  ctx.moveTo(vp.playheadX, 4);
  ctx.lineTo(vp.playheadX, vp.height - 4);
  ctx.stroke();
}

/** 2. Render silk phrase thread + liquid-glass note capsules with specular top rim & emerald-to-gold hit glow. */
export function drawNoteBars(
  ctx: CanvasRenderingContext2D,
  vp: PitchDrawViewport,
  bars: readonly NoteBar[],
  barHits: ReadonlyMap<number, BarHitProgress>,
): void {
  const barHeight = Math.max(14, Math.min(21, (vp.height / vp.verticalSpanSemitones) * 1.48));

  // Subtle continuous silk melody thread linking consecutive melodic notes in a phrase
  drawSilkMelodyThread(ctx, vp, bars);

  for (const bar of bars) {
    if (bar.endSec < vp.windowStartSec) continue;
    if (bar.startSec > vp.windowEndSec) break;

    const x = vp.playheadX + (bar.startSec - vp.songTimeSec) * vp.pxPerSec;
    const width = Math.max(10, (bar.endSec - bar.startSec) * vp.pxPerSec);
    const yCenter = midiToCanvasY(
      bar.midi + vp.transposeSemitones,
      vp.centerMidi,
      vp.height,
      vp.verticalSpanSemitones,
    );
    const yTop = yCenter - barHeight / 2;
    const radius = barHeight / 2;
    const isCurrent = vp.songTimeSec >= bar.startSec && vp.songTimeSec <= bar.endSec;

    const hitProgress = barHits.get(bar.id);
    const hitRatio = hitProgress && hitProgress.total > 0 ? hitProgress.hits / hitProgress.total : 0;

    ctx.save();
    drawRoundedRectPath(ctx, x, yTop, width, barHeight, radius);

    if (bar.isRap) {
      ctx.fillStyle = isCurrent ? 'rgba(192, 132, 252, 0.34)' : 'rgba(168, 85, 247, 0.18)';
      ctx.fill();
      ctx.clip();
      drawDiagonalHatch(ctx, x, yTop, width, barHeight, 'rgba(233, 213, 255, 0.28)');
    } else {
      // Frosted liquid-glass body gradient
      const glassGrad = ctx.createLinearGradient(x, yTop, x, yTop + barHeight);
      if (isCurrent) {
        glassGrad.addColorStop(0, 'rgba(186, 230, 253, 0.36)');
        glassGrad.addColorStop(0.5, 'rgba(125, 211, 252, 0.28)');
        glassGrad.addColorStop(1, 'rgba(139, 92, 246, 0.26)');
      } else {
        glassGrad.addColorStop(0, 'rgba(255, 255, 255, 0.16)');
        glassGrad.addColorStop(0.45, 'rgba(139, 92, 246, 0.22)');
        glassGrad.addColorStop(1, 'rgba(56, 189, 248, 0.18)');
      }
      ctx.fillStyle = glassGrad;
      ctx.fill();
      ctx.clip();
    }

    // Progressive left-to-right emerald-to-gold liquid hit glow
    if (hitRatio > 0.04 && vp.songTimeSec > bar.startSec) {
      const fillW = Math.min(width, Math.max(0, vp.playheadX - x));
      if (fillW > 1) {
        const fillGrad = ctx.createLinearGradient(x, yTop, x + fillW, yTop);
        fillGrad.addColorStop(0, bar.isRap ? 'rgba(192, 132, 252, 0.78)' : 'rgba(16, 185, 129, 0.82)');
        fillGrad.addColorStop(0.62, bar.isRap ? 'rgba(216, 180, 254, 0.88)' : 'rgba(52, 211, 153, 0.90)');
        fillGrad.addColorStop(1, 'rgba(251, 191, 36, 0.95)');
        ctx.globalAlpha = Math.min(0.96, 0.38 + hitRatio * 0.62);
        ctx.fillStyle = fillGrad;
        ctx.fillRect(x, yTop, fillW, barHeight);
        ctx.globalAlpha = 1;
      }
    }

    // Smooth silk F0 pitch curve threading through the glass capsule
    if (!bar.isRap && bar.contour && bar.contour.length >= 2) {
      ctx.strokeStyle = isCurrent ? 'rgba(255, 255, 255, 0.72)' : 'rgba(255, 255, 255, 0.42)';
      ctx.lineWidth = isCurrent ? 1.7 : 1.3;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.beginPath();
      let prevX = 0;
      let prevY = 0;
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
        if (i === 0) {
          ctx.moveTo(cx, cy);
        } else {
          const midX = (prevX + cx) * 0.5;
          const midY = (prevY + cy) * 0.5;
          ctx.quadraticCurveTo(prevX, prevY, midX, midY);
        }
        prevX = cx;
        prevY = cy;
      }
      ctx.lineTo(prevX, prevY);
      ctx.stroke();
    }

    // Delicate top specular highlight rim inside the glass capsule
    if (!bar.isRap && width > 14) {
      ctx.strokeStyle = isCurrent ? 'rgba(255, 255, 255, 0.44)' : 'rgba(255, 255, 255, 0.22)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x + radius * 0.65, yTop + 1.25);
      ctx.lineTo(x + width - radius * 0.65, yTop + 1.25);
      ctx.stroke();
    }
    ctx.restore();

    // Crisp outer glass edge
    drawRoundedRectPath(ctx, x, yTop, width, barHeight, radius);
    ctx.lineWidth = isCurrent ? 1.5 : 1;
    ctx.strokeStyle = bar.isRap
      ? isCurrent
        ? 'rgba(233, 213, 255, 0.85)'
        : 'rgba(192, 132, 252, 0.36)'
      : isCurrent
        ? 'rgba(165, 243, 252, 0.88)'
        : 'rgba(255, 255, 255, 0.20)';
    ctx.stroke();

    if (!bar.isRap && width >= 48 && bar.noteName) {
      ctx.fillStyle = 'rgba(248, 250, 252, 0.78)';
      ctx.font = '600 10px Inter, system-ui, sans-serif';
      ctx.textBaseline = 'middle';
      ctx.fillText(bar.noteName, x + 9, yCenter + 0.5);
    }
  }
}

/** 4. Render delicate glowing stardust motes drifting smoothly leftward & upward from playhead hits. */
export function drawStardustSparks(
  ctx: CanvasRenderingContext2D,
  sparks: readonly StardustParticle[],
): void {
  for (let i = 0; i < sparks.length; i++) {
    const p = sparks[i];
    if (!p || !p.active) continue;
    const progress = p.ageSec / Math.max(0.05, p.maxAgeSec);
    if (progress >= 1) continue;

    const fade = progress < 0.16 ? progress / 0.16 : Math.pow(1 - (progress - 0.16) / 0.84, 1.5);
    const alpha = Math.max(0, Math.min(0.9, fade * 0.85));
    const r = p.radius * (1 - progress * 0.3);

    ctx.save();
    ctx.globalAlpha = alpha * 0.38;
    ctx.fillStyle = p.color;
    ctx.beginPath();
    ctx.arc(p.x, p.y, r * 2.4, 0, Math.PI * 2);
    ctx.fill();

    ctx.globalAlpha = alpha;
    ctx.fillStyle = p.color;
    ctx.beginPath();
    ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }
}

/**
 * Pure continuity gate preventing zero-dx vertical pills (frozen timestamps) and
 * jarring vertical slashes (single-frame octave/noise spikes > 6 semitones).
 */
export function shouldConnectTrailPoints(prev: TrailPoint, curr: TrailPoint): boolean {
  const dt = curr.timeSec - prev.timeSec;
  if (dt <= 0.004 || dt > 0.14 + 1e-6) return false;
  return Math.abs(curr.displayMidi - prev.displayMidi) <= 6;
}

/** 5. Render smooth quadratic-curve tapered comet voice trail + luminous double-halo head dot. */
export function drawSingerTrail(
  ctx: CanvasRenderingContext2D,
  vp: PitchDrawViewport,
  trail: readonly TrailPoint[],
  trailMaxAgeSec: number,
): void {
  if (trail.length === 0) return;

  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  for (let i = 1; i < trail.length; i++) {
    const prev = trail[i - 1];
    const curr = trail[i];
    if (!prev || !curr || !shouldConnectTrailPoints(prev, curr)) continue;

    const effectiveAgeSec = Math.max(
      vp.songTimeSec - curr.timeSec,
      (vp.nowMs - curr.createdAtMs) / 1000,
    );
    const ageRatio = effectiveAgeSec / trailMaxAgeSec;
    const life = Math.max(0, Math.min(1, 1 - ageRatio));
    if (life <= 0.02) continue;

    const x0 = vp.playheadX + (prev.timeSec - vp.songTimeSec) * vp.pxPerSec;
    const y0 = midiToCanvasY(prev.displayMidi, vp.centerMidi, vp.height, vp.verticalSpanSemitones);
    const x1 = vp.playheadX + (curr.timeSec - vp.songTimeSec) * vp.pxPerSec;
    const y1 = midiToCanvasY(curr.displayMidi, vp.centerMidi, vp.height, vp.verticalSpanSemitones);

    const next = trail[i + 1];
    let endX = x1;
    let endY = y1;
    if (next && shouldConnectTrailPoints(curr, next)) {
      const x2 = vp.playheadX + (next.timeSec - vp.songTimeSec) * vp.pxPerSec;
      const y2 = midiToCanvasY(next.displayMidi, vp.centerMidi, vp.height, vp.verticalSpanSemitones);
      endX = (x1 + x2) * 0.5;
      endY = (y1 + y2) * 0.5;
    }

    const prevPrev = i > 1 ? trail[i - 2] : undefined;
    const hasPrevPrev = Boolean(prevPrev && shouldConnectTrailPoints(prevPrev, prev));
    const startX = hasPrevPrev ? (x0 + x1) * 0.5 : x0;
    const startY = hasPrevPrev ? (y0 + y1) * 0.5 : y0;

    const isInactive = curr.grade === 'inactive';
    const color = isInactive ? '#cbd5e1' : gradeHexColor(curr.grade);
    const alphaScale = isInactive ? 0.55 : 1.0;
    const widthCore = 0.5 + Math.pow(life, 1.35) * 2.6;

    // Soft outer comet bloom
    ctx.globalAlpha = life * life * 0.24 * alphaScale;
    ctx.strokeStyle = color;
    ctx.lineWidth = widthCore * 2.0;
    ctx.beginPath();
    ctx.moveTo(startX, startY);
    ctx.quadraticCurveTo(x1, y1, endX, endY);
    ctx.stroke();

    // Crisp luminous inner comet filament
    ctx.globalAlpha = Math.pow(life, 1.15) * 0.92 * alphaScale;
    ctx.strokeStyle = color;
    ctx.lineWidth = widthCore;
    ctx.beginPath();
    ctx.moveTo(startX, startY);
    ctx.quadraticCurveTo(x1, y1, endX, endY);
    ctx.stroke();
  }
  ctx.restore();

  // Luminous double-halo comet head dot at playhead (also fades by wall-clock age on pause)
  const latest = trail[trail.length - 1];
  const latestWallAgeSec = latest ? (vp.nowMs - latest.createdAtMs) / 1000 : Infinity;
  if (latest && Math.abs(vp.songTimeSec - latest.timeSec) <= 0.18 && latestWallAgeSec <= 0.22) {
    const cy = midiToCanvasY(latest.displayMidi, vp.centerMidi, vp.height, vp.verticalSpanSemitones);
    const isInactive = latest.grade === 'inactive';
    const color = isInactive ? '#cbd5e1' : gradeHexColor(latest.grade);

    // Outer ambient halo
    const outerHalo = ctx.createRadialGradient(vp.playheadX, cy, 2, vp.playheadX, cy, isInactive ? 14 : 18);
    outerHalo.addColorStop(0, isInactive ? 'rgba(203, 213, 225, 0.55)' : color);
    outerHalo.addColorStop(0.45, isInactive ? 'rgba(203, 213, 225, 0.20)' : color + '55');
    outerHalo.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = outerHalo;
    ctx.beginPath();
    ctx.arc(vp.playheadX, cy, isInactive ? 14 : 18, 0, Math.PI * 2);
    ctx.fill();

    // Inner concentrated halo
    const innerHalo = ctx.createRadialGradient(vp.playheadX, cy, 1, vp.playheadX, cy, 8);
    innerHalo.addColorStop(0, 'rgba(255, 255, 255, 0.92)');
    innerHalo.addColorStop(0.55, color);
    innerHalo.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = innerHalo;
    ctx.beginPath();
    ctx.arc(vp.playheadX, cy, 8, 0, Math.PI * 2);
    ctx.fill();

    // Crisp bright white star core
    ctx.fillStyle = '#ffffff';
    ctx.beginPath();
    ctx.arc(vp.playheadX, cy, isInactive ? 3.2 : 3.9, 0, Math.PI * 2);
    ctx.fill();
  }
}

/** Render subtle drifting grade micro-popups (`PERFECT`, `GOOD`, `VIBRATO`). */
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
    const y = popup.startYRatio * vp.height - progress * 30;

    ctx.save();
    ctx.globalAlpha = Math.max(0, Math.min(0.88, alpha * 0.88));
    ctx.font = '700 11px Inter, system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.shadowColor = popup.color;
    ctx.shadowBlur = 10;
    ctx.fillStyle = popup.color;
    ctx.fillText(popup.label, vp.playheadX + 26, Math.max(16, y));
    ctx.restore();
  }
}

const SILK_THREAD_MAX_GAP_SEC = 0.85;
const SILK_THREAD_MAX_SEMITONE_JUMP = 12;

/** Return true when two consecutive melodic bars are close enough in time and pitch to draw a silk thread. */
export function shouldConnectSilkMelodyNotes(
  prevEndSec: number,
  nextStartSec: number,
  prevMidi: number,
  nextMidi: number,
): boolean {
  return (
    nextStartSec - prevEndSec <= SILK_THREAD_MAX_GAP_SEC &&
    Math.abs(nextMidi - prevMidi) <= SILK_THREAD_MAX_SEMITONE_JUMP
  );
}

function drawSilkMelodyThread(
  ctx: CanvasRenderingContext2D,
  vp: PitchDrawViewport,
  bars: readonly NoteBar[],
): void {
  let prevEndX = 0;
  let prevY = 0;
  let prevEndSec = -999;
  let prevMidi = 0;
  let hasPrev = false;

  ctx.save();
  ctx.strokeStyle = 'rgba(167, 139, 250, 0.22)';
  ctx.lineWidth = 1.4;
  ctx.lineCap = 'round';
  ctx.beginPath();

  for (const bar of bars) {
    if (bar.isRap) continue;
    if (bar.endSec < vp.windowStartSec - 0.6) continue;
    if (bar.startSec > vp.windowEndSec + 0.6) break;

    const startX = vp.playheadX + (bar.startSec - vp.songTimeSec) * vp.pxPerSec;
    const endX = vp.playheadX + (bar.endSec - vp.songTimeSec) * vp.pxPerSec;
    const y = midiToCanvasY(
      bar.midi + vp.transposeSemitones,
      vp.centerMidi,
      vp.height,
      vp.verticalSpanSemitones,
    );

    if (hasPrev && shouldConnectSilkMelodyNotes(prevEndSec, bar.startSec, prevMidi, bar.midi)) {
      const midX = (prevEndX + startX) * 0.5;
      ctx.moveTo(prevEndX, prevY);
      ctx.bezierCurveTo(midX, prevY, midX, y, startX, y);
    }

    prevEndX = endX;
    prevY = y;
    prevEndSec = bar.endSec;
    prevMidi = bar.midi;
    hasPrev = true;
  }
  ctx.stroke();
  ctx.restore();
}

function prismTintRgb(grade: ScoreGrade): string {
  switch (grade) {
    case 'perfect':
      return '52, 211, 153';
    case 'good':
      return '56, 189, 248';
    case 'ok':
      return '251, 191, 36';
    case 'miss':
      return '251, 113, 133';
    case 'rap-hit':
      return '192, 132, 252';
    case 'inactive':
      return '167, 139, 250';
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
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  for (let dx = -h; dx < w + h; dx += 8) {
    ctx.moveTo(x + dx, y + h);
    ctx.lineTo(x + dx + h, y);
  }
  ctx.stroke();
}
