/**
 * Pure formatting and visual-token helpers shared across UI stage modules.
 */

import type { ScoreGrade, SessionScoreState } from '../types/karaoke';

/** Format seconds into `m:ss` (clamped at 0:00 for negative/NaN inputs). */
export function formatTime(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds <= 0) {
    return '0:00';
  }
  const whole = Math.floor(seconds);
  const mins = Math.floor(whole / 60);
  const secs = whole % 60;
  return `${mins}:${secs.toString().padStart(2, '0')}`;
}

/** Format byte sizes into human-readable KB / MB labels for the OPFS cache list. */
export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) {
    return '0 B';
  }
  if (bytes < 1024) {
    return `${Math.round(bytes)} B`;
  }
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

/** Format a signed millisecond offset such as `+100 ms`, `-40 ms`, or `0 ms`. */
export function formatSignedMs(ms: number): string {
  const rounded = Math.round(ms);
  if (rounded > 0) return `+${rounded} ms`;
  return `${rounded} ms`;
}

/** Escape arbitrary text before injecting into HTML strings. */
export function escapeHtml(raw: string): string {
  return raw
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

/** Return Tailwind badge classes for the SingStar/UltraStar letter rank (`S/A/B/C/D`). */
export function rankBadgeClasses(rank: SessionScoreState['rank']): string {
  switch (rank) {
    case 'S':
      return 'bg-gradient-to-br from-amber-300 to-yellow-500 text-zinc-950 shadow-amber-400/40';
    case 'A':
      return 'bg-gradient-to-br from-emerald-300 to-teal-500 text-zinc-950 shadow-emerald-400/35';
    case 'B':
      return 'bg-gradient-to-br from-sky-300 to-blue-500 text-zinc-950 shadow-sky-400/35';
    case 'C':
      return 'bg-gradient-to-br from-violet-300 to-purple-500 text-zinc-950 shadow-violet-400/30';
    case 'D':
      return 'bg-zinc-800 text-zinc-200 border border-white/15 shadow-none';
  }
}

/** Map a live `ScoreGrade` to its signature hex color on the pitch canvas. */
export function gradeHexColor(grade: ScoreGrade): string {
  switch (grade) {
    case 'perfect':
      return '#34d399';
    case 'good':
      return '#38bdf8';
    case 'ok':
      return '#fbbf24';
    case 'miss':
      return '#f87171';
    case 'rap-hit':
      return '#c084fc';
    case 'inactive':
      return '#94a3b8';
  }
}

/** Look up a required DOM element inside `root` by selector, throwing an explicit error if missing. */
export function requireElement<T extends Element>(root: ParentNode, selector: string): T {
  const el = root.querySelector<T>(selector);
  if (!el) {
    throw new Error(`Stage UI invariant broken: missing element "${selector}".`);
  }
  return el;
}
