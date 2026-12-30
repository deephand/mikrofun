/**
 * Real-time karaoke pitch scoring engine on a 10,000-point SingStar/UltraStar scale.
 *
 * Design principles for fair, fun human singing:
 * - Octave-invariant by default (`mod 12` circular pitch-class distance) so baritones,
 *   basses, and sopranos can all sing any song comfortably without penalty.
 * - Smooth cosine tolerance bands (no harsh binary pass/fail cliff):
 *     <= 0.50 st -> 100% (Perfect)
 *     0.50–1.25 st -> cosine 100% -> 50% (Good)
 *     1.25–2.00 st -> cosine 50% -> 0% (OK)
 *     >  2.00 st -> 0% (Miss)
 * - 60 ms attack-scoop grace & 50 ms release grace at note bar edges, plus a ±100 ms
 *   sliding timing window to absorb residual mic/human latency.
 * - Natural vibrato (4–8 Hz oscillation centered on the target) is rewarded rather than penalized.
 * - Spoken/rap bars (`isRap: true`) score purely on rhythmic energy/presence (pitch ignored).
 */

import type {
  FrameScoreResult,
  MicPitchSample,
  NoteBar,
  ScoreGrade,
  ScoringConfig,
  SessionScoreState,
} from '../types/karaoke';

/** Default human-forgiving scoring thresholds matching our SingStar/UltraStar design. */
export const DEFAULT_SCORING_CONFIG: ScoringConfig = {
  octaveInvariant: true,
  transposeSemitones: 0,
  perfectBandSt: 0.5,
  goodBandSt: 1.25,
  okBandSt: 2.0,
  attackGraceMs: 60,
  releaseGraceMs: 50,
  timingWindowMs: 100,
};

/** Minimum microphone RMS (~ -36 dBFS) that counts as vocal presence during a rap bar. */
const RAP_ENERGY_THRESHOLD = 0.015;

/** Minimum microphone RMS (~ -35 dBFS) that counts as steady vocal support for dynamics bonus. */
const DYNAMICS_SUPPORT_RMS = 0.018;

/** Maximum grace fraction of a bar's own duration so very short notes remain scorable. */
const MAX_GRACE_BAR_FRACTION = 0.25;

/**
 * Signed pitch error in semitones (`sungMidi - targetMidi`).
 * When `octaveInvariant` is enabled, folds the difference modulo 12 into `(-6, +6]`.
 */
export function signedSemitoneError(
  sungMidi: number,
  targetMidi: number,
  octaveInvariant: boolean,
): number {
  const raw = sungMidi - targetMidi;
  if (!octaveInvariant) return raw;
  // Double-shift modulo cleanly maps negative JS remainders into (-6, +6].
  const folded = (((raw % 12) + 18) % 12) - 6;
  return folded === -6 ? 6 : folded;
}

/**
 * Non-negative pitch error in semitones (`[0, 6]` when `octaveInvariant` is true).
 */
export function circularSemitoneDistance(
  sungMidi: number,
  targetMidi: number,
  octaveInvariant: boolean,
): number {
  return Math.abs(signedSemitoneError(sungMidi, targetMidi, octaveInvariant));
}

/**
 * Map an absolute semitone error to `[0, 1]` accuracy and discrete `ScoreGrade`
 * using a smooth piecewise cosine tolerance curve.
 */
export function scoreSemitoneError(
  absSemitoneError: number,
  config?: Partial<ScoringConfig>,
): { readonly accuracy: number; readonly grade: ScoreGrade } {
  const perfect = config?.perfectBandSt ?? DEFAULT_SCORING_CONFIG.perfectBandSt;
  const good = config?.goodBandSt ?? DEFAULT_SCORING_CONFIG.goodBandSt;
  const ok = config?.okBandSt ?? DEFAULT_SCORING_CONFIG.okBandSt;
  const err = Math.abs(absSemitoneError);

  if (err <= perfect) {
    return { accuracy: 1.0, grade: 'perfect' };
  }
  if (err <= good) {
    const span = Math.max(1e-6, good - perfect);
    const u = (err - perfect) / span;
    // Smooth cosine decay from 1.0 at `perfect` down to 0.5 at `good`.
    const accuracy = 0.75 + 0.25 * Math.cos(u * Math.PI);
    return { accuracy, grade: 'good' };
  }
  if (err <= ok) {
    const span = Math.max(1e-6, ok - good);
    const u = (err - good) / span;
    // Smooth cosine decay from 0.5 at `good` down to 0.0 at `ok`.
    const accuracy = 0.25 * (1 + Math.cos(u * Math.PI));
    return { accuracy, grade: 'ok' };
  }
  return { accuracy: 0, grade: 'miss' };
}

/**
 * Detect genuine vocal vibrato on a sustained pitch buffer:
 * oscillation rate in `4–8 Hz` (8–16 zero-crossings/sec around the local mean)
 * with peak-to-peak extent in `0.25–1.8` semitones over at least `250 ms`.
 */
export function detectVibrato(
  recentErrors: readonly { readonly timeSec: number; readonly signedError: number }[],
): { readonly hasVibrato: boolean; readonly meanError: number } {
  if (recentErrors.length < 8) {
    return { hasVibrato: false, meanError: 0 };
  }

  const firstTime = recentErrors[0]?.timeSec ?? 0;
  const lastTime = recentErrors[recentErrors.length - 1]?.timeSec ?? 0;
  const durationSec = lastTime - firstTime;
  if (durationSec < 0.25) {
    return { hasVibrato: false, meanError: 0 };
  }

  let sum = 0;
  let minVal = Infinity;
  let maxVal = -Infinity;
  for (const pt of recentErrors) {
    sum += pt.signedError;
    if (pt.signedError < minVal) minVal = pt.signedError;
    if (pt.signedError > maxVal) maxVal = pt.signedError;
  }

  const meanError = sum / recentErrors.length;
  const extentSt = maxVal - minVal;
  if (extentSt < 0.25 || extentSt > 1.8) {
    return { hasVibrato: false, meanError };
  }

  // Count mean crossings to estimate oscillation frequency (2 crossings per cycle).
  let crossings = 0;
  for (let i = 1; i < recentErrors.length; i++) {
    const prev = (recentErrors[i - 1]?.signedError ?? meanError) - meanError;
    const curr = (recentErrors[i]?.signedError ?? meanError) - meanError;
    if ((prev < 0 && curr >= 0) || (prev > 0 && curr <= 0)) {
      crossings++;
    }
  }

  const cyclesPerSec = crossings / (2 * durationSec);
  const hasVibrato = cyclesPerSec >= 4.0 && cyclesPerSec <= 8.5;
  return { hasVibrato, meanError };
}

/** Map a 0..10000 normalized session score to a SingStar/UltraStar letter rank. */
export function rankForTotalScore(totalScore: number): 'S' | 'A' | 'B' | 'C' | 'D' {
  if (totalScore >= 9000) return 'S';
  if (totalScore >= 7800) return 'A';
  if (totalScore >= 6500) return 'B';
  if (totalScore >= 5000) return 'C';
  return 'D';
}

interface BarAccum {
  sumAcc: number;
  frames: number;
}

/**
 * Stateful live karaoke scoring engine tracking a 10,000-point session score:
 * - `8,000` pts pitch/rap accuracy (80%)
 * - `1,000` pts phrase completion & streak consistency (10%)
 * - `1,000` pts vocal dynamics & natural vibrato prosody (10%)
 */
export class KaraokeScoringEngine {
  private bars: readonly NoteBar[];
  private config: ScoringConfig;

  private evaluatedFrames = 0;
  private accuracySum = 0;
  private dynamicsSupportedFrames = 0;
  private vibratoFrames = 0;
  private streak = 0;
  private maxStreak = 0;
  private counts = { perfect: 0, good: 0, ok: 0, miss: 0 };

  private readonly barStats = new Map<number, BarAccum>();
  private lastVibratoBarId: number | null = null;
  private readonly vibratoBuffer: Array<{ readonly timeSec: number; readonly signedError: number }> = [];

  public constructor(bars: readonly NoteBar[] = [], config?: Partial<ScoringConfig>) {
    this.bars = bars;
    this.config = { ...DEFAULT_SCORING_CONFIG, ...config };
  }

  /** Replace the reference note bars (e.g., when loading a new song or appending rolling chunks). */
  public setNoteBars(bars: readonly NoteBar[]): void {
    this.bars = bars;
  }

  /** Update live scoring config (e.g., toggle octave invariance or key transpose). */
  public updateConfig(partial: Partial<ScoringConfig>): void {
    this.config = { ...this.config, ...partial };
  }

  /** Read the current scoring configuration. */
  public getConfig(): ScoringConfig {
    return this.config;
  }

  /** Reset all accumulated session scores and streak counters. */
  public reset(): void {
    this.evaluatedFrames = 0;
    this.accuracySum = 0;
    this.dynamicsSupportedFrames = 0;
    this.vibratoFrames = 0;
    this.streak = 0;
    this.maxStreak = 0;
    this.counts = { perfect: 0, good: 0, ok: 0, miss: 0 };
    this.barStats.clear();
    this.lastVibratoBarId = null;
    this.vibratoBuffer.length = 0;
  }

  /**
   * Evaluate one latency-compensated live microphone frame against the reference note bars.
   */
  public evaluateSample(sample: MicPitchSample): FrameScoreResult {
    const match = this.findActiveBar(sample);
    if (!match) {
      this.vibratoBuffer.length = 0;
      this.lastVibratoBarId = null;
      return {
        activeNoteId: null,
        grade: 'inactive',
        accuracy: 0,
        semitoneError: null,
        isRap: false,
        hasVibrato: false,
      };
    }

    const { bar, inGraceWindow } = match;

    // 1. Rap / spoken bar: score strictly on rhythmic energy / vocal presence.
    if (bar.isRap) {
      this.vibratoBuffer.length = 0;
      this.lastVibratoBarId = null;
      const hit = sample.rms >= RAP_ENERGY_THRESHOLD || sample.voiced;
      if (!hit && inGraceWindow) {
        return {
          activeNoteId: bar.id,
          grade: 'inactive',
          accuracy: 0,
          semitoneError: null,
          isRap: true,
          hasVibrato: false,
        };
      }
      const accuracy = hit ? 1.0 : 0;
      const grade: ScoreGrade = hit ? 'rap-hit' : 'miss';
      this.recordFrame(bar.id, accuracy, grade, sample.rms, false);
      return {
        activeNoteId: bar.id,
        grade,
        accuracy,
        semitoneError: null,
        isRap: true,
        hasVibrato: false,
      };
    }

    // 2. Melodic note bar: compare pitch with optional octave invariance and transpose.
    if (!sample.voiced || sample.midi <= 0) {
      this.vibratoBuffer.length = 0;
      // Forgive silence/breath during attack scoop (60 ms) and release tail (50 ms).
      if (inGraceWindow) {
        return {
          activeNoteId: bar.id,
          grade: 'inactive',
          accuracy: 0,
          semitoneError: null,
          isRap: false,
          hasVibrato: false,
        };
      }
      this.recordFrame(bar.id, 0, 'miss', sample.rms, false);
      return {
        activeNoteId: bar.id,
        grade: 'miss',
        accuracy: 0,
        semitoneError: null,
        isRap: false,
        hasVibrato: false,
      };
    }

    const targetMidi = bar.midi + this.config.transposeSemitones;
    const signedErr = signedSemitoneError(sample.midi, targetMidi, this.config.octaveInvariant);
    let { accuracy, grade } = scoreSemitoneError(Math.abs(signedErr), this.config);

    // Track sustained vibrato inside this bar: if natural 4–8.5 Hz vibrato is centered on
    // target over >= 250 ms within the same bar, forgive wave excursions past 0.5 st and
    // emit `hasVibrato: true` + vibrato prosody credit.
    if (this.lastVibratoBarId !== bar.id) {
      this.vibratoBuffer.length = 0;
      this.lastVibratoBarId = bar.id;
    }
    this.vibratoBuffer.push({ timeSec: sample.songTimeSec, signedError: signedErr });
    while (
      this.vibratoBuffer.length > 0 &&
      sample.songTimeSec - (this.vibratoBuffer[0]?.timeSec ?? sample.songTimeSec) > 0.6
    ) {
      this.vibratoBuffer.shift();
    }

    const vib = detectVibrato(this.vibratoBuffer);
    const rewardedVibrato =
      vib.hasVibrato && Math.abs(vib.meanError) <= this.config.perfectBandSt + 0.15;
    if (rewardedVibrato && grade !== 'miss') {
      accuracy = 1.0;
      grade = 'perfect';
    }

    // During attack/release grace, forgive a scoop that hasn't settled yet, but still reward hits!
    if (inGraceWindow && grade !== 'perfect' && grade !== 'good') {
      return {
        activeNoteId: bar.id,
        grade: 'inactive',
        accuracy: 0,
        semitoneError: signedErr,
        isRap: false,
        hasVibrato: false,
      };
    }

    this.recordFrame(bar.id, accuracy, grade, sample.rms, rewardedVibrato);
    return {
      activeNoteId: bar.id,
      grade,
      accuracy,
      semitoneError: signedErr,
      isRap: false,
      hasVibrato: rewardedVibrato,
    };
  }

  /** Compute the current aggregate 0..10000 session score snapshot. */
  public getState(): SessionScoreState {
    if (this.evaluatedFrames === 0) {
      return {
        totalScore: 0,
        pitchScore: 0,
        phraseBonus: 0,
        prosodyBonus: 0,
        streak: 0,
        maxStreak: 0,
        counts: { ...this.counts },
        rank: 'D',
      };
    }

    const meanAcc = this.accuracySum / this.evaluatedFrames;
    const pitchScore = Math.round(8000 * meanAcc);

    // Phrase bonus (0..1000): 70% from completed bars hitting >= 70% avg accuracy + 30% streak ratio.
    let completedGoodBars = 0;
    for (const acc of this.barStats.values()) {
      if (acc.frames > 0 && acc.sumAcc / acc.frames >= 0.7) {
        completedGoodBars++;
      }
    }
    const barCompletionRatio =
      this.barStats.size > 0 ? completedGoodBars / this.barStats.size : 0;
    const streakRatio = Math.min(1, this.maxStreak / Math.max(20, this.evaluatedFrames * 0.5));
    const phraseBonus = Math.round(1000 * (0.7 * barCompletionRatio + 0.3 * streakRatio));

    // Prosody bonus (0..1000): 70% steady vocal dynamics support + 30% sustained vibrato credit.
    const dynamicsRatio = this.dynamicsSupportedFrames / this.evaluatedFrames;
    const vibratoRatio = Math.min(1, (this.vibratoFrames / this.evaluatedFrames) * 2.5);
    const prosodyBonus = Math.round(1000 * (0.7 * dynamicsRatio + 0.3 * vibratoRatio));

    const totalScore = Math.max(0, Math.min(10000, pitchScore + phraseBonus + prosodyBonus));
    return {
      totalScore,
      pitchScore,
      phraseBonus,
      prosodyBonus,
      streak: this.streak,
      maxStreak: this.maxStreak,
      counts: { ...this.counts },
      rank: rankForTotalScore(totalScore),
    };
  }

  /**
   * Locate the active note bar using the ±timingWindowMs sliding forgiveness window.
   * Prefers a bar directly covering `songTimeSec`; if between notes, allows a match
   * to an adjacent bar within `timingWindowMs` (picking best pitch match when voiced).
   */
  private findActiveBar(
    sample: MicPitchSample,
  ): { readonly bar: NoteBar; readonly inGraceWindow: boolean } | null {
    const t = sample.songTimeSec;
    const windowSec = this.config.timingWindowMs / 1000;
    const attackSec = this.config.attackGraceMs / 1000;
    const releaseSec = this.config.releaseGraceMs / 1000;

    let directBar: NoteBar | null = null;
    const windowCandidates: NoteBar[] = [];

    for (const bar of this.bars) {
      if (t >= bar.startSec && t <= bar.endSec) {
        directBar = bar;
        break;
      }
      if (t >= bar.startSec - windowSec && t <= bar.endSec + windowSec) {
        windowCandidates.push(bar);
      }
    }

    let chosen: NoteBar | null = directBar;
    if (!chosen && windowCandidates.length > 0 && (sample.voiced || sample.rms >= RAP_ENERGY_THRESHOLD)) {
      // Pick the nearby bar in the sliding timing window whose pitch best matches the singer.
      let bestScore = Infinity;
      for (const candidate of windowCandidates) {
        const timeDist =
          t < candidate.startSec ? candidate.startSec - t : t - candidate.endSec;
        const pitchDist =
          !candidate.isRap && sample.voiced
            ? circularSemitoneDistance(
                sample.midi,
                candidate.midi + this.config.transposeSemitones,
                this.config.octaveInvariant,
              )
            : 0;
        const combinedCost = pitchDist + timeDist * 4;
        if (combinedCost < bestScore) {
          bestScore = combinedCost;
          chosen = candidate;
        }
      }
    }

    if (!chosen) return null;

    const barDur = Math.max(0.01, chosen.endSec - chosen.startSec);
    const effAttack = Math.min(attackSec, barDur * MAX_GRACE_BAR_FRACTION);
    const effRelease = Math.min(releaseSec, barDur * MAX_GRACE_BAR_FRACTION);
    const inGraceWindow =
      t < chosen.startSec + effAttack || t > chosen.endSec - effRelease;

    return { bar: chosen, inGraceWindow };
  }

  private recordFrame(
    barId: number,
    accuracy: number,
    grade: ScoreGrade,
    rms: number,
    rewardedVibrato: boolean,
  ): void {
    this.evaluatedFrames++;
    this.accuracySum += accuracy;

    if (rms >= DYNAMICS_SUPPORT_RMS && accuracy >= 0.5) {
      this.dynamicsSupportedFrames++;
    }
    if (rewardedVibrato) {
      this.vibratoFrames++;
    }

    if (grade === 'perfect' || grade === 'rap-hit') {
      this.counts.perfect++;
      this.streak++;
    } else if (grade === 'good') {
      this.counts.good++;
      this.streak++;
    } else if (grade === 'ok') {
      this.counts.ok++;
      this.streak = 0;
    } else if (grade === 'miss') {
      this.counts.miss++;
      this.streak = 0;
    }

    if (this.streak > this.maxStreak) {
      this.maxStreak = this.streak;
    }

    const existing = this.barStats.get(barId);
    if (existing) {
      existing.sumAcc += accuracy;
      existing.frames++;
    } else {
      this.barStats.set(barId, { sumAcc: accuracy, frames: 1 });
    }
  }
}
