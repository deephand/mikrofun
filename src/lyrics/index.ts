/**
 * Barrel export for the `src/lyrics/` feature module.
 *
 * Provides YouTube metadata cleanup, LRC/ELRC/`lyricsfile` parsing, browser-direct
 * LRCLIB + SponsorBlock lookup, multilingual romanization (incl. Korean Hangul),
 * bleed-adaptive vocal-activity drift detection, and CTC Viterbi forced alignment.
 */

export {
  cleanChannelName,
  cleanYouTubeTitle,
  foldToAscii,
  stringSimilarity,
} from './titleCleaner';

export {
  applyOffsetToTrack,
  interpolateLineWords,
  parseLrc,
  parseLyricsfileYaml,
} from './lrcParser';

export {
  createManualLyricsTrack,
  fetchSponsorBlockIntro,
  lookupLyrics,
  parseSponsorBlockSegments,
  scoreLrclibCandidate,
  type FetchLike,
  type LrclibCandidateRecord,
  type SponsorBlockIntroResult,
} from './lrclibClient';

export {
  containsJapaneseScript,
  containsKanji,
  detectScriptLanguageHint,
  kanaToRomaji,
  romanizeForCtc,
} from './romanize';

export {
  enrichLyricsTrackWithJapaneseRomaji,
  groupTokensIntoJapanesePhrases,
  loadJapaneseTokenizer,
  romanizeJapaneseText,
  type JapanesePhrase,
  type JapaneseTokenizer,
} from './japaneseRomaji';

export {
  alignWordsWithCtc,
  computeVocalActivityMask,
  detectLyricsDrift,
  findFirstVocalOnsetSec,
  shouldApplyAutoDriftShift,
  viterbiCtcAlign,
  type AlignedCtcToken,
  type AutoDriftShiftGuardParams,
  type VocalActivityMaskResult,
} from './ctcAligner';

export {
  autoSyncPlainLyricsToVocals,
  detectVocalSpans,
  parsePlainLyricLines,
  type VocalSpan,
} from './plainAutoSync';
