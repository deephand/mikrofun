/**
 * Barrel export for the `src/pitch/` module:
 * - McLeod Pitch Method (MPM) detector & MIDI/Hz math
 * - Live microphone AudioWorklet tracker with Bluetooth detection & latency compensation
 * - Offline vocal-stem melody/prosody extraction, note quantization & automatic rap tagging
 * - Forgiving 10,000-point SingStar/UltraStar karaoke scoring engine
 */

export {
  DEFAULT_MAX_SINGING_HZ,
  DEFAULT_MIN_SINGING_HZ,
  DEFAULT_MPM_MIN_RMS,
  MedianPitchSmoother,
  clarityThresholdForHz,
  detectPitchCandidatesMpm,
  detectPitchMpm,
  effectiveClarityMinForHz,
  hzToMidi,
  midiToHz,
  midiToNoteName,
  type MpmCandidatesResult,
  type MpmPitchCandidate,
  type MpmPitchResult,
} from './mpm';

export {
  DEFAULT_MIC_CONFIG,
  LiveMicTracker,
  WORKLET_ANALYSIS_LATENCY_SEC,
  computeTotalLatencySec,
  detectBluetoothMicWarning,
  type LiveMicTrackerOptions,
} from './micTracker';

export {
  DEFAULT_SWIFTF0_MODEL_PATH,
  disposeSwiftF0Worker,
  extractMelodyFramesSwiftF0,
  resolveSwiftF0ModelUrl,
  type SwiftF0ClientOptions,
} from './swiftF0Client';

export {
  SWIFTF0_DESKTOP_WINDOW_FRAMES,
  SWIFTF0_FRAME_PERIOD_SEC,
  SWIFTF0_HOP_SAMPLES,
  SWIFTF0_LEFT_CONTEXT_FRAMES,
  SWIFTF0_LOOKAHEAD_FRAMES,
  SWIFTF0_MOBILE_WINDOW_FRAMES,
  SWIFTF0_MODEL_MAX_HZ,
  SWIFTF0_MODEL_MIN_HZ,
  SWIFTF0_SAMPLE_RATE,
  SWIFTF0_SILENCE_PEAK,
  resampleMonoTo16k,
  runSwiftF0Chunked,
  type SwiftF0ChunkedOptions,
  type SwiftF0WindowOutput,
  type SwiftF0WorkerRequest,
  type SwiftF0WorkerResponse,
} from './swiftF0.worker';

export {
  DEFAULT_OFFLINE_CLARITY_MIN,
  extractMelodyFromVocalStem,
  extractMelodyFromVocalStemAsync,
  extractMelodyWithBackend,
  filterBarsToLyricWindows,
  postProcessPitchFramesToBars,
  quantizeFramesToBars,
  type ActiveTimeInterval,
  type MelodyExtractionOptions,
  type MelodyExtractionResult,
  type NeuralPitchBackend,
} from './melodyExtractor';

export {
  DEFAULT_SCORING_CONFIG,
  KaraokeScoringEngine,
  circularSemitoneDistance,
  detectVibrato,
  rankForTotalScore,
  scoreSemitoneError,
  signedSemitoneError,
} from './scoring';
