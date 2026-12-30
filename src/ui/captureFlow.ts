/**
 * Single-Tab Embedded YouTube capture & in-browser separation orchestrator.
 *
 * Pipeline architecture (Record → Separate → Sync → Sing — zero popup windows):
 * 1. **Background Model Preload (`preloadModel`)**: warms up `ChunkSeparator` on app
 *    startup before any YouTube URL is entered, deduplicating `(modelId, modelUrl)`
 *    so subsequent captures reuse the initialized model in 0 ms.
 * 2. **Parallel Step 1 (Metadata/Lyrics) & Step 3 (Single-Tab Capture)**: after
 *    synchronous URL parsing and a fast local OPFS cache check (`< 5 ms`), launches
 *    oEmbed + LRCLIB/SponsorBlock lookup concurrently with Chrome's `current-tab`
 *    `getDisplayMedia` (`preferCurrentTab: true`, `suppressLocalAudioPlayback: true`,
 *    `startPaused: true`) so Chrome's user-activation window is never stalled.
 * 3. **Exact `YT.Player` Pause / Buffer / End Sync**: routes embedded YouTube status
 *    directly into `capture.setPaused(status !== 'playing')` (zero silent gaps on
 *    buffering/pause), flushes the tail chunk on `'ended'` or **"Stop & Sing Now"**,
 *    runs vocal-activity lyrics drift correction, persists stems to OPFS, and starts
 *    clean muted-backdrop karaoke playback right in the same tab.
 */

import {
  ChunkSeparator,
  DEFAULT_MDX_VOC_FT_URL,
  DEFAULT_ROFORMER_URL,
  KaraokePlaybackEngine,
  OverlapAddStitcher,
  RollingTabCapture,
  SongOpfsCache,
  createStereoAudioBuffer,
  decodeLocalAudioFile,
  detectSeparationProfile,
  downsampleStereoTo16kMono,
  extractAudioChunkAt,
  getLocalChunkPlan,
  isAndroidDevice,
  isIosDevice,
  isSupportedLocalAudioFile,
  isWebGpuAvailable,
  parseYouTubeUrl,
  type SeparatorStatus,
  type TrackAudioBuffers,
} from '../audio';
import {
  alignLyricsTrackWithCtcModel,
  applyOffsetToTrack,
  autoSyncPlainLyricsToVocals,
  cleanAudioFilename,
  detectLyricsDrift,
  findFirstVocalOnsetSec,
  generateLyricsFromVocals,
  isWhisperModelCached,
  shouldApplyAutoDriftShift,
  trimTrailingWordTailsToVocalActivity,
  type CtcAlignProgress,
  type LyricGenerationProgress,
} from '../lyrics';
import {
  DEFAULT_OFFLINE_CLARITY_MIN,
  disposeSwiftF0Worker,
  extractMelodyFromVocalStem,
  extractMelodyFromVocalStemAsync,
  filterBarsToLyricWindows,
} from '../pitch';
import type {
  AudioChunk,
  CachedSongEntry,
  CaptureStatus,
  LyricMatchCandidate,
  LyricMatchConfidence,
  LyricsTrack,
  ModelLoadProgress,
  NoteBar,
  PitchBackendId,
  SeparationModelId,
  SongMetadata,
  YouTubePlaybackStatus,
  YouTubeVideoRef,
} from '../types/karaoke';
import {
  materializeCachedBuffers,
  resolveLocalAudioMetadataAndLyrics,
  resolveYouTubeMetadataAndLyrics,
} from './captureLookup';
import {
  describeCaptureFlowMessage,
  resolveCaptureStageStep,
  type BackgroundModelStatus,
  type CaptureStageStep,
} from './statusFormatter';
import { acquireScreenWakeLock } from './wakeLock';

const CHUNK_DURATION_SEC = 8.0;
const CHUNK_OVERLAP_SEC = 1.5;
const INITIAL_BUFFER_SEC = 10.0;

/** Consumer-friendly message shown whenever tab audio capture is unavailable or unsupported. */
export const CHROME_DESKTOP_REQUIRED_MESSAGE = 'MikroFun requires Chrome on Desktop';

/** Return true when the current runtime exposes `navigator.mediaDevices.getDisplayMedia`. */
export function isDesktopChromeCaptureSupported(): boolean {
  return (
    typeof navigator !== 'undefined' &&
    typeof navigator.mediaDevices !== 'undefined' &&
    typeof navigator.mediaDevices.getDisplayMedia === 'function'
  );
}

/**
 * Map raw browser / WebKit / Safari capture errors to clean, jargon-free user messages.
 * Never leaks raw DOMException or engine error strings into the UI.
 */
export function formatCaptureErrorMessage(err: unknown): string {
  const name =
    err instanceof DOMException || err instanceof Error
      ? err.name
      : typeof err === 'object' && err !== null && 'name' in err
        ? String((err as { name: unknown }).name)
        : '';
  const rawMessage =
    typeof err === 'string'
      ? err
      : err instanceof Error
        ? err.message
        : typeof err === 'object' && err !== null && 'message' in err
          ? String((err as { message: unknown }).message)
          : '';

  if (name === 'NotAllowedError' || /cancelled|canceled|blocked|permission denied/i.test(rawMessage)) {
    return 'Tab capture was canceled. Click Start and choose this Chrome tab with "Also share tab audio" checked.';
  }
  if (/no tab audio track|also share tab audio/i.test(rawMessage)) {
    return 'No tab audio was shared. Choose this Chrome tab and keep "Also share tab audio" checked.';
  }
  if (
    name === 'NotSupportedError' ||
    name === 'TypeError' ||
    name === 'InvalidStateError' ||
    /user gesture|getDisplayMedia|not support|safari|firefox|desktop chrome|mobile browser/i.test(
      rawMessage,
    )
  ) {
    return CHROME_DESKTOP_REQUIRED_MESSAGE;
  }
  return CHROME_DESKTOP_REQUIRED_MESSAGE;
}

/**
 * Partition incremental chunk melody bars by bar midpoint `(startSec + endSec) / 2`
 * so held notes straddling the chunk overlap boundary are never dropped by both chunks.
 */
export function mergeIncrementalBarsList(
  existing: readonly NoteBar[],
  incoming: readonly NoteBar[],
  chunkStartSec: number,
  overlapSec = CHUNK_OVERLAP_SEC,
): NoteBar[] {
  const cutoff = chunkStartSec > 0 ? chunkStartSec + overlapSec * 0.5 : 0;
  const kept = existing.filter((b) => (b.startSec + b.endSec) * 0.5 < cutoff);
  const additions = incoming.filter((b) => (b.startSec + b.endSec) * 0.5 >= cutoff);
  return [...kept, ...additions]
    .sort((a, b) => a.startSec - b.startSec)
    .map((bar, id) => ({ ...bar, id }));
}

/** Observable UI snapshot for the 5-step Capture & Separation HUD. */
export interface CaptureFlowSnapshot {
  readonly active: boolean;
  readonly status: CaptureStatus;
  readonly message: string;
  readonly capturedSec: number;
  readonly separatedSec: number;
  readonly bufferAheadSec: number;
  readonly targetInitialBufferSec: number;
  readonly pendingChunks: number;
  readonly modelId: SeparationModelId;
  readonly isPreviewDsp: boolean;
  readonly modelProgress?: ModelLoadProgress;
  readonly stageStep?: CaptureStageStep;
  readonly modelReady?: boolean;
  readonly lyricsReady?: boolean;
  readonly lyricsFailed?: boolean;
  readonly isRecording?: boolean;
  readonly totalDurationSec?: number;
  readonly ytRecordingStatus?: YouTubePlaybackStatus;
  readonly advancedSeparation?: boolean;
  readonly isLocalFile?: boolean;
  readonly errorMessage?: string;
  readonly aiSyncProgress?: {
    readonly message: string;
    readonly percent: number;
    readonly indeterminate: boolean;
  } | null;
  readonly lyricGenProgress?: LyricGenerationProgress | null;
}

/** Stitched stems, synced lyrics, pitch bars, and OPFS record ready for instant karaoke playback. */
export interface FinalizedSingleTabKaraoke {
  readonly metadata: SongMetadata;
  readonly buffers: TrackAudioBuffers;
  readonly lyrics: LyricsTrack | null;
  readonly bars: readonly NoteBar[];
  readonly modelId: SeparationModelId;
  readonly isPreviewDsp: boolean;
  readonly savedEntry: CachedSongEntry | null;
  readonly driftOffsetMs: number;
  readonly autoSyncedPlainLyrics: boolean;
  /** Generated `.lrc` text when Smart Fallback auto-generated lyrics from isolated vocals. */
  readonly generatedLyricsLrc?: string;
  /** True when no lyrics matched and the lyric model wasn't cached yet (show non-blocking prompt). */
  readonly offerSmartFallbackGenerate?: boolean;
}

/** Create a clean idle snapshot for initial UI controller state. */
export function createIdleCaptureSnapshot(): CaptureFlowSnapshot {
  return {
    active: false,
    status: 'idle',
    message: '',
    capturedSec: 0,
    separatedSec: 0,
    bufferAheadSec: 0,
    targetInitialBufferSec: INITIAL_BUFFER_SEC,
    pendingChunks: 0,
    modelId: 'dsp-midside',
    isPreviewDsp: true,
  };
}

/** Callbacks allowing `KaraokeAppController` to react cleanly to single-tab capture events. */
export interface RollingCaptureCallbacks {
  readonly onSnapshot: (snapshot: CaptureFlowSnapshot) => void;
  readonly onBackgroundModelStatus?: (status: BackgroundModelStatus) => void;
  readonly onMetadataAndLyrics: (
    metadata: SongMetadata,
    lyrics: LyricsTrack,
    note?: string,
    lyricConfidence?: LyricMatchConfidence,
    lyricCandidates?: readonly LyricMatchCandidate[],
  ) => void;
  readonly onCachedSongLoaded: (
    metadata: SongMetadata,
    buffers: TrackAudioBuffers,
    lyrics: LyricsTrack | null,
    bars: readonly NoteBar[],
    modelId: SeparationModelId,
  ) => void;
  readonly onStartEmbeddedYouTubeForCapture: (videoId: string, startSeconds?: number) => Promise<void>;
  readonly getEmbeddedYouTubeDurationSec: () => number;
  readonly onFinalizeSingleTabKaraoke: (result: FinalizedSingleTabKaraoke) => void;
  readonly onNoteBarsUpdated: (bars: readonly NoteBar[]) => void;
  readonly onToast: (message: string, tone: 'info' | 'warning' | 'error' | 'success') => void;
}

/** Orchestrates background model preload, OPFS instant replay, and Single-Tab Embedded YouTube capture. */
export class RollingCaptureController {
  private readonly playbackEngine: KaraokePlaybackEngine;
  private readonly cache: SongOpfsCache;
  private readonly callbacks: RollingCaptureCallbacks;
  private readonly separator = new ChunkSeparator();

  private tabCapture: RollingTabCapture | null = null;
  private stitcher: OverlapAddStitcher | null = null;
  private activeMetadata: SongMetadata | null = null;
  private activeLyrics: LyricsTrack | null = null;
  private accumulatedBars: NoteBar[] = [];
  private activeModelId: SeparationModelId = 'dsp-midside';
  private activeProvider: 'webgpu' | 'wasm' | 'dsp' = 'dsp';
  private isPreviewDsp = true;
  private pendingChunks = 0;
  private lastCapturedSec = 0;
  private separatedDurationSec = 0;
  private targetSongDurationSec = 0;
  private ytRecordingStatus: YouTubePlaybackStatus = 'idle';
  private isRecordingSingleTab = false;
  private isLocalFileSession = false;
  private localStopRequested = false;
  private localStoppedEarly = false;
  private isFinalizing = false;
  private separationQueue: Promise<void> = Promise.resolve();
  private sessionSeq = 0;

  // Deduplicated model initialization state across background preload and live capture
  private initializedModelKey: string | null = null;
  private inFlightModelKey: string | null = null;
  private inFlightModelPromise: Promise<SeparatorStatus> | null = null;
  private modelReady = false;
  private lyricsReady = false;
  private lyricsFound: boolean | null = null;
  private activeLyricsLookupPromise: Promise<void> | null = null;
  private advancedSeparationEnabled = false;
  private aiPrecisionSyncEnabled = false;
  private step5AiSyncAbort: AbortController | null = null;
  private stepGenAbort: AbortController | null = null;
  private releaseWakeLock: (() => void) | null = null;
  private melodyClarityMin = DEFAULT_OFFLINE_CLARITY_MIN;
  private pitchBackend: PitchBackendId = 'swiftf0';
  private pendingPlainLyrics: string | null = null;
  private manualLyricsOverride: LyricsTrack | null = null;
  private lastEmittedStatus: CaptureStatus = 'idle';
  private lastEmittedStep: CaptureStageStep = 1;
  private lastEmittedMessage = '';
  private lastModelProgress: ModelLoadProgress | undefined = undefined;

  public constructor(
    playbackEngine: KaraokePlaybackEngine,
    cache: SongOpfsCache,
    callbacks: RollingCaptureCallbacks,
  ) {
    this.playbackEngine = playbackEngine;
    this.cache = cache;
    this.callbacks = callbacks;
  }

  /** Update whether Step 6 AI Precision Sync runs automatically on plain lyrics after separation. */
  public setAiPrecisionSyncEnabled(enabled: boolean): void {
    this.aiPrecisionSyncEnabled = enabled;
  }

  /** Update the offline melody pitch clarity threshold (`0.40..0.85`) used for new captures. */
  public setMelodyClarityMin(value: number): void {
    if (!Number.isFinite(value)) return;
    this.melodyClarityMin = Math.max(0.4, Math.min(0.85, Math.round(value * 100) / 100));
  }

  /** Update the offline melody pitch detection backend (`'swiftf0'` default or `'mpm'`). */
  public setPitchBackend(backend: PitchBackendId): void {
    this.pitchBackend = backend;
  }

  /** Store user-pasted plain lyrics to auto-sync against the vocal stem when capture finishes. */
  public setPendingPlainLyrics(plainText: string | null): void {
    this.pendingPlainLyrics = plainText && plainText.trim() ? plainText.trim() : null;
    if (this.pendingPlainLyrics) {
      this.manualLyricsOverride = null;
      this.lyricsFound = true;
      this.lyricsReady = true;
    }
  }

  /** Store an explicit user-applied synced lyrics track so capture persists it cleanly to OPFS. */
  public setManualLyricsOverride(track: LyricsTrack | null): void {
    this.manualLyricsOverride = track;
    if (track?.isSynced) {
      this.pendingPlainLyrics = null;
      this.activeLyrics = track;
      this.lyricsFound = true;
      this.lyricsReady = true;
    }
  }

  /** Extract 16 kHz mono vocal PCM from the currently stitched capture buffer (if any chunks arrived). */
  public getCapturedVocalMono16k(): { readonly samples: Float32Array; readonly sampleRate: number } | null {
    const stitcher = this.stitcher;
    if (!stitcher) return null;
    const totalSamples = stitcher.getStitchedLength();
    if (totalSamples <= 0) return null;
    const slice = stitcher.sliceRange(0, totalSamples);
    return {
      samples: downsampleStereoTo16kMono(slice.vocalLeft, slice.vocalRight, slice.sampleRate),
      sampleRate: 16000,
    };
  }

  /**
   * Warm up the separation model quietly in the background before any YouTube link is pasted.
   * Safe to call repeatedly: deduplicates identical `(modelId, modelUrl)` pairs in 0 ms.
   */
  public async preloadModel(optionalOnnxModelUrl?: string, advancedSeparation = false): Promise<void> {
    this.advancedSeparationEnabled = advancedSeparation;
    try {
      await this.ensureSeparatorInitialized(optionalOnnxModelUrl, false, this.sessionSeq);
    } catch {
      // Non-fatal during background warmup; live capture will report any error explicitly if needed.
    }
  }

  /**
   * Sync embedded `YouTubeBackgroundPlayer` state straight into `RollingTabCapture.setPaused()`
   * and auto-finalize when the song ends.
   */
  public handleEmbeddedYouTubeStatus(status: YouTubePlaybackStatus): void {
    if (!this.isRecordingSingleTab || !this.tabCapture || this.isFinalizing) {
      return;
    }

    this.ytRecordingStatus = status;

    if (status === 'playing') {
      const dur = this.callbacks.getEmbeddedYouTubeDurationSec();
      if (dur > 0) {
        this.targetSongDurationSec = dur;
      }
      this.tabCapture.setPaused(false);
      return;
    }

    if (status === 'buffering' || status === 'paused' || status === 'loading') {
      this.tabCapture.setPaused(true);
      const step = resolveCaptureStageStep('buffering-initial', undefined, {
        pendingChunks: this.pendingChunks,
        separatedSec: this.separatedDurationSec,
      });
      this.emitStatus(
        'paused',
        describeCaptureFlowMessage({
          status: 'paused',
          capturedSec: this.lastCapturedSec,
          separatedSec: this.separatedDurationSec,
          bufferAheadSec: 0,
          targetInitialBufferSec: INITIAL_BUFFER_SEC,
          pendingChunks: this.pendingChunks,
          stageStep: step,
          ...(this.targetSongDurationSec > 0 ? { totalDurationSec: this.targetSongDurationSec } : {}),
          ytRecordingStatus: status,
        }),
        this.lastCapturedSec,
        { stageStep: step },
      );
      return;
    }

    if (status === 'ended') {
      void this.stopAndSaveToCache();
    }
  }

  /** Start karaoke from a pasted YouTube URL (fast OPFS cache hit first, else Single-Tab Embedded Capture). */
  public async startFromYouTubeUrl(
    rawInput: string,
    optionalOnnxModelUrl?: string,
    advancedSeparation = false,
  ): Promise<void> {
    this.advancedSeparationEnabled = advancedSeparation;
    const ref = parseYouTubeUrl(rawInput);
    if (!ref) {
      this.emitIdle();
      this.callbacks.onToast('Paste a valid YouTube watch URL, youtu.be link, or 11-char video ID.', 'error');
      return;
    }

    this.resetActiveCaptureSync();
    const mySession = ++this.sessionSeq;
    this.manualLyricsOverride = null;
    this.pendingPlainLyrics = null;
    this.activeLyrics = null;

    // Fast local OPFS lookup (< 5 ms on disk, zero remote fetch before user-activation)
    const cached = await this.cache.loadSong(ref.videoId);
    if (mySession !== this.sessionSeq) return;

    if (cached) {
      const buffers = await materializeCachedBuffers(cached);
      if (mySession !== this.sessionSeq) return;
      this.emitIdle();
      this.callbacks.onCachedSongLoaded(
        cached.entry.metadata,
        buffers,
        cached.lyrics ?? null,
        cached.pitchBars ?? [],
        cached.entry.modelId,
      );
      this.callbacks.onToast(`Instant replay loaded for "${cached.entry.metadata.title}".`, 'success');
      if (!cached.lyrics) {
        void resolveYouTubeMetadataAndLyrics(ref, cached.entry.durationSec, cached.entry.durationSec).then(
          (resolved) => {
            if (mySession === this.sessionSeq) {
              this.callbacks.onMetadataAndLyrics(
                resolved.metadata,
                resolved.lyrics,
                resolved.sponsorBlockNote,
                resolved.lyricConfidence,
                resolved.lyricCandidates,
              );
            }
          },
        );
      }
      return;
    }

    if (!isDesktopChromeCaptureSupported()) {
      this.callbacks.onToast(CHROME_DESKTOP_REQUIRED_MESSAGE, 'error');
      this.emitIdle();
      return;
    }

    await this.launchSingleTabCapture(ref, optionalOnnxModelUrl, mySession);
  }

  /**
   * Decode and separate a locally uploaded MP3 / audio file at full speed without
   * `getDisplayMedia` (works on Chrome, Safari, and Firefox).
   */
  public async startFromLocalAudioFile(
    file: File,
    optionalOnnxModelUrl?: string,
    advancedSeparation = false,
  ): Promise<void> {
    if (!isSupportedLocalAudioFile(file)) {
      this.callbacks.onToast('Please choose an MP3, WAV, M4A, OGG, or FLAC audio file.', 'error');
      return;
    }

    this.advancedSeparationEnabled = advancedSeparation;
    this.resetActiveCaptureSync();
    const mySession = ++this.sessionSeq;
    this.isLocalFileSession = true;
    this.localStopRequested = false;
    this.localStoppedEarly = false;
    this.manualLyricsOverride = null;
    this.pendingPlainLyrics = null;
    this.activeLyrics = null;

    const { requestedModelId, modelKey } = this.resolveModelSelection(
      optionalOnnxModelUrl,
      advancedSeparation,
    );
    this.modelReady = this.initializedModelKey === modelKey && this.separator.getStatus().initialized;
    this.lyricsReady = false;

    this.emitStatus('requesting-tab', 'Reading audio file…', 0, { stageStep: 3 });

    let localWakeRelease: (() => void) | null = null;
    const releaseLocalWake = (): void => {
      const fn = localWakeRelease;
      localWakeRelease = null;
      if (fn) {
        if (this.releaseWakeLock === fn) {
          this.releaseWakeLock = null;
        }
        fn();
      }
    };

    try {
      const wakeRelease = await acquireScreenWakeLock();
      if (mySession !== this.sessionSeq) {
        wakeRelease();
        return;
      }
      localWakeRelease = wakeRelease;
      this.releaseWakeLock = wakeRelease;

      let decoded: Awaited<ReturnType<typeof decodeLocalAudioFile>> | null = null;
      try {
        decoded = await decodeLocalAudioFile(file);
      } catch (err) {
        if (mySession !== this.sessionSeq) return;
        this.sessionSeq += 1;
        const msg =
          err instanceof Error && err.message.trim()
            ? err.message
            : 'Could not decode this audio file. Try another MP3 or WAV file.';
        this.callbacks.onToast(msg, 'error');
        this.emitStatus('error', msg, 0, { stageStep: 3, errorMessage: msg });
        this.isLocalFileSession = false;
        return;
      }

      if (mySession !== this.sessionSeq) return;

      // Fast OPFS cache hit if this exact file was already separated with the requested model
      const cached = await this.cache.loadSong(decoded.songId);
      if (mySession !== this.sessionSeq) return;

      if (cached && (!advancedSeparation || cached.entry.modelId === requestedModelId)) {
        const songIdForLyrics = decoded.songId;
        const fileNameForLyrics = decoded.fileName;
        const id3ForLyrics = decoded.id3;
        decoded = null; // Release raw decoded PCM immediately before materializing playback buffers
        const buffers = await materializeCachedBuffers(cached);
        if (mySession !== this.sessionSeq) return;
        this.isLocalFileSession = false;
        this.emitIdle();
        this.callbacks.onCachedSongLoaded(
          cached.entry.metadata,
          buffers,
          cached.lyrics ?? null,
          cached.pitchBars ?? [],
          cached.entry.modelId,
        );
        this.callbacks.onToast(`Instant replay loaded for "${cached.entry.metadata.title}".`, 'success');
        if (!cached.lyrics) {
          void resolveLocalAudioMetadataAndLyrics({
            songId: songIdForLyrics,
            fileName: fileNameForLyrics,
            durationSec: cached.entry.durationSec,
            id3: id3ForLyrics,
          }).then((resolved) => {
            if (mySession === this.sessionSeq) {
              this.callbacks.onMetadataAndLyrics(
                resolved.metadata,
                resolved.lyrics,
                resolved.sponsorBlockNote,
                resolved.lyricConfidence,
                resolved.lyricCandidates,
              );
            }
          });
        }
        return;
      }

      const cleanedName = cleanAudioFilename(decoded.fileName);
      const initialTitle =
        decoded.id3.title?.trim() || cleanedName.title || decoded.fileName.trim() || 'Local Audio';
      const initialArtist = decoded.id3.artist?.trim() || cleanedName.artist || 'Local Audio';
      const totalDurationSec = decoded.durationSec;
      this.activeMetadata = {
        id: decoded.songId,
        title: initialTitle,
        artist: initialArtist,
        durationSec: totalDurationSec,
        ...(decoded.id3.artworkDataUrl ? { thumbnailUrl: decoded.id3.artworkDataUrl } : {}),
      };
      this.targetSongDurationSec = totalDurationSec;
      this.lastCapturedSec = totalDurationSec;
      this.separatedDurationSec = 0;
      this.accumulatedBars = [];
      this.stitcher = null;

      // 1. Resolve lyrics in parallel (no SponsorBlock for local files)
      this.lyricsFound = null;
      const lyricsPromise = resolveLocalAudioMetadataAndLyrics({
        songId: decoded.songId,
        fileName: decoded.fileName,
        durationSec: totalDurationSec,
        id3: decoded.id3,
      })
        .then((resolved) => {
          if (mySession !== this.sessionSeq) return;
          this.activeMetadata = resolved.metadata;
          const effectiveLyrics = this.manualLyricsOverride ?? resolved.lyrics;
          if (!this.pendingPlainLyrics) {
            this.activeLyrics = effectiveLyrics;
          }
          this.lyricsReady = true;
          this.lyricsFound =
            Boolean(this.pendingPlainLyrics) || hasTrackLyricsContent(effectiveLyrics);
          this.callbacks.onMetadataAndLyrics(
            resolved.metadata,
            effectiveLyrics,
            resolved.sponsorBlockNote,
            resolved.lyricConfidence,
            resolved.lyricCandidates,
          );
          if (this.lastEmittedStatus !== 'idle') {
            this.reemitCurrentSnapshot();
          }
        })
        .catch(() => {
          if (mySession !== this.sessionSeq) return;
          this.lyricsReady = true;
          this.lyricsFound =
            Boolean(this.pendingPlainLyrics) || hasTrackLyricsContent(this.manualLyricsOverride);
          if (this.lastEmittedStatus !== 'idle') {
            this.reemitCurrentSnapshot();
          }
        });
      this.activeLyricsLookupPromise = lyricsPromise;

      // 2. Ensure AI separation model is ready (0 ms if already preloaded)
      try {
        await this.ensureSeparatorInitialized(optionalOnnxModelUrl, !this.modelReady, mySession);
      } catch (err) {
        decoded = null;
        await this.unloadSeparatorOnIos();
        if (mySession !== this.sessionSeq) return;
        this.sessionSeq += 1;
        this.isLocalFileSession = false;
        const msg =
          err instanceof Error && err.message.trim()
            ? err.message
            : 'Unable to initialize vocal separation right now.';
        this.callbacks.onToast(msg, 'error');
        this.emitStatus('error', msg, 0, { stageStep: 1, errorMessage: msg });
        return;
      }

      if (mySession !== this.sessionSeq) {
        decoded = null;
        await this.unloadSeparatorOnIos();
        return;
      }

      // 3. Plan lazy MDX-native chunks matching the active platform profile
      // (64-frame compact chunks on phones, 128 on Mac Safari, 256 on Desktop Chrome).
      // Keep OverlapAddStitcher initial capacity compact on mobile (<= 20 s) so it grows only as needed.
      const mobileDevice = isIosDevice() || isAndroidDevice();
      const mdxFrames = this.separator.getStatus().mdxFrames ?? detectSeparationProfile().mdxFrames;
      const plan = getLocalChunkPlan(
        decoded.left.length,
        decoded.sampleRate,
        this.activeModelId,
        mdxFrames,
      );
      const initialStitcherSec = mobileDevice
        ? Math.max(8, Math.min(20, Math.ceil(totalDurationSec) + 2))
        : Math.max(8, Math.min(24, Math.ceil(totalDurationSec) + 2));

      for (let i = 0; i < plan.totalChunks; i++) {
        if (mySession !== this.sessionSeq) {
          decoded = null;
          await this.unloadSeparatorOnIos();
          return;
        }
        if (this.localStopRequested && this.separatedDurationSec > 0) {
          this.localStoppedEarly = true;
          break;
        }
        const chunk = extractAudioChunkAt(decoded.left, decoded.right, decoded.sampleRate, plan, i);
        if (!chunk) continue;

        this.pendingChunks = plan.totalChunks - i;
        const pctBefore =
          this.separatedDurationSec > 0
            ? Math.min(
                99,
                Math.max(1, Math.round((this.separatedDurationSec / Math.max(0.1, totalDurationSec)) * 100)),
              )
            : 0;
        if (!this.localStopRequested) {
          this.emitStatus(
            'buffering-initial',
            pctBefore > 0 ? `Separating vocals… ${pctBefore}%` : 'Separating vocals…',
            totalDurationSec,
            { stageStep: 4 },
          );
        }

        try {
          const separated = await this.separator.separate(chunk);
          if (mySession !== this.sessionSeq) {
            decoded = null;
            await this.unloadSeparatorOnIos();
            return;
          }

          if (!this.stitcher) {
            this.stitcher = new OverlapAddStitcher(
              separated.sampleRate,
              plan.overlapSec,
              initialStitcherSec,
            );
          }
          const isLastChunk = i === plan.totalChunks - 1 || this.localStopRequested;
          this.stitcher.appendChunk(separated, isLastChunk);

          // Skip redundant per-chunk melody extraction during local file separation:
          // stopAndSaveToCache() runs one clean full-stem extraction right at the end.
          this.separatedDurationSec = Math.min(
            totalDurationSec,
            Math.max(this.separatedDurationSec, chunk.startSec + chunk.durationSec),
          );
          this.pendingChunks = Math.max(0, plan.totalChunks - (i + 1));

          if (!this.localStopRequested) {
            const pctAfter = Math.min(
              99,
              Math.max(1, Math.round((this.separatedDurationSec / Math.max(0.1, totalDurationSec)) * 100)),
            );
            this.emitStatus(
              'buffering-initial',
              `Separating vocals… ${pctAfter}%`,
              totalDurationSec,
              { stageStep: 4 },
            );
          } else {
            this.localStoppedEarly = true;
            break;
          }

          // Yield one tick so Cancel / Stop & Sing Now clicks process immediately between chunks
          await new Promise<void>((resolve) => setTimeout(resolve, 0));
        } catch (err) {
          decoded = null;
          await this.unloadSeparatorOnIos();
          if (mySession !== this.sessionSeq) return;
          this.sessionSeq += 1;
          this.isLocalFileSession = false;
          this.localStopRequested = false;
          this.localStoppedEarly = false;
          this.pendingChunks = 0;
          const msg =
            err instanceof Error && err.message.trim()
              ? err.message
              : 'Unable to separate vocals from this audio file.';
          this.callbacks.onToast(msg, 'error');
          this.emitStatus('error', msg, 0, { stageStep: 4, errorMessage: msg });
          return;
        }
      }

      // Release raw input PCM for GC BEFORE melody extraction & playback AudioBuffer allocation!
      decoded = null;

      if (mySession !== this.sessionSeq) {
        await this.unloadSeparatorOnIos();
        return;
      }

      // Allow in-flight lyrics lookup a brief window to settle before finalizing
      if (!this.lyricsReady) {
        await Promise.race([
          lyricsPromise,
          new Promise<void>((resolve) => setTimeout(resolve, 1500)),
        ]);
      }
      if (mySession !== this.sessionSeq) {
        await this.unloadSeparatorOnIos();
        return;
      }

      this.pendingChunks = 0;
      await this.stopAndSaveToCache();
    } finally {
      releaseLocalWake();
    }
  }

  /**
   * Finish recording (called automatically on YouTube `'ended'` or when clicking "Stop & Sing Now"):
   * flush tail chunk, stop `getDisplayMedia` (unmuting speakers!), finish final chunk separation,
   * run vocal-activity drift check, save stems to OPFS, and start karaoke playback in the same tab.
   */
  public async stopAndSaveToCache(): Promise<void> {
    if (this.isFinalizing) {
      return;
    }
    if (this.isLocalFileSession && this.pendingChunks > 0) {
      if (this.localStopRequested) {
        return;
      }
      this.localStopRequested = true;
      this.localStoppedEarly = true;
      this.emitStatus(
        'buffering-initial',
        'Finishing current section & preparing playback…',
        this.lastCapturedSec,
        { stageStep: 4 },
      );
      return;
    }
    const wasStoppedEarly = this.localStoppedEarly;
    const myFinalizeSession = this.sessionSeq;
    this.isFinalizing = true;
    this.isRecordingSingleTab = false;
    this.localStopRequested = false;
    this.localStoppedEarly = false;
    let finalizeWakeRelease: (() => void) | null = null;
    let unloadedIosModel = false;

    try {
      if (!this.releaseWakeLock) {
        const wake = await acquireScreenWakeLock();
        finalizeWakeRelease = wake;
        this.releaseWakeLock = wake;
      }

      if (this.tabCapture) {
        this.tabCapture.flushFinalChunk();
        this.tabCapture.stop();
        this.tabCapture = null;
      }

      if (this.pendingChunks > 0) {
        this.emitStatus(
          'buffering-initial',
          'Finishing final vocal separation…',
          this.lastCapturedSec,
          { stageStep: 4 },
        );
      }

      await this.separationQueue.catch(() => undefined);

      // Reclaim ~376 MB WASM/GPU model memory on iOS right after separation finishes,
      // before running Whisper lyric generation, Melody extraction, CTC sync, or AudioBuffer allocation!
      if (isIosDevice()) {
        unloadedIosModel = true;
        await this.unloadSeparatorOnIos();
      }

      // Ensure background Lyrics Lookup has settled before deciding whether to generate lyrics
      if (this.activeLyricsLookupPromise) {
        await this.activeLyricsLookupPromise.catch(() => undefined);
      }

      if (myFinalizeSession !== this.sessionSeq) {
        return;
      }

      const stitcher = this.stitcher;
      const metadata = this.activeMetadata;
      if (!stitcher || !metadata || stitcher.getStitchedLength() === 0) {
        this.emitIdle();
        this.callbacks.onToast('No audio was captured yet — let YouTube play for a moment before stopping.', 'warning');
        return;
      }

      const totalSamples = stitcher.getStitchedLength();
      const slice = stitcher.sliceRange(0, totalSamples);
      this.stitcher = null; // Free stitcher scratch arrays immediately for iPhone Safari GC
      const durationSec = totalSamples / slice.sampleRate;
      const updatedMeta: SongMetadata = { ...metadata, durationSec };

      const vocalMono16k = downsampleStereoTo16kMono(
        slice.vocalLeft,
        slice.vocalRight,
        slice.sampleRate,
      );

      // Sync priority: explicit user LRC > pending user plain lyrics > API lyrics > Whisper fallback
      let syncedLyrics = this.manualLyricsOverride ?? this.activeLyrics;
      let driftOffsetMs = 0;
      let autoSyncedPlainLyrics = false;
      let skipTailTrimForPoorAlignment = false;
      let generatedLyricsLrc: string | undefined = undefined;
      let offerSmartFallbackGenerate = false;
      let lyricsGeneratedByWhisper = false;

      const hasLookupOrManualLyrics =
        Boolean(this.pendingPlainLyrics) || hasTrackLyricsContent(syncedLyrics);
      if (!hasLookupOrManualLyrics) {
        this.lyricsFound = false;
        this.lyricsReady = true;
      }

      // Conditional Whisper fallback runs right after red `✕ Lyrics Lookup` and BEFORE `Melody` & `Lyrics Alignment`
      if (!hasLookupOrManualLyrics && vocalMono16k.length > 0) {
        const modelCached = await isWhisperModelCached().catch(() => false);
        if (modelCached) {
          const mySession = this.sessionSeq;
          const abort = new AbortController();
          this.stepGenAbort = abort;
          const emitGen = (progress: LyricGenerationProgress): void => {
            if (mySession !== this.sessionSeq || abort.signal.aborted) return;
            this.callbacks.onSnapshot({
              active: true,
              status: 'streaming',
              stageStep: 4,
              modelReady: true,
              lyricsReady: true,
              lyricsFailed: true,
              isRecording: false,
              message: progress.message,
              capturedSec: this.lastCapturedSec,
              separatedSec: this.separatedDurationSec,
              bufferAheadSec: this.separatedDurationSec,
              targetInitialBufferSec: INITIAL_BUFFER_SEC,
              totalDurationSec: durationSec,
              pendingChunks: 0,
              modelId: this.activeModelId,
              isPreviewDsp: this.isPreviewDsp,
              advancedSeparation: this.advancedSeparationEnabled,
              ...(this.isLocalFileSession ? { isLocalFile: true } : {}),
              lyricGenProgress: progress,
            });
          };
          emitGen({
            phase: 'transcribing',
            percent: 4,
            indeterminate: true,
            message: 'Generating lyrics from isolated vocals…',
          });
          try {
            const generated = await generateLyricsFromVocals({
              vocalMono16k,
              sampleRate: 16000,
              durationSec,
              signal: abort.signal,
              onProgress: emitGen,
            });
            if (mySession !== this.sessionSeq || abort.signal.aborted) {
              return;
            }
            if (generated.track.lines.length > 0) {
              syncedLyrics = generated.track;
              generatedLyricsLrc = generated.lrcText;
              this.activeLyrics = syncedLyrics;
              lyricsGeneratedByWhisper = true;
            } else {
              offerSmartFallbackGenerate = true;
            }
          } catch (err) {
            const isAbort =
              abort.signal.aborted ||
              mySession !== this.sessionSeq ||
              (err instanceof DOMException && err.name === 'AbortError') ||
              (err instanceof Error && err.name === 'AbortError');
            if (isAbort) {
              return;
            }
            // Non-fatal: still let user sing immediately and offer manual retry
            offerSmartFallbackGenerate = true;
          } finally {
            if (this.stepGenAbort === abort) {
              this.stepGenAbort = null;
            }
          }
        } else {
          offerSmartFallbackGenerate = true;
        }
      }

      // Melody: Generate full-stem melody guide using the selected pitch backend (SwiftF0 default, MPM alternative)
      this.emitStatus('buffering-initial', 'Generating melody guide…', this.lastCapturedSec, {
        stageStep: 5,
      });
      await new Promise<void>((resolve) => setTimeout(resolve, 0));
      if (myFinalizeSession !== this.sessionSeq) {
        return;
      }

      const refreshed = await extractMelodyFromVocalStemAsync(vocalMono16k, 16000, 0, {
        backend: this.pitchBackend,
        includeRapBars: !this.isPreviewDsp,
        clarityMin: this.melodyClarityMin,
      });
      if (isIosDevice()) {
        disposeSwiftF0Worker();
      }
      if (myFinalizeSession !== this.sessionSeq) {
        return;
      }
      let finalBars: readonly NoteBar[] = refreshed.bars;

      // Lyrics Alignment: skip automatic CTC/drift when lyrics were just generated by Whisper (already timed!)
      this.emitStatus('buffering-initial', 'Syncing lyrics & preparing stage…', this.lastCapturedSec, {
        stageStep: 6,
      });

      const isPartialEarlyClip =
        wasStoppedEarly &&
        this.targetSongDurationSec > 0 &&
        durationSec < this.targetSongDurationSec * 0.85;
      const ctcChunkSec = isIosDevice() || isAndroidDevice() ? 12.0 : 28.0;

      const runStep6CtcAlign = async (
        rawText: string,
      ): Promise<{ readonly status: 'ok'; readonly track: LyricsTrack } | { readonly status: 'aborted' } | { readonly status: 'failed' }> => {
        const mySession = this.sessionSeq;
        const abort = new AbortController();
        this.step5AiSyncAbort = abort;
        const emitStep6 = (message: string, percent: number, indeterminate: boolean): void => {
          if (mySession !== this.sessionSeq || abort.signal.aborted) return;
          this.callbacks.onSnapshot({
            active: true,
            status: 'streaming',
            stageStep: 6,
            modelReady: true,
            lyricsReady: true,
            ...(this.lyricsFound === false ? { lyricsFailed: true } : {}),
            isRecording: false,
            message,
            capturedSec: this.lastCapturedSec,
            separatedSec: this.separatedDurationSec,
            bufferAheadSec: this.separatedDurationSec,
            targetInitialBufferSec: INITIAL_BUFFER_SEC,
            totalDurationSec: durationSec,
            pendingChunks: 0,
            modelId: this.activeModelId,
            isPreviewDsp: this.isPreviewDsp,
            advancedSeparation: this.advancedSeparationEnabled,
            ...(this.isLocalFileSession ? { isLocalFile: true } : {}),
            aiSyncProgress: { message, percent, indeterminate },
          });
        };
        emitStep6('Preparing lyric sync…', 8, true);
        try {
          const aligned = await alignLyricsTrackWithCtcModel({
            plainOrRawText: rawText,
            vocalMono16k,
            sampleRate: 16000,
            durationSec,
            chunkSec: ctcChunkSec,
            signal: abort.signal,
            onProgress: (p: CtcAlignProgress) => {
              const ui = formatCaptureStep5Progress(p);
              emitStep6(ui.message, ui.percent, ui.indeterminate);
            },
          });
          return { status: 'ok', track: aligned };
        } catch (err) {
          const isAbort =
            abort.signal.aborted ||
            mySession !== this.sessionSeq ||
            (err instanceof DOMException && err.name === 'AbortError') ||
            (err instanceof Error && err.name === 'AbortError');
          if (isAbort) {
            return { status: 'aborted' };
          }
          return { status: 'failed' };
        } finally {
          if (this.step5AiSyncAbort === abort) {
            this.step5AiSyncAbort = null;
          }
        }
      };

      if (!lyricsGeneratedByWhisper) {
        const plainSource =
          this.pendingPlainLyrics ??
          (syncedLyrics && !syncedLyrics.isSynced && syncedLyrics.plainLyrics.trim().length > 0
            ? syncedLyrics.plainLyrics.trim()
            : null);

        if (plainSource) {
          this.pendingPlainLyrics = null;
          if (!isPartialEarlyClip) {
            if (this.aiPrecisionSyncEnabled) {
              const ctcResult = await runStep6CtcAlign(plainSource);
              if (ctcResult.status === 'aborted') {
                return;
              }
              if (ctcResult.status === 'ok') {
                syncedLyrics = ctcResult.track;
              } else {
                syncedLyrics = autoSyncPlainLyricsToVocals(plainSource, vocalMono16k, 16000, durationSec);
              }
              this.activeLyrics = syncedLyrics;
              autoSyncedPlainLyrics = true;
            } else {
              syncedLyrics = autoSyncPlainLyricsToVocals(plainSource, vocalMono16k, 16000, durationSec);
              this.activeLyrics = syncedLyrics;
              autoSyncedPlainLyrics = true;
            }
          }
        } else if (
          !this.isPreviewDsp &&
          syncedLyrics &&
          syncedLyrics.isSynced &&
          syncedLyrics.lines.length > 0 &&
          syncedLyrics.source !== 'user-pasted'
        ) {
          const drift = detectLyricsDrift(vocalMono16k, syncedLyrics.lines);
          const firstVocalOnsetSec = findFirstVocalOnsetSec(vocalMono16k);
          if (
            shouldApplyAutoDriftShift({
              drift,
              lines: syncedLyrics.lines,
              audioDurationSec: durationSec,
              firstVocalOnsetSec,
            })
          ) {
            driftOffsetMs = Math.round(drift.estimatedOffsetMs);
            syncedLyrics = applyOffsetToTrack(syncedLyrics, driftOffsetMs);
            this.activeLyrics = syncedLyrics;
          } else if (drift.correlationAtZero < 0.35) {
            const trackText =
              syncedLyrics.lines
                .map((line) => line.text)
                .join('\n')
                .trim() || syncedLyrics.plainLyrics.trim();
            if (this.aiPrecisionSyncEnabled && !isPartialEarlyClip && trackText.length > 0) {
              const ctcResult = await runStep6CtcAlign(trackText);
              if (ctcResult.status === 'aborted') {
                return;
              }
              if (ctcResult.status === 'ok' && ctcResult.track.lines.length > 0) {
                syncedLyrics = ctcResult.track;
                this.activeLyrics = syncedLyrics;
                autoSyncedPlainLyrics = true;
              } else {
                skipTailTrimForPoorAlignment = true;
              }
            } else {
              skipTailTrimForPoorAlignment = true;
            }
          }
        }
      }

      if (
        !skipTailTrimForPoorAlignment &&
        syncedLyrics &&
        syncedLyrics.isSynced &&
        syncedLyrics.lines.length > 0 &&
        vocalMono16k.length > 0
      ) {
        syncedLyrics = trimTrailingWordTailsToVocalActivity(syncedLyrics, vocalMono16k);
        this.activeLyrics = syncedLyrics;
      }

      // Gate Fast Mode melody bars to synced lyric windows once final lyrics are settled
      if (this.isPreviewDsp && syncedLyrics?.isSynced && syncedLyrics.lines.length > 0) {
        finalBars = filterBarsToLyricWindows(finalBars, syncedLyrics.lines, 0, 0.65);
      }
      this.accumulatedBars = [...finalBars];

      // Skip saving partial early-stopped local clips under the full-song cache key so
      // re-uploading the same MP3 later separates the full song; always catch OPFS errors
      // (e.g. iOS Safari missing createWritable or quota limits) so playback NEVER fails!
      let savedEntry: CachedSongEntry | null = null;
      if (!wasStoppedEarly) {
        try {
          savedEntry = await this.cache.saveSong({
            metadata: updatedMeta,
            modelId: this.activeModelId,
            sampleRate: slice.sampleRate,
            instrumentalLeft: slice.instrumentalLeft,
            instrumentalRight: slice.instrumentalRight,
            vocalLeft: slice.vocalLeft,
            vocalRight: slice.vocalRight,
            ...(syncedLyrics ? { lyrics: syncedLyrics } : {}),
            pitchBars: finalBars,
          });
        } catch {
          savedEntry = null;
        }
      }

      const buffers: TrackAudioBuffers = {
        instrumental: createStereoAudioBuffer(
          slice.instrumentalLeft,
          slice.instrumentalRight,
          slice.sampleRate,
        ),
        vocals: createStereoAudioBuffer(
          slice.vocalLeft,
          slice.vocalRight,
          slice.sampleRate,
        ),
      };
      this.emitIdle();
      this.callbacks.onFinalizeSingleTabKaraoke({
        metadata: updatedMeta,
        buffers,
        lyrics: syncedLyrics,
        bars: finalBars,
        modelId: this.activeModelId,
        isPreviewDsp: this.isPreviewDsp,
        savedEntry,
        driftOffsetMs,
        autoSyncedPlainLyrics,
        ...(generatedLyricsLrc ? { generatedLyricsLrc } : {}),
        ...(offerSmartFallbackGenerate ? { offerSmartFallbackGenerate: true } : {}),
      });
    } catch {
      this.emitIdle();
      this.callbacks.onToast('Could not finish preparing this song. Please try again.', 'error');
    } finally {
      if (finalizeWakeRelease) {
        if (this.releaseWakeLock === finalizeWakeRelease) {
          this.releaseWakeLock = null;
        }
        finalizeWakeRelease();
        finalizeWakeRelease = null;
      }
      if (!unloadedIosModel && isIosDevice()) {
        await this.unloadSeparatorOnIos();
      }
      this.isFinalizing = false;
      this.isLocalFileSession = false;
      this.ytRecordingStatus = 'idle';
      this.targetSongDurationSec = 0;
    }
  }

  private releaseActiveWakeLock(): void {
    const release = this.releaseWakeLock;
    this.releaseWakeLock = null;
    if (release) {
      release();
    }
  }

  /** Dispose any loaded separation worker to reclaim GPU/WASM memory before spawning another heavy model. */
  public async unloadSeparatorIfLoaded(): Promise<void> {
    this.initializedModelKey = null;
    this.inFlightModelKey = null;
    this.inFlightModelPromise = null;
    this.modelReady = false;
    try {
      await this.separator.dispose();
    } catch {
      // Non-fatal during memory reclamation.
    }
  }

  /** On iOS, dispose the separation worker after song prep/abort/error to reclaim GPU/WASM RAM. */
  private async unloadSeparatorOnIos(): Promise<void> {
    if (!isIosDevice()) return;
    await this.unloadSeparatorIfLoaded();
  }

  private resetActiveCaptureSync(): void {
    const hadActive =
      this.isRecordingSingleTab ||
      this.isLocalFileSession ||
      this.isFinalizing ||
      this.tabCapture !== null ||
      this.step5AiSyncAbort !== null ||
      this.stepGenAbort !== null ||
      this.releaseWakeLock !== null ||
      this.lastEmittedStatus !== 'idle';
    if (!hadActive) return;

    this.sessionSeq += 1;
    this.releaseActiveWakeLock();
    if (this.step5AiSyncAbort) {
      this.step5AiSyncAbort.abort();
      this.step5AiSyncAbort = null;
    }
    if (this.stepGenAbort) {
      this.stepGenAbort.abort();
      this.stepGenAbort = null;
    }
    this.isRecordingSingleTab = false;
    this.isLocalFileSession = false;
    this.localStopRequested = false;
    this.localStoppedEarly = false;
    this.isFinalizing = false;
    this.tabCapture?.stop();
    this.tabCapture = null;
    this.stitcher = null;
    this.pendingChunks = 0;
    this.lastCapturedSec = 0;
    this.separatedDurationSec = 0;
    this.targetSongDurationSec = 0;
    this.ytRecordingStatus = 'idle';
    this.lyricsReady = false;
    this.lyricsFound = null;
    this.activeLyricsLookupPromise = null;
    this.emitIdle();
  }

  public async abortActiveCapture(): Promise<void> {
    this.resetActiveCaptureSync();
    await this.unloadSeparatorOnIos();
  }

  public async loadFromCache(videoIdOrKey: string): Promise<void> {
    const cached = await this.cache.loadSong(videoIdOrKey);
    if (!cached) {
      this.callbacks.onToast('Saved song could not be loaded from browser storage.', 'error');
      return;
    }
    await this.abortActiveCapture();
    this.manualLyricsOverride = null;
    this.pendingPlainLyrics = null;
    this.activeLyrics = cached.lyrics ?? null;
    const buffers = await materializeCachedBuffers(cached);
    this.callbacks.onCachedSongLoaded(
      cached.entry.metadata,
      buffers,
      cached.lyrics ?? null,
      cached.pitchBars ?? [],
      cached.entry.modelId,
    );
  }

  public async dispose(): Promise<void> {
    this.sessionSeq += 1;
    this.releaseActiveWakeLock();
    if (this.step5AiSyncAbort) {
      this.step5AiSyncAbort.abort();
      this.step5AiSyncAbort = null;
    }
    if (this.stepGenAbort) {
      this.stepGenAbort.abort();
      this.stepGenAbort = null;
    }
    this.lyricsFound = null;
    this.activeLyricsLookupPromise = null;
    this.isRecordingSingleTab = false;
    this.isLocalFileSession = false;
    this.localStopRequested = false;
    this.localStoppedEarly = false;
    this.isFinalizing = false;
    this.manualLyricsOverride = null;
    this.pendingPlainLyrics = null;
    this.activeLyrics = null;
    this.tabCapture?.stop();
    this.tabCapture = null;
    this.initializedModelKey = null;
    this.inFlightModelKey = null;
    this.inFlightModelPromise = null;
    this.modelReady = false;
    disposeSwiftF0Worker();
    await this.separator.dispose();
  }

  private resolveModelSelection(
    optionalOnnxModelUrl: string | undefined,
    advancedSeparation: boolean,
  ): {
    readonly requestedModelId: SeparationModelId;
    readonly modelUrl: string;
    readonly modelKey: string;
  } {
    const customUrl = optionalOnnxModelUrl?.trim();
    const requestedModelId: SeparationModelId = advancedSeparation
      ? 'roformer-webgpu'
      : 'mdx-voc-ft-webgpu';
    const modelUrl = customUrl || (advancedSeparation ? DEFAULT_ROFORMER_URL : DEFAULT_MDX_VOC_FT_URL);
    return {
      requestedModelId,
      modelUrl,
      modelKey: `${requestedModelId}|${modelUrl}`,
    };
  }

  private async ensureSeparatorInitialized(
    optionalOnnxModelUrl: string | undefined,
    reportToCaptureHud: boolean,
    mySession: number,
  ): Promise<SeparatorStatus> {
    const { requestedModelId, modelUrl, modelKey } = this.resolveModelSelection(
      optionalOnnxModelUrl,
      this.advancedSeparationEnabled,
    );

    if (this.initializedModelKey === modelKey && this.separator.getStatus().initialized) {
      const current = this.separator.getStatus();
      this.activeModelId = current.activeModelId;
      this.activeProvider = current.executionProvider;
      this.isPreviewDsp = current.isPreviewDsp;
      this.modelReady = true;
      this.callbacks.onBackgroundModelStatus?.({
        progress: null,
        ready: true,
        provider: current.executionProvider,
        ...(current.gpuEngine ? { gpuEngine: current.gpuEngine } : {}),
        ...(current.gpuPrecision ? { gpuPrecision: current.gpuPrecision } : {}),
        isPreviewDsp: current.isPreviewDsp,
        modelId: current.activeModelId,
        webgpuStftActive: current.webgpuStftActive,
        ...(current.webgpuDiagnostic ? { webgpuDiagnostic: current.webgpuDiagnostic } : {}),
      });
      return current;
    }

    if (this.inFlightModelPromise && this.inFlightModelKey === modelKey) {
      if (reportToCaptureHud && this.lastModelProgress && mySession === this.sessionSeq) {
        this.emitStatus('loading-model', this.lastModelProgress.message, this.lastCapturedSec, {
          stageStep: 1,
          modelProgress: this.lastModelProgress,
        });
      }
      return this.inFlightModelPromise;
    }

    const webgpu = await isWebGpuAvailable();
    this.activeModelId = requestedModelId;
    this.isPreviewDsp = false;
    this.modelReady = false;

    const modelLabel = requestedModelId === 'roformer-webgpu' ? 'RoFormer' : 'AI';
    const initialProgress: ModelLoadProgress = {
      phase: 'downloading',
      loadedBytes: 0,
      executionProvider: webgpu ? 'webgpu' : 'wasm',
      message: `Downloading ${modelLabel} vocal-removal model…`,
    };

    this.lastModelProgress = initialProgress;
    this.callbacks.onBackgroundModelStatus?.({
      progress: initialProgress,
      ready: false,
      provider: initialProgress.executionProvider ?? (webgpu ? 'webgpu' : 'wasm'),
      isPreviewDsp: false,
      modelId: requestedModelId,
    });

    if (reportToCaptureHud && mySession === this.sessionSeq) {
      this.emitStatus('loading-model', initialProgress.message, this.lastCapturedSec, {
        stageStep: 1,
        modelProgress: initialProgress,
      });
    }

    // Omit `preferWebGpu` so `ChunkSeparator.init()` uses `detectSeparationProfile()` across
    // iPhone/iPad/Android/Mac Safari (`builtin-wgsl` GPU -> lean 15 MB WASM fallback) and Desktop Chrome.
    const promise = this.separator
      .init({
        modelId: requestedModelId,
        modelUrl,
        onProgress: (progress) => {
          this.lastModelProgress = progress;
          this.callbacks.onBackgroundModelStatus?.({
            progress,
            ready: progress.phase === 'ready',
            provider: progress.executionProvider ?? this.activeProvider,
            isPreviewDsp: progress.executionProvider === 'dsp',
            modelId: requestedModelId,
          });
          if (this.lastEmittedStatus === 'loading-model') {
            this.emitStatus('loading-model', progress.message, this.lastCapturedSec, {
              stageStep: 1,
              modelProgress: progress,
            });
          }
        },
      })
      .then((sepStatus) => {
        this.initializedModelKey = modelKey;
        this.activeModelId = sepStatus.activeModelId;
        this.activeProvider = sepStatus.executionProvider;
        this.isPreviewDsp = sepStatus.isPreviewDsp;
        this.modelReady = true;
        this.callbacks.onBackgroundModelStatus?.({
          progress: null,
          ready: true,
          provider: sepStatus.executionProvider,
          ...(sepStatus.gpuEngine ? { gpuEngine: sepStatus.gpuEngine } : {}),
          ...(sepStatus.gpuPrecision ? { gpuPrecision: sepStatus.gpuPrecision } : {}),
          isPreviewDsp: sepStatus.isPreviewDsp,
          modelId: sepStatus.activeModelId,
          webgpuStftActive: sepStatus.webgpuStftActive,
          ...(sepStatus.webgpuDiagnostic ? { webgpuDiagnostic: sepStatus.webgpuDiagnostic } : {}),
        });
        if (sepStatus.isPreviewDsp && reportToCaptureHud) {
          this.callbacks.onToast(
            `${modelLabel} unavailable (offline or blocked) — using Fast Mode vocal removal instead.`,
            'warning',
          );
        }
        if (this.lastEmittedStatus !== 'idle') {
          this.reemitCurrentSnapshot();
        }
        return sepStatus;
      })
      .catch(async () => {
        // Hard fallback to Fast Mode if worker/runtime initialization threw unexpectedly
        const fallbackStatus = await this.separator.init({
          modelId: 'dsp-midside',
          preferWebGpu: false,
        });
        this.initializedModelKey = null;
        this.activeModelId = fallbackStatus.activeModelId;
        this.activeProvider = fallbackStatus.executionProvider;
        this.isPreviewDsp = true;
        this.modelReady = true;
        this.callbacks.onBackgroundModelStatus?.({
          progress: null,
          ready: true,
          provider: 'dsp',
          gpuEngine: 'dsp',
          isPreviewDsp: true,
          modelId: 'dsp-midside',
          webgpuStftActive: false,
        });
        if (reportToCaptureHud) {
          this.callbacks.onToast(
            `${modelLabel} unavailable — fell back to Fast Mode vocal removal.`,
            'warning',
          );
        }
        if (this.lastEmittedStatus !== 'idle') {
          this.reemitCurrentSnapshot();
        }
        return fallbackStatus;
      })
      .finally(() => {
        if (this.inFlightModelKey === modelKey) {
          this.inFlightModelKey = null;
          this.inFlightModelPromise = null;
        }
      });

    this.inFlightModelKey = modelKey;
    this.inFlightModelPromise = promise;
    return promise;
  }

  private async launchSingleTabCapture(
    ref: YouTubeVideoRef,
    optionalOnnxModelUrl: string | undefined,
    mySession: number,
  ): Promise<void> {
    const placeholderMetadata: SongMetadata = {
      id: ref.videoId,
      title: `YouTube (${ref.videoId})`,
      artist: 'Fetching track info…',
      durationSec: 210,
      youtubeVideoId: ref.videoId,
      thumbnailUrl: `https://i.ytimg.com/vi/${ref.videoId}/hqdefault.jpg`,
    };
    const emptyLyrics: LyricsTrack = {
      source: 'none',
      isSynced: false,
      hasWordSync: false,
      offsetMs: 0,
      lines: [],
      plainLyrics: '',
    };

    this.activeMetadata = placeholderMetadata;
    this.activeLyrics = emptyLyrics;
    this.accumulatedBars = [];
    this.lastCapturedSec = 0;
    this.separatedDurationSec = 0;
    this.pendingChunks = 0;
    this.targetSongDurationSec = 0;
    this.ytRecordingStatus = 'loading';
    this.lyricsReady = false;
    this.lyricsFound = null;

    const { requestedModelId, modelKey } = this.resolveModelSelection(
      optionalOnnxModelUrl,
      this.advancedSeparationEnabled,
    );
    this.modelReady = this.initializedModelKey === modelKey && this.separator.getStatus().initialized;

    // 1. Lyrics Lookup runs in parallel — never blocks Chrome user-activation!
    this.activeLyricsLookupPromise = resolveYouTubeMetadataAndLyrics(ref)
      .then((resolved) => {
        if (mySession !== this.sessionSeq) return;
        this.activeMetadata = resolved.metadata;
        const effectiveLyrics = this.manualLyricsOverride ?? resolved.lyrics;
        if (!this.pendingPlainLyrics) {
          this.activeLyrics = effectiveLyrics;
        }
        this.lyricsReady = true;
        this.lyricsFound =
          Boolean(this.pendingPlainLyrics) || hasTrackLyricsContent(effectiveLyrics);
        this.callbacks.onMetadataAndLyrics(
          resolved.metadata,
          effectiveLyrics,
          resolved.sponsorBlockNote,
          resolved.lyricConfidence,
          resolved.lyricCandidates,
        );
        if (this.lastEmittedStatus !== 'idle') {
          this.reemitCurrentSnapshot();
        }
      })
      .catch(() => {
        if (mySession !== this.sessionSeq) return;
        this.lyricsReady = true;
        this.lyricsFound =
          Boolean(this.pendingPlainLyrics) || hasTrackLyricsContent(this.manualLyricsOverride);
        if (this.lastEmittedStatus !== 'idle') {
          this.reemitCurrentSnapshot();
        }
      });

    // 2. Step 1 (AI Model) runs in parallel (0 ms if already preloaded, or shares in-flight download!)
    const modelInitPromise = this.ensureSeparatorInitialized(optionalOnnxModelUrl, !this.modelReady, mySession);

    // 3. Step 3 (Single-Tab Embedded Capture — current-tab, startPaused: true, ZERO popup window!)
    this.emitStatus(
      'requesting-tab',
      describeCaptureFlowMessage({
        status: 'requesting-tab',
        capturedSec: 0,
        separatedSec: 0,
        bufferAheadSec: 0,
        targetInitialBufferSec: INITIAL_BUFFER_SEC,
        stageStep: 3,
      }),
      0,
      { stageStep: 3 },
    );

    const capture = new RollingTabCapture({
      captureMode: 'current-tab',
      startPaused: true,
      chunkDurationSec: CHUNK_DURATION_SEC,
      overlapSec: CHUNK_OVERLAP_SEC,
      modelId: requestedModelId,
      webgpuAvailable: this.activeProvider === 'webgpu',
      onChunk: (chunk) => {
        if (mySession === this.sessionSeq) this.enqueueSeparation(chunk, mySession, modelInitPromise);
      },
      onStateChange: (state) => {
        if (mySession !== this.sessionSeq || this.isFinalizing) return;
        this.lastCapturedSec = state.capturedDurationSec;
        const dur = this.callbacks.getEmbeddedYouTubeDurationSec();
        if (dur > 0) this.targetSongDurationSec = dur;
        const effectiveStatusForStep: CaptureStatus =
          this.isRecordingSingleTab && (state.status === 'paused' || state.status === 'streaming')
            ? 'buffering-initial'
            : state.status;
        const stageStep = resolveCaptureStageStep(effectiveStatusForStep, undefined, {
          pendingChunks: this.pendingChunks,
          separatedSec: this.separatedDurationSec,
        });
        const safeErrorMessage = state.errorMessage
          ? formatCaptureErrorMessage(state.errorMessage)
          : undefined;
        const bufferAheadSec = this.playbackEngine.getBufferAheadSec();
        this.emitStatus(
          state.status,
          describeCaptureFlowMessage({
            status: state.status,
            capturedSec: state.capturedDurationSec,
            separatedSec: this.separatedDurationSec,
            bufferAheadSec,
            targetInitialBufferSec: INITIAL_BUFFER_SEC,
            pendingChunks: this.pendingChunks,
            stageStep,
            isRecording: this.isRecordingSingleTab,
            ...(this.targetSongDurationSec > 0 ? { totalDurationSec: this.targetSongDurationSec } : {}),
            ytRecordingStatus: this.ytRecordingStatus,
            ...(safeErrorMessage ? { errorMessage: safeErrorMessage } : {}),
          }),
          state.capturedDurationSec,
          {
            stageStep,
            ...(safeErrorMessage ? { errorMessage: safeErrorMessage } : {}),
          },
        );
      },
    });
    this.tabCapture = capture;

    try {
      await capture.start();
    } catch (err) {
      this.sessionSeq += 1;
      const msg = formatCaptureErrorMessage(err);
      this.callbacks.onToast(msg, 'error');
      this.emitIdle();
      return;
    }

    if (mySession !== this.sessionSeq) {
      capture.stop();
      return;
    }

    this.isRecordingSingleTab = true;

    // Tab share granted (speakers silenced by suppressLocalAudioPlayback) — play embedded YouTube unmuted!
    try {
      await this.callbacks.onStartEmbeddedYouTubeForCapture(ref.videoId, ref.startSeconds ?? 0);
      if (mySession !== this.sessionSeq) return;
      const dur = this.callbacks.getEmbeddedYouTubeDurationSec();
      if (dur > 0) {
        this.targetSongDurationSec = dur;
      }
    } catch (err) {
      if (mySession !== this.sessionSeq) return;
      const msg = err instanceof Error ? err.message : 'Unable to start embedded YouTube player for capture.';
      this.isRecordingSingleTab = false;
      capture.stop();
      this.tabCapture = null;
      this.callbacks.onToast(msg, 'error');
      this.emitStatus('error', msg, 0, { stageStep: 3, errorMessage: msg });
      return;
    }

    // Verify model initialization succeeded without errors
    try {
      await modelInitPromise;
    } catch (err) {
      if (mySession !== this.sessionSeq) return;
      const msg = err instanceof Error ? err.message : 'Unable to initialize vocal-separation model.';
      this.isRecordingSingleTab = false;
      capture.stop();
      this.tabCapture = null;
      this.callbacks.onToast(msg, 'error');
      this.emitStatus('error', msg, 0, { stageStep: 1, errorMessage: msg });
    }
  }

  private enqueueSeparation(
    chunk: AudioChunk,
    mySession: number,
    modelInitPromise: Promise<SeparatorStatus>,
  ): void {
    this.pendingChunks += 1;
    if (this.isRecordingSingleTab && !this.isFinalizing) {
      const bufferAheadSec = this.playbackEngine.getBufferAheadSec();
      this.emitStatus(
        'buffering-initial',
        describeCaptureFlowMessage({
          status: 'buffering-initial',
          capturedSec: this.lastCapturedSec,
          separatedSec: this.separatedDurationSec,
          bufferAheadSec,
          targetInitialBufferSec: INITIAL_BUFFER_SEC,
          pendingChunks: this.pendingChunks,
          stageStep: 4,
          ...(this.targetSongDurationSec > 0 ? { totalDurationSec: this.targetSongDurationSec } : {}),
          ytRecordingStatus: this.ytRecordingStatus,
        }),
        this.lastCapturedSec,
        { stageStep: 4 },
      );
    }
    this.separationQueue = this.separationQueue.then(async () => {
      if (mySession !== this.sessionSeq) return;
      try {
        await modelInitPromise;
        if (mySession !== this.sessionSeq) return;
        const separated = await this.separator.separate(chunk);
        if (mySession !== this.sessionSeq) return;
        if (!this.stitcher) {
          this.stitcher = new OverlapAddStitcher(separated.sampleRate, CHUNK_OVERLAP_SEC, 600);
        }
        this.stitcher.appendChunk(separated);

        const melody = extractMelodyFromVocalStem(separated.vocalMono16k, 16000, separated.startSec, {
          includeRapBars: !this.isPreviewDsp,
          clarityMin: this.melodyClarityMin,
        });
        this.mergeIncrementalBars(melody.bars, separated.startSec);

        this.separatedDurationSec = Math.max(this.separatedDurationSec, separated.startSec + separated.durationSec);
        this.pendingChunks = Math.max(0, this.pendingChunks - 1);
        this.tabCapture?.updateSeparationProgress(
          this.separatedDurationSec,
          this.playbackEngine.getBufferAheadSec(),
          this.pendingChunks,
        );
      } catch (err) {
        this.pendingChunks = Math.max(0, this.pendingChunks - 1);
        this.callbacks.onToast(err instanceof Error ? err.message : 'Chunk separation failed.', 'error');
      }
    });
  }

  private mergeIncrementalBars(newBars: readonly NoteBar[], chunkStartSec: number): void {
    this.accumulatedBars = mergeIncrementalBarsList(
      this.accumulatedBars,
      newBars,
      chunkStartSec,
      CHUNK_OVERLAP_SEC,
    );
    this.callbacks.onNoteBarsUpdated(this.accumulatedBars);
  }

  private reemitCurrentSnapshot(): void {
    this.emitStatus(this.lastEmittedStatus, this.lastEmittedMessage, this.lastCapturedSec, {
      stageStep: this.lastEmittedStep,
      ...(this.lastModelProgress && this.lastEmittedStatus === 'loading-model'
        ? { modelProgress: this.lastModelProgress }
        : {}),
    });
  }

  private emitStatus(
    status: CaptureStatus,
    message: string,
    capturedSec: number,
    options?: {
      readonly errorMessage?: string;
      readonly modelProgress?: ModelLoadProgress;
      readonly stageStep?: CaptureStageStep;
    },
  ): void {
    const resolvedStep =
      options?.stageStep ??
      resolveCaptureStageStep(status, undefined, {
        pendingChunks: this.pendingChunks,
        separatedSec: this.separatedDurationSec,
      });
    this.lastEmittedStatus = status;
    this.lastEmittedStep = resolvedStep;
    this.lastEmittedMessage = message;

    const isActive = status !== 'idle' && status !== 'stopped';
    this.callbacks.onSnapshot({
      active: isActive,
      status,
      message,
      capturedSec,
      separatedSec: this.separatedDurationSec,
      bufferAheadSec: this.playbackEngine.getBufferAheadSec(),
      targetInitialBufferSec: INITIAL_BUFFER_SEC,
      pendingChunks: this.pendingChunks,
      modelId: this.activeModelId,
      isPreviewDsp: this.isPreviewDsp,
      ...(isActive
        ? {
            modelReady: this.modelReady,
            lyricsReady: this.lyricsReady,
            ...(this.lyricsFound === false ? { lyricsFailed: true } : {}),
          }
        : {}),
      ...(isActive ? { isRecording: this.isRecordingSingleTab } : {}),
      ...(isActive && this.targetSongDurationSec > 0 ? { totalDurationSec: this.targetSongDurationSec } : {}),
      ...(isActive && this.isRecordingSingleTab ? { ytRecordingStatus: this.ytRecordingStatus } : {}),
      ...(isActive ? { advancedSeparation: this.advancedSeparationEnabled } : {}),
      ...(isActive && this.isLocalFileSession ? { isLocalFile: true } : {}),
      ...(options?.modelProgress ? { modelProgress: options.modelProgress } : {}),
      stageStep: resolvedStep,
      ...(options?.errorMessage ? { errorMessage: options.errorMessage } : {}),
    });
  }

  private emitIdle(): void {
    this.emitStatus('idle', '', 0, { stageStep: 1 });
  }
}

function hasTrackLyricsContent(track: LyricsTrack | null): boolean {
  return Boolean(track && (track.lines.length > 0 || track.plainLyrics.trim().length > 0));
}

function formatCaptureStep5Progress(p: CtcAlignProgress): {
  readonly message: string;
  readonly percent: number;
  readonly indeterminate: boolean;
} {
  const pct = Math.max(0, Math.min(100, Math.round(p.percent ?? 0)));
  if (p.phase === 'downloading') {
    if (p.totalBytes && p.totalBytes > 0) {
      const loadedMb = ((p.loadedBytes ?? 0) / 1048576).toFixed(0);
      const totalMb = (p.totalBytes / 1048576).toFixed(0);
      return {
        message: `Downloading lyric sync model (${loadedMb} / ${totalMb} MB · ${pct}%)…`,
        percent: Math.max(4, pct),
        indeterminate: false,
      };
    }
    return {
      message: 'Downloading lyric sync model…',
      percent: 15,
      indeterminate: true,
    };
  }
  if (p.phase === 'compiling') {
    return {
      message: 'Preparing lyric sync model…',
      percent: 100,
      indeterminate: true,
    };
  }
  return {
    message: `Aligning lyrics to vocals (${pct}%)…`,
    percent: Math.max(6, pct),
    indeterminate: false,
  };
}
