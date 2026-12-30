/**
 * Top-level MikroFun (`Editorial Hug`) Karaoke Stage application controller.
 *
 * Coordinates playback (`KaraokePlaybackEngine`), single-tab embedded YouTube video
 * (`YouTubeBackgroundPlayer`), full-width bottom Melody Ribbon (`PitchStageCanvas`),
 * Apple Music Sing scrolling lyrics (`LyricsOverlayController`), live scoring
 * (`KaraokeScoringEngine`), mic / simulated singing, OPFS cache, background model
 * preloading, top-right Settings popover (including Advanced Audio Separation),
 * and Single-Tab Embedded Capture (`RollingCaptureController`).
 */

import {
  KaraokePlaybackEngine,
  SongOpfsCache,
  YouTubeBackgroundPlayer,
  downsampleStereoTo16kMono,
  isAndroidDevice,
  isIosDevice,
  isSafariDesktop,
  isSupportedLocalAudioFile,
  mapYouTubePlayerState,
  parseYouTubeUrl,
  type PlaybackMonitorMode,
  type TrackAudioBuffers,
} from '../audio';
import {
  LYRIC_DURATION_MISMATCH_THRESHOLD_SEC,
  alignLyricsTrackWithCtcModel,
  applyOffsetToTrack,
  autoSyncPlainLyricsToVocals,
  checkLyricsDurationMatch,
  containsJapaneseScript,
  containsKanji,
  detectLyricsDrift,
  enrichLyricsTrackWithJapaneseRomaji,
  findFirstVocalOnsetSec,
  generateLyricsFromVocals,
  isCtcModelCached,
  isWhisperModelCached,
  lookupLyrics,
  rerankCandidatesForVideoDuration,
  serializeTrackToLrc,
  shouldApplyAutoDriftShift,
  trimTrailingWordTailsToVocalActivity,
  type CtcAlignProgress,
  type LyricGenerationProgress,
} from '../lyrics';
import {
  DEFAULT_OFFLINE_CLARITY_MIN,
  KaraokeScoringEngine,
  disposeSwiftF0Worker,
  extractMelodyFromVocalStem,
  extractMelodyFromVocalStemAsync,
  filterBarsToLyricWindows,
} from '../pitch';
import type {
  LyricMatchCandidate,
  LyricMatchConfidence,
  LyricsTrack,
  MicPitchSample,
  NoteBar,
  PitchBackendId,
  SeparationModelId,
  SongMetadata,
  YouTubePlaybackStatus,
} from '../types/karaoke';
import {
  RollingCaptureController,
  createIdleCaptureSnapshot,
  isDesktopChromeCaptureSupported,
  type CaptureFlowSnapshot,
  type FinalizedSingleTabKaraoke,
} from './captureFlow';
import { formatTime } from './formatters';
import { LyricsOverlayController } from './lyricsOverlay';
import { MicSessionController } from './micControls';
import { StageModalsController } from './modals';
import { PitchStageCanvas } from './pitchCanvas';
import { SimulatedSinger } from './simulatedSinger';
import { bindStageControls } from './stageBindings';
import { buildStageScrimBackground } from './stageTemplate';
import {
  mountStageView,
  setLyricsConfirmPromptVisible,
  setMicReadyPromptVisible,
  setSignedSecText,
  setTogglePillState,
  showStageToast,
  updateCaptureHud,
  updateHardwareAccelerationBadge,
  updateLiveStatusPill,
  updatePitchCueBadge,
  updatePlayPauseButton,
  updateScoreHud,
  updateTrackLyricsPill,
  type StageDomRefs,
} from './stageView';
import {
  deriveLiveStatusPill,
  derivePitchCue,
  type BackgroundModelStatus,
} from './statusFormatter';
import { TutorialTourController, isTutorialSeen } from './tutorialTour';
import { acquireScreenWakeLock } from './wakeLock';

/** Friendly guardrail toast shown when iOS users try to enable desktop-only high-memory AI modes. */
export const IOS_HIGH_MEMORY_GUARDRAIL_MESSAGE = 'This high-memory mode requires Desktop Chrome.';

const YT_SYNC_INTERVAL_MS = 250;
const YT_AMBIENT_FALLBACK_TIMEOUT_MS = 5000;
const MELODY_CLARITY_STORAGE_KEY = 'mikrofun:melody-clarity-min';
const PITCH_BACKEND_STORAGE_KEY = 'mikrofun:pitchBackend:v1';
const AI_PRECISION_SYNC_STORAGE_KEY = 'mikrofun:aiPrecisionSync:v1';
const LYRIC_OFFSET_STORAGE_PREFIX = 'mikrofun:lyricOffset:v1:';
const LYRIC_OFFSET_LIMIT_MS = 15000;

const TUTORIAL_PREVIEW_CAPTURE_SNAPSHOT: CaptureFlowSnapshot = {
  active: true,
  status: 'buffering-initial',
  stageStep: 4,
  modelReady: true,
  lyricsReady: true,
  isRecording: true,
  message: 'Recording & removing vocals locally…',
  capturedSec: 124,
  separatedSec: 92,
  bufferAheadSec: 18,
  targetInitialBufferSec: 15,
  totalDurationSec: 258,
  pendingChunks: 2,
  modelId: 'mdx-voc-ft-webgpu',
  isPreviewDsp: false,
};

/** Main lifecycle controller binding the MikroFun Stage UI to all feature engines. */
export class KaraokeAppController {
  private readonly refs: StageDomRefs;
  private readonly playback = new KaraokePlaybackEngine();
  private readonly ytPlayer: YouTubeBackgroundPlayer;
  private readonly cache = new SongOpfsCache();
  private readonly scoring = new KaraokeScoringEngine();
  private readonly simSinger = new SimulatedSinger();
  private readonly pitchCanvas: PitchStageCanvas;
  private readonly lyricsOverlay: LyricsOverlayController;
  private readonly micSession: MicSessionController;
  private readonly modals: StageModalsController;
  private readonly captureFlow: RollingCaptureController;
  private readonly tutorialTour: TutorialTourController;

  private octaveInvariant = true;
  private showMelody = true;
  private showScore = true;
  private videoBackgroundVisible = true;
  private advancedSeparation = false;
  private aiPrecisionSyncEnabled = loadSavedAiPrecisionSync();
  private aiSyncModelCached = false;
  private melodyClarityMin = loadSavedMelodyClarity();
  private pitchBackend: PitchBackendId = loadSavedPitchBackend();
  private melodyReextractSeq = 0;
  private melodyGenStatusText: string | null = null;
  private settingsOpen = false;
  private lyricUserOffsetMs = 0;
  private isScrubbing = false;

  private readonly handleDocumentClick = (event: MouseEvent): void => {
    if (!this.settingsOpen) return;
    const target = event.target;
    if (!(target instanceof Node)) return;
    if (this.refs.settingsMenu.contains(target) || this.refs.settingsBtn.contains(target)) {
      return;
    }
    this.setSettingsOpen(false);
  };

  private readonly handleDocumentKeyDown = (event: KeyboardEvent): void => {
    if (this.settingsOpen && event.key === 'Escape') {
      this.setSettingsOpen(false);
      this.refs.settingsBtn.focus();
    }
  };

  private readonly handleVisibilityChange = (): void => {
    if (document.visibilityState === 'visible' && this.playback.getIsPlaying()) {
      void this.playback.wake();
    }
  };

  private activeVocalEntrySec = 0;
  private activeDurationSec = 0;
  private activeLyricsPlain = '';
  private activeLyricsTrack: LyricsTrack | null = null;
  private activeLyricCandidates: readonly LyricMatchCandidate[] = [];
  private activeLyricConfidence: LyricMatchConfidence = 'none';
  private activeLyricDurationSec: number | undefined = undefined;
  private activeLyricDurationMismatchReason: string | null = null;
  private knownVideoDurationSec = 0;
  private lyricsConfirmedByUser = false;
  private activeThumbnailUrl: string | undefined = undefined;
  private activeTrackIsFastMode = false;
  private activeSongMetadata: SongMetadata | null = null;
  private activeTrackBuffers: TrackAudioBuffers | null = null;
  private activeModelId: SeparationModelId = 'mdx-voc-ft-webgpu';
  private rawNoteBars: readonly NoteBar[] = [];
  private activeNoteBars: readonly NoteBar[] = [];
  private romajiEnrichmentSeq = 0;
  private aiSyncAbort: AbortController | null = null;
  private aiSyncStatusText: string | null = null;
  private aiSyncSeq = 0;
  private releaseAiSyncWakeLock: (() => void) | null = null;
  private whisperModelCached = false;
  private lyricGenAbort: AbortController | null = null;
  private lyricGenStatusText: string | null = null;
  private lyricGenSeq = 0;
  private releaseLyricGenWakeLock: (() => void) | null = null;
  private offerSmartFallbackGenerate = false;
  private smartFallbackDismissed = false;
  private activeVocalMono16k: { readonly samples: Float32Array; readonly sampleRate: number } | null = null;
  private pendingPlainLyrics: string | null = null;
  private autoResumeMicOnPlay = false;
  private ytMountSeq = 0;
  private ytFallbackTimerId: number | null = null;
  private rafId = 0;
  private lastYtSyncMs = 0;

  // Live Status Pill & Pitch Cue state
  private captureSnapshot: CaptureFlowSnapshot = createIdleCaptureSnapshot();
  private tutorialPreviewingCaptureHud = false;
  private backgroundModelStatus: BackgroundModelStatus | null = null;
  private ytStatus: YouTubePlaybackStatus = 'idle';
  private isLoadingTrack = false;
  private hasStartedPlayback = false;
  private hasLoadedTrack = false;
  private hasLoadedLyrics = false;
  private wasPlayingLastFrame = false;
  private lastRenderedPillKey = '';
  private lastRenderedCueKey = '';
  private readonly youtubeEntrySupported = isYouTubeEntrySupported();

  public constructor(root: HTMLElement) {
    this.refs = mountStageView(root);
    this.applyYouTubeEntryAvailability();
    this.pitchCanvas = new PitchStageCanvas(this.refs.pitchCanvas);
    this.lyricsOverlay = new LyricsOverlayController(this.refs.lyricsMount, {
      onSeekToTime: (sec) => this.seekTo(sec),
      onProvideLyrics: () => this.openLyricsPickerModal(),
      onOpenSavedSongs: () => {
        this.setSettingsOpen(false);
        void this.refreshCacheUi(true);
      },
      youtubeSupported: this.youtubeEntrySupported,
    });
    this.micSession = new MicSessionController(
      this.refs,
      () => this.playback.getCurrentTime(),
      (sample) => this.handleSingerSample(sample),
    );

    this.ytPlayer = new YouTubeBackgroundPlayer({
      onStateChange: (stateCode) => {
        this.handleYouTubeStatusChange(mapYouTubePlayerState(stateCode));
      },
      onStatusChange: (status) => {
        this.handleYouTubeStatusChange(status);
      },
      onError: () => {
        this.refs.ytBackdropLayer.style.opacity = '0';
        this.handleYouTubeStatusChange('ambient-fallback');
      },
    });

    this.modals = new StageModalsController(root, {
      getDurationSec: () => this.activeDurationSec || this.playback.getDuration(),
      onApplyLyrics: (track) => this.applyManualLyrics(track),
      onSelectCandidate: (candidate) => this.applySelectedCandidate(candidate),
      onGenerateLyricsFromAudio: () => void this.startGenerateLyricsFromAudio(),
      onPlayCachedSong: (key) => {
        this.resetStageForNewSource(true);
        void this.captureFlow.loadFromCache(key);
      },
      onDeleteCachedSong: async (key) => {
        await this.cache.deleteSong(key);
        await this.refreshCacheUi(true);
      },
      youtubeSupported: this.youtubeEntrySupported,
    });

    this.captureFlow = new RollingCaptureController(this.playback, this.cache, {
      onSnapshot: (snap) => {
        this.captureSnapshot = snap;
        if (snap.active && this.tutorialPreviewingCaptureHud) {
          this.tutorialPreviewingCaptureHud = false;
          this.refs.captureHud.classList.remove('pointer-events-none');
        }
        if (!this.tutorialPreviewingCaptureHud) {
          updateCaptureHud(this.refs, snap);
        }
        if (!snap.active && !this.hasLoadedTrack && this.refs.trackTitleEl.textContent === 'Loading song…') {
          this.refs.trackTitleEl.textContent = 'Ready to Sing';
          this.refs.trackArtistEl.textContent = this.youtubeEntrySupported
            ? 'Paste a YouTube link, upload an MP3, or open Saved'
            : 'Upload an MP3 above or open Saved';
        }
        this.lyricsOverlay.setCaptureLoadingState(describeStageLoadingMessage(snap));
        this.refreshLiveStatusPill();
      },
      onBackgroundModelStatus: (status) => {
        this.backgroundModelStatus = status;
        updateHardwareAccelerationBadge(this.refs, status);
        this.refreshLiveStatusPill();
      },
      onMetadataAndLyrics: (meta, lyrics, note, confidence, candidates) =>
        this.applyMetadataAndLyrics(meta, lyrics, note, confidence, candidates),
      onCachedSongLoaded: (meta, buffers, lyrics, bars, modelId) => {
        this.cancelAiPrecisionSync(false);
        this.cancelGenerateLyrics(false);
        this.pendingPlainLyrics = null;
        this.offerSmartFallbackGenerate = false;
        this.smartFallbackDismissed = false;
        const hasSavedLyrics = Boolean(
          lyrics && (lyrics.lines.length > 0 || lyrics.plainLyrics.trim().length > 0),
        );
        this.activeLyricCandidates = [];
        this.activeLyricConfidence = hasSavedLyrics ? 'high' : 'none';
        this.activeLyricDurationSec = undefined;
        this.activeLyricDurationMismatchReason = null;
        this.knownVideoDurationSec = meta.durationSec > 0 ? meta.durationSec : 0;
        this.lyricsConfirmedByUser = hasSavedLyrics;
        setLyricsConfirmPromptVisible(this.refs, false);
        this.mountLoadedBuffers(
          meta,
          buffers,
          lyrics,
          bars,
          modelId === 'roformer-webgpu' ? 'Saved · Advanced' : 'Saved',
          modelId,
        );
      },
      onStartEmbeddedYouTubeForCapture: async (videoId, startSec) => {
        this.wasPlayingLastFrame = false;
        await this.playback.pause();
        updatePlayPauseButton(this.refs, this.hasLoadedTrack ? 'ready' : 'idle');
        await this.mountYouTubeBackdrop(videoId, startSec ?? 0, true, false);
        this.ytPlayer.unmute();
        this.ytPlayer.play();
      },
      getEmbeddedYouTubeDurationSec: () => this.ytPlayer.getDurationSec(),
      onFinalizeSingleTabKaraoke: (result) => void this.startFinalizedSingleTabKaraoke(result),
      onNoteBarsUpdated: (bars) => this.setNoteBars(bars, false),
      onToast: (msg, tone) => showStageToast(this.refs.toastContainer, msg, tone),
    });

    this.tutorialTour = new TutorialTourController(root, {
      youtubeSupported: this.youtubeEntrySupported,
      onStepChange: (step) => {
        if (step?.id === 'take-your-time' && !this.captureSnapshot.active) {
          this.tutorialPreviewingCaptureHud = true;
          this.refs.captureHud.classList.add('pointer-events-none');
          updateCaptureHud(this.refs, TUTORIAL_PREVIEW_CAPTURE_SNAPSHOT);
          return;
        }
        if (this.tutorialPreviewingCaptureHud) {
          this.tutorialPreviewingCaptureHud = false;
          this.refs.captureHud.classList.remove('pointer-events-none');
          updateCaptureHud(this.refs, this.captureSnapshot);
        }
      },
      onFinish: () => {
        if (this.youtubeEntrySupported) {
          this.refs.youtubeInput.focus();
        } else {
          this.refs.uploadMp3Btn.focus();
        }
      },
    });

    this.wireControls();
    document.addEventListener('click', this.handleDocumentClick);
    document.addEventListener('keydown', this.handleDocumentKeyDown);
    document.addEventListener('visibilitychange', this.handleVisibilityChange);
    this.refreshLiveStatusPill();
    this.startRenderLoop();
    void this.bootstrap();
  }

  /** Hide YouTube URL entry and promote Upload MP3 as the primary CTA on iOS, Android, and Safari. */
  private applyYouTubeEntryAvailability(): void {
    if (this.youtubeEntrySupported) {
      return;
    }
    this.refs.youtubeForm.dataset['youtubeDisabled'] = 'true';
    this.refs.youtubeForm.className = 'w-full sm:w-auto flex items-center gap-2';
    this.refs.sourceInputShell.className = 'w-full sm:w-auto flex items-center';
    this.refs.youtubeInput.classList.add('hidden');
    this.refs.youtubeInput.disabled = true;
    this.refs.startKaraokeBtn.classList.add('hidden');
    this.refs.startKaraokeBtn.disabled = true;
    this.refs.uploadMp3Btn.className =
      'w-full sm:w-auto shrink-0 px-4 py-1.5 rounded-xl bg-gradient-to-r from-violet-600 to-indigo-600 hover:from-violet-500 hover:to-indigo-500 text-xs sm:text-sm font-semibold text-white shadow-md shadow-violet-600/25 inline-flex items-center justify-center gap-2 transition cursor-pointer';
    const uploadIcon = this.refs.uploadMp3Btn.querySelector('svg');
    if (uploadIcon) {
      uploadIcon.setAttribute('class', 'w-4 h-4 shrink-0 text-white/95');
    }
    this.refs.trackArtistEl.textContent = 'Upload an MP3 above or open Saved';
  }

  public async destroy(): Promise<void> {
    cancelAnimationFrame(this.rafId);
    this.melodyReextractSeq += 1;
    document.removeEventListener('click', this.handleDocumentClick);
    document.removeEventListener('keydown', this.handleDocumentKeyDown);
    document.removeEventListener('visibilitychange', this.handleVisibilityChange);
    this.clearYtFallbackTimer();
    this.cancelAiPrecisionSync(false);
    this.cancelGenerateLyrics(false);
    this.tutorialTour.destroy();
    this.micSession.stop();
    this.ytPlayer.destroy();
    this.pitchCanvas.destroy();
    disposeSwiftF0Worker();
    await this.captureFlow.dispose();
    await this.playback.destroy();
  }

  private async bootstrap(): Promise<void> {
    this.refs.advancedModelUrlInput.value = this.modals.getOnnxModelUrl();
    this.refs.melodyClaritySlider.value = this.melodyClarityMin.toFixed(2);
    this.refs.melodyClarityValueEl.textContent = this.melodyClarityMin.toFixed(2);
    this.captureFlow.setMelodyClarityMin(this.melodyClarityMin);
    this.captureFlow.setPitchBackend(this.pitchBackend);
    this.captureFlow.setAiPrecisionSyncEnabled(this.aiPrecisionSyncEnabled);
    this.syncPitchBackendUi();
    this.syncAiPrecisionSettingsUi();
    this.syncGenerateLyricsModalState();
    void isCtcModelCached()
      .then((cached) => {
        this.aiSyncModelCached = cached;
        this.syncAiPrecisionSettingsUi();
      })
      .catch(() => undefined);
    void isWhisperModelCached()
      .then((cached) => {
        this.whisperModelCached = cached;
        this.syncGenerateLyricsModalState();
      })
      .catch(() => undefined);
    if (!isTutorialSeen()) {
      requestAnimationFrame(() => this.tutorialTour.start(0));
    }
    // Skip eager 67 MB ONNX + WASM heap preload on mobile/iOS so MP3 decode starts with ~0 MB
    // model RAM (avoids WebKit Jetsam OOM on file pick). Desktop Chrome keeps eager preload!
    if (!isMobileDevice()) {
      void this.captureFlow.preloadModel(this.resolveActiveModelUrl(), this.advancedSeparation);
    }
    await this.refreshCacheUi(false);
  }

  /** Return the active 16 kHz mono separated vocal stem (from loaded OPFS/capture buffers or live capture). */
  public getActiveVocalMono16k(): { readonly samples: Float32Array; readonly sampleRate: number } | null {
    return this.activeVocalMono16k ?? this.captureFlow.getCapturedVocalMono16k();
  }

  private resolveActiveModelUrl(): string | undefined {
    if (!this.advancedSeparation) {
      return undefined;
    }
    const advancedUrl = this.refs.advancedModelUrlInput.value.trim();
    return advancedUrl || this.modals.getOnnxModelUrl() || undefined;
  }

  private async startFinalizedSingleTabKaraoke(result: FinalizedSingleTabKaraoke): Promise<void> {
    const sourceBadge = result.modelId === 'roformer-webgpu' ? 'Saved · Advanced' : 'Saved';

    if (result.autoSyncedPlainLyrics) {
      this.pendingPlainLyrics = null;
    }
    this.offerSmartFallbackGenerate = Boolean(result.offerSmartFallbackGenerate);
    this.smartFallbackDismissed = false;

    // Mount stitched stems + synced lyrics paused cleanly at 0:00 (never auto-play!)
    this.mountLoadedBuffers(
      result.metadata,
      result.buffers,
      result.lyrics,
      result.bars,
      sourceBadge,
      result.modelId,
      true,
      false,
    );

    if (result.generatedLyricsLrc) {
      this.whisperModelCached = true;
      this.activeLyricsPlain = result.generatedLyricsLrc;
      this.modals.setLyricsTextareaValue(result.generatedLyricsLrc);
    }
    this.syncGenerateLyricsModalState();
    this.syncAmbiguousLyricsPrompt();

    if (result.metadata.youtubeVideoId) {
      // Mute, pause, and rewind the embedded YouTube backdrop cleanly to 0:00 ready for Play
      this.ytPlayer.mute();
      this.ytPlayer.pause();
      this.ytPlayer.seekTo(0);
    } else {
      this.refs.ytBackdropLayer.style.opacity = '0';
      this.handleYouTubeStatusChange('ambient-fallback');
    }
    this.hasStartedPlayback = false;
    this.hasLoadedTrack = true;
    this.wasPlayingLastFrame = false;
    updatePlayPauseButton(this.refs, 'ready');
    this.lyricsOverlay.update(0);
    this.refreshLiveStatusPill();

    if (result.savedEntry) {
      void this.refreshCacheUi(false);
    }

    if (result.generatedLyricsLrc) {
      showStageToast(
        this.refs.toastContainer,
        'Generated timed lyrics from the isolated vocals! Press Play whenever you\'re ready to sing.',
        'success',
      );
      return;
    }

    if (result.autoSyncedPlainLyrics) {
      showStageToast(
        this.refs.toastContainer,
        'Auto-synced pasted lyrics to the vocals. Song ready — press Play whenever you\'re ready to sing!',
        'success',
      );
      return;
    }

    showStageToast(
      this.refs.toastContainer,
      'Song ready — press Play whenever you\'re ready to sing!',
      'success',
    );
  }

  private mountLoadedBuffers(
    metadata: SongMetadata,
    buffers: TrackAudioBuffers,
    lyrics: LyricsTrack | null,
    bars: readonly NoteBar[],
    sourceLabel: string,
    modelId: SeparationModelId = 'mdx-voc-ft-webgpu',
    resetLyrics = true,
    remountYouTube = true,
  ): void {
    const duration = this.playback.loadFromBuffers(buffers);
    this.activeDurationSec = duration;
    this.activeSongMetadata = { ...metadata, durationSec: duration };
    this.activeTrackBuffers = buffers;
    this.activeModelId = modelId;
    this.hasStartedPlayback = false;
    this.hasLoadedTrack = true;
    this.wasPlayingLastFrame = false;
    this.isLoadingTrack = false;
    this.lyricsOverlay.setHasActiveSong(true);
    this.refs.scrubSlider.max = duration.toFixed(2);
    this.refs.scrubSlider.value = '0';
    this.refs.currentTimeEl.textContent = '0:00';
    this.refs.durationEl.textContent = formatTime(duration);
    updatePlayPauseButton(this.refs, 'ready');

    // Cache 16 kHz mono vocal stem for instant plain-lyrics auto-sync
    const left = buffers.vocals.getChannelData(0);
    const right = buffers.vocals.numberOfChannels > 1 ? buffers.vocals.getChannelData(1) : left;
    this.activeVocalMono16k = {
      samples: downsampleStereoTo16kMono(left, right, buffers.vocals.sampleRate),
      sampleRate: 16000,
    };

    this.refs.trackTitleEl.textContent = metadata.title;
    this.refs.trackArtistEl.textContent = metadata.artist;
    this.refs.trackSourceBadge.textContent = sourceLabel;
    this.refs.trackSourceBadge.classList.remove('hidden');
    this.activeTrackIsFastMode = modelId === 'dsp-midside';
    this.setAmbientThumbnail(metadata.thumbnailUrl);

    // Gently prompt user to enable mic once a song is ready (never fire surprise getUserMedia!)
    setMicReadyPromptVisible(this.refs, !this.micSession.isActive() && !this.simSinger.isEnabled());

    let effectiveLyrics = lyrics;
    let lyricsUpdated = false;
    if (this.pendingPlainLyrics && (!effectiveLyrics || !effectiveLyrics.isSynced)) {
      effectiveLyrics = autoSyncPlainLyricsToVocals(
        this.pendingPlainLyrics,
        this.activeVocalMono16k.samples,
        this.activeVocalMono16k.sampleRate,
        duration,
      );
      lyricsUpdated = true;
      this.pendingPlainLyrics = null;
      this.captureFlow.setPendingPlainLyrics(null);
      showStageToast(
        this.refs.toastContainer,
        'Auto-synced pasted lyrics to the vocals. Fine-tune anytime in Settings → Lyric Timing.',
        'success',
      );
    }

    if (effectiveLyrics) {
      const repaired = repairOvershiftedLyricsTrack(effectiveLyrics, duration);
      if (repaired !== effectiveLyrics) {
        effectiveLyrics = repaired;
        lyricsUpdated = true;
      }
      if (
        effectiveLyrics.isSynced &&
        effectiveLyrics.lines.length > 0 &&
        this.activeVocalMono16k.samples.length > 0
      ) {
        const trimmed = trimTrailingWordTailsToVocalActivity(
          effectiveLyrics,
          this.activeVocalMono16k.samples,
        );
        if (trimmed !== effectiveLyrics) {
          effectiveLyrics = trimmed;
          lyricsUpdated = true;
        }
      }
    }

    if (resetLyrics) {
      if (effectiveLyrics) {
        this.applyLyricsTrack(effectiveLyrics, trackShouldAutoRomanize(effectiveLyrics, metadata.language));
      } else {
        this.romajiEnrichmentSeq += 1;
        this.activeLyricsTrack = null;
        this.lyricsOverlay.setTrack(null, 0);
        this.updateLyricsPresenceUi(false);
      }
    } else {
      this.updateLyricsPresenceUi(this.hasLoadedLyrics);
    }

    let rawBars = bars;
    if (
      this.activeTrackIsFastMode &&
      effectiveLyrics?.isSynced &&
      effectiveLyrics.lines.length > 0 &&
      (lyricsUpdated || bars.length === 0)
    ) {
      rawBars = extractMelodyFromVocalStem(this.activeVocalMono16k.samples, 16000, 0, {
        includeRapBars: false,
        clarityMin: this.melodyClarityMin,
      }).bars;
    }

    this.scoring.reset();
    this.simSinger.resetClock();
    this.setNoteBars(rawBars, true);
    updateScoreHud(this.refs, this.scoring.getState());
    this.applyPitchCue(null);

    if (lyricsUpdated && effectiveLyrics) {
      void this.persistActiveTrackLyrics(effectiveLyrics);
    }

    if (duration > 0) {
      this.evaluateActiveLyricsForVideoDuration(duration);
    }

    if (remountYouTube) {
      if (metadata.youtubeVideoId) {
        void this.mountYouTubeBackdrop(metadata.youtubeVideoId, 0, false, true);
      } else {
        this.clearYtFallbackTimer();
        this.ytPlayer.destroy();
        this.refs.ytBackdropLayer.style.opacity = '0';
        this.handleYouTubeStatusChange('ambient-fallback');
      }
    }
    this.refreshLiveStatusPill();
  }

  private openLyricsPickerModal(): void {
    this.setSettingsOpen(false);
    this.syncGenerateLyricsModalState();
    void isWhisperModelCached()
      .then((cached) => {
        this.whisperModelCached = cached;
        this.syncGenerateLyricsModalState();
      })
      .catch(() => undefined);
    this.modals.openLyricsModal(
      this.activeLyricsPlain,
      this.activeLyricCandidates,
      this.activeLyricsTrack?.lrclibId,
    );

    const meta = this.activeSongMetadata;
    if (this.activeLyricCandidates.length === 0 && meta) {
      const targetSongId = meta.id;
      const knownDur = this.activeDurationSec > 0 ? this.activeDurationSec : undefined;
      void lookupLyrics({
        title: meta.title,
        artist: meta.artist,
        ...(meta.rawTitle ? { youtubeTitle: meta.rawTitle } : {}),
        ...(meta.channelName ? { youtubeChannel: meta.channelName } : {}),
        ...(meta.youtubeVideoId ? { youtubeVideoId: meta.youtubeVideoId } : {}),
        ...(knownDur ? { durationSec: knownDur } : {}),
      })
        .then((res) => {
          if (this.activeSongMetadata?.id !== targetSongId || res.candidates.length === 0) {
            return;
          }
          this.activeLyricCandidates = res.candidates;
          if (this.modals.isLyricsModalOpen()) {
            this.modals.openLyricsModal(
              this.activeLyricsPlain,
              this.activeLyricCandidates,
              this.activeLyricsTrack?.lrclibId,
            );
          }
        })
        .catch(() => {
          // Non-fatal: manual paste remains immediately available.
        });
    }
  }

  private applyMetadataAndLyrics(
    metadata: SongMetadata,
    lyrics: LyricsTrack,
    note?: string,
    confidence: LyricMatchConfidence = 'high',
    candidates: readonly LyricMatchCandidate[] = [],
  ): void {
    this.activeVocalEntrySec = 0;
    this.activeLyricCandidates = candidates;
    this.activeLyricConfidence = confidence;
    this.activeLyricDurationSec = resolveCandidateDurationForTrack(lyrics, candidates);
    this.activeLyricDurationMismatchReason = null;
    this.lyricsOverlay.setHasActiveSong(true);
    this.refs.trackTitleEl.textContent = metadata.title;
    this.refs.trackArtistEl.textContent = metadata.artist;
    const trimmedNote = note?.trim() ?? '';
    this.refs.trackMetaNote.textContent = trimmedNote;
    this.refs.trackMetaNote.classList.toggle('hidden', trimmedNote.length === 0);
    this.refs.jumpVocalsBtn.classList.add('hidden');
    this.refs.vocalEntryMarker.classList.add('hidden');
    this.setAmbientThumbnail(metadata.thumbnailUrl);
    if (!this.pendingPlainLyrics) {
      this.applyLyricsTrack(lyrics, trackShouldAutoRomanize(lyrics, metadata.language));
    }
    const knownDur =
      this.knownVideoDurationSec > 0
        ? this.knownVideoDurationSec
        : this.activeDurationSec > 0
          ? this.activeDurationSec
          : this.ytPlayer.getDurationSec();
    if (knownDur > 0) {
      this.evaluateActiveLyricsForVideoDuration(knownDur);
    } else {
      this.syncAmbiguousLyricsPrompt();
    }
  }

  private applyLyricsTrack(track: LyricsTrack, autoRomanize: boolean): void {
    const savedOffset = loadSavedSongLyricOffsetMs(this.activeSongMetadata?.id);
    this.lyricUserOffsetMs = savedOffset;
    this.syncLyricOffsetUi();
    this.activeLyricsTrack = track;
    this.activeLyricsPlain = track.plainLyrics;
    this.lyricsOverlay.setShowRomanization(autoRomanize);
    setTogglePillState(this.refs.romanizationBtn, autoRomanize, 'sky');
    this.lyricsOverlay.setTrack(track, savedOffset);
    this.updateLyricsPresenceUi(track.lines.length > 0 || track.plainLyrics.trim().length > 0);
    this.applyEffectiveNoteBars(false);
    this.maybeEnrichJapaneseRomaji(track);
  }

  private applySelectedCandidate(candidate: LyricMatchCandidate): void {
    this.lyricsConfirmedByUser = true;
    this.activeLyricConfidence = 'high';
    this.activeLyricDurationSec = candidate.durationSec;
    this.activeLyricDurationMismatchReason = null;
    setLyricsConfirmPromptVisible(this.refs, false);
    this.lyricUserOffsetMs = 0;
    saveSongLyricOffsetMs(this.activeSongMetadata?.id, 0);
    this.syncLyricOffsetUi();

    let chosenTrack = candidate.track;
    if (!chosenTrack.isSynced && chosenTrack.plainLyrics.trim()) {
      const vocal = this.getActiveVocalMono16k();
      if (vocal && vocal.samples.length > 0) {
        const durationSec =
          this.activeDurationSec > 0 ? this.activeDurationSec : vocal.samples.length / vocal.sampleRate;
        const autoSynced = autoSyncPlainLyricsToVocals(
          chosenTrack.plainLyrics,
          vocal.samples,
          vocal.sampleRate,
          durationSec,
        );
        chosenTrack = { ...autoSynced, lrclibId: candidate.id };
      } else {
        this.pendingPlainLyrics = chosenTrack.plainLyrics.trim();
        this.captureFlow.setPendingPlainLyrics(this.pendingPlainLyrics);
      }
    } else {
      const vocal = this.getActiveVocalMono16k();
      if (chosenTrack.isSynced && chosenTrack.lines.length > 0 && vocal && vocal.samples.length > 0) {
        let shouldTrimTails = true;
        if (!this.activeTrackIsFastMode) {
          const durationSec =
            this.activeDurationSec > 0 ? this.activeDurationSec : vocal.samples.length / vocal.sampleRate;
          const drift = detectLyricsDrift(vocal.samples, chosenTrack.lines);
          const firstVocalOnsetSec = findFirstVocalOnsetSec(vocal.samples);
          if (
            shouldApplyAutoDriftShift({
              drift,
              lines: chosenTrack.lines,
              audioDurationSec: durationSec,
              firstVocalOnsetSec,
            })
          ) {
            chosenTrack = applyOffsetToTrack(chosenTrack, Math.round(drift.estimatedOffsetMs));
          } else if (drift.correlationAtZero < 0.35) {
            shouldTrimTails = false;
          }
        }
        if (shouldTrimTails) {
          chosenTrack = trimTrailingWordTailsToVocalActivity(chosenTrack, vocal.samples);
        }
      }
      this.pendingPlainLyrics = null;
      this.captureFlow.setPendingPlainLyrics(null);
      this.captureFlow.setManualLyricsOverride(chosenTrack);
    }

    const shouldRomanize = trackShouldAutoRomanize(chosenTrack, this.activeSongMetadata?.language);
    if (shouldRomanize) {
      this.lyricsOverlay.setShowRomanization(true);
      setTogglePillState(this.refs.romanizationBtn, true, 'sky');
    }

    this.activeLyricsTrack = chosenTrack;
    this.activeLyricsPlain = chosenTrack.plainLyrics;
    this.lyricsOverlay.setTrack(chosenTrack, 0);
    this.updateLyricsPresenceUi(chosenTrack.lines.length > 0 || chosenTrack.plainLyrics.trim().length > 0);
    this.refreshFastModeBarsForLyrics(chosenTrack);
    this.applyEffectiveNoteBars(false);
    void this.persistActiveTrackLyrics(chosenTrack);
    this.maybeEnrichJapaneseRomaji(chosenTrack);
    showStageToast(this.refs.toastContainer, 'Lyrics updated!', 'success');
  }

  private applyManualLyrics(track: LyricsTrack): void {
    this.lyricsConfirmedByUser = true;
    this.activeLyricConfidence = 'high';
    this.activeLyricDurationSec = undefined;
    this.activeLyricDurationMismatchReason = null;
    setLyricsConfirmPromptVisible(this.refs, false);
    this.lyricUserOffsetMs = 0;
    saveSongLyricOffsetMs(this.activeSongMetadata?.id, 0);
    this.syncLyricOffsetUi();

    const shouldRomanize = trackShouldAutoRomanize(track, this.activeSongMetadata?.language);
    if (shouldRomanize) {
      this.lyricsOverlay.setShowRomanization(true);
      setTogglePillState(this.refs.romanizationBtn, true, 'sky');
    }

    if (!track.isSynced && track.plainLyrics.trim()) {
      const vocal = this.getActiveVocalMono16k();
      if (vocal && vocal.samples.length > 0) {
        const durationSec =
          this.activeDurationSec > 0 ? this.activeDurationSec : vocal.samples.length / vocal.sampleRate;
        const autoSynced = autoSyncPlainLyricsToVocals(
          track.plainLyrics,
          vocal.samples,
          vocal.sampleRate,
          durationSec,
        );
        this.pendingPlainLyrics = null;
        this.captureFlow.setPendingPlainLyrics(null);
        this.captureFlow.setManualLyricsOverride(autoSynced);
        this.activeLyricsTrack = autoSynced;
        this.activeLyricsPlain = autoSynced.plainLyrics;
        this.lyricsOverlay.setTrack(autoSynced, 0);
        this.updateLyricsPresenceUi(autoSynced.lines.length > 0 || autoSynced.plainLyrics.trim().length > 0);
        this.refreshFastModeBarsForLyrics(autoSynced);
        this.applyEffectiveNoteBars(false);
        void this.persistActiveTrackLyrics(autoSynced);
        this.maybeEnrichJapaneseRomaji(autoSynced);
        if (this.aiPrecisionSyncEnabled) {
          void this.startAiPrecisionSync(track.plainLyrics);
          return;
        }
        showStageToast(
          this.refs.toastContainer,
          'Auto-synced pasted lyrics to the vocals. Fine-tune anytime in Settings → Lyric Timing.',
          'success',
        );
        return;
      }

      // No separated vocal stem yet (user pasted plain lyrics before recording)
      this.pendingPlainLyrics = track.plainLyrics.trim();
      this.captureFlow.setPendingPlainLyrics(this.pendingPlainLyrics);
      this.activeLyricsTrack = track;
      this.activeLyricsPlain = track.plainLyrics;
      this.lyricsOverlay.setTrack(track, 0);
      this.updateLyricsPresenceUi(true);
      this.maybeEnrichJapaneseRomaji(track);
      showStageToast(
        this.refs.toastContainer,
        'Plain lyrics saved — will auto-sync to vocals as soon as capture finishes.',
        'info',
      );
      return;
    }

    const vocalForTrim = this.getActiveVocalMono16k();
    const effectiveTrack =
      track.isSynced && track.lines.length > 0 && vocalForTrim && vocalForTrim.samples.length > 0
        ? trimTrailingWordTailsToVocalActivity(track, vocalForTrim.samples)
        : track;

    this.pendingPlainLyrics = null;
    this.captureFlow.setPendingPlainLyrics(null);
    this.captureFlow.setManualLyricsOverride(effectiveTrack);
    this.activeLyricsTrack = effectiveTrack;
    this.activeLyricsPlain = effectiveTrack.plainLyrics;
    this.lyricsOverlay.setTrack(effectiveTrack, 0);
    this.updateLyricsPresenceUi(
      effectiveTrack.lines.length > 0 || effectiveTrack.plainLyrics.trim().length > 0,
    );
    this.refreshFastModeBarsForLyrics(effectiveTrack);
    this.applyEffectiveNoteBars(false);
    void this.persistActiveTrackLyrics(effectiveTrack);
    this.maybeEnrichJapaneseRomaji(effectiveTrack);
    showStageToast(
      this.refs.toastContainer,
      `Applied ${effectiveTrack.lines.length} synced lyric lines.`,
      'success',
    );
  }

  /** Re-rank candidates & flag > 5 s duration mismatches once real video duration is known. */
  private evaluateActiveLyricsForVideoDuration(videoDurationSec: number): void {
    if (!Number.isFinite(videoDurationSec) || videoDurationSec <= 0) return;
    this.knownVideoDurationSec = videoDurationSec;

    if (!this.activeLyricsTrack) return;

    if (!this.lyricsConfirmedByUser && this.activeLyricCandidates.length > 1) {
      const reranked = rerankCandidatesForVideoDuration(this.activeLyricCandidates, videoDurationSec);
      this.activeLyricCandidates = reranked;
      const best = reranked[0];
      if (best && best.id !== this.activeLyricsTrack.lrclibId) {
        const currentDelta =
          this.activeLyricDurationSec !== undefined && this.activeLyricDurationSec > 0
            ? Math.abs(videoDurationSec - this.activeLyricDurationSec)
            : Infinity;
        const bestDelta =
          best.durationSec !== undefined && best.durationSec > 0
            ? Math.abs(videoDurationSec - best.durationSec)
            : Infinity;
        if (currentDelta - bestDelta >= LYRIC_DURATION_MISMATCH_THRESHOLD_SEC) {
          this.activeLyricsTrack = best.track;
          this.activeLyricDurationSec = best.durationSec;
          this.activeLyricsPlain = best.track.plainLyrics;
          const shouldRomanize = trackShouldAutoRomanize(best.track, this.activeSongMetadata?.language);
          if (shouldRomanize) {
            this.lyricsOverlay.setShowRomanization(true);
            setTogglePillState(this.refs.romanizationBtn, true, 'sky');
          }
          this.lyricsOverlay.setTrack(best.track, this.lyricUserOffsetMs);
          this.lyricsOverlay.update(this.playback.getCurrentTime());
          this.updateLyricsPresenceUi(best.track.lines.length > 0 || best.track.plainLyrics.trim().length > 0);
          this.applyEffectiveNoteBars(false);
          if (this.captureSnapshot.active) {
            this.captureFlow.setManualLyricsOverride(best.track);
          }
          this.maybeEnrichJapaneseRomaji(best.track);
        }
      }
    }

    const check = checkLyricsDurationMatch(
      this.activeLyricsTrack,
      this.activeLyricDurationSec,
      videoDurationSec,
      LYRIC_DURATION_MISMATCH_THRESHOLD_SEC,
    );
    if (check.isMismatch && !this.lyricsConfirmedByUser) {
      this.activeLyricDurationMismatchReason = check.reason;
    } else if (!check.isMismatch) {
      this.activeLyricDurationMismatchReason = null;
    }
    this.syncAmbiguousLyricsPrompt();
  }

  /** Asynchronously enrich Kanji Romaji via lazy `@patdx/kuromoji` without blocking playback. */
  private maybeEnrichJapaneseRomaji(track: LyricsTrack): void {
    const seq = ++this.romajiEnrichmentSeq;
    if (!trackNeedsJapaneseKanjiRomaji(track)) {
      return;
    }
    void enrichLyricsTrackWithJapaneseRomaji(track)
      .then((enriched) => {
        if (seq !== this.romajiEnrichmentSeq) return;
        this.activeLyricsTrack = enriched;
        this.activeLyricsPlain = enriched.plainLyrics;
        if (this.captureSnapshot.active) {
          this.captureFlow.setManualLyricsOverride(enriched);
        }
        this.lyricsOverlay.setTrack(enriched, this.lyricUserOffsetMs);
        this.lyricsOverlay.update(this.playback.getCurrentTime());
        void this.persistActiveTrackLyrics(enriched);
      })
      .catch(() => {
        // Non-fatal: Tier-1 synchronous Kana Romaji remains active if CDN is unreachable.
      });
  }

  private syncAiPrecisionSettingsUi(): void {
    const enabled = this.aiPrecisionSyncEnabled;
    setTogglePillState(this.refs.aiPrecisionSyncBtn, enabled, 'amber');
    this.refs.aiPrecisionSyncBtn.textContent = enabled ? 'On' : 'Off';

    this.refs.aiPrecisionSyncWarning.textContent = this.aiSyncModelCached
      ? 'Saved locally. Uses extra RAM & time to align pasted lyrics word-by-word to the vocals.'
      : 'One-time ~303 MB download. Uses extra RAM & time to align pasted lyrics word-by-word to the vocals.';
    this.refs.aiPrecisionSyncWarning.className = enabled
      ? 'px-2.5 py-1.5 rounded-lg border border-amber-400/60 bg-amber-500/20 text-xs font-medium text-amber-100 leading-snug transition-colors'
      : 'px-2.5 py-1.5 rounded-lg border border-amber-400/25 bg-amber-500/10 text-xs text-amber-200/90 leading-snug transition-colors';

    this.refs.aiSyncCurrentBtn.classList.toggle('hidden', !enabled);
    const hasVocalAudio = Boolean(this.getActiveVocalMono16k()?.samples.length);
    const hasLyrics = this.getActiveLyricsTextForAiSync().length > 0;
    const canResync = enabled && hasVocalAudio && hasLyrics && this.aiSyncAbort === null;
    this.refs.aiSyncCurrentBtn.disabled = !canResync;
    this.refs.aiSyncCurrentBtn.setAttribute('aria-disabled', canResync ? 'false' : 'true');
  }

  private getActiveLyricsTextForAiSync(): string {
    const plain = this.activeLyricsPlain.trim();
    if (plain) return plain;
    if (this.activeLyricsTrack && this.activeLyricsTrack.lines.length > 0) {
      return this.activeLyricsTrack.lines.map((l) => l.text).join('\n').trim();
    }
    return '';
  }

  /** Run opt-in word-by-word AI lyric alignment against the active song's separated vocals. */
  private async startAiPrecisionSync(rawText: string): Promise<void> {
    const trimmed = rawText.trim();
    if (!trimmed) return;

    const vocal = this.getActiveVocalMono16k();
    if (!vocal || vocal.samples.length === 0) {
      showStageToast(this.refs.toastContainer, 'Load a song first to align lyrics to its vocals.', 'warning');
      return;
    }

    this.cancelAiPrecisionSync(false);
    const seq = ++this.aiSyncSeq;
    const targetSongId = this.activeSongMetadata?.id ?? null;
    const abort = new AbortController();
    this.aiSyncAbort = abort;
    this.aiSyncStatusText = 'Syncing lyrics…';
    this.syncAiPrecisionSettingsUi();
    updateCaptureHud(
      this.refs,
      buildStep5AiSyncSnapshot('Preparing lyric sync…', 8, true, this.activeDurationSec),
    );
    this.refreshLiveStatusPill();

    const durationSec =
      this.activeDurationSec > 0 ? this.activeDurationSec : vocal.samples.length / vocal.sampleRate;
    const mobileDevice = isMobileDevice();
    let localWakeRelease: (() => void) | null = null;

    try {
      const wake = await acquireScreenWakeLock();
      if (seq !== this.aiSyncSeq || abort.signal.aborted) {
        wake();
        return;
      }
      localWakeRelease = wake;
      this.releaseAiSyncWakeLock = wake;

      // Reclaim vocal separator memory on mobile/iOS before spawning the 303 MB aligner worker.
      if (mobileDevice) {
        await this.captureFlow.unloadSeparatorIfLoaded();
        if (seq !== this.aiSyncSeq || abort.signal.aborted) return;
      }

      const aligned = await alignLyricsTrackWithCtcModel({
        plainOrRawText: trimmed,
        vocalMono16k: vocal.samples,
        sampleRate: vocal.sampleRate,
        durationSec,
        chunkSec: mobileDevice ? 12.0 : 28.0,
        signal: abort.signal,
        onProgress: (p) => {
          if (seq !== this.aiSyncSeq || abort.signal.aborted) return;
          const ui = formatAiSyncProgress(p);
          this.aiSyncStatusText = ui.pillLabel;
          updateCaptureHud(
            this.refs,
            buildStep5AiSyncSnapshot(ui.message, ui.percent, ui.indeterminate, durationSec),
          );
          this.refreshLiveStatusPill();
        },
      });

      if (seq !== this.aiSyncSeq || abort.signal.aborted) return;
      if (targetSongId !== null && this.activeSongMetadata?.id !== targetSongId) return;

      this.aiSyncAbort = null;
      this.aiSyncStatusText = null;
      this.aiSyncModelCached = true;
      updateCaptureHud(this.refs, this.captureSnapshot);

      this.lyricsConfirmedByUser = true;
      this.activeLyricConfidence = 'high';
      this.activeLyricDurationSec = undefined;
      this.activeLyricDurationMismatchReason = null;
      setLyricsConfirmPromptVisible(this.refs, false);
      this.lyricUserOffsetMs = 0;
      saveSongLyricOffsetMs(this.activeSongMetadata?.id, 0);
      this.syncLyricOffsetUi();

      const shouldRomanize = trackShouldAutoRomanize(aligned, this.activeSongMetadata?.language);
      if (shouldRomanize) {
        this.lyricsOverlay.setShowRomanization(true);
        setTogglePillState(this.refs.romanizationBtn, true, 'sky');
      }

      this.pendingPlainLyrics = null;
      this.captureFlow.setPendingPlainLyrics(null);
      this.captureFlow.setManualLyricsOverride(aligned);
      this.activeLyricsTrack = aligned;
      this.activeLyricsPlain = aligned.plainLyrics;
      this.lyricsOverlay.setTrack(aligned, 0);
      this.lyricsOverlay.update(this.playback.getCurrentTime());
      this.updateLyricsPresenceUi(aligned.lines.length > 0 || aligned.plainLyrics.trim().length > 0);
      this.refreshFastModeBarsForLyrics(aligned);
      this.applyEffectiveNoteBars(false);
      void this.persistActiveTrackLyrics(aligned);
      this.maybeEnrichJapaneseRomaji(aligned);
      this.syncAiPrecisionSettingsUi();
      this.refreshLiveStatusPill();
      showStageToast(this.refs.toastContainer, 'Word-by-word lyrics synced and saved!', 'success');
    } catch (err) {
      if (seq !== this.aiSyncSeq) return;
      const isAbort =
        abort.signal.aborted ||
        (err instanceof DOMException && err.name === 'AbortError') ||
        (err instanceof Error && err.name === 'AbortError');
      this.aiSyncAbort = null;
      this.aiSyncStatusText = null;
      this.syncAiPrecisionSettingsUi();
      updateCaptureHud(this.refs, this.captureSnapshot);
      this.refreshLiveStatusPill();
      if (!isAbort) {
        const msg =
          err instanceof Error && err.message.trim()
            ? err.message
            : 'Could not sync lyrics right now. Your existing lyrics are untouched.';
        showStageToast(this.refs.toastContainer, msg, 'error');
      }
    } finally {
      if (localWakeRelease) {
        if (this.releaseAiSyncWakeLock === localWakeRelease) {
          this.releaseAiSyncWakeLock = null;
        }
        localWakeRelease();
        localWakeRelease = null;
      }
    }
  }

  private cancelAiPrecisionSync(showToast: boolean): void {
    const hadActive = this.aiSyncAbort !== null || this.aiSyncStatusText !== null;
    this.aiSyncSeq += 1;
    if (this.releaseAiSyncWakeLock) {
      const release = this.releaseAiSyncWakeLock;
      this.releaseAiSyncWakeLock = null;
      release();
    }
    if (this.aiSyncAbort) {
      this.aiSyncAbort.abort();
      this.aiSyncAbort = null;
    }
    this.aiSyncStatusText = null;
    this.syncAiPrecisionSettingsUi();
    if (!this.tutorialPreviewingCaptureHud) {
      updateCaptureHud(this.refs, this.captureSnapshot);
    }
    if (hadActive) {
      this.refreshLiveStatusPill();
      if (showToast) {
        showStageToast(this.refs.toastContainer, 'Lyric sync canceled.', 'info');
      }
    }
  }

  private syncGenerateLyricsModalState(): void {
    const hasVocalAudio = Boolean(this.getActiveVocalMono16k()?.samples.length);
    this.modals.setGenerateLyricsState({
      hasVocalAudio,
      busy: this.lyricGenAbort !== null || this.aiSyncAbort !== null,
      modelCached: this.whisperModelCached,
    });
  }

  /** Run on-demand in-browser lyric generation from the active song's isolated vocals. */
  private async startGenerateLyricsFromAudio(): Promise<void> {
    const vocal = this.getActiveVocalMono16k();
    if (!vocal || vocal.samples.length === 0) {
      showStageToast(
        this.refs.toastContainer,
        'Load a song first to generate lyrics from its isolated vocals.',
        'warning',
      );
      return;
    }

    this.cancelAiPrecisionSync(false);
    this.cancelGenerateLyrics(false);
    const seq = ++this.lyricGenSeq;
    const targetSongId = this.activeSongMetadata?.id ?? null;
    const abort = new AbortController();
    this.lyricGenAbort = abort;
    this.offerSmartFallbackGenerate = false;
    setLyricsConfirmPromptVisible(this.refs, false);
    this.syncGenerateLyricsModalState();
    this.syncAiPrecisionSettingsUi();

    const durationSec =
      this.activeDurationSec > 0 ? this.activeDurationSec : vocal.samples.length / vocal.sampleRate;
    const initialProgress: LyricGenerationProgress = this.whisperModelCached
      ? {
          phase: 'transcribing',
          percent: 4,
          indeterminate: true,
          message: 'Generating lyrics from isolated vocals…',
        }
      : {
          phase: 'downloading',
          percent: 2,
          indeterminate: true,
          message: 'Downloading lyric model…',
        };
    this.lyricGenStatusText = this.whisperModelCached
      ? 'Generating Lyrics…'
      : 'Downloading Lyric Model…';
    updateCaptureHud(this.refs, buildLyricGenHudSnapshot(initialProgress, durationSec));
    this.refreshLiveStatusPill();

    const mobileDevice = isMobileDevice();
    let localWakeRelease: (() => void) | null = null;
    try {
      const wake = await acquireScreenWakeLock();
      if (seq !== this.lyricGenSeq || abort.signal.aborted) {
        wake();
        return;
      }
      localWakeRelease = wake;
      this.releaseLyricGenWakeLock = wake;

      if (mobileDevice) {
        await this.captureFlow.unloadSeparatorIfLoaded();
        if (seq !== this.lyricGenSeq || abort.signal.aborted) return;
      }

      const generated = await generateLyricsFromVocals({
        vocalMono16k: vocal.samples,
        sampleRate: vocal.sampleRate,
        durationSec,
        signal: abort.signal,
        onProgress: (p) => {
          if (seq !== this.lyricGenSeq || abort.signal.aborted) return;
          const pct = Math.max(0, Math.min(100, Math.round(p.percent)));
          if (p.phase === 'downloading') {
            this.lyricGenStatusText =
              !p.indeterminate && pct > 0
                ? `Downloading Lyric Model (${pct}%)…`
                : 'Downloading Lyric Model…';
          } else if (p.phase === 'compiling') {
            this.lyricGenStatusText = 'Preparing Lyric Model…';
          } else {
            this.lyricGenStatusText =
              !p.indeterminate && pct > 0 ? `Generating Lyrics (${pct}%)…` : 'Generating Lyrics…';
          }
          updateCaptureHud(this.refs, buildLyricGenHudSnapshot(p, durationSec));
          this.refreshLiveStatusPill();
        },
      });

      if (seq !== this.lyricGenSeq || abort.signal.aborted) return;
      if (targetSongId !== null && this.activeSongMetadata?.id !== targetSongId) return;

      this.whisperModelCached = true;
      let finalTrack = generated.track;
      let finalLrc = generated.lrcText;

      // Optional word-level CTC refinement when AI Precision Sync is enabled
      if (
        this.aiPrecisionSyncEnabled &&
        finalTrack.lines.length > 0 &&
        finalTrack.plainLyrics.trim().length > 0
      ) {
        try {
          const refined = await alignLyricsTrackWithCtcModel({
            plainOrRawText: finalTrack.plainLyrics,
            vocalMono16k: vocal.samples,
            sampleRate: vocal.sampleRate,
            durationSec,
            chunkSec: mobileDevice ? 12.0 : 28.0,
            signal: abort.signal,
            onProgress: (p) => {
              if (seq !== this.lyricGenSeq || abort.signal.aborted) return;
              const ui = formatAiSyncProgress(p);
              this.lyricGenStatusText = ui.pillLabel;
              updateCaptureHud(
                this.refs,
                buildStep5AiSyncSnapshot(ui.message, ui.percent, ui.indeterminate, durationSec),
              );
              this.refreshLiveStatusPill();
            },
          });
          if (seq !== this.lyricGenSeq || abort.signal.aborted) return;
          if (refined.lines.length > 0) {
            finalTrack = trimTrailingWordTailsToVocalActivity(refined, vocal.samples);
            finalLrc = serializeTrackToLrc(finalTrack);
          }
        } catch {
          if (abort.signal.aborted) return;
          // Non-fatal: keep generated timed lyrics intact
        }
      }

      this.lyricGenAbort = null;
      this.lyricGenStatusText = null;
      updateCaptureHud(this.refs, this.captureSnapshot);
      this.syncGenerateLyricsModalState();
      this.syncAiPrecisionSettingsUi();

      if (finalTrack.lines.length === 0) {
        this.refreshLiveStatusPill();
        showStageToast(
          this.refs.toastContainer,
          'No clear singing was found in the isolated vocals. You can still paste lyrics manually.',
          'info',
        );
        return;
      }

      this.lyricsConfirmedByUser = true;
      this.activeLyricConfidence = 'high';
      this.activeLyricDurationSec = undefined;
      this.activeLyricDurationMismatchReason = null;
      this.offerSmartFallbackGenerate = false;
      this.smartFallbackDismissed = true;
      setLyricsConfirmPromptVisible(this.refs, false);
      this.lyricUserOffsetMs = 0;
      saveSongLyricOffsetMs(this.activeSongMetadata?.id, 0);
      this.syncLyricOffsetUi();

      const shouldRomanize = trackShouldAutoRomanize(finalTrack, this.activeSongMetadata?.language);
      if (shouldRomanize) {
        this.lyricsOverlay.setShowRomanization(true);
        setTogglePillState(this.refs.romanizationBtn, true, 'sky');
      }

      this.pendingPlainLyrics = null;
      this.captureFlow.setPendingPlainLyrics(null);
      this.captureFlow.setManualLyricsOverride(finalTrack);
      this.activeLyricsTrack = finalTrack;
      this.activeLyricsPlain = finalLrc;
      this.modals.setLyricsTextareaValue(finalLrc);
      this.lyricsOverlay.setTrack(finalTrack, 0);
      this.lyricsOverlay.update(this.playback.getCurrentTime());
      this.updateLyricsPresenceUi(true);
      this.refreshFastModeBarsForLyrics(finalTrack);
      this.applyEffectiveNoteBars(false);
      void this.persistActiveTrackLyrics(finalTrack);
      this.maybeEnrichJapaneseRomaji(finalTrack);
      this.refreshLiveStatusPill();
      showStageToast(this.refs.toastContainer, 'Timed lyrics generated and saved!', 'success');
    } catch (err) {
      if (seq !== this.lyricGenSeq) return;
      const isAbort =
        abort.signal.aborted ||
        (err instanceof DOMException && err.name === 'AbortError') ||
        (err instanceof Error && err.name === 'AbortError');
      this.lyricGenAbort = null;
      this.lyricGenStatusText = null;
      updateCaptureHud(this.refs, this.captureSnapshot);
      this.syncGenerateLyricsModalState();
      this.syncAiPrecisionSettingsUi();
      this.refreshLiveStatusPill();
      if (!isAbort) {
        showStageToast(
          this.refs.toastContainer,
          'Could not generate lyrics right now. Check your connection or paste lyrics manually.',
          'error',
        );
      }
    } finally {
      if (localWakeRelease) {
        if (this.releaseLyricGenWakeLock === localWakeRelease) {
          this.releaseLyricGenWakeLock = null;
        }
        localWakeRelease();
        localWakeRelease = null;
      }
    }
  }

  private cancelGenerateLyrics(showToast: boolean): void {
    const hadActive = this.lyricGenAbort !== null || this.lyricGenStatusText !== null;
    this.lyricGenSeq += 1;
    if (this.releaseLyricGenWakeLock) {
      const release = this.releaseLyricGenWakeLock;
      this.releaseLyricGenWakeLock = null;
      release();
    }
    if (this.lyricGenAbort) {
      this.lyricGenAbort.abort();
      this.lyricGenAbort = null;
    }
    this.lyricGenStatusText = null;
    this.syncGenerateLyricsModalState();
    this.syncAiPrecisionSettingsUi();
    if (!this.tutorialPreviewingCaptureHud) {
      updateCaptureHud(this.refs, this.captureSnapshot);
    }
    if (hadActive) {
      this.refreshLiveStatusPill();
      if (showToast) {
        showStageToast(this.refs.toastContainer, 'Lyric generation canceled.', 'info');
      }
    }
  }

  private syncAmbiguousLyricsPrompt(): void {
    if (
      !this.hasLoadedLyrics &&
      this.offerSmartFallbackGenerate &&
      !this.smartFallbackDismissed &&
      this.lyricGenAbort === null
    ) {
      setLyricsConfirmPromptVisible(
        this.refs,
        true,
        'No lyrics found — generate them from the vocals (~238 MB one-time download)?',
        { showGenerateAction: true },
      );
      updateTrackLyricsPill(this.refs, false, false);
      return;
    }
    const needsReview =
      !this.lyricsConfirmedByUser &&
      (this.activeLyricConfidence === 'ambiguous' || this.activeLyricDurationMismatchReason !== null);
    setLyricsConfirmPromptVisible(this.refs, needsReview, this.activeLyricDurationMismatchReason, {
      showGenerateAction: false,
    });
    updateTrackLyricsPill(this.refs, this.hasLoadedLyrics, needsReview);
  }

  private setLyricOffsetMs(ms: number): void {
    if (!Number.isFinite(ms)) return;
    const clamped = Math.max(
      -LYRIC_OFFSET_LIMIT_MS,
      Math.min(LYRIC_OFFSET_LIMIT_MS, Math.round(ms / 100) * 100),
    );
    this.lyricUserOffsetMs = clamped;
    saveSongLyricOffsetMs(this.activeSongMetadata?.id, clamped);
    this.syncLyricOffsetUi();
    this.lyricsOverlay.setUserOffsetMs(clamped);
    this.lyricsOverlay.update(this.playback.getCurrentTime());
    this.applyEffectiveNoteBars(false);
  }

  private syncLyricOffsetUi(): void {
    this.refs.lyricOffsetSlider.value = `${this.lyricUserOffsetMs}`;
    setSignedSecText(this.refs.lyricOffsetValueEl, this.lyricUserOffsetMs);
    this.refs.lyricOffsetValueEl.className =
      this.lyricUserOffsetMs !== 0
        ? 'font-mono tabular-nums text-xs text-violet-300'
        : 'font-mono tabular-nums text-xs text-zinc-300';
    this.refs.lyricOffsetResetBtn.classList.toggle('hidden', this.lyricUserOffsetMs === 0);
  }

  /** Persist newly provided or Romaji-enriched lyrics (and updated melody bars) back into Saved Songs storage. */
  private async persistActiveTrackLyrics(lyrics: LyricsTrack): Promise<void> {
    await this.persistActiveTrackState(lyrics);
  }

  private async persistActiveTrackState(lyricsOverride?: LyricsTrack): Promise<void> {
    const metadata = this.activeSongMetadata;
    const buffers = this.activeTrackBuffers;
    if (!metadata || !buffers) {
      return;
    }
    const effectiveLyrics = lyricsOverride ?? this.activeLyricsTrack ?? undefined;
    try {
      const instL = buffers.instrumental.getChannelData(0);
      const instR =
        buffers.instrumental.numberOfChannels > 1 ? buffers.instrumental.getChannelData(1) : instL;
      const vocL = buffers.vocals.getChannelData(0);
      const vocR = buffers.vocals.numberOfChannels > 1 ? buffers.vocals.getChannelData(1) : vocL;
      await this.cache.saveSong({
        metadata,
        modelId: this.activeModelId,
        sampleRate: buffers.instrumental.sampleRate,
        instrumentalLeft: instL,
        instrumentalRight: instR,
        vocalLeft: vocL,
        vocalRight: vocR,
        ...(effectiveLyrics ? { lyrics: effectiveLyrics } : {}),
        pitchBars: this.rawNoteBars.length > 0 ? this.rawNoteBars : this.activeNoteBars,
      });
      await this.refreshCacheUi(false);
    } catch {
      // Non-fatal: browser storage may be unavailable in private browsing.
    }
  }

  private syncPitchBackendUi(): void {
    const isSwiftF0 = this.pitchBackend === 'swiftf0';
    this.refs.pitchBackendSwiftF0Btn.setAttribute('aria-pressed', isSwiftF0 ? 'true' : 'false');
    this.refs.pitchBackendMpmBtn.setAttribute('aria-pressed', isSwiftF0 ? 'false' : 'true');
    this.refs.pitchBackendSwiftF0Btn.className = isSwiftF0
      ? 'px-2.5 py-1 rounded-md bg-violet-600 text-white transition cursor-pointer'
      : 'px-2.5 py-1 rounded-md text-zinc-400 hover:text-white transition cursor-pointer';
    this.refs.pitchBackendMpmBtn.className = isSwiftF0
      ? 'px-2.5 py-1 rounded-md text-zinc-400 hover:text-white transition cursor-pointer'
      : 'px-2.5 py-1 rounded-md bg-violet-600 text-white transition cursor-pointer';
  }

  private refreshFastModeBarsForLyrics(track: LyricsTrack): void {
    if (!this.activeTrackIsFastMode || !this.activeVocalMono16k || !track.isSynced || track.lines.length === 0) {
      return;
    }
    const refreshed = extractMelodyFromVocalStem(
      this.activeVocalMono16k.samples,
      this.activeVocalMono16k.sampleRate,
      0,
      {
        includeRapBars: false,
        clarityMin: this.melodyClarityMin,
      },
    );
    this.setNoteBars(refreshed.bars, true);
  }

  /** Re-extract raw Melody Ribbon bars using the selected pitch backend (SwiftF0 or MPM) & Melody Clarity. */
  private async reextractActiveMelodyLive(persistToCache = false): Promise<void> {
    const vocal = this.activeVocalMono16k;
    if (!vocal || vocal.samples.length === 0) {
      return;
    }
    const seq = ++this.melodyReextractSeq;
    const targetSongId = this.activeSongMetadata?.id ?? null;
    const backend = this.pitchBackend;
    this.melodyGenStatusText = 'Generating Melody…';
    this.refreshLiveStatusPill();
    try {
      const refreshed = await extractMelodyFromVocalStemAsync(
        vocal.samples,
        vocal.sampleRate,
        0,
        {
          backend,
          includeRapBars: !this.activeTrackIsFastMode,
          clarityMin: this.melodyClarityMin,
          ...(this.activeTrackIsFastMode &&
          this.activeLyricsTrack?.isSynced &&
          this.activeLyricsTrack.lines.length > 0
            ? { activeIntervals: this.activeLyricsTrack.lines }
            : {}),
        },
      );
      if (isIosDevice()) {
        disposeSwiftF0Worker();
      }
      if (seq !== this.melodyReextractSeq) {
        return;
      }
      if (targetSongId !== null && this.activeSongMetadata?.id !== targetSongId) {
        return;
      }
      this.rawNoteBars = refreshed.bars;
      this.applyEffectiveNoteBars(false);
      if (persistToCache) {
        void this.persistActiveTrackState();
      }
    } finally {
      if (seq === this.melodyReextractSeq) {
        this.melodyGenStatusText = null;
        this.refreshLiveStatusPill();
      }
    }
  }

  private updateLyricsPresenceUi(hasLyrics: boolean): void {
    this.hasLoadedLyrics = hasLyrics;
    const needsReview =
      !this.lyricsConfirmedByUser &&
      (this.activeLyricConfidence === 'ambiguous' || this.activeLyricDurationMismatchReason !== null);
    updateTrackLyricsPill(this.refs, hasLyrics, needsReview);
    this.syncAiPrecisionSettingsUi();
    this.syncGenerateLyricsModalState();
    if ((hasLyrics || this.hasLoadedTrack) && this.refs.trackArtistEl.textContent?.includes('open Saved')) {
      this.refs.trackArtistEl.textContent = '';
    }
  }

  private setNoteBars(bars: readonly NoteBar[], resetVisuals: boolean): void {
    this.rawNoteBars = bars;
    this.applyEffectiveNoteBars(resetVisuals);
  }

  /** Non-destructively gate raw melody bars to synced lyric windows (`±0.65 s` padding). */
  private applyEffectiveNoteBars(resetVisuals: boolean): void {
    const effective =
      this.activeLyricsTrack?.isSynced && this.activeLyricsTrack.lines.length > 0
        ? filterBarsToLyricWindows(
            this.rawNoteBars,
            this.activeLyricsTrack.lines,
            this.lyricUserOffsetMs,
            0.65,
          )
        : this.rawNoteBars;
    this.activeNoteBars = effective;
    this.scoring.setNoteBars(effective);
    this.simSinger.setNoteBars(effective);
    this.pitchCanvas.setNoteBars(effective, resetVisuals);
  }

  private async mountYouTubeBackdrop(
    videoId: string,
    startSec: number,
    autoPlay: boolean,
    muted = true,
  ): Promise<void> {
    const myMount = ++this.ytMountSeq;
    this.clearYtFallbackTimer();
    this.refs.ytBackdropLayer.style.opacity = '0';
    this.ytPlayer.destroy();
    this.refs.ytPlayerMount.innerHTML = '';
    const inner = document.createElement('div');
    inner.className = 'w-full h-full';
    this.refs.ytPlayerMount.appendChild(inner);

    this.handleYouTubeStatusChange('loading');

    // Guard against blocked/offline YouTube IFrame script hanging indefinitely
    this.ytFallbackTimerId = window.setTimeout(() => {
      if (this.ytMountSeq === myMount && this.ytStatus === 'loading') {
        this.refs.ytBackdropLayer.style.opacity = '0';
        this.handleYouTubeStatusChange('ambient-fallback');
      }
    }, YT_AMBIENT_FALLBACK_TIMEOUT_MS);

    try {
      await this.ytPlayer.mount(inner, videoId, startSec, { autoplay: autoPlay, muted });
      if (this.ytMountSeq !== myMount) return;
      this.clearYtFallbackTimer();
      if (autoPlay || this.playback.getIsPlaying()) this.ytPlayer.play();
    } catch {
      if (this.ytMountSeq !== myMount) return;
      this.clearYtFallbackTimer();
      this.refs.ytBackdropLayer.style.opacity = '0';
      this.handleYouTubeStatusChange('ambient-fallback');
    }
  }

  private clearYtFallbackTimer(): void {
    if (this.ytFallbackTimerId !== null) {
      window.clearTimeout(this.ytFallbackTimerId);
      this.ytFallbackTimerId = null;
    }
  }

  private handleYouTubeStatusChange(status: YouTubePlaybackStatus): void {
    if (status !== 'loading') {
      this.clearYtFallbackTimer();
    }
    this.ytStatus = status === 'error' ? 'ambient-fallback' : status;
    this.captureFlow.handleEmbeddedYouTubeStatus(this.ytStatus);
    this.refreshLiveStatusPill();
  }

  private refreshLiveStatusPill(): void {
    const isPlaying = this.playback.getIsPlaying();
    const effectiveYtStatus: YouTubePlaybackStatus =
      isPlaying && this.ytStatus === 'playing' && this.ytPlayer.isAdOrUnsynced()
        ? 'ambient-fallback'
        : this.ytStatus;

    const pillState = deriveLiveStatusPill({
      capture: this.captureSnapshot,
      isPlaying,
      isLoadingTrack: this.isLoadingTrack,
      hasStartedPlayback: this.hasStartedPlayback,
      hasLoadedTrack: this.hasLoadedTrack,
      ytStatus: effectiveYtStatus,
      backgroundModel: this.backgroundModelStatus,
      aiSyncLabel: this.lyricGenStatusText ?? this.aiSyncStatusText,
      melodyGenLabel: this.melodyGenStatusText,
    });

    const key = `${pillState.tone}|${pillState.pulse ? 1 : 0}|${pillState.spinning ? 1 : 0}|${pillState.label}`;
    if (key === this.lastRenderedPillKey) {
      return;
    }
    this.lastRenderedPillKey = key;
    updateLiveStatusPill(this.refs, pillState);
  }

  private applyPitchCue(result: Parameters<typeof derivePitchCue>[0]): void {
    const cue = derivePitchCue(result);
    const key = `${cue.tone}|${cue.label}`;
    if (key === this.lastRenderedCueKey) {
      return;
    }
    this.lastRenderedCueKey = key;
    updatePitchCueBadge(this.refs, cue);
  }

  private setAmbientThumbnail(url?: string): void {
    this.activeThumbnailUrl = url;
    if (!url || !this.videoBackgroundVisible) {
      this.refs.ambientThumbnail.style.opacity = '0';
      if (!url) {
        this.refs.ambientThumbnail.removeAttribute('src');
      }
      return;
    }
    this.refs.ambientThumbnail.src = url;
    this.refs.ambientThumbnail.style.opacity = '0.24';
  }

  private applyVideoBackgroundVisibility(): void {
    const hasYouTube = Boolean(this.activeSongMetadata?.youtubeVideoId);
    this.refs.ytBackdropLayer.classList.toggle('hidden', !this.videoBackgroundVisible);
    this.refs.ambientThumbnail.classList.toggle('hidden', !this.videoBackgroundVisible);
    if (!this.videoBackgroundVisible) {
      this.refs.ytBackdropLayer.style.opacity = '0';
      this.refs.ambientThumbnail.style.opacity = '0';
      return;
    }
    this.refs.ytBackdropLayer.style.opacity =
      hasYouTube && !this.ytPlayer.isAdOrUnsynced() ? '1' : '0';
    this.setAmbientThumbnail(this.activeThumbnailUrl);
  }

  private async startPlayback(): Promise<void> {
    this.hasStartedPlayback = true;
    await this.playback.play();
    this.ytPlayer.mute();
    this.ytPlayer.play();
    this.wasPlayingLastFrame = true;
    updatePlayPauseButton(this.refs, 'playing');
    this.refreshLiveStatusPill();
  }

  private async togglePlayPause(): Promise<void> {
    if (this.playback.getIsPlaying()) {
      this.wasPlayingLastFrame = false;
      await this.playback.pause();
      this.ytPlayer.pause();
      updatePlayPauseButton(this.refs, this.hasLoadedTrack ? 'ready' : 'idle');
      this.applyPitchCue(null);
      this.refreshLiveStatusPill();
    } else {
      if (!this.hasLoadedTrack && this.playback.getDuration() <= 0) {
        return;
      }
      if (this.autoResumeMicOnPlay && !this.micSession.isActive() && !this.simSinger.isEnabled()) {
        this.autoResumeMicOnPlay = false;
        setMicReadyPromptVisible(this.refs, false);
        void this.micSession.toggle();
      }
      await this.startPlayback();
    }
  }

  private async handleMicToggle(allowToggleOff: boolean): Promise<void> {
    this.autoResumeMicOnPlay = false;
    setMicReadyPromptVisible(this.refs, false);
    if (!allowToggleOff && this.micSession.isActive()) {
      return;
    }
    // Start mic toggle and playback AudioContext wake in parallel inside the same user tap
    // so iOS Safari preserves user activation for both audio contexts.
    const micTogglePromise = this.micSession.toggle();
    void this.playback.wake();
    const micNowActive = await micTogglePromise;
    if (
      micNowActive &&
      this.hasLoadedTrack &&
      this.playback.getDuration() > 0 &&
      !this.captureSnapshot.active &&
      !this.playback.getIsPlaying()
    ) {
      await this.startPlayback();
    }
  }

  private seekTo(timeSec: number): void {
    this.playback.seek(timeSec);
    this.simSinger.resetClock();
    this.pitchCanvas.clearLiveState();
    this.ytPlayer.syncToMasterClock(timeSec);
    this.lyricsOverlay.update(timeSec);
    this.refs.currentTimeEl.textContent = formatTime(timeSec);
    this.refs.scrubSlider.value = timeSec.toFixed(2);
    this.applyPitchCue(null);
  }

  private handleSingerSample(sample: MicPitchSample): void {
    if (!this.playback.getIsPlaying()) return;
    const result = this.scoring.evaluateSample(sample);
    this.pitchCanvas.recordSingerFrame(sample, result);
    updateScoreHud(this.refs, this.scoring.getState());
    this.applyPitchCue(result);
  }

  private setMonitorMode(mode: PlaybackMonitorMode): void {
    this.playback.setPlaybackMode(mode);
    const isOrig = mode === 'original';
    this.refs.modeKaraokeBtn.className = isOrig
      ? 'px-2.5 py-1 rounded-lg text-zinc-400 hover:text-white transition cursor-pointer'
      : 'px-2.5 py-1 rounded-lg bg-violet-600 text-white transition cursor-pointer';
    this.refs.modeOriginalBtn.className = isOrig
      ? 'px-2.5 py-1 rounded-lg bg-sky-600 text-white transition cursor-pointer'
      : 'px-2.5 py-1 rounded-lg text-zinc-400 hover:text-white transition cursor-pointer';
  }

  private async refreshCacheUi(openModalAfter: boolean): Promise<void> {
    const available = await this.cache.isAvailable();
    const entries = available ? await this.cache.listCachedSongs() : [];
    this.refs.cacheCountBadge.textContent = `${entries.length}`;
    this.lyricsOverlay.setCachedSongCount(entries.length);
    if (openModalAfter) this.modals.openCacheModal(entries, available);
    else this.modals.renderCacheEntries(entries, available);
  }

  private resetStageForNewSource(destroyYouTube = false): void {
    this.melodyReextractSeq += 1;
    this.melodyGenStatusText = null;
    this.cancelAiPrecisionSync(false);
    this.cancelGenerateLyrics(false);
    this.offerSmartFallbackGenerate = false;
    this.smartFallbackDismissed = false;

    // 1. Stop playback and release previous song's AudioBuffers (~180 MB RAM saved on iOS)
    this.playback.clearTrack();
    this.ytPlayer.pause();
    this.wasPlayingLastFrame = false;
    this.hasLoadedTrack = false;
    this.hasStartedPlayback = false;
    this.isLoadingTrack = false;
    this.isScrubbing = false;
    this.activeDurationSec = 0;
    this.activeVocalEntrySec = 0;
    this.activeSongMetadata = null;
    this.activeTrackBuffers = null;
    this.activeVocalMono16k = null;
    this.activeTrackIsFastMode = false;
    this.autoResumeMicOnPlay = false;

    updatePlayPauseButton(this.refs, 'idle');
    this.refs.scrubSlider.max = '0';
    this.refs.scrubSlider.value = '0';
    this.refs.currentTimeEl.textContent = '0:00';
    this.refs.durationEl.textContent = '0:00';
    this.refs.vocalEntryMarker.classList.add('hidden');
    this.refs.jumpVocalsBtn.classList.add('hidden');

    // 2. Clear melody bars, voice trail, pitch cue, and render an empty frame at t = 0
    this.rawNoteBars = [];
    this.activeNoteBars = [];
    this.scoring.setNoteBars([]);
    this.simSinger.setNoteBars([]);
    this.simSinger.resetClock();
    this.pitchCanvas.setNoteBars([], true);
    this.pitchCanvas.render(0);
    this.lastRenderedCueKey = '';
    this.applyPitchCue(null);

    // 3. Reset Score HUD, track header card, and ambient/YouTube backdrops
    this.scoring.reset();
    updateScoreHud(this.refs, this.scoring.getState());
    this.refs.trackTitleEl.textContent = 'Loading song…';
    this.refs.trackArtistEl.textContent = '';
    this.refs.trackSourceBadge.textContent = '';
    this.refs.trackSourceBadge.classList.add('hidden');
    this.refs.trackMetaNote.textContent = '';
    this.refs.trackMetaNote.classList.add('hidden');
    this.setAmbientThumbnail(undefined);
    this.refs.ytBackdropLayer.style.opacity = '0';
    if (destroyYouTube) {
      this.clearYtFallbackTimer();
      this.ytPlayer.destroy();
      this.handleYouTubeStatusChange('ambient-fallback');
    }

    // 4. Clear lyrics state, prompts, and refresh live status pill
    this.pendingPlainLyrics = null;
    this.activeLyricsTrack = null;
    this.activeLyricsPlain = '';
    this.romajiEnrichmentSeq += 1;
    this.activeLyricCandidates = [];
    this.activeLyricConfidence = 'none';
    this.activeLyricDurationSec = undefined;
    this.activeLyricDurationMismatchReason = null;
    this.knownVideoDurationSec = 0;
    this.lyricsConfirmedByUser = false;
    this.lyricUserOffsetMs = 0;
    this.syncLyricOffsetUi();
    this.captureFlow.setManualLyricsOverride(null);
    this.captureFlow.setPendingPlainLyrics(null);
    this.lyricsOverlay.setHasActiveSong(false);
    this.lyricsOverlay.setTrack(null, 0);
    this.lyricsOverlay.update(0);
    this.updateLyricsPresenceUi(false);
    this.syncAiPrecisionSettingsUi();
    setMicReadyPromptVisible(this.refs, false);
    setLyricsConfirmPromptVisible(this.refs, false);
    this.refreshLiveStatusPill();
  }

  private wireControls(): void {
    bindStageControls(this.refs, {
      onSubmitYouTubeUrl: (url) => {
        if (!this.youtubeEntrySupported) return;
        this.playback.unlockFromUserGesture();
        this.setSettingsOpen(false);
        if (parseYouTubeUrl(url)) {
          this.resetStageForNewSource(false);
        }
        void this.captureFlow.startFromYouTubeUrl(url, this.resolveActiveModelUrl(), this.advancedSeparation);
      },
      onUploadLocalAudioFile: (file) => {
        if (!isSupportedLocalAudioFile(file)) {
          void this.captureFlow.startFromLocalAudioFile(file);
          return;
        }
        this.setSettingsOpen(false);
        this.refs.youtubeInput.value = file.name;
        this.resetStageForNewSource(true);
        void this.captureFlow.startFromLocalAudioFile(
          file,
          this.resolveActiveModelUrl(),
          this.advancedSeparation,
        );
      },
      onTogglePlayPause: () => {
        this.playback.unlockFromUserGesture();
        void this.togglePlayPause();
      },
      onJumpToVocals: () => this.seekTo(Math.max(0, this.activeVocalEntrySec - 0.8)),
      onScrubStart: () => {
        this.isScrubbing = true;
      },
      onScrubCommit: (sec) => {
        this.isScrubbing = false;
        this.seekTo(sec);
      },
      onGuideVocalChange: (ratio) => this.playback.setGuideVocalLevel(ratio),
      onMonitorModeChange: (mode) => this.setMonitorMode(mode),
      onToggleMic: () => void this.handleMicToggle(true),
      onToggleSimulatedSinging: () => {
        const next = !this.simSinger.isEnabled();
        this.simSinger.setEnabled(next);
        setTogglePillState(this.refs.simSingingBtn, next, 'emerald');
        if (next) {
          this.autoResumeMicOnPlay = false;
          setMicReadyPromptVisible(this.refs, false);
          showStageToast(
            this.refs.toastContainer,
            'Simulated singer enabled — press Play to see live pitch scoring!',
            'info',
          );
        } else {
          this.applyPitchCue(null);
        }
      },
      onToggleMelody: () => {
        this.showMelody = !this.showMelody;
        this.refs.melodyPanel.classList.toggle('hidden', !this.showMelody);
        this.refs.lyricsMount.dataset['cinemaExpanded'] = this.showMelody ? 'false' : 'true';
        setTogglePillState(this.refs.toggleMelodyBtn, this.showMelody, 'violet');
      },
      onToggleScore: () => {
        this.showScore = !this.showScore;
        this.refs.scoreHud.classList.toggle('hidden', !this.showScore);
        setTogglePillState(this.refs.toggleScoreBtn, this.showScore, 'emerald');
      },
      onToggleVideoBackground: () => {
        this.videoBackgroundVisible = !this.videoBackgroundVisible;
        setTogglePillState(this.refs.toggleVideoBgBtn, this.videoBackgroundVisible, 'sky');
        this.applyVideoBackgroundVisibility();
      },
      onToggleSpeakerMode: () => this.micSession.toggleSpeakerMode(),
      onToggleAdvancedSeparation: () => {
        if (!this.advancedSeparation) {
          const blockReason = getHighMemoryModeBlockReason();
          if (blockReason) {
            showStageToast(this.refs.toastContainer, blockReason, 'warning');
            return;
          }
        }
        this.advancedSeparation = !this.advancedSeparation;
        setTogglePillState(this.refs.advancedSeparationBtn, this.advancedSeparation, 'amber');
        this.refs.advancedSeparationBtn.textContent = this.advancedSeparation
          ? 'On · RoFormer'
          : 'Off';
        this.refs.customModelGroup.classList.toggle('hidden', !this.advancedSeparation);
        this.refs.advancedSeparationWarning.textContent = this.advancedSeparation
          ? 'Warning: RoFormer (~166 MB) uses significantly more RAM and takes much longer to download & separate.'
          : 'Standard AI (~64 MB, cached once). Turn on for RoFormer (~166 MB) — uses significantly more RAM and takes much longer to download & separate.';
        this.refs.advancedSeparationWarning.className = this.advancedSeparation
          ? 'px-2.5 py-1.5 rounded-lg border border-amber-400/60 bg-amber-500/20 text-xs font-medium text-amber-100 leading-snug transition-colors'
          : 'px-2.5 py-1.5 rounded-lg border border-amber-400/25 bg-amber-500/10 text-xs text-amber-200/90 leading-snug transition-colors';
        if (this.advancedSeparation) {
          showStageToast(
            this.refs.toastContainer,
            'RoFormer AI enabled (~166 MB) — uses significantly more RAM and takes much longer to download & separate.',
            'warning',
          );
        }
        void this.captureFlow.preloadModel(this.resolveActiveModelUrl(), this.advancedSeparation);
      },
      onAdvancedModelUrlChange: (url) => {
        this.modals.saveOnnxModelUrl(url);
        if (this.advancedSeparation && url) {
          void this.captureFlow.preloadModel(url, true);
        }
      },
      onToggleAiPrecisionSync: () => {
        this.aiPrecisionSyncEnabled = !this.aiPrecisionSyncEnabled;
        saveAiPrecisionSync(this.aiPrecisionSyncEnabled);
        this.captureFlow.setAiPrecisionSyncEnabled(this.aiPrecisionSyncEnabled);
        this.syncAiPrecisionSettingsUi();
        if (this.aiPrecisionSyncEnabled && !this.aiSyncModelCached) {
          void isCtcModelCached()
            .then((cached) => {
              this.aiSyncModelCached = cached;
              this.syncAiPrecisionSettingsUi();
            })
            .catch(() => undefined);
        }
      },
      onResyncCurrentSongNow: () => {
        const rawText = this.getActiveLyricsTextForAiSync();
        if (!rawText) return;
        this.setSettingsOpen(false);
        void this.startAiPrecisionSync(rawText);
      },
      onPitchBackendChange: (backend) => {
        if (this.pitchBackend === backend) return;
        this.pitchBackend = backend;
        savePitchBackend(backend);
        this.captureFlow.setPitchBackend(backend);
        this.syncPitchBackendUi();
        if (this.activeVocalMono16k && this.activeVocalMono16k.samples.length > 0) {
          void this.reextractActiveMelodyLive(true);
        }
      },
      onToggleOctaveInvariant: () => {
        this.octaveInvariant = !this.octaveInvariant;
        this.scoring.updateConfig({ octaveInvariant: this.octaveInvariant });
        this.pitchCanvas.setPitchOptions({ octaveInvariant: this.octaveInvariant });
        setTogglePillState(this.refs.octaveBtn, this.octaveInvariant, 'violet');
      },
      onToggleRomanization: () => {
        const next = !this.lyricsOverlay.getShowRomanization();
        this.lyricsOverlay.setShowRomanization(next);
        setTogglePillState(this.refs.romanizationBtn, next, 'sky');
        this.lyricsOverlay.update(this.playback.getCurrentTime());
      },
      onScrimOpacityChange: (opacity) => {
        this.refs.scrimLayer.style.background = buildStageScrimBackground(opacity);
        this.refs.scrimLayer.style.opacity = '1';
      },
      onNudgeMicLatencyMs: (delta) => this.micSession.nudgeLatencyMs(delta),
      onSetMicLatencyMs: (ms) => this.micSession.setLatencyMs(ms),
      onNudgeLyricOffsetMs: (delta) => this.setLyricOffsetMs(this.lyricUserOffsetMs + delta),
      onSetLyricOffsetMs: (ms) => this.setLyricOffsetMs(ms),
      onMelodyClarityChange: (clarityMin) => {
        const clamped = Math.max(0.4, Math.min(0.85, Math.round(clarityMin * 100) / 100));
        this.melodyClarityMin = clamped;
        saveMelodyClarity(clamped);
        this.captureFlow.setMelodyClarityMin(clamped);
        void this.reextractActiveMelodyLive(false);
      },
      onOpenLyricsModal: () => this.openLyricsPickerModal(),
      onOpenCacheModal: () => {
        this.setSettingsOpen(false);
        void this.refreshCacheUi(true);
      },
      onToggleSettings: () => this.setSettingsOpen(!this.settingsOpen),
      onReplayTutorial: () => {
        this.setSettingsOpen(false);
        this.tutorialTour.start(0);
      },
      onMicPromptEnable: () => void this.handleMicToggle(false),
      onMicPromptDismiss: () => {
        setMicReadyPromptVisible(this.refs, false);
      },
      onLyricsPromptGenerate: () => void this.startGenerateLyricsFromAudio(),
      onLyricsPromptChoose: () => this.openLyricsPickerModal(),
      onLyricsPromptKeep: () => {
        this.lyricsConfirmedByUser = true;
        this.activeLyricConfidence = 'high';
        this.activeLyricDurationMismatchReason = null;
        this.offerSmartFallbackGenerate = false;
        this.smartFallbackDismissed = true;
        setLyricsConfirmPromptVisible(this.refs, false);
        updateTrackLyricsPill(this.refs, this.hasLoadedLyrics, false);
      },
      onCaptureSave: () => {
        this.playback.unlockFromUserGesture();
        this.refs.captureSaveBtn.disabled = true;
        this.refs.captureSaveBtn.setAttribute('aria-disabled', 'true');
        void this.captureFlow.stopAndSaveToCache();
      },
      onCaptureCancel: () => {
        if (this.lyricGenAbort !== null) {
          this.cancelGenerateLyrics(true);
          return;
        }
        if (this.aiSyncAbort !== null) {
          this.cancelAiPrecisionSync(true);
          return;
        }
        void this.captureFlow.abortActiveCapture();
      },
    });
  }

  private setSettingsOpen(open: boolean): void {
    if (this.settingsOpen === open) return;
    this.settingsOpen = open;
    this.refs.settingsMenu.classList.toggle('hidden', !open);
    this.refs.settingsBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
    this.refs.settingsBtn.className = open
      ? 'w-9 h-9 rounded-xl bg-violet-500/25 border border-violet-400/60 text-violet-100 inline-flex items-center justify-center transition cursor-pointer'
      : 'w-9 h-9 rounded-xl bg-zinc-900/90 hover:bg-zinc-800 border border-white/12 text-zinc-200 hover:text-white inline-flex items-center justify-center transition cursor-pointer';
  }

  private startRenderLoop(): void {
    const tick = (nowMs: number): void => {
      const songTime = this.playback.getCurrentTime();
      const playing = this.playback.getIsPlaying();

      if (playing && this.simSinger.isEnabled()) {
        for (const sample of this.simSinger.step(songTime)) {
          this.handleSingerSample(sample);
        }
      }

      if (this.showMelody) {
        this.pitchCanvas.render(songTime);
      }
      this.lyricsOverlay.update(songTime);

      if (!this.isScrubbing) {
        this.refs.currentTimeEl.textContent = formatTime(songTime);
        this.refs.scrubSlider.value = songTime.toFixed(2);
      }
      if (!playing && this.wasPlayingLastFrame) {
        this.wasPlayingLastFrame = false;
        updatePlayPauseButton(this.refs, this.hasLoadedTrack ? 'ready' : 'idle');
        this.ytPlayer.pause();
        this.applyPitchCue(null);
        if (this.micSession.isActive()) {
          this.micSession.stop();
          this.autoResumeMicOnPlay = true;
          showStageToast(
            this.refs.toastContainer,
            'Song finished — microphone turned off.',
            'info',
          );
        }
        this.refreshLiveStatusPill();
      } else if (playing) {
        this.wasPlayingLastFrame = true;
      }

      if (nowMs - this.lastYtSyncMs >= YT_SYNC_INTERVAL_MS) {
        this.lastYtSyncMs = nowMs;
        if (playing) this.ytPlayer.syncToMasterClock(songTime);
        const ytDur = this.ytPlayer.getDurationSec();
        if (ytDur > 0 && Math.abs(ytDur - this.knownVideoDurationSec) >= 1) {
          this.evaluateActiveLyricsForVideoDuration(ytDur);
        }
        const hasYouTube = Boolean(this.activeSongMetadata?.youtubeVideoId);
        this.refs.ytBackdropLayer.style.opacity =
          hasYouTube && this.videoBackgroundVisible && !this.ytPlayer.isAdOrUnsynced() ? '1' : '0';
        this.refreshLiveStatusPill();
      }

      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }
}

function describeStageLoadingMessage(snap: CaptureFlowSnapshot): string | null {
  if (!snap.active || snap.status === 'error') {
    return null;
  }
  if (snap.status === 'loading-model') {
    return 'Loading vocal removal model…';
  }
  if (snap.status === 'requesting-tab') {
    return 'Confirm tab share to capture YouTube audio…';
  }
  if (
    snap.status === 'paused' &&
    (snap.ytRecordingStatus === 'buffering' || snap.ytRecordingStatus === 'loading')
  ) {
    return 'Buffering YouTube audio…';
  }
  if (snap.status === 'paused') {
    return 'YouTube paused — recording held…';
  }
  if (snap.capturedSec < 1.0) {
    return 'Buffering YouTube audio…';
  }
  return 'Recording & separating vocals…';
}

function loadSavedMelodyClarity(): number {
  try {
    const raw = window.localStorage.getItem(MELODY_CLARITY_STORAGE_KEY);
    if (!raw) return DEFAULT_OFFLINE_CLARITY_MIN;
    const parsed = Number(raw);
    if (!Number.isFinite(parsed)) return DEFAULT_OFFLINE_CLARITY_MIN;
    return Math.max(0.4, Math.min(0.85, Math.round(parsed * 100) / 100));
  } catch {
    return DEFAULT_OFFLINE_CLARITY_MIN;
  }
}

function saveMelodyClarity(value: number): void {
  try {
    window.localStorage.setItem(MELODY_CLARITY_STORAGE_KEY, value.toFixed(2));
  } catch {
    // Ignore storage quota / private browsing errors.
  }
}

function loadSavedAiPrecisionSync(): boolean {
  try {
    return window.localStorage.getItem(AI_PRECISION_SYNC_STORAGE_KEY) === '1';
  } catch {
    return false;
  }
}

function saveAiPrecisionSync(enabled: boolean): void {
  try {
    window.localStorage.setItem(AI_PRECISION_SYNC_STORAGE_KEY, enabled ? '1' : '0');
  } catch {
    // Ignore storage quota / private browsing errors.
  }
}

/** Load persisted offline pitch detection backend (`'swiftf0'` default, or `'mpm'`). */
export function loadSavedPitchBackend(): PitchBackendId {
  try {
    const raw = window.localStorage.getItem(PITCH_BACKEND_STORAGE_KEY);
    return raw === 'mpm' ? 'mpm' : 'swiftf0';
  } catch {
    return 'swiftf0';
  }
}

/** Persist the user's offline pitch detection backend choice (`'swiftf0'` or `'mpm'`). */
export function savePitchBackend(backend: PitchBackendId): void {
  try {
    window.localStorage.setItem(PITCH_BACKEND_STORAGE_KEY, backend);
  } catch {
    // Ignore storage quota / private browsing errors.
  }
}

function loadSavedSongLyricOffsetMs(songId: string | undefined): number {
  if (!songId) return 0;
  try {
    const raw = window.localStorage.getItem(`${LYRIC_OFFSET_STORAGE_PREFIX}${songId}`);
    if (!raw) return 0;
    const parsed = Number(raw);
    if (!Number.isFinite(parsed)) return 0;
    return Math.max(
      -LYRIC_OFFSET_LIMIT_MS,
      Math.min(LYRIC_OFFSET_LIMIT_MS, Math.round(parsed / 100) * 100),
    );
  } catch {
    return 0;
  }
}

function saveSongLyricOffsetMs(songId: string | undefined, ms: number): void {
  if (!songId) return;
  try {
    const key = `${LYRIC_OFFSET_STORAGE_PREFIX}${songId}`;
    if (ms === 0) {
      window.localStorage.removeItem(key);
    } else {
      window.localStorage.setItem(key, `${ms}`);
    }
  } catch {
    // Ignore storage quota / private browsing errors.
  }
}

function extractCombinedTrackText(track: LyricsTrack): string {
  const lineText = track.lines.map((l) => l.text).join(' ');
  return `${lineText} ${track.plainLyrics}`.trim();
}

function trackShouldAutoRomanize(track: LyricsTrack, languageHint?: string): boolean {
  if (languageHint === 'ko' || languageHint === 'ja') return true;
  const combined = extractCombinedTrackText(track);
  if (!combined) return false;
  return /[\uac00-\ud7a3]/.test(combined) || containsJapaneseScript(combined);
}

function trackNeedsJapaneseKanjiRomaji(track: LyricsTrack): boolean {
  const combined = extractCombinedTrackText(track);
  if (!combined || !containsJapaneseScript(combined) || !containsKanji(combined)) {
    return false;
  }
  const hasAlphabeticWordRomaji = track.lines.some((line) =>
    line.words.some((w) => Boolean(w.romanized && /[a-z]/i.test(w.romanized))),
  );
  return !hasAlphabeticWordRomaji;
}

function resolveCandidateDurationForTrack(
  track: LyricsTrack,
  candidates: readonly LyricMatchCandidate[],
): number | undefined {
  if (track.lrclibId !== undefined) {
    const matched = candidates.find((c) => c.id === track.lrclibId);
    if (matched?.durationSec && matched.durationSec > 0) {
      return matched.durationSec;
    }
  }
  if (track.source.startsWith('lrclib')) {
    const top = candidates[0];
    if (top?.durationSec && top.durationSec > 0) {
      return top.durationSec;
    }
  }
  return undefined;
}

/**
 * Self-heal already-cached songs whose lyrics were previously over-shifted past the end
 * of the audio by a spurious positive SponsorBlock intro offset (e.g. Adana Merkez `+16 s`).
 */
export function repairOvershiftedLyricsTrack(
  track: LyricsTrack,
  durationSec: number,
): LyricsTrack {
  if (!track.isSynced || track.lines.length === 0 || track.offsetMs <= 0 || durationSec <= 0) {
    return track;
  }
  const lastLine = track.lines[track.lines.length - 1];
  if (!lastLine) return track;
  const offsetSec = track.offsetMs / 1000;
  if (lastLine.end > durationSec + 3.0 && lastLine.end - offsetSec <= durationSec + 3.0) {
    return {
      ...applyOffsetToTrack(track, -track.offsetMs),
      offsetMs: 0,
    };
  }
  return track;
}

function buildLyricGenHudSnapshot(
  progress: LyricGenerationProgress,
  durationSec: number,
): CaptureFlowSnapshot {
  return {
    active: true,
    status: 'streaming',
    stageStep: 5,
    modelReady: true,
    lyricsReady: true,
    isRecording: false,
    message: progress.message,
    capturedSec: durationSec,
    separatedSec: durationSec,
    bufferAheadSec: durationSec,
    targetInitialBufferSec: 15,
    totalDurationSec: durationSec,
    pendingChunks: 0,
    modelId: 'mdx-voc-ft-webgpu',
    isPreviewDsp: false,
    lyricGenProgress: progress,
  };
}

function buildStep5AiSyncSnapshot(
  message: string,
  percent: number,
  indeterminate: boolean,
  durationSec: number,
): CaptureFlowSnapshot {
  return {
    active: true,
    status: 'streaming',
    stageStep: 6,
    modelReady: true,
    lyricsReady: true,
    isRecording: false,
    message,
    capturedSec: durationSec,
    separatedSec: durationSec,
    bufferAheadSec: durationSec,
    targetInitialBufferSec: 15,
    totalDurationSec: durationSec,
    pendingChunks: 0,
    modelId: 'mdx-voc-ft-webgpu',
    isPreviewDsp: false,
    aiSyncProgress: { message, percent, indeterminate },
  };
}

function formatAiSyncProgress(p: CtcAlignProgress): {
  readonly message: string;
  readonly pillLabel: string;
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
        pillLabel: `Syncing lyrics (${pct}%)…`,
        percent: Math.max(4, pct),
        indeterminate: false,
      };
    }
    return {
      message: 'Downloading lyric sync model…',
      pillLabel: 'Syncing lyrics…',
      percent: 15,
      indeterminate: true,
    };
  }
  if (p.phase === 'compiling') {
    return {
      message: 'Preparing lyric sync model…',
      pillLabel: 'Syncing lyrics…',
      percent: 100,
      indeterminate: true,
    };
  }
  return {
    message: `Aligning lyrics to vocals (${pct}%)…`,
    pillLabel: `Syncing lyrics (${pct}%)…`,
    percent: Math.max(6, pct),
    indeterminate: false,
  };
}

/** Detect mobile/iOS/iPadOS browsers where eager ONNX preloading risks WebKit Jetsam OOM on MP3 pick. */
export function isMobileDevice(
  userAgent = typeof navigator !== 'undefined' ? navigator.userAgent : '',
  maxTouchPoints = typeof navigator !== 'undefined' ? navigator.maxTouchPoints ?? 0 : 0,
): boolean {
  if (/iPhone|iPad|iPod|Android/i.test(userAgent)) {
    return true;
  }
  return maxTouchPoints > 1 && /Macintosh/i.test(userAgent);
}

/** Return the friendly guardrail toast when iOS blocks desktop-only RoFormer separation (`null` on desktop). */
export function getHighMemoryModeBlockReason(
  userAgent?: string,
  maxTouchPoints?: number,
): string | null {
  return isIosDevice(userAgent, maxTouchPoints) ? IOS_HIGH_MEMORY_GUARDRAIL_MESSAGE : null;
}

/** Return the memory-safe AI Precision Sync chunk length (`12 s` on mobile/iOS, `28 s` on desktop). */
export function getAiPrecisionSyncChunkSec(
  userAgent?: string,
  maxTouchPoints?: number,
): number {
  return isMobileDevice(userAgent, maxTouchPoints) ? 12.0 : 28.0;
}

/**
 * Return `true` only on Desktop Chromium/Chrome/Edge browsers that support single-tab
 * YouTube audio capture (`getDisplayMedia`). Returns `false` on iPhone, iPad, Android,
 * Mac Safari, or any browser lacking `navigator.mediaDevices.getDisplayMedia`.
 */
export function isYouTubeEntrySupported(
  userAgent?: string,
  maxTouchPoints?: number,
  hasDisplayMedia: boolean = isDesktopChromeCaptureSupported(),
): boolean {
  if (!hasDisplayMedia) {
    return false;
  }
  if (
    isIosDevice(userAgent, maxTouchPoints) ||
    isAndroidDevice(userAgent) ||
    isSafariDesktop(userAgent, maxTouchPoints)
  ) {
    return false;
  }
  return true;
}
