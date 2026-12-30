/**
 * Event wiring between `StageDomRefs` controls and `KaraokeAppController` actions.
 *
 * Isolates all DOM listener boilerplate so `appController.ts` stays focused on
 * audio/stage coordination.
 */

import type { PlaybackMonitorMode } from '../audio';
import type { PitchBackendId } from '../types/karaoke';
import { formatTime } from './formatters';
import type { StageDomRefs } from './stageView';

export interface StageControlActions {
  readonly onSubmitYouTubeUrl: (url: string) => void;
  readonly onUploadLocalAudioFile: (file: File) => void;
  readonly onTogglePlayPause: () => void;
  readonly onJumpToVocals: () => void;
  readonly onScrubStart: () => void;
  readonly onScrubCommit: (timeSec: number) => void;
  readonly onGuideVocalChange: (levelRatio: number) => void;
  readonly onMonitorModeChange: (mode: PlaybackMonitorMode) => void;
  readonly onToggleMic: () => void;
  readonly onToggleSimulatedSinging: () => void;
  readonly onToggleMelody: () => void;
  readonly onToggleScore: () => void;
  readonly onToggleVideoBackground: () => void;
  readonly onToggleSpeakerMode: () => void;
  readonly onToggleAdvancedSeparation: () => void;
  readonly onAdvancedModelUrlChange: (url: string) => void;
  readonly onToggleAiPrecisionSync: () => void;
  readonly onResyncCurrentSongNow: () => void;
  readonly onPitchBackendChange: (backend: PitchBackendId) => void;
  readonly onToggleOctaveInvariant: () => void;
  readonly onToggleRomanization: () => void;
  readonly onScrimOpacityChange: (opacity: number) => void;
  readonly onNudgeMicLatencyMs: (deltaMs: number) => void;
  readonly onSetMicLatencyMs: (ms: number) => void;
  readonly onNudgeLyricOffsetMs: (deltaMs: number) => void;
  readonly onSetLyricOffsetMs: (ms: number) => void;
  readonly onMelodyClarityChange: (clarityMin: number) => void;
  readonly onOpenLyricsModal: () => void;
  readonly onOpenCacheModal: () => void;
  readonly onToggleSettings: () => void;
  readonly onReplayTutorial: () => void;
  readonly onMicPromptEnable: () => void;
  readonly onMicPromptDismiss: () => void;
  readonly onLyricsPromptGenerate: () => void;
  readonly onLyricsPromptChoose: () => void;
  readonly onLyricsPromptKeep: () => void;
  readonly onCaptureSave: () => void;
  readonly onCaptureCancel: () => void;
}

/** Attach all top-bar, settings popover, capture-HUD, and bottom cinema dock event handlers. */
export function bindStageControls(refs: StageDomRefs, actions: StageControlActions): void {
  refs.youtubeForm.addEventListener('submit', (e) => {
    e.preventDefault();
    const url = refs.youtubeInput.value.trim();
    if (url) actions.onSubmitYouTubeUrl(url);
  });

  refs.uploadMp3Btn.addEventListener('click', () => {
    refs.localAudioInput.click();
  });

  refs.localAudioInput.addEventListener('change', () => {
    const file = refs.localAudioInput.files?.[0];
    refs.localAudioInput.value = '';
    if (file) actions.onUploadLocalAudioFile(file);
  });

  const bindFileDropTarget = (el: HTMLElement, activeClass: string): void => {
    let dragDepth = 0;
    const hasFiles = (e: DragEvent): boolean =>
      Boolean(e.dataTransfer && Array.from(e.dataTransfer.types).includes('Files'));

    el.addEventListener('dragenter', (e) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      dragDepth += 1;
      el.classList.add(activeClass);
    });
    el.addEventListener('dragover', (e) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      if (e.dataTransfer) e.dataTransfer.dropEffect = 'copy';
      el.classList.add(activeClass);
    });
    el.addEventListener('dragleave', () => {
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) el.classList.remove(activeClass);
    });
    el.addEventListener('drop', (e) => {
      dragDepth = 0;
      el.classList.remove(activeClass);
      const file = e.dataTransfer?.files?.[0];
      if (!file) return;
      e.preventDefault();
      actions.onUploadLocalAudioFile(file);
    });
  };

  bindFileDropTarget(refs.sourceInputShell, 'audio-drop-active');
  bindFileDropTarget(refs.stageDropZone, 'stage-drop-active');

  refs.playPauseBtn.addEventListener('click', () => actions.onTogglePlayPause());
  refs.jumpVocalsBtn.addEventListener('click', () => actions.onJumpToVocals());

  refs.scrubSlider.addEventListener('pointerdown', () => actions.onScrubStart());
  refs.scrubSlider.addEventListener('input', () => {
    refs.currentTimeEl.textContent = formatTime(Number.parseFloat(refs.scrubSlider.value));
  });
  refs.scrubSlider.addEventListener('change', () => {
    actions.onScrubCommit(Number.parseFloat(refs.scrubSlider.value));
  });

  refs.guideVocalSlider.addEventListener('input', () => {
    const pct = Number.parseInt(refs.guideVocalSlider.value, 10) || 0;
    refs.guideVocalValueEl.textContent = `${pct}%`;
    actions.onGuideVocalChange(pct / 100);
  });

  refs.modeKaraokeBtn.addEventListener('click', () => actions.onMonitorModeChange('karaoke'));
  refs.modeOriginalBtn.addEventListener('click', () => actions.onMonitorModeChange('original'));
  refs.micToggleBtn.addEventListener('click', () => actions.onToggleMic());
  refs.simSingingBtn.addEventListener('click', () => actions.onToggleSimulatedSinging());
  refs.toggleMelodyBtn.addEventListener('click', () => actions.onToggleMelody());
  refs.toggleScoreBtn.addEventListener('click', () => actions.onToggleScore());
  refs.toggleVideoBgBtn.addEventListener('click', () => actions.onToggleVideoBackground());
  refs.speakerModeBtn.addEventListener('click', () => actions.onToggleSpeakerMode());
  refs.advancedSeparationBtn.addEventListener('click', () => actions.onToggleAdvancedSeparation());
  refs.advancedModelUrlInput.addEventListener('change', () =>
    actions.onAdvancedModelUrlChange(refs.advancedModelUrlInput.value.trim()),
  );
  refs.aiPrecisionSyncBtn.addEventListener('click', () => actions.onToggleAiPrecisionSync());
  refs.aiSyncCurrentBtn.addEventListener('click', () => actions.onResyncCurrentSongNow());
  refs.pitchBackendSwiftF0Btn.addEventListener('click', () => actions.onPitchBackendChange('swiftf0'));
  refs.pitchBackendMpmBtn.addEventListener('click', () => actions.onPitchBackendChange('mpm'));
  refs.octaveBtn.addEventListener('click', () => actions.onToggleOctaveInvariant());
  refs.romanizationBtn.addEventListener('click', () => actions.onToggleRomanization());

  refs.scrimSlider.addEventListener('input', () => {
    const parsed = Number(refs.scrimSlider.value);
    const pct = Number.isFinite(parsed) ? parsed : 90;
    refs.scrimValueEl.textContent = `${pct}%`;
    actions.onScrimOpacityChange(pct / 100);
  });

  refs.micLatencyDecBtn.addEventListener('click', () => actions.onNudgeMicLatencyMs(-10));
  refs.micLatencyIncBtn.addEventListener('click', () => actions.onNudgeMicLatencyMs(10));
  refs.micLatencyResetBtn.addEventListener('click', () => actions.onSetMicLatencyMs(0));
  refs.micLatencySlider.addEventListener('input', () => {
    const val = Number(refs.micLatencySlider.value);
    if (Number.isFinite(val)) actions.onSetMicLatencyMs(val);
  });

  refs.lyricOffsetDecBtn.addEventListener('click', () => actions.onNudgeLyricOffsetMs(-100));
  refs.lyricOffsetIncBtn.addEventListener('click', () => actions.onNudgeLyricOffsetMs(100));
  refs.lyricOffsetResetBtn.addEventListener('click', () => actions.onSetLyricOffsetMs(0));
  refs.lyricOffsetSlider.addEventListener('input', () => {
    const val = Number(refs.lyricOffsetSlider.value);
    if (Number.isFinite(val)) actions.onSetLyricOffsetMs(val);
  });
  refs.melodyClaritySlider.addEventListener('input', () => {
    const val = Number(refs.melodyClaritySlider.value);
    if (!Number.isFinite(val)) return;
    refs.melodyClarityValueEl.textContent = val.toFixed(2);
    actions.onMelodyClarityChange(val);
  });

  refs.openLyricsBtn.addEventListener('click', () => actions.onOpenLyricsModal());
  refs.captureStep2Btn.addEventListener('click', () => actions.onOpenLyricsModal());
  refs.openCacheBtn.addEventListener('click', () => actions.onOpenCacheModal());
  refs.settingsBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    actions.onToggleSettings();
  });
  refs.replayTutorialBtn.addEventListener('click', () => actions.onReplayTutorial());
  refs.micPromptEnableBtn.addEventListener('click', () => actions.onMicPromptEnable());
  refs.micPromptDismissBtn.addEventListener('click', () => actions.onMicPromptDismiss());
  refs.lyricsPromptGenerateBtn.addEventListener('click', () => actions.onLyricsPromptGenerate());
  refs.lyricsPromptChooseBtn.addEventListener('click', () => actions.onLyricsPromptChoose());
  refs.lyricsPromptKeepBtn.addEventListener('click', () => actions.onLyricsPromptKeep());
  refs.captureSaveBtn.addEventListener('click', () => actions.onCaptureSave());
  refs.captureCancelBtn.addEventListener('click', () => actions.onCaptureCancel());
}
