/**
 * Public barrel exports for the `src/audio/` feature module.
 */

export {
  YT_PLAYER_STATE,
  YouTubeBackgroundPlayer,
  fetchYouTubeOEmbed,
  mapYouTubePlayerState,
  parseYouTubeTimestamp,
  parseYouTubeUrl,
  shouldSeekVideoForDrift,
} from './youtube';
export type {
  BackgroundPlayerOptions,
  LoadVideoOptions,
  YouTubeOEmbedMetadata,
} from './youtube';

export {
  RollingTabCapture,
  isTabAudioCaptureSupported,
  openYouTubeCapturePopup,
} from './tabCapture';
export type { RollingTabCaptureOptions, TabCaptureMode } from './tabCapture';

export {
  OverlapAddStitcher,
  createCrossfadeWindow,
  downsampleStereoTo16kMono,
} from './overlapAdd';
export type { StitchedStereoSlice } from './overlapAdd';

export { ChunkSeparator, isWebGpuAvailable, separateMidSideChunk } from './separator';
export type { SeparatorInitOptions, SeparatorStatus } from './separator';
export type { SeparationWorkerRequest, SeparationWorkerResponse } from './separation.worker';

export { SongOpfsCache, buildCacheKey } from './opfsCache';
export type { CachedSongData, CachedSongSaveInput } from './opfsCache';

export { KaraokePlaybackEngine } from './playbackEngine';
export type {
  PlaybackMonitorMode,
  StreamingModeOptions,
  TrackAudioBuffers,
  TrackAudioUrls,
} from './playbackEngine';
