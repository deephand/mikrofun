/**
 * YouTube URL parsing, CORS-friendly oEmbed metadata lookup, and muted
 * background IFrame player synchronized to the Web Audio master clock.
 *
 * Why YouTube is strictly a slaved visual backdrop:
 * YouTube's IFrame Player API does not expose raw PCM audio, and `getCurrentTime()`
 * polls coarsely (~100-250 ms jitter). Therefore Web Audio drives the karaoke
 * clock, and we only seek the muted YouTube video when drift exceeds 150 ms.
 */

import type { YouTubePlaybackStatus, YouTubeVideoRef } from '../types/karaoke';

const VIDEO_ID_REGEX = /^[A-Za-z0-9_-]{11}$/;
const DEFAULT_DRIFT_THRESHOLD_SEC = 0.15;

/** Subset of YouTube oEmbed metadata returned without authentication or CORS proxy. */
export interface YouTubeOEmbedMetadata {
  readonly title: string;
  readonly authorName: string;
  readonly thumbnailUrl: string;
}

/** YouTube IFrame player state constants from the official IFrame Player API. */
export const YT_PLAYER_STATE = {
  UNSTARTED: -1,
  ENDED: 0,
  PLAYING: 1,
  PAUSED: 2,
  BUFFERING: 3,
  CUED: 5,
} as const;

/**
 * Map a raw YouTube IFrame Player API numeric state code to a typed `YouTubePlaybackStatus`.
 */
export function mapYouTubePlayerState(stateCode: number): YouTubePlaybackStatus {
  switch (stateCode) {
    case YT_PLAYER_STATE.UNSTARTED:
    case YT_PLAYER_STATE.CUED:
      return 'loading';
    case YT_PLAYER_STATE.ENDED:
      return 'ended';
    case YT_PLAYER_STATE.PLAYING:
      return 'playing';
    case YT_PLAYER_STATE.PAUSED:
      return 'paused';
    case YT_PLAYER_STATE.BUFFERING:
      return 'buffering';
    default:
      return 'idle';
  }
}

interface YouTubeIFramePlayer {
  playVideo(): void;
  pauseVideo(): void;
  seekTo(seconds: number, allowSeekAhead: boolean): void;
  mute(): void;
  unMute(): void;
  getCurrentTime(): number;
  getDuration(): number;
  getPlayerState(): number;
  getVideoData?(): { video_id?: string };
  loadVideoById(options: { videoId: string; startSeconds?: number }): void;
  cueVideoById?(options: { videoId: string; startSeconds?: number }): void;
  destroy(): void;
}

interface YouTubeNamespace {
  Player: new (
    element: HTMLElement | string,
    config: {
      videoId: string;
      playerVars: Record<string, string | number>;
      events?: {
        onReady?: () => void;
        onStateChange?: (event: { data: number }) => void;
        onError?: (event: { data: number }) => void;
      };
    }
  ) => YouTubeIFramePlayer;
}

interface WindowWithYouTube extends Window {
  YT?: YouTubeNamespace;
  onYouTubeIframeAPIReady?: () => void;
}

/**
 * Parse a YouTube timestamp string (`"90"`, `"90s"`, `"1m30s"`, `"1h2m3s"`) into seconds.
 */
export function parseYouTubeTimestamp(raw: string | null): number | undefined {
  if (!raw) {
    return undefined;
  }
  const trimmed = raw.trim().toLowerCase();
  if (/^\d+$/.test(trimmed)) {
    return Number.parseInt(trimmed, 10);
  }
  const match = /^(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s?)?$/.exec(trimmed);
  if (!match) {
    return undefined;
  }
  const hours = match[1] ? Number.parseInt(match[1], 10) : 0;
  const minutes = match[2] ? Number.parseInt(match[2], 10) : 0;
  const seconds = match[3] ? Number.parseInt(match[3], 10) : 0;
  const total = hours * 3600 + minutes * 60 + seconds;
  return total > 0 ? total : undefined;
}

function isValidVideoId(candidate: string | null | undefined): candidate is string {
  return typeof candidate === 'string' && VIDEO_ID_REGEX.test(candidate);
}

function extractVideoIdFromUrl(parsed: URL): string | null {
  const host = parsed.hostname.toLowerCase().replace(/^www\./, '');
  const segments = parsed.pathname.split('/').filter(Boolean);

  if (host === 'youtu.be') {
    const first = segments[0];
    return isValidVideoId(first) ? first : null;
  }

  const isYouTubeDomain =
    host === 'youtube.com' ||
    host === 'm.youtube.com' ||
    host === 'music.youtube.com' ||
    host === 'youtube-nocookie.com';

  if (!isYouTubeDomain) {
    return null;
  }

  const queryId = parsed.searchParams.get('v');
  if (isValidVideoId(queryId)) {
    return queryId;
  }

  const prefix = segments[0];
  const second = segments[1];
  if ((prefix === 'shorts' || prefix === 'embed' || prefix === 'live') && isValidVideoId(second)) {
    return second;
  }

  return null;
}

/**
 * Parse a YouTube URL (watch, short, embed, music.youtube, youtu.be) or raw 11-char video ID.
 */
export function parseYouTubeUrl(input: string): YouTubeVideoRef | null {
  const trimmed = input.trim();
  if (!trimmed) {
    return null;
  }

  if (isValidVideoId(trimmed)) {
    return {
      videoId: trimmed,
      url: `https://www.youtube.com/watch?v=${trimmed}`,
    };
  }

  let parsed: URL;
  try {
    const withScheme = /^https?:\/\//i.test(trimmed) ? trimmed : `https://${trimmed}`;
    parsed = new URL(withScheme);
  } catch {
    return null;
  }

  const videoId = extractVideoIdFromUrl(parsed);
  if (!videoId) {
    return null;
  }

  const startSeconds =
    parseYouTubeTimestamp(parsed.searchParams.get('t')) ??
    parseYouTubeTimestamp(parsed.searchParams.get('start'));

  return {
    videoId,
    url: `https://www.youtube.com/watch?v=${videoId}`,
    ...(startSeconds !== undefined ? { startSeconds } : {}),
  };
}

/**
 * Fetch public YouTube title, author, and thumbnail via YouTube's CORS-enabled oEmbed endpoint.
 */
export async function fetchYouTubeOEmbed(
  videoId: string,
  fetchImpl: typeof fetch = fetch
): Promise<YouTubeOEmbedMetadata | null> {
  if (!isValidVideoId(videoId)) {
    return null;
  }
  const watchUrl = encodeURIComponent(`https://www.youtube.com/watch?v=${videoId}`);
  const endpoint = `https://www.youtube.com/oembed?format=json&url=${watchUrl}`;

  try {
    const response = await fetchImpl(endpoint);
    if (!response.ok) {
      return null;
    }
    const payload: unknown = await response.json();
    if (typeof payload !== 'object' || payload === null) {
      return null;
    }
    const record = payload as Record<string, unknown>;
    const title = typeof record['title'] === 'string' ? record['title'] : '';
    const authorName = typeof record['author_name'] === 'string' ? record['author_name'] : '';
    const thumbnailUrl =
      typeof record['thumbnail_url'] === 'string'
        ? record['thumbnail_url']
        : `https://i.ytimg.com/vi/${videoId}/hqdefault.jpg`;

    if (!title) {
      return null;
    }
    return { title, authorName, thumbnailUrl };
  } catch {
    return null;
  }
}

/**
 * Pure drift decision helper: only seek the muted video when drift exceeds the deadband
 * (default 150 ms) so minor IFrame polling jitter never causes visual micro-stutters.
 */
export function shouldSeekVideoForDrift(
  masterTimeSec: number,
  videoTimeSec: number,
  driftThresholdSec: number = DEFAULT_DRIFT_THRESHOLD_SEC
): boolean {
  if (!Number.isFinite(masterTimeSec) || !Number.isFinite(videoTimeSec)) {
    return false;
  }
  return Math.abs(masterTimeSec - videoTimeSec) > driftThresholdSec;
}

let iframeApiPromise: Promise<YouTubeNamespace> | null = null;

function loadYouTubeIframeApi(): Promise<YouTubeNamespace> {
  if (typeof window === 'undefined' || typeof document === 'undefined') {
    return Promise.reject(new Error('YouTube IFrame API requires a browser DOM environment.'));
  }
  const win = window as WindowWithYouTube;
  if (win.YT && typeof win.YT.Player === 'function') {
    return Promise.resolve(win.YT);
  }
  if (iframeApiPromise) {
    return iframeApiPromise;
  }

  iframeApiPromise = new Promise<YouTubeNamespace>((resolve, reject) => {
    const previousReady = win.onYouTubeIframeAPIReady;
    win.onYouTubeIframeAPIReady = () => {
      previousReady?.();
      if (win.YT) {
        resolve(win.YT);
      } else {
        reject(new Error('YouTube IFrame API ready callback fired without window.YT.'));
      }
    };

    const script = document.createElement('script');
    script.src = 'https://www.youtube.com/iframe_api';
    script.async = true;
    script.onerror = () => {
      iframeApiPromise = null;
      reject(new Error('Failed to load YouTube IFrame API script.'));
    };
    document.head.appendChild(script);
  });

  return iframeApiPromise;
}

export interface BackgroundPlayerOptions {
  readonly driftThresholdSec?: number;
  readonly onStateChange?: (state: number) => void;
  readonly onStatusChange?: (status: YouTubePlaybackStatus) => void;
  readonly onError?: (code: number) => void;
}

export interface LoadVideoOptions {
  /** Whether to start playing immediately once loaded/ready (default: `false` on `mount`, `true` on `loadVideo`). */
  readonly autoplay?: boolean;
  /** Whether the YouTube player should be muted (default: `true` for karaoke backdrop; `false` for single-tab capture). */
  readonly muted?: boolean;
}

/**
 * Muted (or single-tab capture unmuted) YouTube IFrame video backdrop synchronized
 * to the Web Audio master clock.
 */
export class YouTubeBackgroundPlayer {
  private player: YouTubeIFramePlayer | null = null;
  private ready = false;
  private expectedVideoId: string | null = null;
  private lastPlayerState: number = YT_PLAYER_STATE.UNSTARTED;
  private playbackStatus: YouTubePlaybackStatus = 'idle';
  private desiredMuted = true;
  private readonly driftThresholdSec: number;
  private readonly onStateChange?: (state: number) => void;
  private readonly onStatusChange?: (status: YouTubePlaybackStatus) => void;
  private readonly onError?: (code: number) => void;

  constructor(options: BackgroundPlayerOptions = {}) {
    this.driftThresholdSec = options.driftThresholdSec ?? DEFAULT_DRIFT_THRESHOLD_SEC;
    this.onStateChange = options.onStateChange;
    this.onStatusChange = options.onStatusChange;
    this.onError = options.onError;
  }

  /** Return the latest typed YouTube playback status. */
  getPlaybackStatus(): YouTubePlaybackStatus {
    return this.playbackStatus;
  }

  /** Return the current video duration in seconds (or `0` when unknown/unmounted). */
  getDurationSec(): number {
    if (!this.ready || !this.player) {
      return 0;
    }
    const duration = this.player.getDuration();
    return Number.isFinite(duration) && duration > 0 ? duration : 0;
  }

  /**
   * Mount a chromeless YouTube IFrame inside `container` for the given video ID.
   * Defaults to `muted: true, autoplay: false` so existing karaoke backdrop callers
   * remain 100% backwards-compatible.
   */
  async mount(
    container: HTMLElement,
    videoId: string,
    startSeconds = 0,
    options: LoadVideoOptions = {}
  ): Promise<void> {
    this.destroy();
    const muted = options.muted ?? true;
    const autoplay = options.autoplay ?? false;
    this.expectedVideoId = videoId;
    this.desiredMuted = muted;
    this.emitStatus('loading');

    let yt: YouTubeNamespace;
    try {
      yt = await loadYouTubeIframeApi();
    } catch (error) {
      this.emitStatus('error');
      throw error;
    }

    await new Promise<void>((resolve) => {
      this.player = new yt.Player(container, {
        videoId,
        playerVars: {
          mute: muted ? 1 : 0,
          ...(autoplay ? { autoplay: 1 } : {}),
          controls: 0,
          playsinline: 1,
          modestbranding: 1,
          rel: 0,
          disablekb: 1,
          iv_load_policy: 3,
          start: Math.max(0, Math.floor(startSeconds)),
        },
        events: {
          onReady: () => {
            this.ready = true;
            if (this.desiredMuted) {
              this.player?.mute();
            } else {
              this.player?.unMute();
            }
            if (autoplay) {
              this.player?.playVideo();
            }
            resolve();
          },
          onStateChange: (event) => {
            this.lastPlayerState = event.data;
            this.onStateChange?.(event.data);
            this.emitStatus(mapYouTubePlayerState(event.data));
          },
          onError: (event) => {
            this.emitStatus('error');
            this.onError?.(event.data);
          },
        },
      });
    });
  }

  /**
   * Load a new video into an already-mounted YouTube IFrame player.
   * Defaults to `muted: true` (keeping existing callers silent unless `muted: false`
   * is explicitly requested for single-tab capture) and `autoplay: true`.
   */
  loadVideo(videoId: string, startSeconds = 0, options: LoadVideoOptions = {}): void {
    const muted = options.muted ?? true;
    const autoplay = options.autoplay ?? true;
    this.expectedVideoId = videoId;
    this.desiredMuted = muted;
    this.emitStatus('loading');

    if (!this.ready || !this.player) {
      return;
    }

    if (muted) {
      this.player.mute();
    } else {
      this.player.unMute();
    }

    const clampedStart = Math.max(0, startSeconds);
    const loadOpts: { videoId: string; startSeconds?: number } =
      clampedStart > 0 ? { videoId, startSeconds: clampedStart } : { videoId };

    if (!autoplay && typeof this.player.cueVideoById === 'function') {
      this.player.cueVideoById(loadOpts);
      return;
    }

    this.player.loadVideoById(loadOpts);
    if (!autoplay) {
      this.player.pauseVideo();
    }
  }

  /**
   * Detect when YouTube is unstarted, buffering, or playing a preroll ad
   * (where `getVideoData().video_id` differs from the expected song ID),
   * signaling the UI to dim smoothly to the fallback gradient backdrop.
   */
  isAdOrUnsynced(): boolean {
    if (!this.ready || !this.player) {
      return true;
    }
    if (
      this.lastPlayerState === YT_PLAYER_STATE.UNSTARTED ||
      this.lastPlayerState === YT_PLAYER_STATE.CUED ||
      this.lastPlayerState === YT_PLAYER_STATE.BUFFERING
    ) {
      return true;
    }
    const activeId = this.player.getVideoData?.()?.video_id;
    if (this.expectedVideoId && activeId && activeId !== this.expectedVideoId) {
      return true;
    }
    return false;
  }

  /**
   * Slave the muted video playhead to the Web Audio master clock.
   * Returns `true` if a corrective `seekTo` was issued.
   */
  syncToMasterClock(masterTimeSec: number): boolean {
    if (!this.ready || !this.player || this.isAdOrUnsynced()) {
      return false;
    }
    const videoTime = this.player.getCurrentTime();
    if (!shouldSeekVideoForDrift(masterTimeSec, videoTime, this.driftThresholdSec)) {
      return false;
    }
    this.player.seekTo(Math.max(0, masterTimeSec), true);
    return true;
  }

  /** Mute the embedded YouTube player (used during karaoke playback). */
  mute(): void {
    this.desiredMuted = true;
    if (this.ready && this.player) {
      this.player.mute();
    }
  }

  /**
   * Unmute the embedded YouTube player (used during single-tab capture while
   * Chrome's `suppressLocalAudioPlayback: true` silences speaker output).
   */
  unmute(): void {
    this.desiredMuted = false;
    if (this.ready && this.player) {
      this.player.unMute();
    }
  }

  /** Seek the embedded YouTube player to a specific timestamp in seconds. */
  seekTo(seconds: number): void {
    if (this.ready && this.player) {
      this.player.seekTo(Math.max(0, seconds), true);
    }
  }

  play(): void {
    if (this.ready && this.player) {
      if (this.desiredMuted) {
        this.player.mute();
      } else {
        this.player.unMute();
      }
      this.player.playVideo();
    }
  }

  pause(): void {
    if (this.ready && this.player) {
      this.player.pauseVideo();
    }
  }

  destroy(): void {
    if (this.player) {
      try {
        this.player.destroy();
      } catch {
        // Ignore teardown errors if the container was already removed from the DOM.
      }
      this.player = null;
    }
    this.ready = false;
    this.expectedVideoId = null;
    this.lastPlayerState = YT_PLAYER_STATE.UNSTARTED;
    this.playbackStatus = 'idle';
    this.desiredMuted = true;
  }

  private emitStatus(status: YouTubePlaybackStatus): void {
    if (this.playbackStatus === status) {
      return;
    }
    this.playbackStatus = status;
    this.onStatusChange?.(status);
  }
}
