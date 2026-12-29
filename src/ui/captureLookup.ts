/**
 * Fast sub-second YouTube metadata, LRCLIB + SponsorBlock lyrics, and OPFS cache
 * resolution helper used by `RollingCaptureController`.
 */

import {
  SongOpfsCache,
  fetchYouTubeOEmbed,
  parseYouTubeUrl,
  type CachedSongData,
  type ParsedAudioTags,
  type TrackAudioBuffers,
} from '../audio';
import {
  cleanAudioFilename,
  cleanChannelName,
  cleanYouTubeTitle,
  detectScriptLanguageHint,
  lookupLyrics,
} from '../lyrics';
import type {
  LyricMatchCandidate,
  LyricMatchConfidence,
  LyricsTrack,
  SongMetadata,
  YouTubeVideoRef,
} from '../types/karaoke';

/** Result of resolving a pasted YouTube URL before launching tab capture. */
export interface ResolvedYouTubeLookup {
  readonly ref: YouTubeVideoRef;
  readonly metadata: SongMetadata;
  readonly lyrics: LyricsTrack;
  readonly lyricConfidence: LyricMatchConfidence;
  readonly lyricCandidates: readonly LyricMatchCandidate[];
  readonly cached: CachedSongData | null;
  readonly sponsorBlockNote?: string;
}

/** Result of resolving YouTube oEmbed metadata + LRCLIB/SponsorBlock lyrics. */
export interface ResolvedMetadataAndLyrics {
  readonly metadata: SongMetadata;
  readonly lyrics: LyricsTrack;
  readonly lyricConfidence: LyricMatchConfidence;
  readonly lyricCandidates: readonly LyricMatchCandidate[];
  readonly sponsorBlockNote?: string;
}

/**
 * Fetch YouTube oEmbed metadata + LRCLIB/SponsorBlock synced lyrics for a parsed `YouTubeVideoRef`.
 * Designed to run in parallel with `RollingTabCapture.start()` without blocking user-activation.
 */
export async function resolveYouTubeMetadataAndLyrics(
  ref: YouTubeVideoRef,
  fallbackDurationSec = 210,
  knownDurationSec?: number,
): Promise<ResolvedMetadataAndLyrics> {
  const oembed = await fetchYouTubeOEmbed(ref.videoId);

  const cleaned = oembed
    ? cleanYouTubeTitle(oembed.title, oembed.authorName)
    : { artist: '', title: `YouTube (${ref.videoId})` };
  const channelArtist = cleanChannelName(oembed?.authorName).name;
  const artist = cleaned.artist || channelArtist || 'YouTube Artist';
  const title = cleaned.title || `YouTube (${ref.videoId})`;

  const lyricsLookup = await lookupLyrics({
    artist,
    title,
    youtubeTitle: oembed?.title,
    youtubeChannel: oembed?.authorName,
    youtubeVideoId: ref.videoId,
    ...(knownDurationSec && knownDurationSec > 0 ? { durationSec: knownDurationSec } : {}),
  });

  const sampleText = lyricsLookup.track.lines.map((l) => l.text).join(' ') || title;
  const metadata: SongMetadata = {
    id: ref.videoId,
    title,
    artist,
    language: detectScriptLanguageHint(sampleText),
    durationSec: fallbackDurationSec,
    youtubeVideoId: ref.videoId,
    ...(oembed?.title ? { rawTitle: oembed.title } : {}),
    ...(oembed?.authorName ? { channelName: oembed.authorName } : {}),
    thumbnailUrl: oembed?.thumbnailUrl ?? `https://i.ytimg.com/vi/${ref.videoId}/hqdefault.jpg`,
  };

  // SponsorBlock intro offset (if any) is already applied silently inside `lyricsLookup.track`.
  return {
    metadata,
    lyrics: lyricsLookup.track,
    lyricConfidence: lyricsLookup.confidence,
    lyricCandidates: lyricsLookup.candidates,
  };
}

/** Input descriptor for resolving local audio file metadata & LRCLIB lyrics (no SponsorBlock). */
export interface LocalAudioLookupInput {
  readonly songId: string;
  readonly fileName: string;
  readonly durationSec: number;
  readonly id3: ParsedAudioTags;
}

/**
 * Resolve clean display metadata + LRCLIB synced lyrics for a locally uploaded audio file.
 * Prefers embedded ID3 tags and falls back to `cleanAudioFilename(fileName)`.
 * Never queries SponsorBlock since local audio has no YouTube video ID.
 */
export async function resolveLocalAudioMetadataAndLyrics(
  input: LocalAudioLookupInput,
): Promise<ResolvedMetadataAndLyrics> {
  const cleaned = cleanAudioFilename(input.fileName);
  const queryArtist = input.id3.artist?.trim() || cleaned.artist;
  const title = input.id3.title?.trim() || cleaned.title || input.fileName.trim() || 'Local Audio';
  const displayArtist = queryArtist || 'Local Audio';

  const lyricsLookup = await lookupLyrics({
    artist: queryArtist,
    title,
    ...(input.durationSec > 0 ? { durationSec: input.durationSec } : {}),
  });

  const sampleText = lyricsLookup.track.lines.map((l) => l.text).join(' ') || title;
  const metadata: SongMetadata = {
    id: input.songId,
    title,
    artist: displayArtist,
    language: detectScriptLanguageHint(sampleText),
    durationSec: input.durationSec,
    ...(input.id3.artworkDataUrl ? { thumbnailUrl: input.id3.artworkDataUrl } : {}),
  };

  return {
    metadata,
    lyrics: lyricsLookup.track,
    lyricConfidence: lyricsLookup.confidence,
    lyricCandidates: lyricsLookup.candidates,
  };
}

/**
 * Parse a YouTube URL, fetch oEmbed + OPFS cache + LRCLIB/SponsorBlock lyrics,
 * and return normalized `SongMetadata` alongside any instant-replay cache hit.
 */
export async function resolveYouTubeTrack(
  rawInput: string,
  cache: SongOpfsCache,
): Promise<ResolvedYouTubeLookup | null> {
  const ref = parseYouTubeUrl(rawInput);
  if (!ref) return null;

  const [cached, resolved] = await Promise.all([
    cache.loadSong(ref.videoId),
    resolveYouTubeMetadataAndLyrics(ref),
  ]);

  const metadata: SongMetadata = cached
    ? { ...resolved.metadata, durationSec: cached.entry.durationSec }
    : resolved.metadata;

  return {
    ref,
    metadata,
    lyrics: cached?.lyrics ?? resolved.lyrics,
    lyricConfidence: cached?.lyrics ? 'high' : resolved.lyricConfidence,
    lyricCandidates: resolved.lyricCandidates,
    cached,
    ...(resolved.sponsorBlockNote ? { sponsorBlockNote: resolved.sponsorBlockNote } : {}),
  };
}

/** Convert stereo Float32 OPFS PCM arrays into Web Audio `TrackAudioBuffers`. */
export async function materializeCachedBuffers(cached: CachedSongData): Promise<TrackAudioBuffers> {
  const ctx = new AudioContext({ latencyHint: 'interactive' });
  try {
    const length = Math.max(1, cached.instrumentalLeft.length);
    const instrumental = ctx.createBuffer(2, length, cached.sampleRate);
    instrumental.getChannelData(0).set(cached.instrumentalLeft);
    instrumental.getChannelData(1).set(cached.instrumentalRight);

    const vocals = ctx.createBuffer(2, length, cached.sampleRate);
    vocals.getChannelData(0).set(cached.vocalLeft);
    vocals.getChannelData(1).set(cached.vocalRight);
    return { instrumental, vocals };
  } finally {
    await ctx.close().catch(() => undefined);
  }
}
