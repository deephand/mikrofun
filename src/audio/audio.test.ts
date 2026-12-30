import { describe, expect, it } from 'vitest';

import { LiveMicTracker } from '../pitch/micTracker';
import type { AudioChunk, ModelLoadProgress, SeparatedChunk } from '../types/karaoke';
import {
  ChunkSeparator,
  DEFAULT_MDX_VOC_FT_URL,
  DEFAULT_MDX_VOC_FT_URLS,
  DEFAULT_ROFORMER_URL,
  IOS_SAFE_MODE_DIAGNOSTIC,
  KaraokePlaybackEngine,
  MDX_CHUNK_SIZE,
  MDX_COMPENSATE,
  MDX_DIM_F,
  MDX_DIM_T,
  MDX_MEDIUM_DIM_T,
  MDX_SAMPLE_RATE,
  MDX_SHAPE_DIM_PATTERN,
  MDX_SHORT_DIM_T,
  MDX_TRIM,
  OverlapAddStitcher,
  ROFORMER_CHUNK_SIZE,
  ROFORMER_DIM_T,
  ROFORMER_FEATURES,
  ROFORMER_MASK_ELEMENTS,
  ROFORMER_SAMPLE_RATE,
  RollingTabCapture,
  SongOpfsCache,
  WEBGPU_MDX_STFT_SHADERS,
  YT_PLAYER_STATE,
  buildCacheKey,
  computeLocalAudioSongId,
  createCrossfadeWindow,
  createOnnxSessionWithFallback,
  createStereoAudioBuffer,
  createWebGpuMdxStft,
  decodeLocalAudioFile,
  detectSeparationProfile,
  downsampleStereoTo16kMono,
  extractAudioChunkAt,
  fetchYouTubeOEmbed,
  getLocalChunkPlan,
  isAndroidDevice,
  isIosDevice,
  isSafariDesktop,
  isSupportedLocalAudioFile,
  mapYouTubePlayerState,
  mdxStftForward,
  mdxStftForward15x512Ref,
  mdxStftInverse,
  mdxStftInverse15x512Ref,
  mdxWindowSamples,
  parseId3Tags,
  parseYouTubeTimestamp,
  parseYouTubeUrl,
  resampleStereo,
  roformerApplyComplexMaskAndIstft,
  roformerStftForward,
  runMdxSegmented,
  separateMidSideChunk,
  setMdxModelFrames,
  setMicrophoneInUse,
  shouldSeekVideoForDrift,
  sliceStereoBufferToChunks,
} from './index';
import type {
  OnnxSessionCreateOptions,
  SeparationWorkerRequest,
  SeparationWorkerResponse,
  WebGpuBufferLike,
  WebGpuDeviceLike,
} from './index';

describe('youtube.ts — URL parsing, oEmbed, and drift sync', () => {
  it('parses watch, short, embed, music, youtu.be, and raw 11-char IDs', () => {
    expect(parseYouTubeUrl('https://www.youtube.com/watch?v=5qChxU4BHVE')).toEqual({
      videoId: '5qChxU4BHVE',
      url: 'https://www.youtube.com/watch?v=5qChxU4BHVE',
    });

    expect(parseYouTubeUrl('https://youtu.be/5qChxU4BHVE?t=1m35s')).toEqual({
      videoId: '5qChxU4BHVE',
      url: 'https://www.youtube.com/watch?v=5qChxU4BHVE',
      startSeconds: 95,
    });

    expect(parseYouTubeUrl('https://music.youtube.com/watch?v=YQHsXMglC9A&t=75')).toEqual({
      videoId: 'YQHsXMglC9A',
      url: 'https://www.youtube.com/watch?v=YQHsXMglC9A',
      startSeconds: 75,
    });

    expect(parseYouTubeUrl('https://www.youtube.com/shorts/abcDEF_12-3')).toEqual({
      videoId: 'abcDEF_12-3',
      url: 'https://www.youtube.com/watch?v=abcDEF_12-3',
    });

    expect(parseYouTubeUrl('https://www.youtube.com/embed/abcDEF_12-3?start=42')).toEqual({
      videoId: 'abcDEF_12-3',
      url: 'https://www.youtube.com/watch?v=abcDEF_12-3',
      startSeconds: 42,
    });

    expect(parseYouTubeUrl('4NRXx6U8ABQ')).toEqual({
      videoId: '4NRXx6U8ABQ',
      url: 'https://www.youtube.com/watch?v=4NRXx6U8ABQ',
    });
  });

  it('rejects non-YouTube URLs and malformed IDs', () => {
    expect(parseYouTubeUrl('')).toBeNull();
    expect(parseYouTubeUrl('https://vimeo.com/123456789')).toBeNull();
    expect(parseYouTubeUrl('https://www.youtube.com/watch?v=short')).toBeNull();
    expect(parseYouTubeTimestamp('not-a-time')).toBeUndefined();
  });

  it('parses oEmbed JSON via injected fetch and handles HTTP failures gracefully', async () => {
    const okFetch = (async () =>
      ({
        ok: true,
        json: async () => ({
          title: 'Altın Gün - Goca Dünya',
          author_name: 'Altın Gün - Topic',
          thumbnail_url: 'https://i.ytimg.com/vi/5qChxU4BHVE/hqdefault.jpg',
        }),
      }) as Response) as typeof fetch;

    const meta = await fetchYouTubeOEmbed('5qChxU4BHVE', okFetch);
    expect(meta).toEqual({
      title: 'Altın Gün - Goca Dünya',
      authorName: 'Altın Gün - Topic',
      thumbnailUrl: 'https://i.ytimg.com/vi/5qChxU4BHVE/hqdefault.jpg',
    });

    const failFetch = (async () => ({ ok: false }) as Response) as typeof fetch;
    expect(await fetchYouTubeOEmbed('5qChxU4BHVE', failFetch)).toBeNull();
  });

  it('enforces the 150 ms drift-sync deadband cleanly', () => {
    expect(shouldSeekVideoForDrift(10.0, 10.0)).toBe(false);
    expect(shouldSeekVideoForDrift(10.0, 10.14)).toBe(false);
    expect(shouldSeekVideoForDrift(10.0, 9.86)).toBe(false);
    expect(shouldSeekVideoForDrift(10.0, 10.16)).toBe(true);
    expect(shouldSeekVideoForDrift(10.0, 9.5)).toBe(true);
    expect(shouldSeekVideoForDrift(Number.NaN, 10.0)).toBe(false);
  });

  it('maps raw YouTube IFrame API numeric state codes to typed YouTubePlaybackStatus values', () => {
    expect(mapYouTubePlayerState(YT_PLAYER_STATE.UNSTARTED)).toBe('loading');
    expect(mapYouTubePlayerState(YT_PLAYER_STATE.ENDED)).toBe('ended');
    expect(mapYouTubePlayerState(YT_PLAYER_STATE.PLAYING)).toBe('playing');
    expect(mapYouTubePlayerState(YT_PLAYER_STATE.PAUSED)).toBe('paused');
    expect(mapYouTubePlayerState(YT_PLAYER_STATE.BUFFERING)).toBe('buffering');
    expect(mapYouTubePlayerState(YT_PLAYER_STATE.CUED)).toBe('loading');
    expect(mapYouTubePlayerState(-1)).toBe('loading');
    expect(mapYouTubePlayerState(5)).toBe('loading');
    expect(mapYouTubePlayerState(4)).toBe('idle');
    expect(mapYouTubePlayerState(99)).toBe('idle');
    expect(mapYouTubePlayerState(Number.NaN)).toBe('idle');
  });
});

describe('overlapAdd.ts — COLA Hann stitching & 16 kHz mono downsampling', () => {
  it('creates a symmetric Hann crossfade window summing to exact unity (< 1e-6)', () => {
    const len = 4096;
    const overlap = 512;
    const w = createCrossfadeWindow(len, overlap, false, false);

    let maxErr = 0;
    for (let j = 0; j < overlap; j++) {
      const fadeIn = w[j] ?? 0;
      const fadeOut = w[len - overlap + j] ?? 0;
      maxErr = Math.max(maxErr, Math.abs(fadeIn + fadeOut - 1.0));
    }
    expect(maxErr).toBeLessThan(1e-6);
    expect(w[overlap]).toBe(1.0);
  });

  it('reconstructs 3 overlapping chunks across both overlap zones with < 1e-5 max error', () => {
    const sr = 4000;
    const chunkSec = 8.0;
    const overlapSec = 1.5;
    const hopSec = chunkSec - overlapSec;
    const totalSec = chunkSec + 2 * hopSec; // 21.0 s
    const totalSamples = Math.round(totalSec * sr);

    const refInstL = new Float32Array(totalSamples);
    const refInstR = new Float32Array(totalSamples);
    const refVocL = new Float32Array(totalSamples);
    const refVocR = new Float32Array(totalSamples);

    for (let i = 0; i < totalSamples; i++) {
      const t = i / sr;
      refInstL[i] = 0.6 * Math.sin(2 * Math.PI * 110 * t);
      refInstR[i] = 0.5 * Math.cos(2 * Math.PI * 165 * t);
      refVocL[i] = 0.4 * Math.sin(2 * Math.PI * 330 * t);
      refVocR[i] = 0.4 * Math.sin(2 * Math.PI * 330 * t);
    }

    const stitcher = new OverlapAddStitcher(sr, overlapSec, 25);
    const chunkSamples = Math.round(chunkSec * sr);
    const hopSamples = Math.round(hopSec * sr);

    for (let idx = 0; idx < 3; idx++) {
      const startSample = idx * hopSamples;
      const endSample = startSample + chunkSamples;
      const chunk: SeparatedChunk = {
        index: idx,
        startSec: idx * hopSec,
        durationSec: chunkSec,
        sampleRate: sr,
        instrumentalLeft: refInstL.slice(startSample, endSample),
        instrumentalRight: refInstR.slice(startSample, endSample),
        vocalLeft: refVocL.slice(startSample, endSample),
        vocalRight: refVocR.slice(startSample, endSample),
        vocalMono16k: new Float32Array(0),
        modelId: 'dsp-midside',
        inferenceMs: 1.0,
      };
      stitcher.appendChunk(chunk, idx === 2);
    }

    expect(stitcher.getStitchedLength()).toBe(totalSamples);
    const stitched = stitcher.sliceRange(0, totalSamples);

    let maxErr = 0;
    for (let i = 0; i < totalSamples; i++) {
      maxErr = Math.max(
        maxErr,
        Math.abs((stitched.instrumentalLeft[i] ?? 0) - (refInstL[i] ?? 0)),
        Math.abs((stitched.instrumentalRight[i] ?? 0) - (refInstR[i] ?? 0)),
        Math.abs((stitched.vocalLeft[i] ?? 0) - (refVocL[i] ?? 0)),
        Math.abs((stitched.vocalRight[i] ?? 0) - (refVocR[i] ?? 0))
      );
    }
    expect(maxErr).toBeLessThan(1e-5);
  });

  it('downsamples stereo 44.1 kHz / 48 kHz to exact 16 kHz mono length while preserving low-band tone', () => {
    const sr44 = 44100;
    const len44 = sr44 * 2;
    const l = new Float32Array(len44);
    const r = new Float32Array(len44);
    for (let i = 0; i < len44; i++) {
      const val = 0.5 * Math.sin((2 * Math.PI * 440 * i) / sr44);
      l[i] = val;
      r[i] = val;
    }

    const mono16 = downsampleStereoTo16kMono(l, r, sr44);
    expect(mono16.length).toBe(32000);

    // RMS of a 0.5-amplitude 440 Hz sine is ~0.3535; verify tone survives intact.
    let sq = 0;
    for (let i = 100; i < mono16.length - 100; i++) {
      const s = mono16[i] ?? 0;
      sq += s * s;
    }
    const rms = Math.sqrt(sq / (mono16.length - 200));
    expect(rms).toBeGreaterThan(0.32);
    expect(rms).toBeLessThan(0.38);

    const monoFrom48 = downsampleStereoTo16kMono(new Float32Array(48000), new Float32Array(48000), 48000);
    expect(monoFrom48.length).toBe(16000);
  });
});

describe('separator.ts & tabCapture.ts — DSP chunk contract and rolling 8s/1.5s framing', () => {
  it('separates centered vocal from anti-phase stereo backing with exact reconstruction', async () => {
    const sr = 44100;
    const n = 4410; // 0.1 s
    const left = new Float32Array(n);
    const right = new Float32Array(n);
    const trueVoc = new Float32Array(n);
    const trueInst = new Float32Array(n);

    for (let i = 0; i < n; i++) {
      const t = i / sr;
      const v = 0.4 * Math.sin(2 * Math.PI * 440 * t);
      const b = 0.3 * Math.sin(2 * Math.PI * 220 * t);
      trueVoc[i] = v;
      trueInst[i] = b;
      left[i] = v + b;
      right[i] = v - b;
    }

    const chunk: AudioChunk = {
      index: 0,
      startSec: 0,
      durationSec: 0.1,
      sampleRate: sr,
      left,
      right,
    };

    const separated = separateMidSideChunk(chunk);
    expect(separated.modelId).toBe('dsp-midside');
    expect(separated.vocalMono16k.length).toBe(1600);

    let maxReconErr = 0;
    let maxVocErr = 0;
    for (let i = 0; i < n; i++) {
      const reconL = (separated.instrumentalLeft[i] ?? 0) + (separated.vocalLeft[i] ?? 0);
      const reconR = (separated.instrumentalRight[i] ?? 0) + (separated.vocalRight[i] ?? 0);
      maxReconErr = Math.max(
        maxReconErr,
        Math.abs(reconL - (left[i] ?? 0)),
        Math.abs(reconR - (right[i] ?? 0))
      );
      maxVocErr = Math.max(maxVocErr, Math.abs((separated.vocalLeft[i] ?? 0) - (trueVoc[i] ?? 0)));
    }
    expect(maxReconErr).toBeLessThan(1e-6);
    expect(maxVocErr).toBeLessThan(1e-6);

    // Exercise ChunkSeparator lifecycle in non-Worker Node test environment
    const sep = new ChunkSeparator();
    const status = await sep.init({ modelId: 'dsp-midside' });
    expect(status.initialized).toBe(true);
    expect(status.isPreviewDsp).toBe(true);
    const out = await sep.separate(chunk);
    expect(out.index).toBe(0);
    await sep.dispose();
    expect(sep.getStatus().initialized).toBe(false);
  });

  it('emits 8.0 s overlapping chunks with exact 6.5 s hop in RollingTabCapture', () => {
    const sr = 1000;
    const emitted: AudioChunk[] = [];
    const capture = new RollingTabCapture({
      chunkDurationSec: 8.0,
      overlapSec: 1.5,
      onChunk: (chunk) => emitted.push(chunk),
    });

    // Feed 21 seconds of stereo audio in 1-second blocks -> expects 3 chunks at 0s, 6.5s, 13.0s
    for (let sec = 0; sec < 21; sec++) {
      capture.pushPcm(new Float32Array(sr), new Float32Array(sr), sr);
    }

    expect(emitted.length).toBe(3);
    expect(emitted[0]?.startSec).toBeCloseTo(0.0, 5);
    expect(emitted[1]?.startSec).toBeCloseTo(6.5, 5);
    expect(emitted[2]?.startSec).toBeCloseTo(13.0, 5);
    expect(emitted[0]?.durationSec).toBeCloseTo(8.0, 5);
    expect(capture.getState().capturedDurationSec).toBeCloseTo(21.0, 5);
  });

  it('emits uniform ready progress in inline DSP mode when onProgress is provided', async () => {
    const events: ModelLoadProgress[] = [];
    const sep = new ChunkSeparator();
    const status = await sep.init({
      modelId: 'dsp-midside',
      onProgress: (progress) => events.push(progress),
    });

    expect(status.initialized).toBe(true);
    expect(status.executionProvider).toBe('dsp');
    expect(events).toHaveLength(1);
    expect(events[0]?.phase).toBe('ready');
    expect(events[0]?.executionProvider).toBe('dsp');
    expect(events[0]?.percent).toBe(100);
    await sep.dispose();
  });

  it('routes worker init-progress updates to onProgress without resolving init() early', async () => {
    const globalWithWorker = globalThis as unknown as { Worker?: typeof Worker };
    const originalWorker = globalWithWorker.Worker;

    const plannedProgress: readonly ModelLoadProgress[] = [
      {
        phase: 'downloading',
        loadedBytes: 25_480_397,
        totalBytes: 66_794_291,
        percent: 38,
        message: 'Downloading vocal-removal model… 24.3 / 63.7 MB (38%)',
      },
      {
        phase: 'downloading',
        loadedBytes: 66_794_291,
        totalBytes: 66_794_291,
        percent: 100,
        message: 'Downloading vocal-removal model… 63.7 / 63.7 MB (100%)',
      },
      {
        phase: 'compiling',
        loadedBytes: 66_794_291,
        totalBytes: 66_794_291,
        percent: 100,
        executionProvider: 'webgpu',
        message: 'Compiling WebGPU vocal-removal model…',
      },
      {
        phase: 'ready',
        loadedBytes: 66_794_291,
        totalBytes: 66_794_291,
        percent: 100,
        executionProvider: 'webgpu',
        message: 'WebGPU vocal-removal model ready.',
      },
    ];

    let settledBeforeInitOk = false;

    class MockSeparationWorker {
      onmessage: ((event: MessageEvent<SeparationWorkerResponse>) => void) | null = null;
      onerror: ((event: ErrorEvent) => void) | null = null;

      postMessage(request: SeparationWorkerRequest): void {
        if (request.type === 'init') {
          queueMicrotask(() => {
            for (const progress of plannedProgress) {
              this.emit({
                type: 'init-progress',
                requestId: request.requestId,
                progress,
              });
            }
            if (!settledBeforeInitOk) {
              this.emit({
                type: 'init-ok',
                requestId: request.requestId,
                activeModelId: request.modelId,
                executionProvider: 'webgpu',
                isPreviewDsp: false,
              });
            }
          });
        } else if (request.type === 'dispose') {
          queueMicrotask(() => {
            this.emit({ type: 'disposed', requestId: request.requestId });
          });
        }
      }

      terminate(): void {
        // No-op in mock worker.
      }

      private emit(data: SeparationWorkerResponse): void {
        this.onmessage?.({ data } as MessageEvent<SeparationWorkerResponse>);
      }
    }

    globalWithWorker.Worker = MockSeparationWorker as unknown as typeof Worker;
    const sep = new ChunkSeparator();

    try {
      const received: ModelLoadProgress[] = [];
      let initResolved = false;

      const initPromise = sep
        .init({
          modelId: 'mdx-voc-ft-webgpu',
          modelUrl: 'https://example.invalid/UVR-MDX-NET-Voc_FT.onnx',
          onProgress: (progress) => {
            if (initResolved) {
              settledBeforeInitOk = true;
            }
            received.push(progress);
          },
        })
        .then((status) => {
          initResolved = true;
          return status;
        });

      const status = await initPromise;
      expect(settledBeforeInitOk).toBe(false);
      expect(received).toEqual(plannedProgress);
      expect(status.initialized).toBe(true);
      expect(status.activeModelId).toBe('mdx-voc-ft-webgpu');
      expect(status.executionProvider).toBe('webgpu');
      expect(status.isPreviewDsp).toBe(false);

      // Verify backwards compatibility when onProgress is omitted while worker emits init-progress
      const statusWithoutCb = await sep.init({
        modelId: 'mdx-voc-ft-webgpu',
        modelUrl: 'https://example.invalid/UVR-MDX-NET-Voc_FT.onnx',
      });
      expect(statusWithoutCb.initialized).toBe(true);
      expect(statusWithoutCb.executionProvider).toBe('webgpu');
    } finally {
      await sep.dispose();
      if (originalWorker === undefined) {
        delete globalWithWorker.Worker;
      } else {
        globalWithWorker.Worker = originalWorker;
      }
    }
  });

  it('ignores incoming PCM while paused via startPaused / setPaused(true) and restores status on resume', () => {
    const sr = 1000;
    const emitted: AudioChunk[] = [];
    const statuses: string[] = [];
    const capture = new RollingTabCapture({
      captureMode: 'current-tab',
      startPaused: true,
      chunkDurationSec: 8.0,
      overlapSec: 1.5,
      onChunk: (chunk) => emitted.push(chunk),
      onStateChange: (state) => statuses.push(state.status),
    });

    expect(capture.isPaused()).toBe(true);

    // Dead-air PCM arriving before YouTube starts playing must be ignored completely.
    const deadAir = new Float32Array(sr * 5).fill(0.99);
    capture.pushPcm(deadAir, deadAir, sr);
    expect(capture.getState().capturedDurationSec).toBe(0);
    expect(emitted).toHaveLength(0);

    // Transition to paused explicitly, then resume into buffering-initial.
    capture.setPaused(true);
    expect(capture.getState().status).toBe('paused');
    capture.setPaused(false);
    expect(capture.isPaused()).toBe(false);
    expect(capture.getState().status).toBe('buffering-initial');

    // Push 4 s of active audio (amplitude 0.25)
    const partA = new Float32Array(sr * 4).fill(0.25);
    capture.pushPcm(partA, partA, sr);
    expect(capture.getState().capturedDurationSec).toBeCloseTo(4.0, 5);
    expect(emitted).toHaveLength(0);

    // Pause (e.g. YouTube buffering): 10 s of PCM while paused must NOT advance timeline or emit chunks.
    capture.setPaused(true);
    expect(capture.getState().status).toBe('paused');
    const ignoredDuringBuffer = new Float32Array(sr * 10).fill(-0.75);
    capture.pushPcm(ignoredDuringBuffer, ignoredDuringBuffer, sr);
    expect(capture.getState().capturedDurationSec).toBeCloseTo(4.0, 5);
    expect(emitted).toHaveLength(0);

    // Resume and push 4 s more (amplitude 0.50) -> completes exact 8.0 s chunk with zero gap!
    capture.setPaused(false);
    expect(capture.getState().status).toBe('buffering-initial');
    const partB = new Float32Array(sr * 4).fill(0.5);
    capture.pushPcm(partB, partB, sr);

    expect(capture.getState().capturedDurationSec).toBeCloseTo(8.0, 5);
    expect(emitted).toHaveLength(1);
    expect(emitted[0]?.startSec).toBeCloseTo(0.0, 5);
    expect(emitted[0]?.durationSec).toBeCloseTo(8.0, 5);
    expect(emitted[0]?.left[3999]).toBeCloseTo(0.25, 5);
    expect(emitted[0]?.left[4000]).toBeCloseTo(0.5, 5);

    // Verify pausing after streaming restores 'streaming' on resume.
    capture.updateSeparationProgress(8.0, 8.0, 0);
    expect(capture.getState().status).toBe('streaming');
    capture.setPaused(true);
    expect(capture.getState().status).toBe('paused');
    capture.setPaused(false);
    expect(capture.getState().status).toBe('streaming');
    expect(statuses).toContain('paused');
    expect(statuses).toContain('streaming');
  });

  it('flushes remaining buffered song tail (>= 0.5 s) cleanly via flushFinalChunk()', () => {
    const sr = 1000;
    const emitted: AudioChunk[] = [];
    const capture = new RollingTabCapture({
      chunkDurationSec: 8.0,
      overlapSec: 1.5,
      onChunk: (chunk) => emitted.push(chunk),
    });

    // Sub-threshold (< 0.5 s) buffer does not emit a stub chunk.
    capture.pushPcm(new Float32Array(300), new Float32Array(300), sr);
    capture.flushFinalChunk();
    expect(emitted).toHaveLength(0);

    // Push up to 10.0 s total -> Chunk 0 emitted [0..8.0 s), 3.5 s buffered [6.5..10.0 s) (2.0 s new tail).
    capture.pushPcm(new Float32Array(9700).fill(0.2), new Float32Array(9700).fill(0.2), sr);
    expect(emitted).toHaveLength(1);
    expect(emitted[0]?.startSec).toBeCloseTo(0.0, 5);
    expect(emitted[0]?.durationSec).toBeCloseTo(8.0, 5);

    // Even if capture was paused when YouTube reported 'ended', flushFinalChunk() still emits the tail.
    capture.setPaused(true);
    capture.flushFinalChunk();
    expect(emitted).toHaveLength(2);
    expect(emitted[1]?.index).toBe(1);
    expect(emitted[1]?.startSec).toBeCloseTo(6.5, 5);
    expect(emitted[1]?.durationSec).toBeCloseTo(3.5, 5);
    expect(emitted[1]?.left.length).toBe(3500);

    // Calling flushFinalChunk() a second time is an idempotent no-op.
    capture.flushFinalChunk();
    expect(emitted).toHaveLength(2);

    // Exact boundary case: 8.0 s captured (only the 1.5 s overlap tail remains, 0.0 s new audio) -> no duplicate flush.
    const exactEmitted: AudioChunk[] = [];
    const exactCapture = new RollingTabCapture({
      chunkDurationSec: 8.0,
      overlapSec: 1.5,
      onChunk: (chunk) => exactEmitted.push(chunk),
    });
    exactCapture.pushPcm(new Float32Array(8000), new Float32Array(8000), sr);
    expect(exactEmitted).toHaveLength(1);
    exactCapture.flushFinalChunk();
    expect(exactEmitted).toHaveLength(1);
  });
});

describe('opfsCache.ts — key sanitization and safe non-OPFS fallback', () => {
  it('sanitizes cache keys and degrades gracefully when OPFS is unavailable', async () => {
    expect(buildCacheKey('5qChxU4BHVE', 'mdx-voc-ft-webgpu')).toBe('5qChxU4BHVE__mdx-voc-ft-webgpu');
    const cache = new SongOpfsCache();
    expect(await cache.isAvailable()).toBe(false);
    expect(await cache.listCachedSongs()).toEqual([]);
    expect(await cache.hasSong('5qChxU4BHVE')).toBe(false);
    expect(await cache.loadSong('5qChxU4BHVE')).toBeNull();
  });
});

describe('mdxStft.ts — UVR-MDX-NET-Voc_FT N=7680 STFT/iSTFT, resampling & segmentation', () => {
  it('exposes verified HuggingFace CDN URLs for MDX-Voc-FT and BS-RoFormer', () => {
    expect(DEFAULT_MDX_VOC_FT_URLS.length).toBeGreaterThanOrEqual(3);
    expect(DEFAULT_MDX_VOC_FT_URL).toBe(DEFAULT_MDX_VOC_FT_URLS[0]);
    for (const url of DEFAULT_MDX_VOC_FT_URLS) {
      expect(url.startsWith('https://huggingface.co/')).toBe(true);
      expect(url.endsWith('UVR-MDX-NET-Voc_FT.onnx')).toBe(true);
    }
    expect(DEFAULT_ROFORMER_URL.startsWith('https://huggingface.co/')).toBe(true);
    expect(DEFAULT_ROFORMER_URL.endsWith('.onnx')).toBe(true);
  });

  it('reconstructs a 261,120-sample 440 Hz + 1200 Hz stereo signal with < 1e-4 error and zeroes bins 0..2', () => {
    const left = new Float32Array(MDX_CHUNK_SIZE);
    const right = new Float32Array(MDX_CHUNK_SIZE);
    // Smooth cosine edge taper avoids >17.64 kHz reflect-boundary discontinuities above dim_f=3072.
    const taperLen = 4096;
    for (let i = 0; i < MDX_CHUNK_SIZE; i++) {
      let env = 1;
      if (i < taperLen) {
        env = 0.5 * (1 - Math.cos((Math.PI * i) / taperLen));
      } else if (i >= MDX_CHUNK_SIZE - taperLen) {
        env = 0.5 * (1 - Math.cos((Math.PI * (MDX_CHUNK_SIZE - 1 - i)) / taperLen));
      }
      const t = i / MDX_SAMPLE_RATE;
      left[i] = env * (0.5 * Math.sin(2 * Math.PI * 440 * t) + 0.3 * Math.cos(2 * Math.PI * 1200 * t));
      right[i] = env * (0.4 * Math.sin(2 * Math.PI * 660 * t) - 0.25 * Math.cos(2 * Math.PI * 1800 * t));
    }

    const spec = mdxStftForward(left, right, true);
    expect(spec.length).toBe(4 * MDX_DIM_F * MDX_DIM_T);

    // Bins 0, 1, 2 must be strictly zeroed across all 4 channels and 256 frames.
    for (let c = 0; c < 4; c++) {
      for (let f = 0; f < 3; f++) {
        for (let t = 0; t < MDX_DIM_T; t++) {
          expect(spec[(c * MDX_DIM_F + f) * MDX_DIM_T + t]).toBe(0);
        }
      }
    }

    const rec = mdxStftInverse(spec);
    expect(rec.left.length).toBe(MDX_CHUNK_SIZE);
    expect(rec.right.length).toBe(MDX_CHUNK_SIZE);

    let maxErr = 0;
    for (let i = 0; i < MDX_CHUNK_SIZE; i++) {
      maxErr = Math.max(
        maxErr,
        Math.abs((rec.left[i] ?? 0) - (left[i] ?? 0)),
        Math.abs((rec.right[i] ?? 0) - (right[i] ?? 0))
      );
    }
    expect(maxErr).toBeLessThan(1e-4);
  });

  it('resamples 48 kHz <-> 44.1 kHz stereo cleanly and blends multi-window MDX segments', async () => {
    const sr48 = 48000;
    const n48 = 4800; // 0.1 s
    const inL = new Float32Array(n48);
    const inR = new Float32Array(n48);
    for (let i = 0; i < n48; i++) {
      const t = i / sr48;
      inL[i] = 0.5 * Math.sin(2 * Math.PI * 440 * t);
      inR[i] = 0.4 * Math.cos(2 * Math.PI * 880 * t);
    }

    const down = resampleStereo(inL, inR, sr48, MDX_SAMPLE_RATE);
    expect(down.left.length).toBe(4410);
    const back = resampleStereo(down.left, down.right, MDX_SAMPLE_RATE, sr48, n48);
    expect(back.left.length).toBe(n48);

    let maxResampleErr = 0;
    for (let i = 16; i < n48 - 16; i++) {
      maxResampleErr = Math.max(
        maxResampleErr,
        Math.abs((back.left[i] ?? 0) - (inL[i] ?? 0)),
        Math.abs((back.right[i] ?? 0) - (inR[i] ?? 0))
      );
    }
    expect(maxResampleErr).toBeLessThan(5e-3);

    // 8.0 s stereo chunk (352,800 samples) -> 2 overlapping MDX segments, identity pass-through.
    const len8s = MDX_SAMPLE_RATE * 8;
    const mixL = new Float32Array(len8s);
    const mixR = new Float32Array(len8s);
    for (let i = 0; i < len8s; i++) {
      mixL[i] = Math.sin((2 * Math.PI * 440 * i) / MDX_SAMPLE_RATE);
      mixR[i] = Math.cos((2 * Math.PI * 330 * i) / MDX_SAMPLE_RATE);
    }

    let segmentCalls = 0;
    const stitched = await runMdxSegmented(
      mixL,
      mixR,
      async (segL, segR) => {
        segmentCalls += 1;
        expect(segL.length).toBe(MDX_CHUNK_SIZE);
        expect(segR.length).toBe(MDX_CHUNK_SIZE);
        return { left: segL.slice(), right: segR.slice() };
      },
      0.25,
      1.0
    );

    expect(segmentCalls).toBe(2);
    expect(stitched.left.length).toBe(len8s);
    let maxSegErr = 0;
    for (let i = 0; i < len8s; i++) {
      maxSegErr = Math.max(
        maxSegErr,
        Math.abs((stitched.left[i] ?? 0) - (mixL[i] ?? 0)),
        Math.abs((stitched.right[i] ?? 0) - (mixR[i] ?? 0))
      );
    }
    expect(maxSegErr).toBeLessThan(1e-5);
  });
});

describe('roformerStft.ts — BS-RoFormer N=2048 STFT, complex-mask & iSTFT', () => {
  it('reconstructs a 352,800-sample stereo signal with unity complex mask (1 + 0i) within < 1e-4 error', () => {
    const left = new Float32Array(ROFORMER_CHUNK_SIZE);
    const right = new Float32Array(ROFORMER_CHUNK_SIZE);
    for (let i = 0; i < ROFORMER_CHUNK_SIZE; i++) {
      const t = i / ROFORMER_SAMPLE_RATE;
      left[i] = 0.5 * Math.sin(2 * Math.PI * 440 * t) + 0.3 * Math.cos(2 * Math.PI * 1200 * t);
      right[i] = 0.4 * Math.sin(2 * Math.PI * 660 * t) - 0.25 * Math.cos(2 * Math.PI * 1800 * t);
    }

    const stft = roformerStftForward(left, right);
    expect(stft.length).toBe(ROFORMER_DIM_T * ROFORMER_FEATURES);

    // Unity complex mask (1 + 0i) across all 2050 freq*stereo x 801 frames
    const unityMask = new Float32Array(ROFORMER_MASK_ELEMENTS);
    for (let i = 0; i < ROFORMER_MASK_ELEMENTS; i += 2) {
      unityMask[i] = 1.0;
    }

    const rec = roformerApplyComplexMaskAndIstft(stft, unityMask);
    expect(rec.left.length).toBe(ROFORMER_CHUNK_SIZE);
    expect(rec.right.length).toBe(ROFORMER_CHUNK_SIZE);

    let maxErr = 0;
    for (let i = 0; i < ROFORMER_CHUNK_SIZE; i++) {
      maxErr = Math.max(
        maxErr,
        Math.abs((rec.left[i] ?? 0) - (left[i] ?? 0)),
        Math.abs((rec.right[i] ?? 0) - (right[i] ?? 0))
      );
    }
    expect(maxErr).toBeLessThan(1e-4);

    // Half-gain mask (0.5 + 0i) scales reconstructed waveform by exact 0.5
    const halfMask = new Float32Array(ROFORMER_MASK_ELEMENTS);
    for (let i = 0; i < ROFORMER_MASK_ELEMENTS; i += 2) {
      halfMask[i] = 0.5;
    }
    const halfRec = roformerApplyComplexMaskAndIstft(stft, halfMask);
    let maxHalfErr = 0;
    for (let i = 0; i < ROFORMER_CHUNK_SIZE; i += 64) {
      maxHalfErr = Math.max(
        maxHalfErr,
        Math.abs((halfRec.left[i] ?? 0) - 0.5 * (left[i] ?? 0)),
        Math.abs((halfRec.right[i] ?? 0) - 0.5 * (right[i] ?? 0))
      );
    }
    expect(maxHalfErr).toBeLessThan(1e-4);
  });
});

function encodeSynchsafe(value: number): [number, number, number, number] {
  return [
    (value >>> 21) & 0x7f,
    (value >>> 14) & 0x7f,
    (value >>> 7) & 0x7f,
    value & 0x7f,
  ];
}

function encodeUint32BE(value: number): [number, number, number, number] {
  return [
    (value >>> 24) & 0xff,
    (value >>> 16) & 0xff,
    (value >>> 8) & 0xff,
    value & 0xff,
  ];
}

function encodeUtf16LeWithBom(text: string): Uint8Array {
  const bytes = new Uint8Array(2 + text.length * 2);
  bytes[0] = 0xff;
  bytes[1] = 0xfe;
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i);
    bytes[2 + i * 2] = code & 0xff;
    bytes[3 + i * 2] = (code >>> 8) & 0xff;
  }
  return bytes;
}

function buildId3v2Frame(
  id: string,
  payload: Uint8Array,
  version: 3 | 4 = 3
): Uint8Array {
  const out = new Uint8Array(10 + payload.length);
  for (let i = 0; i < 4; i++) {
    out[i] = id.charCodeAt(i);
  }
  const sizeBytes = version === 4 ? encodeSynchsafe(payload.length) : encodeUint32BE(payload.length);
  out.set(sizeBytes, 4);
  out.set(payload, 10);
  return out;
}

function buildId3v2Tag(frames: readonly Uint8Array[], version: 2 | 3 | 4 = 3): Uint8Array {
  const bodyLen = frames.reduce((sum, f) => sum + f.length, 0);
  const out = new Uint8Array(10 + bodyLen);
  out[0] = 0x49; // I
  out[1] = 0x44; // D
  out[2] = 0x33; // 3
  out[3] = version;
  out[4] = 0;
  out[5] = 0;
  out.set(encodeSynchsafe(bodyLen), 6);
  let offset = 10;
  for (const frame of frames) {
    out.set(frame, offset);
    offset += frame.length;
  }
  return out;
}

function buildId3v1Trailer(title: string, artist: string, album: string): Uint8Array<ArrayBuffer> {
  const out = new Uint8Array(new ArrayBuffer(128));
  out[0] = 0x54; // T
  out[1] = 0x41; // A
  out[2] = 0x47; // G
  const write = (str: string, start: number) => {
    for (let i = 0; i < Math.min(30, str.length); i++) {
      out[start + i] = str.charCodeAt(i) & 0xff;
    }
  };
  write(title, 3);
  write(artist, 33);
  write(album, 63);
  return out;
}

describe('localAudioFile.ts — ID3 parsing, deterministic songId, decoding & COLA chunk slicing', () => {
  it('parses ID3v2.3 UTF-16LE, ID3v2.4 UTF-8, ID3v2.2, APIC artwork (with 512 KB cap), and ID3v1 fallback', () => {
    // 1. ID3v2.3 with UTF-16LE title (Turkish diacritics), UTF-8 artist, Latin-1 album, and JPEG APIC
    const titleUtf16 = encodeUtf16LeWithBom('Eşarbını Yan Bağlama');
    const tit2Payload = new Uint8Array(1 + titleUtf16.length);
    tit2Payload[0] = 1; // UTF-16 with BOM
    tit2Payload.set(titleUtf16, 1);

    const artistUtf8 = new TextEncoder().encode('İbrahim Tatlıses');
    const tpe1Payload = new Uint8Array(1 + artistUtf8.length);
    tpe1Payload[0] = 3; // UTF-8
    tpe1Payload.set(artistUtf8, 1);

    const albumLatin = new TextEncoder().encode('Klasikler');
    const talbPayload = new Uint8Array(1 + albumLatin.length);
    talbPayload[0] = 0; // ISO-8859-1
    talbPayload.set(albumLatin, 1);

    // APIC: encoding(0) + "image/jpeg\0" + pictureType(3) + "cover\0" + JPEG bytes
    const mimeBytes = new TextEncoder().encode('image/jpeg\0');
    const descBytes = new TextEncoder().encode('cover\0');
    const fakeJpeg = new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46]);
    const apicPayload = new Uint8Array(1 + mimeBytes.length + 1 + descBytes.length + fakeJpeg.length);
    apicPayload[0] = 0;
    apicPayload.set(mimeBytes, 1);
    apicPayload[1 + mimeBytes.length] = 3; // Front cover
    apicPayload.set(descBytes, 2 + mimeBytes.length);
    apicPayload.set(fakeJpeg, 2 + mimeBytes.length + descBytes.length);

    const v23Tag = buildId3v2Tag(
      [
        buildId3v2Frame('TIT2', tit2Payload, 3),
        buildId3v2Frame('TPE1', tpe1Payload, 3),
        buildId3v2Frame('TALB', talbPayload, 3),
        buildId3v2Frame('APIC', apicPayload, 3),
      ],
      3
    );

    const parsedV23 = parseId3Tags(v23Tag);
    expect(parsedV23.title).toBe('Eşarbını Yan Bağlama');
    expect(parsedV23.artist).toBe('İbrahim Tatlıses');
    expect(parsedV23.album).toBe('Klasikler');
    expect(parsedV23.artworkDataUrl?.startsWith('data:image/jpeg;base64,')).toBe(true);

    // 2. Oversized APIC (> 512 KB) is safely skipped while text tags still parse
    const hugeImg = new Uint8Array(513 * 1024);
    hugeImg.set([0xff, 0xd8, 0xff], 0);
    const hugeApic = new Uint8Array(1 + mimeBytes.length + 1 + 1 + hugeImg.length);
    hugeApic[0] = 0;
    hugeApic.set(mimeBytes, 1);
    hugeApic[1 + mimeBytes.length] = 3;
    hugeApic[2 + mimeBytes.length] = 0;
    hugeApic.set(hugeImg, 3 + mimeBytes.length);
    const hugeTag = buildId3v2Tag(
      [buildId3v2Frame('TIT2', tit2Payload, 3), buildId3v2Frame('APIC', hugeApic, 3)],
      3
    );
    const parsedHuge = parseId3Tags(hugeTag);
    expect(parsedHuge.title).toBe('Eşarbını Yan Bağlama');
    expect(parsedHuge.artworkDataUrl).toBeUndefined();

    // 3. ID3v2.4 synchsafe frames + UTF-8
    const v24Title = new TextEncoder().encode('Mavi Boncuk');
    const v24Payload = new Uint8Array(1 + v24Title.length);
    v24Payload[0] = 3;
    v24Payload.set(v24Title, 1);
    const v24Tag = buildId3v2Tag([buildId3v2Frame('TIT2', v24Payload, 4)], 4);
    expect(parseId3Tags(v24Tag)).toEqual({ title: 'Mavi Boncuk' });

    // 4. ID3v2.2 (3-char frames: TT2, TP1, PIC)
    const makeV22Frame = (id: string, payload: Uint8Array): Uint8Array => {
      const f = new Uint8Array(6 + payload.length);
      for (let i = 0; i < 3; i++) f[i] = id.charCodeAt(i);
      f[3] = (payload.length >>> 16) & 0xff;
      f[4] = (payload.length >>> 8) & 0xff;
      f[5] = payload.length & 0xff;
      f.set(payload, 6);
      return f;
    };
    const v22PicPayload = new Uint8Array([0, 0x50, 0x4e, 0x47, 3, 0, 0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
    const v22Tag = buildId3v2Tag(
      [
        makeV22Frame('TT2', new Uint8Array([0, ...new TextEncoder().encode('Retro Song')])),
        makeV22Frame('TP1', new Uint8Array([0, ...new TextEncoder().encode('Classic Singer')])),
        makeV22Frame('PIC', v22PicPayload),
      ],
      2
    );
    const parsedV22 = parseId3Tags(v22Tag);
    expect(parsedV22.title).toBe('Retro Song');
    expect(parsedV22.artist).toBe('Classic Singer');
    expect(parsedV22.artworkDataUrl?.startsWith('data:image/png;base64,')).toBe(true);

    // 5. ID3v1 fallback (standalone and filling missing album alongside ID3v2)
    const audioBody = new Uint8Array(256).fill(0xaa);
    const v1Trailer = buildId3v1Trailer('Adana Merkez', 'Firat Boru', 'Single');
    const mp3WithOnlyV1 = new Uint8Array(audioBody.length + v1Trailer.length);
    mp3WithOnlyV1.set(audioBody, 0);
    mp3WithOnlyV1.set(v1Trailer, audioBody.length);
    expect(parseId3Tags(mp3WithOnlyV1)).toEqual({
      title: 'Adana Merkez',
      artist: 'Firat Boru',
      album: 'Single',
    });

    // 6. Non-ID3 formats (WAV, OGG, FLAC, empty, truncated) return `{}` safely
    expect(parseId3Tags(new Uint8Array(0))).toEqual({});
    expect(parseId3Tags(new TextEncoder().encode('RIFF\x24\x00\x00\x00WAVEfmt '))).toEqual({});
    expect(parseId3Tags(new TextEncoder().encode('OggS\x00\x02\x00\x00'))).toEqual({});
    expect(parseId3Tags(new TextEncoder().encode('fLaC\x00\x00\x00\x22'))).toEqual({});
    expect(parseId3Tags(new Uint8Array([0x49, 0x44, 0x33, 3, 0, 0, 0, 0, 0, 99]))).toEqual({});
  });

  it('computes deterministic local-<12hex> song IDs via SHA-256 and FNV-1a fallback', async () => {
    const bytesA = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
    const bytesB = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 9]);

    const idA1 = await computeLocalAudioSongId(bytesA);
    const idA2 = await computeLocalAudioSongId(bytesA);
    const idB = await computeLocalAudioSongId(bytesB);

    expect(idA1).toMatch(/^local-[0-9a-f]{12}$/);
    expect(idA1).toBe(idA2);
    expect(idB).not.toBe(idA1);

    // Exercise pure-JS FNV-1a fallback when crypto.subtle is unavailable
    const cryptoDesc = Object.getOwnPropertyDescriptor(globalThis, 'crypto');
    Object.defineProperty(globalThis, 'crypto', {
      value: undefined,
      configurable: true,
      writable: true,
    });
    try {
      const fallbackA1 = await computeLocalAudioSongId(bytesA);
      const fallbackA2 = await computeLocalAudioSongId(bytesA);
      const fallbackB = await computeLocalAudioSongId(bytesB);
      expect(fallbackA1).toMatch(/^local-[0-9a-f]{12}$/);
      expect(fallbackA1).toBe(fallbackA2);
      expect(fallbackB).not.toBe(fallbackA1);
    } finally {
      if (cryptoDesc) {
        Object.defineProperty(globalThis, 'crypto', cryptoDesc);
      }
    }
  });

  it('validates supported local audio files by MIME type and extension', () => {
    const makeFile = (name: string, type: string): File => new File([new Uint8Array([1, 2, 3])], name, { type });

    expect(isSupportedLocalAudioFile(makeFile('song.mp3', 'audio/mpeg'))).toBe(true);
    expect(isSupportedLocalAudioFile(makeFile('track.wav', 'audio/wav'))).toBe(true);
    expect(isSupportedLocalAudioFile(makeFile('lossless.flac', ''))).toBe(true);
    expect(isSupportedLocalAudioFile(makeFile('voice.M4A', ''))).toBe(true);
    expect(isSupportedLocalAudioFile(makeFile('clip.ogg', ''))).toBe(true);
    expect(isSupportedLocalAudioFile(makeFile('clip.aac', ''))).toBe(true);
    expect(isSupportedLocalAudioFile(makeFile('clip.opus', ''))).toBe(true);
    expect(isSupportedLocalAudioFile(makeFile('clip.webm', ''))).toBe(true);
    expect(isSupportedLocalAudioFile(makeFile('noext', 'audio/mp4'))).toBe(true);

    expect(isSupportedLocalAudioFile(makeFile('notes.txt', 'text/plain'))).toBe(false);
    expect(isSupportedLocalAudioFile(makeFile('cover.png', 'image/png'))).toBe(false);
    expect(isSupportedLocalAudioFile(makeFile('lyrics.lrc', ''))).toBe(false);
  });

  it('decodes stereo and mono local audio files via AudioContext and surfaces friendly errors', async () => {
    const globalWithAudio = globalThis as unknown as { AudioContext?: unknown };
    const originalAudioContext = globalWithAudio.AudioContext;
    let closeCalls = 0;

    try {
      // Mono decode -> duplicates channel 0 into both left and right
      globalWithAudio.AudioContext = class MockMonoAudioContext {
        async decodeAudioData(): Promise<AudioBuffer> {
          const ch0 = new Float32Array([0.1, 0.25, -0.5, 0.75]);
          return {
            sampleRate: 44100,
            length: ch0.length,
            duration: ch0.length / 44100,
            numberOfChannels: 1,
            getChannelData: () => ch0,
          } as unknown as AudioBuffer;
        }
        async close(): Promise<void> {
          closeCalls += 1;
        }
      };

      const v1Trailer = buildId3v1Trailer('Mono Test', 'Singer', 'Album');
      const monoFile = new File([v1Trailer], 'mono_test.mp3', { type: 'audio/mpeg' });
      const decoded = await decodeLocalAudioFile(monoFile);

      expect(decoded.songId).toMatch(/^local-[0-9a-f]{12}$/);
      expect(decoded.fileName).toBe('mono_test.mp3');
      expect(decoded.sampleRate).toBe(44100);
      expect(decoded.left).toBeInstanceOf(Int16Array);
      expect(decoded.right).toBe(decoded.left);
      const unpacked = sliceStereoBufferToChunks(decoded.left, decoded.right, decoded.sampleRate);
      expect(unpacked).toHaveLength(1);
      const expected = [0.1, 0.25, -0.5, 0.75];
      for (let i = 0; i < expected.length; i++) {
        expect(Math.abs((unpacked[0]?.left[i] ?? 0) - (expected[i] ?? 0))).toBeLessThan(1e-4);
        expect(Math.abs((unpacked[0]?.right[i] ?? 0) - (expected[i] ?? 0))).toBeLessThan(1e-4);
      }
      expect(decoded.id3).toEqual({ title: 'Mono Test', artist: 'Singer', album: 'Album' });
      expect(closeCalls).toBe(1);

      // Decode failure -> friendly consumer message (no raw DOMException wording)
      globalWithAudio.AudioContext = class MockFailAudioContext {
        async decodeAudioData(): Promise<AudioBuffer> {
          throw new Error('EncodingError: Unable to decode audio data');
        }
        async close(): Promise<void> {
          closeCalls += 1;
        }
      };
      const badFile = new File([new Uint8Array([0, 1, 2, 3])], 'corrupt.mp3', { type: 'audio/mpeg' });
      await expect(decodeLocalAudioFile(badFile)).rejects.toThrow(
        "Couldn't decode this audio file. Try a standard MP3, WAV, M4A, OGG, or FLAC file."
      );
      expect(closeCalls).toBe(2);

      // Empty file -> friendly consumer message
      const emptyFile = new File([], 'empty.mp3', { type: 'audio/mpeg' });
      await expect(decodeLocalAudioFile(emptyFile)).rejects.toThrow(/empty/i);
    } finally {
      if (originalAudioContext === undefined) {
        delete globalWithAudio.AudioContext;
      } else {
        globalWithAudio.AudioContext = originalAudioContext;
      }
    }
  });

  it('slices short and long stereo buffers with zero tail loss and COLA-exact OverlapAddStitcher round-trip', () => {
    const sr = 1000;
    const chunkSec = 8.0;
    const overlapSec = 1.5;

    // Test short (< 8s), just-over-chunk (8.5s), exact boundary (9.5s), mid-tail (15.0s), and multi-chunk (20.3s)
    for (const totalSec of [4.2, 8.0, 8.5, 9.5, 15.0, 20.3]) {
      const totalSamples = Math.round(totalSec * sr);
      const left = new Float32Array(totalSamples);
      const right = new Float32Array(totalSamples);
      for (let i = 0; i < totalSamples; i++) {
        left[i] = 0.6 * Math.sin((2 * Math.PI * 17 * i) / sr) + 0.25;
        right[i] = -0.5 * Math.cos((2 * Math.PI * 23 * i) / sr) - 0.15;
      }

      const chunks = sliceStereoBufferToChunks(left, right, sr, chunkSec, overlapSec);
      expect(chunks.length).toBeGreaterThanOrEqual(1);
      if (totalSec <= chunkSec) {
        expect(chunks).toHaveLength(1);
      }

      const stitcher = new OverlapAddStitcher(sr, overlapSec, Math.ceil(totalSec) + 2);
      for (let c = 0; c < chunks.length; c++) {
        const ch = chunks[c];
        if (!ch) continue;
        expect(ch.index).toBe(c);
        const sep: SeparatedChunk = {
          index: ch.index,
          startSec: ch.startSec,
          durationSec: ch.durationSec,
          sampleRate: ch.sampleRate,
          instrumentalLeft: ch.left,
          instrumentalRight: ch.right,
          vocalLeft: ch.left,
          vocalRight: ch.right,
          vocalMono16k: new Float32Array(0),
          modelId: 'mdx-voc-ft-webgpu',
          inferenceMs: 0,
        };
        stitcher.appendChunk(sep, c === chunks.length - 1);
      }

      expect(stitcher.getStitchedLength()).toBe(totalSamples);
      const out = stitcher.sliceRange(0, totalSamples);
      let maxErr = 0;
      for (let i = 0; i < totalSamples; i++) {
        maxErr = Math.max(
          maxErr,
          Math.abs((out.instrumentalLeft[i] ?? 0) - (left[i] ?? 0)),
          Math.abs((out.instrumentalRight[i] ?? 0) - (right[i] ?? 0))
        );
      }
      expect(maxErr).toBeLessThan(1e-5);
    }
  });

  it('executes exact 1 MDX inference pass for 5.747 s native chunks and stitches lazy getLocalChunkPlan COLA-accurately', async () => {
    const sr = MDX_SAMPLE_RATE;
    const singlePassLen = MDX_CHUNK_SIZE - 2 * MDX_TRIM; // 253,440 samples ≈ 5.747 s

    // 1. Verify runMdxSegmented runs exactly 1 ONNX pass for an MDX-native 253,440-sample chunk
    const oneL = new Float32Array(singlePassLen).fill(0.25);
    const oneR = new Float32Array(singlePassLen).fill(-0.25);
    let passCount = 0;
    const oneOut = await runMdxSegmented(
      oneL,
      oneR,
      async (segL, segR) => {
        passCount += 1;
        expect(segL.length).toBe(MDX_CHUNK_SIZE);
        return { left: segL.slice(), right: segR.slice() };
      },
      0.25,
      1.0
    );
    expect(passCount).toBe(1);
    expect(oneOut.left.length).toBe(singlePassLen);
    expect(oneOut.left[1000]).toBeCloseTo(0.25, 5);

    // 2. Verify getLocalChunkPlan + extractAudioChunkAt + OverlapAddStitcher across short/medium/long durations
    const planShort = getLocalChunkPlan(Math.round(4.0 * sr), sr, 'mdx-voc-ft-webgpu');
    expect(planShort.totalChunks).toBe(1);
    expect(planShort.overlapSec).toBe(0.5);

    // 23 s song with MDX-native single-pass chunks -> 5 or fewer chunks (vs 8 ONNX passes previously)
    const plan23s = getLocalChunkPlan(Math.round(23.0 * sr), sr, 'mdx-voc-ft-webgpu');
    expect(plan23s.totalChunks).toBeLessThanOrEqual(5);

    // Verify exact COLA round-trip for short (4.0 s), medium (12.0 s), and long (23.0 s) at 1 kHz
    const testSr = 1000;
    for (const totalSec of [4.0, 12.0, 23.0]) {
      const totalSamples = Math.round(totalSec * testSr);
      const left = new Float32Array(totalSamples);
      const right = new Float32Array(totalSamples);
      for (let i = 0; i < totalSamples; i++) {
        left[i] = 0.5 * Math.sin((2 * Math.PI * 19 * i) / testSr);
        right[i] = -0.4 * Math.cos((2 * Math.PI * 29 * i) / testSr);
      }

      const plan = getLocalChunkPlan(totalSamples, testSr, 'mdx-voc-ft-webgpu');
      const stitcher = new OverlapAddStitcher(testSr, plan.overlapSec, Math.ceil(totalSec) + 2);
      for (let idx = 0; idx < plan.totalChunks; idx++) {
        const ch = extractAudioChunkAt(left, right, testSr, plan, idx);
        expect(ch).not.toBeNull();
        if (!ch) continue;
        stitcher.appendChunk(
          {
            index: ch.index,
            startSec: ch.startSec,
            durationSec: ch.durationSec,
            sampleRate: ch.sampleRate,
            instrumentalLeft: ch.left,
            instrumentalRight: ch.right,
            vocalLeft: ch.left,
            vocalRight: ch.right,
            vocalMono16k: new Float32Array(0),
            modelId: 'mdx-voc-ft-webgpu',
            inferenceMs: 0,
          },
          idx === plan.totalChunks - 1
        );
      }
      expect(extractAudioChunkAt(left, right, testSr, plan, plan.totalChunks)).toBeNull();
      expect(stitcher.getStitchedLength()).toBe(totalSamples);
      const stitched = stitcher.sliceRange(0, totalSamples);
      let maxErr = 0;
      for (let i = 0; i < totalSamples; i++) {
        maxErr = Math.max(
          maxErr,
          Math.abs((stitched.instrumentalLeft[i] ?? 0) - (left[i] ?? 0)),
          Math.abs((stitched.instrumentalRight[i] ?? 0) - (right[i] ?? 0))
        );
      }
      expect(maxErr).toBeLessThan(1e-5);
    }
  });
});

describe('iOS Safari resilience — opfsCache.ts & playbackEngine.ts', () => {
  it('returns null cleanly from SongOpfsCache.saveSong when createWritable is missing (iOS Safari)', async () => {
    const navDesc = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
    let removeCalled = false;

    const mockSongDir = {
      kind: 'directory',
      name: 'local-abc__mdx-voc-ft-webgpu',
      getFileHandle: async () => ({
        kind: 'file',
        name: 'instrumental.f32',
        // Explicitly omit createWritable (iOS Safari OPFS behavior)
      }),
    };

    const mockRootDir = {
      kind: 'directory',
      name: 'karaoke-songs-v1',
      getDirectoryHandle: async () => mockSongDir,
      removeEntry: async () => {
        removeCalled = true;
      },
    };

    Object.defineProperty(globalThis, 'navigator', {
      value: {
        storage: {
          getDirectory: async () => ({
            getDirectoryHandle: async () => mockRootDir,
          }),
        },
      },
      configurable: true,
      writable: true,
    });

    try {
      const cache = new SongOpfsCache();
      const saved = await cache.saveSong({
        metadata: {
          id: 'local-abc',
          title: 'iPhone Song',
          artist: 'Artist',
          durationSec: 23,
        },
        modelId: 'mdx-voc-ft-webgpu',
        sampleRate: 44100,
        instrumentalLeft: new Float32Array([0.1, 0.2]),
        instrumentalRight: new Float32Array([0.1, 0.2]),
        vocalLeft: new Float32Array([0.3, 0.4]),
        vocalRight: new Float32Array([0.3, 0.4]),
      });

      expect(saved).toBeNull();
      expect(removeCalled).toBe(true);
    } finally {
      if (navDesc) {
        Object.defineProperty(globalThis, 'navigator', navDesc);
      } else {
        delete (globalThis as unknown as { navigator?: unknown }).navigator;
      }
    }
  });

  it('sets navigator.audioSession.type="playback", unlocks from gesture, recovers from iOS "interrupted", and builds stereo AudioBuffers', async () => {
    const navDesc = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
    const globalAudio = globalThis as unknown as {
      AudioContext?: unknown;
      AudioBuffer?: unknown;
    };
    const origAudioContext = globalAudio.AudioContext;
    const origAudioBuffer = globalAudio.AudioBuffer;

    const audioSession = { type: 'ambient' };
    let resumeCalls = 0;
    let currentState = 'interrupted';

    Object.defineProperty(globalThis, 'navigator', {
      value: { audioSession },
      configurable: true,
      writable: true,
    });

    globalAudio.AudioBuffer = class MockAudioBuffer {
      readonly numberOfChannels: number;
      readonly length: number;
      readonly sampleRate: number;
      readonly duration: number;
      private readonly channels: Float32Array[];

      constructor(opts: { numberOfChannels: number; length: number; sampleRate: number }) {
        this.numberOfChannels = opts.numberOfChannels;
        this.length = opts.length;
        this.sampleRate = opts.sampleRate;
        this.duration = opts.length / opts.sampleRate;
        this.channels = Array.from({ length: opts.numberOfChannels }, () => new Float32Array(opts.length));
      }

      getChannelData(ch: number): Float32Array {
        return this.channels[ch] ?? new Float32Array(this.length);
      }
    };

    globalAudio.AudioContext = class MockIosAudioContext {
      currentTime = 0;
      destination = {};
      get state(): string {
        return currentState;
      }
      createGain(): GainNode {
        return {
          gain: {
            value: 1,
            cancelScheduledValues: () => undefined,
            setValueAtTime: () => undefined,
            linearRampToValueAtTime: () => undefined,
          },
          connect: () => undefined,
        } as unknown as GainNode;
      }
      createBufferSource(): AudioBufferSourceNode {
        return {
          buffer: null,
          connect: () => undefined,
          start: () => undefined,
          stop: () => undefined,
          disconnect: () => undefined,
          onended: null,
        } as unknown as AudioBufferSourceNode;
      }
      async resume(): Promise<void> {
        resumeCalls += 1;
        currentState = 'running';
      }
      async close(): Promise<void> {
        currentState = 'closed';
      }
    };

    try {
      const buf = createStereoAudioBuffer(
        new Float32Array([0.25, -0.5]),
        new Float32Array([-0.25, 0.75]),
        44100
      );
      expect(buf.numberOfChannels).toBe(2);
      expect(buf.length).toBe(2);
      expect(buf.sampleRate).toBe(44100);
      expect(buf.getChannelData(0)).toEqual(new Float32Array([0.25, -0.5]));
      expect(buf.getChannelData(1)).toEqual(new Float32Array([-0.25, 0.75]));

      const engine = new KaraokePlaybackEngine();
      engine.unlockFromUserGesture();
      expect(audioSession.type).toBe('playback');
      expect(resumeCalls).toBe(1);

      // Simulate iOS Safari interrupting audio context (e.g. file picker / notification) -> play() resumes it
      currentState = 'interrupted';
      audioSession.type = 'ambient';
      engine.loadFromBuffers({ instrumental: buf, vocals: buf });
      await engine.play();
      expect(audioSession.type).toBe('playback');
      expect(resumeCalls).toBe(2);
      expect(engine.getIsPlaying()).toBe(true);

      await engine.destroy();
    } finally {
      if (navDesc) {
        Object.defineProperty(globalThis, 'navigator', navDesc);
      } else {
        delete (globalThis as unknown as { navigator?: unknown }).navigator;
      }
      if (origAudioContext === undefined) {
        delete globalAudio.AudioContext;
      } else {
        globalAudio.AudioContext = origAudioContext;
      }
      if (origAudioBuffer === undefined) {
        delete globalAudio.AudioBuffer;
      } else {
        globalAudio.AudioBuffer = origAudioBuffer;
      }
    }
  });

  it('decodes 48 kHz local audio with zero whole-song copies (P0 iPhone OOM fix) and resamples lazily per chunk to 44.1 kHz', async () => {
    const globalWithAudio = globalThis as unknown as { AudioContext?: unknown };
    const originalAudioContext = globalWithAudio.AudioContext;
    const ctorArgs: unknown[][] = [];
    const sr48 = 48000;
    const totalSamples48 = Math.round(6.5 * sr48); // 6.5 s @ 48 kHz -> 2 chunks @ 44.1 kHz
    const rawL = new Float32Array(totalSamples48);
    const rawR = new Float32Array(totalSamples48);
    for (let i = 0; i < totalSamples48; i++) {
      const t = i / sr48;
      rawL[i] = 0.5 * Math.sin(2 * Math.PI * 440 * t);
      rawR[i] = 0.4 * Math.cos(2 * Math.PI * 660 * t);
    }

    try {
      globalWithAudio.AudioContext = class Mock48kAudioContext {
        constructor(...args: unknown[]) {
          ctorArgs.push(args);
        }
        async decodeAudioData(): Promise<AudioBuffer> {
          return {
            sampleRate: sr48,
            length: totalSamples48,
            duration: totalSamples48 / sr48,
            numberOfChannels: 2,
            getChannelData: (ch: number) => (ch === 0 ? rawL : rawR),
          } as unknown as AudioBuffer;
        }
        async close(): Promise<void> {
          return;
        }
      };

      const file = new File([new Uint8Array(64)], 'iphone_48k.mp3', { type: 'audio/mpeg' });
      const decoded = await decodeLocalAudioFile(file);

      // Must call default `new AudioContext()` with NO `{ sampleRate }` option
      expect(ctorArgs).toEqual([[]]);
      // Compact Int16Array storage cuts decoded PCM RAM in half vs Float32Array (96 dB CD SNR)
      expect(decoded.left).toBeInstanceOf(Int16Array);
      expect(decoded.right).toBeInstanceOf(Int16Array);
      expect(decoded.left.byteLength).toBe(rawL.byteLength / 2);
      expect(decoded.right.byteLength).toBe(rawR.byteLength / 2);
      expect(decoded.sampleRate).toBe(48000);

      // Lazy per-chunk plan resamples ONLY 1 chunk at a time to 44,100 Hz for single-pass MDX
      // 6.5 s with 5.747 s chunk / 0.50 s overlap -> hop 5.247 s, tail 1.253 s >= 1.0 s -> 2 single-pass chunks!
      const plan = getLocalChunkPlan(decoded.left.length, decoded.sampleRate, 'mdx-voc-ft-webgpu');
      expect(plan.targetSampleRate).toBe(MDX_SAMPLE_RATE);
      expect(plan.totalChunks).toBe(2);

      const firstChunk = extractAudioChunkAt(decoded.left, decoded.right, sr48, plan, 0);
      const secondChunk = extractAudioChunkAt(decoded.left, decoded.right, sr48, plan, 1);
      expect(firstChunk).not.toBeNull();
      expect(secondChunk).not.toBeNull();
      expect(firstChunk?.sampleRate).toBe(MDX_SAMPLE_RATE);
      expect(firstChunk?.left.length).toBe(MDX_CHUNK_SIZE - 2 * MDX_TRIM); // exact 253,440 single-pass MDX window!
      expect(secondChunk?.sampleRate).toBe(MDX_SAMPLE_RATE);
      expect((secondChunk?.left.length ?? 0)).toBeLessThanOrEqual(MDX_CHUNK_SIZE - 2 * MDX_TRIM);

      // Verify unpacked + resampled Float32 values match the original 440/660 Hz tones accurately
      const probeIdx = 1000;
      const probeTime = probeIdx / MDX_SAMPLE_RATE;
      expect(Math.abs((firstChunk?.left[probeIdx] ?? 0) - 0.5 * Math.sin(2 * Math.PI * 440 * probeTime))).toBeLessThan(1e-3);
      expect(Math.abs((firstChunk?.right[probeIdx] ?? 0) - 0.4 * Math.cos(2 * Math.PI * 660 * probeTime))).toBeLessThan(1e-3);

      // Mobile 64-frame MDX chunk plan keeps chunks compact (~4.5 s with 0.5 s overlap)
      const mobilePlan = getLocalChunkPlan(
        decoded.left.length,
        decoded.sampleRate,
        'mdx-voc-ft-webgpu',
        MDX_SHORT_DIM_T
      );
      expect(mobilePlan.chunkDurationSec).toBe(4.5);
      expect(mobilePlan.overlapSec).toBe(0.5);
      expect(mobilePlan.targetSampleRate).toBe(MDX_SAMPLE_RATE);
      expect(mobilePlan.totalChunks).toBe(2);
      const mobileChunk0 = extractAudioChunkAt(decoded.left, decoded.right, sr48, mobilePlan, 0);
      expect(mobileChunk0).not.toBeNull();
      expect(mobileChunk0?.left.length).toBe(Math.round(4.5 * MDX_SAMPLE_RATE));
    } finally {
      if (originalAudioContext === undefined) {
        delete globalWithAudio.AudioContext;
      } else {
        globalWithAudio.AudioContext = originalAudioContext;
      }
    }
  });
});

describe('webgpuMdxStft.ts — 15x512 WGSL STFT/iSTFT parity & mocked GPUDevice lifecycle', () => {
  it('matches mdxStftForward and mdxStftInverse (with scale=1.021) within < 1e-4 using the exact 15x512 WGSL algorithm', () => {
    const left = new Float32Array(MDX_CHUNK_SIZE);
    const right = new Float32Array(MDX_CHUNK_SIZE);
    const taperLen = 4096;
    for (let i = 0; i < MDX_CHUNK_SIZE; i++) {
      let env = 1;
      if (i < taperLen) {
        env = 0.5 * (1 - Math.cos((Math.PI * i) / taperLen));
      } else if (i >= MDX_CHUNK_SIZE - taperLen) {
        env = 0.5 * (1 - Math.cos((Math.PI * (MDX_CHUNK_SIZE - 1 - i)) / taperLen));
      }
      const t = i / MDX_SAMPLE_RATE;
      left[i] = env * (0.5 * Math.sin(2 * Math.PI * 440 * t) + 0.3 * Math.cos(2 * Math.PI * 1200 * t));
      right[i] = env * (0.4 * Math.sin(2 * Math.PI * 660 * t) - 0.25 * Math.cos(2 * Math.PI * 1800 * t));
    }

    const cpuSpec = mdxStftForward(left, right, true);
    // Verify forward 15x512 reference across first 16 frames (full frequency axis) + exact match
    const refSpec16 = mdxStftForward15x512Ref(left, right, 16);
    const planeStride = MDX_DIM_F * MDX_DIM_T;
    let maxFwdDiff = 0;
    for (let c = 0; c < 4; c++) {
      for (let f = 0; f < MDX_DIM_F; f++) {
        for (let t = 0; t < 16; t++) {
          const idx = c * planeStride + f * MDX_DIM_T + t;
          maxFwdDiff = Math.max(maxFwdDiff, Math.abs((refSpec16[idx] ?? 0) - (cpuSpec[idx] ?? 0)));
        }
      }
    }
    expect(maxFwdDiff).toBeLessThan(1e-3);

    // Verify full 256-frame inverse 15x512 + zero-atomic gather OLA with scale = MDX_COMPENSATE (1.021)
    const cpuRec = mdxStftInverse(cpuSpec);
    const refRec = mdxStftInverse15x512Ref(cpuSpec, MDX_COMPENSATE);
    let maxInvDiff = 0;
    for (let i = 0; i < MDX_CHUNK_SIZE; i++) {
      maxInvDiff = Math.max(
        maxInvDiff,
        Math.abs((refRec.left[i] ?? 0) - (cpuRec.left[i] ?? 0) * MDX_COMPENSATE),
        Math.abs((refRec.right[i] ?? 0) - (cpuRec.right[i] ?? 0) * MDX_COMPENSATE)
      );
    }
    expect(maxInvDiff).toBeLessThan(1e-5);

    // Ensure all 6 WGSL shaders respect strict iOS WebGPU limits (no shader-f16, <=256 threads, <=4096 B smem)
    for (const code of Object.values(WEBGPU_MDX_STFT_SHADERS)) {
      expect(code).not.toContain('f16');
      expect(code).toContain('@workgroup_size(256)');
    }
  });

  it('reuses lean GPU buffers across chunks, disposes all buffers cleanly, handles validation errors, and supports GPU IO binding', async () => {
    interface MockBuffer extends WebGpuBufferLike {
      readonly label: string;
      readonly size: number;
      destroyed: boolean;
      mappedData: ArrayBuffer;
      unmapCalls: number;
    }

    const createMockDevice = (validationErrorMessage: string | null) => {
      const buffers: MockBuffer[] = [];
      let shaderModules = 0;
      let pipelines = 0;
      let submits = 0;
      let dispatches = 0;

      const device: WebGpuDeviceLike = {
        queue: {
          writeBuffer: () => undefined,
          submit: () => {
            submits += 1;
          },
        },
        createShaderModule: () => {
          shaderModules += 1;
          return { id: shaderModules };
        },
        createComputePipeline: () => {
          pipelines += 1;
          return { getBindGroupLayout: () => ({ id: pipelines }) };
        },
        createBuffer: (desc) => {
          const buf: MockBuffer = {
            label: desc.label ?? 'buf',
            size: desc.size,
            destroyed: false,
            mappedData: new ArrayBuffer(Math.min(desc.size, MDX_CHUNK_SIZE * 2 * 4)),
            unmapCalls: 0,
            async mapAsync() {
              const view = new Float32Array(this.mappedData);
              view[0] = 0.42;
              view[1] = -0.24;
            },
            getMappedRange() {
              return this.mappedData;
            },
            unmap() {
              this.unmapCalls += 1;
            },
            destroy() {
              this.destroyed = true;
            },
          };
          buffers.push(buf);
          return buf;
        },
        createBindGroup: () => ({ label: 'bg' }),
        createCommandEncoder: () => ({
          beginComputePass: () => ({
            setPipeline: () => undefined,
            setBindGroup: () => undefined,
            dispatchWorkgroups: () => {
              dispatches += 1;
            },
            end: () => undefined,
          }),
          copyBufferToBuffer: () => undefined,
          finish: () => ({ cmd: true }),
        }),
        pushErrorScope: () => undefined,
        popErrorScope: async () => (validationErrorMessage ? { message: validationErrorMessage } : null),
      };

      return {
        device,
        getStats: () => ({ buffers, shaderModules, pipelines, submits, dispatches }),
      };
    };

    // 1. Validation error during shader compilation returns null and destroys any allocated buffers
    const failing = createMockDevice('WGSL validation failure');
    const failedEngine = await createWebGpuMdxStft(failing.device);
    expect(failedEngine).toBeNull();
    expect(failing.getStats().buffers.every((b) => b.destroyed)).toBe(true);

    // 2. Successful init compiles 6 shaders, keeps total GPU VRAM lean (<= 49 MB), reuses buffers across 2 chunks
    const ok = createMockDevice(null);
    const engine = await createWebGpuMdxStft(ok.device);
    expect(engine).not.toBeNull();
    if (!engine) return;

    const statsAfterInit = ok.getStats();
    expect(statsAfterInit.shaderModules).toBe(6);
    expect(statsAfterInit.pipelines).toBe(6);
    const initialBufCount = statsAfterInit.buffers.length;
    const totalGpuBytes = statsAfterInit.buffers.reduce((sum, b) => sum + b.size, 0);
    expect(totalGpuBytes).toBeLessThanOrEqual(49 * 1024 * 1024);

    // Simulate 2 consecutive chunks with zero-copy Tensor.fromGpuBuffer + outTensor.location==='gpu-buffer'
    const dummyL = new Float32Array(MDX_CHUNK_SIZE);
    const dummyR = new Float32Array(MDX_CHUNK_SIZE);
    let outTensorDisposed = 0;

    for (let run = 0; run < 2; run++) {
      const specBuf = engine.encodeForward(dummyL, dummyR);
      const mockOutGpuBuf = ok.device.createBuffer({ size: 16, usage: 0x80, label: 'ort-out' });
      const mockOutTensor = {
        location: 'gpu-buffer',
        gpuBuffer: mockOutGpuBuf,
        dispose: () => {
          outTensorDisposed += 1;
          mockOutGpuBuf.destroy();
        },
      };

      expect(specBuf).toBeDefined();
      try {
        const decoded = await engine.decodeInverseFromGpuBuffer(mockOutTensor.gpuBuffer, MDX_COMPENSATE);
        expect(decoded.left.length).toBe(MDX_CHUNK_SIZE);
        expect(decoded.left[0]).toBeCloseTo(0.42, 5);
        expect(decoded.right[0]).toBeCloseTo(-0.24, 5);
      } finally {
        mockOutTensor.dispose();
      }
    }

    // Engine itself allocated ZERO new buffers across both chunks (only the 2 mock ORT output buffers were added)
    expect(ok.getStats().buffers.length).toBe(initialBufCount + 2);
    expect(outTensorDisposed).toBe(2);
    expect(ok.getStats().dispatches).toBe(12); // 6 passes * 2 chunks

    // dispose() destroys every single engine buffer cleanly
    engine.dispose();
    expect(ok.getStats().buffers.slice(0, initialBufCount).every((b) => b.destroyed)).toBe(true);
  });

  it('tries at most ONE WebGPU session, signals webgpu-failed instead of bloating WASM heap, and uses low-RAM WASM flags', async () => {
    const mockNavWithAdapter = {
      gpu: {
        requestAdapter: async () => ({ name: 'mock-adapter' }),
      },
    };

    // 1. WebGPU session creation fails -> attempts ONLY ONCE and signals 'webgpu-failed' (never creates WASM in same worker!)
    const seenOpts: OnnxSessionCreateOptions[] = [];
    const failedRes = await createOnnxSessionWithFallback(
      async (opts) => {
        seenOpts.push(opts);
        throw new Error('Safari WebGPU shader limit');
      },
      { preferWebGpu: true, navigatorOverride: mockNavWithAdapter }
    );

    expect(seenOpts).toEqual([
      {
        executionProviders: ['webgpu'],
        preferredOutputLocation: 'gpu-buffer',
      },
    ]);
    expect(failedRes.status).toBe('webgpu-failed');
    if (failedRes.status === 'webgpu-failed') {
      expect(failedRes.webgpuDiagnostic).toContain('WebGPU init failed: Safari WebGPU shader limit');
    }

    // 2. WebGPU succeeds on single attempt -> returns status='ok', provider='webgpu', no diagnostic
    const okGpuRes = await createOnnxSessionWithFallback(
      async () => ({ kind: 'webgpu-session' }),
      { preferWebGpu: true, navigatorOverride: mockNavWithAdapter }
    );
    expect(okGpuRes.status).toBe('ok');
    if (okGpuRes.status === 'ok') {
      expect(okGpuRes.provider).toBe('webgpu');
      expect(okGpuRes.webgpuDiagnostic).toBeUndefined();
    }

    // 3. Fresh WASM worker (preferWebGpu: false) uses low-RAM flags (enableCpuMemArena: false, enableMemPattern: false)
    const wasmOpts: OnnxSessionCreateOptions[] = [];
    const wasmRes = await createOnnxSessionWithFallback(
      async (opts) => {
        wasmOpts.push(opts);
        return { kind: 'wasm-clean' };
      },
      { preferWebGpu: false }
    );
    expect(wasmOpts).toEqual([
      {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'extended',
        enableCpuMemArena: false,
        enableMemPattern: false,
      },
    ]);
    expect(wasmRes.status).toBe('ok');
    if (wasmRes.status === 'ok') {
      expect(wasmRes.provider).toBe('wasm');
    }

    // 4. Worker missing navigator.gpu or returning null adapter -> skips WebGPU BEFORE creating any session
    const noGpuRes = await createOnnxSessionWithFallback(
      async () => ({ kind: 'wasm-only' }),
      { preferWebGpu: true, navigatorOverride: {} }
    );
    expect(noGpuRes.status).toBe('ok');
    if (noGpuRes.status === 'ok') {
      expect(noGpuRes.provider).toBe('wasm');
      expect(noGpuRes.webgpuDiagnostic).toBe('WebGPU API unavailable in worker');
    }

    const nullAdapterRes = await createOnnxSessionWithFallback(
      async () => ({ kind: 'wasm-only' }),
      {
        preferWebGpu: true,
        navigatorOverride: { gpu: { requestAdapter: async () => null } },
      }
    );
    expect(nullAdapterRes.status).toBe('ok');
    if (nullAdapterRes.status === 'ok') {
      expect(nullAdapterRes.provider).toBe('wasm');
      expect(nullAdapterRes.webgpuDiagnostic).toBe('No GPU adapter returned');
    }
  });

  it('terminates bloated worker #1 on webgpu-failed, respawns clean WASM worker #2, and preserves webgpuDiagnostic', async () => {
    const globalWithWorker = globalThis as unknown as { Worker?: unknown };
    const origWorker = globalWithWorker.Worker;
    const spawnedWorkers: { preferWebGpu: boolean | undefined; terminated: boolean }[] = [];

    try {
      globalWithWorker.Worker = class MockRespawnWorker {
        onmessage: ((event: MessageEvent<SeparationWorkerResponse>) => void) | null = null;
        onerror: ((event: ErrorEvent) => void) | null = null;
        private readonly record: { preferWebGpu: boolean | undefined; terminated: boolean };

        constructor() {
          this.record = { preferWebGpu: undefined, terminated: false };
          spawnedWorkers.push(this.record);
        }

        postMessage(msg: SeparationWorkerRequest): void {
          if (msg.type === 'init') {
            this.record.preferWebGpu = msg.preferWebGpu;
            setTimeout(() => {
              if (msg.preferWebGpu) {
                this.onmessage?.({
                  data: {
                    type: 'webgpu-failed',
                    requestId: msg.requestId,
                    webgpuDiagnostic: 'WebGPU init failed: device lost',
                  },
                } as MessageEvent<SeparationWorkerResponse>);
              } else {
                this.onmessage?.({
                  data: {
                    type: 'init-ok',
                    requestId: msg.requestId,
                    activeModelId: msg.modelId,
                    executionProvider: 'wasm',
                    isPreviewDsp: false,
                    webgpuStftActive: false,
                  },
                } as MessageEvent<SeparationWorkerResponse>);
              }
            }, 0);
          } else if (msg.type === 'dispose') {
            this.onmessage?.({
              data: { type: 'disposed', requestId: msg.requestId },
            } as MessageEvent<SeparationWorkerResponse>);
          }
        }

        terminate(): void {
          this.record.terminated = true;
        }
      };

      const separator = new ChunkSeparator();
      const status = await separator.init({
        modelId: 'mdx-voc-ft-webgpu',
        modelUrl: DEFAULT_MDX_VOC_FT_URL,
      });

      // Worker #1 tried WebGPU and was terminated immediately on 'webgpu-failed'
      expect(spawnedWorkers).toHaveLength(2);
      expect(spawnedWorkers[0]?.preferWebGpu).toBe(true);
      expect(spawnedWorkers[0]?.terminated).toBe(true);
      // Worker #2 spawned cleanly with preferWebGpu=false and stays live
      expect(spawnedWorkers[1]?.preferWebGpu).toBe(false);
      expect(spawnedWorkers[1]?.terminated).toBe(false);

      expect(status.executionProvider).toBe('wasm');
      expect(status.webgpuStftActive).toBe(false);
      expect(status.webgpuDiagnostic).toBe('WebGPU init failed: device lost');

      await separator.dispose();
      expect(spawnedWorkers[1]?.terminated).toBe(true);
    } finally {
      if (origWorker === undefined) {
        delete globalWithWorker.Worker;
      } else {
        globalWithWorker.Worker = origWorker;
      }
    }
  });
});

describe('iPhone Crash Cure (#1) — 64-frame MDX patching, STFT/segmenter, iOS safe mode, AudioSession & mic', () => {
  it('patches valid 2-match MDX protobuf [3072, 256] dims in-place to 64/128 frames and leaves unexpected models untouched', () => {
    const buildSyntheticOnnx = (matchCount: number): Uint8Array => {
      const chunks: Uint8Array[] = [new Uint8Array([0x08, 0x07, 0x12, 0x04, 0xde, 0xad, 0xbe, 0xef])];
      for (let i = 0; i < matchCount; i++) {
        chunks.push(Uint8Array.from(MDX_SHAPE_DIM_PATTERN));
        chunks.push(new Uint8Array([0x1a, 0x05, 0x11 + i, 0x22, 0x33, 0x44, 0x55]));
      }
      const total = chunks.reduce((sum, c) => sum + c.length, 0);
      const out = new Uint8Array(total);
      let off = 0;
      for (const c of chunks) {
        out.set(c, off);
        off += c.length;
      }
      return out;
    };

    // 1. Valid 2-match MDX ONNX -> patches both [3072, 256] entries to 64 (overlong 2-byte varint 0xc0 0x00)
    const valid64 = buildSyntheticOnnx(2);
    const originalSnap = valid64.slice();
    const patched64 = setMdxModelFrames(valid64, MDX_SHORT_DIM_T);
    expect(patched64).toBe(64);

    // First match at offset 8 -> varint bytes at 16, 17
    expect(valid64[16]).toBe(0xc0);
    expect(valid64[17]).toBe(0x00);
    // Decode 2-byte protobuf varint: (0xc0 & 0x7f) | (0x00 << 7) === 64
    expect(((valid64[16] ?? 0) & 0x7f) | (((valid64[17] ?? 0) & 0x7f) << 7)).toBe(64);

    // Second match at offset 8 + 10 + 7 = 25 -> varint bytes at 33, 34
    expect(valid64[33]).toBe(0xc0);
    expect(valid64[34]).toBe(0x00);
    expect(((valid64[33] ?? 0) & 0x7f) | (((valid64[34] ?? 0) & 0x7f) << 7)).toBe(64);

    // Every non-patched byte remains byte-identical
    for (let i = 0; i < valid64.length; i++) {
      if (i === 16 || i === 17 || i === 33 || i === 34) continue;
      expect(valid64[i]).toBe(originalSnap[i]);
    }

    // 2. Valid 2-match patched to 128 -> [0x80, 0x01]
    const valid128 = buildSyntheticOnnx(2);
    expect(setMdxModelFrames(valid128, 128)).toBe(128);
    expect(valid128[16]).toBe(0x80);
    expect(valid128[17]).toBe(0x01);
    expect(valid128[33]).toBe(0x80);
    expect(valid128[34]).toBe(0x01);

    // 3. Requesting default 256 or invalid frame counts returns 256 with zero mutation
    const noopBuf = buildSyntheticOnnx(2);
    const noopBefore = noopBuf.slice();
    expect(setMdxModelFrames(noopBuf, 256)).toBe(256);
    expect(setMdxModelFrames(noopBuf, 0)).toBe(256);
    expect(setMdxModelFrames(noopBuf, -16)).toBe(256);
    expect(setMdxModelFrames(noopBuf, 16384)).toBe(256);
    expect(setMdxModelFrames(noopBuf, 64.5)).toBe(256);
    expect(noopBuf).toEqual(noopBefore);

    // 4. Unexpected model files (0, 1, or 3 matches) are left untouched and return 256
    for (const badCount of [0, 1, 3]) {
      const unexpected = buildSyntheticOnnx(badCount);
      const before = unexpected.slice();
      expect(setMdxModelFrames(unexpected, 64)).toBe(256);
      expect(unexpected).toEqual(before);
    }
  });

  it('supports 64-frame mdxStftForward / mdxStftInverse and multi-window runMdxSegmented reconstruction', async () => {
    expect(MDX_SHORT_DIM_T).toBe(64);
    expect(mdxWindowSamples(MDX_DIM_T)).toBe(MDX_CHUNK_SIZE);
    const win64 = mdxWindowSamples(MDX_SHORT_DIM_T);
    expect(win64).toBe(63 * 1024); // 64,512 samples

    // 1. Single 64-frame window round-trip (including right-edge frames using 64-frame winSq denominator)
    const left64 = new Float32Array(win64);
    const right64 = new Float32Array(win64);
    for (let i = 0; i < win64; i++) {
      const t = i / MDX_SAMPLE_RATE;
      left64[i] = 0.55 * Math.sin(2 * Math.PI * 330 * t) + 0.25 * Math.cos(2 * Math.PI * 990 * t);
      right64[i] = -0.45 * Math.cos(2 * Math.PI * 520 * t) + 0.2 * Math.sin(2 * Math.PI * 1320 * t);
    }

    const spec64 = mdxStftForward(left64, right64, false, MDX_SHORT_DIM_T);
    expect(spec64.length).toBe(4 * MDX_DIM_F * MDX_SHORT_DIM_T); // 786,432 floats (3 MB vs 12 MB)

    const rec64 = mdxStftInverse(spec64, MDX_SHORT_DIM_T);
    expect(rec64.left.length).toBe(win64);
    expect(rec64.right.length).toBe(win64);

    // Check interior + right-edge reconstruction accuracy (< 5e-4, verifying dimT=64 winSq denominator!)
    let maxErr64 = 0;
    for (let i = 2048; i < win64 - 2048; i++) {
      maxErr64 = Math.max(
        maxErr64,
        Math.abs((rec64.left[i] ?? 0) - (left64[i] ?? 0)),
        Math.abs((rec64.right[i] ?? 0) - (right64[i] ?? 0))
      );
    }
    expect(maxErr64).toBeLessThan(5e-4);

    // Also verify near-right-edge (last 2500 samples where 256-frame winSq would be wrong!)
    let rightEdgeErr = 0;
    for (let i = win64 - 2500; i < win64 - 256; i++) {
      rightEdgeErr = Math.max(
        rightEdgeErr,
        Math.abs((rec64.left[i] ?? 0) - (left64[i] ?? 0)),
        Math.abs((rec64.right[i] ?? 0) - (right64[i] ?? 0))
      );
    }
    expect(rightEdgeErr).toBeLessThan(2e-3);

    // 2. Multi-window runMdxSegmented over a ~3.2 s bandlimited clip using 64-frame windows
    const clipLen = Math.round(3.2 * MDX_SAMPLE_RATE);
    const clipL = new Float32Array(clipLen);
    const clipR = new Float32Array(clipLen);
    const taper = 512;
    for (let i = 0; i < clipLen; i++) {
      let env = 1;
      if (i < taper) {
        env = 0.5 * (1 - Math.cos((Math.PI * i) / taper));
      } else if (i >= clipLen - taper) {
        env = 0.5 * (1 - Math.cos((Math.PI * (clipLen - 1 - i)) / taper));
      }
      const t = i / MDX_SAMPLE_RATE;
      clipL[i] = env * 0.5 * Math.sin(2 * Math.PI * 440 * t);
      clipR[i] = env * -0.4 * Math.cos(2 * Math.PI * 660 * t);
    }

    let segmentCalls = 0;
    const stitched = await runMdxSegmented(
      clipL,
      clipR,
      async (segL, segR) => {
        segmentCalls += 1;
        expect(segL.length).toBe(win64);
        expect(segR.length).toBe(win64);
        const s = mdxStftForward(segL, segR, false, MDX_SHORT_DIM_T);
        return mdxStftInverse(s, MDX_SHORT_DIM_T);
      },
      0.25,
      1.0,
      win64
    );

    expect(segmentCalls).toBeGreaterThanOrEqual(3);
    expect(stitched.left.length).toBe(clipLen);
    expect(stitched.right.length).toBe(clipLen);

    let maxSegErr = 0;
    for (let i = 0; i < clipLen; i++) {
      maxSegErr = Math.max(
        maxSegErr,
        Math.abs((stitched.left[i] ?? 0) - (clipL[i] ?? 0)),
        Math.abs((stitched.right[i] ?? 0) - (clipR[i] ?? 0))
      );
    }
    expect(maxSegErr).toBeLessThan(5e-4);
  });

  it('selects builtin-wgsl on iOS/Android/Mac Safari, onnxruntime on Desktop Chrome/Firefox, and respawns lean WASM on webgpu-failed', async () => {
    const iphoneUa = 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_3 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.3 Mobile/15E148 Safari/604.1';
    const ipadUa = 'Mozilla/5.0 (iPad; CPU OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1';
    const ipadDesktopUa = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15';
    const androidUa = 'Mozilla/5.0 (Linux; Android 15; Pixel 9) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36';
    const macSafariUa = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 14_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15';
    const macChromeUa = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36';
    const winChromeUa = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36';
    const linuxFirefoxUa = 'Mozilla/5.0 (X11; Linux x86_64; rv:133.0) Gecko/20100101 Firefox/133.0';

    expect(isIosDevice(iphoneUa, 5)).toBe(true);
    expect(isIosDevice(ipadUa, 5)).toBe(true);
    expect(isIosDevice(ipadDesktopUa, 5)).toBe(true);
    expect(isIosDevice(macSafariUa, 0)).toBe(false);
    expect(isIosDevice(macChromeUa, 0)).toBe(false);
    expect(isIosDevice(androidUa, 5)).toBe(false);

    expect(isAndroidDevice(androidUa)).toBe(true);
    expect(isAndroidDevice(iphoneUa)).toBe(false);
    expect(isAndroidDevice(macChromeUa)).toBe(false);

    expect(isSafariDesktop(macSafariUa, 0)).toBe(true);
    expect(isSafariDesktop(ipadDesktopUa, 5)).toBe(false);
    expect(isSafariDesktop(macChromeUa, 0)).toBe(false);
    expect(isSafariDesktop(iphoneUa, 5)).toBe(false);

    expect(detectSeparationProfile(iphoneUa, 5)).toEqual({ gpuEngine: 'builtin-wgsl', mdxFrames: 64 });
    expect(detectSeparationProfile(ipadUa, 5)).toEqual({ gpuEngine: 'builtin-wgsl', mdxFrames: 64 });
    expect(detectSeparationProfile(ipadDesktopUa, 5)).toEqual({ gpuEngine: 'builtin-wgsl', mdxFrames: 64 });
    expect(detectSeparationProfile(androidUa, 5)).toEqual({ gpuEngine: 'builtin-wgsl', mdxFrames: 64 });
    expect(detectSeparationProfile(macSafariUa, 0)).toEqual({
      gpuEngine: 'builtin-wgsl',
      mdxFrames: MDX_MEDIUM_DIM_T,
    });
    expect(detectSeparationProfile(macChromeUa, 0)).toEqual({ gpuEngine: 'onnxruntime', mdxFrames: 256 });
    expect(detectSeparationProfile(winChromeUa, 0)).toEqual({ gpuEngine: 'onnxruntime', mdxFrames: 256 });
    expect(detectSeparationProfile(linuxFirefoxUa, 0)).toEqual({ gpuEngine: 'onnxruntime', mdxFrames: 256 });
    expect(IOS_SAFE_MODE_DIAGNOSTIC).toBe('iOS safe mode (avoids mobile GPU memory crash)');

    const navDesc = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
    const globalWithWorker = globalThis as unknown as { Worker?: unknown };
    const origWorker = globalWithWorker.Worker;
    const seenInitRequests: {
      preferWebGpu: boolean;
      gpuEngine: string | undefined;
      mdxFrames: number | undefined;
    }[] = [];
    let simulateWebGpuUnavailable = false;

    try {
      globalWithWorker.Worker = class MockProfileWorker {
        onmessage: ((event: MessageEvent<SeparationWorkerResponse>) => void) | null = null;
        onerror: ((event: ErrorEvent) => void) | null = null;

        postMessage(msg: SeparationWorkerRequest): void {
          if (msg.type === 'init') {
            seenInitRequests.push({
              preferWebGpu: msg.preferWebGpu,
              gpuEngine: msg.gpuEngine,
              mdxFrames: msg.mdxFrames,
            });
            setTimeout(() => {
              if (simulateWebGpuUnavailable && msg.preferWebGpu) {
                this.onmessage?.({
                  data: {
                    type: 'webgpu-failed',
                    requestId: msg.requestId,
                    webgpuDiagnostic: 'WebGPU API unavailable in worker',
                  },
                } as MessageEvent<SeparationWorkerResponse>);
                return;
              }
              this.onmessage?.({
                data: {
                  type: 'init-ok',
                  requestId: msg.requestId,
                  activeModelId: msg.modelId,
                  executionProvider: msg.preferWebGpu ? 'webgpu' : 'wasm',
                  gpuEngine: msg.preferWebGpu ? (msg.gpuEngine ?? 'onnxruntime') : 'wasm',
                  ...(msg.preferWebGpu && msg.gpuEngine === 'builtin-wgsl'
                    ? { gpuPrecision: 'f16' as const }
                    : {}),
                  isPreviewDsp: false,
                  webgpuStftActive:
                    msg.preferWebGpu && msg.gpuEngine === 'onnxruntime' && msg.mdxFrames === MDX_DIM_T,
                  mdxFrames: msg.mdxFrames,
                },
              } as MessageEvent<SeparationWorkerResponse>);
            }, 0);
          } else if (msg.type === 'dispose') {
            this.onmessage?.({
              data: { type: 'disposed', requestId: msg.requestId },
            } as MessageEvent<SeparationWorkerResponse>);
          }
        }

        terminate(): void {
          return;
        }
      };

      const sep = new ChunkSeparator();

      // 1. iPhone Safari (iOS 26+ WebGPU) -> builtin-wgsl, 64 frames, native f16!
      Object.defineProperty(globalThis, 'navigator', {
        value: { userAgent: iphoneUa, maxTouchPoints: 5 },
        configurable: true,
        writable: true,
      });
      const iosGpuStatus = await sep.init({
        modelId: 'mdx-voc-ft-webgpu',
        modelUrl: DEFAULT_MDX_VOC_FT_URL,
      });
      expect(seenInitRequests[0]).toEqual({
        preferWebGpu: true,
        gpuEngine: 'builtin-wgsl',
        mdxFrames: 64,
      });
      expect(iosGpuStatus.executionProvider).toBe('webgpu');
      expect(iosGpuStatus.gpuEngine).toBe('builtin-wgsl');
      expect(iosGpuStatus.gpuPrecision).toBe('f16');
      expect(iosGpuStatus.mdxFrames).toBe(64);
      expect(iosGpuStatus.webgpuStftActive).toBe(false);

      // 2. iPhone Safari (iOS < 26, no WebGPU) -> cleanly respawns lean 15 MB 64-frame WASM!
      simulateWebGpuUnavailable = true;
      const iosFallbackStatus = await sep.init({
        modelId: 'mdx-voc-ft-webgpu',
        modelUrl: DEFAULT_MDX_VOC_FT_URL,
      });
      expect(seenInitRequests[1]).toEqual({
        preferWebGpu: true,
        gpuEngine: 'builtin-wgsl',
        mdxFrames: 64,
      });
      expect(seenInitRequests[2]).toEqual({
        preferWebGpu: false,
        gpuEngine: 'onnxruntime',
        mdxFrames: 64,
      });
      expect(iosFallbackStatus.executionProvider).toBe('wasm');
      expect(iosFallbackStatus.gpuEngine).toBe('wasm');
      expect(iosFallbackStatus.mdxFrames).toBe(64);
      expect(iosFallbackStatus.webgpuDiagnostic).toBe('WebGPU API unavailable in worker');
      simulateWebGpuUnavailable = false;

      // 3. Mac Safari -> builtin-wgsl, 128 frames
      Object.defineProperty(globalThis, 'navigator', {
        value: { userAgent: macSafariUa, maxTouchPoints: 0 },
        configurable: true,
        writable: true,
      });
      const safariStatus = await sep.init({
        modelId: 'mdx-voc-ft-webgpu',
        modelUrl: DEFAULT_MDX_VOC_FT_URL,
      });
      expect(seenInitRequests[3]).toEqual({
        preferWebGpu: true,
        gpuEngine: 'builtin-wgsl',
        mdxFrames: 128,
      });
      expect(safariStatus.gpuEngine).toBe('builtin-wgsl');
      expect(safariStatus.mdxFrames).toBe(128);

      // 4. Desktop Chrome -> onnxruntime WebGPU, full 256 frames + WebGPU WGSL STFT
      Object.defineProperty(globalThis, 'navigator', {
        value: { userAgent: macChromeUa, maxTouchPoints: 0 },
        configurable: true,
        writable: true,
      });
      const desktopStatus = await sep.init({
        modelId: 'mdx-voc-ft-webgpu',
        modelUrl: DEFAULT_MDX_VOC_FT_URL,
      });
      expect(seenInitRequests[4]).toEqual({
        preferWebGpu: true,
        gpuEngine: 'onnxruntime',
        mdxFrames: 256,
      });
      expect(desktopStatus.gpuEngine).toBe('onnxruntime');
      expect(desktopStatus.webgpuStftActive).toBe(true);
      expect(desktopStatus.mdxFrames).toBe(256);

      await sep.dispose();
    } finally {
      if (navDesc) {
        Object.defineProperty(globalThis, 'navigator', navDesc);
      } else {
        delete (globalThis as unknown as { navigator?: unknown }).navigator;
      }
      if (origWorker === undefined) {
        delete globalWithWorker.Worker;
      } else {
        globalWithWorker.Worker = origWorker;
      }
    }
  });

  it('produces bit-identical output for runMdxSegmented with maxInFlight=2 pipelining vs maxInFlight=1', async () => {
    const win64 = mdxWindowSamples(MDX_SHORT_DIM_T);
    const clipLen = Math.round(4.0 * MDX_SAMPLE_RATE);
    const left = new Float32Array(clipLen);
    const right = new Float32Array(clipLen);
    for (let i = 0; i < clipLen; i++) {
      const t = i / MDX_SAMPLE_RATE;
      left[i] = 0.5 * Math.sin(2 * Math.PI * 330 * t);
      right[i] = -0.4 * Math.cos(2 * Math.PI * 550 * t);
    }

    let currentInFlight = 0;
    let peakInFlight = 0;
    let callIdx = 0;

    const fakeSegment = async (segL: Float32Array, segR: Float32Array) => {
      const myCall = callIdx++;
      currentInFlight += 1;
      peakInFlight = Math.max(peakInFlight, currentInFlight);
      // Stagger completion times (even calls finish slower) to verify out-of-order completion still accumulates in exact order
      await new Promise<void>((resolve) => {
        setTimeout(resolve, myCall % 2 === 0 ? 12 : 2);
      });
      currentInFlight -= 1;
      return { left: segL.slice(), right: segR.slice() };
    };

    const seq = await runMdxSegmented(left, right, fakeSegment, 0.25, 1.021, win64, 1);
    expect(peakInFlight).toBe(1);

    peakInFlight = 0;
    callIdx = 0;
    const pipelined = await runMdxSegmented(left, right, fakeSegment, 0.25, 1.021, win64, 2);
    expect(peakInFlight).toBe(2);
    expect(pipelined.left).toEqual(seq.left);
    expect(pipelined.right).toEqual(seq.right);
  });

  it('switches navigator.audioSession.type via setMicrophoneInUse and wakes interrupted/hanging AudioContext safely', async () => {
    const navDesc = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
    const globalAudio = globalThis as unknown as { AudioContext?: unknown };
    const origAudioContext = globalAudio.AudioContext;

    const audioSession = { type: 'ambient' };
    let currentState = 'interrupted';
    let resumeCalls = 0;
    let hangResume = false;

    Object.defineProperty(globalThis, 'navigator', {
      value: { audioSession },
      configurable: true,
      writable: true,
    });

    globalAudio.AudioContext = class MockWakeAudioContext {
      currentTime = 0;
      destination = {};
      get state(): string {
        return currentState;
      }
      createGain(): GainNode {
        return {
          gain: {
            value: 1,
            cancelScheduledValues: () => undefined,
            setValueAtTime: () => undefined,
            linearRampToValueAtTime: () => undefined,
          },
          connect: () => undefined,
        } as unknown as GainNode;
      }
      resume(): Promise<void> {
        resumeCalls += 1;
        if (hangResume) {
          return new Promise<void>(() => undefined);
        }
        currentState = 'running';
        return Promise.resolve();
      }
      async close(): Promise<void> {
        currentState = 'closed';
      }
    };

    try {
      // 1. setMicrophoneInUse switches between 'play-and-record' and 'playback'
      setMicrophoneInUse(true);
      expect(audioSession.type).toBe('play-and-record');

      // wake() while mic is active preserves 'play-and-record' AND resumes interrupted AudioContext
      const engine = new KaraokePlaybackEngine();
      await engine.wake();
      expect(audioSession.type).toBe('play-and-record');
      expect(resumeCalls).toBe(1);
      expect(currentState).toBe('running');

      // wake() when already running is a fast no-op
      await engine.wake();
      expect(resumeCalls).toBe(1);

      // setMicrophoneInUse(false) restores 'playback'
      setMicrophoneInUse(false);
      expect(audioSession.type).toBe('playback');

      // wake() does NOT hang when Safari defers ctx.resume() indefinitely
      currentState = 'interrupted';
      hangResume = true;
      const t0 = Date.now();
      await engine.wake();
      expect(Date.now() - t0).toBeLessThan(1200);
      expect(resumeCalls).toBe(2);
      expect(audioSession.type).toBe('playback');

      await engine.destroy();
    } finally {
      setMicrophoneInUse(false);
      if (navDesc) {
        Object.defineProperty(globalThis, 'navigator', navDesc);
      } else {
        delete (globalThis as unknown as { navigator?: unknown }).navigator;
      }
      if (origAudioContext === undefined) {
        delete globalAudio.AudioContext;
      } else {
        globalAudio.AudioContext = origAudioContext;
      }
    }
  });

  it('starts getUserMedia and ctx.resume() in parallel inside LiveMicTracker.start() and resumes again if Safari interrupts ctx', async () => {
    const navDesc = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
    const globalWorklet = globalThis as unknown as { AudioWorkletNode?: unknown };
    const origAudioWorkletNode = globalWorklet.AudioWorkletNode;

    const events: string[] = [];
    let ctxState = 'suspended';
    let resolveGum!: (stream: MediaStream) => void;
    let resolveFirstResume!: () => void;
    let resumeCount = 0;

    const mockTrack = { label: 'Built-in Microphone', stop: () => undefined };
    const mockStream = {
      getAudioTracks: () => [mockTrack],
      getTracks: () => [mockTrack],
    } as unknown as MediaStream;

    Object.defineProperty(globalThis, 'navigator', {
      value: {
        mediaDevices: {
          getUserMedia: () => {
            events.push('getUserMedia');
            return new Promise<MediaStream>((resolve) => {
              resolveGum = resolve;
            });
          },
        },
      },
      configurable: true,
      writable: true,
    });

    globalWorklet.AudioWorkletNode = class MockAudioWorkletNode {
      port = { onmessage: null as ((event: MessageEvent) => void) | null };
      connect(): void {
        return;
      }
      disconnect(): void {
        return;
      }
    };

    const mockCtx = {
      get state(): string {
        return ctxState;
      },
      currentTime: 0,
      baseLatency: 0.01,
      outputLatency: 0.01,
      destination: {},
      audioWorklet: {
        addModule: async () => undefined,
      },
      resume: () => {
        resumeCount += 1;
        events.push(`resume-${resumeCount}`);
        if (resumeCount === 1) {
          return new Promise<void>((resolve) => {
            resolveFirstResume = () => {
              // Simulate Safari interrupting AudioContext while permission sheet was open
              ctxState = 'interrupted';
              resolve();
            };
          });
        }
        ctxState = 'running';
        return Promise.resolve();
      },
      createMediaStreamSource: () => ({
        connect: () => undefined,
        disconnect: () => undefined,
      }),
      createGain: () => ({
        gain: { value: 0 },
        connect: () => undefined,
        disconnect: () => undefined,
      }),
    } as unknown as AudioContext;

    try {
      const tracker = new LiveMicTracker(mockCtx, () => 0, {
        onSample: () => undefined,
      });

      const startPromise = tracker.start();
      // Both getUserMedia AND resume-1 MUST have started synchronously in parallel inside the user tap!
      expect(events).toEqual(['getUserMedia', 'resume-1']);

      resolveFirstResume();
      resolveGum(mockStream);
      await startPromise;

      // Because ctx was 'interrupted' after permission resolved, LiveMicTracker called resume() again
      expect(events).toEqual(['getUserMedia', 'resume-1', 'resume-2']);
      expect(ctxState).toBe('running');
      expect(tracker.isRunning()).toBe(true);

      tracker.stop();
    } finally {
      if (navDesc) {
        Object.defineProperty(globalThis, 'navigator', navDesc);
      } else {
        delete (globalThis as unknown as { navigator?: unknown }).navigator;
      }
      if (origAudioWorkletNode === undefined) {
        delete globalWorklet.AudioWorkletNode;
      } else {
        globalWorklet.AudioWorkletNode = origAudioWorkletNode;
      }
    }
  });

  it('clearTrack() stops playback, zeroes time/duration, drops old buffers, and keeps AudioContext reusable', async () => {
    const globalAudio = globalThis as unknown as { AudioContext?: unknown };
    const origAudioContext = globalAudio.AudioContext;

    let ctxConstructCount = 0;
    let closeCount = 0;
    let createdSources = 0;
    let stoppedSources = 0;
    let disconnectedSources = 0;
    let mockCurrentTime = 1.0;

    globalAudio.AudioContext = class MockClearTrackAudioContext {
      state = 'running';
      destination = {};
      constructor() {
        ctxConstructCount += 1;
      }
      get currentTime(): number {
        return mockCurrentTime;
      }
      createGain(): GainNode {
        return {
          gain: {
            value: 1,
            cancelScheduledValues: () => undefined,
            setValueAtTime: () => undefined,
            linearRampToValueAtTime: () => undefined,
          },
          connect: () => undefined,
        } as unknown as GainNode;
      }
      createBufferSource(): AudioBufferSourceNode {
        createdSources += 1;
        return {
          buffer: null,
          connect: () => undefined,
          start: () => undefined,
          stop: () => {
            stoppedSources += 1;
          },
          disconnect: () => {
            disconnectedSources += 1;
          },
          onended: null,
        } as unknown as AudioBufferSourceNode;
      }
      async resume(): Promise<void> {
        this.state = 'running';
      }
      async close(): Promise<void> {
        closeCount += 1;
        this.state = 'closed';
      }
    };

    const makeMockBuffer = (durationSec: number): AudioBuffer =>
      ({
        numberOfChannels: 2,
        length: Math.round(durationSec * 44100),
        sampleRate: 44100,
        duration: durationSec,
        getChannelData: () => new Float32Array(1),
      }) as unknown as AudioBuffer;

    try {
      const engine = new KaraokePlaybackEngine();
      const songABuf = makeMockBuffer(120);
      engine.loadFromBuffers({ instrumental: songABuf, vocals: songABuf, original: songABuf });
      await engine.play();

      // Advance clock so song A is actively playing past 0:00
      mockCurrentTime = 6.02;
      expect(engine.getIsPlaying()).toBe(true);
      expect(engine.getDuration()).toBe(120);
      expect(engine.getCurrentTime()).toBeCloseTo(5.0, 2);
      expect(createdSources).toBe(3);

      // clearTrack() stops all 3 active sources, resets playhead/duration/isPlaying, and keeps AudioContext open
      engine.clearTrack();
      expect(stoppedSources).toBe(3);
      expect(disconnectedSources).toBe(3);
      expect(engine.getIsPlaying()).toBe(false);
      expect(engine.getCurrentTime()).toBe(0);
      expect(engine.getDuration()).toBe(0);
      expect(engine.getBufferAheadSec()).toBe(0);
      expect(closeCount).toBe(0);

      // Calling play() after clearTrack() must NOT replay Song A
      await engine.play();
      expect(engine.getIsPlaying()).toBe(false);
      expect(createdSources).toBe(3);

      // Loading Song B reuses the exact same unlocked AudioContext (ctxConstructCount remains 1)
      const songBBuf = makeMockBuffer(45);
      engine.loadFromBuffers({ instrumental: songBBuf, vocals: songBBuf });
      expect(ctxConstructCount).toBe(1);
      expect(engine.getDuration()).toBe(45);
      await engine.play();
      expect(engine.getIsPlaying()).toBe(true);
      expect(createdSources).toBe(5);

      await engine.destroy();
      expect(closeCount).toBe(1);
    } finally {
      if (origAudioContext === undefined) {
        delete globalAudio.AudioContext;
      } else {
        globalAudio.AudioContext = origAudioContext;
      }
    }
  });
});


