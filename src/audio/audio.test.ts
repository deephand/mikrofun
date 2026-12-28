import { describe, expect, it } from 'vitest';

import type { AudioChunk, ModelLoadProgress, SeparatedChunk } from '../types/karaoke';
import {
  ChunkSeparator,
  OverlapAddStitcher,
  RollingTabCapture,
  SongOpfsCache,
  YT_PLAYER_STATE,
  buildCacheKey,
  createCrossfadeWindow,
  downsampleStereoTo16kMono,
  fetchYouTubeOEmbed,
  mapYouTubePlayerState,
  parseYouTubeTimestamp,
  parseYouTubeUrl,
  separateMidSideChunk,
  shouldSeekVideoForDrift,
} from './index';
import type { SeparationWorkerRequest, SeparationWorkerResponse } from './index';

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
