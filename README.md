# MikroFun — Pure-Browser Desktop Chrome Karaoke Stage

A clean, modular TypeScript + Vite 6 + Tailwind CSS v4 pure-browser karaoke application featuring:
- **Single-Tab Embedded YouTube Capture**: Paste any YouTube URL to record cleanly inside the same tab (`getDisplayMedia` with `preferCurrentTab: true` and `suppressLocalAudioPlayback: true`, zero popup windows), automatically pausing capture on YouTube buffering/pause, separating vocals in a Web Worker (optional WebGPU ONNX model or zero-download Mid/Side DSP preview), correcting lyric drift, and saving stems to browser OPFS for instant `< 1 s` replay.
- **Editorial Hug Cinema Stage**: Darkened muted YouTube video backdrop behind an adjustable scrim (with graceful ambient fallback), Apple Music Sing multi-line left-aligned scrolling lyrics with 60 fps progressive `--fill` word sweeps, sleek full-width bottom **Melody Ribbon** (`3.8 s` lookahead, F0 contours, live voice trail), circular SVG accuracy ring, and live `AudioWorklet` McLeod Pitch Method (MPM) microphone scoring (`0–10,000` pts, octave-invariant `mod 12`, plus mic-free **Simulate Singing** mode).
- **Minimal Cinema Controls**: Ultra-slim bottom bar (`Play/Pause`, timeline scrubber, `Mic`) paired with a frosted top-right **`⚙ Settings`** menu housing Display (`Melody Ribbon`, `Score & Ring`, `Romanization`, `Video Scrim`), Audio (`Karaoke/Original`, `Guide Vocal`, `Speaker Mode`), and Singing & Sync controls.

## Live App

Open **[https://deephand.github.io/mikrofun/](https://deephand.github.io/mikrofun/)** in **Desktop Chrome** (HTTPS enabled for `getDisplayMedia`, `getUserMedia`, `AudioWorklet`, WebGPU, and OPFS).

## Quick Start

```bash
git clone https://github.com/deephand/mikrofun.git
cd mikrofun
npm install
npm run dev
```

Open the printed `http://localhost:5173` URL in **Desktop Chrome** (recommended for single-tab `getDisplayMedia` capture with `suppressLocalAudioPlayback`).

## Scripts

```bash
npm run typecheck   # Strict TypeScript check (tsc --noEmit)
npm run test        # Vitest unit tests (audio, lyrics, pitch, UI status)
npm run build       # Typecheck + production Vite bundle (relative base './' for GitHub Pages)
npm run preview     # Serve production build locally
```

## Module Layout

- `src/types/karaoke.ts` — Shared strict TypeScript interfaces (zero `any`)
- `src/audio/` — YouTube URL/oEmbed/IFrame player, single-tab `RollingTabCapture`, COLA Hann `OverlapAddStitcher`, Web Worker `ChunkSeparator`, `SongOpfsCache`, and `KaraokePlaybackEngine`
- `src/lyrics/` — YouTube title cleaner, LRC/ELRC/`lyricsfile` parser, CORS LRCLIB + SponsorBlock client, Hangul/multilingual romanizer, bleed-adaptive VAD drift detector, and CTC Viterbi aligner
- `src/pitch/` — McLeod Pitch Method (MPM), `AudioWorklet` live mic tracker, offline melody/note-bar extractor, and cosine pitch-scoring engine
- `src/ui/` — 60 fps `PitchStageCanvas`, Apple Music Sing `LyricsOverlayController`, `RollingCaptureController`, stage layout/bindings, modals, status formatters, and `AppController`
- `public/worklets/` — Zero-allocation `capture-processor.js` and `mpm-processor.js` AudioWorklets
