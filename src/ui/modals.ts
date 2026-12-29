/**
 * Compact modal controllers for:
 *  1. **Choose or Paste Lyrics Modal** — renders up to 5 ranked LRCLIB `Suggested Matches`
 *     (with 2-line preview snippets and 1-click `Use` / `Selected` state) above the manual
 *     `.lrc` / plain-text textarea.
 *  2. **Saved Songs Modal** — lists locally saved songs (`CachedSongEntry[]`)
 *     for instant replay or deletion, plus clean `localStorage` persistence for
 *     the optional Advanced Audio Separation custom model URL.
 */

import { createManualLyricsTrack } from '../lyrics';
import type { CachedSongEntry, LyricMatchCandidate, LyricsTrack } from '../types/karaoke';
import { escapeHtml, formatBytes, formatTime, requireElement } from './formatters';

const ONNX_URL_STORAGE_KEY = 'web-karaoke:onnx-model-url';

export interface StageModalsCallbacks {
  readonly getDurationSec: () => number;
  readonly onApplyLyrics: (track: LyricsTrack) => void;
  readonly onSelectCandidate: (candidate: LyricMatchCandidate) => void;
  readonly onAiPrecisionSync: (rawText: string) => void;
  readonly onPlayCachedSong: (cacheKey: string) => void;
  readonly onDeleteCachedSong: (cacheKey: string) => Promise<void>;
}

export interface OpenLyricsModalOptions {
  readonly hasVocalAudio?: boolean;
  readonly aiSyncBusy?: boolean;
  readonly modelCached?: boolean;
}

const AI_SYNC_HINT_UNCACHED =
  'AI Precision Sync aligns every word to the vocals · one-time ~303 MB download (uses extra RAM)';
const AI_SYNC_HINT_CACHED =
  'AI Precision Sync aligns every word to the vocals · ready locally';

/** Manages both the Choose/Paste Lyrics modal and the Saved Songs modal. */
export class StageModalsController {
  private readonly lyricsBackdrop: HTMLElement;
  private readonly lyricsTextarea: HTMLTextAreaElement;
  private readonly aiSyncBtn: HTMLButtonElement;
  private readonly aiSyncHintEl: HTMLElement;
  private readonly candidatesSection: HTMLElement;
  private readonly candidatesList: HTMLElement;
  private readonly cacheBackdrop: HTMLElement;
  private readonly cacheList: HTMLElement;
  private readonly callbacks: StageModalsCallbacks;

  private currentCandidates: readonly LyricMatchCandidate[] = [];
  private hasVocalAudio = false;
  private aiSyncBusy = false;

  public constructor(root: HTMLElement, callbacks: StageModalsCallbacks) {
    this.callbacks = callbacks;
    this.lyricsBackdrop = requireElement<HTMLElement>(root, '[data-testid="lyrics-modal"]');
    this.lyricsTextarea = requireElement<HTMLTextAreaElement>(root, '[data-testid="lyrics-modal-textarea"]');
    this.aiSyncBtn = requireElement<HTMLButtonElement>(root, '[data-testid="lyrics-ai-sync-btn"]');
    this.aiSyncHintEl = requireElement<HTMLElement>(root, '[data-testid="lyrics-ai-sync-hint"]');
    this.candidatesSection = requireElement<HTMLElement>(root, '[data-testid="lyrics-candidates-section"]');
    this.candidatesList = requireElement<HTMLElement>(root, '[data-testid="lyrics-candidates-list"]');
    this.cacheBackdrop = requireElement<HTMLElement>(root, '[data-testid="cache-modal"]');
    this.cacheList = requireElement<HTMLElement>(root, '[data-testid="cache-modal-list"]');

    this.bindEvents(root);
  }

  public openLyricsModal(
    initialText = '',
    candidates: readonly LyricMatchCandidate[] = [],
    activeLrclibId?: number,
    options?: OpenLyricsModalOptions,
  ): void {
    this.currentCandidates = candidates.slice(0, 5);
    this.renderLyricsCandidates(this.currentCandidates, activeLrclibId);

    if (options?.hasVocalAudio !== undefined) {
      this.hasVocalAudio = options.hasVocalAudio;
    }
    if (options?.aiSyncBusy !== undefined) {
      this.aiSyncBusy = options.aiSyncBusy;
    }
    if (options?.modelCached !== undefined) {
      this.setAiSyncModelCached(options.modelCached);
    }

    if (initialText) {
      this.lyricsTextarea.value = initialText;
    }
    this.lyricsBackdrop.classList.remove('hidden');
    this.lyricsBackdrop.classList.add('flex');
    this.autoSizeLyricsTextarea();
    this.syncAiSyncButtonState();
    if (this.currentCandidates.length === 0) {
      this.lyricsTextarea.focus();
    }
  }

  public setAiSyncModelCached(cached: boolean): void {
    this.aiSyncHintEl.textContent = cached ? AI_SYNC_HINT_CACHED : AI_SYNC_HINT_UNCACHED;
  }

  public setAiSyncBusy(busy: boolean): void {
    this.aiSyncBusy = busy;
    this.syncAiSyncButtonState();
  }

  private syncAiSyncButtonState(): void {
    const hasText = this.lyricsTextarea.value.trim().length > 0;
    const canSync = this.hasVocalAudio && hasText && !this.aiSyncBusy;
    this.aiSyncBtn.disabled = !canSync;
    this.aiSyncBtn.setAttribute('aria-disabled', canSync ? 'false' : 'true');
    if (this.aiSyncBusy) {
      this.aiSyncBtn.title = 'Lyric sync is already running';
    } else if (!this.hasVocalAudio) {
      this.aiSyncBtn.title = 'Load a song first to sync lyrics to its vocals';
    } else if (!hasText) {
      this.aiSyncBtn.title = 'Paste lyrics above to align word-by-word';
    } else {
      this.aiSyncBtn.title = 'Align every word to the vocals';
    }
  }

  private autoSizeLyricsTextarea(): void {
    const maxPx = Math.min(380, Math.max(180, Math.round(window.innerHeight * 0.45)));
    this.lyricsTextarea.style.height = 'auto';
    const nextHeight = Math.min(Math.max(this.lyricsTextarea.scrollHeight, 120), maxPx);
    this.lyricsTextarea.style.height = `${nextHeight}px`;
  }

  public closeLyricsModal(): void {
    this.lyricsBackdrop.classList.add('hidden');
    this.lyricsBackdrop.classList.remove('flex');
  }

  public isLyricsModalOpen(): boolean {
    return !this.lyricsBackdrop.classList.contains('hidden');
  }

  public renderLyricsCandidates(
    candidates: readonly LyricMatchCandidate[],
    activeLrclibId?: number,
  ): void {
    if (candidates.length === 0) {
      this.candidatesSection.classList.add('hidden');
      this.candidatesList.innerHTML = '';
      return;
    }

    this.candidatesSection.classList.remove('hidden');
    this.candidatesList.innerHTML = candidates
      .map((cand, index) => {
        const isSelected = activeLrclibId !== undefined && cand.id === activeLrclibId;
        const durationPill =
          cand.durationSec !== undefined && cand.durationSec > 0
            ? `<span data-testid="lyrics-candidate-duration" class="px-2 py-0.5 rounded-full text-xs font-mono tabular-nums bg-white/10 text-zinc-200 border border-white/15">${escapeHtml(formatTime(cand.durationSec))}</span>`
            : '';
        const preview = cand.previewLines.filter(Boolean).slice(0, 2).join(' / ');
        const syncBadge = cand.isSynced
          ? '<span class="px-2 py-0.5 rounded-full text-xs font-semibold bg-emerald-500/20 text-emerald-200 border border-emerald-400/35">Synced</span>'
          : '<span class="px-2 py-0.5 rounded-full text-xs font-semibold bg-amber-500/20 text-amber-200 border border-amber-400/35">Plain</span>';
        const actionHtml = isSelected
          ? '<span data-testid="lyrics-candidate-selected" class="px-2.5 py-1 rounded-lg bg-emerald-500/20 border border-emerald-400/40 text-xs font-semibold text-emerald-200">Selected</span>'
          : `<button type="button" data-action="use-candidate" data-candidate-index="${index}" class="px-3 py-1 rounded-lg bg-violet-600 hover:bg-violet-500 text-xs font-semibold text-white transition cursor-pointer">Use</button>`;

        return `
          <div data-testid="lyrics-candidate-item" class="flex items-start justify-between gap-3 p-3 rounded-xl bg-zinc-900/85 border ${
            isSelected ? 'border-emerald-400/45' : 'border-white/10 hover:border-violet-400/45'
          } transition">
            <div class="min-w-0 flex-1 space-y-1">
              <div class="flex flex-wrap items-center gap-1.5 min-w-0">
                <span class="text-xs sm:text-sm font-semibold text-zinc-100 truncate">${escapeHtml(cand.trackName)}</span>
                ${syncBadge}
                ${durationPill}
              </div>
              <div class="text-xs text-zinc-400 truncate">
                ${escapeHtml(cand.artistName)}
              </div>
              ${
                preview
                  ? `<div data-testid="lyrics-candidate-preview" class="text-xs text-zinc-300/90 italic truncate">“${escapeHtml(preview)}”</div>`
                  : ''
              }
            </div>
            <div class="shrink-0 pt-0.5">${actionHtml}</div>
          </div>`;
      })
      .join('');
  }

  public openCacheModal(entries: readonly CachedSongEntry[], storageAvailable: boolean): void {
    this.renderCacheEntries(entries, storageAvailable);
    this.cacheBackdrop.classList.remove('hidden');
    this.cacheBackdrop.classList.add('flex');
  }

  public closeCacheModal(): void {
    this.cacheBackdrop.classList.add('hidden');
    this.cacheBackdrop.classList.remove('flex');
  }

  public renderCacheEntries(entries: readonly CachedSongEntry[], storageAvailable: boolean): void {
    if (!storageAvailable) {
      this.cacheList.innerHTML = `
        <div class="p-4 rounded-xl bg-zinc-900/80 border border-white/10 text-sm text-zinc-400">
          Local browser storage is unavailable in this window (for example, Private/Incognito mode).
        </div>`;
      return;
    }

    if (entries.length === 0) {
      this.cacheList.innerHTML = `
        <div class="p-5 rounded-xl bg-zinc-900/70 border border-white/10 text-center text-sm text-zinc-400">
          No saved songs yet. Paste a YouTube link above—once prepared, it's saved here so you can sing it again anytime.
        </div>`;
      return;
    }

    this.cacheList.innerHTML = entries
      .map(
        (entry) => `
          <div class="flex items-center justify-between gap-3 p-3 rounded-xl bg-zinc-900/80 border border-white/10 hover:border-violet-400/40 transition">
            <div class="min-w-0">
              <div class="text-sm font-semibold text-zinc-100 truncate">${escapeHtml(entry.metadata.title)}</div>
              <div class="text-xs text-zinc-400 truncate">
                ${escapeHtml(entry.metadata.artist)} · ${formatTime(entry.durationSec)} · ${formatBytes(entry.totalBytes)}
              </div>
              <div class="mt-1 flex items-center gap-1.5">
                <span class="px-2 py-0.5 rounded-full text-xs font-semibold ${
                  entry.modelId === 'dsp-midside'
                    ? 'bg-amber-500/20 text-amber-300 border border-amber-400/30'
                    : entry.modelId === 'roformer-webgpu'
                      ? 'bg-violet-500/20 text-violet-200 border border-violet-400/35'
                      : 'bg-emerald-500/20 text-emerald-300 border border-emerald-400/30'
                }">${
                  entry.modelId === 'dsp-midside'
                    ? 'Fast'
                    : entry.modelId === 'roformer-webgpu'
                      ? 'Advanced'
                      : 'AI'
                }</span>
                ${entry.hasPitchBars ? '<span class="text-xs text-sky-300">Melody</span>' : ''}
                ${entry.hasLyrics ? '<span class="text-xs text-violet-300">Lyrics</span>' : ''}
              </div>
            </div>
            <div class="flex items-center gap-1.5 shrink-0">
              <button
                type="button"
                data-action="play-cached"
                data-key="${escapeHtml(entry.cacheKey)}"
                class="px-3 py-1.5 rounded-lg bg-violet-600 hover:bg-violet-500 text-xs font-semibold text-white transition cursor-pointer"
              >Replay</button>
              <button
                type="button"
                data-action="delete-cached"
                data-key="${escapeHtml(entry.cacheKey)}"
                class="px-2.5 py-1.5 rounded-lg bg-zinc-800 hover:bg-rose-600/80 text-xs font-medium text-zinc-300 hover:text-white transition cursor-pointer"
                aria-label="Delete saved song"
              >Delete</button>
            </div>
          </div>`,
      )
      .join('');
  }

  public getOnnxModelUrl(): string {
    try {
      return window.localStorage.getItem(ONNX_URL_STORAGE_KEY) ?? '';
    } catch {
      return '';
    }
  }

  public saveOnnxModelUrl(url: string): void {
    try {
      const trimmed = url.trim();
      if (trimmed) {
        window.localStorage.setItem(ONNX_URL_STORAGE_KEY, trimmed);
      } else {
        window.localStorage.removeItem(ONNX_URL_STORAGE_KEY);
      }
    } catch {
      // Ignore storage quota / privacy mode errors.
    }
  }

  private bindEvents(root: HTMLElement): void {
    const closeLyricsBtn = requireElement<HTMLButtonElement>(root, '[data-testid="lyrics-modal-close"]');
    const applyLyricsBtn = requireElement<HTMLButtonElement>(root, '[data-testid="lyrics-modal-apply"]');
    const closeCacheBtn = requireElement<HTMLButtonElement>(root, '[data-testid="cache-modal-close"]');

    closeLyricsBtn.addEventListener('click', () => this.closeLyricsModal());
    this.lyricsTextarea.addEventListener('input', () => {
      this.autoSizeLyricsTextarea();
      this.syncAiSyncButtonState();
    });
    this.aiSyncBtn.addEventListener('click', () => {
      if (this.aiSyncBtn.disabled) return;
      const raw = this.lyricsTextarea.value.trim();
      if (!raw) return;
      this.closeLyricsModal();
      this.callbacks.onAiPrecisionSync(raw);
    });
    this.lyricsBackdrop.addEventListener('click', (e) => {
      if (e.target === this.lyricsBackdrop) this.closeLyricsModal();
    });

    this.candidatesList.addEventListener('click', (event) => {
      const target = event.target;
      if (!(target instanceof HTMLElement)) return;
      const btn = target.closest<HTMLButtonElement>('button[data-action="use-candidate"]');
      if (!btn) return;
      const idx = Number(btn.dataset['candidateIndex']);
      if (!Number.isInteger(idx) || idx < 0) return;
      const candidate = this.currentCandidates[idx];
      if (!candidate) return;
      this.callbacks.onSelectCandidate(candidate);
      this.closeLyricsModal();
    });

    applyLyricsBtn.addEventListener('click', () => {
      const raw = this.lyricsTextarea.value.trim();
      if (!raw) return;
      const track = createManualLyricsTrack(raw, Math.max(30, this.callbacks.getDurationSec()));
      this.callbacks.onApplyLyrics(track);
      this.closeLyricsModal();
    });

    closeCacheBtn.addEventListener('click', () => this.closeCacheModal());
    this.cacheBackdrop.addEventListener('click', (e) => {
      if (e.target === this.cacheBackdrop) this.closeCacheModal();
    });

    this.cacheList.addEventListener('click', (event) => {
      const target = event.target;
      if (!(target instanceof HTMLElement)) return;
      const btn = target.closest<HTMLButtonElement>('button[data-action]');
      const key = btn?.dataset['key'];
      const action = btn?.dataset['action'];
      if (!key) return;
      if (action === 'play-cached') {
        this.closeCacheModal();
        this.callbacks.onPlayCachedSong(key);
      } else if (action === 'delete-cached') {
        void this.callbacks.onDeleteCachedSong(key);
      }
    });

    window.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        this.closeLyricsModal();
        this.closeCacheModal();
      }
    });
  }
}
