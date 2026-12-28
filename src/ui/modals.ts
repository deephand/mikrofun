/**
 * Compact modal controllers for:
 *  1. **Paste Lyrics Modal** — accepts synced LRC (`[mm:ss.xx]`) or plain text and
 *     builds a `LyricsTrack` via `createManualLyricsTrack`.
 *  2. **Saved Songs Modal** — lists locally saved songs (`CachedSongEntry[]`)
 *     for instant replay or deletion, plus clean `localStorage` persistence for
 *     the optional Advanced Audio Separation custom model URL.
 */

import { createManualLyricsTrack } from '../lyrics';
import type { CachedSongEntry, LyricsTrack } from '../types/karaoke';
import { escapeHtml, formatBytes, formatTime, requireElement } from './formatters';

const ONNX_URL_STORAGE_KEY = 'web-karaoke:onnx-model-url';

export interface StageModalsCallbacks {
  readonly getDurationSec: () => number;
  readonly onApplyLyrics: (track: LyricsTrack) => void;
  readonly onPlayCachedSong: (cacheKey: string) => void;
  readonly onDeleteCachedSong: (cacheKey: string) => Promise<void>;
}

/** Manages both the Paste Lyrics modal and the Saved Songs modal. */
export class StageModalsController {
  private readonly lyricsBackdrop: HTMLElement;
  private readonly lyricsTextarea: HTMLTextAreaElement;
  private readonly cacheBackdrop: HTMLElement;
  private readonly cacheList: HTMLElement;
  private readonly callbacks: StageModalsCallbacks;

  public constructor(root: HTMLElement, callbacks: StageModalsCallbacks) {
    this.callbacks = callbacks;
    this.lyricsBackdrop = requireElement<HTMLElement>(root, '[data-testid="lyrics-modal"]');
    this.lyricsTextarea = requireElement<HTMLTextAreaElement>(root, '[data-testid="lyrics-modal-textarea"]');
    this.cacheBackdrop = requireElement<HTMLElement>(root, '[data-testid="cache-modal"]');
    this.cacheList = requireElement<HTMLElement>(root, '[data-testid="cache-modal-list"]');

    this.bindEvents(root);
  }

  public openLyricsModal(initialText = ''): void {
    if (initialText) {
      this.lyricsTextarea.value = initialText;
    }
    this.lyricsBackdrop.classList.remove('hidden');
    this.lyricsBackdrop.classList.add('flex');
    this.lyricsTextarea.focus();
  }

  public closeLyricsModal(): void {
    this.lyricsBackdrop.classList.add('hidden');
    this.lyricsBackdrop.classList.remove('flex');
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
                    ? 'Fast Mode'
                    : entry.modelId === 'roformer-webgpu'
                      ? 'RoFormer AI'
                      : 'MDX AI'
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
    this.lyricsBackdrop.addEventListener('click', (e) => {
      if (e.target === this.lyricsBackdrop) this.closeLyricsModal();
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
