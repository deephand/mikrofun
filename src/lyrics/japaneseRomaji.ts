/**
 * Tier 2 context-aware Japanese Kanji -> Hepburn Romaji engine powered by `@patdx/kuromoji`.
 *
 * - Dynamically imports `@patdx/kuromoji` on demand so non-Japanese tracks incur **0 extra bytes**.
 * - Browser loader caches `.dat.gz` IPADIC dictionary shards in the Cache API (`mikrofun-jp-dict-v1`),
 *   fetching from jsDelivr with automatic unpkg fallback and native `DecompressionStream('gzip')`.
 * - Node/Vitest loader reads local `node_modules/@patdx/kuromoji/dict/*.dat.gz` offline for unit tests.
 * - Handles grammatical particles (`は -> wa`, `へ -> e`, `を -> o`), verb/auxiliary kana fusion
 *   (`言って -> itte`, `付けましょう -> tsukemashou`), and phrase grouping for unspaced Japanese lines.
 */

import type { IpadicFeatures, LoaderConfig } from '@patdx/kuromoji';
import type { LyricLine, LyricWord, LyricsTrack } from '../types/karaoke';
import { containsJapaneseScript, containsKanji, kanaToRomaji } from './romanize';

const JP_DICT_CACHE_NAME = 'mikrofun-jp-dict-v1';
const JSDELIVR_DICT_BASE = 'https://cdn.jsdelivr.net/npm/@patdx/kuromoji@1.0.4/dict/';
const UNPKG_DICT_BASE = 'https://unpkg.com/@patdx/kuromoji@1.0.4/dict/';

/** Minimal tokenizer surface returned by `@patdx/kuromoji`'s `TokenizerBuilder.build()`. */
export interface JapaneseTokenizer {
  tokenize(text: string): IpadicFeatures[];
}

/** A grouped singing phrase pairing Japanese surface text with its Hepburn Romaji reading. */
export interface JapanesePhrase {
  readonly surface: string;
  readonly romaji: string;
}

const CLOSING_OR_TRAIL_PUNCT = new Set([
  '、',
  '。',
  '！',
  '？',
  '!',
  '?',
  ',',
  '.',
  '」',
  '』',
  '）',
  ')',
  ']',
  '】',
  '…',
  '〜',
  '～',
]);

const OPENING_PUNCT = new Set(['「', '『', '（', '(', '[', '【']);

const PUNCT_ROMAJI_MAP: Readonly<Record<string, string>> = {
  '、': ',',
  '。': '.',
  '！': '!',
  '？': '?',
  '（': '(',
  '）': ')',
  '「': '"',
  '」': '"',
  '『': '"',
  '』': '"',
  '【': '[',
  '】': ']',
  '…': '...',
  '〜': '~',
  '～': '~',
  '・': ' ',
  '　': ' ',
};

let tokenizerPromise: Promise<JapaneseTokenizer> | null = null;

function roundSec(sec: number): number {
  return Math.round(sec * 10000) / 10000;
}

function isGzipBuffer(bytes: Uint8Array): boolean {
  return bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b;
}

async function decompressIfGzipped(buffer: ArrayBuffer): Promise<ArrayBuffer> {
  const bytes = new Uint8Array(buffer);
  if (!isGzipBuffer(bytes)) {
    return buffer;
  }
  const decompressedStream = new Blob([buffer])
    .stream()
    .pipeThrough(new DecompressionStream('gzip'));
  return new Response(decompressedStream).arrayBuffer();
}

function isNodeRuntime(): boolean {
  return (
    typeof window === 'undefined' &&
    typeof process !== 'undefined' &&
    Boolean(process.versions?.node)
  );
}

interface NodeFsPromisesLike {
  readFile(path: string): Promise<Uint8Array>;
}

interface NodePathLike {
  resolve(...paths: string[]): string;
}

function createNodeDictLoader(): LoaderConfig {
  return {
    async loadArrayBuffer(url: string): Promise<ArrayBufferLike> {
      const fileName = url.replace(/^.*\//, '');
      const fsSpecifier = 'node:' + 'fs/promises';
      const pathSpecifier = 'node:' + 'path';
      const fsMod = (await import(/* @vite-ignore */ fsSpecifier)) as NodeFsPromisesLike;
      const pathMod = (await import(/* @vite-ignore */ pathSpecifier)) as NodePathLike;
      const dictFilePath = pathMod.resolve(
        process.cwd(),
        'node_modules/@patdx/kuromoji/dict',
        fileName,
      );
      const raw = await fsMod.readFile(dictFilePath);
      const copied = new Uint8Array(raw.byteLength);
      copied.set(raw);
      return decompressIfGzipped(copied.buffer);
    },
  };
}

function createBrowserDictLoader(): LoaderConfig {
  return {
    async loadArrayBuffer(url: string): Promise<ArrayBufferLike> {
      const fileName = url.replace(/^.*\//, '');
      const primaryUrl = `${JSDELIVR_DICT_BASE}${fileName}`;
      const fallbackUrl = `${UNPKG_DICT_BASE}${fileName}`;

      let cache: Cache | null = null;
      if (typeof caches !== 'undefined') {
        try {
          cache = await caches.open(JP_DICT_CACHE_NAME);
          const cached = await cache.match(primaryUrl);
          if (cached) {
            return decompressIfGzipped(await cached.arrayBuffer());
          }
        } catch {
          cache = null;
        }
      }

      let response: Response | null = null;
      try {
        const res = await fetch(primaryUrl);
        if (res.ok) {
          response = res;
        }
      } catch {
        response = null;
      }

      if (!response) {
        const fallbackRes = await fetch(fallbackUrl);
        if (!fallbackRes.ok) {
          throw new Error(
            `Failed to load Japanese dictionary shard ${fileName} (HTTP ${fallbackRes.status}).`,
          );
        }
        response = fallbackRes;
      }

      if (cache) {
        try {
          await cache.put(primaryUrl, response.clone());
        } catch {
          // Ignore quota or opaque cache errors and continue with in-memory buffer.
        }
      }

      return decompressIfGzipped(await response.arrayBuffer());
    },
  };
}

/**
 * Lazily load and memoize the `@patdx/kuromoji` IPADIC morphological tokenizer.
 *
 * Uses local `node_modules/@patdx/kuromoji/dict/` in Node/Vitest and Cache-API-backed
 * jsDelivr/unpkg CDN shards in browsers. Resets the cached promise on failure so later
 * retries can recover after transient offline periods.
 */
export async function loadJapaneseTokenizer(
  customLoader?: LoaderConfig,
): Promise<JapaneseTokenizer> {
  if (customLoader) {
    const kuromoji = await import('@patdx/kuromoji');
    return new kuromoji.TokenizerBuilder({ loader: customLoader }).build();
  }

  if (!tokenizerPromise) {
    tokenizerPromise = (async () => {
      const kuromoji = await import('@patdx/kuromoji');
      const loader = isNodeRuntime() ? createNodeDictLoader() : createBrowserDictLoader();
      return new kuromoji.TokenizerBuilder({ loader }).build();
    })().catch((err: unknown) => {
      tokenizerPromise = null;
      throw err;
    });
  }

  return tokenizerPromise;
}

function getTokenReadingOrSurface(token: IpadicFeatures): string {
  const surface = token.surface_form;
  if (token.reading && token.reading !== '*') {
    return token.reading;
  }
  return surface;
}

function tokenToRomajiUnit(token: IpadicFeatures): string {
  const surface = token.surface_form;
  if (token.pos === '助詞') {
    if (surface === 'は') return 'wa';
    if (surface === 'へ') return 'e';
    if (surface === 'を') return 'o';
  }
  const mappedPunct = PUNCT_ROMAJI_MAP[surface];
  if (mappedPunct !== undefined) {
    return mappedPunct;
  }
  if (token.pos === '記号') {
    return surface;
  }
  if (token.reading && token.reading !== '*') {
    return kanaToRomaji(token.reading);
  }
  if (containsJapaneseScript(surface)) {
    return kanaToRomaji(surface);
  }
  return surface;
}

function shouldFuseDirectly(prev: IpadicFeatures, curr: IpadicFeatures): boolean {
  if (OPENING_PUNCT.has(prev.surface_form)) {
    return true;
  }
  if (prev.pos === '接頭詞') {
    return true;
  }
  // Trailing small っ/ッ on a verb stem (e.g. 言っ + て -> itte) must fuse with the next kana.
  const prevReading = getTokenReadingOrSurface(prev);
  if (/[っッ]$/.test(prevReading)) {
    return true;
  }
  if (curr.pos === '助動詞') {
    return true;
  }
  if (curr.pos === '動詞' && curr.pos_detail_1 === '非自立') {
    return true;
  }
  if (curr.pos_detail_1 === '接尾') {
    return true;
  }
  // Conjunctive particles like て/で/ば attach directly onto verbs/adjectives/auxiliaries.
  if (
    curr.pos === '助詞' &&
    curr.pos_detail_1 === '接続助詞' &&
    (prev.pos === '動詞' || prev.pos === '形容詞' || prev.pos === '助動詞')
  ) {
    return true;
  }
  return false;
}

interface MutablePhrase {
  surface: string;
  /** Segments inside this phrase; each segment is either fused kana to convert together or final romaji. */
  romajiSegments: Array<{ kind: 'kana' | 'literal'; text: string; spaceBefore: boolean }>;
  lastToken: IpadicFeatures;
}

function finalizePhrase(phrase: MutablePhrase): JapanesePhrase {
  let romaji = '';
  for (const seg of phrase.romajiSegments) {
    const rendered = seg.kind === 'kana' ? kanaToRomaji(seg.text) : seg.text;
    if (!rendered) continue;
    if (seg.spaceBefore && romaji.length > 0 && !romaji.endsWith(' ') && !rendered.startsWith(' ')) {
      romaji += ' ';
    }
    romaji += rendered;
  }
  return {
    surface: phrase.surface.trim(),
    romaji: romaji.replace(/\s+([,.!?])/g, '$1').replace(/ {2,}/g, ' ').trim(),
  };
}

/**
 * Group `@patdx/kuromoji` tokens into natural singing phrases with fused verb conjugations,
 * particle-aware Hepburn Romaji (`は -> wa`, `へ -> e`, `を -> o`), and attached punctuation.
 */
export function groupTokensIntoJapanesePhrases(tokens: readonly IpadicFeatures[]): JapanesePhrase[] {
  const phrases: MutablePhrase[] = [];
  let current: MutablePhrase | null = null;

  const createPhrase = (token: IpadicFeatures): MutablePhrase => {
    const surface = token.surface_form;
    const reading = getTokenReadingOrSurface(token);
    const isKanaCandidate =
      token.pos !== '助詞' &&
      token.pos !== '記号' &&
      !OPENING_PUNCT.has(surface) &&
      containsJapaneseScript(reading) &&
      !containsKanji(reading);

    const phrase: MutablePhrase = {
      surface,
      romajiSegments: [
        isKanaCandidate
          ? { kind: 'kana', text: reading, spaceBefore: false }
          : { kind: 'literal', text: tokenToRomajiUnit(token), spaceBefore: false },
      ],
      lastToken: token,
    };
    phrases.push(phrase);
    return phrase;
  };

  for (const token of tokens) {
    const surface = token.surface_form;
    if (!surface || surface.trim().length === 0) {
      current = null;
      continue;
    }

    if (OPENING_PUNCT.has(surface)) {
      current = createPhrase(token);
      continue;
    }

    if (CLOSING_OR_TRAIL_PUNCT.has(surface)) {
      if (current) {
        current.surface += surface;
        current.romajiSegments.push({
          kind: 'literal',
          text: tokenToRomajiUnit(token),
          spaceBefore: false,
        });
        current.lastToken = token;
      } else {
        current = createPhrase(token);
      }
      continue;
    }

    if (current && shouldFuseDirectly(current.lastToken, token)) {
      current.surface += surface;
      const reading = getTokenReadingOrSurface(token);
      const lastSeg = current.romajiSegments[current.romajiSegments.length - 1];
      const canFuseKana =
        lastSeg?.kind === 'kana' &&
        containsJapaneseScript(reading) &&
        !containsKanji(reading) &&
        !(token.pos === '助詞' && (surface === 'は' || surface === 'へ' || surface === 'を'));

      if (canFuseKana && lastSeg) {
        lastSeg.text += reading;
      } else {
        current.romajiSegments.push({
          kind: 'literal',
          text: tokenToRomajiUnit(token),
          spaceBefore: false,
        });
      }
      current.lastToken = token;
      continue;
    }

    // Standard grammatical particles (は/を/へ/が/に/で/も/の/と/から/まで/よ/ね...) attach to the
    // preceding phrase's surface while inserting a readable space in romaji (`先端を` -> `sentan o`).
    if (current && token.pos === '助詞') {
      current.surface += surface;
      current.romajiSegments.push({
        kind: 'literal',
        text: tokenToRomajiUnit(token),
        spaceBefore: true,
      });
      current.lastToken = token;
      continue;
    }

    current = createPhrase(token);
  }

  return phrases.map(finalizePhrase).filter((p) => p.surface.length > 0);
}

function romanizeWithTokenizer(tokenizer: JapaneseTokenizer, text: string): string {
  const trimmed = text.trim();
  if (!trimmed) {
    return '';
  }
  const phrases = groupTokensIntoJapanesePhrases(tokenizer.tokenize(trimmed));
  return phrases
    .map((p) => p.romaji)
    .filter((r) => r.length > 0)
    .join(' ')
    .replace(/\s+([,.!?])/g, '$1')
    .replace(/ {2,}/g, ' ')
    .trim();
}

/**
 * Convert Japanese text (including Kanji + Kana + grammatical particles) into natural
 * Modified Hepburn Romaji using `@patdx/kuromoji`.
 *
 * Falls back cleanly to Tier 1 `kanaToRomaji()` when the input has no Kanji.
 */
export async function romanizeJapaneseText(text: string): Promise<string> {
  const trimmed = text.trim();
  if (!trimmed) {
    return '';
  }
  if (!containsJapaneseScript(trimmed) && !containsKanji(trimmed)) {
    return trimmed;
  }
  // Use kuromoji whenever Kanji or Japanese script is present so particles (は/へ/を) get grammar-aware readings.
  const tokenizer = await loadJapaneseTokenizer();
  return romanizeWithTokenizer(tokenizer, trimmed);
}

function estimatePhraseWeight(phrase: JapanesePhrase): number {
  const romLen = phrase.romaji.replace(/[^a-z0-9]/gi, '').length;
  return Math.max(2, romLen || phrase.surface.length * 2);
}

function distributePhrasesAcrossLine(
  line: LyricLine,
  phrases: readonly JapanesePhrase[],
): LyricWord[] {
  if (phrases.length === 0) {
    return [...line.words];
  }

  const rawSpan = Math.max(0.2, line.end - line.start);
  const maxSingingSpan = Math.max(3.0, phrases.length * 1.4);
  const span = Math.min(rawSpan, maxSingingSpan);

  const weights = phrases.map(estimatePhraseWeight);
  const totalWeight = Math.max(1, weights.reduce((sum, w) => sum + w, 0));

  let cursor = line.start;
  const words: LyricWord[] = [];
  for (let i = 0; i < phrases.length; i++) {
    const phrase = phrases[i];
    if (!phrase) continue;
    const w = weights[i] ?? 2;
    const isLast = i === phrases.length - 1;
    const dur = (span * w) / totalWeight;
    const start = roundSec(cursor);
    const end = roundSec(
      isLast
        ? Math.max(start, Math.min(line.end, line.start + span))
        : Math.max(start, Math.min(line.end, cursor + dur)),
    );
    words.push({
      word: phrase.surface,
      start,
      end,
      ...(phrase.romaji ? { romanized: phrase.romaji } : {}),
    });
    cursor += dur;
  }
  return words;
}

/**
 * Enrich a `LyricsTrack` containing Japanese lines with context-aware Kanji -> Hepburn Romaji.
 *
 * - For unspaced Japanese lines (`line.words.length <= 1`), splits into natural singing phrases
 *   (keeping particles, auxiliaries, and punctuation attached) with proportional word timings
 *   and `word.romanized` populated for MikroFun's 60 fps karaoke sweep & romaji subtitle bar.
 * - For already-spaced lines (`line.words.length > 1`), preserves exact word timestamps and
 *   populates `word.romanized` on each Japanese word.
 * - Non-Japanese tracks return immediately without loading `@patdx/kuromoji`.
 */
export async function enrichLyricsTrackWithJapaneseRomaji(
  track: LyricsTrack,
): Promise<LyricsTrack> {
  const hasJapanese =
    track.lines.some((ln) => containsJapaneseScript(ln.text) || containsKanji(ln.text)) ||
    containsJapaneseScript(track.plainLyrics);

  if (!hasJapanese || track.lines.length === 0) {
    return track;
  }

  const tokenizer = await loadJapaneseTokenizer();

  const updatedLines: LyricLine[] = track.lines.map((line) => {
    if (!containsJapaneseScript(line.text) && !containsKanji(line.text)) {
      return line;
    }

    if (line.words.length <= 1) {
      const phrases = groupTokensIntoJapanesePhrases(tokenizer.tokenize(line.text));
      if (phrases.length === 0) {
        return line;
      }
      const words = distributePhrasesAcrossLine(line, phrases);
      return {
        ...line,
        words,
      };
    }

    const words: LyricWord[] = line.words.map((w) => {
      if (!containsJapaneseScript(w.word) && !containsKanji(w.word)) {
        return w;
      }
      const rom = romanizeWithTokenizer(tokenizer, w.word);
      return rom ? { ...w, romanized: rom } : w;
    });
    return {
      ...line,
      words,
    };
  });

  return {
    ...track,
    hasWordSync: updatedLines.some((ln) => ln.words.length > 0),
    lines: updatedLines,
  };
}
