/**
 * Zero-dependency multilingual romanization and script/language hint detection for CTC alignment.
 *
 * Supports:
 * - Latin diacritics: Turkish (`çğıİöşü`), German (`äöüß`), French/Spanish, Polish/Nordic
 * - Korean Hangul (`U+AC00–U+D7A3`): algorithmic Jamo decomposition -> Revised Romanization
 * - Cyrillic & Greek basic Latin transliteration
 */

const ROMANIZE_CHAR_MAP: Readonly<Record<string, string>> = {
  // German / Turkish / Nordic / French / Spanish / Polish / Ligatures
  ß: 'ss',
  ä: 'a',
  ö: 'o',
  ü: 'u',
  æ: 'ae',
  œ: 'oe',
  ø: 'o',
  å: 'a',
  ł: 'l',
  đ: 'd',
  ð: 'd',
  þ: 'th',
  ı: 'i',
  İ: 'i',
  ğ: 'g',
  ş: 's',
  ç: 'c',
  ñ: 'n',
  // Cyrillic -> Latin (uroman-compatible)
  а: 'a', б: 'b', в: 'v', г: 'g', д: 'd', е: 'e', ё: 'e',
  ж: 'zh', з: 'z', и: 'i', й: 'y', к: 'k', л: 'l', м: 'm',
  н: 'n', о: 'o', п: 'p', р: 'r', с: 's', т: 't', у: 'u',
  ф: 'f', х: 'kh', ц: 'ts', ч: 'ch', ш: 'sh', щ: 'shch',
  ъ: '', ы: 'y', ь: '', э: 'e', ю: 'yu', я: 'ya',
  // Greek -> Latin
  α: 'a', β: 'v', γ: 'g', δ: 'd', ε: 'e', ζ: 'z', η: 'i',
  θ: 'th', ι: 'i', κ: 'k', λ: 'l', μ: 'm', ν: 'n', ξ: 'x',
  ο: 'o', π: 'p', ρ: 'r', σ: 's', ς: 's', τ: 't', υ: 'y',
  φ: 'f', χ: 'ch', ψ: 'ps', ω: 'o',
};

/**
 * Korean Hangul precomposed syllable decomposition tables (`U+AC00..U+D7A3`).
 *
 * Each syllable code point encodes:
 *   `offset = code - 0xAC00`
 *   `lead   = Math.floor(offset / 588)`      (19 initial consonants / choseong)
 *   `vowel  = Math.floor((offset % 588) / 28)` (21 medial vowels / jungseong)
 *   `tail   = offset % 28`                   (28 final codas / jongseong, 0 = none)
 *
 * Final codas use phonetic Revised Romanization realizations (`k/t/p/l/n/m/ng`) to match
 * spoken/sung acoustics for MMS-300M CTC forced alignment (e.g. `나는 반딧불` -> `naneun banditbul`).
 */
const HANGUL_LEAD: readonly string[] = [
  'g', 'kk', 'n', 'd', 'tt', 'r', 'm', 'b', 'pp',
  's', 'ss', '', 'j', 'jj', 'ch', 'k', 't', 'p', 'h',
];

const HANGUL_VOWEL: readonly string[] = [
  'a', 'ae', 'ya', 'yae', 'eo', 'e', 'yeo', 'ye', 'o', 'wa', 'wae',
  'oe', 'yo', 'u', 'wo', 'we', 'wi', 'yu', 'eu', 'ui', 'i',
];

const HANGUL_TAIL: readonly string[] = [
  '', 'k', 'k', 'k', 'n', 'n', 'n', 't', 'l', 'k', 'm', 'p', 'l', 'l',
  'p', 'l', 'm', 'p', 'p', 't', 't', 'ng', 't', 't', 'k', 't', 'p', 't',
];

function romanizeHangulSyllable(code: number): string {
  const offset = code - 0xac00;
  const lead = Math.floor(offset / 588);
  const vowel = Math.floor((offset % 588) / 28);
  const tail = offset % 28;
  return (HANGUL_LEAD[lead] ?? '') + (HANGUL_VOWEL[vowel] ?? '') + (HANGUL_TAIL[tail] ?? '');
}

/**
 * Romanize multilingual lyrics text into lowercase Latin characters suitable for
 * MMS-300M (`a-z`, `'`, spaces) forced alignment.
 *
 * Examples:
 * - `"나는 반딧불"` -> `"naneun banditbul"`
 * - `"Fußabdrücke"` -> `"fussabdrucke"`
 * - `"Şımarık İstanbul"` -> `"simarik istanbul"`
 */
export function romanizeForCtc(text: string): string {
  // Handle Turkish dotted capital İ before lowercasing (avoids combining dot above).
  const pre = text
    .replace(/İ/g, 'i')
    .replace(/I\u0307/g, 'i')
    .replace(/[’‘]/g, "'")
    .toLowerCase();

  let out = '';
  for (const ch of pre) {
    const code = ch.charCodeAt(0);
    if (code >= 0xac00 && code <= 0xd7a3) {
      out += romanizeHangulSyllable(code);
      continue;
    }
    const direct = ROMANIZE_CHAR_MAP[ch];
    if (direct !== undefined) {
      out += direct;
      continue;
    }
    if (code < 128) {
      out += ch;
      continue;
    }
    const stripped = ch.normalize('NFKD').replace(/[\u0300-\u036f]/g, '');
    for (const sc of stripped) {
      const mapped = ROMANIZE_CHAR_MAP[sc];
      if (mapped !== undefined) {
        out += mapped;
      } else if (sc.charCodeAt(0) < 128) {
        out += sc;
      }
    }
  }
  return out;
}

/**
 * Infer a coarse ISO-639-1 language hint from Unicode script ranges and distinctive diacritics.
 *
 * Used by the UI and aligner to pick language-appropriate models or display badges
 * (`'ko'`, `'ja'`, `'zh'`, `'ru'`, `'el'`, `'tr'`, `'de'`, `'es'`, `'fr'`, or `'en'`).
 */
export function detectScriptLanguageHint(text: string): string {
  if (/[\uac00-\ud7a3\u1100-\u11ff]/.test(text)) {
    return 'ko';
  }
  if (/[\u3040-\u30ff]/.test(text)) {
    return 'ja';
  }
  if (/[\u4e00-\u9fff]/.test(text)) {
    return 'zh';
  }
  if (/[\u0400-\u04ff]/.test(text)) {
    return 'ru';
  }
  if (/[\u0370-\u03ff]/.test(text)) {
    return 'el';
  }
  if (/[ğşıİĞŞ]/.test(text)) {
    return 'tr';
  }
  if (/[ßäÄ]/.test(text)) {
    return 'de';
  }
  if (/[ñÑ¿¡]/.test(text)) {
    return 'es';
  }
  if (/[œŒêÊèÈàÀçÇ]/.test(text)) {
    return 'fr';
  }
  if (/[öüÖÜ]/.test(text)) {
    // Both German and Turkish share ö/ü; fall back to German when no Turkish-only letters appear.
    return 'de';
  }
  return 'en';
}
