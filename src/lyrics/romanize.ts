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

/**
 * Liaison (연음 / resyllabification) coda realizations when followed immediately by a
 * Hangul syllable starting with silent `ㅇ` (`nextLead === 11`).
 */
const HANGUL_TAIL_LIAISON: readonly string[] = [
  '', 'g', 'kk', 'ks', 'n', 'nj', 'n', 'd', 'r', 'lg', 'lm', 'lb', 'ls', 'lt',
  'lp', 'r', 'm', 'b', 'ps', 's', 'ss', 'ng', 'j', 'ch', 'k', 't', 'p', '',
];

function romanizeHangulSyllable(
  code: number,
  prevTail: number,
  nextLead: number | null,
): { readonly text: string; readonly tail: number } {
  const offset = code - 0xac00;
  const lead = Math.floor(offset / 588);
  const vowel = Math.floor((offset % 588) / 28);
  const tail = offset % 28;

  // `ㄹ + ㄹ -> ll` (e.g. 몰랐어요 -> mollasseoyo, 벌레 -> beolle)
  const leadStr = prevTail === 8 && lead === 5 ? 'l' : (HANGUL_LEAD[lead] ?? '');
  const vowelStr = HANGUL_VOWEL[vowel] ?? '';
  const tailStr =
    tail !== 0 && nextLead === 11
      ? (HANGUL_TAIL_LIAISON[tail] ?? '')
      : (HANGUL_TAIL[tail] ?? '');

  return { text: leadStr + vowelStr + tailStr, tail };
}

/** True when `text` contains Hiragana (`U+3040–U+309F`) or Katakana (`U+30A0–U+30FF`). */
export function containsJapaneseScript(text: string): boolean {
  return /[\u3040-\u30ff]/.test(text);
}

/** True when `text` contains CJK Unified Ideographs / Kanji (`U+4E00–U+9FFF`). */
export function containsKanji(text: string): boolean {
  return /[\u4e00-\u9fff]/.test(text);
}

/** Modified Hepburn two-kana digraphs (keys in Hiragana; Katakana is normalized first). */
const KANA_DIGRAPHS: Readonly<Record<string, string>> = {
  きゃ: 'kya', きゅ: 'kyu', きょ: 'kyo', きぇ: 'kye',
  しゃ: 'sha', しゅ: 'shu', しょ: 'sho', しぇ: 'she',
  ちゃ: 'cha', ちゅ: 'chu', ちょ: 'cho', ちぇ: 'che',
  にゃ: 'nya', にゅ: 'nyu', にょ: 'nyo', にぇ: 'nye',
  ひゃ: 'hya', ひゅ: 'hyu', ひょ: 'hyo', ひぇ: 'hye',
  みゃ: 'mya', みゅ: 'myu', みょ: 'myo', みぇ: 'mye',
  りゃ: 'rya', りゅ: 'ryu', りょ: 'ryo', りぇ: 'rye',
  ぎゃ: 'gya', ぎゅ: 'gyu', ぎょ: 'gyo', ぎぇ: 'gye',
  じゃ: 'ja', じゅ: 'ju', じょ: 'jo', じぇ: 'je',
  ぢゃ: 'ja', ぢゅ: 'ju', ぢょ: 'jo',
  びゃ: 'bya', びゅ: 'byu', びょ: 'byo', びぇ: 'bye',
  ぴゃ: 'pya', ぴゅ: 'pyu', ぴょ: 'pyo', ぴぇ: 'pye',
  // Extended Katakana / loanword digraphs (normalized to Hiragana)
  ふぁ: 'fa', ふぃ: 'fi', ふぇ: 'fe', ふぉ: 'fo', ふゅ: 'fyu',
  てぃ: 'ti', てゅ: 'tyu', でぃ: 'di', でゅ: 'dyu', とぅ: 'tu', どぅ: 'du',
  うぃ: 'wi', うぇ: 'we', うぉ: 'wo',
  ゔぁ: 'va', ゔぃ: 'vi', ゔぇ: 've', ゔぉ: 'vo', ゔゅ: 'vyu',
  つぁ: 'tsa', つぃ: 'tsi', つぇ: 'tse', つぉ: 'tso',
  くぁ: 'kwa', くぃ: 'kwi', くぇ: 'kwe', くぉ: 'kwo',
  ぐぁ: 'gwa', ぐぃ: 'gwi', ぐぇ: 'gwe', ぐぉ: 'gwo',
  すぃ: 'si', ずぃ: 'zi', いぇ: 'ye',
};

/** Modified Hepburn single-kana table (Hiragana; Katakana normalized via `-0x60`). */
const KANA_MONOGRAPHS: Readonly<Record<string, string>> = {
  あ: 'a', い: 'i', う: 'u', え: 'e', お: 'o',
  か: 'ka', き: 'ki', く: 'ku', け: 'ke', こ: 'ko',
  さ: 'sa', し: 'shi', す: 'su', せ: 'se', そ: 'so',
  た: 'ta', ち: 'chi', つ: 'tsu', て: 'te', と: 'to',
  な: 'na', に: 'ni', ぬ: 'nu', ね: 'ne', の: 'no',
  は: 'ha', ひ: 'hi', ふ: 'fu', へ: 'he', ほ: 'ho',
  ま: 'ma', み: 'mi', む: 'mu', め: 'me', も: 'mo',
  や: 'ya', ゆ: 'yu', よ: 'yo',
  ら: 'ra', り: 'ri', る: 'ru', れ: 're', ろ: 'ro',
  わ: 'wa', ゐ: 'wi', ゑ: 'we', を: 'o',
  が: 'ga', ぎ: 'gi', ぐ: 'gu', げ: 'ge', ご: 'go',
  ざ: 'za', じ: 'ji', ず: 'zu', ぜ: 'ze', ぞ: 'zo',
  だ: 'da', ぢ: 'ji', づ: 'zu', で: 'de', ど: 'do',
  ば: 'ba', び: 'bi', ぶ: 'bu', べ: 'be', ぼ: 'bo',
  ぱ: 'pa', ぴ: 'pi', ぷ: 'pu', ぺ: 'pe', ぽ: 'po',
  ゔ: 'vu',
  // Standalone small kana fallbacks
  ぁ: 'a', ぃ: 'i', ぅ: 'u', ぇ: 'e', ぉ: 'o',
  ゃ: 'ya', ゅ: 'yu', ょ: 'yo', ゎ: 'wa',
  ゕ: 'ka', ゖ: 'ke',
};

const JAPANESE_PUNCT_MAP: Readonly<Record<string, string>> = {
  '、': ', ',
  '。': '. ',
  '！': '! ',
  '？': '? ',
  '（': '(',
  '）': ')',
  '「': '"',
  '」': '"',
  '『': '"',
  '』': '"',
  '　': ' ',
  '・': ' ',
};

function katakanaCharToHiragana(ch: string): string {
  const code = ch.charCodeAt(0);
  // Katakana ァ (0x30A1) .. ヶ (0x30F6) -> Hiragana ぁ (0x3041) .. ゖ (0x3096)
  if (code >= 0x30a1 && code <= 0x30f6) {
    return String.fromCharCode(code - 0x60);
  }
  return ch;
}

function lookupNextKanaRomaji(hiraChars: readonly string[], idx: number): string | null {
  const c0 = hiraChars[idx];
  if (!c0) {
    return null;
  }
  const c1 = hiraChars[idx + 1];
  if (c1) {
    const dig = KANA_DIGRAPHS[c0 + c1];
    if (dig !== undefined) {
      return dig;
    }
  }
  const mono = KANA_MONOGRAPHS[c0];
  if (mono !== undefined) {
    return mono;
  }
  return null;
}

function findLastEmittedVowel(out: string): string {
  for (let i = out.length - 1; i >= 0; i--) {
    const ch = out[i]?.toLowerCase() ?? '';
    if (ch === 'a' || ch === 'e' || ch === 'i' || ch === 'o' || ch === 'u') {
      return ch;
    }
    if (ch === ' ' || ch === ',' || ch === '.' || ch === '!' || ch === '?') {
      break;
    }
  }
  return '';
}

/**
 * Tier 1 zero-dependency Kana (Hiragana & Katakana) -> Modified Hepburn Romaji converter.
 *
 * Handles:
 * - Full Hiragana & Katakana tables + yoon & loanword digraphs (`きゃ/kya`, `しゃ/sha`, `ふぁ/fa`, `シェ/she`, `ヴァ/va`)
 * - Sokuon `っ`/`ッ` consonant doubling (`って -> tte`, `っち -> tchi`, `っか -> kka`)
 * - Prolonged sound mark `ー` repeating the preceding vowel (`ラーメン -> raamen`, `スター -> sutaa`)
 * - Syllabic `ん`/`ン` (`n'` before vowels/`y`, `n` otherwise)
 * - Clean Japanese punctuation normalization (`、` -> `, `, `。` -> `.`, `！` -> `!`, `？` -> `?`)
 *
 * Non-kana characters (ASCII, Kanji, etc.) are preserved in place.
 */
export function kanaToRomaji(text: string): string {
  if (!text) {
    return '';
  }

  const rawChars = Array.from(text);
  const hiraChars = rawChars.map(katakanaCharToHiragana);
  let out = '';

  for (let i = 0; i < hiraChars.length; i++) {
    const ch = hiraChars[i] ?? '';
    const next = hiraChars[i + 1];

    // 1. Japanese punctuation normalization
    const punct = JAPANESE_PUNCT_MAP[ch];
    if (punct !== undefined) {
      out += punct;
      continue;
    }

    // 2. Prolonged sound mark ー repeats the preceding vowel (e.g. ラーメン -> raamen)
    if (ch === 'ー') {
      const prevVowel = findLastEmittedVowel(out);
      out += prevVowel || '-';
      continue;
    }

    // 3. Sokuon small っ / ッ doubles the following consonant (`っち -> tchi`, `って -> tte`)
    if (ch === 'っ') {
      const nextRomaji = lookupNextKanaRomaji(hiraChars, i + 1);
      if (nextRomaji) {
        if (nextRomaji.startsWith('ch')) {
          out += 't';
        } else if (/^[bcdfghjklmnpqrstvwxyz]/.test(nextRomaji)) {
          out += nextRomaji[0] ?? '';
        }
      }
      continue;
    }

    // 4. Syllabic ん / ン (`n'` before vowel or `y`, otherwise `n`)
    if (ch === 'ん') {
      const nextRomaji = lookupNextKanaRomaji(hiraChars, i + 1);
      const nextRaw = rawChars[i + 1] ?? '';
      const nextHead = (nextRomaji ?? nextRaw).toLowerCase();
      if (/^[aeiouy]/.test(nextHead)) {
        out += "n'";
      } else {
        out += 'n';
      }
      continue;
    }

    // 5. Two-kana digraphs (yoon & extended katakana)
    if (next) {
      const dig = KANA_DIGRAPHS[ch + next];
      if (dig !== undefined) {
        out += dig;
        i++;
        continue;
      }
    }

    // 6. Single-kana monographs
    const mono = KANA_MONOGRAPHS[ch];
    if (mono !== undefined) {
      out += mono;
      continue;
    }

    // 7. Preserve non-kana characters (ASCII, Kanji, numbers, etc.)
    out += rawChars[i] ?? '';
  }

  return out.replace(/\s+([,.!?])/g, '$1').replace(/ {2,}/g, ' ').trim();
}

/**
 * Romanize multilingual lyrics text into lowercase Latin characters suitable for
 * MMS-300M (`a-z`, `'`, spaces) forced alignment.
 *
 * Examples:
 * - `"나는 반딧불"` -> `"naneun banditbul"`
 * - `"ラーメン"` -> `"raamen"`
 * - `"Fußabdrücke"` -> `"fussabdrucke"`
 * - `"Şımarık İstanbul"` -> `"simarik istanbul"`
 */
export function romanizeForCtc(text: string): string {
  const kanaConverted = containsJapaneseScript(text) ? kanaToRomaji(text) : text;

  // Handle Turkish dotted capital İ before lowercasing (avoids combining dot above).
  const pre = kanaConverted
    .replace(/İ/g, 'i')
    .replace(/I\u0307/g, 'i')
    .replace(/[’‘]/g, "'")
    .toLowerCase();

  const chars = Array.from(pre);
  let out = '';
  let prevHangulTail = 0;
  for (let i = 0; i < chars.length; i++) {
    const ch = chars[i] ?? '';
    const code = ch.charCodeAt(0);
    if (code >= 0xac00 && code <= 0xd7a3) {
      const nextCode = chars[i + 1]?.charCodeAt(0) ?? -1;
      const nextLead =
        nextCode >= 0xac00 && nextCode <= 0xd7a3 ? Math.floor((nextCode - 0xac00) / 588) : null;
      const { text: sylText, tail } = romanizeHangulSyllable(code, prevHangulTail, nextLead);
      out += sylText;
      prevHangulTail = tail;
      continue;
    }
    prevHangulTail = 0;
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
