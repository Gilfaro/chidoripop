//! Character classes, ruby script detection, and systematic Japanese OCR
//! slip normalization used by layout heuristics.

/// Emphasis dots (bouten) set in the ruby position.
const BOUTEN: &str = "・･·、，,.﹅﹆丶ヽ゛゜'`〜~ー";

/// Kana that can legitimately precede a small yōon (`ゃゅょャュョ`).
const SMALL_KANA_HOSTS: &str = "キシチニヒミリギジヂビピテデフヴきしちにひみりぎじぢびぴてでふ";

const LONG_VOWEL: char = 'ー';
const DASH: char = '―';

pub fn is_hiragana(c: char) -> bool {
    ('\u{3040}'..='\u{309F}').contains(&c)
}

pub fn is_katakana(c: char) -> bool {
    ('\u{30A0}'..='\u{30FF}').contains(&c) || ('\u{31F0}'..='\u{31FF}').contains(&c)
}

pub fn is_kana(c: char) -> bool {
    is_hiragana(c) || is_katakana(c) || ('\u{FF66}'..='\u{FF9F}').contains(&c)
}

/// CJK ideograph (including extension A, compatibility ideographs, and `々〆〇`).
pub fn is_kanji(c: char) -> bool {
    let o = c as u32;
    (0x4E00..=0x9FFF).contains(&o)
        || (0x3400..=0x4DBF).contains(&o)
        || (0xF900..=0xFAFF).contains(&o)
        || (0x20000..=0x2FFFF).contains(&o)
        || matches!(c, '々' | '〆' | '〇')
}

pub fn has_kanji(s: &str) -> bool {
    s.chars().any(is_kanji)
}

pub fn is_cjk(c: char) -> bool {
    is_kana(c)
        || is_kanji(c)
        || ('\u{3000}'..='\u{303F}').contains(&c)
        || ('\u{FF00}'..='\u{FFEF}').contains(&c)
}

pub fn is_japanese_text(s: &str) -> bool {
    let (mut cjk, mut n) = (0, 0);
    for c in s.chars().filter(|c| !c.is_whitespace()) {
        n += 1;
        if is_cjk(c) {
            cjk += 1;
        }
    }
    n > 0 && cjk * 2 >= n
}

/// Number of non-whitespace visible glyphs.
pub fn glyph_count(s: &str) -> usize {
    s.chars().filter(|c| !c.is_whitespace()).count()
}

/// True if `text` consists exclusively of ruby script (kana, bouten emphasis
/// dots, or katakana gloss separators).
pub fn is_ruby_script(text: &str) -> bool {
    let stripped = text.trim_start_matches(['。', '．']);
    let mut glyphs = stripped.chars().filter(|c| !c.is_whitespace()).peekable();
    if glyphs.peek().is_none() {
        return false;
    }
    glyphs.all(|c| is_kana(c) || BOUTEN.contains(c))
}

/// True if `text` is a furigana run (`>= 4` kana) with a single stray non-ruby
/// character (e.g. background artwork behind `しょうかくしき` misread as `目`).
pub fn is_mostly_ruby_with_artifact(text: &str) -> bool {
    let mut kana = 0usize;
    let mut non_ruby = 0usize;
    for c in text.chars().filter(|c| !c.is_whitespace()) {
        if is_kana(c) {
            kana += 1;
        } else if !BOUTEN.contains(c) {
            non_ruby += 1;
        }
    }
    kana >= 4 && non_ruby == 1
}

/// Splits into user-visible units: a base char plus any combining marks
/// (dakuten U+3099/309A, variation selectors). Good enough for CJK text.
pub fn graphemes(s: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for c in s.chars() {
        let combining = matches!(c, '\u{0300}'..='\u{036F}' | '\u{3099}' | '\u{309A}' | '\u{FE00}'..='\u{FE0F}' | '\u{200D}');
        match out.last_mut() {
            Some(last) if combining => last.push(c),
            _ => out.push(c.to_string()),
        }
    }
    out
}

fn kanji_katakana_lookalike(c: char) -> Option<char> {
    match c {
        '夕' => Some('タ'),
        '力' => Some('カ'),
        '卜' => Some('ト'),
        _ => None,
    }
}

fn hiragana_katakana_lookalike(c: char) -> Option<char> {
    match c {
        'へ' => Some('ヘ'),
        'べ' => Some('ベ'),
        'ぺ' => Some('ペ'),
        'り' => Some('リ'),
        'き' => Some('キ'),
        _ => None,
    }
}

fn small_yoon_to_full(c: char) -> Option<char> {
    match c {
        'ャ' => Some('ヤ'),
        'ュ' => Some('ユ'),
        'ョ' => Some('ヨ'),
        'ゃ' => Some('や'),
        'ゅ' => Some('ゆ'),
        'ょ' => Some('よ'),
        _ => None,
    }
}

fn is_hiragana_letter(c: char) -> bool {
    ('\u{3041}'..='\u{3096}').contains(&c)
}

fn is_katakana_letter(c: char) -> bool {
    ('\u{30A1}'..='\u{30FF}').contains(&c) || ('\u{31F0}'..='\u{31FF}').contains(&c)
}

fn fix_kanji_lookalikes(chars: &[char]) -> Vec<char> {
    let mut out = chars.to_vec();
    if !chars.iter().any(|&c| kanji_katakana_lookalike(c).is_some()) {
        return out;
    }
    for i in 0..chars.len().saturating_sub(1) {
        if let Some(k) = kanji_katakana_lookalike(chars[i])
            && is_katakana_letter(chars[i + 1])
            && (i == 0 || !is_kanji(chars[i - 1]))
        {
            out[i] = k;
        }
    }
    out
}

fn katakana_for_hiragana(chars: &[char], i: usize) -> Option<char> {
    let ch = chars[i];
    let prev = if i > 0 { Some(chars[i - 1]) } else { None };
    let after = &chars[(i + 1).min(chars.len())..(i + 3).min(chars.len())];
    let next_kata = after.first().is_some_and(|&c| is_katakana_letter(c));
    if prev.is_some_and(is_katakana_letter) && next_kata {
        return hiragana_katakana_lookalike(ch);
    }
    if ch == 'き' {
        let two_before = &chars[i.saturating_sub(2)..i];
        if two_before.len() == 2 && two_before.iter().all(|&c| is_katakana_letter(c)) && !next_kata
        {
            return Some('キ');
        }
        return None;
    }
    if matches!(ch, 'へ' | 'べ' | 'ぺ') && next_kata {
        if !prev.is_some_and(|p| is_hiragana_letter(p) || is_kanji(p)) {
            return hiragana_katakana_lookalike(ch);
        }
        if ch != 'へ'
            && !prev.is_some_and(is_kanji)
            && after.len() == 2
            && is_katakana_letter(after[1])
        {
            return hiragana_katakana_lookalike(ch);
        }
    }
    None
}

fn fix_dashes(chars: &[char]) -> Vec<char> {
    let mut out = chars.to_vec();
    if !chars.contains(&LONG_VOWEL) && !chars.contains(&DASH) {
        return out;
    }
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if ch != LONG_VOWEL && ch != DASH {
            i += 1;
            continue;
        }
        let mut j = i;
        while j < chars.len() && chars[j] == ch {
            j += 1;
        }
        let prev = if i > 0 { Some(chars[i - 1]) } else { None };
        let next = chars.get(j).copied();
        if ch == LONG_VOWEL {
            let is_dash = match prev {
                None => true,
                Some(p) if !is_kana(p) || p == DASH => true,
                Some(p) if is_hiragana_letter(p) => {
                    let runs_on = next.is_some_and(|n| {
                        is_kana(n)
                            || is_kanji(n)
                            || n.is_whitespace()
                            || matches!(n, '」' | '』' | '。')
                    });
                    j - i >= 2 && runs_on
                }
                Some(_) => false,
            };
            if is_dash {
                for slot in &mut out[i..j] {
                    *slot = DASH;
                }
            }
        } else if j - i == 1
            && prev.is_some_and(is_kana)
            && next.is_none_or(|n| {
                matches!(
                    n,
                    'ッ' | 'っ' | '!' | '！' | '?' | '？' | '…' | '。' | '」' | '』'
                )
            })
        {
            out[i] = LONG_VOWEL;
        }
        i = j;
    }
    out
}

/// Normalizes systematic one-to-one OCR character slips in Japanese text:
/// - Kanji lookalikes before katakana (`夕イル` → `タイル`, keeping `全力パンチ`)
/// - Hiragana lookalikes inside katakana words (`べルト` → `ベルト`, `ケイきを` → `ケイキを`)
/// - Stray small `ゃゅょャュョ` after characters that cannot host yōon
/// - Dash runs misread as long-vowel marks (`ー` → `―`) and em-dashes (`—` → `―`)
/// - ASCII spaces between non-ASCII characters → ideographic space (`\u{3000}`)
pub fn normalize_text(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let chars = fix_kanji_lookalikes(&chars);
    let mut out = chars.clone();
    let n = chars.len();
    for (i, &ch) in chars.iter().enumerate() {
        if hiragana_katakana_lookalike(ch).is_some() {
            if let Some(k) = katakana_for_hiragana(&chars, i) {
                out[i] = k;
            }
        } else if let Some(full) = small_yoon_to_full(ch)
            && i > 0
            && (is_kana(chars[i - 1]) || is_kanji(chars[i - 1]))
            && !SMALL_KANA_HOSTS.contains(chars[i - 1])
        {
            out[i] = full;
        } else if ch == '—' && n > 1 {
            let prev_ascii = i == 0 || chars[i - 1].is_ascii();
            let next_ascii = i + 1 >= n || chars[i + 1].is_ascii();
            if !(prev_ascii && next_ascii) {
                out[i] = DASH;
            }
        } else if ch == ' '
            && i > 0
            && i + 1 < n
            && !chars[i - 1].is_ascii()
            && !chars[i + 1].is_ascii()
        {
            out[i] = '\u{3000}';
        }
    }
    fix_dashes(&out).into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_fixes_common_ppocr_slips() {
        assert_eq!(normalize_text("夕イル"), "タイル");
        assert_eq!(normalize_text("全力パンチ"), "全力パンチ");
        assert_eq!(normalize_text("ケイきを"), "ケイキを");
        assert_eq!(normalize_text("べルト"), "ベルト");
        assert_eq!(normalize_text("ーあれ"), "―あれ");
        assert_eq!(normalize_text("すげーー！"), "すげーー！");
        assert_eq!(normalize_text("はやく―ッ!!!"), "はやくーッ!!!");
        assert_eq!(normalize_text("何かにーーそれ"), "何かに――それ");
        assert_eq!(normalize_text("異世界 農家"), "異世界\u{3000}農家");
    }

    #[test]
    fn ruby_script_includes_kana_and_bouten() {
        assert!(is_ruby_script("かんじ"));
        assert!(is_ruby_script("ミニストリー・オブ・ピース"));
        assert!(is_ruby_script("・・・"));
        assert!(is_ruby_script("﹅﹅"));
        assert!(!is_ruby_script("漢字"));
        assert!(!is_ruby_script("   "));
    }
}
