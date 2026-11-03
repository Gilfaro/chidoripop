//! Character classes used by layout heuristics.

pub fn is_hiragana(c: char) -> bool {
    ('\u{3040}'..='\u{309F}').contains(&c)
}
pub fn is_katakana(c: char) -> bool {
    ('\u{30A0}'..='\u{30FF}').contains(&c) || ('\u{31F0}'..='\u{31FF}').contains(&c)
}
pub fn is_kana(c: char) -> bool {
    is_hiragana(c) || is_katakana(c)
}
pub fn is_cjk(c: char) -> bool {
    is_kana(c)
        || ('\u{4E00}'..='\u{9FFF}').contains(&c)
        || ('\u{3400}'..='\u{4DBF}').contains(&c)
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
