//! Qwen pre-tokenizer.
//!
//! This is a hand-written equivalent of the regex
//!
//! ```text
//! (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
//! |[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
//! |\p{N}
//! | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
//! |\s*[\r\n]+
//! |\s+(?!\S)
//! |\s+
//! ```
//!
//! Alternatives are tried in the same order as the regex. The splitter never
//! backtracks over the whole input, so long prompts are linear time.

use super::tok_unicode::{is_lm, is_n};

#[inline]
fn is_letter(c: char) -> bool {
    is_lm(c as u32)
}

#[inline]
fn is_number(c: char) -> bool {
    is_n(c as u32)
}

#[inline]
fn is_newline(c: char) -> bool {
    c == '\n' || c == '\r'
}

#[inline]
fn is_punct(c: char) -> bool {
    !c.is_whitespace() && !is_letter(c) && !is_number(c)
}

#[inline]
fn peek(text: &str, pos: usize) -> Option<char> {
    text[pos..].chars().next()
}

#[inline]
fn next_char_len(text: &str, pos: usize) -> usize {
    peek(text, pos).map(char::len_utf8).unwrap_or(0)
}

/// Split `text` into the pieces that BPE is allowed to merge within.
pub fn split(text: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    let mut pos = 0;
    while pos < text.len() {
        let len = match_at(text, pos).unwrap_or_else(|| next_char_len(text, pos));
        pieces.push(&text[pos..pos + len]);
        pos += len;
    }
    pieces
}

fn match_at(text: &str, pos: usize) -> Option<usize> {
    contraction(text, pos)
        .or_else(|| word_with_prefix(text, pos))
        .or_else(|| number(text, pos))
        .or_else(|| punctuation(text, pos))
        .or_else(|| whitespace_with_newline(text, pos))
        .or_else(|| whitespace_before_word(text, pos))
        .or_else(|| whitespace_run(text, pos))
}

/// `(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])`
fn contraction(text: &str, pos: usize) -> Option<usize> {
    if peek(text, pos)? != '\'' {
        return None;
    }
    let after_quote = pos + 1;
    let second = peek(text, after_quote)?;
    match second.to_ascii_lowercase() {
        's' | 't' | 'm' | 'd' => Some(1 + second.len_utf8()),
        'r' | 'v' | 'l' => {
            let after_second = after_quote + second.len_utf8();
            let third = peek(text, after_second)?;
            let ok = match second.to_ascii_lowercase() {
                'r' | 'v' => third == 'e' || third == 'E',
                'l' => third == 'l' || third == 'L',
                _ => false,
            };
            if ok {
                Some(1 + second.len_utf8() + third.len_utf8())
            } else {
                None
            }
        }
        _ => None,
    }
}

fn run_letters(text: &str, mut pos: usize) -> usize {
    let start = pos;
    while let Some(c) = peek(text, pos) {
        if is_letter(c) {
            pos += c.len_utf8();
        } else {
            break;
        }
    }
    pos - start
}

/// `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+`
fn word_with_prefix(text: &str, pos: usize) -> Option<usize> {
    let first = peek(text, pos)?;
    if is_letter(first) {
        return Some(run_letters(text, pos));
    }
    if is_newline(first) || is_number(first) {
        return None;
    }
    let after_first = pos + first.len_utf8();
    if peek(text, after_first).is_some_and(is_letter) {
        Some(first.len_utf8() + run_letters(text, after_first))
    } else {
        None
    }
}

/// `\p{N}`
fn number(text: &str, pos: usize) -> Option<usize> {
    peek(text, pos)
        .filter(|&c| is_number(c))
        .map(char::len_utf8)
}

/// ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`
fn punctuation(text: &str, pos: usize) -> Option<usize> {
    let mut at = pos;
    if peek(text, at) == Some(' ') {
        at += 1;
    }
    let run_start = at;
    while let Some(c) = peek(text, at) {
        if is_punct(c) {
            at += c.len_utf8();
        } else {
            break;
        }
    }
    if at == run_start {
        return None;
    }
    while let Some(c) = peek(text, at) {
        if is_newline(c) {
            at += c.len_utf8();
        } else {
            break;
        }
    }
    Some(at - pos)
}

/// `\s*[\r\n]+`: whitespace up to and including the last line break in the run.
fn whitespace_with_newline(text: &str, pos: usize) -> Option<usize> {
    if !peek(text, pos)?.is_whitespace() {
        return None;
    }
    let mut at = pos;
    let mut last_newline_end = None;
    while let Some(c) = peek(text, at) {
        if !c.is_whitespace() {
            break;
        }
        at += c.len_utf8();
        if is_newline(c) {
            last_newline_end = Some(at);
        }
    }
    last_newline_end.map(|end| end - pos)
}

/// `\s+(?!\S)`: all whitespace except the last char when a word follows.
fn whitespace_before_word(text: &str, pos: usize) -> Option<usize> {
    if !peek(text, pos)?.is_whitespace() {
        return None;
    }
    let mut at = pos;
    while let Some(c) = peek(text, at) {
        if c.is_whitespace() {
            at += c.len_utf8();
        } else {
            break;
        }
    }
    if at == text.len() {
        return Some(at - pos);
    }
    let last = text[pos..at].chars().next_back()?;
    let len = (at - pos) - last.len_utf8();
    if len > 0 { Some(len) } else { None }
}

/// `\s+`
fn whitespace_run(text: &str, pos: usize) -> Option<usize> {
    if !peek(text, pos)?.is_whitespace() {
        return None;
    }
    let mut at = pos;
    while let Some(c) = peek(text, at) {
        if c.is_whitespace() {
            at += c.len_utf8();
        } else {
            break;
        }
    }
    Some(at - pos)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pieces(text: &str) -> Vec<&str> {
        split(text)
    }

    #[test]
    fn keeps_letters_and_marks_together() {
        assert_eq!(
            pieces("e\u{301} cafe\u{301}"),
            vec!["e\u{301}", " cafe\u{301}"]
        );
        assert_eq!(pieces("你好，世界！"), vec!["你好", "，世界", "！"]);
    }

    #[test]
    fn handles_contractions() {
        assert_eq!(
            pieces("I'm we're they'll he'd I've you're it's don't"),
            vec![
                "I", "'m", " we", "'re", " they", "'ll", " he", "'d", " I", "'ve", " you", "'re",
                " it", "'s", " don", "'t",
            ]
        );
        assert_eq!(pieces("y'S z'LL"), vec!["y", "'S", " z", "'LL"]);
    }

    #[test]
    fn handles_whitespace_and_newlines() {
        assert_eq!(
            pieces("a  b   c\n\nd  "),
            vec!["a", " ", " b", "  ", " c", "\n\n", "d", "  "]
        );
        assert_eq!(
            pieces("  multiple   spaces\tand\nnewlines\r\n\r\nend "),
            vec![
                " ",
                " multiple",
                "  ",
                " spaces",
                "\tand",
                "\n",
                "newlines",
                "\r\n\r\n",
                "end",
                " ",
            ]
        );
        assert_eq!(pieces(" \n \n x"), vec![" \n \n", " x"]);
    }

    #[test]
    fn keeps_digits_single() {
        assert_eq!(
            pieces("1234567890 +-*/=<>[]{}()"),
            vec![
                "1",
                "2",
                "3",
                "4",
                "5",
                "6",
                "7",
                "8",
                "9",
                "0",
                " +-*/=<>[]{}()",
            ]
        );
    }

    #[test]
    fn groups_symbols_and_emoji() {
        assert_eq!(
            pieces("emoji 👨‍👩‍👧‍👦 and 🚀"),
            vec!["emoji", " 👨‍👩‍👧‍👦", " and", " 🚀"]
        );
    }
}
