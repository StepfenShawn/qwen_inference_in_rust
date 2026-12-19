//! GPT-2 byte-level alphabet shared by the encoder and decoder.
//!
//! Printable bytes map to themselves; the remaining 68 bytes are shifted to
//! code points starting at U+0100. Every byte therefore becomes one char.

const TABLE_LEN: usize = 512;

const fn is_direct(byte: u32) -> bool {
    (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || (byte >= 174 && byte <= 255)
}

const fn build_byte_to_char() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut extra: u32 = 0;
    let mut byte: u32 = 0;
    while byte < 256 {
        let cp = if is_direct(byte) {
            byte
        } else {
            let cp = 256 + extra;
            extra += 1;
            cp
        };
        // `cp` is either printable ASCII/Latin-1 or U+0100..=U+0143.
        table[byte as usize] = unsafe { std::char::from_u32_unchecked(cp) };
        byte += 1;
    }
    assert!(extra == 68);
    table
}

const fn build_char_to_byte() -> [i16; TABLE_LEN] {
    let mut table = [-1i16; TABLE_LEN];
    let mut extra: u32 = 0;
    let mut byte: u32 = 0;
    while byte < 256 {
        let cp = if is_direct(byte) {
            byte
        } else {
            let cp = 256 + extra;
            extra += 1;
            cp
        };
        table[cp as usize] = byte as i16;
        byte += 1;
    }
    assert!(extra == 68);
    table
}

const BYTE_TO_CHAR: [char; 256] = build_byte_to_char();
const CHAR_TO_BYTE: [i16; TABLE_LEN] = build_char_to_byte();

#[inline]
pub fn byte_to_char(byte: u8) -> char {
    BYTE_TO_CHAR[byte as usize]
}

#[inline]
pub fn char_to_byte(ch: char) -> Option<u8> {
    let cp = ch as usize;
    if cp >= TABLE_LEN {
        return None;
    }
    let byte = CHAR_TO_BYTE[cp];
    if byte >= 0 { Some(byte as u8) } else { None }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_map_round_trips_all_256_bytes() {
        for byte in 0..=255u8 {
            let ch = byte_to_char(byte);
            assert_eq!(char_to_byte(ch), Some(byte));
        }
    }
}
