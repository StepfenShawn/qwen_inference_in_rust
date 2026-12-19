use super::byte_level::char_to_byte;

pub struct ByteDecoder {
    tokens: Vec<String>,
    added: Vec<bool>,
    pending: Vec<u8>,
}

impl ByteDecoder {
    pub fn new(tokens: Vec<String>, added: Vec<bool>) -> Self {
        Self {
            tokens,
            added,
            pending: Vec::new(),
        }
    }
}

impl ByteDecoder {
    /// Drop any half-decoded bytes left over from a previous stream, so one
    /// decoder can serve many independent requests (a server, for instance).
    pub fn reset(&mut self) {
        self.pending.clear();
    }

    pub fn push(&mut self, id: u32) -> String {
        let idx = id as usize;
        if idx >= self.tokens.len() {
            return String::new();
        }

        if self.added.get(idx).copied().unwrap_or(false) {
            let mut out = self.take_pending();
            out.push_str(&self.tokens[idx]);
            return out;
        }

        let token = &self.tokens[idx];
        self.pending.reserve(token.len());
        for ch in token.chars() {
            match char_to_byte(ch) {
                Some(byte) => self.pending.push(byte),
                None => {
                    let mut buf = [0u8; 4];
                    let encoded = ch.encode_utf8(&mut buf).as_bytes().to_vec();
                    self.pending.extend_from_slice(&encoded);
                }
            }
        }
        self.drain_complete()
    }

    pub fn finish(&mut self) -> String {
        self.take_pending()
    }

    fn take_pending(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let bytes = std::mem::take(&mut self.pending);
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn drain_complete(&mut self) -> String {
        let bytes = std::mem::take(&mut self.pending);
        let mut out = String::with_capacity(bytes.len());
        let mut i = 0;
        while i < bytes.len() {
            match std::str::from_utf8(&bytes[i..]) {
                Ok(text) => {
                    out.push_str(text);
                    i = bytes.len();
                }
                Err(err) => {
                    let valid = err.valid_up_to();
                    if valid > 0 {
                        out.push_str(std::str::from_utf8(&bytes[i..i + valid]).unwrap());
                        i += valid;
                    }
                    match err.error_len() {
                        Some(bad) => {
                            out.push('\u{FFFD}');
                            i += bad;
                        }
                        None => break,
                    }
                }
            }
        }
        self.pending.extend_from_slice(&bytes[i..]);
        out
    }
}
