pub mod decoder;
mod bpe;
mod byte_level;
mod pre_token;
mod tok_unicode;

use ahash::AHashMap;
use std::fmt::{self};

use crate::gguf::Gguf;
use crate::tokenizer::bpe::Bpe;
use crate::tokenizer::decoder::ByteDecoder;

#[derive(Debug)]
pub enum TokenizerError {
    MissingField(String),
    TokenizerError(String),
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TokenizerError::MissingField(s) => write!(f, "MissingField: {}", s),
            TokenizerError::TokenizerError(s) => write!(f, "TokenizerError: {}", s),
        }
    }
}

impl std::error::Error for TokenizerError {}

pub struct Encoding {
    ids: Vec<u32>,
}

impl Encoding {
    pub fn get_ids(&self) -> &[u32] {
        &self.ids
    }
}

pub struct Tokenizer {
    bpe: Bpe,
    /// Control and user-defined tokens, longest first so the match is greedy.
    specials: Vec<(String, u32)>,
}

impl Tokenizer {
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.bpe.token_to_id(token)
    }

    /// Encode `text` into token ids. Special tokens are always matched atomically;
    /// `_add_special_tokens` only exists for API compatibility (no BOS/EOS is added).
    pub fn encode(
        &self,
        text: &str,
        _add_special_tokens: bool,
    ) -> Result<Encoding, TokenizerError> {
        let mut ids = Vec::new();
        let mut pos = 0;
        let mut plain_start = 0;

        while pos < text.len() {
            let found = self
                .specials
                .iter()
                .find(|(token, _)| text[pos..].starts_with(token.as_str()));
            if let Some((token, id)) = found {
                if plain_start < pos {
                    self.bpe.encode(&text[plain_start..pos], &mut ids);
                }
                ids.push(*id);
                pos += token.len();
                plain_start = pos;
            } else {
                let ch = text[pos..].chars().next().unwrap();
                pos += ch.len_utf8();
            }
        }

        if plain_start < text.len() {
            self.bpe.encode(&text[plain_start..], &mut ids);
        }
        Ok(Encoding { ids })
    }
}

pub fn build_tokenizer_and_decoder_from_gguf(
    gguf: &Gguf,
) -> Result<(Tokenizer, ByteDecoder), TokenizerError> {
    let tokens = gguf
        .find_meta("tokenizer.ggml.tokens")
        .ok_or_else(|| {
            TokenizerError::MissingField("Missing `tokenizer.ggml.tokens` in .gguf file".into())
        })?
        .extract_string_array();

    let merges_raw = gguf
        .find_meta("tokenizer.ggml.merges")
        .ok_or_else(|| {
            TokenizerError::MissingField("Missing `tokenizer.ggml.merges` in .gguf file".into())
        })?
        .extract_string_array();

    let token_types = gguf
        .find_meta("tokenizer.ggml.token_type")
        .map(|entry| entry.extract_i32_array());

    let unk_token = find_special_token(&tokens, &token_types, "unknown")
        .unwrap_or_else(|| "<|endoftext|>".to_string());
    let unk_id = tokens
        .iter()
        .position(|token| token == &unk_token)
        .unwrap_or(0) as u32;

    let vocab: AHashMap<String, u32> = tokens
        .iter()
        .enumerate()
        .map(|(i, token)| (token.clone(), i as u32))
        .collect();

    let merges = merges_raw.iter().map(|merge| {
        let mut it = merge.splitn(2, ' ');
        let a = it.next().unwrap_or("").to_string();
        let b = it.next().unwrap_or("").to_string();
        (a, b)
    });

    let mut specials = Vec::new();
    let mut added = vec![false; tokens.len()];
    if let Some(types) = &token_types {
        for (i, token) in tokens.iter().enumerate() {
            if matches!(types.get(i), Some(&t) if t == 3 || t == 4) {
                added[i] = true;
                specials.push((token.clone(), i as u32));
            }
        }
    }
    specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

    let tokenizer = Tokenizer {
        bpe: Bpe::new(vocab, merges, unk_id),
        specials,
    };
    let decoder = ByteDecoder::new(tokens, added);
    Ok((tokenizer, decoder))
}

pub fn get_all_control_token_ids(gguf: &Gguf) -> Vec<u32> {
    gguf.find_meta("tokenizer.ggml.token_type")
        .map(|entry| entry.extract_i32_array())
        .map(|types| {
            types
                .iter()
                .enumerate()
                .filter(|&(_, &token_type)| token_type == 3)
                .map(|(id, _)| id as u32)
                .collect()
        })
        .unwrap_or_default()
}

/// 根据 token_type 查找特殊 token
/// GGUF token_type 枚举: 1=Normal, 2=Unknown, 3=Control, 4=UserDefined, 5=Unused, 6=Byte
fn find_special_token(
    tokens: &[String],
    token_types: &Option<Vec<i32>>,
    kind: &str,
) -> Option<String> {
    let types = token_types.as_ref()?;
    let target_type = match kind {
        "unknown" => 2,
        "control" => 3,
        _ => return None,
    };
    for (i, &t) in types.iter().enumerate() {
        if t == target_type {
            return Some(tokens[i].clone());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn special_tokens_are_matched_atomically_and_longest_first() {
        let mut vocab = AHashMap::default();
        vocab.insert("a".to_string(), 3);
        vocab.insert("<s>".to_string(), 1);
        vocab.insert("<s>x".to_string(), 2);
        let tokenizer = Tokenizer {
            bpe: Bpe::new(vocab, Vec::new(), 0),
            specials: vec![("<s>x".to_string(), 2), ("<s>".to_string(), 1)],
        };
        let ids = tokenizer.encode("a<s>x<s>", false).unwrap();
        assert_eq!(ids.get_ids(), &[3, 2, 1]);
    }
}
