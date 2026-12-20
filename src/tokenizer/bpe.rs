//! Byte-level BPE built from a GGUF vocabulary and merge list.

use ahash::AHashMap;

use super::{byte_level::byte_to_char, pre_token};

pub struct Bpe {
    vocab: AHashMap<String, u32>,
    merges: AHashMap<String, AHashMap<String, u32>>,
    unk_id: u32,
}

impl Bpe {
    pub fn new(
        vocab: AHashMap<String, u32>,
        merges: impl IntoIterator<Item = (String, String)>,
        unk_id: u32,
    ) -> Self {
        let mut merge_map: AHashMap<String, AHashMap<String, u32>> = AHashMap::new();
        for (rank, (a, b)) in merges.into_iter().enumerate() {
            merge_map
                .entry(a)
                .or_default()
                .entry(b)
                .or_insert(rank as u32);
        }
        Self {
            vocab,
            merges: merge_map,
            unk_id,
        }
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.vocab.get(token).copied()
    }

    pub fn encode(&self, text: &str, out: &mut Vec<u32>) {
        for piece in pre_token::split(text) {
            self.encode_piece(piece, out);
        }
    }

    fn encode_piece(&self, piece: &str, out: &mut Vec<u32>) {
        let mut encoded = String::with_capacity(piece.len() * 2);
        for &byte in piece.as_bytes() {
            encoded.push(byte_to_char(byte));
        }

        let mut parts: Vec<String> = encoded.chars().map(|c| c.to_string()).collect();
        while parts.len() > 1 {
            let Some((_, at)) = self.best_merge(&parts) else {
                break;
            };
            let left = parts[at].clone();
            parts = merge_pair(&parts, &left, &parts[at + 1]);
        }

        for part in parts {
            let id = self
                .vocab
                .get(part.as_str())
                .copied()
                .unwrap_or(self.unk_id);
            out.push(id);
        }
    }

    fn best_merge(&self, parts: &[String]) -> Option<(u32, usize)> {
        let mut best: Option<(u32, usize)> = None;
        for i in 0..parts.len() - 1 {
            let rank = self
                .merges
                .get(parts[i].as_str())
                .and_then(|nexts| nexts.get(parts[i + 1].as_str()))
                .copied();
            if let Some(rank) = rank {
                if best.is_none_or(|(best_rank, _)| rank < best_rank) {
                    best = Some((rank, i));
                }
            }
        }
        best
    }
}

fn merge_pair(parts: &[String], left: &str, right: &str) -> Vec<String> {
    let mut merged = Vec::with_capacity(parts.len());
    let mut i = 0;
    while i < parts.len() {
        if i + 1 < parts.len() && parts[i] == left && parts[i + 1] == right {
            let mut combined = String::with_capacity(left.len() + right.len());
            combined.push_str(left);
            combined.push_str(right);
            merged.push(combined);
            i += 2;
        } else {
            merged.push(parts[i].clone());
            i += 1;
        }
    }
    merged
}
