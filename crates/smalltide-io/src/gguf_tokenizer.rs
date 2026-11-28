//! Tokenizer Inkling-2-Mini — fidèle au build Unsloth b12651-mix-c7059d6.
//!
//! Réglages lus du GGUF : `tokenizer.ggml.model=gpt2`, `pre=inkling2`, `clean_spaces=0`,
//! `add_bos_token=0`, `add_eos_token=0`. Dans llama-vocab.cpp (Unsloth), `pre=inkling2` =>
//! pre-type GPT4O + `clean_spaces=false` + **`ignore_merges=true`** + special_bos=NULL :
//! PAS de fusions BPE — chaque chunk du pre-tokenizer est looké directement dans le vocab,
//! et les tokens spéciaux (type 3, ex. `<|message_system|>`) sont extraits d'abord.

use std::collections::HashMap;

use fancy_regex::Regex;

use crate::gguf::{Gguf, MetaValue};

/// Regex pre-tokenizer GPT4O exacte de llama-vocab.cpp (LLAMA_VOCAB_PRE_TYPE_GPT4O).
const GPT4O_RE: &str = r"[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub struct Tokenizer {
    pub tokens: Vec<String>,
    pub token_type: Vec<u32>,
    /// tokens spéciaux (type != 1), triés par longueur décroissante pour le longest-match
    pub specials: Vec<(String, u32)>,
    /// vocab normal : chaîne byte-encodée -> id
    pub vocab: HashMap<String, u32>,
    /// rangs BPE : (gauche, droite) -> rang (fallback quand ignore_merges et chunk absent du vocab)
    pub merges: HashMap<(String, String), u32>,
    pub eos_token_id: u32,
    pre_re: Regex,
}

fn arr_str(v: &MetaValue) -> Option<Vec<String>> {
    match v {
        MetaValue::Arr(xs) => xs
            .iter()
            .map(|x| match x {
                MetaValue::Str(s) => Some(s.clone()),
                _ => None,
            })
            .collect(),
        _ => None,
    }
}

fn arr_u32(v: &MetaValue) -> Option<Vec<u32>> {
    match v {
        MetaValue::Arr(xs) => xs
            .iter()
            .map(|x| x.as_u64().map(|v| v as u32))
            .collect(),
        _ => None,
    }
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Tokenizer, String> {
        let tokens = arr_str(g.meta("tokenizer.ggml.tokens").ok_or("tokens manquants")?)
            .ok_or("tokens pas des strings")?;
        let token_type = arr_u32(g.meta("tokenizer.ggml.token_type").ok_or("token_type manquant")?)
            .ok_or("token_type pas des u32")?;
        if tokens.len() != token_type.len() {
            return Err(format!("tokens {} != token_type {}", tokens.len(), token_type.len()));
        }
        let eos_token_id = g.meta_u64("tokenizer.ggml.eos_token_id").unwrap_or(200006) as u32;
        let mut specials = Vec::new();
        let mut vocab = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            if token_type[i] != 1 {
                specials.push((t.clone(), i as u32));
            } else {
                vocab.insert(t.clone(), i as u32);
            }
        }
        specials.sort_by_key(|(s, _)| std::cmp::Reverse(s.len()));
        // merges BPE : "gauche droite" (séparateur = espace littéral ; les tokens byte-encodés
        // ne contiennent pas d'espace littéral car l'espace -> Ġ)
        let mut merges = HashMap::new();
        if let Some(m) = g.meta("tokenizer.ggml.merges") {
            if let Some(xs) = arr_str(m) {
                for (rank, s) in xs.iter().enumerate() {
                    if let Some((l, r)) = s.split_once(' ') {
                        merges.insert((l.to_string(), r.to_string()), rank as u32);
                    }
                }
            }
        }
        let pre_re = Regex::new(GPT4O_RE).map_err(|e| format!("regex GPT4O: {}", e))?;
        Ok(Tokenizer { tokens, token_type, specials, vocab, merges, eos_token_id, pre_re })
    }

    /// Tokenize un texte : specials d'abord (longest match), puis pre-tokenizer GPT4O
    /// sur les segments normaux, lookup direct (ignore_merges=true). Pas de BOS (add_bos=0).
    pub fn tokenize(&self, text: &str) -> Result<Vec<u32>, String> {
        let mut out = Vec::new();
        let mut pending = String::new();
        let bytes = text.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            // essaie un token spécial à la position courante (longest match)
            let mut matched: Option<(usize, u32)> = None;
            for (s, id) in &self.specials {
                if text[i..].starts_with(s.as_str()) {
                    matched = Some((s.len(), *id));
                    break; // specials triés par len desc
                }
            }
            if let Some((len, id)) = matched {
                if !pending.is_empty() {
                    self.tokenize_segment(&pending, &mut out)?;
                    pending.clear();
                }
                out.push(id);
                i += len;
            } else {
                // avance d'un caractère UTF-8
                let ch_len = utf8_len(bytes[i]);
                pending.push_str(&text[i..i + ch_len]);
                i += ch_len;
            }
        }
        if !pending.is_empty() {
            self.tokenize_segment(&pending, &mut out)?;
        }
        Ok(out)
    }

    /// Tokenize untrusted/tool text strictly as plain text without matching special tokens
    /// (prevents forged `<|end_message|>` / `<|content_thinking|>` turn boundaries inside tool outputs).
    pub fn tokenize_plain(&self, text: &str) -> Result<Vec<u32>, String> {
        let mut out = Vec::new();
        if !text.is_empty() {
            self.tokenize_segment(text, &mut out)?;
        }
        Ok(out)
    }

    fn tokenize_segment(&self, seg: &str, out: &mut Vec<u32>) -> Result<(), String> {
        for m in self.pre_re.find_iter(seg) {
            let m = m.map_err(|e| format!("regex: {}", e))?;
            // byte_encode=true (défaut GPT4O) : chaque chunk est encodé byte->unicode GPT-2
            // avant le lookup, les tokens du GGUF sont stockés sous cette forme.
            let word = byte_encode(m.as_str());
            if let Some(id) = self.vocab.get(&word) {
                // ignore_merges=true : chunk entier présent -> token direct (llama-vocab.cpp:754)
                out.push(*id);
            } else {
                // sinon, fallback BPE classique sur les rangs de merges
                self.bpe(&word, out)?;
            }
        }
        Ok(())
    }

    /// BPE standard llama.cpp : symboles = codepoints du mot byte-encodé, on fusionne
    /// itérativement le bigram de rang le plus bas (à rang égal, le plus à gauche).
    fn bpe(&self, word: &str, out: &mut Vec<u32>) -> Result<(), String> {
        let mut symbols: Vec<String> = word.chars().map(|c| c.to_string()).collect();
        while symbols.len() > 1 {
            let mut best: Option<(usize, u32)> = None;
            for i in 0..symbols.len() - 1 {
                let key = (symbols[i].clone(), symbols[i + 1].clone());
                if let Some(&r) = self.merges.get(&key) {
                    if best.map_or(true, |(_, br)| r < br) {
                        best = Some((i, r));
                    }
                }
            }
            match best {
                None => break,
                Some((i, _)) => {
                    symbols[i] = format!("{}{}", symbols[i], symbols[i + 1]);
                    symbols.remove(i + 1);
                }
            }
        }
        for s in symbols {
            match self.vocab.get(&s) {
                Some(id) => out.push(*id),
                None => return Err(format!("symbole BPE inconnu du vocab: {:?}", s)),
            }
        }
        Ok(())
    }

    pub fn detokenize(&self, ids: &[u32]) -> String {
        ids.iter()
            .map(|&id| self.tokens.get(id as usize).cloned().unwrap_or_default())
            .collect()
    }
}

fn utf8_len(b: u8) -> usize {
    if b < 0x80 { 1 } else if b >> 5 == 0b110 { 2 } else if b >> 4 == 0b1110 { 3 } else { 4 }
}

/// Table bytes_to_unicode de GPT-2 (unicode_byte_encoding_process, unicode.cpp).
fn bytes_to_unicode() -> [char; 256] {
    let mut bs: Vec<u32> = (33u32..=126).collect();
    bs.extend(161u32..=172);
    bs.extend(174u32..=255);
    let mut cs = bs.clone();
    let mut n = 0u32;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut map = ['\0'; 256];
    for i in 0..256 {
        map[bs[i] as usize] = char::from_u32(cs[i]).unwrap();
    }
    map
}

pub fn byte_encode(s: &str) -> String {
    let map = bytes_to_unicode();
    s.bytes().map(|b| map[b as usize]).collect()
}

/// inverse du byte-encoder GPT-2 (pour ré-émettre les tokens en texte brut, comme l'API)
pub fn byte_decode(s: &str) -> String {
    let map = bytes_to_unicode();
    let mut out = Vec::new();
    for c in s.chars() {
        match map.iter().position(|&m| m == c) {
            Some(b) => out.push(b as u8),
            None => {
                let mut buf = [0u8; 4];
                out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}
