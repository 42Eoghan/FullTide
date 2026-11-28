//! Mapping des noms de tenseurs — piège du double layout Unsloth (docs/inkling2-tensors.md §1).
//! Schéma racine `inkling2` (notre GGUF) : 48 patterns ci-dessous. Schéma mainline
//! `Mainline_Support/` (`inkling2_loop`, attendu par llama.cpp mainline / sebt3 / RustingStrata) :
//! même rôles, noms différents — la table ROLE_BY_PATTERN s'applique aux deux après
//! normalisation (les noms mainline seront résolus vers les mêmes rôles quand refs/
//! contiendra rustling/sebt3 ; règle dure : ne jamais supposer un match verbatim).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    Embedding,
    LmHead,
    Router,
    LoopGates,
    Attention,
    FfnDense,
    MoeExperts,
    Other,
}

impl Role {
    pub fn as_str(&self) -> &'static str {
        match self {
            Role::Embedding => "embedding",
            Role::LmHead => "lm_head",
            Role::Router => "router",
            Role::LoopGates => "loop_gates",
            Role::Attention => "attention",
            Role::FfnDense => "ffn_dense",
            Role::MoeExperts => "moe_experts",
            Role::Other => "other",
        }
    }
}

/// 48 patterns de noms du schéma racine Unsloth (chiffres -> N), figés dans docs/inkling2-tensors.md.
pub const PATTERNS: [&str; 48] = [
    "blk.N.attn_gate.weight", "blk.N.attn_k.weight", "blk.N.attn_k_conv.weight",
    "blk.N.attn_k_conv_proj.weight", "blk.N.attn_k_inp_norm.weight", "blk.N.attn_norm.weight",
    "blk.N.attn_output.weight", "blk.N.attn_post_conv.weight", "blk.N.attn_q.weight",
    "blk.N.attn_q_clip.weight", "blk.N.attn_q_inp_norm.weight", "blk.N.attn_rel.weight",
    "blk.N.attn_rel_bias.weight", "blk.N.attn_rel_clip.weight", "blk.N.attn_res_query.weight",
    "blk.N.attn_sink_proj.weight", "blk.N.attn_v.weight", "blk.N.attn_v_conv.weight",
    "blk.N.attn_v_conv_proj.weight", "blk.N.attn_v_inp_norm.weight", "blk.N.exp_probs_b.bias",
    "blk.N.ffn_down_exps.scale", "blk.N.ffn_down_exps.weight", "blk.N.ffn_gate_inp.weight",
    "blk.N.ffn_gate_up_exps.scale", "blk.N.ffn_gate_up_exps.weight", "blk.N.ffn_norm.weight",
    "blk.N.ffn_post_conv.weight", "blk.N.ffn_res_query.weight", "blk.N.loop_attn_down.weight",
    "blk.N.loop_attn_forget.weight", "blk.N.loop_attn_gain.weight", "blk.N.loop_k_down.weight",
    "blk.N.loop_k_forget.weight", "blk.N.loop_k_gain.weight", "blk.N.loop_mlp_down.weight",
    "blk.N.loop_mlp_forget.weight", "blk.N.loop_mlp_gain.weight", "blk.N.loop_v_down.weight",
    "blk.N.loop_v_forget.weight", "blk.N.loop_v_gain.weight", "loop_kv_res_query.weight",
    "loop_res_query.weight", "output.weight", "output_norm.weight", "output_res_query.weight",
    "token_embd.weight", "token_embd_norm.weight",
];

/// Patterns mainline `inkling2_loop` (llama.cpp b12611+) — noms alternatifs des contrôleurs de boucle.
pub const PATTERNS_INKLING2_LOOP: [&str; 13] = [
    "blk.N.loop_q_ctrl_down.weight", "blk.N.loop_q_ctrl_forget.weight", "blk.N.loop_q_ctrl_gain.weight",
    "blk.N.loop_k_ctrl_down.weight", "blk.N.loop_k_ctrl_forget.weight", "blk.N.loop_k_ctrl_gain.weight",
    "blk.N.loop_v_ctrl_down.weight", "blk.N.loop_v_ctrl_forget.weight", "blk.N.loop_v_ctrl_gain.weight",
    "blk.N.loop_ffn_ctrl_down.weight", "blk.N.loop_ffn_ctrl_forget.weight", "blk.N.loop_ffn_ctrl_gain.weight",
    "blk.N.loop_msg_query.weight",
];

/// Normalise un nom de tenseur en pattern (chiffres -> N).
pub fn normalize(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut in_digits = false;
    for c in name.chars() {
        if c.is_ascii_digit() {
            if !in_digits {
                out.push('N');
                in_digits = true;
            }
        } else {
            out.push(c);
            in_digits = false;
        }
    }
    out
}

/// Le nom correspond-il à un pattern connu (schéma racine ou mainline `inkling2_loop`) ?
pub fn matches_known_pattern(name: &str) -> bool {
    let n = normalize(name);
    PATTERNS.contains(&n.as_str()) || PATTERNS_INKLING2_LOOP.contains(&n.as_str())
}

/// Rôle d'un tenseur (mêmes règles que tools/render_inkling2_tensors.py).
pub fn role_of(name: &str) -> Role {
    if name.contains("exps") || name.contains("experts") {
        return Role::MoeExperts;
    }
    if name.starts_with("token_embd") {
        return Role::Embedding;
    }
    if name.starts_with("output") {
        return Role::LmHead;
    }
    if name.contains("exp_probs") {
        return Role::Router;
    }
    if name.starts_with("loop") || name.contains("res_query") {
        return Role::LoopGates;
    }
    if name.contains("attn") {
        return Role::Attention;
    }
    if name.contains("ffn") {
        return Role::FfnDense;
    }
    Role::Other
}

/// Couche physique d'un tenseur `blk.N....` (-1 si hors blk).
pub fn layer_of(name: &str) -> i32 {
    if let Some(rest) = name.strip_prefix("blk.") {
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(n) = digits.parse::<i32>() {
            return n;
        }
    }
    -1
}

/// blk.6..17 bouclent ×3 (48 visites logiques = 6 + 12×3 + 6).
pub fn is_looped_layer(layer: i32) -> bool {
    (6..18).contains(&layer)
}
