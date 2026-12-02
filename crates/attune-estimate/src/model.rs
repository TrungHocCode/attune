//! Model-size, quantization and GGUF-header parsing.
//!
//! The catalog, quantization and architecture pieces are pure: no I/O and no
//! hardware access. Two submodules are bounded exceptions: [`gguf`] reads at
//! most [`gguf::MAX_HEADER_BYTES`] from a file to recover model facts, and
//! [`fetch`] performs one HTTPS request to Hugging Face plus a small cache
//! write under `.attune/`. The CLI feeds user text in and the roofline module
//! consumes the resulting [`ModelSpec`].

use crate::EstimateError;

pub mod catalog;
pub mod fetch;
pub mod generate;
pub mod gguf;
pub mod registry;
pub mod scores;

pub use catalog::{parse_model, ModelEntry, MODEL_CATALOG};
pub use fetch::{
    cache_is_fresh, cache_path, fetch_config, is_hf_id, parse_config_json, read_cache,
    resolve_hf_model, write_cache, CachedConfig, ConfigSource, FetchedConfig, ResolvedHfModel,
    CACHE_DIR, CACHE_FILE, CACHE_MAX_AGE_SECS, FETCH_TIMEOUT_SECS,
};
pub use gguf::{
    is_gguf_file, probe_gguf, probe_gguf_bytes, probe_gguf_file, probe_gguf_prefix, GgufFacts,
    GgufPrefix, GgufProbe, MAX_HEADER_BYTES, MAX_TENSOR_TABLE_BYTES,
};

/// Supported weight formats. The JSON names are pinned explicitly so a
/// future variant rename cannot silently change the report contract.
// The variant names mirror the GGUF quant labels users type (`q4_k_m`); the
// extra underscores are intentional and part of the public API.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Quant {
    /// Only used when an old/partial report omits `quant`; fp16 is the
    /// conservative (largest) weight size.
    #[default]
    #[serde(rename = "fp16")]
    Fp16,
    #[serde(rename = "q8_0")]
    Q8_0,
    #[serde(rename = "q4_0")]
    Q4_0,
    /// Mixed 4-bit / 6-bit blocks. Its effective rate is 4.8944 bits per
    /// weight (see [`BITS_PER_WEIGHT`]), not the round `0.5` a naive
    /// "4-bit" label suggests.
    #[serde(rename = "q4_k_m")]
    Q4_K_M,
}

/// Effective storage cost of every supported weight format, in bits per
/// parameter.
///
/// These are the real llama.cpp block layouts (`ggml-common.h` /
/// `k_quants.h`, and the `llama-quantize` table), not rounded label values:
///
/// | format   | bits/weight | bytes/param |
/// |----------|-------------|-------------|
/// | `fp16`   | 16.0        | 2.0         |
/// | `q8_0`   | 8.5008      | 1.0626      |
/// | `q4_0`   | 4.5         | 0.5625      |
/// | `q4_k_m` | 4.8944      | 0.6118      |
///
/// Q8_0 packs 32 weights plus one f16 scale into 34 bytes; Q4_0 packs 32
/// nibbles plus one f16 scale into 18 bytes; Q4_K_M is a mixed 4/6-bit
/// k-quant whose measured effective rate is 4.8944 bits/weight.
///
/// Only formats with a single stable effective rate are ranked. IQ formats
/// (`iq2_*`, `iq3_*`, `iq4_*`) are deliberately absent: their footprint
/// depends on the per-tensor imatrix and the quantization mix (several
/// sub-blocks per super-block), so one bits/param constant would be a guess.
/// `estimate`/`tune` therefore rank the four formats below and reject the rest
/// with the accepted list in the error; a GGUF file's real size still gives an
/// exact decode prediction for any format.
///
/// **Scope:** [`Quant::bytes_per_param`] is weights only. Decode also streams
/// the KV cache, which grows with context size. Pass an [`Arch`] to
/// [`crate::predict_decode_tps_with_kv`] to include it; when the architecture
/// is unknown the KV term is omitted and the prediction is optimistic at
/// large context sizes. `eta_mem` still absorbs kernel overhead and any
/// residual per-token traffic.
pub const BITS_PER_WEIGHT: [(Quant, f64); 4] = [
    (Quant::Fp16, 16.0),
    (Quant::Q8_0, 8.5008),
    (Quant::Q4_0, 4.5),
    (Quant::Q4_K_M, 4.8944),
];

impl Quant {
    /// Effective bits stored per parameter for this format.
    pub fn bits_per_weight(self) -> f64 {
        BITS_PER_WEIGHT
            .iter()
            .find_map(|(quant, bits)| (*quant == self).then_some(*bits))
            // Every enum variant is in the table above; this fallback keeps
            // the function total without a panic path.
            .unwrap_or(16.0)
    }

    /// Bytes stored per parameter for this format (`bits / 8`).
    ///
    /// FP16 = 2.0, Q8_0 = 1.0626, Q4_0 = 0.5625 and Q4_K_M = 0.6118. See
    /// [`BITS_PER_WEIGHT`] for the source of each value and for the
    /// weights-only scope note.
    pub fn bytes_per_param(self) -> f64 {
        self.bits_per_weight() / 8.0
    }

    /// Canonical lowercase name (also the JSON value).
    pub fn as_str(self) -> &'static str {
        match self {
            Quant::Fp16 => "fp16",
            Quant::Q8_0 => "q8_0",
            Quant::Q4_0 => "q4_0",
            Quant::Q4_K_M => "q4_k_m",
        }
    }

    /// Heuristic prefill slowdown from dequantizing weights on the fly.
    ///
    /// FP16 needs none (1.0); quantized formats pay for unpacking blocks
    /// during the compute-bound prefill. These are initial values to be
    /// tuned against measured prefill per quant — they rank formats
    /// correctly today, they do not claim to be measured constants.
    pub fn dequant_penalty(self) -> f64 {
        match self {
            Quant::Fp16 => 1.0,
            Quant::Q8_0 => 1.15,
            Quant::Q4_0 | Quant::Q4_K_M => 1.3,
        }
    }
}

impl std::fmt::Display for Quant {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for Quant {
    type Err = EstimateError;

    fn from_str(input: &str) -> Result<Self, Self::Err> {
        match input.trim().to_ascii_lowercase().as_str() {
            "fp16" => Ok(Self::Fp16),
            "q8_0" => Ok(Self::Q8_0),
            "q4_0" => Ok(Self::Q4_0),
            "q4_k_m" => Ok(Self::Q4_K_M),
            other => Err(invalid_quant(other)),
        }
    }
}

/// The `InvalidQuant` payload: the rejected value plus every accepted name,
/// mirroring [`parse_arch`] so a typo is actionable.
fn invalid_quant(input: &str) -> EstimateError {
    let known = BITS_PER_WEIGHT
        .iter()
        .map(|(quant, _)| quant.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    EstimateError::InvalidQuant(format!("{input} (known: {known})"))
}

/// Per-layer KV-cache layout for hybrid and looped stacks.
///
/// A dense transformer keeps a full KV cache on every layer. Hybrid models mix
/// full attention, sliding-window attention and convolution/SSM blocks, so the
/// uniform [`Arch::n_layer`] factor overestimates both decode traffic and the
/// cache a RAM/VRAM fit must reserve. `None` on [`Arch::kv_layers`] means
/// "unknown: assume every layer is full", which leaves dense models unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct KvLayerMix {
    /// Layers that keep the whole context (full attention).
    pub full: u32,
    /// Layers with a sliding-window cache.
    pub sliding: u32,
    /// Layers with no KV cache at all (convolution, SSM, recurrent).
    pub conv: u32,
    /// Re-used core block, when the stack is a loop transformer.
    ///
    /// Omitted from older cache entries and for ordinary stacks, which keep
    /// exactly one application per stored layer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loops: Option<KvLoop>,
}

/// A shared core block re-applied `passes` times (loop transformer).
///
/// Weight sharing is not KV sharing: every application of the core keeps its
/// own K/V history, so the core multiplies KV bytes (and per-token attention
/// work) by `passes` while the weight footprint stays that of the stored
/// layers. `thinkingmachines/Inkling-2-Mini` is the reference shape: 24 stored
/// layers = prelude 0-5 (1 pass) + core 6-17 (3 passes) + coda 18-23 (1 pass),
/// i.e. 48 layer applications, but the same 24 layers of weights.
///
/// Only the cache is scaled here. Decode also re-reads the core's weights and
/// prefill repeats its FLOPs on every pass; the roofline does not model that
/// yet, so a loop model's decode and TTFT predictions are low by roughly the
/// core share × (passes − 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct KvLoop {
    /// Total applications of a core layer (2 or more; 1 is "no loop").
    pub passes: u32,
    /// Full-attention layers inside the re-used core.
    pub full: u32,
    /// Sliding-window layers inside the re-used core.
    pub sliding: u32,
    /// Convolution/SSM layers inside the re-used core (no KV cache).
    #[serde(default)]
    pub conv: u32,
}

/// Share of a full KV cache kept by one sliding-window layer.
///
/// Approximation (documented in [`KvLayerMix::effective_layers`]): a sliding
/// layer retains a fixed-size window, so its cache stops growing once the
/// window fills. 0.25 approximates a 4K window over the model's usual 16K
/// working context and errs high, which is the safe direction for a fit check.
pub const SLIDING_KV_LAYER_FRACTION: f64 = 0.25;

impl KvLayerMix {
    /// Extra applications the loop core adds on top of its stored layers.
    fn extra_passes(self) -> (u32, u32, u32) {
        self.loops.map_or((0, 0, 0), |loops| {
            (loops.passes.saturating_sub(1), loops.full, loops.sliding)
        })
    }

    /// Effective number of full-KV layers.
    ///
    /// Sliding layers are counted at [`SLIDING_KV_LAYER_FRACTION`] because the
    /// estimator has no context length here: a 4K window inside a 16K default
    /// context keeps a quarter of the bytes. Convolution/SSM layers keep
    /// nothing. Loop-core layers are counted once per extra pass for the same
    /// reason: each application owns its own cache. This is a labelled
    /// approximation, not a measured ratio.
    pub fn effective_layers(self) -> f64 {
        let (extra, extra_full, extra_sliding) = self.extra_passes();
        let full = f64::from(self.full) + f64::from(extra) * f64::from(extra_full);
        let sliding = f64::from(self.sliding) + f64::from(extra) * f64::from(extra_sliding);
        full + sliding * SLIDING_KV_LAYER_FRACTION
    }

    /// Layer applications the stack performs per token, KV or not.
    ///
    /// Dense stacks return [`Self::full`] + [`Self::sliding`] + [`Self::conv`].
    /// A loop transformer adds every extra core pass, so Inkling-2-Mini's
    /// 24 stored layers (12 of them a 3-pass core) yield 48.
    pub fn applications(self) -> u32 {
        let (extra, extra_full, extra_sliding) = self.extra_passes();
        let stored = self.full + self.sliding + self.conv;
        let repeated = extra * (extra_full + extra_sliding + self.loops.map_or(0, |l| l.conv));
        stored + repeated
    }

    /// True when every stored layer is full attention and nothing is re-run,
    /// so no scaling is needed.
    pub fn is_dense(self) -> bool {
        self.sliding == 0 && self.conv == 0 && self.loops.is_none()
    }
}

/// KV-cache shape of a known transformer architecture.
///
/// Only the fields that size the KV cache are carried: per layer the cache
/// stores one K and one V tensor, each `n_kv_heads × head_dim` values. Values
/// are pinned in [`ARCH_PRESETS`] and unit-tested, so a typo cannot silently
/// skew the decode estimate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Arch {
    /// Canonical preset name accepted by `--arch` (case-insensitive).
    pub name: &'static str,
    /// Number of transformer layers.
    pub n_layer: u32,
    /// Number of key/value heads (GQA/MQA), not the attention-head count.
    pub n_kv_heads: u32,
    /// Per-head dimension of K/V.
    pub head_dim: u32,
    /// Hybrid layer mix; `None` keeps the dense "every layer full" assumption.
    pub kv_layers: Option<KvLayerMix>,
}

/// Documented architecture presets.
///
/// Keep this list short and certain: every entry below is pinned by a unit
/// test. To add one, verify all three values against the model's published
/// `config.json` (`num_hidden_layers`, `num_key_value_heads`, `head_dim`),
/// then extend this table and its test. The KV math is
/// [`kv_bytes_per_token`].
pub const ARCH_PRESETS: &[Arch] = &[
    Arch {
        name: "llama-3.1-8b",
        // Llama-3.1-8B config.json: 32 layers, 8 KV heads, head_dim 128.
        n_layer: 32,
        n_kv_heads: 8,
        head_dim: 128,
        kv_layers: None,
    },
    Arch {
        name: "llama-3.1-70b",
        // Llama-3.1-70B config.json: 80 layers, 8 KV heads, head_dim 128.
        n_layer: 80,
        n_kv_heads: 8,
        head_dim: 128,
        kv_layers: None,
    },
    Arch {
        name: "qwen2.5-7b",
        // Qwen2.5-7B config.json: 28 layers, 4 KV heads, head_dim 128.
        n_layer: 28,
        n_kv_heads: 4,
        head_dim: 128,
        kv_layers: None,
    },
    Arch {
        name: "qwen3-30b-a3b",
        // Qwen/Qwen3-30B-A3B-GGUF (Qwen3-30B-A3B-Q4_K_M.gguf) metadata:
        // `qwen3moe.block_count=48`, `qwen3moe.attention.head_count_kv=4`,
        // `qwen3moe.attention.key_length=128` (verified 2026-11-29 against
        // the published file header). Attention is dense on all 48 MoE
        // layers, so the KV cache is sized exactly like a dense 48-layer
        // model; only the weights streamed per token shrink, see [`MoeSpec`].
        n_layer: 48,
        n_kv_heads: 4,
        head_dim: 128,
        kv_layers: None,
    },
];

/// MoE routing facts for presets whose catalog entry may predate
/// `active_params`.
///
/// `(preset, total params, active params)`. Kept beside [`ARCH_PRESETS`] so a
/// resolve-time fallback can fill a missing catalog field from the same shape
/// table `--arch` uses. Only sparse models belong here; every preset without an
/// entry is dense and keeps the total count.
pub const ARCH_PRESET_MOE: &[(&str, u64, u64)] = &[
    // Qwen3-30B-A3B: 30.53B total, 3.35B routed per token (128 experts,
    // 8 active, 48 layers, 768-wide experts).
    ("qwen3-30b-a3b", 30_532_122_624, 3_353_032_704),
];

/// Active parameter count for `arch` from the preset table, when its shape
/// (and, within 5%, its total size) matches a known sparse preset.
///
/// The params guard keeps a differently sized model that happens to share the
/// 48-layer/4-KV-head/128-dim shape from being labelled MoE. Returns `None`
/// for dense or unknown shapes.
pub fn moe_active_params_for_arch(arch: &Arch, params: u64) -> Option<u64> {
    let preset = ARCH_PRESETS.iter().find(|preset| {
        preset.name == arch.name
            || (preset.n_layer == arch.n_layer
                && preset.n_kv_heads == arch.n_kv_heads
                && preset.head_dim == arch.head_dim)
    })?;
    let (_, total, active) = ARCH_PRESET_MOE
        .iter()
        .find(|(name, _, _)| *name == preset.name)?;
    let delta = params.abs_diff(*total) as f64;
    (delta / *total as f64 <= 0.05 && *active < params).then_some(*active)
}

/// Resolve an `--arch` preset name, case-insensitively.
///
/// The error names the accepted presets so a typo is actionable.
pub fn parse_arch(input: &str) -> Result<&'static Arch, EstimateError> {
    let name = input.trim();
    ARCH_PRESETS
        .iter()
        .find(|arch| arch.name.eq_ignore_ascii_case(name))
        .ok_or_else(|| {
            let known = ARCH_PRESETS
                .iter()
                .map(|arch| arch.name)
                .collect::<Vec<_>>()
                .join(", ");
            EstimateError::InvalidArch(format!("{name} (known: {known})"))
        })
}

/// Bytes of KV cache read per generated token for `arch`, assuming f16 K/V.
///
/// ```text
/// 2 (K + V) × effective_layers × n_kv_heads × head_dim × 2 bytes (f16)
/// ```
///
/// `effective_layers` is [`Arch::n_layer`] for a dense model and
/// [`KvLayerMix::effective_layers`] for a hybrid one (full layers plus a
/// fraction of the sliding layers; convolution layers count zero; loop-core
/// layers count once per extra pass).
///
/// This is the per-token KV *read* that decode adds on top of the weights;
/// multiply by the context length with [`kv_total_bytes`].
pub fn kv_bytes_per_token(arch: &Arch) -> f64 {
    let layers = arch
        .kv_layers
        .map_or(f64::from(arch.n_layer), KvLayerMix::effective_layers);
    2.0 * layers * f64::from(arch.n_kv_heads) * f64::from(arch.head_dim) * 2.0
}

/// Total KV-cache bytes for a context of `ctx` tokens: per-token × ctx.
pub fn kv_total_bytes(arch: &Arch, ctx: u32) -> f64 {
    kv_bytes_per_token(arch) * ctx as f64
}

/// Bytes per KV element for a cache type: f16 = 2 B, q8_0 = 34/32 B (32
/// values plus an f16 scale), q4_0 = 18/32 B. Formats with no KV-cache
/// type (`q4_k_m`) fall back to f16.
pub fn kv_elem_bytes(cache: Quant) -> f64 {
    match cache {
        Quant::Q8_0 => 34.0 / 32.0,
        Quant::Q4_0 => 18.0 / 32.0,
        Quant::Fp16 | Quant::Q4_K_M => 2.0,
    }
}

/// KV tokens a decode step reads on average: `prompt + gen / 2`, capped at
/// the context window. This is the *throughput* length; RAM capacity still
/// uses the full `n_ctx` (see [`kv_total_bytes`]).
pub fn kv_filled_tokens(prompt_tokens: u64, gen_tokens: u64, n_ctx: u32) -> u32 {
    let filled = prompt_tokens.saturating_add(gen_tokens / 2);
    u32::try_from(filled).unwrap_or(u32::MAX).min(n_ctx)
}

/// Weight bytes streamed per token: the GGUF file size when the source is a
/// file (embeddings and mixed-precision tensors included), otherwise the
/// nominal `params × bytes_per_param`.
pub fn weight_bytes_for(params: u64, quant: Quant, file_bytes: Option<u64>) -> f64 {
    file_bytes.map_or_else(
        || params as f64 * quant.bytes_per_param(),
        |bytes| bytes as f64,
    )
}

/// Mixture-of-Experts routing shape read from a GGUF header or a Hugging Face
/// `config.json`.
///
/// Only *routed* experts are described here: shared experts are always active
/// and therefore already part of every parameter count. Attention stays dense
/// in every MoE architecture shipped today, so this shape changes the weights
/// a decode step reads — never the KV cache, which is still sized from
/// [`Arch`] layer/head counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MoeSpec {
    /// Routed experts per layer (`num_experts` / `<arch>.expert_count`).
    pub experts: u32,
    /// Experts the router activates per token (`num_experts_per_tok` /
    /// `<arch>.expert_used_count`).
    pub experts_used: u32,
}

impl MoeSpec {
    /// True when the router reads a strict subset of the experts. A "MoE" that
    /// activates every expert is dense per token and must stay dense here.
    pub fn is_sparse(self) -> bool {
        self.experts_used > 0 && self.experts_used < self.experts
    }
}

/// Active parameter count of a sparse MoE model from its GGUF facts.
///
/// Per token the router skips `(experts - experts_used)` blocks of
/// `3 × hidden × expert_ff` weights per layer; every other tensor (attention,
/// norms, embeddings, router, shared experts) is read in full. So:
///
/// ```text
/// active = total − (experts − experts_used) × layers × 3 × hidden × expert_ff
/// ```
///
/// Returns `None` for a dense model, or when the header lacks a value the
/// formula needs; callers then keep the total count, which is exactly today's
/// behaviour.
pub fn moe_active_params(
    total_params: u64,
    moe: MoeSpec,
    n_layer: u32,
    hidden: u32,
    expert_ff: u32,
) -> Option<u64> {
    if !moe.is_sparse() || n_layer == 0 || hidden == 0 || expert_ff == 0 {
        return None;
    }
    let skipped_experts = u64::from(moe.experts - moe.experts_used);
    let skipped = skipped_experts
        .checked_mul(u64::from(n_layer))?
        .checked_mul(3)?
        .checked_mul(u64::from(hidden))?
        .checked_mul(u64::from(expert_ff))?;
    let active = total_params.checked_sub(skipped)?;
    (active > 0 && active < total_params).then_some(active)
}

/// The parameter count a decode step reads: the routed-expert count when it is
/// a real sparse subset of `params`, otherwise `params` (dense models, older
/// catalog entries, or a nonsense value).
pub fn working_params(params: u64, active_params: Option<u64>) -> u64 {
    active_params
        .filter(|&active| active > 0 && active < params)
        .unwrap_or(params)
}

/// Weight bytes one decode step streams for `quant`.
///
/// `active_params` is [`moe_active_params`] for a sparse MoE model and `None`
/// for a dense one. With a real file size the active share is
/// `active / total` of that file: a GGUF's tensor bytes track its parameter
/// counts, and mixed precision shifts both by the same layout. Dense models
/// and MoE entries without an active count fall through to
/// [`weight_bytes_for`] unchanged (bit-identical).
pub fn decode_weight_bytes(
    params: u64,
    active_params: Option<u64>,
    quant: Quant,
    file_bytes: Option<u64>,
) -> f64 {
    let active = working_params(params, active_params);
    match (active < params, file_bytes) {
        (true, Some(bytes)) => bytes as f64 * (active as f64 / params as f64),
        (true, None) => active as f64 * quant.bytes_per_param(),
        _ => weight_bytes_for(params, quant, file_bytes),
    }
}

/// A parsed model description: parameter count plus weight format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelSpec {
    pub params: u64,
    pub quant: Quant,
}

impl ModelSpec {
    /// Total weight footprint in bytes (parameters × bytes per parameter).
    pub fn weight_bytes(&self) -> f64 {
        self.params as f64 * self.quant.bytes_per_param()
    }
}

/// Parse a human model size: `"135M"`, `"1.2B"`, or a plain integer such as
/// `"7000000"`. Suffixes are case-insensitive and decimal values are allowed
/// (`"0.5B"`). Zero, negatives, NaN/Inf and garbage are rejected instead of
/// being coerced to a bogus size.
/// Parse a comma-separated quant list such as `"fp16,q8_0,q4_k_m"`.
///
/// Entries are trimmed and parsed case-insensitively; duplicates are dropped
/// in first-seen order. An empty list or an empty entry is rejected instead of
/// silently ignored.
pub fn parse_quants(input: &str) -> Result<Vec<Quant>, EstimateError> {
    let mut quants = Vec::new();
    for part in input.split(',') {
        let part = part.trim();
        if part.is_empty() {
            return Err(invalid_quant(input.trim()));
        }
        let quant: Quant = part.parse()?;
        if !quants.contains(&quant) {
            quants.push(quant);
        }
    }

    if quants.is_empty() {
        Err(invalid_quant(input.trim()))
    } else {
        Ok(quants)
    }
}

pub fn parse_params(input: &str) -> Result<u64, EstimateError> {
    let text = input.trim();
    if text.is_empty() {
        return Err(EstimateError::InvalidModel(
            "empty size (expected e.g. 135M, 1.2B or 7000000)".to_string(),
        ));
    }

    let (number, multiplier) = match text.as_bytes().last().copied() {
        Some(b'm' | b'M') => (&text[..text.len() - 1], 1_000_000.0),
        Some(b'b' | b'B') => (&text[..text.len() - 1], 1_000_000_000.0),
        _ => (text, 1.0),
    };
    let number = number.trim();
    if number.is_empty() {
        return Err(EstimateError::InvalidModel(input.to_string()));
    }

    // Plain integers stay exact (no f64 round-trip above 2^53).
    if multiplier == 1.0 {
        let params: u64 = number
            .parse()
            .map_err(|_| EstimateError::InvalidModel(input.to_string()))?;
        return if params == 0 {
            Err(EstimateError::InvalidModel(input.to_string()))
        } else {
            Ok(params)
        };
    }

    let value: f64 = number
        .parse()
        .map_err(|_| EstimateError::InvalidModel(input.to_string()))?;
    let scaled = value * multiplier;
    if !value.is_finite() || value <= 0.0 || !scaled.is_finite() || scaled >= u64::MAX as f64 {
        return Err(EstimateError::InvalidModel(input.to_string()));
    }

    let params = scaled.round() as u64;
    if params == 0 {
        Err(EstimateError::InvalidModel(input.to_string()))
    } else {
        Ok(params)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_millions() {
        assert_eq!(parse_params("135M").expect("135M"), 135_000_000);
        assert_eq!(parse_params("135m").expect("lowercase suffix"), 135_000_000);
        assert_eq!(parse_params(" 135M ").expect("whitespace"), 135_000_000);
    }

    #[test]
    fn parses_billions_with_decimals() {
        assert_eq!(parse_params("1.2B").expect("1.2B"), 1_200_000_000);
        assert_eq!(parse_params("0.5b").expect("0.5b"), 500_000_000);
        assert_eq!(parse_params("7B").expect("7B"), 7_000_000_000);
    }

    #[test]
    fn parses_plain_integer_exactly() {
        assert_eq!(parse_params("7000000").expect("plain"), 7_000_000);
        assert_eq!(
            parse_params("9007199254740993").expect("above f64 precision"),
            9_007_199_254_740_993
        );
    }

    #[test]
    fn rejects_bad_sizes() {
        for input in ["", "M", "B", "abc", "NaN", "inf", "-5M", "0", "0.0B"] {
            assert!(parse_params(input).is_err(), "{input:?} should be rejected");
        }
    }

    #[test]
    fn parses_comma_separated_quants() {
        assert_eq!(
            parse_quants("fp16,q8_0,q4_k_m").expect("list"),
            vec![Quant::Fp16, Quant::Q8_0, Quant::Q4_K_M]
        );
        assert_eq!(
            parse_quants(" FP16 , q4_0 ").expect("trimmed"),
            vec![Quant::Fp16, Quant::Q4_0]
        );
        assert_eq!(
            parse_quants("q8_0,q8_0").expect("deduped"),
            vec![Quant::Q8_0]
        );
    }

    #[test]
    fn rejects_empty_or_invalid_quant_lists() {
        for input in ["", ",", "fp16,", ",q8_0", "fp16,,q8_0", "int3"] {
            assert!(parse_quants(input).is_err(), "{input:?} should be rejected");
        }
    }

    #[test]
    fn quant_parses_case_insensitively() {
        assert_eq!("FP16".parse::<Quant>().expect("FP16"), Quant::Fp16);
        assert_eq!("Q8_0".parse::<Quant>().expect("Q8_0"), Quant::Q8_0);
        assert_eq!("q4_0".parse::<Quant>().expect("q4_0"), Quant::Q4_0);
        assert_eq!("Q4_K_M".parse::<Quant>().expect("Q4_K_M"), Quant::Q4_K_M);
        assert_eq!(" q4_k_m ".parse::<Quant>().expect("trimmed"), Quant::Q4_K_M);
    }

    #[test]
    fn quant_rejects_unknown_names() {
        let err = "int3".parse::<Quant>().expect_err("int3 is not ranked");
        assert!(matches!(err, EstimateError::InvalidQuant(_)));
        let message = err.to_string();
        for name in ["fp16", "q8_0", "q4_0", "q4_k_m"] {
            assert!(message.contains(name), "{message}");
        }
        let empty = parse_quants("fp16,,q8_0").expect_err("empty entry");
        assert!(empty.to_string().contains("known:"), "{empty}");
    }

    #[test]
    fn bits_per_weight_matches_the_documented_table() {
        assert_eq!(Quant::Fp16.bits_per_weight(), 16.0);
        assert_eq!(Quant::Q8_0.bits_per_weight(), 8.5008);
        assert_eq!(Quant::Q4_0.bits_per_weight(), 4.5);
        assert_eq!(Quant::Q4_K_M.bits_per_weight(), 4.8944);
    }

    #[test]
    fn bytes_per_param_matches_the_documented_table() {
        assert_eq!(Quant::Fp16.bytes_per_param(), 2.0);
        assert!((Quant::Q8_0.bytes_per_param() - 1.0626).abs() < 1e-12);
        assert!((Quant::Q4_0.bytes_per_param() - 0.5625).abs() < 1e-12);
        assert!((Quant::Q4_K_M.bytes_per_param() - 0.6118).abs() < 1e-9);
    }

    #[test]
    fn quant_names_roundtrip_through_display() {
        for quant in [Quant::Fp16, Quant::Q8_0, Quant::Q4_0, Quant::Q4_K_M] {
            assert_eq!(
                quant.to_string().parse::<Quant>().expect("roundtrip"),
                quant
            );
        }
    }

    #[test]
    fn model_spec_computes_weight_bytes() {
        let spec = ModelSpec {
            params: 7_000_000_000,
            quant: Quant::Fp16,
        };
        assert_eq!(spec.weight_bytes(), 14_000_000_000.0);
    }

    #[test]
    fn arch_presets_pin_the_published_shapes() {
        let llama_8b = parse_arch("llama-3.1-8b").expect("llama-3.1-8b");
        assert_eq!(
            (llama_8b.n_layer, llama_8b.n_kv_heads, llama_8b.head_dim),
            (32, 8, 128)
        );

        let llama_70b = parse_arch("llama-3.1-70b").expect("llama-3.1-70b");
        assert_eq!(
            (llama_70b.n_layer, llama_70b.n_kv_heads, llama_70b.head_dim),
            (80, 8, 128)
        );

        let qwen = parse_arch("qwen2.5-7b").expect("qwen2.5-7b");
        assert_eq!((qwen.n_layer, qwen.n_kv_heads, qwen.head_dim), (28, 4, 128));

        let moe = parse_arch("qwen3-30b-a3b").expect("qwen3-30b-a3b");
        assert_eq!((moe.n_layer, moe.n_kv_heads, moe.head_dim), (48, 4, 128));
        // MoE layers keep a dense KV cache: 2 × 48 × 4 × 128 × 2 B = 96 KiB.
        assert_eq!(kv_bytes_per_token(moe), 98_304.0);
    }

    #[test]
    fn preset_moe_fallback_matches_shape_and_size_only() {
        let moe = parse_arch("qwen3-30b-a3b").expect("preset");
        assert_eq!(
            moe_active_params_for_arch(moe, 30_532_122_624),
            Some(3_353_032_704)
        );
        // A catalog shape ("catalog") still matches by geometry.
        let catalog = Arch {
            name: "catalog",
            n_layer: 48,
            n_kv_heads: 4,
            head_dim: 128,
            kv_layers: None,
        };
        assert_eq!(
            moe_active_params_for_arch(&catalog, 30_532_122_624),
            Some(3_353_032_704)
        );
        // A 30B dense model with the same geometry must not be relabelled.
        assert_eq!(moe_active_params_for_arch(moe, 8_000_000_000), None);
        let dense = parse_arch("llama-3.1-8b").expect("dense");
        assert_eq!(moe_active_params_for_arch(dense, 8_030_000_000), None);
    }

    #[test]
    fn arch_lookup_is_case_insensitive_and_rejects_unknown_names() {
        assert_eq!(
            parse_arch("Llama-3.1-70B").expect("mixed case").name,
            "llama-3.1-70b"
        );
        assert_eq!(
            parse_arch("  qwen2.5-7b  ").expect("trimmed").name,
            "qwen2.5-7b"
        );
        let err = parse_arch("smollm2-135m").expect_err("unknown arch");
        assert!(matches!(err, EstimateError::InvalidArch(_)), "got {err:?}");
        let message = err.to_string();
        assert!(message.contains("llama-3.1-8b"), "message: {message}");
    }

    #[test]
    fn kv_bytes_follow_the_documented_formula() {
        let llama_8b = parse_arch("llama-3.1-8b").expect("preset");
        // 2 (K+V) × 32 × 8 × 128 × 2 bytes = 131_072 B/token (128 KiB).
        assert_eq!(kv_bytes_per_token(llama_8b), 131_072.0);
        assert_eq!(kv_total_bytes(llama_8b, 2048), 268_435_456.0);

        let llama_70b = parse_arch("llama-3.1-70b").expect("preset");
        // 2 × 80 × 8 × 128 × 2 = 327_680 B/token.
        assert_eq!(kv_bytes_per_token(llama_70b), 327_680.0);

        let qwen = parse_arch("qwen2.5-7b").expect("preset");
        // 2 × 28 × 4 × 128 × 2 = 57_344 B/token.
        assert_eq!(kv_bytes_per_token(qwen), 57_344.0);
        assert_eq!(kv_total_bytes(qwen, 0), 0.0);
    }

    #[test]
    fn hybrid_kv_counts_only_attention_layers() {
        // LFM3-style split: 6 full + 5 sliding + 13 convolution = 24 layers.
        let arch = Arch {
            name: "lfm3-hybrid",
            n_layer: 24,
            n_kv_heads: 8,
            head_dim: 128,
            kv_layers: Some(KvLayerMix {
                full: 6,
                sliding: 5,
                conv: 13,
                loops: None,
            }),
        };
        let hybrid = kv_bytes_per_token(&arch);
        // 2 × (6 + 5 × 0.25) × 8 × 128 × 2.
        assert!((hybrid - 2.0 * 7.25 * 8.0 * 128.0 * 2.0).abs() < 1e-9);

        let dense = Arch {
            kv_layers: None,
            ..arch
        };
        let dense_bytes = kv_bytes_per_token(&dense);
        assert_eq!(dense_bytes, 2.0 * 24.0 * 8.0 * 128.0 * 2.0);
        assert!(hybrid < dense_bytes * 0.35, "{hybrid} vs {dense_bytes}");
        assert_eq!(kv_total_bytes(&arch, 4096), hybrid * 4096.0);
    }

    #[test]
    fn kv_filled_tokens_is_prompt_plus_half_gen_capped_at_ctx() {
        assert_eq!(kv_filled_tokens(512, 128, 2048), 576);
        assert_eq!(kv_filled_tokens(512, 128, 8192), 576);
        assert_eq!(kv_filled_tokens(512, 128, 256), 256);
    }

    #[test]
    fn q8_0_kv_is_about_half_of_f16() {
        let ratio = kv_elem_bytes(Quant::Q8_0) / kv_elem_bytes(Quant::Fp16);
        assert!((ratio - 0.531_25).abs() < 1e-12, "ratio {ratio}");
    }

    #[test]
    fn weight_bytes_prefers_the_file_size() {
        assert_eq!(
            weight_bytes_for(135_000_000, Quant::Q4_K_M, Some(103_700_000)),
            103_700_000.0
        );
        let nominal = weight_bytes_for(135_000_000, Quant::Q4_K_M, None);
        assert!((nominal - 135_000_000.0 * 0.6118).abs() < 1.0);
    }

    #[test]
    fn loop_cores_multiply_kv_but_not_weights() {
        // Inkling-2-Mini: 24 stored layers, 4 full (one every 6) and 20
        // sliding, with layers 6-17 re-applied 3 times.
        let arch = Arch {
            name: "inkling2-loop",
            n_layer: 24,
            n_kv_heads: 8,
            head_dim: 128,
            kv_layers: Some(KvLayerMix {
                full: 4,
                sliding: 20,
                conv: 0,
                loops: Some(KvLoop {
                    passes: 3,
                    full: 2,
                    sliding: 10,
                    conv: 0,
                }),
            }),
        };
        let mix = arch.kv_layers.expect("mix");
        // 12 prelude/coda layers once + 12 core layers three times.
        assert_eq!(mix.applications(), 48);
        // 4 + 2 extra full = 8; (20 + 20 extra sliding) × 0.25 = 10.
        assert!((mix.effective_layers() - 18.0).abs() < 1e-12);
        assert_eq!(kv_bytes_per_token(&arch), 2.0 * 18.0 * 8.0 * 128.0 * 2.0);

        // Without the loop the same stack would read 4 + 5 = 9 layer-caches.
        let no_loop = Arch {
            kv_layers: Some(KvLayerMix { loops: None, ..mix }),
            ..arch
        };
        assert_eq!(no_loop.kv_layers.map(KvLayerMix::applications), Some(24));
        assert_eq!(kv_bytes_per_token(&no_loop), 2.0 * 9.0 * 8.0 * 128.0 * 2.0);
        // Weights still come from the 24 stored layers (Arch::n_layer).
        assert_eq!(arch.n_layer, 24);
    }

    #[test]
    fn dense_decode_bytes_are_bit_identical_to_weight_bytes() {
        // Every dense caller must see exactly the pre-MoE number.
        for quant in [Quant::Fp16, Quant::Q8_0, Quant::Q4_0, Quant::Q4_K_M] {
            for file_bytes in [None, Some(103_700_000)] {
                assert_eq!(
                    decode_weight_bytes(135_000_000, None, quant, file_bytes),
                    weight_bytes_for(135_000_000, quant, file_bytes)
                );
                // An active count equal to the total is dense too.
                assert_eq!(
                    decode_weight_bytes(135_000_000, Some(135_000_000), quant, file_bytes),
                    weight_bytes_for(135_000_000, quant, file_bytes)
                );
            }
        }
    }

    #[test]
    fn moe_active_params_drops_only_the_unrouted_experts() {
        // Qwen3-30B-A3B GGUF header numbers: 48 layers, hidden 2048, 128
        // experts read 8 at a time with a 768-wide expert FFN.
        let moe = MoeSpec {
            experts: 128,
            experts_used: 8,
        };
        assert!(moe.is_sparse());
        let total = 30_532_122_624_u64;
        let active = moe_active_params(total, moe, 48, 2048, 768).expect("sparse MoE");
        // 120 skipped experts × 48 layers × 3 × 2048 × 768 = 27.18B.
        assert_eq!(active, 3_353_032_704);
        assert!(active * 8 < total, "active must be far below the total");

        // Dense and incomplete headers keep the total count.
        let dense = MoeSpec {
            experts: 8,
            experts_used: 8,
        };
        assert!(!dense.is_sparse());
        assert_eq!(moe_active_params(total, dense, 48, 2048, 768), None);
        assert_eq!(moe_active_params(0, moe, 48, 2048, 768), None);
        assert_eq!(moe_active_params(total, moe, 48, 2048, 0), None);
        assert_eq!(moe_active_params(total, moe, 0, 2048, 768), None);
    }

    #[test]
    fn moe_decode_streams_only_the_active_expert_bytes() {
        let total = 30_532_122_624_u64;
        let active = 3_353_032_704_u64;
        // Nominal: active params at the quant's real bytes per weight.
        let nominal = decode_weight_bytes(total, Some(active), Quant::Q4_K_M, None);
        assert!((nominal - active as f64 * Quant::Q4_K_M.bytes_per_param()).abs() < 1.0);
        assert!(nominal < weight_bytes_for(total, Quant::Q4_K_M, None) / 8.0);

        // File: the active share of the pinned GGUF size, so a 18.56 GB file
        // streams ~2.04 GB per token, not 18.56 GB.
        let file = 18_556_685_824_u64;
        let streamed = decode_weight_bytes(total, Some(active), Quant::Q4_K_M, Some(file));
        let expected = file as f64 * (active as f64 / total as f64);
        assert!((streamed - expected).abs() < 1.0);
        assert!(streamed < file as f64 / 8.0, "{streamed}");
    }
}
