//! Online `config.json` fetch with an offline disk cache.
//!
//! `estimate --model <org>/<name>` resolves models outside the embedded
//! catalog by reading Hugging Face's `config.json` (about 2 KiB). The network
//! is an enhancement, never a requirement:
//!
//! 1. a fresh (< 30 days) cache is used without touching the network,
//! 2. otherwise the config is fetched and the cache rewritten,
//! 3. a failed fetch degrades to the stale cache entry,
//! 4. then to the embedded catalog when the repository name matches exactly,
//! 5. otherwise the caller gets a clean error naming `--params` / `--arch`.
//!
//! The cache lives at `.attune/catalog-cache.json` relative to the current
//! working directory. That keeps the project free of a home-directory crate
//! while still surviving across runs; the file is gitignored and holds one
//! entry, `{name, fetched_at_unix, entry}`.
//!
//! Only [`fetch_config`] performs network I/O. [`parse_config_json`], the
//! cache helpers and [`resolve_hf_model_at`] are deterministic, so tests never
//! need network access (the one transport test talks to a closed localhost
//! port).

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use super::catalog::{ModelEntry, MODEL_CATALOG};
use super::{Arch, KvLayerMix, KvLoop};
use crate::EstimateError;

/// Timeout for the whole ~2 KiB config request.
pub const FETCH_TIMEOUT_SECS: u64 = 5;

/// How long a cached config stays fresh: 30 days.
pub const CACHE_MAX_AGE_SECS: u64 = 30 * 24 * 60 * 60;

/// Cache directory, relative to the current working directory.
pub const CACHE_DIR: &str = ".attune";

/// Cache file name inside [`CACHE_DIR`].
pub const CACHE_FILE: &str = "catalog-cache.json";

const HF_BASE_URL: &str = "https://huggingface.co";
const SECS_PER_DAY: u64 = 24 * 60 * 60;

/// Model facts recovered from a Hugging Face `config.json`.
///
/// This is the owned, runtime counterpart of [`ModelEntry`]: it cannot borrow
/// the `'static` catalog strings. `params` is derived from the published
/// architecture fields (see [`parse_config_json`]) because `config.json` does
/// not carry a parameter count.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FetchedConfig {
    /// Derived parameter count used for the weight footprint.
    pub params: u64,
    /// `num_hidden_layers`.
    pub n_layer: u32,
    /// `num_key_value_heads`, falling back to `num_attention_heads`.
    pub n_kv_heads: u32,
    /// `head_dim` when published, otherwise `hidden_size / num_attention_heads`.
    pub head_dim: u32,
    /// `max_position_embeddings`, or 0 when the config omits it.
    pub ctx_default: u32,
    /// Hybrid layer mix from `layer_types` / `full_attn_idxs`.
    ///
    /// `None` means the config did not describe a hybrid stack, so the dense
    /// "every layer keeps a full KV cache" assumption applies. `#[serde(default)]`
    /// keeps older cache entries readable.
    #[serde(default)]
    pub kv_layers: Option<KvLayerMix>,
    /// Active (routed-expert) parameter count for a sparse mixture of experts,
    /// derived from `num_experts` / `num_experts_per_tok` /
    /// `moe_intermediate_size`. `None` for dense configs, so old cache entries
    /// and every dense model behave exactly as before.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_params: Option<u64>,
}

impl FetchedConfig {
    /// KV-cache shape for the existing roofline math.
    ///
    /// `Arch::name` is display-only on this path, so the runtime-fetched
    /// model keeps the static label `"hf-config"`.
    pub fn arch(&self) -> Arch {
        Arch {
            name: "hf-config",
            n_layer: self.n_layer,
            n_kv_heads: self.n_kv_heads,
            head_dim: self.head_dim,
            kv_layers: self.kv_layers,
        }
    }
}

/// One cached config: the repository id, when it was fetched, and its facts.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CachedConfig {
    /// Hugging Face repository id (`org/name`).
    pub name: String,
    /// Unix timestamp (seconds) of the successful fetch.
    pub fetched_at_unix: u64,
    /// Facts parsed from that `config.json`.
    pub entry: FetchedConfig,
}

/// Where a resolved model's facts came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfigSource {
    /// A fresh on-disk cache entry, no network access.
    Cache,
    /// A successful fetch from Hugging Face.
    Fetch,
    /// A stale cache entry served because the refetch failed.
    StaleCache,
    /// The embedded catalog, matched by the repository name after a failed
    /// fetch (e.g. `HuggingFaceTB/SmolLM2-135M`).
    EmbeddedCatalog,
}

/// The model facts plus provenance and non-fatal notices for `estimate`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedHfModel {
    /// Report label: the repository id (or catalog name on the embedded path).
    pub label: String,
    /// Parameter count used for the weight footprint.
    pub params: u64,
    /// KV-cache shape.
    pub arch: Arch,
    /// Documented default context window (`max_position_embeddings`), or
    /// `None` when the config omits it. The CLI uses this only when `--ctx`
    /// was not passed.
    pub ctx_default: Option<u32>,
    /// Active (routed-expert) parameter count for a sparse MoE model; `None`
    /// for dense models.
    pub active_params: Option<u64>,
    /// Which source supplied the facts.
    pub source: ConfigSource,
    /// Notices to attach to every report (`offline, using …`, cache failures).
    pub warnings: Vec<String>,
}

/// The HF config cache path, inside the attune home dir.
pub fn cache_path() -> PathBuf {
    // The attune home dir; a working-directory `.attune/` only if that fails.
    attune_fetch::home_dir()
        .unwrap_or_else(|_| Path::new(CACHE_DIR).to_path_buf())
        .join(CACHE_FILE)
}

/// True when `input` looks like a Hugging Face repository id (`org/name`).
///
/// The GGUF-file check runs first in the CLI, so an existing `.gguf` path is
/// never mistaken for an id. Absolute paths, `./…`, `../…`, backslashes and
/// ids with more than one slash are rejected: short catalog names stay a
/// catalog-only lookup and are never guessed into an organization.
pub fn is_hf_id(input: &str) -> bool {
    hf_id(input).is_some()
}

/// Fetch `config.json` for `hf_id` from Hugging Face.
///
/// One bounded HTTPS request with [`FETCH_TIMEOUT_SECS`].
pub fn fetch_config(hf_id: &str) -> Result<String, EstimateError> {
    fetch_text(&config_url(hf_id), Duration::from_secs(FETCH_TIMEOUT_SECS))
}

/// Parse a `config.json` body into the facts the roofline needs.
///
/// The parameter count is derived from the standard transformer architecture:
/// per layer the Q/K/V/O projections, the three SwiGLU MLP matrices and the
/// two norms, plus the token embedding (and the LM head when embeddings are
/// not tied). This is an estimate — it intentionally ignores biases that only
/// some architectures have — and lands within ~1% of the published card for
/// the tested Llama/Qwen families.
///
/// A sparse mixture of experts replaces the dense MLP with
/// `num_experts × moe_intermediate_size` and adds the router gate plus any
/// shared experts. `params` keeps that full footprint (all experts must be
/// resident in RAM/VRAM); `active_params` counts what one token actually
/// reads. A config without expert fields is computed exactly as before.
///
/// `num_key_value_heads` is optional (MHA falls back to
/// `num_attention_heads`). `head_dim` is preferred when the config publishes
/// it (Qwen3 does; `hidden_size / num_attention_heads` would be wrong there).
pub fn parse_config_json(text: &str) -> Result<FetchedConfig, EstimateError> {
    let value: serde_json::Value = serde_json::from_str(text)
        .map_err(|err| EstimateError::InvalidConfig(format!("config.json is not valid: {err}")))?;
    // Multimodal configs (Inkling-2, Qwen-VL, …) keep the language tower's
    // hyper-parameters under `text_config`; the vision/audio towers are not
    // part of a text decode estimate.
    let language = value
        .get("text_config")
        .filter(|config| config.is_object())
        .unwrap_or(&value);
    let raw: RawConfig = serde_json::from_value(language.clone())
        .map_err(|err| EstimateError::InvalidConfig(format!("config.json is not valid: {err}")))?;

    if raw.hidden_size == 0 {
        return Err(EstimateError::InvalidConfig(
            "hidden_size must be positive".to_string(),
        ));
    }
    if raw.num_hidden_layers == 0 {
        return Err(EstimateError::InvalidConfig(
            "num_hidden_layers must be positive".to_string(),
        ));
    }
    if raw.num_attention_heads == 0 {
        return Err(EstimateError::InvalidConfig(
            "num_attention_heads must be positive".to_string(),
        ));
    }

    let n_kv_heads = raw.num_key_value_heads.unwrap_or(raw.num_attention_heads);
    if n_kv_heads == 0 {
        return Err(EstimateError::InvalidConfig(
            "num_key_value_heads must be positive".to_string(),
        ));
    }

    let head_dim = match raw.head_dim {
        Some(0) => {
            return Err(EstimateError::InvalidConfig(
                "head_dim must be positive".to_string(),
            ));
        }
        Some(head_dim) => head_dim,
        None => {
            if !raw.hidden_size.is_multiple_of(raw.num_attention_heads) {
                return Err(EstimateError::InvalidConfig(format!(
                    "hidden_size {} is not divisible by num_attention_heads {}",
                    raw.hidden_size, raw.num_attention_heads
                )));
            }
            raw.hidden_size / raw.num_attention_heads
        }
    };

    let intermediate_size = raw
        .intermediate_size
        .ok_or_else(|| EstimateError::InvalidConfig("missing intermediate_size".to_string()))?;
    let vocab_size = raw
        .vocab_size
        .ok_or_else(|| EstimateError::InvalidConfig("missing vocab_size".to_string()))?;

    let hidden = u128::from(raw.hidden_size);
    let layers = u128::from(raw.num_hidden_layers);
    let heads = u128::from(raw.num_attention_heads);
    let kv_heads = u128::from(n_kv_heads);
    let dim = u128::from(head_dim);
    let intermediate = u128::from(intermediate_size);
    let vocab = u128::from(vocab_size);

    let attention = hidden * heads * dim + 2 * hidden * kv_heads * dim + hidden * hidden;
    let dense_mlp = 3 * hidden * intermediate;
    let norm = 2 * hidden;
    let embeddings = vocab * hidden;

    // Sparse mixture of experts: every layer holds all routed experts (that is
    // the footprint), but a token only reads the top-k (that is the active
    // count). Dense layers keep their ordinary MLP.
    let moe = raw.moe_layers(intermediate_size);
    let (sparse_layers, expert_total, expert_active) = moe.map_or((0, 0, 0), |moe| {
        (moe.layers, moe.total_mlp(hidden), moe.active_mlp(hidden))
    });
    let dense_layers = layers - sparse_layers;

    let mut params = (attention + norm) * layers
        + dense_mlp * dense_layers
        + expert_total * sparse_layers
        + embeddings
        + hidden;
    if !raw.tie_word_embeddings.unwrap_or(false) {
        params += embeddings;
    }

    let params = u64::try_from(params).map_err(|_| {
        EstimateError::InvalidConfig("derived parameter count does not fit in u64".to_string())
    })?;

    // Only the unrouted experts are skipped; attention, norms, the router,
    // shared experts and embeddings are always read.
    let inactive = (expert_total - expert_active) * sparse_layers;
    let active_params = (params as u128)
        .checked_sub(inactive)
        .and_then(|active| u64::try_from(active).ok())
        .filter(|&active| active > 0 && active < params);

    let kv_layers = kv_layers_from_config(&raw);

    Ok(FetchedConfig {
        params,
        n_layer: raw.num_hidden_layers,
        n_kv_heads,
        head_dim,
        ctx_default: raw.max_position_embeddings.unwrap_or(0),
        kv_layers,
        active_params,
    })
}

/// Per-layer routing plan for a sparse mixture of experts.
#[derive(Debug, Clone, Copy)]
struct MoeLayers {
    /// Layers that route to experts; the rest keep the dense MLP.
    layers: u128,
    experts: u128,
    used: u128,
    /// One expert's feed-forward width.
    ff: u128,
    /// Shared experts' combined width (always active).
    shared_ff: u128,
}

impl MoeLayers {
    /// All routed experts plus the router gate and shared experts.
    fn total_mlp(self, hidden: u128) -> u128 {
        3 * hidden * (self.experts * self.ff + self.shared_ff) + hidden * self.experts
    }

    /// The routed subset a token sees, plus router gate and shared experts.
    fn active_mlp(self, hidden: u128) -> u128 {
        3 * hidden * (self.used * self.ff + self.shared_ff) + hidden * self.experts
    }
}

impl RawConfig {
    /// The routing plan when this config describes a sparse MoE stack.
    ///
    /// Returns `None` for dense configs and for a "MoE" that activates every
    /// expert: those are dense per token and must keep the exact dense maths.
    fn moe_layers(&self, intermediate_size: u32) -> Option<MoeLayers> {
        let experts = u128::from(self.num_experts?);
        let used = u128::from(self.num_experts_per_tok?);
        if experts <= 1 || used == 0 || used > experts {
            return None;
        }
        // Mixtral publishes no `moe_intermediate_size`: there the expert FFN
        // *is* `intermediate_size`.
        let ff = u128::from(
            self.moe_intermediate_size
                .filter(|&ff| ff > 0)
                .unwrap_or(intermediate_size),
        );
        if ff == 0 {
            return None;
        }
        let dense_layers = self
            .mlp_only_layers
            .as_deref()
            .map_or(0, |layers| layers.len());
        let total = usize::try_from(self.num_hidden_layers).ok()?;
        let sparse = total.checked_sub(dense_layers)?;
        if sparse == 0 {
            return None;
        }
        let shared_ff = match (
            self.shared_expert_intermediate_size,
            self.num_shared_experts,
        ) {
            (Some(shared), _) => u128::from(shared),
            (None, Some(shared)) => u128::from(shared) * ff,
            (None, None) => 0,
        };
        Some(MoeLayers {
            layers: sparse as u128,
            experts,
            used,
            ff,
            shared_ff,
        })
    }
}

/// Recover the hybrid layer mix from the shapes Hugging Face uses.
///
/// - `layer_types` (transformers-style): one label per layer. `full_attention`
///   and `sliding_attention` are counted directly; anything else (`conv`,
///   `linear_attention`, …) keeps no growing KV cache.
/// - `full_attn_idxs` (LFM2): indices of full-attention layers; every other
///   layer is a convolution block.
/// - `local_layer_ids` (Inkling-2): indices of sliding-window layers; every
///   other layer is full attention.
///
/// A list whose length contradicts `num_hidden_layers` is ignored rather than
/// mis-scaling the cache. `None` keeps the dense assumption. A `loop_config`
/// then marks the re-used core: each extra pass keeps its own KV cache, so it
/// multiplies KV bytes, never the stored weights.
fn kv_layers_from_config(raw: &RawConfig) -> Option<KvLayerMix> {
    let kinds = layer_kinds_from_config(raw);
    let mut mix = match kinds.as_ref() {
        Some(kinds) => KvLayerMix {
            full: u32::try_from(kinds.iter().filter(|k| **k == LayerKind::Full).count()).ok()?,
            sliding: u32::try_from(kinds.iter().filter(|k| **k == LayerKind::Sliding).count())
                .ok()?,
            conv: u32::try_from(kinds.iter().filter(|k| **k == LayerKind::Conv).count()).ok()?,
            loops: None,
        },
        // A loop config without a per-layer schedule still re-runs an all-full
        // core; keep the default "every layer is full" shape.
        None if raw.loop_config.is_some() => KvLayerMix {
            full: raw.num_hidden_layers,
            sliding: 0,
            conv: 0,
            loops: None,
        },
        None => return None,
    };

    if let Some(loops) = loop_from_config(raw, kinds.as_deref()) {
        mix.loops = Some(loops);
    }
    (!mix.is_dense()).then_some(mix)
}

/// Per-layer attention kinds from the first schedule the config publishes.
fn layer_kinds_from_config(raw: &RawConfig) -> Option<Vec<LayerKind>> {
    if let Some(types) = raw.layer_types.as_deref() {
        if types.is_empty() || types.len() != raw.num_hidden_layers as usize {
            return None;
        }
        return Some(
            types
                .iter()
                .map(|kind| {
                    let kind = kind.to_ascii_lowercase();
                    if kind.contains("full") {
                        LayerKind::Full
                    } else if kind.contains("sliding") {
                        LayerKind::Sliding
                    } else {
                        LayerKind::Conv
                    }
                })
                .collect(),
        );
    }

    if let Some(indices) = raw.full_attn_idxs.as_deref() {
        let full = indices.len();
        if full == 0 || full > raw.num_hidden_layers as usize {
            return None;
        }
        let mut kinds = vec![LayerKind::Conv; raw.num_hidden_layers as usize];
        for &index in indices {
            *kinds.get_mut(index as usize)? = LayerKind::Full;
        }
        return Some(kinds);
    }

    let indices = raw.local_layer_ids.as_deref()?;
    if indices.is_empty() || indices.len() > raw.num_hidden_layers as usize {
        return None;
    }
    let mut kinds = vec![LayerKind::Full; raw.num_hidden_layers as usize];
    for &index in indices {
        *kinds.get_mut(index as usize)? = LayerKind::Sliding;
    }
    Some(kinds)
}

/// Loop core from `loop_config`, validated against the stored layer count.
fn loop_from_config(raw: &RawConfig, kinds: Option<&[LayerKind]>) -> Option<KvLoop> {
    let config = raw.loop_config.as_ref()?;
    let start = config.core_start as usize;
    let end = config.core_end as usize;
    // A variable loop can stop early per token; the reservation is its
    // declared maximum, which is the safe direction for a fit check.
    let passes = config.num_passes;
    if passes < 2 || start >= end || end > raw.num_hidden_layers as usize {
        return None;
    }
    let mut core = (0u32, 0u32, 0u32);
    match kinds {
        Some(kinds) => {
            for kind in kinds.get(start..end)? {
                match kind {
                    LayerKind::Full => core.0 += 1,
                    LayerKind::Sliding => core.1 += 1,
                    LayerKind::Conv => core.2 += 1,
                }
            }
        }
        None => core.0 = u32::try_from(end - start).ok()?,
    }
    Some(KvLoop {
        passes,
        full: core.0,
        sliding: core.1,
        conv: core.2,
    })
}

/// Read the cache, returning `None` for a missing, unreadable or corrupt file.
///
/// A corrupt cache is never an error: it is equivalent to no cache, and the
/// caller simply refetches.
pub fn read_cache(path: &Path) -> Option<CachedConfig> {
    let text = fs::read_to_string(path).ok()?;
    // Tolerate a UTF-8 BOM written by Windows editors/tools; our own writer
    // never emits one, but a hand-edited cache should not be discarded.
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    serde_json::from_str(text).ok()
}

/// Write the cache, creating [`CACHE_DIR`] when needed.
pub fn write_cache(path: &Path, cached: &CachedConfig) -> Result<(), EstimateError> {
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent)
            .map_err(|err| EstimateError::Cache(format!("create {}: {err}", parent.display())))?;
    }
    let text = serde_json::to_string_pretty(cached)
        .map_err(|err| EstimateError::Cache(err.to_string()))?;
    fs::write(path, text)
        .map_err(|err| EstimateError::Cache(format!("write {}: {err}", path.display())))
}

/// True when a cache entry fetched at `fetched_at_unix` is younger than
/// [`CACHE_MAX_AGE_SECS`] at `now_unix`.
///
/// A timestamp in the future is treated as stale so a clock jump triggers a
/// refetch instead of pinning the entry forever.
pub fn cache_is_fresh(fetched_at_unix: u64, now_unix: u64) -> bool {
    now_unix >= fetched_at_unix && now_unix - fetched_at_unix < CACHE_MAX_AGE_SECS
}

/// Resolve an `org/model` id for `estimate`, using the cache and network.
///
/// The cache path is `.attune/catalog-cache.json` under the current working
/// directory. `refresh` skips a fresh cache and forces a refetch; a failed
/// refetch still serves the stale entry.
pub fn resolve_hf_model(input: &str, refresh: bool) -> Result<ResolvedHfModel, EstimateError> {
    resolve_hf_model_at(input, refresh, &cache_path(), unix_now(), fetch_config)
}

/// Cache/fetch/fallback policy with injectable clock, path and fetcher.
///
/// Split from [`resolve_hf_model`] so tests can run the exact production
/// policy against canned JSON without network access.
fn resolve_hf_model_at<F>(
    input: &str,
    refresh: bool,
    cache_path: &Path,
    now_unix: u64,
    fetch: F,
) -> Result<ResolvedHfModel, EstimateError>
where
    F: FnOnce(&str) -> Result<String, EstimateError>,
{
    let hf_id = hf_id(input).ok_or_else(|| {
        EstimateError::InvalidModelName(format!(
            "{input} is not a Hugging Face repository id (expected org/name)"
        ))
    })?;

    let cached = read_cache(cache_path).filter(|cached| cached.name.eq_ignore_ascii_case(hf_id));
    if !refresh
        && let Some(cached) = cached.as_ref()
        && cache_is_fresh(cached.fetched_at_unix, now_unix)
    {
        return Ok(resolved_from(
            &cached.name,
            &cached.entry,
            ConfigSource::Cache,
            vec![],
        ));
    }

    match fetch(hf_id) {
        Ok(text) => {
            let entry = parse_config_json(&text)?;
            let cached = CachedConfig {
                name: hf_id.to_string(),
                fetched_at_unix: now_unix,
                entry: entry.clone(),
            };
            let mut warnings = Vec::new();
            if let Err(err) = write_cache(cache_path, &cached) {
                warnings.push(format!("catalog cache not written: {err}"));
            }
            Ok(resolved_from(hf_id, &entry, ConfigSource::Fetch, warnings))
        }
        Err(fetch_err) => {
            if let Some(cached) = cached {
                let age_days = now_unix.saturating_sub(cached.fetched_at_unix) / SECS_PER_DAY;
                return Ok(resolved_from(
                    &cached.name,
                    &cached.entry,
                    ConfigSource::StaleCache,
                    vec![format!(
                        "offline, using cached config ({age_days} days old)"
                    )],
                ));
            }
            if let Some(entry) = catalog_for_hf_id(hf_id) {
                return Ok(ResolvedHfModel {
                    label: entry.name.to_string(),
                    params: entry.params,
                    arch: entry.arch,
                    ctx_default: Some(entry.ctx_default),
                    // The built-in registry only lists dense models.
                    active_params: None,
                    source: ConfigSource::EmbeddedCatalog,
                    warnings: vec!["offline, using embedded catalog".to_string()],
                });
            }
            let detail = match fetch_err {
                EstimateError::FetchConfig(detail) => detail,
                other => other.to_string(),
            };
            Err(EstimateError::FetchConfig(format!(
                "{detail}; no cache or embedded entry for {hf_id}, pass --params <SIZE> --arch <NAME>"
            )))
        }
    }
}

/// Build a resolved model from fetched/cached facts.
fn resolved_from(
    label: &str,
    config: &FetchedConfig,
    source: ConfigSource,
    warnings: Vec<String>,
) -> ResolvedHfModel {
    ResolvedHfModel {
        label: label.to_string(),
        params: config.params,
        arch: config.arch(),
        ctx_default: (config.ctx_default > 0).then_some(config.ctx_default),
        active_params: config.active_params,
        source,
        warnings,
    }
}

/// Match the repository segment of an id against a catalog name.
///
/// Only an exact (case-insensitive) name match is used; a suffix such as
/// `Qwen2.5-7B-Instruct` is not guessed down to `qwen2.5-7b`.
fn catalog_for_hf_id(hf_id: &str) -> Option<&'static ModelEntry> {
    let short = hf_id.rsplit('/').next()?;
    MODEL_CATALOG
        .iter()
        .find(|entry| entry.name.eq_ignore_ascii_case(short))
}

/// Split and validate an `org/name` repository id.
fn hf_id(input: &str) -> Option<&str> {
    let value = input.trim();
    if value.is_empty() || value.contains('\\') || value.starts_with('/') || value.contains("://") {
        return None;
    }

    let mut parts = value.split('/');
    let org = parts.next()?;
    let name = parts.next()?;
    if parts.next().is_some() || org.is_empty() || name.is_empty() {
        return None;
    }
    if is_hf_segment(org) && is_hf_segment(name) {
        Some(value)
    } else {
        None
    }
}

/// Allowed characters in a repository-owner/name segment, plus the `./..`
/// path escape guard.
fn is_hf_segment(segment: &str) -> bool {
    segment != "."
        && segment != ".."
        && segment
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

/// The `config.json` endpoint for a repository id.
fn config_url(hf_id: &str) -> String {
    format!("{HF_BASE_URL}/{hf_id}/resolve/main/config.json")
}

/// One bounded GET, translating every transport/status failure.
fn fetch_text(url: &str, timeout: Duration) -> Result<String, EstimateError> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(timeout))
        .build()
        .into();
    let mut response = agent
        .get(url)
        .call()
        .map_err(|err| EstimateError::FetchConfig(format!("{url}: {err}")))?;
    response
        .body_mut()
        .read_to_string()
        .map_err(|err| EstimateError::FetchConfig(format!("{url}: {err}")))
}

/// Current Unix time, falling back to 0 if the clock is before the epoch.
fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .unwrap_or(0)
}

/// The subset of `config.json` the roofline needs.
#[derive(Debug, serde::Deserialize)]
struct RawConfig {
    hidden_size: u32,
    num_hidden_layers: u32,
    num_attention_heads: u32,
    #[serde(default)]
    num_key_value_heads: Option<u32>,
    #[serde(default)]
    head_dim: Option<u32>,
    /// LFM2 calls the feed-forward width `block_ff_dim`; accept both names.
    #[serde(default, alias = "block_ff_dim")]
    intermediate_size: Option<u32>,
    #[serde(default)]
    vocab_size: Option<u32>,
    #[serde(default)]
    max_position_embeddings: Option<u32>,
    #[serde(default)]
    tie_word_embeddings: Option<bool>,
    /// Transformers hybrid stacks: one attention label per layer.
    #[serde(default)]
    layer_types: Option<Vec<String>>,
    /// LFM2 hybrid stacks: indices of the full-attention layers.
    #[serde(default)]
    full_attn_idxs: Option<Vec<u32>>,
    /// Routed experts per layer. `num_local_experts` is Mixtral's spelling and
    /// `n_routed_experts` is DeepSeek's.
    #[serde(default, alias = "num_local_experts", alias = "n_routed_experts")]
    num_experts: Option<u32>,
    /// Experts the router reads per token.
    #[serde(default)]
    num_experts_per_tok: Option<u32>,
    /// One routed expert's feed-forward width (Mixtral omits it and reuses
    /// `intermediate_size`).
    #[serde(default)]
    moe_intermediate_size: Option<u32>,
    /// DeepSeek-style always-on expert count, each `moe_intermediate_size` wide.
    #[serde(default)]
    num_shared_experts: Option<u32>,
    /// Qwen3-Next-style shared expert width, which wins over
    /// `num_shared_experts` when both are present.
    #[serde(default)]
    shared_expert_intermediate_size: Option<u32>,
    /// Layer indices that keep a dense MLP inside an otherwise sparse stack.
    #[serde(default)]
    mlp_only_layers: Option<Vec<u32>>,
    /// Inkling-2-style hybrid schedule: indices of the sliding-window layers
    /// (the complement are full-attention layers).
    #[serde(default)]
    local_layer_ids: Option<Vec<u32>>,
    /// Loop transformers (Inkling-2): the shared core and its pass count.
    #[serde(default)]
    loop_config: Option<LoopConfig>,
}

/// `text_config.loop_config` for Inkling-2-style loop transformers.
#[derive(Debug, serde::Deserialize)]
struct LoopConfig {
    /// First stored layer of the re-used core (inclusive).
    core_start: u32,
    /// One past the last stored layer of the re-used core.
    core_end: u32,
    /// Total applications of every core layer (2 or more).
    ///
    /// Inkling-2 also publishes `is_varloop`; a variable loop can stop early
    /// per token, and `num_passes` is still its declared maximum, which is the
    /// safe reservation for a fit check.
    num_passes: u32,
}

/// One stored layer's attention kind from a `config.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LayerKind {
    Full,
    Sliding,
    Conv,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Trimmed from HuggingFaceTB/SmolLM2-135M config.json (tied embeddings).
    const SMOLLM2_135M: &str = r#"{
        "architectures": ["LlamaForCausalLM"],
        "hidden_size": 576,
        "intermediate_size": 1536,
        "max_position_embeddings": 8192,
        "model_type": "llama",
        "num_attention_heads": 9,
        "num_hidden_layers": 30,
        "num_key_value_heads": 3,
        "tie_word_embeddings": true,
        "vocab_size": 49152
    }"#;

    /// Trimmed from Qwen/Qwen3-0.6B config.json: explicit head_dim (128)
    /// differs from hidden_size / num_attention_heads (64).
    const QWEN3_06B: &str = r#"{
        "head_dim": 128,
        "hidden_size": 1024,
        "intermediate_size": 3072,
        "max_position_embeddings": 40960,
        "model_type": "qwen3",
        "num_attention_heads": 16,
        "num_hidden_layers": 28,
        "num_key_value_heads": 8,
        "tie_word_embeddings": true,
        "vocab_size": 151936
    }"#;

    /// Trimmed from LiquidAI/LFM2-1.2B: the feed-forward width is published as
    /// `block_ff_dim` (there is no `intermediate_size`), and `full_attn_idxs`
    /// names the 6 full-attention layers of 16.
    const LFM2_12B: &str = r#"{
        "architectures": ["Lfm2ForCausalLM"],
        "block_ff_dim": 12288,
        "full_attn_idxs": [2, 5, 8, 10, 12, 14],
        "hidden_size": 2048,
        "max_position_embeddings": 128000,
        "model_type": "lfm2",
        "num_attention_heads": 32,
        "num_hidden_layers": 16,
        "num_key_value_heads": 8,
        "vocab_size": 65536
    }"#;

    #[test]
    fn parses_lfm2_block_ff_dim_and_full_attn_idxs() {
        let config = parse_config_json(LFM2_12B).expect("LFM2 config must parse");
        assert_eq!(config.n_layer, 16);
        assert_eq!(config.n_kv_heads, 8);
        assert_eq!(config.head_dim, 64);
        assert_eq!(config.ctx_default, 128_000);
        // 6 full-attention layers; the other 10 are convolution blocks.
        assert_eq!(
            config.kv_layers,
            Some(KvLayerMix {
                full: 6,
                sliding: 0,
                conv: 10,
                loops: None,
            })
        );
        let hybrid = crate::model::kv_bytes_per_token(&config.arch());
        let dense = 2.0 * 16.0 * 8.0 * 64.0 * 2.0;
        assert!(hybrid < dense * 0.45, "hybrid {hybrid} vs dense {dense}");
    }

    #[test]
    fn layer_types_yield_the_lfm3_6_5_13_split() {
        let mut kinds = vec!["full_attention"; 6];
        kinds.extend(["sliding_attention"; 5]);
        kinds.extend(["conv"; 13]);
        let text = format!(
            r#"{{
                "hidden_size": 2048,
                "intermediate_size": 8192,
                "layer_types": {},
                "max_position_embeddings": 131072,
                "num_attention_heads": 16,
                "num_hidden_layers": 24,
                "num_key_value_heads": 4,
                "vocab_size": 65536
            }}"#,
            serde_json::to_string(&kinds).expect("serialize layer types")
        );
        let config = parse_config_json(&text).expect("LFM3-style config");
        assert_eq!(
            config.kv_layers,
            Some(KvLayerMix {
                full: 6,
                sliding: 5,
                conv: 13,
                loops: None,
            })
        );

        let hybrid = crate::model::kv_bytes_per_token(&config.arch());
        let dense = 2.0 * 24.0 * 4.0 * 128.0 * 2.0;
        // 6 + 5 × 0.25 = 7.25 effective layers out of 24.
        assert!((hybrid - dense * 7.25 / 24.0).abs() < 1e-9);
        assert!(hybrid < dense * 0.35, "hybrid {hybrid} vs dense {dense}");
    }

    /// Trimmed from `thinkingmachines/Inkling-2-Mini` config.json (fetched
    /// 2026-11-29): the language tower lives under `text_config`, the hybrid
    /// schedule in `local_layer_ids` (missing indices are full attention) and
    /// the re-used core in `loop_config`.
    const INKLING2_MINI: &str = r#"{
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "model_type": "inkling2_loop",
        "text_config": {
            "hidden_size": 2304,
            "num_hidden_layers": 24,
            "vocab_size": 201024,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "sliding_window_size": 1024,
            "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
            "n_routed_experts": 128,
            "num_experts_per_tok": 8,
            "intermediate_size": 1152,
            "loop_config": {
                "core_start": 6,
                "core_end": 18,
                "num_passes": 3,
                "gate_rank": 64,
                "is_varloop": false
            }
        }
    }"#;

    #[test]
    fn inkling2_mini_config_sizes_the_loop_core() {
        let config = parse_config_json(INKLING2_MINI).expect("Inkling-2-Mini config");
        assert_eq!(config.n_layer, 24);
        assert_eq!(config.n_kv_heads, 8);
        assert_eq!(config.head_dim, 128);
        // `text_config` has no `max_position_embeddings`; the tokenizer's
        // `model_max_length` is not a KV-cache promise.
        assert_eq!(config.ctx_default, 0);

        let mix = config.kv_layers.expect("loop mix");
        // One full layer every 6 stored layers: 5, 11, 17 and 23.
        assert_eq!((mix.full, mix.sliding, mix.conv), (4, 20, 0));
        let loops = mix.loops.expect("loop core 6..18");
        assert_eq!((loops.passes, loops.full, loops.sliding), (3, 2, 10));
        // 24 stored layers, 12 of them three times = 48 KV applications.
        assert_eq!(mix.applications(), 48);

        let arch = config.arch();
        assert_eq!(
            crate::model::kv_bytes_per_token(&arch),
            2.0 * 18.0 * 8.0 * 128.0 * 2.0
        );
        // The stored (shared) weights stay a 24-layer footprint. The full
        // 128-expert MoE must still fit in RAM/VRAM: active < total.
        let active = config.active_params.expect("MoE active count");
        assert!(active < config.params, "{active} vs {}", config.params);
    }

    #[test]
    fn all_sliding_local_layer_ids_keep_the_hybrid_mix() {
        let text = r#"{
            "hidden_size": 512,
            "intermediate_size": 1024,
            "vocab_size": 32000,
            "num_attention_heads": 8,
            "num_hidden_layers": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "local_layer_ids": [0, 1, 2, 3]
        }"#;
        let config = parse_config_json(text).expect("all-sliding config");
        assert_eq!(
            config.kv_layers,
            Some(KvLayerMix {
                full: 0,
                sliding: 4,
                conv: 0,
                loops: None,
            })
        );
        assert_eq!(
            crate::model::kv_bytes_per_token(&config.arch()),
            2.0 * 1.0 * 2.0 * 64.0 * 2.0
        );
    }

    #[test]
    fn dense_configs_and_old_cache_entries_keep_the_uniform_kv_assumption() {
        let config = parse_config_json(SMOLLM2_135M).expect("dense config");
        assert_eq!(config.kv_layers, None);

        // Cache entries written before `kv_layers` existed must still load.
        let old = r#"{
            "name": "HuggingFaceTB/SmolLM2-135M",
            "fetched_at_unix": 1,
            "entry": {
                "params": 134515008,
                "n_layer": 30,
                "n_kv_heads": 3,
                "head_dim": 64,
                "ctx_default": 8192
            }
        }"#;
        let cached: CachedConfig = serde_json::from_str(old).expect("old cache entry");
        assert_eq!(cached.entry.kv_layers, None);
        assert_eq!(cached.entry.active_params, None);
    }

    #[test]
    fn hf_config_cache_lives_in_home() {
        const CHILD_HOME: &str = "ATTUNE_TEST_HF_CACHE_HOME";
        if let Some(expected) = std::env::var_os(CHILD_HOME).map(PathBuf::from) {
            assert_eq!(cache_path(), expected.join(CACHE_FILE));
            return;
        }
        let home = std::env::temp_dir().join(format!("attune-hfhome-{}", std::process::id()));
        let output = std::process::Command::new(std::env::current_exe().expect("test binary"))
            .args([
                "--exact",
                "model::fetch::tests::hf_config_cache_lives_in_home",
            ])
            .env(CHILD_HOME, &home)
            .env(attune_fetch::ENV_HOME, &home)
            .output()
            .expect("test the cache path in a child");
        let _ = std::fs::remove_dir_all(&home);
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    fn temp_cache(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("attune-fetch-{}-{tag}", std::process::id()));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir.join(CACHE_FILE)
    }

    fn cleanup(path: &Path) {
        if let Some(dir) = path.parent() {
            let _ = fs::remove_dir_all(dir);
        }
    }

    fn cached(name: &str, fetched_at_unix: u64) -> CachedConfig {
        CachedConfig {
            name: name.to_string(),
            fetched_at_unix,
            entry: parse_config_json(SMOLLM2_135M).expect("canned config"),
        }
    }

    #[test]
    fn parses_the_smollm2_config_shape() {
        let config = parse_config_json(SMOLLM2_135M).expect("SmolLM2 config");
        assert_eq!(config.n_layer, 30);
        assert_eq!(config.n_kv_heads, 3);
        assert_eq!(config.head_dim, 64);
        assert_eq!(config.ctx_default, 8_192);
        // 30 layers × (attention 884_736 + MLP 2_654_208 + norms 1_152)
        // + tied embedding 28_311_552 + final norm 576.
        assert_eq!(config.params, 134_515_008);
        assert_eq!(config.arch().name, "hf-config");
        assert_eq!(config.arch().n_layer, 30);
    }

    #[test]
    fn prefers_the_published_head_dim() {
        let config = parse_config_json(QWEN3_06B).expect("Qwen3 config");
        // hidden / heads = 64, but the config publishes 128.
        assert_eq!(config.head_dim, 128);
        assert_eq!(config.n_kv_heads, 8);
        assert_eq!(config.params, 566_682_624);
    }

    /// Trimmed from Qwen/Qwen3-30B-A3B config.json: 48 layers, 128 routed
    /// experts read 8 at a time, 768-wide expert FFN.
    const QWEN3_30B_A3B: &str = r#"{
        "architectures": ["Qwen3MoeForCausalLM"],
        "head_dim": 128,
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "max_position_embeddings": 40960,
        "mlp_only_layers": [],
        "model_type": "qwen3_moe",
        "moe_intermediate_size": 768,
        "num_attention_heads": 32,
        "num_experts": 128,
        "num_experts_per_tok": 8,
        "num_hidden_layers": 48,
        "num_key_value_heads": 4,
        "tie_word_embeddings": false,
        "vocab_size": 151936
    }"#;

    #[test]
    fn moe_config_splits_the_footprint_from_the_active_params() {
        let config = parse_config_json(QWEN3_30B_A3B).expect("Qwen3-30B-A3B config");
        // 48 layers × (attention 14_680_064 + norms 4_096 + 128 experts
        // 604_241_920) + untied 2 × embedding 311_164_928 + final norm.
        assert_eq!(config.params, 30_330_783_744);
        // Same stack with 8 experts per token instead of 128.
        assert_eq!(config.active_params, Some(3_151_693_824));
        // Dense models stay exactly as they were.
        assert_eq!(
            parse_config_json(SMOLLM2_135M)
                .expect("dense config")
                .active_params,
            None
        );
    }

    #[test]
    fn mixtral_local_experts_and_implicit_expert_width_are_understood() {
        // Mixtral publishes `num_local_experts`, no `moe_intermediate_size`
        // (the expert FFN is `intermediate_size`) and no shared experts.
        let text = r#"{
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_attention_heads": 32,
            "num_hidden_layers": 32,
            "num_key_value_heads": 8,
            "num_local_experts": 8,
            "num_experts_per_tok": 2,
            "vocab_size": 32000
        }"#;
        let config = parse_config_json(text).expect("Mixtral config");
        let active = config.active_params.expect("sparse MoE");
        assert!(active < config.params / 3, "{active} vs {}", config.params);
        // Attention, norms, embeddings and the router stay active: the
        // discount is exactly 6 of 8 experts per layer.
        let skipped = 6 * 32 * 3 * 4096 * 14336;
        assert_eq!(config.params - active, skipped);
    }

    #[test]
    fn a_moe_that_activates_every_expert_stays_dense() {
        let dense =
            QWEN3_30B_A3B.replace("\"num_experts_per_tok\": 8", "\"num_experts_per_tok\": 128");
        let config = parse_config_json(&dense).expect("config");
        assert_eq!(config.active_params, None);
    }

    #[test]
    fn kv_heads_fall_back_to_attention_heads() {
        let text = r#"{
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_attention_heads": 32,
            "num_hidden_layers": 32,
            "vocab_size": 128256
        }"#;
        let config = parse_config_json(text).expect("MHA config");
        assert_eq!(config.n_kv_heads, 32);
        assert_eq!(config.head_dim, 128);
    }

    #[test]
    fn non_tied_embeddings_add_the_lm_head() {
        let tied = parse_config_json(SMOLLM2_135M).expect("tied");
        let untied = parse_config_json(&SMOLLM2_135M.replace("true", "false")).expect("untied");
        // One extra vocab × hidden matrix: 49_152 × 576.
        assert_eq!(untied.params - tied.params, 28_311_552);
    }

    #[test]
    fn rejects_configs_with_unusable_shapes() {
        let cases = [
            "{}",
            r#"{"hidden_size":0,"num_hidden_layers":30,"num_attention_heads":9,"intermediate_size":1536,"vocab_size":49152}"#,
            r#"{"hidden_size":576,"num_hidden_layers":0,"num_attention_heads":9,"intermediate_size":1536,"vocab_size":49152}"#,
            r#"{"hidden_size":576,"num_hidden_layers":30,"num_attention_heads":0,"intermediate_size":1536,"vocab_size":49152}"#,
            r#"{"hidden_size":100,"num_hidden_layers":30,"num_attention_heads":3,"intermediate_size":1536,"vocab_size":49152}"#,
            r#"{"hidden_size":576,"num_hidden_layers":30,"num_attention_heads":9,"head_dim":0,"intermediate_size":1536,"vocab_size":49152}"#,
            r#"{"hidden_size":576,"num_hidden_layers":30,"num_attention_heads":9,"vocab_size":49152}"#,
            r#"{"hidden_size":576,"num_hidden_layers":30,"num_attention_heads":9,"intermediate_size":1536}"#,
        ];
        for text in cases {
            let err = parse_config_json(text).expect_err("config should be rejected");
            assert!(
                matches!(err, EstimateError::InvalidConfig(_)),
                "{text}: got {err:?}"
            );
        }
    }

    #[test]
    fn recognizes_repository_ids_but_not_paths_or_short_names() {
        for id in ["Qwen/Qwen3-0.6B", "HuggingFaceTB/SmolLM2-135M"] {
            assert!(is_hf_id(id), "{id} should be an id");
            assert_eq!(hf_id(id), Some(id));
        }
        for value in [
            "llama-3.1-8b",
            "org/",
            "/org/name",
            "./model",
            "../model",
            "org/model/extra",
            "org\\model",
            "https://huggingface.co/org/model",
            "  ",
        ] {
            assert!(!is_hf_id(value), "{value:?} should not be an id");
        }
        assert_eq!(hf_id("  Qwen/Qwen3-0.6B  "), Some("Qwen/Qwen3-0.6B"));
    }

    #[test]
    fn config_url_points_at_the_hugging_face_resolve_endpoint() {
        assert_eq!(
            config_url("Qwen/Qwen2.5-0.5B"),
            "https://huggingface.co/Qwen/Qwen2.5-0.5B/resolve/main/config.json"
        );
    }

    #[test]
    fn cache_round_trips_and_freshness_is_thirty_days() {
        let path = temp_cache("roundtrip");
        let entry = cached("Qwen/Qwen2.5-0.5B", 1_000);
        write_cache(&path, &entry).expect("write cache");
        assert_eq!(read_cache(&path), Some(entry));

        assert!(cache_is_fresh(1_000, 1_000));
        assert!(cache_is_fresh(1_000, 1_000 + CACHE_MAX_AGE_SECS - 1));
        assert!(!cache_is_fresh(1_000, 1_000 + CACHE_MAX_AGE_SECS));
        // A future timestamp must not pin the entry.
        assert!(!cache_is_fresh(2_000, 1_000));
        cleanup(&path);
    }

    #[test]
    fn corrupt_cache_is_treated_as_missing() {
        let path = temp_cache("corrupt");
        fs::write(&path, "{ not json").expect("write junk");
        assert_eq!(read_cache(&path), None);
        cleanup(&path);
    }

    #[test]
    fn cache_read_tolerates_a_utf8_bom() {
        let path = temp_cache("bom");
        let entry = cached("Qwen/Qwen2.5-0.5B", 42);
        let mut text = String::from("\u{feff}");
        text.push_str(&serde_json::to_string(&entry).expect("serialize cache"));
        fs::write(&path, text).expect("write BOM cache");
        assert_eq!(read_cache(&path), Some(entry));
        cleanup(&path);
    }

    #[test]
    fn fresh_cache_is_used_without_fetching() {
        let path = temp_cache("fresh");
        let now = 1_700_000_000;
        write_cache(&path, &cached("Qwen/Qwen2.5-0.5B", now - 60)).expect("seed cache");
        let fetch = |_: &str| -> Result<String, EstimateError> {
            panic!("a fresh cache must not touch the network")
        };

        let resolved =
            resolve_hf_model_at("Qwen/Qwen2.5-0.5B", false, &path, now, fetch).expect("cache hit");
        assert_eq!(resolved.source, ConfigSource::Cache);
        assert_eq!(resolved.params, 134_515_008);
        assert_eq!(resolved.ctx_default, Some(8_192));
        assert!(resolved.warnings.is_empty());
        cleanup(&path);
    }

    #[test]
    fn refresh_ignores_a_fresh_cache() {
        let path = temp_cache("refresh");
        let now = 1_700_000_000;
        write_cache(&path, &cached("Qwen/Qwen3-0.6B", now - 60)).expect("seed cache");
        let fetch = |id: &str| {
            assert_eq!(id, "Qwen/Qwen3-0.6B");
            Ok(QWEN3_06B.to_string())
        };

        let resolved = resolve_hf_model_at("Qwen/Qwen3-0.6B", true, &path, now, fetch)
            .expect("forced refetch");
        assert_eq!(resolved.source, ConfigSource::Fetch);
        assert_eq!(resolved.arch.head_dim, 128);
        // The cache was rewritten with the fresh timestamp/facts.
        let cached = read_cache(&path).expect("rewritten cache");
        assert_eq!(cached.fetched_at_unix, now);
        assert_eq!(cached.entry.head_dim, 128);
        cleanup(&path);
    }

    #[test]
    fn stale_cache_is_refetched() {
        let path = temp_cache("stale-refetch");
        let now = 1_700_000_000;
        write_cache(
            &path,
            &cached("Qwen/Qwen3-0.6B", now - CACHE_MAX_AGE_SECS - 1),
        )
        .expect("seed stale cache");
        let fetch = |_: &str| Ok(QWEN3_06B.to_string());

        let resolved = resolve_hf_model_at("Qwen/Qwen3-0.6B", false, &path, now, fetch)
            .expect("refetch stale cache");
        assert_eq!(resolved.source, ConfigSource::Fetch);
        assert_eq!(read_cache(&path).expect("cache").fetched_at_unix, now);
        cleanup(&path);
    }

    #[test]
    fn stale_cache_serves_offline_when_fetch_fails() {
        let path = temp_cache("stale-offline");
        let now = 1_700_000_000;
        write_cache(&path, &cached("Qwen/Qwen3-0.6B", now - 31 * SECS_PER_DAY))
            .expect("seed stale cache");
        let fetch = |_: &str| Err(EstimateError::FetchConfig("network down".to_string()));

        let resolved = resolve_hf_model_at("Qwen/Qwen3-0.6B", false, &path, now, fetch)
            .expect("offline fallback");
        assert_eq!(resolved.source, ConfigSource::StaleCache);
        assert_eq!(resolved.params, 134_515_008);
        assert_eq!(
            resolved.warnings,
            vec!["offline, using cached config (31 days old)".to_string()]
        );
        cleanup(&path);
    }

    #[test]
    fn embedded_catalog_is_the_last_resort() {
        let path = temp_cache("embedded");
        let fetch = |_: &str| Err(EstimateError::FetchConfig("network down".to_string()));

        let resolved = resolve_hf_model_at(
            "HuggingFaceTB/SmolLM2-135M",
            false,
            &path,
            1_700_000_000,
            fetch,
        )
        .expect("catalog fallback");
        assert_eq!(resolved.source, ConfigSource::EmbeddedCatalog);
        assert_eq!(resolved.label, "smollm2-135m");
        assert_eq!(resolved.params, 135_000_000);
        assert_eq!(resolved.arch.n_layer, 30);
        assert_eq!(resolved.ctx_default, Some(8_192));
        assert_eq!(
            resolved.warnings,
            vec!["offline, using embedded catalog".to_string()]
        );
        // The failed fetch must not create a cache file.
        assert!(!path.exists());
        cleanup(&path);
    }

    #[test]
    fn no_cache_and_no_catalog_match_is_a_clean_error() {
        let path = temp_cache("no-fallback");
        let fetch = |_: &str| Err(EstimateError::FetchConfig("network down".to_string()));

        let err = resolve_hf_model_at("Qwen/Unknown-Model", false, &path, 1_700_000_000, fetch)
            .expect_err("no fallback must fail");
        assert!(matches!(err, EstimateError::FetchConfig(_)), "got {err:?}");
        let message = err.to_string();
        assert!(message.contains("network down"), "message: {message}");
        assert!(message.contains("--params"), "message: {message}");
        // The low-level prefix must not be repeated by the wrapper.
        assert_eq!(message.matches("config fetch failed").count(), 1);
        cleanup(&path);
    }

    #[test]
    fn non_repository_input_is_rejected_before_fetching() {
        let path = temp_cache("not-an-id");
        let fetch = |_: &str| -> Result<String, EstimateError> {
            panic!("a short name must never be fetched")
        };
        let err = resolve_hf_model_at("smollm2-135m", false, &path, 1_700_000_000, fetch)
            .expect_err("short names are catalog-only");
        assert!(
            matches!(err, EstimateError::InvalidModelName(_)),
            "got {err:?}"
        );
        cleanup(&path);
    }

    #[test]
    fn connection_refusal_maps_to_a_fetch_error() {
        // Closed localhost port: no external network, no DNS, fast refusal.
        let err = fetch_text("http://127.0.0.1:9/config.json", Duration::from_millis(500))
            .expect_err("closed port must fail");
        assert!(matches!(err, EstimateError::FetchConfig(_)), "got {err:?}");
        assert!(err.to_string().contains("config fetch failed"));
    }
}
