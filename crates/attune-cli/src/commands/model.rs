//! Shared `--model` resolution for `attune estimate` and `attune tune`.
//!
//! Both commands accept the same sources, in this priority order:
//!
//! 1. an existing `.gguf` file, probed from its header;
//! 2. an `org/model` Hugging Face id, resolved from the 30-day cache or a
//!    fetch (with stale-cache / embedded-catalog fallbacks);
//! 3. a live catalog id (exact or unique prefix);
//! 4. the built-in estimate-only registry, so old names such as
//!    `llama-3.1-8b` and `smollm2-135m` keep working;
//! 5. manual `--params` plus an optional `--arch`.
//!
//! Only wiring lives here: probing, fetching, catalog access and the KV math
//! are in `attune-estimate`. `tune` passes the quant it will rank so a catalog
//! entry pins its file (size + download source); `estimate` passes `None` and
//! keeps the nominal bytes-per-param footprint, because it predicts formats
//! that may not be published as a file.

use std::fs;
use std::path::Path;

use anyhow::{anyhow, Result};
use attune_estimate::model::registry::{load_catalog, Catalog, CatalogModel, LoadedCatalog};
use attune_estimate::{
    is_gguf_file, is_hf_id, kv_bytes_per_token, parse_arch, parse_model, parse_params,
    probe_gguf_file, resolve_hf_model, Arch, ConfigSource, GgufProbe, Quant,
};
use attune_profile::ModelSource;

/// Upper bound on the live-catalog ids named in an unknown-model error. Enough
/// to make a typo obvious without flooding the terminal.
const SUGGESTION_LIMIT: usize = 8;

/// Notice attached when a probed GGUF has no usable attention head count, so
/// the KV-cache shape cannot be derived from the header.
pub const GGUF_KV_EXCLUDED_WARNING: &str = "KV excluded, GGUF has no usable attention head count";

/// Notice attached when manual `--params` has no `--arch`, so the decode
/// prediction omits the KV-cache read.
pub const KV_EXCLUDED_WARNING: &str = "KV excluded, unknown arch (pass --arch)";

/// Where the resolved model facts came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelProvenance {
    /// Facts read from a `.gguf` header.
    Gguf,
    /// Facts fetched from Hugging Face (fresh fetch or disk cache).
    Fetched,
    /// Facts from a catalog (live or the built-in registry).
    Catalog,
    /// Facts from `--params` / `--arch`.
    Manual,
}

/// Model inputs resolved from GGUF, fetch/cache, catalog or manual flags.
///
/// One resolver feeds both commands, so the KV shape, context, weights and
/// warnings cannot drift between `estimate` and `tune`.
#[derive(Debug)]
pub struct ModelResolution {
    /// Report label: catalog id, GGUF path or the literal `--params` text.
    pub label: String,
    /// Human-readable source label for the pretty `Model:` line
    /// (`provider/name`, an `org/model` id, a path or the `--params` text).
    pub display: String,
    /// Parameter count used for the weight footprint.
    pub params: u64,
    /// Active (routed-expert) parameter count for a sparse MoE model; `None`
    /// for dense models. Decode traffic and prefill use it, RAM/VRAM fit keeps
    /// `params`.
    pub active_params: Option<u64>,
    /// Resolved KV-cache shape, when the source had one.
    pub arch: Option<Arch>,
    /// KV-cache traffic per generated token; 0 when `arch` is unknown.
    pub kv_per_token: f64,
    /// Context window documented by the source (catalog entry, fetched
    /// `config.json` or GGUF `context_length`). An explicit `--ctx` always
    /// wins over this.
    pub ctx_default: Option<u32>,
    /// Which source supplied the facts.
    pub provenance: ModelProvenance,
    /// Probe result when `--model` was a `.gguf` file path.
    pub gguf: Option<GgufProbe>,
    /// Real weight footprint when the source pins a file (GGUF or a catalog
    /// file). `None` keeps the nominal bytes-per-param table.
    pub weight_bytes: Option<u64>,
    /// Every non-fatal notice from resolution (fetch fallbacks, catalog/file
    /// disagreement, omitted KV).
    pub warnings: Vec<String>,
    /// `model.path` for a saved profile when it differs from `label` (a
    /// catalog model's portable `~/.attune/models/...` path).
    pub model_path: Option<String>,
    /// Download source for a catalog model (profile v2).
    pub source: Option<ModelSource>,
}

impl ModelResolution {
    /// Parameter count decode traffic and prefill use: the routed-expert count
    /// for a sparse MoE, the total otherwise.
    pub fn compute_params(&self) -> u64 {
        attune_estimate::working_params(self.params, self.active_params)
    }
}

/// Explicit KV-shape fields from `--layers`, `--kv-heads`, `--head-dim`.
///
/// They fill a missing geometry (manual `--params`, or a GGUF/config whose
/// source did not carry the keys) and override any field they name. Used
/// independently of `--arch`, which is a named preset.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ArchOverrides {
    pub n_layer: Option<u32>,
    pub n_kv_heads: Option<u32>,
    pub head_dim: Option<u32>,
}

impl ArchOverrides {
    fn any(self) -> bool {
        self.n_layer.is_some() || self.n_kv_heads.is_some() || self.head_dim.is_some()
    }
}

/// Merge explicit geometry into `base` (a preset or probed shape).
///
/// A partial set on its own (`--layers` without `--kv-heads`) cannot size a
/// KV cache, so it fails with all three flag names; on top of a known base it
/// may override one field at a time.
fn apply_arch_overrides(base: Option<Arch>, overrides: ArchOverrides) -> Result<Option<Arch>> {
    if !overrides.any() {
        return Ok(base);
    }
    let bad_zero = [
        ("--layers", overrides.n_layer),
        ("--kv-heads", overrides.n_kv_heads),
        ("--head-dim", overrides.head_dim),
    ]
    .into_iter()
    .find_map(|(name, value)| value.filter(|&value| value == 0).map(|_| name));
    if let Some(name) = bad_zero {
        return Err(anyhow!("{name} must be > 0"));
    }
    match base {
        Some(base) => Ok(Some(Arch {
            name: base.name,
            n_layer: overrides.n_layer.unwrap_or(base.n_layer),
            n_kv_heads: overrides.n_kv_heads.unwrap_or(base.n_kv_heads),
            head_dim: overrides.head_dim.unwrap_or(base.head_dim),
            kv_layers: base.kv_layers,
        })),
        None => match (overrides.n_layer, overrides.n_kv_heads, overrides.head_dim) {
            (Some(n_layer), Some(n_kv_heads), Some(head_dim)) => Ok(Some(Arch {
                name: "manual",
                n_layer,
                n_kv_heads,
                head_dim,
                kv_layers: None,
            })),
            _ => Err(anyhow!(
                "the source has no KV shape; pass --layers, --kv-heads and --head-dim together"
            )),
        },
    }
}

/// The path when `--model` is an existing GGUF file (`.gguf` extension or
/// `GGUF` magic), which is probed instead of being looked up as a catalog name.
pub fn as_gguf_path(value: &str) -> Option<&Path> {
    let path = Path::new(value.trim());
    is_gguf_file(path).then_some(path)
}
/// Resolve model facts from GGUF, fetch/cache, catalog or manual flags.
///
/// The catalog is loaded only when the input reaches the catalog branch, so a
/// `.gguf` path or an `org/model` id never pays for a catalog fetch.
pub fn resolve_model(
    model: Option<&str>,
    params: Option<&str>,
    arch: Option<&str>,
    overrides: ArchOverrides,
    refresh_catalog: bool,
    quant: Option<Quant>,
) -> Result<ModelResolution> {
    let Some(name) = model else {
        return resolve_manual(params, arch, overrides);
    };
    if let Some(path) = as_gguf_path(name) {
        return resolve_gguf(name, path, overrides);
    }
    if is_hf_id(name) {
        return resolve_hf(name, overrides, refresh_catalog);
    }
    let loaded = load_catalog(refresh_catalog);
    resolve_catalog_name(&loaded, name, overrides, quant)
}

/// Resolve a catalog short name against an already loaded catalog.
///
/// Split from [`resolve_model`] so tests can inject `parse_catalog(SNAPSHOT)`
/// (and its warnings) without touching the network.
pub fn resolve_catalog_name(
    loaded: &LoadedCatalog,
    name: &str,
    overrides: ArchOverrides,
    quant: Option<Quant>,
) -> Result<ModelResolution> {
    match loaded.catalog.find(name) {
        Ok(model) => {
            let mut resolution = resolve_catalog_model(model, overrides, quant)?;
            resolution.warnings.extend(loaded.warnings.iter().cloned());
            Ok(resolution)
        }
        Err(catalog_err) => {
            // The built-in registry is the fallback for estimate-only names
            // (`llama-3.1-8b`, `gemma-2-9b`, ...) that the live catalog drops.
            if let Ok(entry) = parse_model(name) {
                let arch = apply_arch_overrides(Some(entry.arch), overrides)?;
                return Ok(ModelResolution {
                    label: entry.name.to_string(),
                    display: format!("{}/{}", entry.provider, entry.name),
                    params: entry.params,
                    // The built-in registry only lists dense models today.
                    active_params: None,
                    arch,
                    kv_per_token: arch.map_or(0.0, |arch| kv_bytes_per_token(&arch)),
                    ctx_default: Some(entry.ctx_default),
                    provenance: ModelProvenance::Catalog,
                    gguf: None,
                    weight_bytes: None,
                    warnings: loaded.warnings.clone(),
                    model_path: None,
                    source: None,
                });
            }
            Err(anyhow!(
                "{catalog_err}; {}",
                unknown_model_hint(&loaded.catalog, name)
            ))
        }
    }
}

/// Facts and download source for one catalog model at `quant`.
///
/// The file does not need to exist: the catalog pins its exact size and shape.
/// `quant: None` (estimate) skips the file lookup so every format can still be
/// predicted; `Some` (tune) fails when the catalog ships no such file.
pub fn resolve_catalog_model(
    model: &CatalogModel,
    overrides: ArchOverrides,
    quant: Option<Quant>,
) -> Result<ModelResolution> {
    let arch = apply_arch_overrides(Some(model.arch.to_arch()), overrides)?;
    let mut warnings = Vec::new();
    let active_params = model.active_params.or_else(|| {
        let fallback =
            arch.and_then(|arch| attune_estimate::moe_active_params_for_arch(&arch, model.params));
        if fallback.is_some() {
            warnings.push(
                "catalog entry lacks active_params; using the matching architecture preset \
                 for MoE decode"
                    .to_string(),
            );
        }
        fallback
    });
    let mut resolution = ModelResolution {
        label: model.id.clone(),
        display: format!("{}/{}", model.publisher, model.display),
        params: model.params,
        active_params,
        arch,
        kv_per_token: arch.map_or(0.0, |arch| kv_bytes_per_token(&arch)),
        ctx_default: Some(model.ctx_default),
        provenance: ModelProvenance::Catalog,
        gguf: None,
        weight_bytes: None,
        warnings,
        model_path: None,
        source: None,
    };
    let Some(quant) = quant else {
        return Ok(resolution);
    };
    let file = model.file_for(quant).ok_or_else(|| {
        let have: Vec<&str> = model.files.iter().map(|file| file.quant.as_str()).collect();
        anyhow!(
            "{} has no {} file in the catalog; available: {}",
            model.id,
            quant.as_str(),
            have.join(", ")
        )
    })?;
    let source = ModelSource {
        repo: file.repo.clone(),
        file: file.file.clone(),
        revision: file.revision.clone(),
        sha256: file.sha256.clone(),
        size: file.size,
    };
    resolution.weight_bytes = Some(file.size);
    resolution.model_path = Some(source.home_path());
    resolution.source = Some(source);
    Ok(resolution)
}

/// The actionable tail of an unknown-model error: up to [`SUGGESTION_LIMIT`]
/// live-catalog ids that look like the input, plus the `org/model` and
/// `--params` escapes.
fn unknown_model_hint(catalog: &Catalog, name: &str) -> String {
    let suggestions = catalog.suggest_ids(name, SUGGESTION_LIMIT);
    let close = if suggestions.is_empty() {
        "no close ids in the catalog".to_string()
    } else {
        format!("close ids: {}", suggestions.join(", "))
    };
    format!(
        "{close}; publishers outside the catalog allow-list work through their explicit \
         `org/model` Hugging Face id (any repo), or use --params <SIZE> --arch <NAME>"
    )
}

/// Probe an existing `.gguf` file: facts plus its real on-disk size.
fn resolve_gguf(name: &str, path: &Path, overrides: ArchOverrides) -> Result<ModelResolution> {
    let shown = attune_profile::display_path(path);
    let probe = probe_gguf_file(path).map_err(|err| anyhow!("failed to probe {shown}: {err}"))?;
    let params = probe.params().ok_or_else(|| {
        anyhow!(
            "{shown} has no general.parameter_count and no catalog match; use --params <SIZE> --arch <NAME> instead of --model"
        )
    })?;
    let weight_bytes = fs::metadata(path)
        .map_err(|err| anyhow!("failed to stat {shown}: {err}"))?
        .len();
    let arch = apply_arch_overrides(probe.arch, overrides)?;
    let active_params = probe.active_params().or_else(|| {
        arch.and_then(|arch| attune_estimate::moe_active_params_for_arch(&arch, params))
    });
    let mut warnings = Vec::new();
    if let Some(warning) = probe.warning.clone() {
        warnings.push(warning);
    }
    if arch.is_none() {
        warnings.push(GGUF_KV_EXCLUDED_WARNING.to_string());
    }
    Ok(ModelResolution {
        label: name.to_string(),
        display: shown,
        params,
        active_params,
        arch,
        kv_per_token: arch.map_or(0.0, |arch| kv_bytes_per_token(&arch)),
        ctx_default: probe.facts.context_length,
        provenance: ModelProvenance::Gguf,
        gguf: Some(probe),
        weight_bytes: Some(weight_bytes),
        warnings,
        model_path: None,
        source: None,
    })
}

/// Resolve an `org/model` id through the Hugging Face config cache.
fn resolve_hf(
    name: &str,
    overrides: ArchOverrides,
    refresh_catalog: bool,
) -> Result<ModelResolution> {
    let resolved = resolve_hf_model(name, refresh_catalog).map_err(|err| anyhow!("{err}"))?;
    let provenance = match resolved.source {
        // The offline fallback returns embedded catalog facts even though it
        // was reached through the fetch path.
        ConfigSource::EmbeddedCatalog => ModelProvenance::Catalog,
        ConfigSource::Cache | ConfigSource::Fetch | ConfigSource::StaleCache => {
            ModelProvenance::Fetched
        }
    };
    let arch = apply_arch_overrides(Some(resolved.arch), overrides)?;
    let active_params = resolved.active_params.or_else(|| {
        arch.and_then(|arch| attune_estimate::moe_active_params_for_arch(&arch, resolved.params))
    });
    Ok(ModelResolution {
        label: resolved.label.clone(),
        display: resolved.label,
        params: resolved.params,
        active_params,
        arch,
        kv_per_token: arch.map_or(0.0, |arch| kv_bytes_per_token(&arch)),
        ctx_default: resolved.ctx_default,
        provenance,
        gguf: None,
        weight_bytes: None,
        warnings: resolved.warnings,
        model_path: None,
        source: None,
    })
}

/// Manual `--params` (+ optional `--arch`): no catalog, no file.
fn resolve_manual(
    params: Option<&str>,
    arch: Option<&str>,
    overrides: ArchOverrides,
) -> Result<ModelResolution> {
    let params = params.ok_or_else(|| anyhow!("pass --model <NAME_OR_PATH> or --params <SIZE>"))?;
    let arch = match arch {
        Some(name) => Some(*parse_arch(name)?),
        None => None,
    };
    let arch = apply_arch_overrides(arch, overrides)?;
    Ok(ModelResolution {
        label: params.trim().to_string(),
        display: params.trim().to_string(),
        params: parse_params(params)?,
        // `--params` is the total; there is no flag for a routed subset yet.
        active_params: None,
        arch,
        kv_per_token: arch.map_or(0.0, |arch| kv_bytes_per_token(&arch)),
        ctx_default: None,
        provenance: ModelProvenance::Manual,
        gguf: None,
        weight_bytes: None,
        warnings: if arch.is_none() {
            vec![KV_EXCLUDED_WARNING.to_string()]
        } else {
            Vec::new()
        },
        model_path: None,
        source: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use attune_estimate::model::registry::{parse_catalog, CatalogOrigin, SNAPSHOT};

    fn loaded_snapshot() -> LoadedCatalog {
        LoadedCatalog {
            catalog: parse_catalog(SNAPSHOT).expect("snapshot parses"),
            origin: CatalogOrigin::Snapshot,
            date: String::new(),
            warnings: Vec::new(),
        }
    }

    #[test]
    fn live_catalog_id_resolves_with_its_documented_context() {
        let loaded = loaded_snapshot();
        let resolved = resolve_catalog_name(
            &loaded,
            "qwen3-4b-instruct-2507",
            ArchOverrides::default(),
            None,
        )
        .expect("catalog id");

        assert_eq!(resolved.label, "qwen3-4b-instruct-2507");
        assert_eq!(resolved.params, 4_022_468_096);
        assert_eq!(resolved.arch.map(|arch| arch.name), Some("catalog"));
        assert_eq!(resolved.ctx_default, Some(262_144));
        assert_eq!(resolved.provenance, ModelProvenance::Catalog);
        // estimate does not pin a file, so the nominal footprint stays.
        assert_eq!(resolved.weight_bytes, None);
        assert!(resolved.warnings.is_empty());
    }

    #[test]
    fn live_catalog_moe_entry_carries_its_active_params() {
        let loaded = loaded_snapshot();
        let resolved = resolve_catalog_name(
            &loaded,
            "qwen3-30b-a3b",
            ArchOverrides::default(),
            Some(Quant::Q4_K_M),
        )
        .expect("MoE catalog id");
        assert_eq!(resolved.params, 30_532_122_624);
        assert_eq!(resolved.active_params, Some(3_353_032_704));
        assert_eq!(resolved.weight_bytes, Some(18_556_685_824));
        // KV is dense: 48 layers × 4 KV heads × 128 × 2 (K+V) × 2 B.
        assert_eq!(resolved.kv_per_token, 98_304.0);
    }

    #[test]
    fn old_catalog_moe_entry_falls_back_to_the_preset_active_count() {
        let loaded = loaded_snapshot();
        let mut model = loaded.catalog.find("qwen3-30b-a3b").expect("id").clone();
        model.active_params = None;
        let resolved =
            resolve_catalog_model(&model, ArchOverrides::default(), None).expect("fallback");
        assert_eq!(resolved.active_params, Some(3_353_032_704));
        assert!(
            resolved
                .warnings
                .iter()
                .any(|warning| warning.contains("active_params")),
            "{:?}",
            resolved.warnings
        );
    }

    #[test]
    fn explicit_geometry_fills_a_manual_model_and_overrides_a_preset() {
        let resolved = resolve_model(
            None,
            Some("7B"),
            None,
            ArchOverrides {
                n_layer: Some(32),
                n_kv_heads: Some(8),
                head_dim: Some(128),
            },
            false,
            None,
        )
        .expect("manual shape");
        assert_eq!(resolved.arch.expect("arch").n_layer, 32);
        assert_eq!(resolved.kv_per_token, 131_072.0);

        let partial = resolve_model(
            None,
            Some("7B"),
            None,
            ArchOverrides {
                n_layer: Some(32),
                n_kv_heads: None,
                head_dim: None,
            },
            false,
            None,
        )
        .expect_err("a partial manual shape cannot size KV");
        assert!(partial.to_string().contains("--kv-heads"), "{partial}");

        let overridden = resolve_model(
            None,
            Some("8.03B"),
            Some("llama-3.1-8b"),
            ArchOverrides {
                n_layer: Some(16),
                n_kv_heads: None,
                head_dim: None,
            },
            false,
            None,
        )
        .expect("preset with a layer override");
        let arch = overridden.arch.expect("arch");
        assert_eq!((arch.n_layer, arch.n_kv_heads, arch.head_dim), (16, 8, 128));
        // 2 × 16 × 8 × 128 × 2 B.
        assert_eq!(overridden.kv_per_token, 65_536.0);
    }

    #[test]
    fn live_catalog_prefix_matches_like_tune() {
        let loaded = loaded_snapshot();
        let resolved =
            resolve_catalog_name(&loaded, "QWEN3-4B-INSTRUCT", ArchOverrides::default(), None)
                .expect("prefix");
        assert_eq!(resolved.label, "qwen3-4b-instruct-2507");
    }

    #[test]
    fn old_registry_name_still_resolves_when_the_live_catalog_lacks_it() {
        let loaded = loaded_snapshot();
        assert!(
            loaded.catalog.find("llama-3.1-8b").is_err(),
            "fixture moved"
        );

        let resolved =
            resolve_catalog_name(&loaded, "Llama-3.1-8B", ArchOverrides::default(), None)
                .expect("built-in name");
        assert_eq!(resolved.label, "llama-3.1-8b");
        assert_eq!(resolved.display, "meta/llama-3.1-8b");
        assert_eq!(resolved.params, 8_030_000_000);
        assert_eq!(resolved.ctx_default, Some(131_072));
        assert_eq!(resolved.provenance, ModelProvenance::Catalog);
    }

    #[test]
    fn unknown_name_lists_close_live_ids_and_the_hf_escape() {
        let loaded = loaded_snapshot();
        let message = resolve_catalog_name(&loaded, "4b-instruct", ArchOverrides::default(), None)
            .expect_err("unknown name must list close ids")
            .to_string();

        assert!(
            message.contains("qwen3-4b-instruct-2507"),
            "message: {message}"
        );
        assert!(message.contains("Hugging Face id"), "message: {message}");
        assert!(message.contains("`org/model`"), "message: {message}");
        assert!(message.contains("--params"), "message: {message}");
    }

    #[test]
    fn unknown_name_without_a_close_id_still_suggests_an_hf_id() {
        let loaded = loaded_snapshot();
        let message = resolve_catalog_name(&loaded, "not-a-model", ArchOverrides::default(), None)
            .expect_err("unknown model must fail")
            .to_string();
        assert!(message.contains("not-a-model"), "message: {message}");
        assert!(message.contains("no close ids"), "message: {message}");
        assert!(message.contains("`org/model`"), "message: {message}");
        assert!(message.contains("allow-list"), "message: {message}");
    }

    #[test]
    fn catalog_file_is_pinned_only_when_a_quant_is_requested() {
        let loaded = loaded_snapshot();
        let model = loaded
            .catalog
            .find("qwen3-4b-instruct-2507")
            .expect("id")
            .clone();

        let no_quant =
            resolve_catalog_model(&model, ArchOverrides::default(), None).expect("facts only");
        assert_eq!(no_quant.weight_bytes, None);
        assert!(no_quant.source.is_none());

        let file = model.file_for(Quant::Q4_K_M).expect("q4_k_m file");
        let pinned = resolve_catalog_model(&model, ArchOverrides::default(), Some(Quant::Q4_K_M))
            .expect("pinned file");
        assert_eq!(pinned.weight_bytes, Some(file.size));
        assert_eq!(
            pinned.model_path.as_deref(),
            Some(format!("~/.attune/models/{}/{}", file.repo, file.file).as_str())
        );
        assert_eq!(pinned.source.expect("source").sha256, file.sha256);

        let err = resolve_catalog_model(&model, ArchOverrides::default(), Some(Quant::Fp16))
            .expect_err("missing fp16 file")
            .to_string();
        assert!(err.contains("q4_k_m"), "{err}");
    }
}
