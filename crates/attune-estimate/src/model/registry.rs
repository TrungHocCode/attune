//! The downloadable model catalog (`attune-catalog/1`, M6).
//!
//! Unlike the compiled-in [`super::MODEL_CATALOG`] (estimate-only names), every
//! entry here pins real files: repo, revision, size and SHA-256, read from the
//! Hugging Face API and the GGUF header by the daily generator.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::{Arch, EstimateError, KvLayerMix, Quant};

/// The only schema this build understands.
pub const SCHEMA: &str = "attune-catalog/1";

/// Repo owners the catalog generator is allowed to pull files from. Kept in
/// sync with `catalog/publishers.json` (pinned by a test).
pub const TRUSTED_PUBLISHERS: &[&str] = &[
    "Qwen",
    "microsoft",
    "mistralai",
    "HuggingFaceTB",
    "ibm-granite",
    "ggml-org",
    "bartowski",
    "unsloth",
    "thinkingmachines",
];

/// Only llama.cpp builds from the official release feed may be installed.
const LLAMA_ASSET_PREFIX: &str = "https://github.com/ggml-org/llama.cpp/releases/download/";

/// The whole catalog document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Catalog {
    pub schema: String,
    pub generated_at: String,
    pub llama_cpp: LlamaPin,
    pub models: Vec<CatalogModel>,
}

/// The llama.cpp release attune is tested with, per platform.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlamaPin {
    pub tag: String,
    pub assets: Vec<LlamaAsset>,
}

/// One downloadable llama.cpp build.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlamaAsset {
    /// `std::env::consts::OS` value (`windows`, `linux`).
    pub os: String,
    /// `std::env::consts::ARCH` value (`x86_64`).
    pub arch: String,
    /// Build flavour: `cpu`, `vulkan` or `cuda12`. Several assets share one
    /// variant when a build ships as a base archive plus a companion (CUDA).
    pub variant: String,
    pub url: String,
    pub size: u64,
    pub sha256: String,
    /// Minimum NVIDIA driver, when this build needs one (`cuda12`). Absent in
    /// pre-M7 catalogs and for CPU/Vulkan builds.
    #[serde(default)]
    pub min_driver: Option<String>,
}

impl LlamaPin {
    /// Every asset matching `os`/`arch`/`variant`, in catalog order. A CUDA
    /// build returns both its base and companion archives.
    pub fn assets_for(&self, os: &str, arch: &str, variant: &str) -> Vec<&LlamaAsset> {
        self.assets
            .iter()
            .filter(|a| a.os == os && a.arch == arch && a.variant == variant)
            .collect()
    }
}

/// One model (merged across publisher repos).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CatalogModel {
    pub id: String,
    pub display: String,
    pub publisher: String,
    pub license: String,
    /// Original publisher's base repo creation date (`YYYY-MM-DD`), if known.
    #[serde(default)]
    pub released: Option<String>,
    #[serde(default)]
    pub gated: bool,
    pub params: u64,
    /// Active (routed-expert) parameter count for a sparse mixture-of-experts
    /// model: what one decode step reads. `None` for dense models — and for
    /// catalog entries generated before this field existed, which then fall
    /// back to the total `params` (the pre-MoE behaviour).
    ///
    /// RAM and VRAM still have to hold **all** experts, so `params` remains
    /// the footprint; only decode traffic and prefill FLOPs use this.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_params: Option<u64>,
    pub arch: CatalogArch,
    pub ctx_default: u32,
    pub files: Vec<CatalogFile>,
}

/// KV-cache shape from the GGUF header. Separate from [`Arch`] because that
/// type names a compiled-in preset (`&'static str`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogArch {
    pub n_layer: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    /// Hybrid/loop layer mix read from the same header. Absent in catalogs
    /// generated before this field existed, which then keep the dense
    /// "every stored layer is full attention" assumption.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_layers: Option<KvLayerMix>,
}

impl CatalogArch {
    /// The estimator's KV shape for this model.
    pub fn to_arch(self) -> Arch {
        Arch {
            name: "catalog",
            n_layer: self.n_layer,
            n_kv_heads: self.n_kv_heads,
            head_dim: self.head_dim,
            kv_layers: self.kv_layers,
        }
    }
}

/// One pinned GGUF file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogFile {
    pub quant: Quant,
    pub repo: String,
    pub file: String,
    /// Repo commit the file is pinned to.
    pub revision: String,
    pub size: u64,
    pub sha256: String,
}

impl CatalogFile {
    /// Download URL pinned to the revision.
    pub fn url(&self) -> String {
        format!(
            "https://huggingface.co/{}/resolve/{}/{}",
            self.repo, self.revision, self.file
        )
    }
}

impl CatalogModel {
    /// The file for `quant`, if this model ships one.
    pub fn file_for(&self, quant: Quant) -> Option<&CatalogFile> {
        self.files.iter().find(|file| file.quant == quant)
    }

    /// Parameter count a decode step actually reads: the routed-expert count
    /// for a sparse MoE entry, else the total.
    pub fn working_params(&self) -> u64 {
        super::working_params(self.params, self.active_params)
    }

    /// True when this entry describes a sparse mixture of experts.
    pub fn is_moe(&self) -> bool {
        self.working_params() < self.params
    }
}

impl Catalog {
    /// Up to `limit` ids that look like `query`, closest first.
    ///
    /// Matching is case-insensitive: an exact id wins, then ids that start
    /// with the query, then ids that contain it. Ties are broken by id length
    /// (shorter is closer) and then alphabetically, so the list is stable.
    /// Meant for unknown-model errors: the caller names what the catalog does
    /// have instead of dumping all of it.
    pub fn suggest_ids(&self, query: &str, limit: usize) -> Vec<&str> {
        let query = query.trim().to_ascii_lowercase();
        if query.is_empty() || limit == 0 {
            return Vec::new();
        }
        let mut matches: Vec<(u8, &str)> = self
            .models
            .iter()
            .filter_map(|model| {
                let id = model.id.as_str();
                let lower = id.to_ascii_lowercase();
                let rank = if lower == query {
                    0
                } else if lower.starts_with(&query) {
                    1
                } else if lower.contains(&query) {
                    2
                } else {
                    return None;
                };
                Some((rank, id))
            })
            .collect();
        matches.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then(a.1.len().cmp(&b.1.len()))
                .then(a.1.cmp(b.1))
        });
        matches.into_iter().take(limit).map(|(_, id)| id).collect()
    }

    /// Exact id (case-insensitive), else a unique id prefix.
    pub fn find(&self, query: &str) -> Result<&CatalogModel, EstimateError> {
        let query = query.trim().to_ascii_lowercase();
        if let Some(model) = self
            .models
            .iter()
            .find(|m| m.id.eq_ignore_ascii_case(&query))
        {
            return Ok(model);
        }
        let matches: Vec<&CatalogModel> = self
            .models
            .iter()
            .filter(|m| m.id.to_ascii_lowercase().starts_with(&query))
            .collect();
        match matches.as_slice() {
            [one] => Ok(one),
            [] => Err(EstimateError::InvalidModelName(format!(
                "`{query}` is not in the model catalog"
            ))),
            many => Err(EstimateError::InvalidModelName(format!(
                "`{query}` matches several catalog models: {}",
                many.iter()
                    .map(|m| m.id.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ))),
        }
    }
}

/// Parse and validate a catalog document.
pub fn parse_catalog(text: &str) -> Result<Catalog, EstimateError> {
    let catalog: Catalog =
        serde_json::from_str(text).map_err(|err| EstimateError::InvalidCatalog(err.to_string()))?;
    let bad = |msg: String| Err(EstimateError::InvalidCatalog(msg));
    if catalog.schema != SCHEMA {
        return bad(format!(
            "schema `{}` is not supported (this attune reads {SCHEMA})",
            catalog.schema
        ));
    }
    let mut ids = HashSet::new();
    for model in &catalog.models {
        if !ids.insert(model.id.to_ascii_lowercase()) {
            return bad(format!("duplicate model id `{}`", model.id));
        }
        if model.files.is_empty() {
            return bad(format!("model `{}` has no files", model.id));
        }
        if let Some(active) = model.active_params {
            if active == 0 || active > model.params {
                return bad(format!(
                    "model `{}` has active_params {active} outside 1..={}",
                    model.id, model.params
                ));
            }
        }
        for file in &model.files {
            if !is_sha256(&file.sha256) {
                return bad(format!("`{}` has an invalid sha256", file.file));
            }
            let owner = file.repo.split('/').next().unwrap_or("");
            if !TRUSTED_PUBLISHERS.contains(&owner) {
                return bad(format!(
                    "`{}` comes from untrusted owner `{owner}`",
                    file.file
                ));
            }
        }
    }
    for asset in &catalog.llama_cpp.assets {
        if !asset.url.starts_with(LLAMA_ASSET_PREFIX) {
            return bad(format!(
                "llama.cpp asset `{}` is not from the official release feed",
                asset.url
            ));
        }
        if !is_sha256(&asset.sha256) {
            return bad(format!(
                "llama.cpp asset `{}` has an invalid sha256",
                asset.url
            ));
        }
    }
    Ok(catalog)
}

/// Where the daily GitHub Action publishes the catalog.
pub const CATALOG_URL: &str =
    "https://raw.githubusercontent.com/TrungHocCode/attune/catalog/catalog.json";
/// Cached catalog inside the attune home dir.
pub const CACHE_FILE: &str = "catalog.json";
/// When the cached catalog was fetched (`{"fetched_at": <unix secs>}`).
pub const CACHE_META_FILE: &str = "catalog.meta.json";
/// A cached catalog younger than this is used without a network call.
pub const FRESH_SECS: u64 = 24 * 60 * 60;
const FETCH_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);
/// Plain fallback notice: the built-in snapshot is in use.
pub const BUILT_IN_FALLBACK: &str = "Using the built-in model list (online catalog unavailable)";
/// Plain fallback notice: a stale cache is in use.
pub const CACHED_FALLBACK: &str = "Using the cached model list (online catalog unavailable)";

/// Built-in catalog: the floor when there is no network and no usable cache.
pub const SNAPSHOT: &str = include_str!("../../../../catalog/snapshot.json");

/// The llama.cpp release the built-in catalog pins (`b12845`).
///
/// Parses the embedded snapshot so the tag cannot drift from the shipped
/// catalog; `None` only if that snapshot is corrupt (a broken build).
pub fn pinned_llama_tag() -> Option<String> {
    parse_catalog(SNAPSHOT)
        .ok()
        .map(|catalog| catalog.llama_cpp.tag)
}

/// Which source a loaded catalog came from (shown to the user).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CatalogOrigin {
    FreshCache,
    Fetched,
    StaleCache,
    Snapshot,
}

impl CatalogOrigin {
    /// Short human label for report footers.
    pub fn label(self) -> &'static str {
        match self {
            Self::FreshCache => "cached",
            Self::Fetched => "updated",
            Self::StaleCache => "cached, offline",
            Self::Snapshot => "built-in, offline",
        }
    }

    /// Footer label plus the catalog generation date (`cached 2026-11-27`),
    /// so a cached list is never mistaken for a fresh one. The date is
    /// omitted only when the catalog did not carry one.
    pub fn label_with_date(self, date: &str) -> String {
        if date.is_empty() {
            self.label().to_string()
        } else {
            format!("{} {date}", self.label())
        }
    }
}

/// A catalog plus where it came from.
#[derive(Debug, Clone)]
pub struct LoadedCatalog {
    pub catalog: Catalog,
    pub origin: CatalogOrigin,
    /// `generated_at` date (`YYYY-MM-DD`).
    pub date: String,
    pub warnings: Vec<String>,
}

/// Load the catalog: fresh cache → network → stale cache → built-in snapshot.
/// Never fails; the snapshot is always there.
pub fn load_catalog(refresh: bool) -> LoadedCatalog {
    let fetch = || {
        attune_fetch::fetch_text(
            CATALOG_URL,
            &attune_fetch::HostPolicy::production(),
            FETCH_TIMEOUT,
        )
        .map_err(|err| err.to_string())
    };
    match attune_fetch::home_dir() {
        Ok(home) => load_catalog_at(&home, refresh, unix_now(), &fetch),
        Err(_) => {
            let mut loaded = snapshot();
            loaded.warnings.push(BUILT_IN_FALLBACK.to_string());
            loaded
        }
    }
}

/// [`load_catalog`] with an explicit home dir, clock and fetcher (tests).
pub fn load_catalog_at(
    home: &std::path::Path,
    refresh: bool,
    now_unix: u64,
    fetch: &dyn Fn() -> Result<String, String>,
) -> LoadedCatalog {
    let cache_path = home.join(CACHE_FILE);
    let mut warnings = Vec::new();
    let cached = match std::fs::read_to_string(&cache_path) {
        Ok(text) => match parse_catalog(&text) {
            Ok(catalog) => Some(catalog),
            Err(err) => {
                warnings.push(format!("ignoring {}: {err}", cache_path.display()));
                None
            }
        },
        Err(_) => None,
    };
    let fetched_at = std::fs::read_to_string(home.join(CACHE_META_FILE))
        .ok()
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .and_then(|meta| meta.get("fetched_at")?.as_u64());

    if let (Some(catalog), Some(at), false) = (&cached, fetched_at, refresh) {
        if now_unix.saturating_sub(at) < FRESH_SECS {
            return loaded(catalog.clone(), CatalogOrigin::FreshCache, warnings);
        }
    }
    // The network error is intentionally dropped: the plain fallback notice
    // below tells a newcomer what happened without a URL/HTTP dump.
    if let Ok((catalog, text)) = fetch().and_then(|text| {
        parse_catalog(&text)
            .map(|c| (c, text))
            .map_err(|e| e.to_string())
    }) {
        let meta = format!(r#"{{"fetched_at": {now_unix}}}"#);
        if let Err(err) = std::fs::write(&cache_path, text)
            .and_then(|()| std::fs::write(home.join(CACHE_META_FILE), meta))
        {
            warnings.push(format!("could not cache the catalog: {err}"));
        }
        return loaded(catalog, CatalogOrigin::Fetched, warnings);
    }
    match cached {
        Some(catalog) => {
            warnings.push(CACHED_FALLBACK.to_string());
            loaded(catalog, CatalogOrigin::StaleCache, warnings)
        }
        None => {
            let mut loaded = snapshot();
            loaded.warnings.splice(0..0, warnings);
            loaded.warnings.push(BUILT_IN_FALLBACK.to_string());
            loaded
        }
    }
}

fn snapshot() -> LoadedCatalog {
    match parse_catalog(SNAPSHOT) {
        Ok(catalog) => loaded(catalog, CatalogOrigin::Snapshot, Vec::new()),
        // A broken snapshot is a build bug; the unit test pins it.
        Err(err) => LoadedCatalog {
            catalog: Catalog {
                schema: SCHEMA.to_string(),
                generated_at: String::new(),
                llama_cpp: LlamaPin {
                    tag: String::new(),
                    assets: Vec::new(),
                },
                models: Vec::new(),
            },
            origin: CatalogOrigin::Snapshot,
            date: String::new(),
            warnings: vec![format!("built-in catalog is invalid: {err}")],
        },
    }
}

fn loaded(catalog: Catalog, origin: CatalogOrigin, warnings: Vec<String>) -> LoadedCatalog {
    let date = catalog.generated_at.chars().take(10).collect();
    LoadedCatalog {
        catalog,
        origin,
        date,
        warnings,
    }
}

fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs())
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|b| b.is_ascii_hexdigit())
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHA_A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const SHA_B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

    fn model(id: &str, sha: &str) -> String {
        format!(
            r#"{{
              "id": "{id}", "display": "Qwen3 4B Instruct 2507", "publisher": "Qwen",
              "license": "apache-2.0", "released": "2025-07-30", "gated": false,
              "params": 4022468096,
              "arch": {{ "n_layer": 36, "n_kv_heads": 8, "head_dim": 128 }},
              "ctx_default": 262144,
              "files": [
                {{ "quant": "q4_k_m", "repo": "Qwen/Qwen3-4B-Instruct-2507-GGUF",
                  "file": "Qwen3-4B-Instruct-2507-Q4_K_M.gguf", "revision": "0123abcd",
                  "size": 2497280480, "sha256": "{sha}" }}
              ]
            }}"#
        )
    }

    fn catalog(schema: &str, models: &[String]) -> String {
        format!(
            r#"{{
              "schema": "{schema}", "generated_at": "2026-11-26T03:00:00Z",
              "llama_cpp": {{ "tag": "b12845", "assets": [
                {{ "os": "windows", "arch": "x86_64", "variant": "cpu",
                  "url": "https://github.com/ggml-org/llama.cpp/releases/download/b12845/llama-b12845-bin-win-cpu-x64.zip",
                  "size": 12345678, "sha256": "{SHA_B}" }} ] }},
              "models": [{}]
            }}"#,
            models.join(",")
        )
    }

    #[test]
    fn parses_the_spec_example() {
        let text = catalog(SCHEMA, &[model("qwen3-4b-instruct-2507", SHA_A)]);
        let parsed = parse_catalog(&text).expect("parse");
        assert_eq!(parsed.llama_cpp.tag, "b12845");
        let file = &parsed.models[0].files[0];
        assert_eq!(file.quant, Quant::Q4_K_M);
        assert_eq!(
            file.url(),
            "https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507-GGUF/resolve/0123abcd/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
        );
        assert_eq!(parsed.models[0].arch.to_arch().n_layer, 36);
        assert!(parsed.models[0].file_for(Quant::Q4_K_M).is_some());
        assert!(parsed.models[0].file_for(Quant::Q8_0).is_none());
    }

    #[test]
    fn assets_for_returns_every_asset_of_a_variant() {
        let text = format!(
            r#"{{ "schema": "{SCHEMA}", "generated_at": "2026-11-27T03:00:00Z",
              "llama_cpp": {{ "tag": "b12845", "assets": [
                {{ "os": "windows", "arch": "x86_64", "variant": "cpu",
                  "url": "{prefix}b12845/llama-b12845-bin-win-cpu-x64.zip",
                  "size": 1, "sha256": "{SHA_A}" }},
                {{ "os": "windows", "arch": "x86_64", "variant": "cuda12",
                  "url": "{prefix}b12845/llama-b12845-bin-win-cuda-12.4-x64.zip",
                  "size": 2, "sha256": "{SHA_A}", "min_driver": "551.61" }},
                {{ "os": "windows", "arch": "x86_64", "variant": "cuda12",
                  "url": "{prefix}b12845/cudart-llama-bin-win-cuda-12.4-x64.zip",
                  "size": 3, "sha256": "{SHA_A}", "min_driver": "551.61" }}
              ] }},
              "models": [] }}"#,
            prefix = LLAMA_ASSET_PREFIX,
        );
        let pin = parse_catalog(&text).expect("parse").llama_cpp;
        assert_eq!(pin.assets_for("windows", "x86_64", "cuda12").len(), 2);
        assert_eq!(pin.assets_for("windows", "x86_64", "cpu").len(), 1);
        assert!(pin.assets_for("windows", "x86_64", "cuda11").is_empty());
        assert!(pin.assets_for("linux", "x86_64", "cpu").is_empty());
        assert_eq!(
            pin.assets_for("windows", "x86_64", "cuda12")[0]
                .min_driver
                .as_deref(),
            Some("551.61")
        );
    }

    #[test]
    fn catalog_arch_carries_hybrid_and_loop_mixes() {
        // Old catalogs omit `kv_layers`; they must keep the dense assumption.
        let old = catalog(SCHEMA, &[model("a", SHA_A)]);
        let parsed = parse_catalog(&old).expect("old catalog parses");
        assert_eq!(parsed.models[0].arch.kv_layers, None);

        let text = r#"{ "schema": "attune-catalog/1", "generated_at": "2026-11-29T03:00:00Z",
          "llama_cpp": { "tag": "b12845", "assets": [] },
          "models": [{
            "id": "inkling-2-mini", "display": "Inkling 2 Mini",
            "publisher": "thinkingmachines", "license": "apache-2.0",
            "gated": false, "params": 26070390272,
            "arch": {
              "n_layer": 24, "n_kv_heads": 8, "head_dim": 128,
              "kv_layers": {
                "full": 4, "sliding": 20, "conv": 0,
                "loops": { "passes": 3, "full": 2, "sliding": 10, "conv": 0 }
              }
            },
            "ctx_default": 4096,
            "files": [{ "quant": "q4_k_m", "repo": "unsloth/Inkling-2-Mini-GGUF",
              "file": "Inkling-2-Mini-UD-Q4_K_M.gguf", "revision": "0123abcd",
              "size": 16610544608, "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" }]
          }] }"#;
        let parsed = parse_catalog(text).expect("loop catalog parses");
        let arch = parsed.models[0].arch.to_arch();
        assert_eq!(arch.n_layer, 24);
        assert_eq!(arch.kv_layers.map(KvLayerMix::applications), Some(48));
        assert_eq!(
            crate::model::kv_bytes_per_token(&arch),
            2.0 * 18.0 * 8.0 * 128.0 * 2.0
        );
    }

    #[test]
    fn rejects_unknown_schema() {
        let text = catalog("attune-catalog/2", &[model("a", SHA_A)]);
        assert!(parse_catalog(&text).is_err());
    }

    #[test]
    fn rejects_duplicate_ids_and_bad_sha() {
        let dup = catalog(SCHEMA, &[model("a", SHA_A), model("a", SHA_A)]);
        assert!(parse_catalog(&dup).is_err());
        let bad = catalog(SCHEMA, &[model("a", "not-a-sha")]);
        assert!(parse_catalog(&bad).is_err());
        // Moves the file list under an ignored key, leaving `files: []`.
        let empty_files = catalog(SCHEMA, &[model("a", SHA_A)])
            .replace(r#""files": ["#, r#""files": [], "unused": ["#);
        assert!(parse_catalog(&empty_files).is_err(), "{empty_files}");
    }

    #[test]
    fn rejects_untrusted_repo_owner() {
        let text = catalog(SCHEMA, &[model("a", SHA_A)]).replace(
            "Qwen/Qwen3-4B-Instruct-2507-GGUF",
            "evilcorp/Qwen3-4B-Instruct-2507-GGUF",
        );
        let err = parse_catalog(&text).expect_err("untrusted owner must be rejected");
        assert!(err.to_string().contains("evilcorp"), "{err}");
    }

    #[test]
    fn rejects_foreign_llama_asset_url() {
        let text = catalog(SCHEMA, &[model("a", SHA_A)]).replace(
            "https://github.com/ggml-org/llama.cpp/releases/download/",
            "https://evil.example/llama.cpp/",
        );
        let err = parse_catalog(&text).expect_err("foreign asset must be rejected");
        assert!(err.to_string().contains("official release feed"), "{err}");
    }

    #[test]
    fn trusted_list_covers_the_generator_publishers() {
        let json: serde_json::Value =
            serde_json::from_str(include_str!("../../../../catalog/publishers.json"))
                .expect("publishers.json parses");
        let publishers = json["publishers"]
            .as_array()
            .expect("publishers is an array");
        assert!(!publishers.is_empty());
        for publisher in publishers {
            let name = publisher.as_str().expect("publisher is a string");
            assert!(
                TRUSTED_PUBLISHERS.contains(&name),
                "TRUSTED_PUBLISHERS is missing `{name}`"
            );
        }
    }

    fn temp_home(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("attune-cat-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        dir
    }

    const NOW: u64 = 1_800_000_000;
    const HOUR: u64 = 3600;

    fn seed_cache(home: &std::path::Path, text: &str, fetched_at: u64) {
        std::fs::write(home.join(CACHE_FILE), text).expect("cache");
        std::fs::write(
            home.join(CACHE_META_FILE),
            format!(r#"{{"fetched_at": {fetched_at}}}"#),
        )
        .expect("meta");
    }

    fn remote() -> String {
        catalog(SCHEMA, &[model("remote-model", SHA_A)])
    }

    #[test]
    fn snapshot_parses_and_has_every_tier() {
        let snapshot = parse_catalog(SNAPSHOT).expect("snapshot parses");
        let tiers = [
            (0, 2_000_000_000),
            (2_000_000_000, 5_000_000_000),
            (5_000_000_000, 10_000_000_000),
            (10_000_000_000, u64::MAX),
        ];
        for (lo, hi) in tiers {
            assert!(
                snapshot
                    .models
                    .iter()
                    .any(|m| m.params >= lo && m.params < hi),
                "no model in tier {lo}..{hi}"
            );
        }
        assert!(snapshot.models.iter().all(|m| !m.gated));
    }

    #[test]
    fn snapshot_moe_entries_carry_their_active_params() {
        let snapshot = parse_catalog(SNAPSHOT).expect("snapshot parses");
        for id in [
            "qwen3-30b-a3b",
            "qwen3-30b-a3b-instruct-2507",
            "qwen3-coder-30b-a3b-instruct",
        ] {
            let model = snapshot.find(id).expect("MoE entry");
            assert!(model.is_moe(), "{id} must be sparse");
            // 30.53B total − 120 unrouted experts × 48 layers × 3 × 2048 × 768.
            assert_eq!(model.active_params, Some(3_353_032_704), "{id}");
            assert_eq!(model.working_params(), 3_353_032_704);
        }
        let dense = snapshot.find("qwen3-8b").expect("dense entry");
        assert!(!dense.is_moe());
        assert_eq!(dense.working_params(), dense.params);
    }

    #[test]
    fn rejects_an_active_count_above_the_total() {
        let text = catalog(SCHEMA, &[model("a", SHA_A)]).replace(
            r#""params": 4022468096,"#,
            r#""params": 4022468096, "active_params": 9999999999,"#,
        );
        let err = parse_catalog(&text).expect_err("nonsense active count");
        assert!(err.to_string().contains("active_params"), "{err}");
    }

    #[test]
    fn fresh_cache_is_used_without_fetching() {
        let home = temp_home("fresh");
        seed_cache(&home, &remote(), NOW - HOUR);
        let loaded = load_catalog_at(&home, false, NOW, &|| panic!("must not fetch"));
        assert_eq!(loaded.origin, CatalogOrigin::FreshCache);
        assert_eq!(loaded.catalog.models[0].id, "remote-model");
    }

    #[test]
    fn stale_cache_triggers_fetch_and_rewrites_cache() {
        let home = temp_home("stale");
        seed_cache(
            &home,
            &catalog(SCHEMA, &[model("old", SHA_A)]),
            NOW - 30 * HOUR,
        );
        let loaded = load_catalog_at(&home, false, NOW, &|| Ok(remote()));
        assert_eq!(loaded.origin, CatalogOrigin::Fetched);
        let cached = std::fs::read_to_string(home.join(CACHE_FILE)).expect("cache");
        assert!(cached.contains("remote-model"));
        let again = load_catalog_at(&home, false, NOW + HOUR, &|| panic!("fresh now"));
        assert_eq!(again.origin, CatalogOrigin::FreshCache);
    }

    #[test]
    fn offline_falls_back_to_stale_cache_then_snapshot() {
        let home = temp_home("offline");
        seed_cache(&home, &remote(), NOW - 30 * HOUR);
        let loaded = load_catalog_at(&home, false, NOW, &|| Err("offline".to_string()));
        assert_eq!(loaded.origin, CatalogOrigin::StaleCache);
        assert!(
            loaded.warnings.iter().any(|w| w == CACHED_FALLBACK),
            "{:?}",
            loaded.warnings
        );

        let empty = temp_home("offline-empty");
        let loaded = load_catalog_at(&empty, false, NOW, &|| Err("offline".to_string()));
        assert_eq!(loaded.origin, CatalogOrigin::Snapshot);
        assert!(
            loaded.warnings.iter().any(|w| w == BUILT_IN_FALLBACK),
            "{:?}",
            loaded.warnings
        );
    }

    #[test]
    fn corrupt_or_newer_schema_cache_falls_back() {
        for (tag, text) in [
            ("corrupt", "{oops".to_string()),
            ("newer", catalog("attune-catalog/2", &[model("x", SHA_A)])),
        ] {
            let home = temp_home(tag);
            seed_cache(&home, &text, NOW - HOUR);
            let loaded = load_catalog_at(&home, false, NOW, &|| Err("offline".to_string()));
            assert_eq!(loaded.origin, CatalogOrigin::Snapshot, "{tag}");
            assert!(
                loaded.warnings.iter().any(|w| w.contains(CACHE_FILE)),
                "{tag}: {:?}",
                loaded.warnings
            );
        }
    }

    #[test]
    fn refresh_forces_fetch_even_when_fresh() {
        let home = temp_home("refresh");
        seed_cache(&home, &catalog(SCHEMA, &[model("old", SHA_A)]), NOW - HOUR);
        let loaded = load_catalog_at(&home, true, NOW, &|| Ok(remote()));
        assert_eq!(loaded.origin, CatalogOrigin::Fetched);
        assert_eq!(loaded.catalog.models[0].id, "remote-model");
    }

    #[test]
    fn find_exact_then_unique_prefix() {
        let one = parse_catalog(&catalog(SCHEMA, &[model("qwen3-4b-instruct-2507", SHA_A)]))
            .expect("parse");
        assert_eq!(
            one.find("qwen3-4b").expect("prefix").id,
            "qwen3-4b-instruct-2507"
        );
        assert_eq!(
            one.find("QWEN3-4B-Instruct-2507").expect("exact").id,
            "qwen3-4b-instruct-2507"
        );
        assert!(one.find("llama").is_err());

        let two = parse_catalog(&catalog(
            SCHEMA,
            &[
                model("qwen3-4b-instruct-2507", SHA_A),
                model("qwen3-4b-thinking-2507", SHA_A),
            ],
        ))
        .expect("parse");
        let err = two.find("qwen3-4b").expect_err("ambiguous").to_string();
        assert!(err.contains("qwen3-4b-instruct-2507"), "{err}");
        assert!(err.contains("qwen3-4b-thinking-2507"), "{err}");
    }

    #[test]
    fn suggest_ids_ranks_exact_prefix_then_substring() {
        let parsed = parse_catalog(&catalog(
            SCHEMA,
            &[
                model("qwen3-4b-instruct-2507", SHA_A),
                model("qwen3-4b-thinking-2507", SHA_A),
                model("qwen3-4b", SHA_A),
                model("qwen2.5-4b-instruct", SHA_A),
                model("llama-3.1-8b", SHA_A),
            ],
        ))
        .expect("parse");

        // Exact, then (shorter) prefix.
        assert_eq!(
            parsed.suggest_ids("QWEN3-4B", 3),
            vec![
                "qwen3-4b",
                "qwen3-4b-instruct-2507",
                "qwen3-4b-thinking-2507"
            ]
        );
        // Substring matches come last (shorter id first); the limit holds.
        assert_eq!(
            parsed.suggest_ids("4b", 2),
            vec!["qwen3-4b", "qwen2.5-4b-instruct"]
        );
        assert_eq!(
            parsed.suggest_ids("4b", 3),
            vec!["qwen3-4b", "qwen2.5-4b-instruct", "qwen3-4b-instruct-2507"]
        );
        // No substring, no suggestion — the caller says so.
        assert!(parsed.suggest_ids("not-a-model", 8).is_empty());
        assert!(parsed.suggest_ids("   ", 8).is_empty());
        assert!(parsed.suggest_ids("qwen", 0).is_empty());
    }
}
