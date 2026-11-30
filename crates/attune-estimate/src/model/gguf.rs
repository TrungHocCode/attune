//! GGUF header probing backing `estimate --model <path.gguf>`.
//!
//! Only the metadata key/value section from the first
//! [`MAX_HEADER_BYTES`] is read; tensor data and the weight payload are never
//! touched (no mmap, no full file read). The parser extracts the facts the
//! roofline needs:
//!
//! - `general.architecture` (required),
//! - `<arch>.block_count`,
//! - `<arch>.embedding_length`,
//! - `<arch>.context_length` (optional),
//! - `<arch>.attention.head_count_kv`, falling back to
//!   `<arch>.attention.head_count` when the KV variant is absent (the
//!   documented MHA fallback: without GQA every head is a KV head),
//! - `<arch>.expert_count` / `<arch>.expert_used_count` and
//!   `<arch>.expert_feed_forward_length` for mixture-of-experts stacks,
//! - `general.parameter_count` (optional; `0` when the writer did not store
//!   it — this module deliberately does not stat the file size).
//!
//! The internal parse also keeps `<arch>.attention.head_count` so
//! [`GgufProbe`] can derive the per-head dimension used by the existing KV
//! math: `head_dim = embedding_length / head_count`.
//!
//! Metadata is written in arbitrary order. Keys are therefore collected while
//! walking the header and resolved against the architecture once it is known.
//! Arrays are skipped without loading their contents: fixed-width elements by
//! their width, strings by their length prefix, and nested arrays recursively.
//! The walk normally stops at the 64 KiB cap inside one of the tokenizer
//! arrays; that is expected, so a truncated tail is tolerated as long as the
//! requested facts were already seen.

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use super::catalog::{ModelEntry, MODEL_CATALOG};
use super::{moe_active_params, Arch, KvLayerMix, KvLoop, MoeSpec};
use crate::EstimateError;

/// Hard cap on how many header bytes [`probe_gguf`] reads.
///
/// 64 KiB covers the metadata prefix used by llama.cpp and the common
/// converters before the (often multi-megabyte) tokenizer arrays.
pub const MAX_HEADER_BYTES: u64 = 64 * 1024;

/// Larger cap used only when `general.parameter_count` is absent: the
/// tensor-info table sits after the tokenizer arrays (several MiB for 128k+
/// vocabularies), so the 64 KiB prefix can never reach it.
pub const MAX_TENSOR_TABLE_BYTES: u64 = 32 * 1024 * 1024;

/// GGUF defines at most 4 dims per tensor; anything above this is corrupt.
const MAX_TENSOR_DIMS: u32 = 8;

/// Current GGUF magic.
const GGUF_MAGIC: &[u8; 4] = b"GGUF";

/// GGUF versions whose metadata layout this parser understands.
const SUPPORTED_VERSIONS: [u32; 2] = [2, 3];

// GGUF metadata value types (`gguf_meta_value_type`).
const TYPE_UINT8: u32 = 0;
const TYPE_INT8: u32 = 1;
const TYPE_UINT16: u32 = 2;
const TYPE_INT16: u32 = 3;
const TYPE_UINT32: u32 = 4;
const TYPE_INT32: u32 = 5;
const TYPE_FLOAT32: u32 = 6;
const TYPE_BOOL: u32 = 7;
const TYPE_STRING: u32 = 8;
const TYPE_ARRAY: u32 = 9;
const TYPE_UINT64: u32 = 10;
const TYPE_INT64: u32 = 11;
const TYPE_FLOAT64: u32 = 12;

/// Maximum nesting depth accepted for arrays of arrays.
const MAX_ARRAY_DEPTH: u32 = 16;

/// Largest per-layer metadata array kept. Real stacks have well under 512
/// layers; anything above this is not a layer list we can trust.
const MAX_LAYER_ARRAY: u64 = 4096;

/// Per-stored-layer attention kind recovered from a header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LayerKind {
    Full,
    Sliding,
    Conv,
}

/// Facts read from one GGUF header.
///
/// All numeric fields use `0` as the "writer did not store it" sentinel; the
/// exception is [`GgufFacts::architecture`], which must be present for the
/// arch-specific keys to mean anything.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufFacts {
    /// `general.architecture` (e.g. `llama`, `qwen2`).
    pub architecture: String,
    /// `<arch>.block_count`; 0 when absent.
    pub block_count: u32,
    /// `<arch>.embedding_length`; 0 when absent.
    pub embedding_length: u32,
    /// `<arch>.attention.head_count_kv`, falling back to
    /// `<arch>.attention.head_count`; 0 when both are absent.
    pub n_kv_heads: u32,
    /// `<arch>.context_length`; `None` when absent or too large for `u32`.
    pub context_length: Option<u32>,
    /// `general.parameter_count`; 0 when absent (the file is *not* stat'ed
    /// here, so a file without this key cannot supply a parameter count).
    pub param_estimate: u64,
    /// llama.cpp file type from `general.file_type`, when the writer stored it.
    pub file_type: Option<u32>,
    /// Hybrid layer mix derived from the header; `None` means dense/unknown.
    pub kv_layers: Option<KvLayerMix>,
    /// `<arch>.expert_count` (routed experts per layer); 0 when the header
    /// does not describe a mixture of experts.
    pub expert_count: u32,
    /// `<arch>.expert_used_count` (experts the router reads per token); 0
    /// when absent.
    pub expert_used_count: u32,
    /// `<arch>.expert_feed_forward_length` (one expert's FFN width); 0 when
    /// absent.
    pub expert_ff: u32,
}

impl GgufFacts {
    /// Routing shape when the header describes a mixture of experts.
    pub fn moe(&self) -> Option<MoeSpec> {
        (self.expert_count > 0 && self.expert_used_count > 0).then_some(MoeSpec {
            experts: self.expert_count,
            experts_used: self.expert_used_count,
        })
    }

    /// Active (routed-expert) parameter count, when the header carries every
    /// value [`moe_active_params`] needs. `None` keeps the total count.
    pub fn active_params(&self) -> Option<u64> {
        moe_active_params(
            self.param_estimate,
            self.moe()?,
            self.block_count,
            self.embedding_length,
            self.expert_ff,
        )
    }
}

/// A probed file plus the catalog cross-check and the KV shape it implies.
///
/// The user-facing entry point for file resolution: it carries the requested
/// facts alongside an optional catalog warning. A mismatch is a notice, never
/// an error — the file always wins.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufProbe {
    /// Facts read from the header.
    pub facts: GgufFacts,
    /// KV-cache shape derived from the header, when both `block_count`,
    /// `n_kv_heads` and a usable `head_dim` are available.
    pub arch: Option<Arch>,
    /// Catalog entry whose name appears in the file stem, if any.
    pub catalog: Option<&'static ModelEntry>,
    /// Catalog/file disagreement, e.g.
    /// `catalog says 32 layers, file has 36`.
    pub warning: Option<String>,
}

impl GgufProbe {
    /// Parameter count to feed the roofline: the file's
    /// `general.parameter_count` first, then a matching catalog entry.
    ///
    /// `None` means neither source had a value; the caller should surface a
    /// clean error or fall back to explicit `--params` rather than predicting
    /// with zero parameters.
    pub fn params(&self) -> Option<u64> {
        if self.facts.param_estimate > 0 {
            Some(self.facts.param_estimate)
        } else {
            self.catalog.map(|entry| entry.params)
        }
    }

    /// Active parameter count for a sparse MoE file, from its own expert keys.
    ///
    /// The built-in registry this probe cross-checks against only lists dense
    /// models, so there is nothing to fall back to; `None` keeps the total.
    pub fn active_params(&self) -> Option<u64> {
        self.facts.active_params()
    }
}

/// True when `path` is an existing regular file starting with the `GGUF`
/// magic (any extension, e.g. Ollama's extension-less blobs) or ending in
/// `.gguf`.
pub fn is_gguf_file(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    let by_extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("gguf"));
    let mut magic = [0u8; 4];
    let by_magic = File::open(path)
        .and_then(|mut file| file.read_exact(&mut magic))
        .is_ok()
        && &magic == GGUF_MAGIC;
    by_extension || by_magic
}

/// Read the header-only facts from `path`.
///
/// See the module docs for the fields and limits. I/O failures, a bad magic,
/// an unsupported version and a missing `general.architecture` are clean
/// [`EstimateError::InvalidGguf`] errors.
pub fn probe_gguf(path: &Path) -> Result<GgufFacts, EstimateError> {
    Ok(parse_header(path)?.facts)
}

/// Probe `path` and cross-check the result against a catalog entry inferred
/// from the file name.
///
/// The file is authoritative: a catalog disagreement only produces
/// [`GgufProbe::warning`]. Catalog names are matched case-insensitively as a
/// substring of the stem, preferring the longest match (so
/// `smollm2-135m-q4km.gguf` resolves to `smollm2-135m`).
pub fn probe_gguf_file(path: &Path) -> Result<GgufProbe, EstimateError> {
    let parsed = parse_header(path)?;
    let catalog = catalog_for_path(path);
    let warning = catalog.and_then(|entry| catalog_warning(&parsed.facts, entry));
    Ok(GgufProbe {
        arch: parsed.arch(),
        facts: parsed.facts,
        catalog,
        warning,
    })
}

/// Header parse result with the extra head count needed to size KV cache.
struct ParsedHeader {
    facts: GgufFacts,
    head_count: u32,
    /// `<arch>.attention.key_length`: the explicit head dimension. Qwen3
    /// sets it (128) where `embedding_length / head_count` would give 80.
    key_length: Option<u32>,
}

impl ParsedHeader {
    /// Derive the KV shape, requiring a non-zero layer/KV-head count and a
    /// head dimension that divides `embedding_length` evenly.
    fn arch(&self) -> Option<Arch> {
        let head_dim = self.head_dim()?;
        let facts = &self.facts;
        (facts.block_count > 0 && facts.n_kv_heads > 0).then_some(Arch {
            // `Arch::name` is display-only for this path; the file has no
            // static catalog name.
            name: "gguf",
            n_layer: facts.block_count,
            n_kv_heads: facts.n_kv_heads,
            head_dim,
            kv_layers: facts.kv_layers,
        })
    }

    fn head_dim(&self) -> Option<u32> {
        if let Some(key_length) = self.key_length.filter(|&k| k > 0) {
            return Some(key_length);
        }
        if self.head_count == 0 || self.facts.embedding_length == 0 {
            return None;
        }
        let head_dim = self.facts.embedding_length / self.head_count;
        (head_dim > 0 && self.facts.embedding_length.is_multiple_of(self.head_count))
            .then_some(head_dim)
    }
}

/// Read up to [`MAX_HEADER_BYTES`] and parse the metadata prefix.
fn read_prefix(path: &Path, cap: u64) -> Result<Vec<u8>, EstimateError> {
    let file = File::open(path).map_err(|err| {
        EstimateError::InvalidGguf(format!("cannot open {}: {err}", path.display()))
    })?;

    // `take` bounds the read, and `BufReader` keeps it buffered: no mmap, no
    // weight payload, no more than 64 KiB of I/O.
    let mut reader = BufReader::new(file).take(cap);
    let mut header = Vec::new();
    reader.read_to_end(&mut header).map_err(|err| {
        EstimateError::InvalidGguf(format!("cannot read {}: {err}", path.display()))
    })?;

    Ok(header)
}

/// Parse the 64 KiB prefix; when the file carries no `general.parameter_count`,
/// re-read up to [`MAX_TENSOR_TABLE_BYTES`] and sum the tensor-info table.
fn parse_header(path: &Path) -> Result<ParsedHeader, EstimateError> {
    let mut parsed = parse_metadata(&read_prefix(path, MAX_HEADER_BYTES)?, false)?;
    if parsed.facts.param_estimate == 0 {
        // An unreadable tensor table must not block the catalog-name fallback;
        // callers already hint `--params` when no count is found at all.
        if let Ok(full) = parse_metadata(&read_prefix(path, MAX_TENSOR_TABLE_BYTES)?, true) {
            parsed = full;
        }
    }
    Ok(parsed)
}

/// Parse the GGUF prefix held in `data`.
/// Params, KV shape and context from the first bytes of a GGUF file (a
/// range download; the catalog generator never fetches whole models).
///
/// Kept as a tuple for the existing callers; [`probe_gguf_prefix`] also
/// returns the active parameter count a sparse MoE header implies.
pub fn probe_gguf_bytes(data: &[u8]) -> Result<(u64, Option<Arch>, Option<u32>), EstimateError> {
    let prefix = probe_gguf_prefix(data)?;
    Ok((prefix.params, prefix.arch, prefix.ctx))
}

/// Every fact the catalog generator reads from a header prefix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GgufPrefix {
    /// `general.parameter_count`, or the summed tensor table when absent.
    pub params: u64,
    /// KV shape implied by the header.
    pub arch: Option<Arch>,
    /// `context_length`.
    pub ctx: Option<u32>,
    /// Active (routed-expert) parameter count for a sparse MoE header, else
    /// `None` (dense, or the header lacks a needed expert key).
    pub active_params: Option<u64>,
}

/// Parse a header prefix into [`GgufPrefix`].
pub fn probe_gguf_prefix(data: &[u8]) -> Result<GgufPrefix, EstimateError> {
    let parsed = parse_metadata(data, true).or_else(|_| parse_metadata(data, false))?;
    Ok(GgufPrefix {
        params: parsed.facts.param_estimate,
        arch: parsed.arch(),
        ctx: parsed.facts.context_length,
        active_params: parsed.facts.active_params(),
    })
}

fn parse_metadata(data: &[u8], derive_params: bool) -> Result<ParsedHeader, EstimateError> {
    let mut reader = ByteReader::new(data);

    let magic = reader.take(4).map_err(header_error)?;
    if magic != GGUF_MAGIC {
        return Err(EstimateError::InvalidGguf(format!(
            "bad magic {:?}, expected \"GGUF\"",
            String::from_utf8_lossy(magic)
        )));
    }

    let version = reader.u32().map_err(header_error)?;
    if !SUPPORTED_VERSIONS.contains(&version) {
        return Err(EstimateError::InvalidGguf(format!(
            "unsupported GGUF version {version} (expected 2 or 3)"
        )));
    }

    let tensor_count = reader.u64().map_err(header_error)?;
    let kv_count = reader.u64().map_err(header_error)?;

    let mut architecture: Option<String> = None;
    let mut integers: Vec<(String, u64)> = Vec::new();
    // Per-layer `attention.head_count_kv` arrays (LFM2 writes one entry per
    // layer, with 0 for convolution blocks).
    let mut kv_head_arrays: Vec<(String, Vec<u64>)> = Vec::new();
    // Per-layer `attention.sliding_window_pattern` arrays (Inkling-2 writes
    // one bool per layer, true for a sliding-window layer).
    let mut layer_arrays: Vec<(String, Vec<u64>)> = Vec::new();
    let mut truncated = false;

    for _ in 0..kv_count {
        let key = match reader.gguf_str() {
            Ok(key) => key,
            Err(HeaderError::Truncated) => {
                truncated = true;
                break;
            }
            Err(err) => return Err(header_error(err)),
        };
        let value_type = match reader.u32() {
            Ok(value_type) => value_type,
            Err(HeaderError::Truncated) => {
                truncated = true;
                break;
            }
            Err(err) => return Err(header_error(err)),
        };

        // Keep the per-layer KV-head array that hybrid writers (LFM2) emit;
        // `read_value` would otherwise skip it as an opaque array. The
        // sliding-window schedule is a bool array in loop writers.
        if value_type == TYPE_ARRAY
            && (key.ends_with(".attention.head_count_kv")
                || key.ends_with(".attention.sliding_window_pattern"))
        {
            match reader.read_integer_array() {
                Ok(Some(values)) => {
                    if key.ends_with(".attention.head_count_kv") {
                        kv_head_arrays.push((key.to_string(), values));
                    } else {
                        layer_arrays.push((key.to_string(), values));
                    }
                }
                Ok(None) => {}
                Err(HeaderError::Truncated) => {
                    truncated = true;
                    break;
                }
                Err(err) => return Err(header_error(err)),
            }
            continue;
        }

        let value = match reader.read_value(value_type) {
            Ok(value) => value,
            Err(HeaderError::Truncated) => {
                truncated = true;
                break;
            }
            Err(err) => return Err(header_error(err)),
        };

        match value {
            MetaValue::String(value) if key == "general.architecture" => {
                architecture = Some(value);
            }
            MetaValue::Unsigned(value) if is_integer_fact(key) => {
                integers.push((key.to_string(), value));
            }
            // Non-negative signed values are accepted as a courtesy for
            // writers that encode an unsigned field as INT32/INT64.
            MetaValue::Signed(value) if value >= 0 && is_integer_fact(key) => {
                integers.push((key.to_string(), value as u64));
            }
            _ => {}
        }
    }

    let architecture = architecture.ok_or_else(|| {
        let reason = if truncated {
            format!(
                "missing general.architecture (header truncated after {} bytes)",
                data.len()
            )
        } else {
            "missing general.architecture".to_string()
        };
        EstimateError::InvalidGguf(reason)
    })?;

    let lookup = |suffix: &str| -> Option<u64> {
        let key = format!("{architecture}.{suffix}");
        integers
            .iter()
            .rev()
            .find_map(|(candidate, value)| (candidate == &key).then_some(*value))
    };
    let lookup_global = |key: &str| -> Option<u64> {
        integers
            .iter()
            .rev()
            .find_map(|(candidate, value)| (candidate == key).then_some(*value))
    };

    let mut param_estimate = lookup_global("general.parameter_count").unwrap_or(0);
    if param_estimate == 0 && derive_params {
        if truncated {
            return Err(table_budget_error());
        }
        param_estimate = sum_tensor_elements(&mut reader, tensor_count)?;
    }

    let block_count = narrow("block_count", lookup("block_count"))?.unwrap_or(0);
    let embedding_length = narrow("embedding_length", lookup("embedding_length"))?.unwrap_or(0);
    let context_length = lookup("context_length").and_then(|v| u32::try_from(v).ok());
    let head_count = narrow("attention.head_count", lookup("attention.head_count"))?;
    let head_count_kv = narrow("attention.head_count_kv", lookup("attention.head_count_kv"))?;
    let key_length = narrow("attention.key_length", lookup("attention.key_length"))?;
    let expert_count = narrow("expert_count", lookup("expert_count"))?.unwrap_or(0);
    let expert_used_count = narrow("expert_used_count", lookup("expert_used_count"))?.unwrap_or(0);
    let expert_ff = narrow(
        "expert_feed_forward_length",
        lookup("expert_feed_forward_length"),
    )?
    .unwrap_or(0);

    // The per-layer array wins over the scalar: LFM2 sets 0 for convolution
    // layers and the same KV-head count for attention layers.
    let per_layer_kv = kv_head_arrays.iter().rev().find_map(|(candidate, values)| {
        (candidate == &format!("{architecture}.attention.head_count_kv")).then_some(values)
    });
    let sliding_pattern = layer_arrays.iter().rev().find_map(|(candidate, values)| {
        (candidate == &format!("{architecture}.attention.sliding_window_pattern")).then_some(values)
    });
    let mut n_kv_heads = head_count_kv.or(head_count).unwrap_or(0);
    let mut layer_kinds: Option<Vec<LayerKind>> = None;
    if let Some(values) = per_layer_kv {
        let full = values.iter().filter(|&&heads| heads > 0).count();
        if full > 0 {
            let max_heads = values.iter().copied().max().unwrap_or(0);
            n_kv_heads = u32::try_from(max_heads).unwrap_or(u32::MAX);
            layer_kinds = Some(
                values
                    .iter()
                    .map(|&heads| {
                        if heads > 0 {
                            LayerKind::Full
                        } else {
                            LayerKind::Conv
                        }
                    })
                    .collect(),
            );
        }
    }

    // Loop writers (Inkling-2) emit the per-layer sliding schedule as a bool
    // array: `true` marks a sliding-window layer. It refines the head-count
    // array (which only distinguishes attention from convolution), so a layer
    // with zero KV heads stays a convolution block. Only honour it when it
    // describes exactly one entry per stored layer.
    if let Some(pattern) = sliding_pattern
        .filter(|values| u32::try_from(values.len()).is_ok_and(|len| len == block_count))
    {
        match layer_kinds.as_mut() {
            Some(kinds) => {
                for (kind, &sliding) in kinds.iter_mut().zip(pattern) {
                    if sliding != 0 && *kind == LayerKind::Full {
                        *kind = LayerKind::Sliding;
                    }
                }
            }
            None => {
                layer_kinds = Some(
                    pattern
                        .iter()
                        .map(|&sliding| {
                            if sliding != 0 {
                                LayerKind::Sliding
                            } else {
                                LayerKind::Full
                            }
                        })
                        .collect(),
                );
            }
        }
    }

    let mut kv_layers = layer_kinds.as_ref().and_then(|kinds| {
        let mix = KvLayerMix {
            full: u32::try_from(kinds.iter().filter(|k| **k == LayerKind::Full).count()).ok()?,
            sliding: u32::try_from(kinds.iter().filter(|k| **k == LayerKind::Sliding).count())
                .ok()?,
            conv: u32::try_from(kinds.iter().filter(|k| **k == LayerKind::Conv).count()).ok()?,
            loops: None,
        };
        (mix.full + mix.sliding > 0).then_some(mix)
    });

    // Gemma-2/3-style headers carry only `sliding_window` plus a pattern
    // length: one full-attention layer every `pattern` layers. This is an
    // approximation of the writer's exact schedule, and only applies when no
    // per-layer array was written.
    if kv_layers.is_none() && block_count > 0 {
        let has_window = lookup("attention.sliding_window").is_some_and(|window| window > 0);
        let pattern = lookup("attention.sliding_window_pattern").filter(|&pattern| pattern > 1);
        if let (true, Some(pattern)) = (has_window, pattern) {
            let pattern = u32::try_from(pattern).unwrap_or(u32::MAX);
            let full = block_count / pattern;
            if full > 0 {
                kv_layers = Some(KvLayerMix {
                    full,
                    sliding: block_count - full,
                    conv: 0,
                    loops: None,
                });
            }
        }
    }

    // A loop transformer re-applies the core between `loop.start` (inclusive)
    // and `loop.end` (exclusive) `loop.count` times. Each application keeps
    // its own KV cache, so the core counts once per pass; the stored layers
    // (and therefore the weights) do not change.
    let loop_start = narrow("loop.start", lookup("loop.start"))?;
    let loop_end = narrow("loop.end", lookup("loop.end"))?;
    let loop_count = narrow("loop.count", lookup("loop.count"))?;
    if let (Some(start), Some(end), Some(passes)) = (loop_start, loop_end, loop_count)
        && passes >= 2
        && start < end
        && end <= block_count
    {
        let (start, end) = (start as usize, end as usize);
        let base = kv_layers.unwrap_or(KvLayerMix {
            full: block_count,
            sliding: 0,
            conv: 0,
            loops: None,
        });
        let core = layer_kinds
            .as_ref()
            .filter(|kinds| kinds.len() == block_count as usize)
            .map_or((end - start, 0, 0), |kinds| {
                let mut counts = (0, 0, 0);
                for kind in &kinds[start..end] {
                    match kind {
                        LayerKind::Full => counts.0 += 1,
                        LayerKind::Sliding => counts.1 += 1,
                        LayerKind::Conv => counts.2 += 1,
                    }
                }
                counts
            });
        if let (Ok(full), Ok(sliding), Ok(conv)) = (
            u32::try_from(core.0),
            u32::try_from(core.1),
            u32::try_from(core.2),
        ) {
            kv_layers = Some(KvLayerMix {
                loops: Some(KvLoop {
                    passes,
                    full,
                    sliding,
                    conv,
                }),
                ..base
            });
        }
    }

    Ok(ParsedHeader {
        facts: GgufFacts {
            architecture,
            block_count,
            embedding_length,
            // MQA/GQA fallback: with no KV-specific key every head is a KV
            // head.
            n_kv_heads,
            context_length,
            param_estimate,
            file_type: lookup_global("general.file_type")
                .and_then(|value| u32::try_from(value).ok()),
            kv_layers,
            expert_count,
            expert_used_count,
            expert_ff,
        },
        head_count: head_count.unwrap_or(0),
        key_length,
    })
}

fn table_budget_error() -> EstimateError {
    EstimateError::InvalidGguf(format!(
        "no general.parameter_count and the tensor table is not within the first {} MiB; \
         pass --params <SIZE> --arch <NAME> instead of --model",
        MAX_TENSOR_TABLE_BYTES / (1024 * 1024)
    ))
}

/// Sum element counts (not bytes) over the tensor-info table at the reader.
fn sum_tensor_elements(reader: &mut ByteReader, tensor_count: u64) -> Result<u64, EstimateError> {
    let mut total: u64 = 0;
    for _ in 0..tensor_count {
        let walk = (|| {
            reader.gguf_str()?;
            let n_dims = reader.u32()?;
            if n_dims > MAX_TENSOR_DIMS {
                return Err(HeaderError::Invalid(format!(
                    "tensor has absurd n_dims {n_dims}"
                )));
            }
            let mut elements: u64 = 1;
            for _ in 0..n_dims {
                elements = elements.checked_mul(reader.u64()?).ok_or_else(|| {
                    HeaderError::Invalid("tensor element count overflows".to_string())
                })?;
            }
            reader.u32()?; // ggml type
            reader.u64()?; // offset
            Ok(elements)
        })();
        match walk {
            Ok(elements) => {
                total = total.checked_add(elements).ok_or_else(|| {
                    EstimateError::InvalidGguf("parameter count overflows".to_string())
                })?;
            }
            Err(HeaderError::Truncated) => return Err(table_budget_error()),
            Err(err) => return Err(header_error(err)),
        }
    }
    Ok(total)
}

/// Convert a metadata integer to the `u32` the architecture keys use.
fn narrow(field: &str, value: Option<u64>) -> Result<Option<u32>, EstimateError> {
    value
        .map(|value| {
            u32::try_from(value).map_err(|_| {
                EstimateError::InvalidGguf(format!("{field} value {value} does not fit in u32"))
            })
        })
        .transpose()
}

/// Keys whose integer value the parser keeps.
fn is_integer_fact(key: &str) -> bool {
    matches!(key, "general.parameter_count" | "general.file_type")
        || key.ends_with(".block_count")
        || key.ends_with(".embedding_length")
        || key.ends_with(".context_length")
        || key.ends_with(".attention.head_count")
        || key.ends_with(".attention.head_count_kv")
        || key.ends_with(".attention.key_length")
        || key.ends_with(".attention.sliding_window")
        || key.ends_with(".attention.sliding_window_pattern")
        || key.ends_with(".loop.start")
        || key.ends_with(".loop.end")
        || key.ends_with(".loop.count")
        || key.ends_with(".expert_count")
        || key.ends_with(".expert_used_count")
        || key.ends_with(".expert_feed_forward_length")
}

/// Infer the catalog entry named in a GGUF file stem.
fn catalog_for_path(path: &Path) -> Option<&'static ModelEntry> {
    let stem = path.file_stem()?.to_str()?.to_ascii_lowercase();
    let stem = stem.replace('_', "-");
    MODEL_CATALOG
        .iter()
        .filter(|entry| stem.contains(entry.name))
        .max_by_key(|entry| entry.name.len())
}

/// One-line catalog/file disagreement, if the file's shape differs.
fn catalog_warning(facts: &GgufFacts, entry: &ModelEntry) -> Option<String> {
    let mut parts = Vec::new();
    if facts.block_count > 0 && facts.block_count != entry.arch.n_layer {
        parts.push(format!(
            "catalog says {} layers, file has {}",
            entry.arch.n_layer, facts.block_count
        ));
    }
    if facts.n_kv_heads > 0 && facts.n_kv_heads != entry.arch.n_kv_heads {
        parts.push(format!(
            "catalog says {} KV heads, file has {}",
            entry.arch.n_kv_heads, facts.n_kv_heads
        ));
    }
    (!parts.is_empty()).then(|| parts.join("; "))
}

/// A metadata value this parser can walk past.
///
/// Only the payloads needed for the facts are kept; floats/bools/arrays are
/// consumed and collapsed to [`MetaValue::Other`].
enum MetaValue {
    Unsigned(u64),
    Signed(i64),
    String(String),
    Other,
}

/// Bounds-checked little-endian reader for the header slice.
struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8], HeaderError> {
        let end = self.pos.checked_add(len).ok_or(HeaderError::Truncated)?;
        if end > self.data.len() {
            return Err(HeaderError::Truncated);
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn skip(&mut self, len: usize) -> Result<(), HeaderError> {
        self.take(len).map(|_| ())
    }

    fn array<T, const N: usize>(&mut self, convert: fn([u8; N]) -> T) -> Result<T, HeaderError> {
        let bytes = self.take(N)?;
        let array = bytes.try_into().map_err(|_| HeaderError::Truncated)?;
        Ok(convert(array))
    }

    fn u8(&mut self) -> Result<u8, HeaderError> {
        Ok(self.take(1)?[0])
    }

    fn i8(&mut self) -> Result<i8, HeaderError> {
        Ok(self.u8()? as i8)
    }

    fn u16(&mut self) -> Result<u16, HeaderError> {
        self.array(u16::from_le_bytes)
    }

    fn i16(&mut self) -> Result<i16, HeaderError> {
        self.array(i16::from_le_bytes)
    }

    fn u32(&mut self) -> Result<u32, HeaderError> {
        self.array(u32::from_le_bytes)
    }

    fn i32(&mut self) -> Result<i32, HeaderError> {
        self.array(i32::from_le_bytes)
    }

    fn u64(&mut self) -> Result<u64, HeaderError> {
        self.array(u64::from_le_bytes)
    }

    fn i64(&mut self) -> Result<i64, HeaderError> {
        self.array(i64::from_le_bytes)
    }

    fn f32(&mut self) -> Result<f32, HeaderError> {
        self.array(f32::from_le_bytes)
    }

    fn f64(&mut self) -> Result<f64, HeaderError> {
        self.array(f64::from_le_bytes)
    }

    /// GGUF string: `u64` length followed by `len` UTF-8 bytes (no NUL).
    fn gguf_str(&mut self) -> Result<&'a str, HeaderError> {
        let len = self.u64()?;
        let len = usize::try_from(len)
            .map_err(|_| HeaderError::Invalid("string length exceeds usize".to_string()))?;
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes)
            .map_err(|_| HeaderError::Invalid("metadata string is not UTF-8".to_string()))
    }

    fn read_value(&mut self, value_type: u32) -> Result<MetaValue, HeaderError> {
        Ok(match value_type {
            TYPE_UINT8 => MetaValue::Unsigned(self.u8()? as u64),
            TYPE_INT8 => MetaValue::Signed(self.i8()? as i64),
            TYPE_UINT16 => MetaValue::Unsigned(self.u16()? as u64),
            TYPE_INT16 => MetaValue::Signed(self.i16()? as i64),
            TYPE_UINT32 => MetaValue::Unsigned(self.u32()? as u64),
            TYPE_INT32 => MetaValue::Signed(self.i32()? as i64),
            TYPE_UINT64 => MetaValue::Unsigned(self.u64()?),
            TYPE_INT64 => MetaValue::Signed(self.i64()?),
            TYPE_FLOAT32 => {
                self.f32()?;
                MetaValue::Other
            }
            TYPE_FLOAT64 => {
                self.f64()?;
                MetaValue::Other
            }
            TYPE_BOOL => MetaValue::Unsigned(u64::from(self.u8()?)),
            TYPE_STRING => MetaValue::String(self.gguf_str()?.to_string()),
            TYPE_ARRAY => {
                self.skip_array(0)?;
                MetaValue::Other
            }
            other => return Err(HeaderError::UnsupportedType(other)),
        })
    }

    /// Read an integer array as `u64`s, consuming the whole array.
    ///
    /// Returns `None` for a non-integer or oversized array; the reader is still
    /// left at the end of it, so the header walk can continue safely.
    fn read_integer_array(&mut self) -> Result<Option<Vec<u64>>, HeaderError> {
        let element_type = self.u32()?;
        let count = self.u64()?;
        if !is_integer_type(element_type) || count > MAX_LAYER_ARRAY {
            self.skip_array_elements(element_type, count, 0)?;
            return Ok(None);
        }
        let mut values = Vec::new();
        for _ in 0..count {
            match self.read_value(element_type)? {
                MetaValue::Unsigned(value) => values.push(value),
                MetaValue::Signed(value) => values.push(value.max(0) as u64),
                // read_value only returns these for non-integer types, which
                // the check above already excluded.
                MetaValue::String(_) | MetaValue::Other => {
                    return Err(HeaderError::Invalid(
                        "expected an integer metadata array".to_string(),
                    ));
                }
            }
        }
        Ok(Some(values))
    }

    /// Walk an array without materialising it.
    fn skip_array(&mut self, depth: u32) -> Result<(), HeaderError> {
        if depth > MAX_ARRAY_DEPTH {
            return Err(HeaderError::Invalid(
                "metadata array nesting is too deep".to_string(),
            ));
        }
        let element_type = self.u32()?;
        let count = self.u64()?;
        self.skip_array_elements(element_type, count, depth)
    }

    /// Skip `count` already-typed array elements.
    fn skip_array_elements(
        &mut self,
        element_type: u32,
        count: u64,
        depth: u32,
    ) -> Result<(), HeaderError> {
        match element_type {
            TYPE_STRING => {
                for _ in 0..count {
                    let len = self.u64()?;
                    let len = usize::try_from(len).map_err(|_| {
                        HeaderError::Invalid("array string length exceeds usize".to_string())
                    })?;
                    self.skip(len)?;
                }
            }
            TYPE_ARRAY => {
                for _ in 0..count {
                    self.skip_array(depth + 1)?;
                }
            }
            fixed => {
                let size = element_size(fixed).ok_or(HeaderError::UnsupportedType(fixed))?;
                let total = count
                    .checked_mul(size)
                    .ok_or_else(|| HeaderError::Invalid("array is too large".to_string()))?;
                let total = usize::try_from(total)
                    .map_err(|_| HeaderError::Invalid("array is too large".to_string()))?;
                self.skip(total)?;
            }
        }
        Ok(())
    }
}

/// True for the GGUF scalar integer types.
fn is_integer_type(value_type: u32) -> bool {
    matches!(
        value_type,
        TYPE_UINT8
            | TYPE_INT8
            | TYPE_UINT16
            | TYPE_INT16
            | TYPE_UINT32
            | TYPE_INT32
            | TYPE_UINT64
            | TYPE_INT64
            | TYPE_BOOL
    )
}

/// Fixed byte width of a scalar metadata type.
fn element_size(value_type: u32) -> Option<u64> {
    match value_type {
        TYPE_UINT8 | TYPE_INT8 | TYPE_BOOL => Some(1),
        TYPE_UINT16 | TYPE_INT16 => Some(2),
        TYPE_UINT32 | TYPE_INT32 | TYPE_FLOAT32 => Some(4),
        TYPE_UINT64 | TYPE_INT64 | TYPE_FLOAT64 => Some(8),
        _ => None,
    }
}

/// Internal parse failure before it is mapped to [`EstimateError`].
enum HeaderError {
    Truncated,
    Invalid(String),
    UnsupportedType(u32),
}

fn header_error(err: HeaderError) -> EstimateError {
    match err {
        HeaderError::Truncated => {
            EstimateError::InvalidGguf("header is truncated before the metadata".to_string())
        }
        HeaderError::Invalid(message) => EstimateError::InvalidGguf(message),
        HeaderError::UnsupportedType(value_type) => {
            EstimateError::InvalidGguf(format!("unsupported metadata value type {value_type}"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    /// Build a fake GGUF header without any tensor payload.
    struct FakeGguf {
        bytes: Vec<u8>,
    }

    impl FakeGguf {
        fn new(version: u32, kv_count: u64) -> Self {
            let mut bytes = Vec::new();
            bytes.extend_from_slice(GGUF_MAGIC);
            push_u32(&mut bytes, version);
            push_u64(&mut bytes, 0); // tensor_count
            push_u64(&mut bytes, kv_count);
            Self { bytes }
        }

        fn key(&mut self, key: &str, value_type: u32) {
            push_string(&mut self.bytes, key);
            push_u32(&mut self.bytes, value_type);
        }

        fn string(&mut self, key: &str, value: &str) {
            self.key(key, TYPE_STRING);
            push_string(&mut self.bytes, value);
        }

        fn u32(&mut self, key: &str, value: u32) {
            self.key(key, TYPE_UINT32);
            push_u32(&mut self.bytes, value);
        }

        fn u64(&mut self, key: &str, value: u64) {
            self.key(key, TYPE_UINT64);
            push_u64(&mut self.bytes, value);
        }

        fn f32(&mut self, key: &str, value: f32) {
            self.key(key, TYPE_FLOAT32);
            self.bytes.extend_from_slice(&value.to_le_bytes());
        }

        fn boolean(&mut self, key: &str, value: bool) {
            self.key(key, TYPE_BOOL);
            self.bytes.push(u8::from(value));
        }

        fn string_array(&mut self, key: &str, values: &[&str]) {
            self.key(key, TYPE_ARRAY);
            push_u32(&mut self.bytes, TYPE_STRING);
            push_u64(&mut self.bytes, values.len() as u64);
            for value in values {
                push_string(&mut self.bytes, value);
            }
        }

        fn u32_array(&mut self, key: &str, values: &[u32]) {
            self.key(key, TYPE_ARRAY);
            push_u32(&mut self.bytes, TYPE_UINT32);
            push_u64(&mut self.bytes, values.len() as u64);
            for value in values {
                push_u32(&mut self.bytes, *value);
            }
        }

        fn bool_array(&mut self, key: &str, values: &[bool]) {
            self.key(key, TYPE_ARRAY);
            push_u32(&mut self.bytes, TYPE_BOOL);
            push_u64(&mut self.bytes, values.len() as u64);
            for value in values {
                self.bytes.push(u8::from(*value));
            }
        }

        fn bytes(&self) -> &[u8] {
            &self.bytes
        }
    }

    impl FakeGguf {
        /// Append one tensor-info entry and bump the header's tensor_count.
        fn tensor(&mut self, name: &str, dims: &[u64]) {
            let count = u64::from_le_bytes(self.bytes[8..16].try_into().unwrap()) + 1;
            self.bytes[8..16].copy_from_slice(&count.to_le_bytes());
            self.tensor_raw(name, dims.len() as u32, dims);
        }

        fn tensor_raw(&mut self, name: &str, n_dims: u32, dims: &[u64]) {
            push_string(&mut self.bytes, name);
            push_u32(&mut self.bytes, n_dims);
            for dim in dims {
                push_u64(&mut self.bytes, *dim);
            }
            push_u32(&mut self.bytes, 12); // ggml type (Q4_K)
            push_u64(&mut self.bytes, 0); // offset
        }
    }

    fn arch_file(kv_count: u64) -> FakeGguf {
        let mut file = FakeGguf::new(3, kv_count);
        file.string("general.architecture", "qwen3");
        file
    }

    #[test]
    fn derives_params_from_tensor_table_when_count_absent() {
        let mut file = arch_file(1);
        file.tensor("token_embd.weight", &[1024, 151_936]);
        file.tensor("blk.0.attn_norm.weight", &[1024]);
        file.tensor("blk.0.ffn_up.weight", &[1024, 3072, 1, 1]);
        let path = write_temp("derive", "blob", file.bytes());
        let facts = probe_gguf(&path).expect("derived");
        assert_eq!(facts.param_estimate, 1024 * 151_936 + 1024 + 1024 * 3072);
        cleanup(&path);
    }

    #[test]
    fn present_parameter_count_wins_over_tensor_table() {
        let mut file = arch_file(2);
        file.u64("general.parameter_count", 42);
        file.tensor("a", &[10, 10]);
        let path = write_temp("present", "m.gguf", file.bytes());
        assert_eq!(probe_gguf(&path).expect("probe").param_estimate, 42);
        cleanup(&path);
    }

    #[test]
    fn tensor_table_beyond_budget_leaves_the_count_unknown() {
        let mut file = arch_file(2);
        // Padding array pushes the table past the read budget.
        file.u32_array("pad", &vec![0u32; (MAX_TENSOR_TABLE_BYTES / 4) as usize]);
        file.tensor("a", &[10, 10]);
        let path = write_temp("budget", "big.gguf", file.bytes());
        // Unknown (0) lets the catalog match or the CLI's `--params` hint apply.
        let facts = probe_gguf(&path).expect("header facts still returned");
        assert_eq!(facts.param_estimate, 0);
        assert!(table_budget_error().to_string().contains("--params"));
        cleanup(&path);
    }

    #[test]
    fn absurd_dims_and_overflow_never_become_a_param_count() {
        let mut file = arch_file(1);
        file.bytes[8..16].copy_from_slice(&1u64.to_le_bytes());
        file.tensor_raw("x", 9, &[1; 9]);
        let path = write_temp("dims", "d.gguf", file.bytes());
        assert!(parse_metadata(file.bytes(), true).is_err());
        assert_eq!(probe_gguf(&path).expect("facts").param_estimate, 0);
        cleanup(&path);

        let mut file = arch_file(1);
        file.tensor("x", &[u64::MAX, 2]);
        let path = write_temp("overflow", "o.gguf", file.bytes());
        assert!(parse_metadata(file.bytes(), true).is_err());
        assert_eq!(probe_gguf(&path).expect("facts").param_estimate, 0);
        cleanup(&path);
    }

    #[test]
    fn is_gguf_file_detects_magic_without_extension() {
        let file = arch_file(1);
        let magic = write_temp("magic", "sha256-abc", file.bytes());
        assert!(is_gguf_file(&magic));
        cleanup(&magic);

        let other = write_temp("nomagic", "sha256-def", b"not a gguf file");
        assert!(!is_gguf_file(&other));
        cleanup(&other);

        let named = write_temp("named", "x.GGUF", b"junk");
        assert!(is_gguf_file(&named));
        cleanup(&named);
        assert!(!is_gguf_file(Path::new("definitely/missing.gguf")));
    }

    fn push_u32(bytes: &mut Vec<u8>, value: u32) {
        bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn push_u64(bytes: &mut Vec<u8>, value: u64) {
        bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn push_string(bytes: &mut Vec<u8>, value: &str) {
        push_u64(bytes, value.len() as u64);
        bytes.extend_from_slice(value.as_bytes());
    }

    /// Write `bytes` to a unique temp directory and return the file path.
    fn write_temp(tag: &str, name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("attune-gguf-{}-{tag}", std::process::id()));
        fs::create_dir_all(&dir).expect("create temp dir");
        let path = dir.join(name);
        fs::write(&path, bytes).expect("write fake GGUF");
        path
    }

    fn cleanup(path: &Path) {
        if let Some(dir) = path.parent() {
            let _ = fs::remove_dir_all(dir);
        }
    }

    #[test]
    fn probe_reads_architecture_shape_and_param_count() {
        let mut file = FakeGguf::new(3, 10);
        file.string("general.architecture", "llama");
        // A string array before the architecture keys mirrors real writers.
        file.string_array("general.languages", &["en"]);
        file.u32("llama.block_count", 30);
        file.u32("llama.embedding_length", 576);
        file.u32("llama.attention.head_count", 9);
        file.u32("llama.attention.head_count_kv", 3);
        file.f32("llama.rope.freq_base", 10_000.0);
        file.boolean("tokenizer.ggml.add_bos_token", true);
        file.u64("general.parameter_count", 135_000_000);
        file.u32("general.file_type", 15);

        let path = write_temp("valid", "smollm2-135m-q4km.gguf", file.bytes());
        let facts = probe_gguf(&path).expect("valid GGUF header");

        assert_eq!(facts.architecture, "llama");
        assert_eq!(facts.block_count, 30);
        assert_eq!(facts.embedding_length, 576);
        assert_eq!(facts.n_kv_heads, 3);
        assert_eq!(facts.param_estimate, 135_000_000);
        assert_eq!(facts.file_type, Some(15));

        let probe = probe_gguf_file(&path).expect("probe with catalog check");
        assert_eq!(probe.facts, facts);
        assert_eq!(
            probe.arch,
            Some(Arch {
                name: "gguf",
                n_layer: 30,
                n_kv_heads: 3,
                // 576 / 9 = 64.
                head_dim: 64,
                kv_layers: None,
            })
        );
        assert_eq!(probe.catalog.map(|entry| entry.name), Some("smollm2-135m"));
        assert_eq!(probe.params(), Some(135_000_000));
        assert_eq!(probe.warning, None);
        cleanup(&path);
    }

    #[test]
    fn probe_bytes_reads_a_header_prefix() {
        let mut file = FakeGguf::new(3, 7);
        file.string("general.architecture", "qwen3");
        file.u32("qwen3.block_count", 36);
        file.u32("qwen3.attention.head_count", 32);
        file.u32("qwen3.attention.head_count_kv", 8);
        file.u32("qwen3.attention.key_length", 128);
        file.u32("qwen3.context_length", 40_960);
        file.u64("general.parameter_count", 8_190_735_360);
        let (params, arch, ctx) = probe_gguf_bytes(file.bytes()).expect("probe");
        assert_eq!(params, 8_190_735_360);
        assert_eq!(
            arch.map(|a| (a.n_layer, a.n_kv_heads, a.head_dim)),
            Some((36, 8, 128))
        );
        assert_eq!(ctx, Some(40_960));
        assert!(probe_gguf_bytes(b"not gguf").is_err());
    }

    #[test]
    fn explicit_key_length_beats_embedding_over_heads() {
        // Qwen3-4B: embedding 2560 / 32 heads = 80, but key_length is 128.
        let mut file = FakeGguf::new(3, 6);
        file.string("general.architecture", "qwen3");
        file.u32("qwen3.block_count", 36);
        file.u32("qwen3.embedding_length", 2560);
        file.u32("qwen3.attention.head_count", 32);
        file.u32("qwen3.attention.head_count_kv", 8);
        file.u32("qwen3.attention.key_length", 128);
        file.u64("general.parameter_count", 4_022_468_096);
        let path = write_temp("keylen", "keylen.gguf", file.bytes());
        let probe = probe_gguf_file(&path).expect("probe");
        assert_eq!(probe.arch.map(|arch| arch.head_dim), Some(128));
        cleanup(&path);
    }

    #[test]
    fn per_layer_kv_head_array_marks_convolution_layers() {
        // LFM2 writes one head count per layer, with 0 for convolution blocks.
        let mut file = FakeGguf::new(3, 8);
        file.string("general.architecture", "lfm2");
        file.u32("lfm2.block_count", 8);
        file.u32("lfm2.embedding_length", 1024);
        file.u32("lfm2.attention.head_count", 16);
        file.u32_array("lfm2.attention.head_count_kv", &[0, 8, 0, 8, 0, 8, 0, 8]);
        file.u64("general.parameter_count", 1_000_000);
        let path = write_temp("hybridarray", "hybrid.gguf", file.bytes());

        let facts = probe_gguf(&path).expect("hybrid header");
        assert_eq!(facts.n_kv_heads, 8);
        assert_eq!(
            facts.kv_layers,
            Some(KvLayerMix {
                full: 4,
                sliding: 0,
                conv: 4,
                loops: None,
            })
        );
        let probe = probe_gguf_file(&path).expect("probe");
        let arch = probe.arch.expect("attention layers yield an arch");
        assert_eq!(arch.n_layer, 8);
        // 4 full layers of 8: half the dense KV traffic.
        assert_eq!(
            crate::model::kv_bytes_per_token(&arch),
            2.0 * 4.0 * 8.0 * 64.0 * 2.0
        );
        cleanup(&path);
    }

    #[test]
    fn sliding_window_pattern_scales_layers_when_no_array_is_written() {
        let mut file = FakeGguf::new(3, 8);
        file.string("general.architecture", "gemma2");
        file.u32("gemma2.block_count", 8);
        file.u32("gemma2.embedding_length", 1024);
        file.u32("gemma2.attention.head_count", 16);
        file.u32("gemma2.attention.head_count_kv", 8);
        file.u32("gemma2.attention.sliding_window", 4_096);
        file.u32("gemma2.attention.sliding_window_pattern", 2);
        let path = write_temp("sliding", "sliding.gguf", file.bytes());

        let facts = probe_gguf(&path).expect("sliding header");
        assert_eq!(
            facts.kv_layers,
            Some(KvLayerMix {
                full: 4,
                sliding: 4,
                conv: 0,
                loops: None,
            })
        );
        cleanup(&path);
    }

    #[test]
    fn loop_header_expands_kv_slots_without_adding_weights() {
        // Copied from the published thinkingmachines/Inkling-2-Mini
        // config.json (2026-11-29): 24 stored layers, one full layer every 6
        // (local_layer_ids omits 5, 11, 17, 23), and a core 6..18 re-applied
        // 3 times. The GGUF writer turns that into a bool sliding schedule
        // plus `loop.start/end/count`.
        let mut file = FakeGguf::new(3, 12);
        file.string("general.architecture", "inkling2_loop");
        file.u32("inkling2_loop.block_count", 24);
        file.u32("inkling2_loop.embedding_length", 2304);
        // The published file writes per-layer arrays for both head counts.
        file.u32_array("inkling2_loop.attention.head_count", &[24; 24]);
        file.u32_array("inkling2_loop.attention.head_count_kv", &[8; 24]);
        file.u32("inkling2_loop.attention.key_length", 128);
        file.u32("inkling2_loop.attention.sliding_window", 1_024);
        let mut sliding = vec![true; 24];
        for full in [5, 11, 17, 23] {
            sliding[full] = false;
        }
        file.bool_array("inkling2_loop.attention.sliding_window_pattern", &sliding);
        file.u32("inkling2_loop.loop.start", 6);
        file.u32("inkling2_loop.loop.end", 18);
        file.u32("inkling2_loop.loop.count", 3);
        file.u32("inkling2_loop.expert_count", 128);
        file.u32("inkling2_loop.expert_used_count", 8);
        file.u32("inkling2_loop.expert_feed_forward_length", 1_152);
        file.u64("general.parameter_count", 26_400_000_000);

        let path = write_temp("loop", "inkling2-mini.gguf", file.bytes());
        let probe = probe_gguf_file(&path).expect("loop header");
        let mix = probe.facts.kv_layers.expect("loop mix");
        assert_eq!((mix.full, mix.sliding, mix.conv), (4, 20, 0));
        let loops = mix.loops.expect("loop core");
        assert_eq!((loops.passes, loops.full, loops.sliding), (3, 2, 10));
        assert_eq!(mix.applications(), 48);

        let arch = probe.arch.expect("arch");
        assert_eq!(arch.n_layer, 24);
        assert_eq!(
            crate::model::kv_bytes_per_token(&arch),
            2.0 * 18.0 * 8.0 * 128.0 * 2.0
        );
        cleanup(&path);
    }

    #[test]
    fn moe_header_yields_the_active_expert_count() {
        // Copied from the published Qwen3-30B-A3B-Q4_K_M.gguf metadata
        // pointer (2026-11-29): architecture `qwen3moe`, 48 blocks, hidden
        // 2048, 128 experts read 8 at a time, 768-wide expert FFN.
        let mut file = FakeGguf::new(3, 12);
        file.string("general.architecture", "qwen3moe");
        file.u32("qwen3moe.block_count", 48);
        file.u32("qwen3moe.embedding_length", 2048);
        file.u32("qwen3moe.attention.head_count", 32);
        file.u32("qwen3moe.attention.head_count_kv", 4);
        file.u32("qwen3moe.attention.key_length", 128);
        file.u32("qwen3moe.expert_count", 128);
        file.u32("qwen3moe.expert_used_count", 8);
        file.u32("qwen3moe.expert_feed_forward_length", 768);
        file.u64("general.parameter_count", 30_532_122_624);

        let path = write_temp("moe", "qwen3-30b-a3b-q4km.gguf", file.bytes());
        let facts = probe_gguf(&path).expect("MoE header");
        assert_eq!(
            facts.moe(),
            Some(MoeSpec {
                experts: 128,
                experts_used: 8,
            })
        );
        assert_eq!(facts.param_estimate, 30_532_122_624);
        assert_eq!(facts.active_params(), Some(3_353_032_704));

        let probe = probe_gguf_file(&path).expect("probe");
        assert_eq!(probe.active_params(), Some(3_353_032_704));
        // Attention stays dense: the KV shape is a normal 48-layer one.
        assert_eq!(
            probe
                .arch
                .map(|arch| (arch.n_layer, arch.n_kv_heads, arch.head_dim)),
            Some((48, 4, 128))
        );
        cleanup(&path);
    }

    #[test]
    fn dense_headers_have_no_active_count() {
        let mut file = FakeGguf::new(3, 4);
        file.string("general.architecture", "llama");
        file.u32("llama.block_count", 32);
        file.u32("llama.embedding_length", 4096);
        file.u64("general.parameter_count", 8_030_000_000);
        let path = write_temp("dense", "dense.gguf", file.bytes());
        let probe = probe_gguf_file(&path).expect("dense header");
        assert_eq!(probe.facts.moe(), None);
        assert_eq!(probe.facts.active_params(), None);
        assert_eq!(probe.active_params(), None);
        cleanup(&path);
    }

    #[test]
    fn probe_prefix_returns_the_active_count_for_the_generator() {
        let mut file = FakeGguf::new(3, 9);
        file.string("general.architecture", "qwen3moe");
        file.u32("qwen3moe.block_count", 48);
        file.u32("qwen3moe.embedding_length", 2048);
        file.u32("qwen3moe.attention.head_count", 32);
        file.u32("qwen3moe.attention.head_count_kv", 4);
        file.u32("qwen3moe.expert_count", 128);
        file.u32("qwen3moe.expert_used_count", 8);
        file.u32("qwen3moe.expert_feed_forward_length", 768);
        file.u64("general.parameter_count", 30_532_122_624);

        let prefix = probe_gguf_prefix(file.bytes()).expect("prefix");
        assert_eq!(prefix.params, 30_532_122_624);
        assert_eq!(prefix.active_params, Some(3_353_032_704));
        assert_eq!(
            probe_gguf_bytes(file.bytes()).expect("legacy tuple"),
            (30_532_122_624, prefix.arch, None)
        );
    }

    #[test]
    fn probe_reads_context_length_as_u32_or_u64_and_none_when_absent() {
        let mut file = FakeGguf::new(3, 2);
        file.string("general.architecture", "llama");
        file.u32("llama.context_length", 8_192);
        let path = write_temp("ctx32", "ctx32.gguf", file.bytes());
        assert_eq!(probe_gguf(&path).unwrap().context_length, Some(8_192));
        cleanup(&path);

        let mut file = FakeGguf::new(3, 2);
        file.string("general.architecture", "llama");
        file.u64("llama.context_length", 131_072);
        let path = write_temp("ctx64", "ctx64.gguf", file.bytes());
        assert_eq!(probe_gguf(&path).unwrap().context_length, Some(131_072));
        cleanup(&path);

        let mut file = FakeGguf::new(3, 2);
        file.string("general.architecture", "llama");
        file.u64("llama.context_length", u64::MAX);
        let path = write_temp("ctxhuge", "ctxhuge.gguf", file.bytes());
        assert_eq!(probe_gguf(&path).unwrap().context_length, None);
        cleanup(&path);

        let mut file = FakeGguf::new(3, 1);
        file.string("general.architecture", "llama");
        let path = write_temp("noctx", "noctx.gguf", file.bytes());
        assert_eq!(probe_gguf(&path).unwrap().context_length, None);
        cleanup(&path);
    }

    #[test]
    fn probe_rejects_corrupt_magic() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"NOPE");
        push_u32(&mut bytes, 3);
        push_u64(&mut bytes, 0);
        push_u64(&mut bytes, 0);

        let path = write_temp("corrupt", "bad.gguf", &bytes);
        let err = probe_gguf(&path).expect_err("bad magic must fail");
        assert!(matches!(err, EstimateError::InvalidGguf(_)), "got {err:?}");
        assert!(err.to_string().contains("magic"), "message: {err}");
        cleanup(&path);
    }

    #[test]
    fn kv_heads_fall_back_to_the_total_head_count() {
        let mut file = FakeGguf::new(3, 5);
        file.string("general.architecture", "llama");
        file.u32("llama.block_count", 12);
        file.u32("llama.embedding_length", 768);
        file.u32("llama.attention.head_count", 12);
        file.u32_array("llama.rope.dimension_sections", &[0, 0, 0, 0]);

        let path = write_temp("fallback", "mha.gguf", file.bytes());
        let facts = probe_gguf(&path).expect("MHA metadata");
        assert_eq!(facts.n_kv_heads, 12);
        assert_eq!(facts.embedding_length / 12, 64);
        cleanup(&path);
    }

    #[test]
    fn file_probe_warns_on_catalog_mismatch_and_file_wins() {
        let mut file = FakeGguf::new(3, 5);
        file.string("general.architecture", "llama");
        file.u32("llama.block_count", 36);
        file.u32("llama.embedding_length", 4096);
        file.u32("llama.attention.head_count", 32);
        file.u32("llama.attention.head_count_kv", 8);

        let path = write_temp("catalog", "llama-3.1-8b.gguf", file.bytes());
        let probe = probe_gguf_file(&path).expect("valid GGUF header");

        assert_eq!(probe.catalog.map(|entry| entry.name), Some("llama-3.1-8b"));
        assert_eq!(
            probe.warning.as_deref(),
            Some("catalog says 32 layers, file has 36")
        );
        // No `general.parameter_count`: the catalog supplies the params.
        assert_eq!(probe.params(), Some(8_030_000_000));
        // The file shape wins over the catalog shape.
        let arch = probe.arch.expect("file arch");
        assert_eq!((arch.n_layer, arch.n_kv_heads, arch.head_dim), (36, 8, 128));
        cleanup(&path);
    }

    #[test]
    fn minimal_header_without_head_or_param_keys_still_parses() {
        // The smallest useful header: architecture + layer/embedding shape.
        // Missing optional keys become 0 and disable the KV shape instead of
        // failing the probe.
        let mut file = FakeGguf::new(3, 3);
        file.string("general.architecture", "llama");
        file.u32("llama.block_count", 12);
        file.u32("llama.embedding_length", 768);

        let path = write_temp("minimal", "minimal.gguf", file.bytes());
        let facts = probe_gguf(&path).expect("minimal header should parse");
        assert_eq!(facts.block_count, 12);
        assert_eq!(facts.embedding_length, 768);
        assert_eq!(facts.n_kv_heads, 0);
        assert_eq!(facts.param_estimate, 0);

        let probe = probe_gguf_file(&path).expect("probe with catalog check");
        assert_eq!(probe.arch, None);
        assert_eq!(probe.params(), None);
        cleanup(&path);
    }

    #[test]
    fn file_param_count_wins_over_the_catalog() {
        let mut file = FakeGguf::new(3, 6);
        file.string("general.architecture", "llama");
        file.u32("llama.block_count", 32);
        file.u32("llama.embedding_length", 4096);
        file.u32("llama.attention.head_count", 32);
        file.u32("llama.attention.head_count_kv", 8);
        file.u64("general.parameter_count", 8_000_000_000);

        let path = write_temp("params", "llama-3.1-8b.gguf", file.bytes());
        let probe = probe_gguf_file(&path).expect("valid GGUF header");
        // The file's own count wins over the catalog's 8.03B, and the matching
        // shape produces no warning.
        assert_eq!(probe.params(), Some(8_000_000_000));
        assert_eq!(probe.warning, None);
        cleanup(&path);
    }

    #[test]
    fn probe_rejects_unsupported_versions_and_missing_architecture() {
        let mut old = FakeGguf::new(1, 0);
        old.string("general.architecture", "llama");
        let path = write_temp("version", "old.gguf", old.bytes());
        let err = probe_gguf(&path).expect_err("version 1 is not supported");
        assert!(err.to_string().contains("version"), "message: {err}");
        cleanup(&path);

        let mut no_arch = FakeGguf::new(3, 1);
        no_arch.u32("llama.block_count", 30);
        let path = write_temp("no-arch", "no-arch.gguf", no_arch.bytes());
        let err = probe_gguf(&path).expect_err("architecture is required");
        assert!(
            err.to_string().contains("general.architecture"),
            "message: {err}"
        );
        cleanup(&path);
    }

    #[test]
    fn truncated_metadata_still_returns_the_facts_already_seen() {
        // Claim more entries than the file contains: the walk hits the end of
        // the buffer after the facts, which is the normal tokenizer-array case.
        let mut file = FakeGguf::new(3, 11);
        file.string("general.architecture", "llama");
        file.u32("llama.block_count", 30);
        file.u32("llama.embedding_length", 576);
        file.u32("llama.attention.head_count", 9);
        file.u32("llama.attention.head_count_kv", 3);
        // Present count keeps the probe from needing the (unreachable) table.
        file.u64("general.parameter_count", 1);

        let path = write_temp("truncated", "truncated.gguf", file.bytes());
        let facts = probe_gguf(&path).expect("facts before the truncation");
        assert_eq!(facts.block_count, 30);
        assert_eq!(facts.n_kv_heads, 3);
        cleanup(&path);
    }
}
