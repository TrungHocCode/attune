//! Eval result documents (`attune-eval-result/1`), saving, loading and compare.
//!
//! One file records everything needed to interpret a score later: the eval
//! version and size, the thinking mode requested and observed, the exact model
//! file and quant, the llama.cpp tag and device, and the per-benchmark and
//! per-question records. Results across eval versions are not comparable.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::{Benchmark, EvalError, Size};

/// Schema stamped on every result document.
pub const RESULT_SCHEMA: &str = "attune-eval-result/1";

/// The setup one result was measured on.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunMeta {
    /// Profile name the run used.
    pub profile_name: String,
    /// Model file the profile loaded.
    pub model_file: String,
    /// Weight format (`q4_k_m`, `q8_0`, ...).
    pub quant: String,
    /// Total parameter count, when the GGUF header or catalog knows it.
    pub params: Option<u64>,
    /// llama.cpp release tag, when known.
    pub llama_tag: Option<String>,
    /// Human device label (`CPU`, `GPU (vulkan, Vulkan1 ...)`).
    pub device: String,
}

/// One benchmark's outcome.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchResult {
    /// Which benchmark this block scores.
    pub benchmark: Benchmark,
    /// Questions answered (including request failures).
    pub n: usize,
    /// Questions answered correctly.
    pub correct: usize,
    /// Accuracy as a percentage (`correct / n * 100`).
    pub accuracy: f64,
    /// Mean generated tokens per answer (reasoning included).
    pub mean_tokens: f64,
    /// Mean decode speed reported by llama-server, tokens per second.
    pub tokens_per_s: f64,
    /// Wall-clock seconds this benchmark took.
    pub seconds: f64,
    /// One record per question, in dataset order.
    pub questions: Vec<QuestionRecord>,
}

/// One question's outcome, kept so a run can be re-scored later.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuestionRecord {
    /// Dataset row id, e.g. `mmlu_pro-2736`.
    pub id: String,
    /// The answer extracted from the reply; `None` when none was found.
    pub extracted: Option<String>,
    /// Whether the extracted answer matched the gold answer.
    pub correct: bool,
    /// Generated tokens for this answer.
    pub tokens: u64,
}

/// One complete eval run, as written to `~/.attune/evals/<stamp>-<profile>.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalResult {
    /// Always [`RESULT_SCHEMA`].
    pub schema: String,
    /// Question-set version, e.g. `attune-eval/1`.
    pub eval_version: String,
    /// Quick or Standard.
    pub size: Size,
    /// Whether thinking was requested for this run.
    pub thinking_requested: bool,
    /// Whether any completion returned reasoning text.
    pub thinking_observed: bool,
    /// True when the run stopped early (Ctrl+C or ten consecutive failures).
    pub partial: bool,
    /// Run start time as a Unix epoch second (also the file-name stamp).
    pub started_at: u64,
    /// The setup the run measured.
    pub meta: RunMeta,
    /// Benchmarks actually run, in run order.
    pub benchmarks: Vec<BenchResult>,
}

/// Results read from a directory plus the files that were skipped.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LoadedResults {
    /// Parsed result documents.
    pub results: Vec<EvalResult>,
    /// Human-readable notes about files that could not be read.
    pub warnings: Vec<String>,
}

/// Newest result per `(model_file, quant, thinking_requested, size)`.
pub fn latest_per_setup(results: &[EvalResult]) -> Vec<&EvalResult> {
    let mut newest: Vec<&EvalResult> = Vec::new();
    for result in results {
        match newest
            .iter_mut()
            .find(|existing| same_setup(existing, result))
        {
            Some(existing) => {
                if result.started_at >= existing.started_at {
                    *existing = result;
                }
            }
            None => newest.push(result),
        }
    }
    newest.sort_by(|a, b| {
        b.started_at
            .cmp(&a.started_at)
            .then_with(|| a.meta.model_file.cmp(&b.meta.model_file))
            .then_with(|| a.meta.quant.cmp(&b.meta.quant))
    });
    newest
}

fn same_setup(a: &EvalResult, b: &EvalResult) -> bool {
    a.meta.model_file == b.meta.model_file
        && a.meta.quant == b.meta.quant
        && a.thinking_requested == b.thinking_requested
        && a.size == b.size
}

/// Write `result` to `dir`, creating it. Returns the file that was written.
///
/// The name is `<UTC yyyymmddThhmmssZ>-<profile>.json`, matching the spec, so
/// files sort chronologically at a glance.
pub fn save_result(dir: &Path, result: &EvalResult) -> Result<PathBuf, EvalError> {
    std::fs::create_dir_all(dir).map_err(|source| EvalError::Io {
        path: dir.display().to_string(),
        source,
    })?;
    let path = dir.join(format!(
        "{}-{}.json",
        filename_stamp(result.started_at),
        profile_slug(&result.meta.profile_name)
    ));
    let document = serde_json::to_string_pretty(result)?;
    std::fs::write(&path, document).map_err(|source| EvalError::Io {
        path: path.display().to_string(),
        source,
    })?;
    Ok(path)
}

/// Load every `*.json` result in `dir`, skipping files that are not valid
/// `attune-eval-result/1` documents.
pub fn load_results(dir: &Path) -> Result<Vec<EvalResult>, EvalError> {
    Ok(load_results_with_warnings(dir)?.results)
}

/// [`load_results`], also returning a note for every skipped file.
pub fn load_results_with_warnings(dir: &Path) -> Result<LoadedResults, EvalError> {
    let mut loaded = LoadedResults::default();
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(loaded),
        Err(source) => {
            return Err(EvalError::Io {
                path: dir.display().to_string(),
                source,
            });
        }
    };
    for entry in entries {
        let entry = entry.map_err(|source| EvalError::Io {
            path: dir.display().to_string(),
            source,
        })?;
        let path = entry.path();
        let is_json = path
            .extension()
            .and_then(std::ffi::OsStr::to_str)
            .is_some_and(|extension| extension.eq_ignore_ascii_case("json"));
        if !path.is_file() || !is_json {
            continue;
        }
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(error) => {
                loaded
                    .warnings
                    .push(format!("skipping {}: {error}", path.display()));
                continue;
            }
        };
        match serde_json::from_str::<EvalResult>(&text) {
            Ok(result) if result.schema == RESULT_SCHEMA => loaded.results.push(result),
            Ok(result) => loaded.warnings.push(format!(
                "skipping {}: schema `{}` is not `{RESULT_SCHEMA}`",
                path.display(),
                result.schema
            )),
            Err(error) => loaded
                .warnings
                .push(format!("skipping {}: {error}", path.display())),
        }
    }
    loaded.results.sort_by_key(|result| result.started_at);
    Ok(loaded)
}

/// `YYYY-MM-DD HH:MM UTC` for a Unix epoch second, without a time crate.
pub fn utc_datetime(unix_secs: u64) -> String {
    let (year, month, day, hour, minute, _second) = utc_parts(unix_secs);
    format!("{year:04}-{month:02}-{day:02} {hour:02}:{minute:02} UTC")
}

/// `<UTC yyyymmddThhmmssZ>`, the result file-name stamp.
fn filename_stamp(unix_secs: u64) -> String {
    let (year, month, day, hour, minute, second) = utc_parts(unix_secs);
    format!("{year:04}{month:02}{day:02}T{hour:02}{minute:02}{second:02}Z")
}

/// Split a Unix epoch second into UTC fields.
///
/// Gregorian conversion by Howard Hinnant's `civil_from_days`, so no time
/// crate is needed and the arithmetic is the same on every platform.
fn utc_parts(unix_secs: u64) -> (i64, u32, u32, u32, u32, u32) {
    let days = (unix_secs / 86_400) as i64;
    let seconds = unix_secs % 86_400;
    let (year, month, day) = civil_from_days(days);
    let hour = (seconds / 3_600) as u32;
    let minute = (seconds % 3_600 / 60) as u32;
    let second = (seconds % 60) as u32;
    (year, month, day, hour, minute, second)
}

fn civil_from_days(days: i64) -> (i64, u32, u32) {
    // Shift the epoch to 0000-03-01, where leap years end the year.
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let day_of_era = (z - era * 146_097) as u64;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let year = year_of_era as i64 + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_prime = (5 * day_of_year + 2) / 153;
    let day = (day_of_year - (153 * month_prime + 2) / 5 + 1) as u32;
    let month = if month_prime < 10 {
        month_prime + 3
    } else {
        month_prime - 9
    } as u32;
    (if month <= 2 { year + 1 } else { year }, month, day)
}

/// Safe file-name component for a profile name.
fn profile_slug(name: &str) -> String {
    let slug: String = name
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '.') {
                character
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = slug.trim_matches('-');
    if trimmed.is_empty() {
        "profile".to_string()
    } else {
        trimmed.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta(profile: &str, model: &str, quant: &str) -> RunMeta {
        RunMeta {
            profile_name: profile.to_string(),
            model_file: model.to_string(),
            quant: quant.to_string(),
            params: Some(8_000_000_000),
            llama_tag: Some("b12845".to_string()),
            device: "CPU".to_string(),
        }
    }

    fn result(profile: &str, model: &str, quant: &str, started_at: u64) -> EvalResult {
        EvalResult {
            schema: RESULT_SCHEMA.to_string(),
            eval_version: crate::EVAL_VERSION.to_string(),
            size: Size::Quick,
            thinking_requested: false,
            thinking_observed: false,
            partial: false,
            started_at,
            meta: meta(profile, model, quant),
            benchmarks: Vec::new(),
        }
    }

    fn temp_dir(tag: &str) -> PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "attune-eval-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        dir
    }

    #[test]
    fn utc_timestamps_are_stable() {
        assert_eq!(utc_datetime(0), "1970-01-01 00:00 UTC");
        assert_eq!(utc_datetime(1_700_000_000), "2023-11-14 22:13 UTC");
    }

    #[test]
    fn save_writes_a_stamped_profile_file() {
        let dir = temp_dir("save");
        let saved =
            save_result(&dir, &result("qwen3-8b", "~/models/m.gguf", "q4_k_m", 0)).expect("save");
        assert_eq!(
            saved.file_name().and_then(|name| name.to_str()),
            Some("19700101T000000Z-qwen3-8b.json")
        );
        let loaded = load_results(&dir).expect("load");
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].meta.profile_name, "qwen3-8b");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_sanitises_the_profile_name() {
        let dir = temp_dir("slug");
        let saved = save_result(
            &dir,
            &result("Qwen/3 8B", "m.gguf", "q4_k_m", 1_700_000_000),
        )
        .expect("save");
        assert_eq!(
            saved.file_name().and_then(|name| name.to_str()),
            Some("20231114T221320Z-Qwen-3-8B.json")
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_skips_bad_files_and_missing_directories() {
        let dir = temp_dir("skip");
        std::fs::write(dir.join("broken.json"), "{not json").expect("write broken");
        std::fs::write(dir.join("other.json"), r#"{"schema":"something-else"}"#)
            .expect("write other");
        std::fs::write(dir.join("notes.txt"), "not a result").expect("write text");
        save_result(&dir, &result("ok", "m.gguf", "q4_k_m", 0)).expect("save");

        let loaded = load_results_with_warnings(&dir).expect("load");
        assert_eq!(loaded.results.len(), 1);
        assert_eq!(loaded.warnings.len(), 2, "{:?}", loaded.warnings);

        let missing = dir.join("absent");
        assert!(load_results(&missing).expect("missing dir").is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn latest_per_setup_keeps_the_newest_run_per_key() {
        let results = vec![
            result("p", "a.gguf", "q4_k_m", 10),
            result("p", "a.gguf", "q4_k_m", 20),
            result("p", "a.gguf", "q8_0", 30),
            {
                let mut other = result("p", "a.gguf", "q4_k_m", 40);
                other.thinking_requested = true;
                other
            },
            {
                let mut other = result("p", "a.gguf", "q4_k_m", 50);
                other.size = Size::Standard;
                other
            },
        ];
        let latest = latest_per_setup(&results);
        assert_eq!(latest.len(), 4);
        assert_eq!(latest[0].started_at, 50);
        assert_eq!(latest[1].started_at, 40);
        assert_eq!(latest[2].started_at, 30);
        assert_eq!(latest[3].started_at, 20);
        assert!(latest_per_setup(&[]).is_empty());
    }

    #[test]
    fn a_result_round_trips_through_json() {
        let original = result("p", "m.gguf", "q4_k_m", 1_700_000_000);
        let text = serde_json::to_string(&original).expect("serialize");
        let parsed: EvalResult = serde_json::from_str(&text).expect("parse");
        assert_eq!(parsed, original);
    }
}
