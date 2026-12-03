//! `attune tune` without `--model`: recommend catalog models that suit this
//! machine (M6). Measurement mirrors `tune`; ranking is the pure
//! [`attune_tune::recommend`]; this module only renders it.

use std::fmt::Write as _;
use std::path::Path;

use anyhow::{anyhow, Result};
use attune_estimate::model::registry::{load_catalog, Catalog};
use attune_estimate::model::scores::builtin_scores;
use attune_estimate::{HwInputs, Quant};
use attune_profile::Profile;
use attune_tune::recommend::{recommend, RecommendOptions, RecommendRow, Verdict};
use attune_tune::{Device, GpuTarget};

/// Context the KV cache is sized at for recommendations.
const RECOMMEND_CTX: u32 = 4096;
const PROMPT_TOKENS: u64 = 512;
const GEN_TOKENS: u64 = 128;
/// Non-pick rows shown per tier without `--all`.
const EXTRA_PER_TIER: usize = 2;
/// Why a score is not a fair head-to-head: each publisher ran its own setup.
pub const SCORES_FOOTER: &str = "Scores are reported by each publisher for the full-precision model; test setups differ, so treat small gaps as noise.";
/// Explains the `*` after a measured Speed cell.
pub const MEASURED_FOOTER: &str = "* measured in your own chats with a saved profile";

/// Parse `--max-ram` (`4G`, `4GB`, `512M`; decimal units).
pub fn parse_size(input: &str) -> Result<f64> {
    let text = input.trim().to_ascii_lowercase();
    let text = text.strip_suffix('b').unwrap_or(&text);
    let (number, scale) = match text.chars().last() {
        Some('g') => (&text[..text.len() - 1], 1e9),
        Some('m') => (&text[..text.len() - 1], 1e6),
        _ => (text, 1.0),
    };
    let value: f64 = number
        .trim()
        .parse()
        .map_err(|_| anyhow!("invalid size `{input}`; use e.g. 4G or 512M"))?;
    if !value.is_finite() || value <= 0.0 {
        return Err(anyhow!("size `{input}` must be > 0"));
    }
    Ok(value * scale)
}

/// Rank the catalog against `max_ram` when given, else available RAM, judging
/// each model on the requested device.
pub fn recommend_report(
    catalog: &Catalog,
    hw: HwInputs,
    avail_bytes: f64,
    max_ram: Option<f64>,
    min_params: Option<u64>,
    device: Device,
    gpu: Option<&GpuTarget>,
) -> Vec<RecommendRow> {
    let opts = RecommendOptions {
        budget_bytes: max_ram.unwrap_or(avail_bytes),
        n_ctx: RECOMMEND_CTX,
        prompt_tokens: PROMPT_TOKENS,
        gen_tokens: GEN_TOKENS,
        device,
        gpu: gpu.cloned(),
        min_params: min_params.unwrap_or(0),
    };
    recommend(&catalog.models, hw, &opts)
}

/// The newest measured decode rate for `row` from the user's saved profiles.
///
/// A profile matches only when it was measured for the same catalog file
/// (same model id + quant) and on the same device path: a GPU run
/// (`n_gpu_layers > 0`) is not comparable with a CPU-row prediction and vice
/// versa. Profiles without a measurement never match.
fn measured_for(
    row: &RecommendRow,
    catalog: &Catalog,
    profiles: &[(std::path::PathBuf, Profile)],
) -> Option<f64> {
    let catalog_file = catalog.find(&row.model_id).ok()?.file_for(row.quant)?;
    let catalog_name = Path::new(&catalog_file.file).file_name()?.to_str()?;
    let row_on_gpu = row.gpu_layers.is_some();
    profiles
        .iter()
        .filter_map(|(_, profile)| {
            let source = profile.model.source.as_ref()?;
            let source_name = Path::new(&source.file).file_name()?.to_str()?;
            if source_name != catalog_name {
                return None;
            }
            if (profile.load_config.n_gpu_layers > 0) != row_on_gpu {
                return None;
            }
            let measured = profile.measured_performance.as_ref()?;
            Some((measured.measured_at, measured.tok_s))
        })
        .max_by_key(|(measured_at, _)| *measured_at)
        .map(|(_, tok_s)| tok_s)
}

fn gb(bytes: f64) -> String {
    format!("{:.1} GB", bytes / 1e9)
}

fn fit_label(verdict: Verdict) -> String {
    match verdict {
        Verdict::Fits => "✅".to_string(),
        Verdict::Tight => "⚠ tight".to_string(),
        Verdict::NeedsMore { short_bytes } => format!("❌ needs {} more", gb(short_bytes as f64)),
        Verdict::DoesNotFitVram => "❌ doesn't fit VRAM".to_string(),
        Verdict::Unknown => "unknown".to_string(),
    }
}

/// The `Runs on` cell: `CPU`, `GPU`, or `GPU+CPU <g>/<n>` for a split, where
/// `n` is the offloadable layer count (`n_layers + 1`: llama.cpp can also
/// offload the output layer, so a full offload reads `37/37`).
fn runs_on(row: &RecommendRow) -> String {
    match row.device.as_str() {
        "gpu" => match row.gpu_layers {
            Some(_) => "GPU".to_string(),
            // `--device gpu` asked for a GPU but not one layer fit VRAM.
            None => "-".to_string(),
        },
        "gpu+cpu" => match (row.gpu_layers, row.n_layers) {
            (Some(layers), Some(total)) => format!("GPU+CPU {layers}/{total}"),
            (Some(layers), None) => format!("GPU+CPU {layers}"),
            _ => "GPU+CPU".to_string(),
        },
        _ => "CPU".to_string(),
    }
}

/// The `MMLU-Pro` cell: one decimal, or `—` when the publisher reported no
/// MMLU-Pro score (scores are shown, never guessed).
fn mmlu_pro_cell(row: &RecommendRow) -> String {
    row.reported_scores
        .as_ref()
        .and_then(|scores| scores.mmlu_pro.as_ref())
        .map_or_else(|| "—".to_string(), |score| format!("{:.1}", score.value))
}

/// Column width for the model name; longer names are truncated so one long
/// catalog label cannot push every other column out of alignment.
const MODEL_COL: usize = 26;

/// Truncate or pad a model name to [`MODEL_COL`] characters. ASCII `...`
/// keeps redirected output readable (no terminal-dependent glyphs).
fn model_cell(display: &str) -> String {
    let len = display.chars().count();
    if len <= MODEL_COL {
        format!("{display:<MODEL_COL$}")
    } else {
        let mut short: String = display.chars().take(MODEL_COL - 3).collect();
        short.push_str("...");
        short
    }
}

/// The human table, footer included.
///
/// `catalog` is the full origin label (`cached 2026-11-27`), and `free_now`
/// says whether `budget_bytes` is live free RAM rather than a `--max-ram`
/// budget.
#[allow(clippy::too_many_arguments)]
pub fn render_recommend(
    rows: &[RecommendRow],
    hw: HwInputs,
    budget_bytes: f64,
    free_now: bool,
    catalog: &str,
    all: bool,
    gpu: Option<&GpuTarget>,
) -> String {
    let mut out = String::new();
    let mut machine = format!(
        "Machine: RAM {:.1} GB/s, {} for models{} · catalog {catalog}",
        hw.bw_gbps,
        gb(budget_bytes),
        if free_now {
            format!(" {}", super::free_now_label())
        } else {
            String::new()
        },
    );
    let _ = write!(machine, " · {}", super::engine_label());
    if let Some(gpu) = gpu.filter(|_| rows.iter().any(|row| row.gpu_layers.is_some())) {
        let _ = write!(
            machine,
            " · GPU {} {:.1} GB",
            gpu.name,
            gpu.vram_free_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }
    let _ = writeln!(out, "{machine}\n");
    let _ = writeln!(
        out,
        "  {:<MODEL_COL$} {:<7} {:>9} {:>8} {:>10} {:>12} {:>9}  {:<14} Fit",
        "Model", "Quant", "Download", "RAM", "Speed", "First reply", "MMLU-Pro", "Runs on",
    );
    let mut shown_per_tier = [0_usize; 4];
    let mut any_measured_shown = false;
    for row in rows {
        let slot = &mut shown_per_tier[row.tier as usize];
        if !all && !row.pick {
            if *slot >= EXTRA_PER_TIER {
                continue;
            }
            *slot += 1;
        }
        let mark = if row.star {
            '★'
        } else if row.pick {
            '•'
        } else {
            ' '
        };
        // The `*` (or its alignment space) sits inside the Speed cell so every
        // later column lines up whether or not this row has a measurement.
        let (speed, star) = match row.measured_decode_tps {
            Some(tok_s) => {
                any_measured_shown = true;
                (tok_s, '*')
            }
            None => (row.decode_tps, ' '),
        };
        let _ = writeln!(
            out,
            "{mark} {} {:<7} {:>9} {:>8} {:>6.1} tok/s{star} {:>10.1} s {:>9}  {:<14} {}",
            model_cell(&row.display),
            row.quant.as_str(),
            gb(row.download_bytes as f64),
            gb(row.ram_bytes as f64),
            speed,
            row.ttft_ms / 1000.0,
            mmlu_pro_cell(row),
            runs_on(row),
            fit_label(row.verdict),
        );
    }
    let _ = writeln!(out);
    if any_measured_shown {
        let _ = writeln!(out, "{MEASURED_FOOTER}");
    }
    let _ = writeln!(out, "{SCORES_FOOTER}");
    let _ = writeln!(out);
    match rows.iter().find(|r| r.star) {
        Some(star) => {
            let mut hint = format!("Next: attune run {}", star.model_id);
            if star.quant != Quant::Q4_K_M {
                hint.push_str(" --quant ");
                hint.push_str(star.quant.as_str());
            }
            let _ = writeln!(out, "{hint}");
        }
        None => {
            let smallest = rows.iter().map(|r| r.ram_bytes).min().unwrap_or(0) as f64;
            let _ = writeln!(
                out,
                "Nothing fits comfortably in {}: the smallest model needs {}. Close apps or pass --max-ram.",
                gb(budget_bytes),
                gb(smallest)
            );
        }
    }
    let _ = writeln!(
        out,
        "★ recommended · • best of its size · speed is limited by memory bandwidth, so smaller files are faster.\nPredictions are uncalibrated (about ±25%); real chat usually runs 10–15% below the predicted speed. `attune bench --model <file> --save` then `--calibrate` tightens them."
    );
    if rows.iter().any(|row| row.gpu_layers.is_some()) {
        let _ = writeln!(
            out,
            "GPU rows: `attune bench --device gpu --model <file> --save`, then `--calibrate` fits the VRAM path."
        );
    }
    if !all {
        let _ = writeln!(out, "--all shows every model and quant.");
    }
    out
}

/// Recommend mode entry point, called by `tune::run` when `--model` and
/// `--params` are both absent.
#[allow(clippy::too_many_arguments)]
pub fn run(
    hw: HwInputs,
    avail_bytes: f64,
    max_ram: Option<f64>,
    min_params: Option<u64>,
    all: bool,
    refresh_catalog: bool,
    json: bool,
    device: Device,
    gpu: Option<&GpuTarget>,
) -> Result<()> {
    let loaded = load_catalog(refresh_catalog);
    let mut rows = recommend_report(
        &loaded.catalog,
        hw,
        avail_bytes,
        max_ram,
        min_params,
        device,
        gpu,
    );
    // Display only: ranking above never sees the scores, and a model with no
    // entry keeps `None` (JSON omits it, the table shows `—`).
    let scores = builtin_scores();
    let profiles = attune_serve::profiles::saved_profiles();
    for row in &mut rows {
        row.reported_scores = scores.get(&row.model_id).cloned();
        let measured = measured_for(row, &loaded.catalog, &profiles);
        row.measured_decode_tps = measured;
    }
    if json {
        println!("{}", serde_json::to_string_pretty(&rows)?);
        return Ok(());
    }
    for warning in &loaded.warnings {
        eprintln!("warning: {warning}");
    }
    print!(
        "{}",
        render_recommend(
            &rows,
            hw,
            max_ram.unwrap_or(avail_bytes),
            max_ram.is_none(),
            &loaded.origin.label_with_date(&loaded.date),
            all,
            gpu,
        )
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use attune_estimate::model::registry::{parse_catalog, SNAPSHOT};
    use attune_estimate::model::scores::{ModelScores, Score};
    use attune_estimate::Quant;
    use attune_profile::MeasuredPerformance;
    use attune_tune::recommend::Tier;

    fn hw() -> HwInputs {
        HwInputs {
            bw_gbps: 32.0,
            flops_gflops: 563.0,
            int8_gops: Some(1700.0),
        }
    }

    fn snapshot() -> attune_estimate::model::registry::Catalog {
        parse_catalog(SNAPSHOT).expect("snapshot")
    }

    #[test]
    fn parse_size_accepts_g_m_and_gb() {
        assert_eq!(parse_size("2G").expect("2G"), 2e9);
        assert_eq!(parse_size("4GB").expect("4GB"), 4e9);
        assert_eq!(parse_size("512m").expect("512m"), 512e6);
        assert_eq!(parse_size("1.5g").expect("1.5g"), 1.5e9);
        assert!(parse_size("lots").is_err());
        assert!(parse_size("0G").is_err());
    }

    #[test]
    fn tune_without_model_prints_recommend_table() {
        let rows = recommend_report(&snapshot(), hw(), 9e9, None, None, Device::Cpu, None);
        let text = render_recommend(
            &rows,
            hw(),
            9e9,
            true,
            "built-in, offline 2026-11-26",
            false,
            None,
        );
        assert!(text.contains("Model"), "{text}");
        assert!(text.contains("Fit"), "{text}");
        assert!(text.lines().any(|line| line.starts_with('★')), "{text}");
        assert!(text.contains("Next: attune run"), "{text}");
        assert!(text.contains("uncalibrated"), "{text}");
        assert!(
            text.contains("real chat usually runs 10–15% below the predicted speed"),
            "{text}"
        );
        assert!(
            text.contains("catalog built-in, offline 2026-11-26"),
            "{text}"
        );
        assert!(text.contains("for models (free now)"), "{text}");
    }

    #[test]
    fn max_ram_budget_is_not_labelled_free_now() {
        let rows = recommend_report(&snapshot(), hw(), 64e9, Some(4e9), None, Device::Cpu, None);
        let text = render_recommend(&rows, hw(), 4e9, false, "cached 2026-11-26", false, None);
        assert!(text.contains("4.0 GB for models ·"), "{text}");
        assert!(!text.contains("(free now)"), "{text}");
    }

    #[test]
    fn long_model_names_are_truncated_to_the_column() {
        let mut row = row_for("cpu", None, Some(32));
        row.display = "Ministral 3 14B Reasoning 2512 (extremely long label)".to_string();
        let text = render_recommend(&[row], hw(), 6e9, true, "cached 2026-11-26", true, None);
        let data = text
            .lines()
            .find(|line| line.contains(" tok/s"))
            .expect("data row");
        assert!(data.contains("..."), "{data}");
        assert!(!data.contains("extremely long label"), "{data}");
        // Skip the marker + space; the name cell is exactly MODEL_COL chars,
        // so every row's later columns start at the same offset.
        let name: String = data.chars().skip(2).take(MODEL_COL).collect();
        assert_eq!(name.chars().count(), MODEL_COL, "{data}");
        assert!(name.ends_with("..."), "{data}");
    }

    #[test]
    fn gpu_rows_add_the_gpu_calibration_path() {
        let rows = [row_for("gpu", Some(37), Some(37))];
        let text = render_recommend(&rows, hw(), 6e9, true, "cached 2026-11-26", true, None);
        assert!(text.contains("--device gpu"), "{text}");
        assert!(text.contains("then `--calibrate`"), "{text}");

        let cpu = render_recommend(
            &[row_for("cpu", None, Some(32))],
            hw(),
            6e9,
            true,
            "cached 2026-11-26",
            true,
            None,
        );
        assert!(!cpu.contains("--device gpu"), "{cpu}");
    }

    #[test]
    fn min_params_hides_smaller_tiers_before_starring() {
        let catalog = snapshot();
        let all = recommend_report(&catalog, hw(), 64e9, None, None, Device::Cpu, None);
        let floor = 3_000_000_000;
        let filtered = recommend_report(&catalog, hw(), 64e9, None, Some(floor), Device::Cpu, None);
        assert!(
            filtered.iter().all(|row| catalog
                .find(&row.model_id)
                .is_ok_and(|model| model.params >= floor)),
            "a row below the floor survived"
        );
        assert!(filtered.len() < all.len());
        assert!(filtered.iter().any(|row| row.star));
        let text = render_recommend(&filtered, hw(), 64e9, true, "cached 2026-11-26", true, None);
        assert!(text.contains("llama.cpp"), "{text}");
    }

    #[test]
    fn max_ram_overrides_available() {
        let catalog = snapshot();
        let free = recommend_report(&catalog, hw(), 64e9, None, None, Device::Cpu, None);
        let capped = recommend_report(&catalog, hw(), 64e9, Some(2e9), None, Device::Cpu, None);
        let id = "qwen3-4b-instruct-2507";
        let row = |rows: &[RecommendRow]| {
            rows.iter()
                .find(|r| r.model_id == id && r.quant == Quant::Q4_K_M)
                .cloned()
                .expect("row")
        };
        assert_eq!(row(&free).verdict, Verdict::Fits);
        let Verdict::NeedsMore { short_bytes } = row(&capped).verdict else {
            panic!("{:?}", row(&capped).verdict)
        };
        let text = render_recommend(&capped, hw(), 2e9, false, "cached 2026-11-26", true, None);
        let shown = format!("needs {:.1} GB more", short_bytes as f64 / 1e9);
        assert!(text.contains(&shown), "{shown}\n{text}");
    }

    #[test]
    fn default_table_shows_picks_plus_two_per_tier() {
        let rows = recommend_report(&snapshot(), hw(), 64e9, None, None, Device::Cpu, None);
        let body = |all: bool| {
            render_recommend(&rows, hw(), 64e9, true, "cached 2026-11-26", all, None)
                .lines()
                .filter(|line| line.contains(" tok/s"))
                .count()
        };
        assert_eq!(body(true), rows.len());
        let expected: usize = [Tier::Tiny, Tier::Small, Tier::Medium, Tier::Large]
            .iter()
            .map(|&tier| {
                let picks = rows.iter().filter(|r| r.tier == tier && r.pick).count();
                let rest = rows.iter().filter(|r| r.tier == tier && !r.pick).count();
                picks + rest.min(2)
            })
            .sum();
        assert_eq!(body(false), expected);
        assert!(body(false) < body(true));
    }

    #[test]
    fn next_hint_uses_run_and_names_a_non_default_quant() {
        fn row(quant: Quant) -> RecommendRow {
            RecommendRow {
                model_id: "qwen3-4b-instruct-2507".to_string(),
                display: "Qwen/Qwen3 4B".to_string(),
                quant,
                download_bytes: 2_500_000_000,
                ram_bytes: 3_000_000_000,
                decode_tps: 20.0,
                ttft_ms: 500.0,
                verdict: Verdict::Fits,
                tier: Tier::Small,
                pick: true,
                star: true,
                device: "cpu".to_string(),
                gpu_layers: None,
                n_layers: None,
                active_params: None,
                reported_scores: None,
                measured_decode_tps: None,
            }
        }

        let default = render_recommend(
            &[row(Quant::Q4_K_M)],
            hw(),
            9e9,
            true,
            "cached 2026-11-26",
            false,
            None,
        );
        assert!(
            default.contains("Next: attune run qwen3-4b-instruct-2507\n"),
            "{default}"
        );

        let q8 = render_recommend(
            &[row(Quant::Q8_0)],
            hw(),
            9e9,
            true,
            "cached 2026-11-26",
            false,
            None,
        );
        assert!(
            q8.contains("Next: attune run qwen3-4b-instruct-2507 --quant q8_0"),
            "{q8}"
        );
    }

    #[test]
    fn nothing_fits_says_how_much_to_free() {
        let rows = recommend_report(&snapshot(), hw(), 0.05e9, None, None, Device::Cpu, None);
        let text = render_recommend(&rows, hw(), 0.05e9, true, "cached 2026-11-26", false, None);
        assert!(!text.contains("Next: attune tune --model"), "{text}");
        assert!(text.contains("Nothing fits"), "{text}");
    }

    fn row_for(device: &str, gpu_layers: Option<u32>, n_layers: Option<u32>) -> RecommendRow {
        RecommendRow {
            model_id: "qwen3-4b-instruct-2507".to_string(),
            display: "Qwen/Qwen3 4B".to_string(),
            quant: Quant::Q4_K_M,
            download_bytes: 2_500_000_000,
            ram_bytes: 3_000_000_000,
            decode_tps: 20.0,
            ttft_ms: 500.0,
            verdict: Verdict::Fits,
            tier: Tier::Small,
            pick: true,
            star: true,
            device: device.to_string(),
            gpu_layers,
            n_layers,
            active_params: None,
            reported_scores: None,
            measured_decode_tps: None,
        }
    }

    #[test]
    fn runs_on_column_and_header_name_the_gpu_when_used() {
        let gpu = GpuTarget {
            name: "RTX 4050 Laptop".to_string(),
            vram_free_bytes: 5_921 * 1024 * 1024,
            vram_gbps: 163.0,
            prefill_tflops: 15.0,
            compute_buffer_bytes: None,
        };
        let rows = [
            row_for("gpu", Some(37), Some(37)),
            row_for("gpu+cpu", Some(30), Some(49)),
            row_for("cpu", None, Some(32)),
        ];
        let text = render_recommend(
            &rows,
            hw(),
            6e9,
            true,
            "cached 2026-11-26",
            true,
            Some(&gpu),
        );
        assert!(text.contains("Runs on"), "{text}");
        assert!(text.contains("GPU RTX 4050 Laptop 5.8 GB"), "{text}");
        assert!(text.contains("GPU+CPU 30/49"), "{text}");
        // Full offload of all 37 layers (36 blocks + the output layer).
        assert_eq!(runs_on(&row_for("gpu", Some(37), Some(37))), "GPU");
        assert_eq!(runs_on(&row_for("gpu", None, Some(37))), "-");
    }

    #[test]
    fn cpu_only_rows_never_name_a_gpu() {
        let gpu = GpuTarget {
            name: "RTX 4050 Laptop".to_string(),
            vram_free_bytes: 5_921 * 1024 * 1024,
            vram_gbps: 163.0,
            prefill_tflops: 15.0,
            compute_buffer_bytes: None,
        };
        let text = render_recommend(
            &[row_for("cpu", None, Some(32))],
            hw(),
            6e9,
            true,
            "cached 2026-11-26",
            true,
            Some(&gpu),
        );
        assert!(!text.contains("GPU RTX"), "{text}");
        assert!(text.contains("CPU"), "{text}");
    }

    fn mmlu_pro(value: f64) -> ModelScores {
        ModelScores {
            mmlu_pro: Some(Score {
                value,
                source: "https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507".to_string(),
                note: None,
            }),
            ..ModelScores::default()
        }
    }

    #[test]
    fn table_shows_reported_mmlu_pro_and_dash() {
        let mut scored = row_for("cpu", None, Some(32));
        scored.display = "Scored 4B".to_string();
        scored.reported_scores = Some(mmlu_pro(69.6));
        let mut unscored = row_for("cpu", None, Some(32));
        unscored.display = "Unscored 4B".to_string();
        unscored.star = false;
        unscored.pick = false;

        let text = render_recommend(
            &[scored, unscored],
            hw(),
            9e9,
            true,
            "cached 2026-11-26",
            false,
            None,
        );
        assert!(text.contains("MMLU-Pro"), "{text}");
        assert!(text.contains("69.6"), "{text}");
        assert!(text.contains('—'), "{text}");
        assert!(text.contains(SCORES_FOOTER), "{text}");

        // The footer sits after the rows and before the hint.
        let footer = text.find(SCORES_FOOTER).expect("footer");
        let hint = text.find("Next:").expect("hint");
        let rows_at = text.rfind("69.6").expect("scored row");
        assert!(rows_at < footer && footer < hint, "{text}");
    }

    #[test]
    fn json_includes_reported_scores_only_when_present() {
        let mut scored = row_for("cpu", None, Some(32));
        scored.reported_scores = Some(mmlu_pro(69.6));
        let plain = row_for("cpu", None, Some(32));

        let json = serde_json::to_string(&[&scored, &plain]).expect("serialize");
        assert_eq!(json.matches("\"reported_scores\"").count(), 1, "{json}");
        assert!(json.contains("\"mmlu_pro\""), "{json}");
        assert!(json.contains("\"value\":69.6"), "{json}");

        let alone = serde_json::to_string(&plain).expect("serialize");
        assert!(!alone.contains("reported_scores"), "{alone}");
    }

    fn catalog_file_name() -> String {
        snapshot()
            .find("qwen3-4b-instruct-2507")
            .expect("id")
            .file_for(Quant::Q4_K_M)
            .expect("file")
            .file
            .clone()
    }

    fn saved_profile(
        name: &str,
        file: &str,
        tok_s: Option<f64>,
        measured_at: u64,
        gpu_layers: u32,
    ) -> (std::path::PathBuf, Profile) {
        let mut profile = Profile::default();
        profile.name = name.to_string();
        profile.model.source = Some(attune_profile::ModelSource {
            repo: "org/repo".to_string(),
            file: file.to_string(),
            revision: "rev".to_string(),
            sha256: "a".repeat(64),
            size: 1,
        });
        profile.load_config.n_gpu_layers = gpu_layers;
        profile.measured_performance = tok_s.map(|tok_s| MeasuredPerformance {
            tok_s,
            ttft_ms: 1.0,
            tpot_ms: 1.0,
            samples: 1,
            source: "chat".to_string(),
            measured_at,
        });
        (std::path::PathBuf::from(format!("{name}.json")), profile)
    }

    #[test]
    fn measured_for_matches_the_catalog_file_and_device_then_keeps_newest() {
        let catalog = snapshot();
        let file = catalog_file_name();
        let row = row_for("cpu", None, Some(32));
        let profiles = vec![
            saved_profile("old", &file, Some(40.0), 100, 0),
            saved_profile("newest", &file, Some(48.7), 300, 0),
            saved_profile("gpu", &file, Some(99.0), 400, 20),
            saved_profile("other-file", "other.gguf", Some(11.0), 500, 0),
            saved_profile("unmeasured", &file, None, 600, 0),
        ];
        let measured = measured_for(&row, &catalog, &profiles).expect("cpu match");
        assert!((measured - 48.7).abs() < 1e-9, "{measured}");

        // A GPU row only matches a profile that ran on the GPU path.
        let gpu_row = row_for("gpu", Some(37), Some(37));
        let measured = measured_for(&gpu_row, &catalog, &profiles).expect("gpu match");
        assert!((measured - 99.0).abs() < 1e-9, "{measured}");

        assert!(measured_for(&row, &catalog, &[]).is_none());
    }

    #[test]
    fn measured_for_ignores_a_quant_without_the_same_file() {
        let catalog = snapshot();
        let row = row_for("cpu", None, Some(32));
        // Right model, wrong file name.
        let profiles = vec![saved_profile(
            "wrong-file",
            "Qwen_Qwen3-4B-Instruct-2507-Q8_0.gguf",
            Some(30.0),
            100,
            0,
        )];
        assert!(measured_for(&row, &catalog, &profiles).is_none());
    }

    #[test]
    fn table_shows_measured_speed_with_star_and_keeps_columns_aligned() {
        let mut measured = row_for("cpu", None, Some(32));
        measured.display = "Measured 4B".to_string();
        measured.measured_decode_tps = Some(48.7);
        let mut plain = row_for("cpu", None, Some(32));
        plain.display = "Plain 4B".to_string();
        plain.pick = false;
        plain.star = false;

        let text = render_recommend(
            &[measured, plain],
            hw(),
            9e9,
            true,
            "cached 2026-11-26",
            true,
            None,
        );
        let rows: Vec<&str> = text
            .lines()
            .filter(|line| line.contains(" tok/s"))
            .collect();
        assert_eq!(rows.len(), 2, "{text}");
        assert!(rows[0].contains("48.7 tok/s*"), "{text}");
        assert!(!rows[1].contains("tok/s*"), "{text}");
        // The `*` sits inside the Speed cell, so the next column starts at the
        // same offset whether or not the row was measured.
        // Count chars, not bytes: the `★` mark is 3 bytes but one column.
        let next_col = |line: &str| {
            let end = line.find(" tok/s").expect("speed") + " tok/s".len();
            line[..end].chars().count() + 1
        };
        assert_eq!(next_col(rows[0]), next_col(rows[1]), "{text}");
        assert!(text.contains(MEASURED_FOOTER), "{text}");
    }

    #[test]
    fn measured_footer_only_when_a_measured_row_is_shown() {
        let mut hidden = row_for("cpu", None, Some(32));
        hidden.pick = false;
        hidden.star = false;
        hidden.measured_decode_tps = Some(9.9);
        let mut first = hidden.clone();
        first.display = "first".to_string();
        first.measured_decode_tps = None;
        let mut second = hidden.clone();
        second.display = "second".to_string();
        second.measured_decode_tps = None;
        let rows = [first, second, hidden];

        // The only measured row is past the two extra rows per tier.
        let default = render_recommend(&rows, hw(), 9e9, true, "cached", false, None);
        assert!(!default.contains(MEASURED_FOOTER), "{default}");
        let all = render_recommend(&rows, hw(), 9e9, true, "cached", true, None);
        assert!(all.contains(MEASURED_FOOTER), "{all}");

        let plain = row_for("cpu", None, Some(32));
        let text = render_recommend(&[plain], hw(), 9e9, true, "cached", true, None);
        assert!(!text.contains(MEASURED_FOOTER), "{text}");
    }

    #[test]
    fn json_adds_measured_decode_tps_only_when_present() {
        let mut measured = row_for("cpu", None, Some(32));
        measured.measured_decode_tps = Some(48.7);
        let plain = row_for("cpu", None, Some(32));

        let json = serde_json::to_string(&[&measured, &plain]).expect("serialize");
        assert_eq!(json.matches("\"measured_decode_tps\"").count(), 1, "{json}");
        assert!(json.contains("\"measured_decode_tps\":48.7"), "{json}");
        // `decode_tps` stays the prediction.
        assert!(json.contains("\"decode_tps\":20.0"), "{json}");

        let alone = serde_json::to_string(&plain).expect("serialize");
        assert!(!alone.contains("measured_decode_tps"), "{alone}");
    }
}
