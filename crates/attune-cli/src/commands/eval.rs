//! `attune eval` - run the bundled benchmark subsets against a saved profile,
//! save the result and compare saved runs.
//!
//! The launch, chat client and Ctrl+C wiring live in `attune-serve`; the
//! runner, results and compare key live in `attune-eval`. This module only
//! parses flags, renders progress/table output and owns the process lifetime.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use anyhow::{anyhow, Result};
use attune_eval::{
    latest_per_setup, load_results_with_warnings, run_eval, save_result, utc_datetime, Benchmark,
    EvalOptions, EvalResult, Progress, RunMeta, Size,
};
use attune_serve::{install_shutdown, launch_local, ChatClient, Thinking};
use clap::ValueEnum;

use super::tune::TuneDevice;

/// `--only` values. A CLI-side mirror of [`Benchmark`] so clap stays out of
/// the library (the same pattern as `chat::ThinkMode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum BenchmarkArg {
    /// MMLU-Pro multiple choice.
    #[value(name = "mmlu_pro")]
    MmluPro,
    /// GSM8K grade-school word problems.
    Gsm8k,
    /// MATH-500 competition problems.
    #[value(name = "math_500")]
    Math500,
    /// Instruction-following prompts.
    Ifeval,
}

impl From<BenchmarkArg> for Benchmark {
    fn from(arg: BenchmarkArg) -> Self {
        match arg {
            BenchmarkArg::MmluPro => Benchmark::MmluPro,
            BenchmarkArg::Gsm8k => Benchmark::Gsm8k,
            BenchmarkArg::Math500 => Benchmark::Math500,
            BenchmarkArg::Ifeval => Benchmark::Ifeval,
        }
    }
}

/// Everything `attune eval` needs from the command line.
pub struct EvalArgs {
    /// Profile file or name; `None` only for `--compare`.
    pub profile: Option<String>,
    /// Run the first 50/25/25/25 rows.
    pub quick: bool,
    /// Ask the model to think before answering (default: off).
    pub thinking: bool,
    /// Benchmarks to run; empty means all four.
    pub only: Vec<BenchmarkArg>,
    /// Where to run the profile.
    pub device: TuneDevice,
    /// Download a missing model without asking.
    pub yes: bool,
    /// Print the result document instead of the summary table.
    pub json: bool,
    /// Show saved runs instead of running.
    pub compare: bool,
}

/// Entry point for `attune eval`.
pub fn run(args: EvalArgs) -> Result<()> {
    let results_dir = attune_fetch::home_dir()?.join("evals");
    if args.compare {
        return compare(&results_dir, args.json);
    }

    let profile_arg = args
        .profile
        .as_deref()
        .ok_or_else(|| anyhow!("--profile is required unless --compare is used"))?;
    let profile = attune_serve::resolve_profile(profile_arg)?;
    let size = if args.quick {
        Size::Quick
    } else {
        Size::Standard
    };
    let only: Vec<Benchmark> = args.only.iter().copied().map(Benchmark::from).collect();
    let options = EvalOptions {
        size,
        thinking: args.thinking,
        only,
    };

    eprintln!("{}", estimate_line(size));

    // Ctrl+C flips the eval's stop flag through the same handler `serve` uses;
    // the launcher also polls its signal, so a Ctrl+C during startup stops
    // cleanly. Dropping `serving` below always reaps llama-server.
    let stop = Arc::new(AtomicBool::new(false));
    let stop_for_signal = Arc::clone(&stop);
    let shutdown = install_shutdown(move || stop_for_signal.store(true, Ordering::SeqCst))?;
    let mut download_progress = |done: u64, total: u64| {
        if args.json {
            super::download::quiet(done, total);
        } else {
            super::download::progress(done, total);
        }
    };
    let serving = launch_local(
        profile,
        args.device.into(),
        args.yes,
        None,
        &shutdown,
        &mut download_progress,
    )?;
    for warning in &serving.backend.warnings {
        eprintln!("[attune] warning: {warning}");
    }

    let client = ChatClient::new(format!("http://{}", serving.backend.upstream), None, None)
        .with_thinking(if args.thinking {
            Thinking::On
        } else {
            Thinking::Off
        });
    let meta = run_meta(&serving);

    let mut progress = |progress: Progress| print_progress(&progress);
    let result = run_eval(&client, &options, meta, &stop, &mut progress);
    drop(client);

    let saved = save_result(&results_dir, &result)?;
    eprintln!("[attune] saved {}", saved.display());

    if args.json {
        println!("{}", serde_json::to_string_pretty(&result)?);
    } else {
        let rows = [&result];
        print!("{}", compare_text(&rows));
    }
    // Drop the launcher before returning, so llama-server is stopped even when
    // stdout rendering failed above.
    drop(serving);
    Ok(())
}

/// Build the setup metadata recorded with the result.
fn run_meta(serving: &attune_serve::LocalServing) -> RunMeta {
    let profile = &serving.backend.profile;
    let model_file = profile.model.path.clone();
    let params = attune_estimate::probe_gguf_file(Path::new(&model_file))
        .ok()
        .and_then(|probe| probe.params());
    let profile_name = if profile.name.trim().is_empty() {
        serving
            .backend
            .profile_path
            .file_stem()
            .and_then(std::ffi::OsStr::to_str)
            .unwrap_or("profile")
            .to_string()
    } else {
        profile.name.clone()
    };
    RunMeta {
        profile_name,
        model_file,
        quant: profile.model.quant.clone(),
        params,
        llama_tag: attune_estimate::model::registry::pinned_llama_tag(),
        device: serving.backend.device_label(),
    }
}

/// One-line run-time expectation printed before a run starts.
fn estimate_line(size: Size) -> String {
    let base = match size {
        Size::Quick => "about 15 minutes",
        Size::Standard => "about 1 hour",
    };
    format!(
        "[attune] estimated run time: {base} for an 8B model on a GPU; longer on CPU or with --thinking."
    )
}

/// One redrawn-in-place progress line: `MMLU-Pro  112/200  56.0%  ~30 min left`.
fn progress_line(progress: &Progress) -> String {
    let percent = if progress.total == 0 {
        0.0
    } else {
        progress.done as f64 / progress.total as f64 * 100.0
    };
    let left = if progress.done == 0 {
        0.0
    } else {
        progress.elapsed.as_secs_f64() * (progress.total - progress.done) as f64
            / progress.done as f64
    };
    format!(
        "{}  {}/{}  {:.1}%  ~{} left",
        progress.benchmark,
        progress.done,
        progress.total,
        percent,
        human_duration(left)
    )
}

fn human_duration(seconds: f64) -> String {
    if seconds >= 3_600.0 {
        format!("{:.0} h", seconds / 3_600.0)
    } else if seconds >= 60.0 {
        format!("{:.0} min", seconds / 60.0)
    } else {
        format!("{:.0} s", seconds)
    }
}

/// Print one progress line: redraw on a terminal, final lines otherwise.
fn print_progress(progress: &Progress) {
    use std::io::{IsTerminal, Write};

    let line = progress_line(progress);
    let mut stderr = std::io::stderr();
    if stderr.is_terminal() {
        eprint!("\r{line}");
        if progress.done == progress.total {
            eprintln!();
        }
        let _ = stderr.flush();
    } else if progress.done == progress.total {
        eprintln!("{line}");
    }
}

fn compare(dir: &Path, json: bool) -> Result<()> {
    let loaded = load_results_with_warnings(dir)?;
    for warning in &loaded.warnings {
        eprintln!("[attune] warning: {warning}");
    }
    let latest = latest_per_setup(&loaded.results);
    if json {
        println!("{}", serde_json::to_string_pretty(&latest)?);
    } else {
        print!("{}", compare_text(&latest));
    }
    Ok(())
}

/// The human summary: the spec's compare table, or the empty-directory hint.
fn compare_text(results: &[&EvalResult]) -> String {
    if results.is_empty() {
        return "No eval results yet. Run: attune eval --profile <name>\n".to_string();
    }

    let headers = [
        "Model",
        "Quant",
        "Thinking",
        "Size",
        "MMLU-Pro",
        "GSM8K",
        "MATH-500",
        "IFEval",
        "Speed (tok/s)",
        "Date",
    ];
    let mut rows: Vec<([String; 10], f64)> = results
        .iter()
        .map(|result| {
            let mut size = match result.size {
                Size::Quick => "quick".to_string(),
                Size::Standard => "standard".to_string(),
            };
            if result.partial {
                size.push('*');
            }
            let cells = [
                model_label(&result.meta.model_file),
                result.meta.quant.clone(),
                if result.thinking_requested {
                    "on".to_string()
                } else {
                    "off".to_string()
                },
                size,
                benchmark_cell(result, Benchmark::MmluPro, result.partial),
                benchmark_cell(result, Benchmark::Gsm8k, result.partial),
                benchmark_cell(result, Benchmark::Math500, result.partial),
                benchmark_cell(result, Benchmark::Ifeval, result.partial),
                speed_cell(result),
                utc_datetime(result.started_at)
                    .trim_end_matches(" UTC")
                    .to_string(),
            ];
            (cells, average_accuracy(result))
        })
        .collect();
    rows.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let mut widths: Vec<usize> = headers
        .iter()
        .map(|header| header.chars().count())
        .collect();
    for (cells, _) in &rows {
        for (index, cell) in cells.iter().enumerate() {
            widths[index] = widths[index].max(cell.chars().count());
        }
    }

    let mut out = String::new();
    push_row(&mut out, &headers, &widths);
    let rule: Vec<String> = widths.iter().map(|width| "-".repeat(*width)).collect();
    out.push_str(&rule.join("  "));
    out.push('\n');
    for (cells, _) in &rows {
        push_row(&mut out, cells, &widths);
    }
    if results.iter().any(|result| result.partial) {
        out.push_str("\n* partial run\n");
    }
    out
}

fn push_row(out: &mut String, cells: &[impl AsRef<str>], widths: &[usize]) {
    let rendered: Vec<String> = cells
        .iter()
        .enumerate()
        .map(|(index, cell)| format!("{:<width$}", cell.as_ref(), width = widths[index]))
        .collect();
    out.push_str(&rendered.join("  "));
    out.push('\n');
}

fn model_label(model_file: &str) -> String {
    Path::new(model_file)
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .filter(|name| !name.is_empty())
        .unwrap_or(model_file)
        .to_string()
}

fn benchmark_cell(result: &EvalResult, benchmark: Benchmark, partial: bool) -> String {
    result
        .benchmarks
        .iter()
        .find(|entry| entry.benchmark == benchmark)
        .map(|entry| {
            let mut text = format!("{:.1}%", entry.accuracy);
            if partial {
                text.push('*');
            }
            text
        })
        .unwrap_or_else(|| "—".to_string())
}

fn speed_cell(result: &EvalResult) -> String {
    let rates: Vec<f64> = result
        .benchmarks
        .iter()
        .map(|entry| entry.tokens_per_s)
        .filter(|rate| *rate > 0.0)
        .collect();
    if rates.is_empty() {
        "—".to_string()
    } else {
        format!("{:.1}", rates.iter().sum::<f64>() / rates.len() as f64)
    }
}

fn average_accuracy(result: &EvalResult) -> f64 {
    if result.benchmarks.is_empty() {
        return 0.0;
    }
    result
        .benchmarks
        .iter()
        .map(|entry| entry.accuracy)
        .sum::<f64>()
        / result.benchmarks.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use attune_eval::{BenchResult, QuestionRecord, RESULT_SCHEMA};
    use std::time::Duration;

    fn result(partial: bool) -> EvalResult {
        EvalResult {
            schema: RESULT_SCHEMA.to_string(),
            eval_version: attune_eval::EVAL_VERSION.to_string(),
            size: Size::Quick,
            thinking_requested: false,
            thinking_observed: false,
            partial,
            started_at: 1_700_000_000,
            meta: RunMeta {
                profile_name: "p".to_string(),
                model_file: "/models/qwen3-8b-q4_k_m.gguf".to_string(),
                quant: "q4_k_m".to_string(),
                params: Some(8_000_000_000),
                llama_tag: Some("b12845".to_string()),
                device: "CPU".to_string(),
            },
            benchmarks: vec![BenchResult {
                benchmark: Benchmark::Gsm8k,
                n: 25,
                correct: 12,
                accuracy: 48.0,
                mean_tokens: 3.0,
                tokens_per_s: 42.5,
                seconds: 1.0,
                questions: vec![QuestionRecord {
                    id: "gsm8k-1".to_string(),
                    extracted: Some("5".to_string()),
                    correct: true,
                    tokens: 3,
                }],
            }],
        }
    }

    #[test]
    fn an_empty_compare_prints_the_hint() {
        assert_eq!(
            compare_text(&[]),
            "No eval results yet. Run: attune eval --profile <name>\n"
        );
    }

    #[test]
    fn the_compare_table_marks_unrun_benchmarks_and_partial_runs() {
        let run = result(true);
        let text = compare_text(&[&run]);
        for header in [
            "Model",
            "Quant",
            "Thinking",
            "Size",
            "MMLU-Pro",
            "GSM8K",
            "MATH-500",
            "IFEval",
            "Speed (tok/s)",
            "Date",
        ] {
            assert!(text.contains(header), "missing {header}:\n{text}");
        }
        assert!(text.contains("qwen3-8b-q4_k_m.gguf"), "{text}");
        assert!(text.contains("48.0%*"), "{text}");
        assert!(text.contains("—"), "{text}");
        assert!(text.contains("partial run"), "{text}");
    }

    #[test]
    fn progress_uses_done_over_total_and_estimates_the_rest() {
        let progress = Progress {
            benchmark: Benchmark::MmluPro,
            done: 112,
            total: 200,
            correct: 60,
            elapsed: Duration::from_secs(2_280),
        };
        assert_eq!(
            progress_line(&progress),
            "MMLU-Pro  112/200  56.0%  ~30 min left"
        );
    }

    #[test]
    fn duration_switches_between_seconds_minutes_and_hours() {
        assert_eq!(human_duration(9.0), "9 s");
        assert_eq!(human_duration(90.0), "2 min");
        assert_eq!(human_duration(7_200.0), "2 h");
    }

    #[test]
    fn estimate_line_names_the_size() {
        assert!(estimate_line(Size::Quick).contains("15 minutes"));
        assert!(estimate_line(Size::Standard).contains("1 hour"));
    }
}
