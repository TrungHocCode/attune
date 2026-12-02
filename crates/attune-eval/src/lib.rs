//! attune-eval — bundled benchmark subsets, answer scoring and the eval runner
//! behind `attune eval`.
//!
//! Public surface:
//! - [`data`] — the fixed MMLU-Pro / GSM8K / MATH-500 / IFEval subsets compiled
//!   into the binary with `include_str!`;
//! - [`score`] — pure answer extraction and comparison for the three
//!   multiple-choice / numeric / symbolic benchmarks;
//! - [`ifeval`] — the supported instruction checkers;
//! - [`run`] — the sequential runner that drives a [`attune_serve::ChatClient`];
//! - [`result`] — the `attune-eval-result/1` document plus save, load and the
//!   newest-per-setup compare key.
//!
//! The data files in `data/` are frozen: changing them means a new
//! [`EVAL_VERSION`], because results across versions are not comparable.

pub mod data;
pub mod ifeval;
pub mod result;
pub mod run;
pub mod score;

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use data::{gsm8k, ifeval, math_500, mmlu_pro, GsmItem, IfevalItem, MathItem, McqItem};
pub use ifeval::{check_ifeval, SUPPORTED_INSTRUCTION_IDS};
pub use result::{
    latest_per_setup, load_results, load_results_with_warnings, save_result, utc_datetime,
    BenchResult, EvalResult, LoadedResults, QuestionRecord, RunMeta, RESULT_SCHEMA,
};
pub use run::{run_eval, EvalOptions, Progress, MAX_CONSECUTIVE_ERRORS};
pub use score::{
    extract_boxed, extract_choice, extract_number, gsm8k_prompt, math_equal, math_prompt,
    mmlu_prompt, normalize_math, numbers_equal,
};

/// Question-set version. Bump only together with new data files.
pub const EVAL_VERSION: &str = "attune-eval/1";

/// The four bundled benchmarks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum Benchmark {
    MmluPro,
    Gsm8k,
    #[serde(rename = "math_500")]
    Math500,
    Ifeval,
}

impl Benchmark {
    /// Human-readable name used in tables and progress lines.
    pub fn display_name(self) -> &'static str {
        match self {
            Benchmark::MmluPro => "MMLU-Pro",
            Benchmark::Gsm8k => "GSM8K",
            Benchmark::Math500 => "MATH-500",
            Benchmark::Ifeval => "IFEval",
        }
    }
}

impl std::fmt::Display for Benchmark {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.display_name())
    }
}

/// How many rows of each bundled set to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Size {
    /// First 50 / 25 / 25 / 25 rows.
    Quick,
    /// All 200 / 100 / 100 / 100 rows.
    Standard,
}

impl Size {
    /// Number of rows this size runs for `benchmark`.
    pub fn count(self, benchmark: Benchmark) -> usize {
        match (self, benchmark) {
            (Size::Standard, Benchmark::MmluPro) => 200,
            (Size::Standard, _) => 100,
            (Size::Quick, Benchmark::MmluPro) => 50,
            (Size::Quick, _) => 25,
        }
    }
}

/// Errors from bundled data, result files and scoring.
#[derive(Debug, Error)]
pub enum EvalError {
    #[error("invalid benchmark data: {0}")]
    Json(#[from] serde_json::Error),
    #[error("cannot access `{path}`: {source}")]
    Io {
        /// File or directory that failed.
        path: String,
        /// The underlying I/O error.
        #[source]
        source: std::io::Error,
    },
    #[error("unsupported IFEval instruction id: {0}")]
    UnsupportedInstruction(String),
    #[error("invalid arguments for IFEval instruction {0}: {1}")]
    BadArguments(String, String),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn benchmark_display_names_match_the_spec() {
        assert_eq!(Benchmark::MmluPro.to_string(), "MMLU-Pro");
        assert_eq!(Benchmark::Gsm8k.to_string(), "GSM8K");
        assert_eq!(Benchmark::Math500.to_string(), "MATH-500");
        assert_eq!(Benchmark::Ifeval.to_string(), "IFEval");
    }

    #[test]
    fn benchmark_and_size_serialise_with_the_contract_names() {
        assert_eq!(
            serde_json::to_string(&Benchmark::MmluPro).unwrap(),
            "\"mmlu_pro\""
        );
        assert_eq!(
            serde_json::to_string(&Benchmark::Math500).unwrap(),
            "\"math_500\""
        );
        assert_eq!(serde_json::to_string(&Size::Quick).unwrap(), "\"quick\"");
        assert_eq!(
            serde_json::to_string(&Size::Standard).unwrap(),
            "\"standard\""
        );
    }

    #[test]
    fn eval_version_is_frozen() {
        assert_eq!(EVAL_VERSION, "attune-eval/1");
    }
}
