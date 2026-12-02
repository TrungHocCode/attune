//! The eval runner: one complete request per question, scored as it goes.
//!
//! Requests are sequential and each question is a fresh conversation with no
//! system prompt (spec "Running"). The caller owns the [`ChatClient`], its
//! thinking mode and its base URL, so this module has no process or HTTP
//! lifecycle of its own.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use attune_serve::{ChatClient, Message};
use serde_json::Value;

use crate::result::{BenchResult, EvalResult, QuestionRecord, RunMeta, RESULT_SCHEMA};
use crate::{
    check_ifeval, extract_boxed, extract_choice, extract_number, gsm8k_prompt, math_equal,
    math_prompt, mmlu_prompt, numbers_equal, Benchmark, EvalError, IfevalItem, Size,
};

/// Ten request failures in a row abort the run.
pub const MAX_CONSECUTIVE_ERRORS: usize = 10;

/// Sampling for every eval request: deterministic and greedy.
pub fn sampling() -> Value {
    serde_json::json!({"temperature": 0, "top_k": 1, "seed": 0})
}

/// What to run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvalOptions {
    /// Quick (first 25/50 rows) or the full Standard set.
    pub size: Size,
    /// Whether thinking was requested on the client.
    pub thinking: bool,
    /// Benchmarks to run; empty means all four in spec order.
    pub only: Vec<Benchmark>,
}

impl Default for EvalOptions {
    fn default() -> Self {
        Self {
            size: Size::Standard,
            thinking: false,
            only: Vec::new(),
        }
    }
}

impl EvalOptions {
    /// The benchmarks this run covers, deduplicated in the given order.
    pub fn benchmarks(&self) -> Vec<Benchmark> {
        let mut out = Vec::new();
        let selected = if self.only.is_empty() {
            &[
                Benchmark::MmluPro,
                Benchmark::Gsm8k,
                Benchmark::Math500,
                Benchmark::Ifeval,
            ][..]
        } else {
            &self.only[..]
        };
        for benchmark in selected {
            if !out.contains(benchmark) {
                out.push(*benchmark);
            }
        }
        out
    }

    /// `max_tokens` for one benchmark (spec table). Thinking on always 4096.
    pub fn max_tokens(&self, benchmark: Benchmark) -> u32 {
        if self.thinking {
            return 4096;
        }
        match benchmark {
            Benchmark::MmluPro => 16,
            Benchmark::Gsm8k => 512,
            Benchmark::Math500 => 1024,
            Benchmark::Ifeval => 768,
        }
    }
}

/// One progress update, emitted after every answered question.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Progress {
    /// Benchmark in progress.
    pub benchmark: Benchmark,
    /// Questions answered so far in this benchmark.
    pub done: usize,
    /// Questions in this benchmark.
    pub total: usize,
    /// Correct answers so far in this benchmark.
    pub correct: usize,
    /// Time spent on this benchmark so far.
    pub elapsed: Duration,
}

/// Run the selected benchmarks against `client`.
///
/// The client must already carry the requested thinking mode. `stop` is polled
/// before each question, so setting it never interrupts a request in flight;
/// the result then stops after the current question and is marked partial.
pub fn run_eval(
    client: &ChatClient,
    opts: &EvalOptions,
    meta: RunMeta,
    stop: &AtomicBool,
    progress: &mut dyn FnMut(Progress),
) -> EvalResult {
    let started_at = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    let sampling = sampling();
    let mut result = EvalResult {
        schema: RESULT_SCHEMA.to_string(),
        eval_version: crate::EVAL_VERSION.to_string(),
        size: opts.size,
        thinking_requested: opts.thinking,
        thinking_observed: false,
        partial: false,
        started_at,
        meta,
        benchmarks: Vec::new(),
    };
    let mut consecutive_errors = 0usize;

    'benchmarks: for benchmark in opts.benchmarks() {
        let questions = match load_questions(benchmark, opts.size) {
            Ok(questions) => questions,
            Err(error) => {
                eprintln!("[attune] eval {benchmark}: {error}");
                result.partial = true;
                break;
            }
        };
        let total = questions.len();
        let started = Instant::now();
        let mut records = Vec::with_capacity(total);
        let mut correct = 0usize;
        let mut tokens = 0u64;
        let mut rate_sum = 0.0f64;
        let mut rate_count = 0usize;
        let mut aborted = false;

        for question in &questions {
            if stop.load(Ordering::Acquire) {
                result.partial = true;
                aborted = true;
                break;
            }
            let messages = [Message {
                role: "user".to_string(),
                content: question.prompt.clone(),
            }];
            let outcome = client.complete_with_stats(
                &messages,
                Some(opts.max_tokens(benchmark)),
                Some(&sampling),
            );
            match outcome {
                Ok(completion) => {
                    consecutive_errors = 0;
                    if !completion.reasoning.is_empty() {
                        result.thinking_observed = true;
                    }
                    let (extracted, is_correct) = question.score(&completion.text);
                    if is_correct {
                        correct += 1;
                    }
                    tokens += completion.tokens;
                    if completion.tokens_per_s > 0.0 {
                        rate_sum += completion.tokens_per_s;
                        rate_count += 1;
                    }
                    records.push(QuestionRecord {
                        id: question.id.clone(),
                        extracted,
                        correct: is_correct,
                        tokens: completion.tokens,
                    });
                }
                Err(error) => {
                    consecutive_errors += 1;
                    eprintln!("[attune] eval {benchmark} {}: {error}", question.id);
                    records.push(QuestionRecord {
                        id: question.id.clone(),
                        extracted: None,
                        correct: false,
                        tokens: 0,
                    });
                }
            }
            progress(Progress {
                benchmark,
                done: records.len(),
                total,
                correct,
                elapsed: started.elapsed(),
            });
            if consecutive_errors >= MAX_CONSECUTIVE_ERRORS {
                eprintln!(
                    "[attune] eval: {consecutive_errors} request failures in a row; stopping"
                );
                result.partial = true;
                aborted = true;
                break;
            }
        }

        if !records.is_empty() {
            result.benchmarks.push(bench_result(
                benchmark,
                records,
                correct,
                tokens,
                rate_sum,
                rate_count,
                started.elapsed().as_secs_f64(),
            ));
        }
        if aborted {
            break 'benchmarks;
        }
    }

    result
}

/// Gold answer and prompt for one loaded question.
enum Gold {
    Letter(String),
    Number(String),
    Math(String),
    Ifeval(IfevalItem),
}

struct Question {
    id: String,
    prompt: String,
    gold: Gold,
}

fn load_questions(benchmark: Benchmark, size: Size) -> Result<Vec<Question>, EvalError> {
    match benchmark {
        Benchmark::MmluPro => Ok(crate::mmlu_pro(size)?
            .into_iter()
            .map(|item| {
                let prompt = mmlu_prompt(&item);
                Question {
                    id: item.id,
                    prompt,
                    gold: Gold::Letter(item.answer),
                }
            })
            .collect()),
        Benchmark::Gsm8k => Ok(crate::gsm8k(size)?
            .into_iter()
            .map(|item| {
                let prompt = gsm8k_prompt(&item);
                Question {
                    id: item.id,
                    prompt,
                    gold: Gold::Number(item.answer),
                }
            })
            .collect()),
        Benchmark::Math500 => Ok(crate::math_500(size)?
            .into_iter()
            .map(|item| {
                let prompt = math_prompt(&item);
                Question {
                    id: item.id,
                    prompt,
                    gold: Gold::Math(item.answer),
                }
            })
            .collect()),
        Benchmark::Ifeval => Ok(crate::ifeval(size)?
            .into_iter()
            .map(|item| Question {
                id: item.id.clone(),
                prompt: item.prompt.clone(),
                gold: Gold::Ifeval(item),
            })
            .collect()),
    }
}

impl Question {
    /// Score the visible reply only; reasoning is never passed here.
    fn score(&self, reply: &str) -> (Option<String>, bool) {
        match &self.gold {
            Gold::Letter(answer) => {
                let extracted = extract_choice(reply).map(|letter| letter.to_string());
                let correct = extracted.as_deref() == Some(answer.as_str());
                (extracted, correct)
            }
            Gold::Number(answer) => {
                let extracted = extract_number(reply);
                let correct = extracted
                    .as_deref()
                    .is_some_and(|value| numbers_equal(value, answer));
                (extracted, correct)
            }
            Gold::Math(answer) => {
                let extracted = extract_boxed(reply);
                let correct = extracted
                    .as_deref()
                    .is_some_and(|value| math_equal(value, answer));
                (extracted, correct)
            }
            Gold::Ifeval(item) => {
                let correct = check_ifeval(item, reply).unwrap_or(false);
                (None, correct)
            }
        }
    }
}

fn percent(correct: usize, n: usize) -> f64 {
    if n == 0 {
        0.0
    } else {
        correct as f64 / n as f64 * 100.0
    }
}

/// Build the answer record for one benchmark from its collected questions.
fn bench_result(
    benchmark: Benchmark,
    questions: Vec<QuestionRecord>,
    correct: usize,
    tokens: u64,
    rate_sum: f64,
    rate_count: usize,
    seconds: f64,
) -> BenchResult {
    let n = questions.len();
    BenchResult {
        benchmark,
        n,
        correct,
        accuracy: percent(correct, n),
        mean_tokens: if n == 0 {
            0.0
        } else {
            tokens as f64 / n as f64
        },
        tokens_per_s: if rate_count == 0 {
            0.0
        } else {
            rate_sum / rate_count as f64
        },
        seconds,
        questions,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn max_tokens_follows_the_spec_table() {
        let off = EvalOptions {
            thinking: false,
            ..EvalOptions::default()
        };
        assert_eq!(off.max_tokens(Benchmark::MmluPro), 16);
        assert_eq!(off.max_tokens(Benchmark::Gsm8k), 512);
        assert_eq!(off.max_tokens(Benchmark::Math500), 1024);
        assert_eq!(off.max_tokens(Benchmark::Ifeval), 768);

        let on = EvalOptions {
            thinking: true,
            ..EvalOptions::default()
        };
        for benchmark in [
            Benchmark::MmluPro,
            Benchmark::Gsm8k,
            Benchmark::Math500,
            Benchmark::Ifeval,
        ] {
            assert_eq!(on.max_tokens(benchmark), 4096);
        }
    }

    #[test]
    fn empty_only_means_all_benchmarks_in_spec_order() {
        let opts = EvalOptions::default();
        assert_eq!(
            opts.benchmarks(),
            vec![
                Benchmark::MmluPro,
                Benchmark::Gsm8k,
                Benchmark::Math500,
                Benchmark::Ifeval
            ]
        );
    }

    #[test]
    fn only_keeps_the_requested_order_and_drops_duplicates() {
        let opts = EvalOptions {
            only: vec![Benchmark::Ifeval, Benchmark::Gsm8k, Benchmark::Ifeval],
            ..EvalOptions::default()
        };
        assert_eq!(opts.benchmarks(), vec![Benchmark::Ifeval, Benchmark::Gsm8k]);
    }

    #[test]
    fn scoring_uses_only_the_visible_reply() {
        let (extracted, correct) = Question {
            id: "m".into(),
            prompt: String::new(),
            gold: Gold::Letter("C".into()),
        }
        .score("The answer is (C).");
        assert_eq!(extracted.as_deref(), Some("C"));
        assert!(correct);

        // An empty reply is wrong even if reasoning carried the answer: the
        // caller passes only the reply here.
        let (extracted, correct) = Question {
            id: "m".into(),
            prompt: String::new(),
            gold: Gold::Letter("C".into()),
        }
        .score("");
        assert_eq!(extracted, None);
        assert!(!correct);
    }

    #[test]
    fn percent_handles_zero_questions() {
        assert_eq!(percent(0, 0), 0.0);
        assert!((percent(1, 4) - 25.0).abs() < 1e-9);
    }

    #[test]
    fn sampling_is_deterministic_and_greedy() {
        assert_eq!(
            sampling(),
            serde_json::json!({"temperature": 0, "top_k": 1, "seed": 0})
        );
    }

    #[test]
    fn result_schema_is_the_contract_name() {
        assert_eq!(RESULT_SCHEMA, "attune-eval-result/1");
    }
}
