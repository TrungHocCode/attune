//! Bundled benchmark subsets (`attune-eval/1`), parsed from JSONL at compile time.

use serde::Deserialize;

use crate::{EvalError, Size};

/// One MMLU-Pro multiple-choice question.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct McqItem {
    pub id: String,
    pub category: String,
    pub question: String,
    pub options: Vec<String>,
    pub answer: String,
}

/// One GSM8K word problem. `answer` is already the gold number as text.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct GsmItem {
    pub id: String,
    pub question: String,
    pub answer: String,
}

/// One MATH-500 competition problem.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct MathItem {
    pub id: String,
    pub subject: String,
    pub level: u32,
    pub problem: String,
    pub answer: String,
}

/// One IFEval prompt with the instruction ids and their per-row kwargs.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct IfevalItem {
    pub id: String,
    pub prompt: String,
    pub instruction_id_list: Vec<String>,
    pub kwargs: Vec<serde_json::Map<String, serde_json::Value>>,
}

const MMLU_PRO_JSONL: &str = include_str!("../data/mmlu_pro.jsonl");
const GSM8K_JSONL: &str = include_str!("../data/gsm8k.jsonl");
const MATH_500_JSONL: &str = include_str!("../data/math_500.jsonl");
const IFEVAL_JSONL: &str = include_str!("../data/ifeval.jsonl");

fn parse_jsonl<T: for<'de> Deserialize<'de>>(raw: &str, limit: usize) -> Result<Vec<T>, EvalError> {
    let mut items = Vec::with_capacity(limit);
    for line in raw
        .lines()
        .filter(|line| !line.trim().is_empty())
        .take(limit)
    {
        items.push(serde_json::from_str(line)?);
    }
    Ok(items)
}

/// The MMLU-Pro subset (`Standard` 200 rows, `Quick` the first 50).
pub fn mmlu_pro(size: Size) -> Result<Vec<McqItem>, EvalError> {
    parse_jsonl(MMLU_PRO_JSONL, size.count(crate::Benchmark::MmluPro))
}

/// The GSM8K subset (`Standard` 100 rows, `Quick` the first 25).
pub fn gsm8k(size: Size) -> Result<Vec<GsmItem>, EvalError> {
    parse_jsonl(GSM8K_JSONL, size.count(crate::Benchmark::Gsm8k))
}

/// The MATH-500 subset (`Standard` 100 rows, `Quick` the first 25).
pub fn math_500(size: Size) -> Result<Vec<MathItem>, EvalError> {
    parse_jsonl(MATH_500_JSONL, size.count(crate::Benchmark::Math500))
}

/// The IFEval subset (`Standard` 100 rows, `Quick` the first 25).
pub fn ifeval(size: Size) -> Result<Vec<IfevalItem>, EvalError> {
    parse_jsonl(IFEVAL_JSONL, size.count(crate::Benchmark::Ifeval))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Benchmark;

    #[test]
    fn standard_counts_are_200_100_100_100() {
        assert_eq!(mmlu_pro(Size::Standard).unwrap().len(), 200);
        assert_eq!(gsm8k(Size::Standard).unwrap().len(), 100);
        assert_eq!(math_500(Size::Standard).unwrap().len(), 100);
        assert_eq!(ifeval(Size::Standard).unwrap().len(), 100);
    }

    #[test]
    fn quick_counts_are_50_25_25_25() {
        assert_eq!(mmlu_pro(Size::Quick).unwrap().len(), 50);
        assert_eq!(gsm8k(Size::Quick).unwrap().len(), 25);
        assert_eq!(math_500(Size::Quick).unwrap().len(), 25);
        assert_eq!(ifeval(Size::Quick).unwrap().len(), 25);
    }

    #[test]
    fn size_count_matches_the_files() {
        for benchmark in [
            Benchmark::MmluPro,
            Benchmark::Gsm8k,
            Benchmark::Math500,
            Benchmark::Ifeval,
        ] {
            assert_eq!(
                Size::Quick.count(benchmark),
                match benchmark {
                    Benchmark::MmluPro => 50,
                    _ => 25,
                }
            );
            assert_eq!(
                Size::Standard.count(benchmark),
                match benchmark {
                    Benchmark::MmluPro => 200,
                    _ => 100,
                }
            );
        }
    }

    #[test]
    fn quick_is_a_prefix_of_standard() {
        let m_quick = mmlu_pro(Size::Quick).unwrap();
        let m_std = mmlu_pro(Size::Standard).unwrap();
        assert_eq!(m_quick[..], m_std[..m_quick.len()]);

        let g_quick = gsm8k(Size::Quick).unwrap();
        let g_std = gsm8k(Size::Standard).unwrap();
        assert_eq!(g_quick[..], g_std[..g_quick.len()]);

        let m_quick = math_500(Size::Quick).unwrap();
        let m_std = math_500(Size::Standard).unwrap();
        assert_eq!(m_quick[..], m_std[..m_quick.len()]);

        let i_quick = ifeval(Size::Quick).unwrap();
        let i_std = ifeval(Size::Standard).unwrap();
        assert_eq!(i_quick[..], i_std[..i_quick.len()]);
    }

    #[test]
    fn ids_are_unique_within_each_benchmark() {
        fn unique<T>(items: &[T], id: impl Fn(&T) -> &str) {
            let mut ids: Vec<&str> = items.iter().map(id).collect();
            ids.sort_unstable();
            let before = ids.len();
            ids.dedup();
            assert_eq!(ids.len(), before, "duplicate ids in benchmark file");
        }

        unique(&mmlu_pro(Size::Standard).unwrap(), |i| &i.id);
        unique(&gsm8k(Size::Standard).unwrap(), |i| &i.id);
        unique(&math_500(Size::Standard).unwrap(), |i| &i.id);
        unique(&ifeval(Size::Standard).unwrap(), |i| &i.id);
    }

    #[test]
    fn mmlu_answers_are_a_to_j_and_within_the_options() {
        for item in mmlu_pro(Size::Standard).unwrap() {
            let answer = item.answer.as_bytes();
            assert_eq!(answer.len(), 1, "answer must be one letter: {}", item.id);
            let letter = answer[0];
            assert!(
                (b'A'..=b'J').contains(&letter),
                "answer out of A..J: {}",
                item.id
            );
            let index = usize::from(letter - b'A');
            assert!(
                index < item.options.len(),
                "answer {} points past the {} options: {}",
                item.answer,
                item.options.len(),
                item.id
            );
        }
    }

    #[test]
    fn ifeval_kwargs_line_up_with_instruction_ids() {
        for item in ifeval(Size::Standard).unwrap() {
            assert_eq!(
                item.instruction_id_list.len(),
                item.kwargs.len(),
                "{}",
                item.id
            );
        }
    }
}
