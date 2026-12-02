//! Publisher-reported benchmark scores (`attune-scores/1`).
//!
//! `recommend` ranks models by fit and speed; the numbers here say how good
//! their answers are, as the publisher reported them. The file is
//! hand-curated: every value carries the URL it was copied from, because test
//! setups differ and a number without its source is not checkable.
//!
//! Scores are only ever shown — never used to rank. A model id that has since
//! left the live (daily) catalog simply finds no scores at runtime; only the
//! bundled file is checked against the snapshot.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::EstimateError;

/// The only schema this build understands.
pub const SCHEMA: &str = "attune-scores/1";

/// Built-in scores, compiled in like the catalog [`super::registry::SNAPSHOT`]
/// so `recommend` works offline and without a cache.
pub const SCORES: &str = include_str!("../../../../catalog/scores.json");

/// One reported benchmark score, as a percentage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Score {
    pub value: f64,
    /// Link to the official model card or tech report the value came from.
    pub source: String,
    /// Setup qualifier (`thinking mode`, `MATH, not MATH-500`), when the
    /// publisher's number needs one to be read correctly.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// The fixed benchmark set for one model. Unreported benchmarks stay `None`;
/// they are never guessed.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelScores {
    /// Knowledge and reasoning.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mmlu_pro: Option<Score>,
    /// Graduate-level science reasoning.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpqa_diamond: Option<Score>,
    /// Math. The MATH test set is accepted when that is what was reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub math_500: Option<Score>,
    /// Instruction following, strict-prompt score when given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ifeval: Option<Score>,
}

impl ModelScores {
    fn scores(&self) -> impl Iterator<Item = (&'static str, &Score)> {
        [
            ("mmlu_pro", self.mmlu_pro.as_ref()),
            ("gpqa_diamond", self.gpqa_diamond.as_ref()),
            ("math_500", self.math_500.as_ref()),
            ("ifeval", self.ifeval.as_ref()),
        ]
        .into_iter()
        .filter_map(|(name, score)| score.map(|score| (name, score)))
    }
}

/// The whole scores document, keyed by catalog model id.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ScoreTable {
    #[serde(default)]
    pub schema: String,
    #[serde(default)]
    pub models: BTreeMap<String, ModelScores>,
}

impl ScoreTable {
    /// Scores for `id`, if the model has any.
    pub fn get(&self, id: &str) -> Option<&ModelScores> {
        self.models.get(id)
    }
}

/// Parse and validate a scores document.
///
/// The schema must be [`SCHEMA`] (accepting a newer one silently would show
/// numbers this build cannot read), every value must be a percentage in
/// `0..=100`, and every source must be an `https://` link.
pub fn parse_scores(text: &str) -> Result<ScoreTable, EstimateError> {
    let table: ScoreTable =
        serde_json::from_str(text).map_err(|err| EstimateError::InvalidCatalog(err.to_string()))?;
    let bad = |msg: String| Err(EstimateError::InvalidCatalog(msg));
    if table.schema != SCHEMA {
        return bad(format!(
            "scores schema `{}` is not supported (this attune reads {SCHEMA})",
            table.schema
        ));
    }
    for (id, model) in &table.models {
        for (benchmark, score) in model.scores() {
            if !(0.0..=100.0).contains(&score.value) {
                return bad(format!(
                    "`{id}` {benchmark} value {} is outside 0..=100",
                    score.value
                ));
            }
            if !score.source.starts_with("https://") {
                return bad(format!(
                    "`{id}` {benchmark} source `{}` is not an https link",
                    score.source
                ));
            }
        }
    }
    Ok(table)
}

/// The compiled-in scores. An empty table on a parse error, so a corrupt file
/// (a broken build, pinned by a test) degrades to "no scores" instead of
/// taking `recommend` down with it.
pub fn builtin_scores() -> ScoreTable {
    parse_scores(SCORES).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::registry::{parse_catalog, SNAPSHOT};

    fn scores_json(models: &str) -> String {
        format!(r#"{{"schema":"attune-scores/1","models":{{{models}}}}}"#)
    }

    fn one(benchmark: &str, value: &str, source: &str) -> String {
        format!(r#""qwen3-8b": {{ "{benchmark}": {{ "value": {value}, "source": "{source}" }} }}"#)
    }

    #[test]
    fn parses_a_valid_file() {
        let text = scores_json(
            r#""qwen3-8b": {
              "mmlu_pro": { "value": 69.6, "source": "https://huggingface.co/Qwen/Qwen3-8B" },
              "gpqa_diamond": { "value": 62.0, "source": "https://huggingface.co/Qwen/Qwen3-8B",
                                "note": "thinking mode" }
            }"#,
        );
        let table = parse_scores(&text).expect("valid scores");
        let model = table.get("qwen3-8b").expect("model");
        assert_eq!(model.mmlu_pro.as_ref().expect("mmlu_pro").value, 69.6);
        let gpqa = model.gpqa_diamond.as_ref().expect("gpqa");
        assert_eq!(gpqa.value, 62.0);
        assert_eq!(gpqa.note.as_deref(), Some("thinking mode"));
        assert!(model.math_500.is_none());
        assert!(model.ifeval.is_none());
        assert!(table.get("not-a-model").is_none());
    }

    #[test]
    fn rejects_unknown_benchmark() {
        let text = scores_json(&one("mmlu", "69.6", "https://example.com/card"));
        let err = parse_scores(&text).expect_err("`mmlu` is not a benchmark");
        assert!(err.to_string().contains("mmlu"), "{err}");
    }

    #[test]
    fn rejects_out_of_range() {
        for value in ["100.5", "-1"] {
            let text = scores_json(&one("mmlu_pro", value, "https://example.com/card"));
            assert!(parse_scores(&text).is_err(), "{value} must be rejected");
        }
        for value in ["0", "100"] {
            let text = scores_json(&one("mmlu_pro", value, "https://example.com/card"));
            assert!(parse_scores(&text).is_ok(), "{value} is in range");
        }
    }

    #[test]
    fn rejects_non_https_source() {
        for source in ["http://example.com/card", ""] {
            let text = scores_json(&one("mmlu_pro", "69.6", source));
            let err = parse_scores(&text).expect_err("source must be https");
            assert!(err.to_string().contains("source"), "{err}");
        }
    }

    #[test]
    fn rejects_wrong_schema() {
        let text = scores_json(&one("mmlu_pro", "69.6", "https://example.com/card"))
            .replace("attune-scores/1", "attune-scores/2");
        let err = parse_scores(&text).expect_err("unknown schema");
        assert!(err.to_string().contains("attune-scores/2"), "{err}");
    }

    #[test]
    fn bundled_scores_are_valid_and_match_the_snapshot() {
        let table = parse_scores(SCORES).expect("bundled scores parse");
        let catalog = parse_catalog(SNAPSHOT).expect("snapshot parses");
        for id in table.models.keys() {
            assert!(catalog.find(id).is_ok(), "`{id}` is not in the snapshot");
        }
    }
}
