//! IFEval instruction checkers.
//!
//! [`check_ifeval`] applies every instruction of a prompt to one reply and is
//! true only when all of them pass. The semantics follow google-research
//! `instruction_following_eval/instructions.py` (Apache-2.0), with three
//! deliberate differences, because this crate has no dependencies and no
//! Python:
//!
//! - **Word counting** splits on whitespace and punctuation, the way the
//!   official `\w+` tokenizer does; the official helpers use nltk.
//! - **Language checks** only test letter case. `language:response_language`
//!   is not supported at all; `change_case:english_*` does not verify that the
//!   reply is English.
//! - **Keyword matching treats the keyword as literal text**, not as a regular
//!   expression.

use crate::{EvalError, IfevalItem};

/// Instruction ids understood by [`check_ifeval`].
pub const SUPPORTED_INSTRUCTION_IDS: [&str; 23] = [
    "punctuation:no_comma",
    "change_case:english_lowercase",
    "change_case:english_capital",
    "change_case:capital_word_frequency",
    "detectable_format:number_bullet_lists",
    "detectable_format:title",
    "detectable_format:json_format",
    "detectable_format:number_highlighted_sections",
    "detectable_format:multiple_sections",
    "detectable_format:constrained_response",
    "keywords:existence",
    "keywords:frequency",
    "keywords:forbidden_words",
    "keywords:letter_frequency",
    "length_constraints:number_words",
    "length_constraints:number_paragraphs",
    "length_constraints:nth_paragraph_first_word",
    "startend:end_checker",
    "startend:quotation",
    "detectable_content:postscript",
    "detectable_content:number_placeholders",
    "combination:repeat_prompt",
    "combination:two_responses",
];

type Kwargs = serde_json::Map<String, serde_json::Value>;

/// Check one IFEval prompt against a reply.
///
/// Returns `true` only when every instruction passes. An instruction id this
/// crate does not implement, or a row whose arguments do not match its
/// instruction, is an error rather than a silent failure.
pub fn check_ifeval(item: &IfevalItem, reply: &str) -> Result<bool, EvalError> {
    if item.instruction_id_list.len() != item.kwargs.len() {
        return Err(EvalError::BadArguments(
            item.id.clone(),
            "instruction ids and kwargs differ in length".into(),
        ));
    }
    for (id, kwargs) in item.instruction_id_list.iter().zip(&item.kwargs) {
        if !check_one(id, kwargs, reply)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn check_one(id: &str, kwargs: &Kwargs, reply: &str) -> Result<bool, EvalError> {
    let checked = match id {
        "punctuation:no_comma" => Ok(no_comma(reply)),
        "change_case:english_lowercase" => Ok(english_lowercase(reply)),
        "change_case:english_capital" => Ok(english_capital(reply)),
        "change_case:capital_word_frequency" => capital_word_frequency(kwargs, reply),
        "detectable_format:number_bullet_lists" => number_bullet_lists(kwargs, reply),
        "detectable_format:title" => Ok(title(reply)),
        "detectable_format:json_format" => Ok(json_format(reply)),
        "detectable_format:number_highlighted_sections" => {
            number_highlighted_sections(kwargs, reply)
        }
        "detectable_format:multiple_sections" => multiple_sections(kwargs, reply),
        "detectable_format:constrained_response" => Ok(constrained_response(reply)),
        "keywords:existence" => keywords_existence(kwargs, reply),
        "keywords:frequency" => keywords_frequency(kwargs, reply),
        "keywords:forbidden_words" => keywords_forbidden_words(kwargs, reply),
        "keywords:letter_frequency" => letter_frequency(kwargs, reply),
        "length_constraints:number_words" => number_words(kwargs, reply),
        "length_constraints:number_paragraphs" => number_paragraphs(kwargs, reply),
        "length_constraints:nth_paragraph_first_word" => nth_paragraph_first_word(kwargs, reply),
        "startend:end_checker" => end_checker(kwargs, reply),
        "startend:quotation" => Ok(quotation(reply)),
        "detectable_content:postscript" => postscript(kwargs, reply),
        "detectable_content:number_placeholders" => number_placeholders_check(kwargs, reply),
        "combination:repeat_prompt" => repeat_prompt(kwargs, reply),
        "combination:two_responses" => Ok(two_responses(reply)),
        _ => return Err(EvalError::UnsupportedInstruction(id.to_string())),
    };
    checked.map_err(|detail| EvalError::BadArguments(id.to_string(), detail))
}

// --- argument readers -------------------------------------------------------

fn number(kwargs: &Kwargs, key: &str) -> Result<usize, String> {
    kwargs
        .get(key)
        .and_then(serde_json::Value::as_u64)
        .map(|value| value as usize)
        .ok_or_else(|| format!("missing or non-numeric `{key}`"))
}

fn text<'a>(kwargs: &'a Kwargs, key: &str) -> Result<&'a str, String> {
    kwargs
        .get(key)
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| format!("missing or non-string `{key}`"))
}

fn text_list<'a>(kwargs: &'a Kwargs, key: &str) -> Result<Vec<&'a str>, String> {
    let values = kwargs
        .get(key)
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| format!("missing or non-array `{key}`"))?;
    values
        .iter()
        .map(|value| {
            value
                .as_str()
                .ok_or_else(|| format!("`{key}` must only hold strings"))
        })
        .collect()
}

/// `true` for `less than`, `false` for `at least`.
fn less_than(kwargs: &Kwargs, key: &str) -> Result<bool, String> {
    match text(kwargs, key)? {
        "less than" => Ok(true),
        "at least" => Ok(false),
        other => Err(format!("unknown relation `{other}`")),
    }
}

fn compare(actual: usize, less_than: bool, threshold: usize) -> bool {
    if less_than {
        actual < threshold
    } else {
        actual >= threshold
    }
}

// --- text helpers -----------------------------------------------------------

/// Split into words the way the official `\w+` tokenizer does: runs of
/// letters, digits and underscores. Punctuation and whitespace separate words.
fn words(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| !(c.is_alphanumeric() || c == '_'))
        .filter(|word| !word.is_empty())
}

fn count_words(text: &str) -> usize {
    words(text).count()
}

fn is_all_caps(word: &str) -> bool {
    word.chars().any(char::is_uppercase) && !word.chars().any(char::is_lowercase)
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

// --- punctuation and case ---------------------------------------------------

fn no_comma(reply: &str) -> bool {
    !reply.contains(',')
}

fn english_lowercase(reply: &str) -> bool {
    reply.chars().any(char::is_lowercase) && !reply.chars().any(char::is_uppercase)
}

fn english_capital(reply: &str) -> bool {
    reply.chars().any(char::is_uppercase) && !reply.chars().any(char::is_lowercase)
}

fn capital_word_frequency(kwargs: &Kwargs, reply: &str) -> Result<bool, String> {
    let frequency = number(kwargs, "capital_frequency")?;
    let less_than = less_than(kwargs, "capital_relation")?;
    let actual = words(reply).filter(|word| is_all_caps(word)).count();
    Ok(compare(actual, less_than, frequency))
}

// --- detectable formats -----------------------------------------------------

fn number_bullet_lists(kwargs: &Kwargs, reply: &str) -> Result<bool, String> {
    let expected = number(kwargs, "num_bullets")?;
    let actual = reply
        .lines()
        .filter(|line| {
            let line = line.trim_start();
            line.starts_with('-')
                || (line.starts_with('*') && line[1..].chars().next().is_some_and(|c| c != '*'))
        })
        .count();
    Ok(actual == expected)
}

fn title(reply: &str) -> bool {
    let mut rest = reply;
    while let Some(start) = rest.find("<<") {
        let after = &rest[start + 2..];
        let Some(end) = after.find(">>") else {
            return false;
        };
        let inner = &after[..end];
        if !inner.contains('\n') && !inner.trim().is_empty() {
            return true;
        }
        rest = &after[end + 2..];
    }
    false
}

fn json_format(reply: &str) -> bool {
    let mut value = reply.trim();
    for prefix in ["```json", "```Json", "```JSON", "```"] {
        if let Some(stripped) = value.strip_prefix(prefix) {
            value = stripped;
            break;
        }
    }
    if let Some(stripped) = value.strip_suffix("```") {
        value = stripped;
    }
    serde_json::from_str::<serde_json::Value>(value.trim()).is_ok()
}

fn number_highlighted_sections(kwargs: &Kwargs, reply: &str) -> Result<bool, String> {
    let expected = number(kwargs, "num_highlights")?;
    let chars: Vec<char> = reply.chars().collect();
    let actual = count_star_spans(&chars, 1) + count_star_spans(&chars, 2);
    Ok(actual >= expected)
}

/// Count non-overlapping `*inner*` (or `**inner**`) spans with non-empty
/// content, matching the official `re.findall` behaviour.
fn count_star_spans(chars: &[char], stars: usize) -> usize {
    let mut count = 0;
    let mut i = 0;
    while i + 2 * stars <= chars.len() {
        let opens = (0..stars).all(|offset| chars[i + offset] == '*');
        if opens {
            let mut j = i + stars;
            while j < chars.len() && chars[j] != '*' && chars[j] != '\n' {
                j += 1;
            }
            let closes = j + stars <= chars.len() && (0..stars).all(|k| chars[j + k] == '*');
            if closes {
                let inner: String = chars[i + stars..j].iter().collect();
                if !inner.trim().is_empty() {
                    count += 1;
                }
                i = j + stars;
                continue;
            }
        }
        i += 1;
    }
    count
}

fn multiple_sections(kwargs: &Kwargs, reply: &str) -> Result<bool, String> {
    let expected = number(kwargs, "num_sections")?;
    let splitter = text(kwargs, "section_spliter")?.trim();
    if splitter.is_empty() {
        return Err("`section_spliter` is empty".into());
    }
    Ok(count_sections(reply, splitter) >= expected)
}

fn count_sections(value: &str, splitter: &str) -> usize {
    let mut count = 0;
    let mut from = 0;
    while let Some(position) = value[from..].find(splitter) {
        let start = from + position;
        let after = start + splitter.len();
        match section_end(value, after) {
            Some(end) => {
                count += 1;
                from = end;
            }
            None => {
                from = start + value[start..].chars().next().map_or(1, char::len_utf8);
            }
        }
    }
    count
}

/// Match `\s?\d+\s?` after a section splitter and return the end offset.
fn section_end(value: &str, after: usize) -> Option<usize> {
    let rest = &value[after..];
    let mut chars = rest.char_indices().peekable();
    let mut end = after;
    if let Some(&(index, c)) = chars.peek()
        && c.is_whitespace()
    {
        chars.next();
        end = after + index + c.len_utf8();
    }
    let digits_start = end;
    while let Some(&(index, c)) = chars.peek() {
        if !c.is_ascii_digit() {
            break;
        }
        chars.next();
        end = after + index + c.len_utf8();
    }
    if end == digits_start {
        return None;
    }
    if let Some(&(index, c)) = chars.peek()
        && c.is_whitespace()
    {
        end = after + index + c.len_utf8();
    }
    Some(end)
}

fn constrained_response(reply: &str) -> bool {
    const OPTIONS: [&str; 3] = [
        "My answer is yes.",
        "My answer is no.",
        "My answer is maybe.",
    ];
    let reply = reply.trim();
    OPTIONS.iter().any(|option| reply.contains(option))
}

// --- keywords ---------------------------------------------------------------

fn keywords_existence(kwargs: &Kwargs, reply: &str) -> Result<bool, String> {
    let lowered = reply.to_lowercase();
    for keyword in text_list(kwargs, "keywords")? {
        if !lowered.contains(&keyword.to_lowercase()) {
            return Ok(false);
        }
    }
    Ok(true)
}

fn keywords_frequency(kwargs: &Kwargs, reply: &str) -> Result<bool, String> {
    let keyword = text(kwargs, "keyword")?.to_lowercase();
    let frequency = number(kwargs, "frequency")?;
    let less_than = less_than(kwargs, "relation")?;
    if keyword.is_empty() {
        return Err("`keyword` is empty".into());
    }
    let actual = reply.to_lowercase().matches(&keyword).count();
    Ok(compare(actual, less_than, frequency))
}

fn keywords_forbidden_words(kwargs: &Kwargs, reply: &str) -> Result<bool, String> {
    let lowered = reply.to_lowercase();
    for word in text_list(kwargs, "forbidden_words")? {
        let word = word.to_lowercase();
        if word.is_empty() {
            continue;
        }
        if contains_word(&lowered, &word) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// `\bword\b` with the official `\w` word characters.
fn contains_word(haystack: &str, word: &str) -> bool {
    for (position, _) in haystack.match_indices(word) {
        let before_ok = haystack[..position]
            .chars()
            .next_back()
            .is_none_or(|c| !is_word_char(c));
        let after_ok = haystack[position + word.len()..]
            .chars()
            .next()
            .is_none_or(|c| !is_word_char(c));
        if before_ok && after_ok {
            return true;
        }
    }
    false
}

fn letter_frequency(kwargs: &Kwargs, reply: &str) -> Result<bool, String> {
    let letter = text(kwargs, "letter")?
        .chars()
        .next()
        .ok_or("`letter` is empty")?
        .to_lowercase()
        .next()
        .ok_or("`letter` is empty")?;
    let frequency = number(kwargs, "let_frequency")?;
    let less_than = less_than(kwargs, "let_relation")?;
    let actual = reply
        .to_lowercase()
        .chars()
        .filter(|c| *c == letter)
        .count();
    Ok(compare(actual, less_than, frequency))
}

// --- length constraints -----------------------------------------------------

fn number_words(kwargs: &Kwargs, reply: &str) -> Result<bool, String> {
    let expected = number(kwargs, "num_words")?;
    let less_than = less_than(kwargs, "relation")?;
    Ok(compare(count_words(reply), less_than, expected))
}

fn number_paragraphs(kwargs: &Kwargs, reply: &str) -> Result<bool, String> {
    let expected = number(kwargs, "num_paragraphs")?;
    let mut paragraphs: Vec<&str> = reply.split("***").collect();
    if paragraphs.first().is_some_and(|p| p.trim().is_empty()) {
        paragraphs.remove(0);
    }
    if paragraphs.last().is_some_and(|p| p.trim().is_empty()) {
        paragraphs.pop();
    }
    if paragraphs.iter().any(|p| p.trim().is_empty()) {
        return Ok(false);
    }
    Ok(paragraphs.len() == expected)
}

fn nth_paragraph_first_word(kwargs: &Kwargs, reply: &str) -> Result<bool, String> {
    let expected = number(kwargs, "num_paragraphs")?;
    let nth = number(kwargs, "nth_paragraph")?;
    if nth == 0 {
        return Err("`nth_paragraph` must be at least 1".into());
    }
    let first_word = text(kwargs, "first_word")?.to_lowercase();

    let paragraphs: Vec<&str> = reply.split("\n\n").collect();
    let count = paragraphs
        .iter()
        .filter(|paragraph| !paragraph.trim().is_empty())
        .count();
    if nth > count {
        return Ok(false);
    }
    let paragraph = paragraphs[nth - 1].trim();
    if paragraph.is_empty() {
        return Ok(false);
    }
    let Some(word) = paragraph.split_whitespace().next() else {
        return Ok(false);
    };
    let word = word.trim_start_matches('\'').trim_start_matches('"');
    let mut actual = String::new();
    for c in word.chars() {
        if matches!(c, '.' | ',' | '?' | '!' | '\'' | '"') {
            break;
        }
        actual.extend(c.to_lowercase());
    }
    Ok(count == expected && actual == first_word)
}

// --- start and end ----------------------------------------------------------

fn end_checker(kwargs: &Kwargs, reply: &str) -> Result<bool, String> {
    let end_phrase = text(kwargs, "end_phrase")?.trim().to_lowercase();
    let reply = reply.trim().trim_matches('"').to_lowercase();
    Ok(reply.ends_with(&end_phrase))
}

fn quotation(reply: &str) -> bool {
    let reply = reply.trim();
    reply.len() > 1 && reply.starts_with('"') && reply.ends_with('"')
}

// --- detectable content -----------------------------------------------------

fn postscript(kwargs: &Kwargs, reply: &str) -> Result<bool, String> {
    let marker = text(kwargs, "postscript_marker")?.trim().to_lowercase();
    if marker.is_empty() {
        return Err("`postscript_marker` is empty".into());
    }
    let lowered = reply.to_lowercase();
    let chars: Vec<char> = lowered.chars().collect();
    let found = match marker.as_str() {
        "p.p.s" => (0..chars.len()).any(|start| postscript_pps_at(&chars, start)),
        "p.s." => (0..chars.len()).any(|start| postscript_ps_at(&chars, start)),
        _ => lowered.contains(&marker),
    };
    Ok(found)
}

fn skip_one_space(chars: &[char], index: usize) -> usize {
    match chars.get(index) {
        Some(c) if c.is_whitespace() => index + 1,
        _ => index,
    }
}

fn expect_char(chars: &[char], index: usize, expected: char) -> Option<usize> {
    (chars.get(index) == Some(&expected)).then_some(index + 1)
}

fn postscript_pps_at(chars: &[char], start: usize) -> bool {
    let Some(index) = expect_char(chars, start, 'p') else {
        return false;
    };
    let Some(index) = expect_char(chars, index, '.') else {
        return false;
    };
    let index = skip_one_space(chars, index);
    let Some(index) = expect_char(chars, index, 'p') else {
        return false;
    };
    let Some(index) = expect_char(chars, index, '.') else {
        return false;
    };
    let index = skip_one_space(chars, index);
    expect_char(chars, index, 's').is_some()
}

fn postscript_ps_at(chars: &[char], start: usize) -> bool {
    let Some(index) = expect_char(chars, start, 'p') else {
        return false;
    };
    let Some(index) = expect_char(chars, index, '.') else {
        return false;
    };
    let index = skip_one_space(chars, index);
    let Some(index) = expect_char(chars, index, 's') else {
        return false;
    };
    expect_char(chars, index, '.').is_some()
}

fn number_placeholders_check(kwargs: &Kwargs, reply: &str) -> Result<bool, String> {
    let expected = number(kwargs, "num_placeholders")?;
    Ok(count_placeholders(reply) >= expected)
}

fn count_placeholders(reply: &str) -> usize {
    let chars: Vec<char> = reply.chars().collect();
    let mut count = 0;
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '[' {
            let mut j = i + 1;
            while j < chars.len() && chars[j] != ']' && chars[j] != '\n' {
                j += 1;
            }
            if j < chars.len() && chars[j] == ']' {
                count += 1;
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }
    count
}

// --- combinations -----------------------------------------------------------

fn repeat_prompt(kwargs: &Kwargs, reply: &str) -> Result<bool, String> {
    let prompt = text(kwargs, "prompt_to_repeat")?.trim().to_lowercase();
    Ok(reply.trim().to_lowercase().starts_with(&prompt))
}

fn two_responses(reply: &str) -> bool {
    let parts: Vec<&str> = reply.split("******").collect();
    let mut valid = Vec::new();
    for (index, part) in parts.iter().enumerate() {
        if part.trim().is_empty() {
            if index != 0 && index != parts.len() - 1 {
                return false;
            }
        } else {
            valid.push(part.trim());
        }
    }
    valid.len() == 2 && valid[0] != valid[1]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Size;
    use serde_json::{json, Value};

    fn check(id: &str, kwargs: Value, reply: &str) -> bool {
        let kwargs = kwargs.as_object().cloned().unwrap_or_default();
        let item = IfevalItem {
            id: "test".into(),
            prompt: "prompt".into(),
            instruction_id_list: vec![id.into()],
            kwargs: vec![kwargs],
        };
        check_ifeval(&item, reply).expect("supported instruction with valid kwargs")
    }

    #[test]
    fn no_comma_checks_every_comma() {
        assert!(check("punctuation:no_comma", json!({}), "No commas here."));
        assert!(!check("punctuation:no_comma", json!({}), "Hello, world."));
    }

    #[test]
    fn english_lowercase_rejects_any_capital() {
        assert!(check(
            "change_case:english_lowercase",
            json!({}),
            "all lowercase words"
        ));
        assert!(!check(
            "change_case:english_lowercase",
            json!({}),
            "Mixed Case"
        ));
    }

    #[test]
    fn english_capital_rejects_any_lowercase() {
        assert!(check(
            "change_case:english_capital",
            json!({}),
            "ALL CAPS HERE"
        ));
        assert!(!check(
            "change_case:english_capital",
            json!({}),
            "all lower here"
        ));
    }

    #[test]
    fn capital_word_frequency_counts_all_caps_words() {
        let args = json!({"capital_frequency": 2, "capital_relation": "at least"});
        assert!(check(
            "change_case:capital_word_frequency",
            args.clone(),
            "NASA and FBI agree."
        ));
        assert!(!check(
            "change_case:capital_word_frequency",
            args,
            "nasa and fbi agree."
        ));

        let args = json!({"capital_frequency": 2, "capital_relation": "less than"});
        assert!(check(
            "change_case:capital_word_frequency",
            args.clone(),
            "Only ONE word."
        ));
        assert!(!check(
            "change_case:capital_word_frequency",
            args,
            "ONE TWO words."
        ));
    }

    #[test]
    fn number_bullet_lists_requires_exactly_that_many() {
        let args = json!({"num_bullets": 2});
        assert!(check(
            "detectable_format:number_bullet_lists",
            args.clone(),
            "* first\n* second"
        ));
        assert!(check(
            "detectable_format:number_bullet_lists",
            args.clone(),
            "- first\n- second"
        ));
        assert!(!check(
            "detectable_format:number_bullet_lists",
            args,
            "* first\n* second\n* third"
        ));
    }

    #[test]
    fn title_needs_angular_brackets_with_content() {
        assert!(check(
            "detectable_format:title",
            json!({}),
            "Title: <<A Song>>\nBody."
        ));
        assert!(!check(
            "detectable_format:title",
            json!({}),
            "No title here."
        ));
        assert!(!check(
            "detectable_format:title",
            json!({}),
            "Empty << >> title."
        ));
    }

    #[test]
    fn json_format_allows_a_fenced_block() {
        assert!(check(
            "detectable_format:json_format",
            json!({}),
            "```json\n{\"a\": 1}\n```"
        ));
        assert!(check("detectable_format:json_format", json!({}), "{}"));
        assert!(!check(
            "detectable_format:json_format",
            json!({}),
            "{\"a\": 1} and trailing text"
        ));
    }

    #[test]
    fn highlighted_sections_count_single_and_double_asterisks() {
        let args = json!({"num_highlights": 2});
        assert!(check(
            "detectable_format:number_highlighted_sections",
            args.clone(),
            "*one* and *two*"
        ));
        assert!(check(
            "detectable_format:number_highlighted_sections",
            args.clone(),
            "**one** and **two**"
        ));
        assert!(!check(
            "detectable_format:number_highlighted_sections",
            args,
            "one and two"
        ));
    }

    #[test]
    fn multiple_sections_counts_splitter_markers() {
        let args = json!({"num_sections": 2, "section_spliter": "SECTION"});
        assert!(check(
            "detectable_format:multiple_sections",
            args.clone(),
            "SECTION 1\nintro\nSECTION 2\nbody"
        ));
        assert!(!check(
            "detectable_format:multiple_sections",
            args,
            "SECTION 1\nonly one"
        ));

        let args = json!({"num_sections": 2, "section_spliter": "Section"});
        assert!(check(
            "detectable_format:multiple_sections",
            args,
            "Section 1\nintro\nSection 2\nbody"
        ));
    }

    #[test]
    fn constrained_response_needs_one_of_the_three_options() {
        assert!(check(
            "detectable_format:constrained_response",
            json!({}),
            "My answer is yes."
        ));
        assert!(!check(
            "detectable_format:constrained_response",
            json!({}),
            "Yes."
        ));
    }

    #[test]
    fn keywords_existence_is_case_insensitive() {
        let args = json!({"keywords": ["cat", "dog"]});
        assert!(check(
            "keywords:existence",
            args.clone(),
            "A CAT and a Dog."
        ));
        assert!(!check("keywords:existence", args, "Only a cat."));
    }

    #[test]
    fn keywords_frequency_honours_the_relation() {
        let args = json!({"keyword": "right", "frequency": 2, "relation": "at least"});
        assert!(check("keywords:frequency", args.clone(), "Right, right."));
        assert!(!check("keywords:frequency", args, "Right once."));

        let args = json!({"keyword": "right", "frequency": 2, "relation": "less than"});
        assert!(check("keywords:frequency", args.clone(), "Right once."));
        assert!(!check("keywords:frequency", args, "Right, right."));
    }

    #[test]
    fn forbidden_words_use_word_boundaries() {
        let args = json!({"forbidden_words": ["bark"]});
        assert!(check(
            "keywords:forbidden_words",
            args.clone(),
            "The dog sings."
        ));
        assert!(!check(
            "keywords:forbidden_words",
            args.clone(),
            "A loud BARK."
        ));
        assert!(check("keywords:forbidden_words", args, "Barking is fine."));
    }

    #[test]
    fn letter_frequency_honours_the_relation() {
        let args = json!({"letter": "c", "let_frequency": 3, "let_relation": "at least"});
        assert!(check("keywords:letter_frequency", args.clone(), "c c c"));
        assert!(!check("keywords:letter_frequency", args, "cc"));

        let args = json!({"letter": "c", "let_frequency": 3, "let_relation": "less than"});
        assert!(check("keywords:letter_frequency", args.clone(), "cc"));
        assert!(!check("keywords:letter_frequency", args, "ccc"));
    }

    #[test]
    fn number_words_honours_the_relation() {
        let args = json!({"num_words": 3, "relation": "at least"});
        assert!(check(
            "length_constraints:number_words",
            args.clone(),
            "one two three"
        ));
        assert!(!check("length_constraints:number_words", args, "one two"));

        let args = json!({"num_words": 3, "relation": "less than"});
        assert!(check(
            "length_constraints:number_words",
            args.clone(),
            "one two"
        ));
        assert!(!check(
            "length_constraints:number_words",
            args,
            "one two three"
        ));
    }

    #[test]
    fn number_paragraphs_uses_the_triple_asterisk_divider() {
        let args = json!({"num_paragraphs": 2});
        assert!(check(
            "length_constraints:number_paragraphs",
            args.clone(),
            "first\n***\nsecond"
        ));
        assert!(!check(
            "length_constraints:number_paragraphs",
            args,
            "only one paragraph"
        ));
    }

    #[test]
    fn nth_paragraph_first_word_checks_count_and_word() {
        let args = json!({
            "num_paragraphs": 2,
            "nth_paragraph": 2,
            "first_word": "hello"
        });
        assert!(check(
            "length_constraints:nth_paragraph_first_word",
            args.clone(),
            "first part\n\nHello there."
        ));
        assert!(!check(
            "length_constraints:nth_paragraph_first_word",
            args.clone(),
            "first part\n\ngoodbye there."
        ));
        assert!(!check(
            "length_constraints:nth_paragraph_first_word",
            args,
            "only one paragraph"
        ));
    }

    #[test]
    fn end_checker_compares_the_tail_case_insensitively() {
        let args = json!({"end_phrase": "Does this make sense?"});
        assert!(check(
            "startend:end_checker",
            args.clone(),
            "All done. DOES THIS MAKE SENSE?"
        ));
        assert!(!check(
            "startend:end_checker",
            args,
            "Does this make sense? Yes."
        ));
    }

    #[test]
    fn quotation_needs_both_double_quotes() {
        assert!(check("startend:quotation", json!({}), "\"quoted reply\""));
        assert!(!check("startend:quotation", json!({}), "unquoted reply"));
        assert!(!check("startend:quotation", json!({}), "\""));
    }

    #[test]
    fn postscript_accepts_the_ps_and_pps_markers() {
        let args = json!({"postscript_marker": "P.S."});
        assert!(check(
            "detectable_content:postscript",
            args.clone(),
            "Body text.\nP.S. Thanks."
        ));
        assert!(!check("detectable_content:postscript", args, "Body text."));

        let args = json!({"postscript_marker": "P.P.S"});
        assert!(check(
            "detectable_content:postscript",
            args.clone(),
            "Body text.\nP.P.S. More."
        ));
        assert!(!check(
            "detectable_content:postscript",
            args,
            "Body text.\nP.S. Only one."
        ));
    }

    #[test]
    fn number_placeholders_counts_square_brackets() {
        let args = json!({"num_placeholders": 2});
        assert!(check(
            "detectable_content:number_placeholders",
            args.clone(),
            "Write to [name] at [address]."
        ));
        assert!(!check(
            "detectable_content:number_placeholders",
            args,
            "Write to [name]."
        ));
    }

    #[test]
    fn repeat_prompt_needs_the_prompt_first() {
        let args = json!({"prompt_to_repeat": "Write a short poem"});
        assert!(check(
            "combination:repeat_prompt",
            args.clone(),
            "Write a short poem\n\nHere it is."
        ));
        assert!(!check(
            "combination:repeat_prompt",
            args,
            "Here is a short poem."
        ));
    }

    #[test]
    fn two_responses_needs_two_different_halves() {
        assert!(check(
            "combination:two_responses",
            json!({}),
            "First answer.\n******\nSecond answer."
        ));
        assert!(!check(
            "combination:two_responses",
            json!({}),
            "Only one answer."
        ));
        assert!(!check(
            "combination:two_responses",
            json!({}),
            "Same answer.\n******\nSame answer."
        ));
    }

    #[test]
    fn every_instruction_must_pass() {
        let item = IfevalItem {
            id: "test".into(),
            prompt: "prompt".into(),
            instruction_id_list: vec!["punctuation:no_comma".into(), "keywords:existence".into()],
            kwargs: vec![
                serde_json::Map::new(),
                json!({"keywords": ["cat"]}).as_object().cloned().unwrap(),
            ],
        };
        assert!(check_ifeval(&item, "A cat sitting.").unwrap());
        assert!(!check_ifeval(&item, "A cat, sitting.").unwrap());
        assert!(!check_ifeval(&item, "A dog sitting.").unwrap());
    }

    #[test]
    fn unsupported_instruction_is_an_error() {
        let item = IfevalItem {
            id: "test".into(),
            prompt: "prompt".into(),
            instruction_id_list: vec!["language:response_language".into()],
            kwargs: vec![json!({"language": "en"}).as_object().cloned().unwrap()],
        };
        assert!(matches!(
            check_ifeval(&item, "hello"),
            Err(EvalError::UnsupportedInstruction(id)) if id == "language:response_language"
        ));
    }

    #[test]
    fn missing_kwargs_is_an_error() {
        let item = IfevalItem {
            id: "test".into(),
            prompt: "prompt".into(),
            instruction_id_list: vec!["length_constraints:number_words".into()],
            kwargs: vec![serde_json::Map::new()],
        };
        assert!(check_ifeval(&item, "one two three").is_err());
    }

    #[test]
    fn bundled_ifeval_items_use_only_supported_ids() {
        let items = crate::data::ifeval(Size::Standard).unwrap();
        assert_eq!(items.len(), 100);
        for item in items {
            for id in &item.instruction_id_list {
                assert!(
                    SUPPORTED_INSTRUCTION_IDS.contains(&id.as_str()),
                    "{} uses unsupported instruction {id}",
                    item.id
                );
            }
            // Empty reply must not error: this proves every kwargs shape in the
            // bundled set is readable by its checker.
            assert!(
                check_ifeval(&item, "").is_ok(),
                "{} has kwargs its checker cannot read",
                item.id
            );
        }
    }
}
