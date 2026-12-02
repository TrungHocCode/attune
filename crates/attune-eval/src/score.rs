//! Pure answer extraction and comparison for the bundled benchmarks.
//!
//! Thinking text is never scored. The caller passes only the reply text.

use crate::{GsmItem, MathItem, McqItem};

/// Extract the chosen MMLU-Pro letter (`A`–`J`) from a reply.
///
/// Order (spec "Scoring"): an explicit `answer is (X)` / `answer: X` marker, a
/// reply that is only one letter, then the first standalone `A`–`J` token.
/// The English article `A` and pronoun `I` are skipped in prose.
pub fn extract_choice(reply: &str) -> Option<char> {
    if let Some(letter) = choice_after_marker(reply) {
        return Some(letter);
    }

    let trimmed = reply.trim();
    let core = trimmed.trim_end_matches(['.', '!', '?', ')', ']', ':', ';', ',']);
    let mut chars = core.chars();
    if let (Some(letter), None) = (chars.next(), chars.next()) {
        let upper = letter.to_ascii_uppercase();
        if letter.is_ascii_uppercase() && ('A'..='J').contains(&upper) {
            return Some(upper);
        }
    }

    first_standalone_letter(reply)
}

/// `answer is (X)` / `answer: X`, case-insensitive marker, uppercase letter.
fn choice_after_marker(reply: &str) -> Option<char> {
    let lower = reply.to_ascii_lowercase();
    for marker in ["answer is", "answer:"] {
        let mut from = 0;
        while let Some(pos) = lower[from..].find(marker) {
            let after = from + pos + marker.len();
            if let Some(letter) = letter_at(reply, after) {
                return Some(letter);
            }
            from = after;
        }
    }
    None
}

fn letter_at(text: &str, start: usize) -> Option<char> {
    let bytes = text.as_bytes();
    let mut i = start;
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'(' | b'[' | b'"' | b'\'') {
        i += 1;
    }
    let letter = *bytes.get(i)?;
    if !letter.is_ascii_uppercase() || !(b'A'..=b'J').contains(&letter) {
        return None;
    }
    // Reject a word that merely starts with the letter ("Answer is All ...").
    if bytes.get(i + 1).is_some_and(u8::is_ascii_alphabetic) {
        return None;
    }
    Some(char::from(letter))
}

fn first_standalone_letter(reply: &str) -> Option<char> {
    let bytes = reply.as_bytes();
    for (i, &byte) in bytes.iter().enumerate() {
        let letter = char::from(byte);
        if !letter.is_ascii_uppercase() || !('A'..='J').contains(&letter) {
            continue;
        }
        // "A" and "I" are ordinary English words in prose; answers that are
        // only one of them were handled by the single-letter rule above.
        if matches!(letter, 'A' | 'I') {
            continue;
        }
        let boundary =
            |neighbour: Option<&u8>| neighbour.is_none_or(|b| !b.is_ascii_alphanumeric());
        let prev = i.checked_sub(1).and_then(|j| bytes.get(j));
        if boundary(prev) && boundary(bytes.get(i + 1)) {
            return Some(letter);
        }
    }
    None
}

/// Extract the final numeric answer from a GSM8K-style reply.
///
/// Prefers the number after "The answer is"; otherwise the last number in the
/// reply. Commas and `$` are stripped and a zero fraction is dropped.
pub fn extract_number(reply: &str) -> Option<String> {
    let lower = reply.to_ascii_lowercase();
    if let Some(pos) = lower.rfind("the answer is") {
        let after = pos + "the answer is".len();
        if let Some(raw) = find_numbers(&reply[after..]).into_iter().next() {
            return Some(clean_number(&raw));
        }
    }
    find_numbers(reply)
        .into_iter()
        .last()
        .map(|raw| clean_number(&raw))
}

/// Raw number substrings: optional `$`, optional `-`, digits with commas, and
/// an optional decimal fraction.
fn find_numbers(text: &str) -> Vec<String> {
    let bytes = text.as_bytes();
    let mut numbers = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let mut j = i;
        if bytes.get(j) == Some(&b'$') {
            j += 1;
        }
        if bytes.get(j) == Some(&b'-') {
            j += 1;
        }
        if bytes.get(j).is_some_and(u8::is_ascii_digit) {
            while bytes
                .get(j)
                .is_some_and(|b| b.is_ascii_digit() || *b == b',')
            {
                j += 1;
            }
            if bytes.get(j) == Some(&b'.') && bytes.get(j + 1).is_some_and(u8::is_ascii_digit) {
                j += 1;
                while bytes.get(j).is_some_and(u8::is_ascii_digit) {
                    j += 1;
                }
            }
            numbers.push(text[i..j].to_string());
            i = j;
        } else {
            i += 1;
        }
    }
    numbers
}

fn clean_number(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .filter(|c| !matches!(c, ',' | '$') && !c.is_whitespace())
        .collect();
    let Some(dot) = cleaned.find('.') else {
        return cleaned;
    };
    let (integer, fraction) = cleaned.split_at(dot);
    let fraction = &fraction[1..];
    if fraction.chars().all(|c| c == '0') {
        return integer.to_string();
    }
    format!("{integer}.{}", fraction.trim_end_matches('0'))
}

/// Compare two numeric strings after the same normalisation as
/// [`extract_number`], falling back to string equality for non-numeric text.
pub fn numbers_equal(a: &str, b: &str) -> bool {
    let left = clean_number(a);
    let right = clean_number(b);
    match (left.parse::<f64>(), right.parse::<f64>()) {
        (Ok(x), Ok(y)) => floats_equal(x, y),
        _ => left == right,
    }
}

fn floats_equal(a: f64, b: f64) -> bool {
    if a == b {
        return true;
    }
    let scale = a.abs().max(b.abs()).max(1.0);
    (a - b).abs() <= 1e-9 * scale
}

/// Extract the content of the last `\boxed{...}`, respecting nested braces.
pub fn extract_boxed(reply: &str) -> Option<String> {
    let marker = "\\boxed{";
    let start = reply.rfind(marker)? + marker.len();
    let bytes = reply.as_bytes();
    let mut depth = 1usize;
    let mut i = start;
    while i < bytes.len() {
        match bytes[i] {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(reply[start..i].to_string());
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// Normalise a MATH-500 answer for comparison.
///
/// Removes whitespace, `\left`/`\right`, `\!`, `\,`, `$` and `^\circ`; turns
/// `\dfrac`/`\tfrac` into `\frac`; replaces `\text{...}` with its content;
/// expands `\frac ab` / `\frac12` shorthand; drops a trailing `.0`.
pub fn normalize_math(answer: &str) -> String {
    let mut text = answer.to_string();
    for literal in [r"\left", r"\right", r"\!", r"\,", "$"] {
        text = text.replace(literal, "");
    }
    text = text.replace(r"^\circ", "");
    text = text.replace(r"\dfrac", r"\frac");
    text = text.replace(r"\tfrac", r"\frac");
    text = replace_text_groups(&text);
    let compact: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    let expanded = expand_frac_shorthand(&compact);
    match expanded.strip_suffix(".0") {
        Some(stripped) => stripped.to_string(),
        None => expanded,
    }
}

/// Replace every `\text{...}` group with its (brace-balanced) content.
fn replace_text_groups(text: &str) -> String {
    let marker = r"\text{";
    let mut out = String::new();
    let mut rest = text;
    while let Some(pos) = rest.find(marker) {
        out.push_str(&rest[..pos]);
        let after = pos + marker.len();
        let bytes = rest.as_bytes();
        let mut depth = 1usize;
        let mut i = after;
        while i < bytes.len() {
            match bytes[i] {
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                _ => {}
            }
            i += 1;
        }
        if i >= bytes.len() {
            // Unbalanced group: keep the literal text untouched.
            out.push_str(&rest[pos..]);
            return out;
        }
        out.push_str(&replace_text_groups(&rest[after..i]));
        rest = &rest[i + 1..];
    }
    out.push_str(rest);
    out
}

/// Expand `\frac ab` and `\frac12` shorthand into `\frac{a}{b}`.
fn expand_frac_shorthand(text: &str) -> String {
    let marker = r"\frac";
    let mut out = String::new();
    let mut i = 0;
    while i < text.len() {
        if text[i..].starts_with(marker) {
            let after = i + marker.len();
            if let Some((numerator, next)) = read_argument(text, after)
                && let Some((denominator, end)) = read_argument(text, next)
            {
                out.push_str(r"\frac{");
                out.push_str(&expand_frac_shorthand(&numerator));
                out.push_str("}{");
                out.push_str(&expand_frac_shorthand(&denominator));
                out.push('}');
                i = end;
                continue;
            }
            out.push_str(marker);
            i = after;
            continue;
        }
        if let Some(ch) = text[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

/// Read one `\frac` argument: a balanced `{...}` group or a single token
/// (one character, or a `\command` such as `\pi`).
fn read_argument(text: &str, at: usize) -> Option<(String, usize)> {
    let bytes = text.as_bytes();
    if *bytes.get(at)? == b'{' {
        let mut depth = 1usize;
        let mut i = at + 1;
        while i < bytes.len() {
            match bytes[i] {
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some((text[at + 1..i].to_string(), i + 1));
                    }
                }
                _ => {}
            }
            i += 1;
        }
        return None;
    }
    let first = text[at..].chars().next()?;
    if first == '\\' {
        let mut end = at + first.len_utf8();
        while bytes.get(end).is_some_and(u8::is_ascii_alphabetic) {
            end += 1;
        }
        return Some((text[at..end].to_string(), end));
    }
    Some((first.to_string(), at + first.len_utf8()))
}

/// Strict MATH-500 comparison: normalised strings, or numbers when both parse.
pub fn math_equal(predicted: &str, gold: &str) -> bool {
    let predicted = normalize_math(predicted);
    let gold = normalize_math(gold);
    if predicted == gold {
        return true;
    }
    match (predicted.parse::<f64>(), gold.parse::<f64>()) {
        (Ok(x), Ok(y)) => floats_equal(x, y),
        _ => false,
    }
}

/// Build the MMLU-Pro prompt: question, lettered options, letter-only request.
pub fn mmlu_prompt(item: &McqItem) -> String {
    let mut prompt = String::with_capacity(item.question.len() + 512);
    prompt.push_str(&item.question);
    prompt.push_str("\n\n");
    for (index, option) in item.options.iter().enumerate() {
        let letter = char::from(b'A' + index as u8);
        prompt.push_str(&format!("{letter}. {option}\n"));
    }
    prompt.push_str("\nAnswer with only the letter of the correct option.");
    prompt
}

/// Build the GSM8K prompt, ending with the required final-answer sentence.
pub fn gsm8k_prompt(item: &GsmItem) -> String {
    format!(
        "{}\n\nSolve step by step, then finish with \"The answer is N\".",
        item.question
    )
}

/// Build the MATH-500 prompt, ending with the `\boxed{}` instruction.
pub fn math_prompt(item: &MathItem) -> String {
    format!(
        "{}\n\nSolve step by step and put the final answer in \\boxed{{}}.",
        item.problem
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_choice_table() {
        assert_eq!(extract_choice("The answer is (C)."), Some('C'));
        assert_eq!(extract_choice("B"), Some('B'));
        assert_eq!(extract_choice("I think D because it fits."), Some('D'));
        assert_eq!(extract_choice("The answer: J"), Some('J'));
        assert_eq!(extract_choice("Answer: (E)"), Some('E'));
        assert_eq!(extract_choice("none"), None);
        assert_eq!(extract_choice("I have no idea"), None);
    }

    #[test]
    fn extract_number_table() {
        assert_eq!(extract_number("The answer is 1,234."), Some("1234".into()));
        assert_eq!(extract_number("... so 18 dollars"), Some("18".into()));
        assert_eq!(extract_number("The answer is $5.00"), Some("5".into()));
        assert_eq!(extract_number("The answer is -3."), Some("-3".into()));
        assert_eq!(extract_number("no number here"), None);
    }

    #[test]
    fn numbers_equal_ignores_formatting() {
        assert!(numbers_equal("$5.00", "5"));
        assert!(numbers_equal("1,234", "1234"));
        assert!(numbers_equal("7.0", "7"));
        assert!(numbers_equal("-3.00", "-3"));
        assert!(!numbers_equal("5", "6"));
    }

    #[test]
    fn extract_boxed_takes_the_last_balanced_group() {
        assert_eq!(
            extract_boxed(r"so \boxed{\frac{1}{2}}"),
            Some(r"\frac{1}{2}".into())
        );
        assert_eq!(extract_boxed(r"\boxed{\sqrt{2}}"), Some(r"\sqrt{2}".into()));
        assert_eq!(
            extract_boxed(r"first \boxed{1} then \boxed{2}"),
            Some("2".into())
        );
        assert_eq!(extract_boxed("no box here"), None);
    }

    #[test]
    fn boxed_fraction_matches_dfrac_shorthand() {
        let predicted = extract_boxed(r"\boxed{\frac{1}{2}}").unwrap();
        assert!(math_equal(&predicted, r"\dfrac12"));
    }

    #[test]
    fn text_and_spacing_normalise_before_comparison() {
        let predicted = extract_boxed(r"\boxed{\text{(B)}}").unwrap();
        assert!(math_equal(&predicted, "(B)"));
        assert_eq!(
            normalize_math(r"\left( 3, \frac{\pi}{2} \right)"),
            r"(3,\frac{\pi}{2})"
        );
        assert_eq!(normalize_math(r"90^\circ"), "90");
        assert_eq!(normalize_math(r"$34.0$"), "34");
        assert_eq!(normalize_math(r"\text{(B)}"), "(B)");
        assert_eq!(normalize_math(r"\dfrac12"), r"\frac{1}{2}");
    }

    #[test]
    fn math_equal_falls_back_to_numbers() {
        assert!(math_equal("34.0", "34"));
        assert!(!math_equal("34", "35"));
        assert!(!math_equal(r"\frac{1}{3}", r"\frac{1}{2}"));
    }

    #[test]
    fn mmlu_prompt_lists_lettered_options_and_the_letter_instruction() {
        let item = McqItem {
            id: "mmlu_pro-1".into(),
            category: "physics".into(),
            question: "Which one?".into(),
            options: vec!["first".into(), "second".into()],
            answer: "B".into(),
        };
        let prompt = mmlu_prompt(&item);
        assert!(prompt.contains("Which one?"));
        assert!(prompt.contains("A. first"));
        assert!(prompt.contains("B. second"));
        assert!(prompt
            .trim_end()
            .ends_with("Answer with only the letter of the correct option."));
    }

    #[test]
    fn gsm8k_prompt_ends_with_the_final_answer_instruction() {
        let item = GsmItem {
            id: "gsm8k-1".into(),
            question: "How many?".into(),
            answer: "2".into(),
        };
        let prompt = gsm8k_prompt(&item);
        assert!(prompt.contains("How many?"));
        assert!(prompt.ends_with("Solve step by step, then finish with \"The answer is N\"."));
    }

    #[test]
    fn math_prompt_ends_with_the_box_instruction() {
        let item = MathItem {
            id: "math_500-1".into(),
            subject: "Algebra".into(),
            level: 3,
            problem: "Solve x.".into(),
            answer: "1".into(),
        };
        let prompt = math_prompt(&item);
        assert!(prompt.contains("Solve x."));
        assert!(prompt.ends_with(r"Solve step by step and put the final answer in \boxed{}."));
    }
}
