//! Pure markdown parser for the chat transcript.
//!
//! The GUI text engine cannot parse markdown, so every assistant message is
//! converted into a small block model here. Nothing in this module touches
//! `uicraft`, which keeps it unit-testable without a GPU or text engine.

use std::borrow::Cow;

use pulldown_cmark::{Event, Options, Parser, Tag, TagEnd};

/// One inline run of text with its emphasis flags.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Span {
    pub text: String,
    pub bold: bool,
    pub italic: bool,
    pub strike: bool,
    pub code: bool,
    pub link: bool,
}

/// Column alignment of a GFM table.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Align {
    #[default]
    Left,
    Center,
    Right,
}

/// A laid-out-ready markdown block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Block {
    Paragraph {
        spans: Vec<Span>,
        indent: usize,
    },
    Heading {
        level: u8,
        spans: Vec<Span>,
    },
    ListItem {
        marker: String,
        depth: usize,
        spans: Vec<Span>,
    },
    Quote {
        depth: usize,
        spans: Vec<Span>,
    },
    Code {
        text: String,
    },
    Rule,
    Table {
        header: Vec<Vec<Span>>,
        rows: Vec<Vec<Vec<Span>>>,
        alignments: Vec<Align>,
    },
}

/// Parse `src` into blocks. HTML and math stay as literal text.
pub fn parse(src: &str) -> Vec<Block> {
    ParserState::default().run(src)
}

/// Tidy the unfinished tail of a streaming assistant reply.
///
/// Mid-stream text is re-parsed on every chunk, so half-written markdown would
/// otherwise flash as raw characters (a lone `**`, a table header waiting for
/// its separator row). Only the tail is edited; once streaming ends the caller
/// parses the untouched text and the result is identical to what the author
/// meant to write.
pub fn close_streaming_tail(src: &str) -> Cow<'_, str> {
    if src.is_empty() || in_open_fence(src) {
        return Cow::Borrowed(src);
    }
    let mut text = src.to_string();
    let mut changed = false;
    while drop_dangling_table_line(&mut text) {
        changed = true;
    }
    changed |= strip_trailing_marker(&mut text);
    let closers = pending_closers(&text);
    if !changed && closers.is_empty() {
        return Cow::Borrowed(src);
    }
    text.push_str(&closers);
    Cow::Owned(text)
}

fn in_open_fence(src: &str) -> bool {
    let fences = src
        .lines()
        .filter(|line| {
            let line = line.trim_start();
            line.starts_with("```") || line.starts_with("~~~")
        })
        .count();
    fences % 2 == 1
}

fn last_line(src: &str) -> Option<(usize, &str)> {
    if src.is_empty() || src.ends_with('\n') {
        return None;
    }
    let start = src.rfind('\n').map_or(0, |index| index + 1);
    Some((start, &src[start..]))
}

fn previous_line(src: &str, start: usize) -> Option<(usize, &str)> {
    if start == 0 {
        return None;
    }
    let before = &src[..start - 1];
    let start = before.rfind('\n').map_or(0, |index| index + 1);
    Some((start, &before[start..]))
}

fn is_table_line(line: &str) -> bool {
    line.trim_start().starts_with('|')
}

fn is_separator_progress(line: &str) -> bool {
    let line = line.trim();
    !line.is_empty()
        && line
            .chars()
            .all(|c| matches!(c, '|' | '-' | ':') || c.is_whitespace())
}

/// Drop a trailing table line that cannot be rendered yet: a header without its
/// separator, or a separator without a complete row under it.
fn drop_dangling_table_line(src: &mut String) -> bool {
    let Some((start, line)) = last_line(src.as_str()) else {
        return false;
    };
    let header = is_table_line(line);
    if !header && !is_separator_progress(line) {
        return false;
    }
    let drop = match previous_line(src.as_str(), start) {
        None => header,
        Some((start_of_previous, previous)) => {
            if is_table_line(previous) {
                // A separator only renders once the header is its sole table
                // line; a bare `|` or `|---` under a header is still waiting.
                is_separator_progress(line)
                    && previous_line(src.as_str(), start_of_previous)
                        .is_none_or(|(_, before)| !is_table_line(before))
            } else {
                header
            }
        }
    };
    if !drop {
        return false;
    }
    src.truncate(start.saturating_sub(1));
    true
}

/// Remove a trailing run of emphasis/code markers that is still incomplete.
fn strip_trailing_marker(src: &mut String) -> bool {
    let Some((start, line)) = last_line(src.as_str()) else {
        return false;
    };
    let run = line.len() - line.trim_end_matches(['*', '_', '~', '`']).len();
    if run == 0 {
        return false;
    }
    let before = &line[..line.len() - run];
    if !before.chars().next_back().is_none_or(char::is_whitespace) {
        return false;
    }
    src.truncate(start + before.len());
    true
}

/// Close emphasis, strikethrough and inline-code spans still open in the last
/// paragraph. Backticks are counted separately because they also suppress the
/// markers inside a code span.
fn pending_closers(src: &str) -> String {
    let paragraph = src.rsplit_once("\n\n").map_or(src, |(_, tail)| tail);
    let bytes = paragraph.as_bytes();
    let mut index = 0;
    let mut in_code = false;
    let mut strong = 0usize;
    let mut strike = 0usize;
    let mut ticks = 0usize;
    while index < bytes.len() {
        let byte = bytes[index];
        if byte == b'`' {
            let run = run_len(bytes, index, b'`');
            if run % 2 == 1 {
                in_code = !in_code;
                ticks += 1;
            }
            index += run;
            continue;
        }
        if byte == b'*' || byte == b'~' {
            let run = run_len(bytes, index, byte);
            if !in_code && (run / 2) % 2 == 1 {
                if byte == b'*' {
                    strong += 1;
                } else {
                    strike += 1;
                }
            }
            index += run;
            continue;
        }
        index += 1;
    }
    let mut closers = String::new();
    if ticks % 2 == 1 {
        closers.push('`');
    }
    if strike % 2 == 1 {
        closers.push_str("~~");
    }
    if strong % 2 == 1 {
        closers.push_str("**");
    }
    closers
}

fn run_len(bytes: &[u8], start: usize, marker: u8) -> usize {
    bytes[start..]
        .iter()
        .take_while(|&&byte| byte == marker)
        .count()
}

#[derive(Default)]
struct ParserState {
    blocks: Vec<Block>,
    inline: Vec<Span>,
    bold: u32,
    italic: u32,
    strike: u32,
    link: u32,
    heading: Option<u8>,
    lists: Vec<ListCtx>,
    items: Vec<ItemCtx>,
    quote_depth: usize,
    code: Option<String>,
    table: Option<TableBuilder>,
}

struct ListCtx {
    ordered: bool,
    next: u64,
}

struct ItemCtx {
    marker: String,
    depth: usize,
    emitted: bool,
}

struct TableBuilder {
    header: Vec<Vec<Span>>,
    rows: Vec<Vec<Vec<Span>>>,
    row: Vec<Vec<Span>>,
    alignments: Vec<Align>,
    in_head: bool,
}

impl ParserState {
    fn run(mut self, src: &str) -> Vec<Block> {
        let options = Options::ENABLE_TABLES | Options::ENABLE_STRIKETHROUGH;
        for event in Parser::new_ext(src, options) {
            self.event(event);
        }
        self.flush_inline();
        self.blocks
    }

    fn event(&mut self, event: Event<'_>) {
        match event {
            Event::Start(tag) => self.start(tag),
            Event::End(tag) => self.end(tag),
            Event::Text(text) => {
                if let Some(code) = &mut self.code {
                    code.push_str(&text);
                } else {
                    self.push_text(&text);
                }
            }
            Event::Code(text) => {
                self.push_span(Span {
                    text: text.into_string(),
                    code: true,
                    ..Span::default()
                });
            }
            Event::InlineMath(text) | Event::DisplayMath(text) => {
                self.push_text(&text);
            }
            Event::Html(text) | Event::InlineHtml(text) => {
                if let Some(code) = &mut self.code {
                    code.push_str(&text);
                } else {
                    self.push_text(&text);
                }
            }
            Event::SoftBreak => self.push_text(" "),
            Event::HardBreak => self.push_text("\n"),
            Event::Rule => {
                self.flush_inline();
                self.blocks.push(Block::Rule);
            }
            Event::TaskListMarker(done) => {
                self.push_text(if done { "[x] " } else { "[ ] " });
            }
            _ => {}
        }
    }

    fn start(&mut self, tag: Tag<'_>) {
        match tag {
            Tag::Paragraph => {
                self.flush_inline();
                self.inline.clear();
            }
            Tag::Heading { level, .. } => {
                self.flush_inline();
                self.inline.clear();
                self.heading = Some(level as u8);
            }
            Tag::Strong => self.bold += 1,
            Tag::Emphasis => self.italic += 1,
            Tag::Strikethrough => self.strike += 1,
            Tag::Link { .. } => self.link += 1,
            Tag::Image { .. } => {
                // Alt text only; images are not rendered.
            }
            Tag::BlockQuote(_) => {
                self.flush_inline();
                self.quote_depth += 1;
            }
            Tag::CodeBlock(_) => {
                self.flush_inline();
                self.code = Some(String::new());
            }
            Tag::List(start) => {
                self.flush_inline();
                self.lists.push(ListCtx {
                    ordered: start.is_some(),
                    next: start.unwrap_or(1),
                });
            }
            Tag::Item => {
                self.flush_inline();
                let depth = self.lists.len().saturating_sub(1);
                let marker = match self.lists.last_mut() {
                    Some(list) if list.ordered => {
                        let number = list.next;
                        list.next += 1;
                        format!("{number}.")
                    }
                    _ => "•".to_string(),
                };
                self.inline.clear();
                self.items.push(ItemCtx {
                    marker,
                    depth,
                    emitted: false,
                });
            }
            Tag::Table(alignments) => {
                self.flush_inline();
                self.table = Some(TableBuilder {
                    header: Vec::new(),
                    rows: Vec::new(),
                    row: Vec::new(),
                    alignments: alignments
                        .into_iter()
                        .map(|alignment| match alignment {
                            pulldown_cmark::Alignment::Center => Align::Center,
                            pulldown_cmark::Alignment::Right => Align::Right,
                            _ => Align::Left,
                        })
                        .collect(),
                    in_head: false,
                });
            }
            Tag::TableHead => {
                if let Some(table) = &mut self.table {
                    table.in_head = true;
                    table.row.clear();
                }
            }
            Tag::TableRow => {
                if let Some(table) = &mut self.table {
                    table.row.clear();
                }
            }
            Tag::TableCell => {
                self.flush_inline();
                self.inline.clear();
            }
            _ => {}
        }
    }

    fn end(&mut self, tag: TagEnd) {
        match tag {
            TagEnd::Paragraph => self.flush_inline(),
            TagEnd::Heading(_) => {
                let level = self.heading.take().unwrap_or(1);
                let spans = self.take_inline();
                if !spans.is_empty() {
                    self.blocks.push(Block::Heading { level, spans });
                }
            }
            TagEnd::Strong => self.bold = self.bold.saturating_sub(1),
            TagEnd::Emphasis => self.italic = self.italic.saturating_sub(1),
            TagEnd::Strikethrough => self.strike = self.strike.saturating_sub(1),
            TagEnd::Link => self.link = self.link.saturating_sub(1),
            TagEnd::BlockQuote(_) => {
                self.flush_inline();
                self.quote_depth = self.quote_depth.saturating_sub(1);
            }
            TagEnd::CodeBlock => {
                if let Some(code) = self.code.take() {
                    self.blocks.push(Block::Code {
                        text: code.trim_end_matches('\n').to_string(),
                    });
                }
            }
            TagEnd::Item => {
                self.flush_inline();
                self.items.pop();
            }
            TagEnd::List(_) => {
                self.lists.pop();
            }
            TagEnd::TableHead => {
                if let Some(table) = &mut self.table {
                    table.header = std::mem::take(&mut table.row);
                    table.in_head = false;
                }
            }
            TagEnd::TableRow => {
                if let Some(table) = &mut self.table {
                    let row = std::mem::take(&mut table.row);
                    table.rows.push(row);
                }
            }
            TagEnd::TableCell => {
                let cell = self.take_inline();
                if let Some(table) = &mut self.table {
                    table.row.push(cell);
                }
            }
            TagEnd::Table => {
                if let Some(table) = self.table.take() {
                    self.blocks.push(Block::Table {
                        header: table.header,
                        rows: table.rows,
                        alignments: table.alignments,
                    });
                }
            }
            _ => {}
        }
    }

    fn flush_inline(&mut self) {
        let spans = self.take_inline();
        if spans.is_empty() {
            return;
        }
        if let Some(item) = self.items.last_mut() {
            let marker = if item.emitted {
                String::new()
            } else {
                item.marker.clone()
            };
            item.emitted = true;
            self.blocks.push(Block::ListItem {
                marker,
                depth: item.depth,
                spans,
            });
        } else if self.quote_depth > 0 {
            self.blocks.push(Block::Quote {
                depth: self.quote_depth,
                spans,
            });
        } else {
            self.blocks.push(Block::Paragraph { spans, indent: 0 });
        }
    }

    fn take_inline(&mut self) -> Vec<Span> {
        std::mem::take(&mut self.inline)
    }

    fn push_text(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        self.push_span(Span {
            text: text.to_string(),
            bold: self.bold > 0,
            italic: self.italic > 0,
            strike: self.strike > 0,
            code: false,
            link: self.link > 0,
        });
    }

    fn push_span(&mut self, span: Span) {
        if span.text.is_empty() {
            return;
        }
        if let Some(last) = self.inline.last_mut()
            && same_style(last, &span)
        {
            last.text.push_str(&span.text);
        } else {
            self.inline.push(span);
        }
    }
}

fn same_style(a: &Span, b: &Span) -> bool {
    a.bold == b.bold
        && a.italic == b.italic
        && a.strike == b.strike
        && a.code == b.code
        && a.link == b.link
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spans(block: &Block) -> &[Span] {
        match block {
            Block::Paragraph { spans, .. }
            | Block::Heading { spans, .. }
            | Block::ListItem { spans, .. }
            | Block::Quote { spans, .. } => spans,
            _ => panic!("block has no inline spans"),
        }
    }

    #[test]
    fn heading_level_is_parsed() {
        let blocks = parse("## Title");
        assert_eq!(blocks.len(), 1);
        match &blocks[0] {
            Block::Heading { level, spans } => {
                assert_eq!(*level, 2);
                assert_eq!(spans[0].text, "Title");
            }
            other => panic!("expected heading, got {other:?}"),
        }
    }

    #[test]
    fn inline_styles_are_kept_separate() {
        let blocks = parse("**b** *i* ~~s~~ `c`");
        let spans = spans(&blocks[0]);
        let find = |text: &str| {
            spans
                .iter()
                .find(|span| span.text == text)
                .unwrap_or_else(|| panic!("missing span {text:?}"))
        };
        assert!(find("b").bold);
        assert!(find("i").italic);
        assert!(find("s").strike);
        assert!(find("c").code);
    }

    #[test]
    fn nested_lists_track_depth_and_ordered_start() {
        let blocks = parse("- a\n  - b\n\n3. c");
        let items: Vec<(&str, usize, &str)> = blocks
            .iter()
            .filter_map(|block| match block {
                Block::ListItem {
                    marker,
                    depth,
                    spans,
                } => Some((marker.as_str(), *depth, spans[0].text.as_str())),
                _ => None,
            })
            .collect();
        assert_eq!(items, vec![("•", 0, "a"), ("•", 1, "b"), ("3.", 0, "c")]);
    }

    #[test]
    fn fenced_code_keeps_newlines_and_is_not_parsed() {
        let blocks = parse("```\nline1\n**x**\n```");
        assert_eq!(blocks.len(), 1);
        match &blocks[0] {
            Block::Code { text } => assert_eq!(text, "line1\n**x**"),
            other => panic!("expected code, got {other:?}"),
        }
    }

    #[test]
    fn tables_keep_header_rows_and_cells() {
        let blocks = parse("| a | b |\n|---|---|\n| 1 | 2 |");
        assert_eq!(blocks.len(), 1);
        match &blocks[0] {
            Block::Table {
                header,
                rows,
                alignments,
            } => {
                assert_eq!(header.len(), 2);
                assert_eq!(header[0][0].text, "a");
                assert_eq!(header[1][0].text, "b");
                assert_eq!(rows.len(), 1);
                assert_eq!(rows[0][0][0].text, "1");
                assert_eq!(rows[0][1][0].text, "2");
                assert_eq!(alignments.len(), 2);
            }
            other => panic!("expected table, got {other:?}"),
        }
    }

    #[test]
    fn quote_depth_is_tracked() {
        let blocks = parse("> quoted");
        assert_eq!(blocks.len(), 1);
        match &blocks[0] {
            Block::Quote { depth, spans } => {
                assert_eq!(*depth, 1);
                assert_eq!(spans[0].text, "quoted");
            }
            other => panic!("expected quote, got {other:?}"),
        }
    }

    #[test]
    fn unclosed_strong_stays_literal() {
        let blocks = parse("**bold");
        let spans = spans(&blocks[0]);
        assert_eq!(spans[0].text, "**bold");
        assert!(!spans[0].bold);
    }

    #[test]
    fn streaming_bold_tail_is_closed_before_parsing() {
        let tidied = close_streaming_tail("Use **Rust");
        assert!(matches!(tidied, Cow::Owned(_)));
        let blocks = parse(&tidied);
        let spans = spans(&blocks[0]);
        let bold = spans
            .iter()
            .find(|span| span.bold)
            .expect("bold span after closing the tail");
        assert_eq!(bold.text, "Rust");
        assert!(spans.iter().all(|span| !span.text.contains("**")));
    }

    #[test]
    fn streaming_table_header_waits_for_its_separator() {
        for src in [
            "Intro\n\n| Feature | Python |",
            "Intro\n\n| Feature | Python |\n|---",
        ] {
            let tidied = close_streaming_tail(src);
            assert!(matches!(tidied, Cow::Owned(_)), "{src:?}");
            let blocks = parse(&tidied);
            assert_eq!(blocks.len(), 1, "{src:?} -> {tidied:?}");
            let spans = spans(&blocks[0]);
            assert_eq!(spans[0].text, "Intro");
            assert!(spans.iter().all(|span| !span.text.contains('|')));
        }
    }

    #[test]
    fn complete_table_is_left_alone() {
        let src = "Intro\n\n| A | B |\n|---|---|\n| 1 | 2 |";
        assert!(matches!(close_streaming_tail(src), Cow::Borrowed(_)));
        let blocks = parse(&close_streaming_tail(src));
        assert!(blocks
            .iter()
            .any(|block| matches!(block, Block::Table { .. })));
    }

    #[test]
    fn streaming_tail_strips_lone_markers_and_leaves_fences_alone() {
        assert!(!close_streaming_tail("text **").contains('*'));
        let fence = "```rust\nlet x = **y";
        assert_eq!(close_streaming_tail(fence).as_ref(), fence);
    }

    #[test]
    fn balanced_message_is_borrowed() {
        let src = "Some **bold** and `code` with ~~strike~~.";
        assert!(matches!(close_streaming_tail(src), Cow::Borrowed(_)));
    }

    #[test]
    fn math_stays_raw_text() {
        let blocks = parse("$x^2$");
        let spans = spans(&blocks[0]);
        assert_eq!(spans[0].text, "$x^2$");
    }
}
