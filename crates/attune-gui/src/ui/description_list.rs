//! Neutral DescriptionList / Property Inspector recipe — 2-column desktop `Key : Value` rows.
//! Spec: `min row h=32 · font=12 · lh=16 · pad=8x8 · r=12` outer surface.
//! Supports 3 overflow behaviors via [`DescriptionOverflow`]:
//! - `Wrap` (default): automatically wraps long values & expands row height (0 row overlap).
//! - `Ellipsis`: single-line truncation with `…`.
//! - `Clip`: single-line clean clip inside cell bounds.
//!
//! Installed via `uicraft add description-list`. Override `.style(...)` freely whenever needed.

use std::{collections::HashMap, rc::Rc};

use uicraft::prelude::*;

use super::tokens::GeistTokens;

/// How overflowing cell text behaves when a `DescriptionList` column runs out of horizontal space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DescriptionOverflow {
    /// Wrap text across multiple lines and expand row height automatically (default).
    #[default]
    Wrap,
    /// Keep single-line `ctrl_height` and truncate overflowing text with `…`.
    Ellipsis,
    /// Keep single-line `ctrl_height` and hide overflowing text cleanly inside the cell clip rect.
    Clip,
}

fn char_width_em(ch: char) -> f32 {
    if ch == ' ' {
        0.30
    } else if matches!(
        ch,
        'i' | 'l' | 'I' | 'j' | 't' | 'f' | 'r' | '.' | ',' | ':' | ';' | '!' | '|' | '\''
    ) {
        0.36
    } else if matches!(
        ch,
        'm' | 'w' | 'M' | 'W' | '@' | '%' | 'G' | 'O' | 'Q' | 'D'
    ) {
        0.82
    } else if ch.is_ascii_uppercase() {
        0.68
    } else if ch.is_ascii() {
        0.58
    } else if (ch as u32) >= 0x2E80 {
        1.0
    } else {
        0.64
    }
}

fn estimate_text_width(text: &str, font_size: f32) -> f32 {
    text.chars().map(char_width_em).sum::<f32>() * font_size
}

pub fn description_list_container_part(
    id: NodeId,
    aria_label: &'static str,
    width: f32,
    tokens: &GeistTokens,
) -> PartSpec {
    let mut layout = flex_col(0.0);
    layout.size.width = taffy::Dimension::length(width);

    PartSpec::new(id)
        .layout(layout)
        .semantics(SemanticsNode::new(id, Role::Region, aria_label))
        .style(tokens.surface_style())
}

#[derive(Default)]
pub struct DescriptionListRows {
    pending: Vec<WrappedRow>,
    heights: HashMap<NodeId, f32>,
}

struct WrappedRow {
    id: NodeId,
    key: Rc<str>,
    value: Rc<str>,
    key_width: f32,
    width: f32,
    height: f32,
}

impl DescriptionListRows {
    #[allow(clippy::too_many_arguments)]
    pub fn add_row(
        &mut self,
        tree: &mut UnstyledTree,
        parent: NodeId,
        id: NodeId,
        key: &str,
        value: &str,
        key_width: f32,
        width: f32,
        show_divider: bool,
        overflow: DescriptionOverflow,
        tokens: &GeistTokens,
    ) {
        let key = Rc::<str>::from(key);
        let value = Rc::<str>::from(value);
        let mut height = tokens.ctrl_height;
        if overflow == DescriptionOverflow::Wrap {
            height = self.heights.get(&id).copied().unwrap_or(height);
            self.pending.push(WrappedRow {
                id,
                key: key.clone(),
                value: value.clone(),
                key_width,
                width,
                height,
            });
        }

        tree.add_part(
            Some(parent),
            build_description_row_part(
                id,
                key,
                value,
                key_width,
                row_layout(width, height),
                show_divider,
                overflow,
                tokens,
            ),
        );
    }

    /// The first layout resolves column widths and origins. Reuse previous heights so
    /// a second layout is needed only when one of the measured heights changes.
    pub fn update_wrapped_heights(
        &mut self,
        tree: &mut UnstyledTree,
        text_engine: &mut TextEngine,
        scale: f32,
        tokens: &GeistTokens,
    ) -> bool {
        let (key_style, val_style) = text_styles(DescriptionOverflow::Wrap, tokens);
        let mut changed = false;
        for row in self.pending.drain(..) {
            let Some(rect) = tree.bounds_of(row.id) else {
                continue;
            };
            let (key_rect, val_rect) =
                text_rects(rect, row.key_width, DescriptionOverflow::Wrap, tokens);
            let key_height = text_engine
                .layout_single(key_rect, &row.key, key_style, TextAlign::Left, scale)
                .text_metrics(scale)
                .height;
            let val_height = text_engine
                .layout_single(val_rect, &row.value, val_style, TextAlign::Right, scale)
                .text_metrics(scale)
                .height;
            let height = (key_height.max(val_height) + tokens.pad_y * 2.0).max(tokens.ctrl_height);
            self.heights.insert(row.id, height);
            if row.height != height {
                tree.update_part_layout(row.id, row_layout(row.width, height));
                changed = true;
            }
        }
        changed
    }
}

fn row_layout(width: f32, height: f32) -> taffy::Style {
    taffy::Style {
        size: taffy::Size {
            width: taffy::Dimension::length(width),
            height: taffy::Dimension::length(height),
        },
        ..Default::default()
    }
}

fn text_rects(
    rect: Rect,
    key_width: f32,
    overflow: DescriptionOverflow,
    tokens: &GeistTokens,
) -> (Rect, Rect) {
    let pad_x = f64::from(tokens.pad_x);
    let pad_y = f64::from(tokens.pad_y);
    let lh = f64::from(tokens.line_height);
    let key_width = f64::from(key_width).min((rect.width - pad_x * 2.0).max(0.0));
    let val_x = rect.x + pad_x + key_width + f64::from(tokens.gap);
    let val_width = (rect.x + rect.width - val_x - pad_x).max(0.0);
    let (y, height) = match overflow {
        DescriptionOverflow::Wrap => (rect.y + pad_y, (rect.height - pad_y * 2.0).max(lh)),
        DescriptionOverflow::Ellipsis | DescriptionOverflow::Clip => {
            (rect.y + (rect.height - lh) * 0.5, lh)
        }
    };
    (
        Rect {
            x: rect.x + pad_x,
            y,
            width: key_width,
            height,
        },
        Rect {
            x: val_x,
            y,
            width: val_width,
            height,
        },
    )
}

fn text_styles(overflow: DescriptionOverflow, tokens: &GeistTokens) -> (TextStyle, TextStyle) {
    let lh_ratio = tokens.line_height / tokens.font_size.max(1.0);
    let mut key_style =
        TextStyle::new(tokens.font_size, GeistTokens::rgb(tokens.fg_muted)).line_height(lh_ratio);
    let mut val_style = TextStyle::new(tokens.font_size, GeistTokens::rgb(tokens.fg))
        .weight(500)
        .line_height(lh_ratio);
    if overflow == DescriptionOverflow::Ellipsis {
        key_style = key_style.overflow(TextOverflow::Ellipsis);
        val_style = val_style.overflow(TextOverflow::Ellipsis);
    }
    (key_style, val_style)
}

#[allow(clippy::too_many_arguments)]
fn build_description_row_part(
    id: NodeId,
    key_str: Rc<str>,
    val_str: Rc<str>,
    key_width: f32,
    layout: taffy::Style,
    show_divider: bool,
    overflow: DescriptionOverflow,
    tokens: &GeistTokens,
) -> PartSpec {
    let t = *tokens;
    let (key_style, val_style) = text_styles(overflow, tokens);

    PartSpec::new(id)
        .layout(layout)
        .semantics(SemanticsNode::new(
            id,
            Role::Group,
            format!("{key_str}: {val_str}"),
        ))
        .render_slot(move |cx, rect, _| {
            let (key_rect, val_rect) = text_rects(rect, key_width, overflow, &t);

            cx.push_clip(key_rect);
            if overflow == DescriptionOverflow::Clip {
                cx.draw_text_left(
                    Rect {
                        width: 10_000.0,
                        ..key_rect
                    },
                    &key_str,
                    key_style,
                );
            } else {
                cx.draw_text_left(key_rect, &key_str, key_style);
            }
            cx.pop_clip();

            cx.push_clip(val_rect);
            if overflow == DescriptionOverflow::Clip {
                let fits = estimate_text_width(&val_str, t.font_size) <= val_rect.width as f32;
                if fits {
                    cx.draw_text_right(val_rect, &val_str, val_style);
                } else {
                    cx.draw_text_left(
                        Rect {
                            width: 10_000.0,
                            ..val_rect
                        },
                        &val_str,
                        val_style,
                    );
                }
            } else {
                cx.draw_text_right(val_rect, &val_str, val_style);
            }
            cx.pop_clip();

            if show_divider {
                let pad_x = f64::from(t.pad_x);
                cx.fill_rounded_rect(
                    Rect {
                        x: rect.x + pad_x,
                        y: rect.y + rect.height - 1.0,
                        width: (rect.width - pad_x * 2.0).max(0.0),
                        height: 1.0,
                    },
                    0.0,
                    t.border,
                );
            }
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use uicraft::runtime::DrawCmd;

    #[test]
    fn wrapped_row_reserves_the_height_used_by_paint_after_resize() {
        let mut tree = UnstyledTree::default().without_layout_rounding();
        let mut rows = DescriptionListRows::default();
        let mut engine = TextEngine::new();
        let tokens = GeistTokens::default();
        let viewport = Size {
            width: 360.0,
            height: 360.0,
        };
        let scale = 1.25;
        let list_id = NodeId(1);
        let row_id = NodeId(2);
        let value = "Radeon 780M";

        for (width, should_wrap) in [(220.3, false), (120.3, true), (220.3, false)] {
            tree.begin_frame(flex_col(0.0), None);
            tree.add_part(
                None,
                description_list_container_part(list_id, "Graphics", width, &tokens),
            );
            rows.add_row(
                &mut tree,
                list_id,
                row_id,
                "Adapter",
                value,
                64.0,
                width,
                false,
                DescriptionOverflow::Wrap,
                &tokens,
            );
            tree.compute_layout(viewport);
            if rows.update_wrapped_heights(&mut tree, &mut engine, scale, &tokens) {
                tree.compute_layout(viewport);
            }
            assert!(audit_semantics_tree(&tree.semantics_tree()).is_empty());

            let mut scene = Scene::new();
            tree.paint(&mut PaintCx::new(viewport, &mut scene), None);
            let painted_height = scene
                .commands()
                .iter()
                .filter_map(|cmd| match cmd {
                    DrawCmd::DrawText {
                        rect,
                        text,
                        style,
                        align,
                    } => Some(
                        engine
                            .layout_single(*rect, text, *style, *align, scale)
                            .text_metrics(scale)
                            .height,
                    ),
                    _ => None,
                })
                .fold(0.0_f32, f32::max);

            assert_eq!(painted_height > tokens.line_height + 0.1, should_wrap);
            let expected_height = (painted_height + tokens.pad_y * 2.0).max(tokens.ctrl_height);
            let row = tree.bounds_of(row_id).expect("wrapped row");
            assert!((row.height - f64::from(expected_height)).abs() < 0.01);
        }
    }
}
