//! Neutral DataGrid recipe — header & cell styles (`min row_h=32 · font=12 · lh=16 · r=8`).
//! Supports 3 cell text overflow behaviors via [`DataGridCellOverflow`]:
//! - `Wrap` (default): wraps text across lines cleanly inside clipped cell bounds.
//! - `Ellipsis`: single-line truncation with `…`.
//! - `Clip`: single-line clip without wrapping or `…`.
//!
//! Installed via `uicraft add data-grid`. Override `.style(...)` freely whenever needed.

use uicraft::prelude::*;

use super::tokens::GeistTokens;

/// How overflowing cell text behaves inside a `DataGrid` cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DataGridCellOverflow {
    /// Wrap text across multiple lines cleanly (default).
    #[default]
    Wrap,
    /// Truncate single-line overflowing text with `…`.
    Ellipsis,
    /// Hide overflowing single-line text cleanly at the cell edge.
    Clip,
}

pub fn data_grid_header_style(tokens: &GeistTokens) -> Style {
    tokens.interactive_style()
}

pub fn data_grid_cell_style(tokens: &GeistTokens, selected: bool) -> Style {
    let bg = if selected {
        tokens.surface_active
    } else {
        Color::TRANSPARENT
    };
    Style::new()
        .base(
            BoxStyle::new()
                .bg(bg)
                .border(1.0, tokens.border_disabled)
                .text(tokens.font_size, false, GeistTokens::rgb(tokens.fg)),
        )
        .when(
            PartStateFlags::HOVER,
            BoxStyle::new().bg(tokens.surface_hover),
        )
}

pub fn data_grid_column_header_part(
    grid: &DataGrid,
    col_idx: usize,
    layout: taffy::Style,
    tokens: &GeistTokens,
) -> Option<PartSpec> {
    let col = grid.columns().get(col_idx)?;
    let arrow = match grid.sort_state() {
        Some(s) if s.column_index == col_idx && s.direction == SortDirection::Ascending => " ↑",
        Some(s) if s.column_index == col_idx && s.direction == SortDirection::Descending => " ↓",
        _ => "",
    };
    Some(
        PartSpec::new(col.id)
            .layout(layout)
            .interactive(true)
            .text(format!("{}{arrow}", col.label))
            .semantics(SemanticsNode::new(
                col.id,
                Role::ColumnHeader,
                col.label.clone(),
            ))
            .style(data_grid_header_style(tokens)),
    )
}

/// Clipped `DataGrid` cell with selectable [`DataGridCellOverflow`] (`Wrap` default / `Ellipsis` / `Clip`).
#[allow(clippy::too_many_arguments)]
pub fn data_grid_cell_part(
    id: NodeId,
    text: impl Into<String>,
    width: f32,
    row_height: f32,
    selected: bool,
    overflow: DataGridCellOverflow,
    tokens: &GeistTokens,
) -> PartSpec {
    let content = text.into();
    let t = *tokens;

    PartSpec::new(id)
        .layout(taffy::Style {
            size: taffy::Size {
                width: taffy::Dimension::length(width),
                height: taffy::Dimension::length(row_height.max(tokens.ctrl_height)),
            },
            ..Default::default()
        })
        .interactive(true)
        .semantics(SemanticsNode::new(id, Role::GridCell, content.clone()).with_selected(selected))
        .style(data_grid_cell_style(tokens, selected))
        .render_slot(move |cx, rect, _| {
            let pad_x = t.pad_x as f64;
            let pad_y = t.pad_y as f64;
            let lh = t.line_height as f64;
            let lh_ratio = t.line_height / t.font_size.max(1.0);
            let (text_y, box_h) = match overflow {
                DataGridCellOverflow::Wrap => (rect.y + pad_y, (rect.height - pad_y * 2.0).max(lh)),
                DataGridCellOverflow::Ellipsis | DataGridCellOverflow::Clip => {
                    (rect.y + ((rect.height - lh) * 0.5).round(), lh)
                }
            };
            let cell_rect = Rect {
                x: rect.x + pad_x,
                y: text_y,
                width: (rect.width - pad_x * 2.0).max(0.0),
                height: box_h,
            };
            let mut style =
                TextStyle::new(t.font_size, GeistTokens::rgb(t.fg)).line_height(lh_ratio);
            if overflow == DataGridCellOverflow::Ellipsis {
                style = style.overflow(TextOverflow::Ellipsis);
            }
            cx.push_clip(cell_rect);
            if overflow == DataGridCellOverflow::Clip {
                cx.draw_text_left(
                    Rect {
                        width: 10_000.0,
                        ..cell_rect
                    },
                    &content,
                    style,
                );
            } else {
                cx.draw_text_left(cell_rect, &content, style);
            }
            cx.pop_clip();
        })
}
