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
    Style::new()
        .base(BoxStyle::new().text(tokens.font_size, false, GeistTokens::rgb(tokens.fg)))
        .when(
            PartStateFlags::HOVER,
            BoxStyle::new().bg(tokens.surface_hover),
        )
        .when(
            PartStateFlags::PRESSED,
            BoxStyle::new().bg(tokens.surface_active),
        )
        .when(
            PartStateFlags::FOCUS_VISIBLE,
            BoxStyle::new().focus_ring(2.0, 2.0, tokens.ring),
        )
}

pub fn data_grid_cell_style(tokens: &GeistTokens, selected: bool) -> Style {
    let base = BoxStyle::new().text(tokens.font_size, false, GeistTokens::rgb(tokens.fg));
    let base = if selected {
        base.bg(tokens.surface_active)
    } else {
        base
    };
    Style::new().base(base).when(
        PartStateFlags::HOVER,
        BoxStyle::new().bg(tokens.surface_hover),
    )
}

/// Paint shared dividers aligned to one physical pixel across the header and body.
/// Pass the full table bounds and the starts of interior columns and body rows.
pub fn paint_data_grid_dividers(
    cx: &mut PaintCx<'_>,
    table: Rect,
    scale_factor: f64,
    column_starts: impl IntoIterator<Item = f64>,
    row_starts: impl IntoIterator<Item = f64>,
    tokens: &GeistTokens,
) {
    let pixel = scale_factor.recip();
    let snap = |coord: f64| (coord * scale_factor).round() * pixel;
    let left = snap(table.x) + pixel;
    let top = snap(table.y) + pixel;
    let width = snap(table.x + table.width) - left - pixel;
    let height = snap(table.y + table.height) - top - pixel;
    if width <= 0.0 || height <= 0.0 {
        return;
    }
    for x in column_starts {
        cx.fill_rounded_rect(
            Rect {
                x: snap(x),
                y: top,
                width: pixel,
                height,
            },
            0.0,
            tokens.border_disabled,
        );
    }
    for y in row_starts {
        cx.fill_rounded_rect(
            Rect {
                x: left,
                y: snap(y),
                width,
                height: pixel,
            },
            0.0,
            tokens.border_disabled,
        );
    }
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
            .interactive(col.sortable)
            .cursor(if col.sortable {
                CursorIcon::Pointer
            } else {
                CursorIcon::Default
            })
            .state(
                PartState::new().with_flag(PartStateFlags::PRESSED, grid.is_header_pressed(col.id)),
            )
            .text(format!("{}{arrow}", col.label))
            .semantics(grid.column_header_semantics(col_idx)?)
            .style(data_grid_header_style(tokens)),
    )
}

/// Build a column header and its full-cell sort button. Mount the button inside the header.
pub fn data_grid_sortable_column_header_parts(
    grid: &DataGrid,
    col_idx: usize,
    header_id: NodeId,
    layout: taffy::Style,
    tokens: &GeistTokens,
) -> Option<(PartSpec, PartSpec)> {
    let col = grid.columns().get(col_idx).filter(|col| col.sortable)?;
    let button_layout = taffy::Style {
        size: taffy::Size {
            width: taffy::Dimension::percent(1.0),
            height: taffy::Dimension::percent(1.0),
        },
        ..Default::default()
    };
    let mut button = data_grid_column_header_part(grid, col_idx, button_layout, tokens)?;
    let mut semantics = button.semantics.take()?;
    semantics.id = header_id;
    let header = PartSpec::new(header_id).layout(layout).semantics(semantics);
    let button = button.semantics(SemanticsNode::new(col.id, Role::Button, col.label.clone()));
    Some((header, button))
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
            flex_shrink: 0.0,
            size: taffy::Size {
                width: taffy::Dimension::length(width),
                height: taffy::Dimension::length(row_height),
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
