//! Neutral Resizable recipe — IDE-style split-pane drag handle (6px hit target, 1px hairline at rest,
//! 2px highlighted line on Hover/Drag, 0 hardcoded RGBs).
//! Installed via `uicraft add resizable`. Override `.style(...)` freely whenever needed.

use uicraft::prelude::*;

use super::tokens::GeistTokens;

/// Comfortable pointer grab thickness (logical px) around the centered 1px visual divider.
pub const RESIZABLE_HIT_SIZE: f32 = 6.0;

/// Returns the matching OS resize cursor (`ColResize` for vertical divider / `RowResize` for horizontal).
#[inline]
pub const fn resizable_cursor(orientation: Orientation) -> CursorIcon {
    match orientation {
        Orientation::Horizontal => CursorIcon::ColResize,
        Orientation::Vertical => CursorIcon::RowResize,
    }
}

pub fn resizable_handle_part(
    resizable: &Resizable,
    handle_id: NodeId,
    label: &'static str,
    layout: taffy::Style,
    tokens: &GeistTokens,
) -> PartSpec {
    let t = *tokens;
    let dragging = resizable.is_dragging();

    PartSpec::new(handle_id)
        .layout(layout)
        .interactive(true)
        .cursor(CursorIcon::ColResize)
        .state(PartState::new().with_flag(PartStateFlags::PRESSED, dragging))
        .semantics(resizable.semantics_node(label, Rect::default()))
        .style(Style::new().when(
            PartStateFlags::FOCUS_VISIBLE,
            BoxStyle::new().focus_ring(2.0, 1.0, tokens.ring),
        ))
        .render_slot(move |cx, rect, state| {
            let active = dragging || state.flags.contains(PartStateFlags::PRESSED);
            let hovered = state.flags.contains(PartStateFlags::HOVER);
            let (thickness, color) = if active {
                (2.0, t.ring)
            } else if hovered {
                (2.0, t.border_hover)
            } else {
                (1.0, t.border)
            };

            let vertical_divider = rect.width <= rect.height;
            let bar = if vertical_divider {
                Rect {
                    x: rect.x + ((rect.width - thickness) * 0.5).floor(),
                    y: rect.y,
                    width: thickness,
                    height: rect.height,
                }
            } else {
                Rect {
                    x: rect.x,
                    y: rect.y + ((rect.height - thickness) * 0.5).floor(),
                    width: rect.width,
                    height: thickness,
                }
            };
            cx.fill_rounded_rect(bar, 0.0, color);
        })
}

/// Zero-footprint (`0px` layout gap) IDE-style overlay drag handle (`position: Absolute`, `z_index = 10`).
pub fn resizable_overlay_handle_part(
    resizable: &Resizable,
    handle_id: NodeId,
    orientation: Orientation,
    seam_offset: f32,
    span: f32,
    label: &'static str,
    tokens: &GeistTokens,
) -> PartSpec {
    let half = RESIZABLE_HIT_SIZE * 0.5;
    let (size, inset) = match orientation {
        Orientation::Horizontal => (
            taffy::Size {
                width: taffy::Dimension::length(RESIZABLE_HIT_SIZE),
                height: taffy::Dimension::length(span),
            },
            taffy::Rect {
                left: taffy::LengthPercentageAuto::length((seam_offset - half).max(0.0)),
                top: taffy::LengthPercentageAuto::length(0.0),
                right: taffy::LengthPercentageAuto::auto(),
                bottom: taffy::LengthPercentageAuto::auto(),
            },
        ),
        Orientation::Vertical => (
            taffy::Size {
                width: taffy::Dimension::length(span),
                height: taffy::Dimension::length(RESIZABLE_HIT_SIZE),
            },
            taffy::Rect {
                left: taffy::LengthPercentageAuto::length(0.0),
                top: taffy::LengthPercentageAuto::length((seam_offset - half).max(0.0)),
                right: taffy::LengthPercentageAuto::auto(),
                bottom: taffy::LengthPercentageAuto::auto(),
            },
        ),
    };
    resizable_handle_part(
        resizable,
        handle_id,
        label,
        taffy::Style {
            position: taffy::Position::Absolute,
            inset,
            size,
            ..Default::default()
        },
        tokens,
    )
    .z_index(10)
    .cursor(resizable_cursor(orientation))
}
