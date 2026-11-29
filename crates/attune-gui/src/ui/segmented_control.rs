//! Neutral SegmentedControl recipe — `h=32 · font=12 · lh=16 · pad=8x12 · r=8`.
//! Installed via `uicraft add segmented-control`. Override `.style(...)` freely whenever needed.

use uicraft::prelude::*;

use super::tokens::GeistTokens;

pub fn segmented_item_style(tokens: &GeistTokens) -> Style {
    Style::new()
        .base(
            BoxStyle::new()
                .bg(Color::TRANSPARENT)
                .radius(tokens.radius_ctrl)
                .text(tokens.font_size, false, GeistTokens::rgb(tokens.fg_muted)),
        )
        .when(
            PartStateFlags::HOVER,
            BoxStyle::new().bg(tokens.surface_hover).text(
                tokens.font_size,
                false,
                GeistTokens::rgb(tokens.fg),
            ),
        )
        .when(
            PartStateFlags::PRESSED,
            BoxStyle::new().bg(tokens.surface_active).text(
                tokens.font_size,
                false,
                GeistTokens::rgb(tokens.fg),
            ),
        )
        .when(
            PartStateFlags::SELECTED,
            BoxStyle::new()
                .bg(tokens.surface_active)
                .border(1.0, tokens.border_active)
                .text(tokens.font_size, true, GeistTokens::rgb(tokens.fg)),
        )
        .when(
            PartStateFlags::FOCUS_VISIBLE,
            BoxStyle::new().focus_ring(2.0, 2.0, tokens.ring),
        )
}

pub fn segmented_item_part(
    control: &SegmentedControl,
    item: &SegmentItem,
    layout: taffy::Style,
    tokens: &GeistTokens,
) -> PartSpec {
    let selected = control.is_selected(item.id);
    PartSpec::new(item.id)
        .layout(layout)
        .interactive(true)
        .state(
            PartState::new()
                .with_flag(PartStateFlags::SELECTED, selected)
                .with_flag(PartStateFlags::DISABLED, item.disabled),
        )
        .text(item.label.clone())
        .semantics(
            SemanticsNode::new(item.id, Role::Radio, item.label.clone())
                .with_checked(if selected {
                    CheckedState::Checked
                } else {
                    CheckedState::Unchecked
                })
                .with_disabled(item.disabled),
        )
        .style(segmented_item_style(tokens))
}
