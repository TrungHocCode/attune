//! Neutral ToggleButton recipe — `h=32 · font=12 · lh=16 · pad=8x12 · r=8`.
//! Installed via `uicraft add toggle`. Override `.style(...)` freely whenever needed.

use uicraft::prelude::*;

use super::tokens::GeistTokens;

pub fn toggle_style(tokens: &GeistTokens) -> Style {
    tokens.interactive_style().when(
        PartStateFlags::SELECTED,
        BoxStyle::new()
            .bg(tokens.surface_active)
            .border(1.0, tokens.border_active)
            .text(tokens.font_size, true, GeistTokens::rgb(tokens.fg)),
    )
}

pub fn toggle_part(
    toggle: &ToggleButton,
    label: &'static str,
    layout: taffy::Style,
    tokens: &GeistTokens,
) -> PartSpec {
    PartSpec::new(toggle.id())
        .layout(layout)
        .interactive(true)
        .state(
            PartState::new()
                .with_flag(PartStateFlags::SELECTED, toggle.is_toggled())
                .with_flag(PartStateFlags::DISABLED, toggle.is_disabled()),
        )
        .text(label)
        .semantics(toggle.semantics_node(label, Rect::default()))
        .style(toggle_style(tokens))
}
