//! Neutral TextInput recipe — `h=32 · font=12 · lh=16 · pad=8x12 · r=8`.
//! Installed via `uicraft add input`. Override `.style(...)` freely whenever needed.

use uicraft::prelude::*;

use super::tokens::GeistTokens;

pub fn input_style(tokens: &GeistTokens) -> Style {
    Style::new()
        .base(
            BoxStyle::new()
                .bg(tokens.surface_elevated)
                .border(1.0, tokens.border)
                .radius(tokens.radius_ctrl)
                .text(tokens.font_size, false, GeistTokens::rgb(tokens.fg)),
        )
        .when(
            PartStateFlags::HOVER,
            BoxStyle::new().border(1.0, tokens.border_hover),
        )
        .when(
            PartStateFlags::FOCUSED,
            BoxStyle::new()
                .border(1.0, tokens.ring)
                .focus_ring(2.0, 2.0, tokens.ring),
        )
        .when(
            PartStateFlags::INVALID,
            BoxStyle::new().border(1.0, tokens.danger),
        )
        .when(
            PartStateFlags::DISABLED,
            BoxStyle::new()
                .bg(tokens.surface_disabled)
                .border(1.0, tokens.border_disabled)
                .text(
                    tokens.font_size,
                    false,
                    GeistTokens::rgb(tokens.fg_disabled),
                ),
        )
}

pub fn input_part(
    input: &TextInput,
    aria_label: &'static str,
    placeholder: &str,
    invalid: bool,
    layout: taffy::Style,
    tokens: &GeistTokens,
) -> PartSpec {
    let display = if input.text().is_empty() {
        placeholder.to_string()
    } else {
        input.text().to_string()
    };

    PartSpec::new(input.id())
        .layout(layout)
        .interactive(true)
        .text_input(true)
        .state(PartState::new().with_flag(PartStateFlags::INVALID, invalid))
        .text(display)
        .semantics(input.semantics_node(aria_label, Rect::default()))
        .style(input_style(tokens))
}
