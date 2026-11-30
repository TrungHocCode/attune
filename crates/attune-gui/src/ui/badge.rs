//! Neutral Badge recipe — compact pill (`font=12 · r=999`), 0 hardcoded tone colors.
//! Installed via `uicraft add badge`. Override `.style(...)` freely whenever needed.

use uicraft::prelude::*;

use super::tokens::GeistTokens;

pub fn badge_style(tokens: &GeistTokens) -> Style {
    Style::new().base(
        BoxStyle::new()
            .bg(tokens.surface_elevated)
            .border(1.0, tokens.border)
            .radius(999.0)
            .text(tokens.font_size, false, GeistTokens::rgb(tokens.fg_muted)),
    )
}

pub fn badge_part(
    id: NodeId,
    label: impl Into<String>,
    layout: taffy::Style,
    tokens: &GeistTokens,
) -> PartSpec {
    PartSpec::new(id)
        .layout(layout)
        .text(label.into())
        .style(badge_style(tokens))
}
