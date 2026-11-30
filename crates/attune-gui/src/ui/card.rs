//! Neutral Card recipe — clean hairline surface container (`r=12`, 1px border).
//! Installed via `uicraft add card`. Override `.style(...)` freely whenever needed.

use uicraft::prelude::*;

use super::tokens::GeistTokens;

pub fn card_style(tokens: &GeistTokens) -> Style {
    tokens.surface_style()
}

pub fn card_part(id: NodeId, layout: taffy::Style, tokens: &GeistTokens) -> PartSpec {
    PartSpec::new(id).layout(layout).style(card_style(tokens))
}
