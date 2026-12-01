//! Neutral Button recipe — single default style (`Default -> Hover -> Pressed -> Focus -> Disabled`).
//! Spec: `h=32 · font=12 · lh=16 · pad=8x12 · r=8 · icon=16 · gap=8`.
//! Installed via `uicraft add button`. Override `.style(...)` freely whenever needed.

use uicraft::prelude::*;

use super::tokens::GeistTokens;

pub fn button_style(tokens: &GeistTokens) -> Style {
    tokens.interactive_style()
}

pub fn button_part(
    button: &Button,
    label: impl Into<std::borrow::Cow<'static, str>>,
    layout: taffy::Style,
    tokens: &GeistTokens,
) -> PartSpec {
    let label = label.into();
    PartSpec::new(button.id())
        .layout(layout)
        .interactive(true)
        .state(
            PartState::new()
                .with_flag(PartStateFlags::PRESSED, button.is_pressed())
                .with_flag(PartStateFlags::DISABLED, button.is_disabled()),
        )
        .text(label.clone())
        .semantics(button.semantics_node(label, Rect::default()))
        .style(button_style(tokens))
}

/// Button with a leading `SvgIcon` (`16px`) and `gap = 8px` rendered directly on `PaintCx`.
pub fn icon_button_part(
    button: &Button,
    label: &'static str,
    icon_svg: &'static str,
    layout: taffy::Style,
    tokens: &GeistTokens,
) -> PartSpec {
    let t = *tokens;
    let disabled = button.is_disabled();
    let label_owned = label.to_string();
    let icon = SvgIcon::parse(icon_svg).ok();

    PartSpec::new(button.id())
        .layout(layout)
        .interactive(true)
        .state(
            PartState::new()
                .with_flag(PartStateFlags::PRESSED, button.is_pressed())
                .with_flag(PartStateFlags::DISABLED, disabled),
        )
        .semantics(button.semantics_node(label, Rect::default()))
        .style(button_style(tokens))
        .render_slot(move |cx, rect, state| {
            let fg = if disabled || state.flags.contains(PartStateFlags::DISABLED) {
                t.fg_disabled
            } else {
                t.fg
            };
            let icon_sz = t.icon_size as f64;
            let gap = t.gap as f64;
            let text_style = t.control_text(fg);
            if label_owned.is_empty() {
                if let Some(svg) = &icon {
                    cx.draw_svg(
                        Rect {
                            x: rect.x + ((rect.width - icon_sz) * 0.5).round(),
                            y: rect.y + ((rect.height - icon_sz) * 0.5).round(),
                            width: icon_sz,
                            height: icon_sz,
                        },
                        svg.clone(),
                        fg,
                    );
                }
            } else {
                let x0 = rect.x + t.pad_x as f64;
                let mut cur_x = x0;
                if let Some(svg) = &icon {
                    cx.draw_svg(
                        Rect {
                            x: cur_x,
                            y: rect.y + ((rect.height - icon_sz) * 0.5).round(),
                            width: icon_sz,
                            height: icon_sz,
                        },
                        svg.clone(),
                        fg,
                    );
                    cur_x += icon_sz + gap;
                }
                let lh = t.line_height as f64;
                cx.draw_text_left(
                    Rect {
                        x: cur_x,
                        y: rect.y + ((rect.height - lh) * 0.5).round(),
                        width: (rect.x + rect.width - cur_x - t.pad_x as f64).max(0.0),
                        height: lh,
                    },
                    &label_owned,
                    text_style,
                );
            }
        })
}
