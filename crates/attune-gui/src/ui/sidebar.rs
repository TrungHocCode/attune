//! Neutral Desktop Sidebar / Navigation Rail recipe (`expanded = 220px`, `collapsed = 48px`).
//! Spec: `item h=32 · font=12 · lh=16 · pad=8x8 · r=8 · icon=16 · gap=8`.
//! Installed via `uicraft add sidebar`. Override `.style(...)` freely whenever needed.

use std::sync::LazyLock;

use uicraft::prelude::*;

use super::tokens::GeistTokens;

pub const SIDEBAR_EXPANDED_WIDTH: f32 = 220.0;
pub const SIDEBAR_COLLAPSED_WIDTH: f32 = 48.0;

// Lucide panel-left-close and panel-left-open, https://lucide.dev.
// ISC License
// Copyright (c) 2026 Lucide Icons and Contributors
//
// Permission to use, copy, modify, and/or distribute this software for any
// purpose with or without fee is hereby granted, provided that the above
// copyright notice and this permission notice appear in all copies.
// THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
// WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
// MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
// ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
// WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
// ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
// OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
static PANEL_LEFT_CLOSE: LazyLock<Option<SvgIcon>> = LazyLock::new(|| {
    SvgIcon::parse(
        r#"<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
  <rect width="18" height="18" x="3" y="3" rx="2" />
  <path d="M9 3v18" />
  <path d="m16 15-3-3 3-3" />
</svg>"#,
    )
    .ok()
});
static PANEL_LEFT_OPEN: LazyLock<Option<SvgIcon>> = LazyLock::new(|| {
    SvgIcon::parse(
        r#"<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
  <rect width="18" height="18" x="3" y="3" rx="2" />
  <path d="M9 3v18" />
  <path d="m14 9 3 3-3 3" />
</svg>"#,
    )
    .ok()
});

pub fn sidebar_container_part(
    id: NodeId,
    height: f32,
    collapsed: bool,
    aria_label: &'static str,
    tokens: &GeistTokens,
) -> PartSpec {
    let width = if collapsed {
        SIDEBAR_COLLAPSED_WIDTH
    } else {
        SIDEBAR_EXPANDED_WIDTH
    };
    sidebar_container_part_with_width(id, width, height, aria_label, tokens)
}

pub fn sidebar_container_part_with_width(
    id: NodeId,
    width: f32,
    height: f32,
    aria_label: &'static str,
    tokens: &GeistTokens,
) -> PartSpec {
    let mut layout = flex_col(tokens.gap * 0.5);
    layout.size = taffy::Size {
        width: taffy::Dimension::length(width),
        height: taffy::Dimension::length(height),
    };
    layout.flex_shrink = 0.0;
    layout.padding = taffy::Rect::length(tokens.pad_x);

    PartSpec::new(id)
        .layout(layout)
        .semantics(SemanticsNode::new(id, Role::Navigation, aria_label))
        .style(Style::new().base(BoxStyle::new().bg(tokens.surface)))
}

pub fn sidebar_section_header_part(
    id: NodeId,
    title: impl Into<String>,
    collapsed: bool,
    tokens: &GeistTokens,
) -> PartSpec {
    let text = if collapsed {
        String::new()
    } else {
        title.into()
    };
    let t = *tokens;
    PartSpec::new(id)
        .layout(taffy::Style {
            size: taffy::Size {
                width: taffy::Dimension::percent(1.0),
                height: taffy::Dimension::length(if collapsed { 8.0 } else { 24.0 }),
            },
            ..Default::default()
        })
        .render_slot(move |cx, rect, _| {
            if !text.is_empty() {
                cx.draw_text_left(
                    Rect {
                        x: rect.x + t.pad_x as f64,
                        y: rect.y + 4.0,
                        width: (rect.width - t.pad_x as f64 * 2.0).max(0.0),
                        height: t.line_height as f64,
                    },
                    &text,
                    TextStyle::new(t.font_size - 1.0, GeistTokens::rgb(t.fg_muted)).weight(600),
                );
            }
        })
}

pub fn sidebar_item_style(tokens: &GeistTokens) -> Style {
    Style::new()
        .base(
            BoxStyle::new()
                .bg(tokens.surface)
                .radius(tokens.radius_ctrl)
                .text(tokens.font_size, false, GeistTokens::rgb(tokens.fg_muted)),
        )
        .when(
            PartStateFlags::SELECTED,
            BoxStyle::new().bg(tokens.surface_elevated).text(
                tokens.font_size,
                true,
                GeistTokens::rgb(tokens.fg),
            ),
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
            PartStateFlags::DISABLED,
            BoxStyle::new().text(
                tokens.font_size,
                false,
                GeistTokens::rgb(tokens.fg_disabled),
            ),
        )
        .when(
            PartStateFlags::FOCUS_VISIBLE,
            BoxStyle::new().focus_ring(2.0, 2.0, tokens.ring),
        )
}

pub fn sidebar_item_button_part(
    button: &Button,
    label: &'static str,
    icon_svg: Option<&'static str>,
    active: bool,
    collapsed: bool,
    tokens: &GeistTokens,
) -> PartSpec {
    sidebar_item_part_inner(
        button.id(),
        label,
        icon_svg,
        active,
        button.is_pressed(),
        collapsed,
        button.is_disabled(),
        tokens,
    )
}

pub fn sidebar_item_part(
    id: NodeId,
    label: &'static str,
    icon_svg: Option<&'static str>,
    active: bool,
    collapsed: bool,
    disabled: bool,
    tokens: &GeistTokens,
) -> PartSpec {
    sidebar_item_part_inner(
        id, label, icon_svg, active, false, collapsed, disabled, tokens,
    )
}

#[allow(clippy::too_many_arguments)]
fn sidebar_item_part_inner(
    id: NodeId,
    label: &'static str,
    icon_svg: Option<&'static str>,
    active: bool,
    pressed: bool,
    collapsed: bool,
    disabled: bool,
    tokens: &GeistTokens,
) -> PartSpec {
    let t = *tokens;
    let icon = icon_svg.and_then(|src| SvgIcon::parse(src).ok());
    let layout = if collapsed {
        tokens.icon_control_layout()
    } else {
        taffy::Style {
            size: taffy::Size {
                width: taffy::Dimension::percent(1.0),
                height: taffy::Dimension::length(tokens.ctrl_height),
            },
            ..Default::default()
        }
    };

    PartSpec::new(id)
        .layout(layout)
        .interactive(!disabled)
        .state(
            PartState::new()
                .with_flag(PartStateFlags::SELECTED, active)
                .with_flag(PartStateFlags::PRESSED, pressed)
                .with_flag(PartStateFlags::DISABLED, disabled),
        )
        .semantics(
            SemanticsNode::new(id, Role::Button, label)
                .with_pressed(if active {
                    CheckedState::Checked
                } else {
                    CheckedState::Unchecked
                })
                .with_disabled(disabled),
        )
        .style(sidebar_item_style(tokens))
        .render_slot(move |cx, rect, state| {
            let fg = if disabled || state.flags.contains(PartStateFlags::DISABLED) {
                t.fg_disabled
            } else if active
                || pressed
                || state.flags.contains(PartStateFlags::HOVER)
                || state.flags.contains(PartStateFlags::PRESSED)
            {
                t.fg
            } else {
                t.fg_muted
            };
            let icon_sz = t.icon_size as f64;
            if collapsed {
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
                } else if let Some(ch) = label.chars().next() {
                    let s = ch.to_string();
                    cx.draw_text_centered(rect, &s, t.control_text(fg));
                }
            } else {
                let mut x = rect.x + t.pad_x as f64;
                if let Some(svg) = &icon {
                    cx.draw_svg(
                        Rect {
                            x,
                            y: rect.y + ((rect.height - icon_sz) * 0.5).round(),
                            width: icon_sz,
                            height: icon_sz,
                        },
                        svg.clone(),
                        fg,
                    );
                    x += icon_sz + t.gap as f64;
                }
                let lh = t.line_height as f64;
                cx.draw_text_left(
                    Rect {
                        x,
                        y: rect.y + ((rect.height - lh) * 0.5).round(),
                        width: (rect.x + rect.width - x - t.pad_x as f64).max(0.0),
                        height: lh,
                    },
                    label,
                    t.control_text(fg),
                );
            }
        })
}

/// WAI-ARIA APG Vertical `TabList` container for sidebar navigation views (`↑`/`↓`/`Home`/`End`).
pub fn sidebar_nav_tablist_part(
    id: NodeId,
    aria_label: &'static str,
    tokens: &GeistTokens,
) -> PartSpec {
    let mut layout = flex_col(tokens.gap * 0.5);
    layout.size.width = taffy::Dimension::percent(1.0);

    PartSpec::new(id).layout(layout).semantics(
        SemanticsNode::new(id, Role::TabList, aria_label).with_orientation(Orientation::Vertical),
    )
}

/// WAI-ARIA APG Vertical `Tab` item wired to `Tabs::vertical(...)`.
#[allow(clippy::too_many_arguments)]
pub fn sidebar_tab_item_part(
    tabs: &Tabs,
    id: NodeId,
    label: &'static str,
    icon_svg: Option<&'static str>,
    panel_id: NodeId,
    collapsed: bool,
    disabled: bool,
    pos_in_set: usize,
    set_size: usize,
    tokens: &GeistTokens,
) -> PartSpec {
    let active = tabs.is_selected(id);
    let pressed = tabs.is_pressed(id);
    sidebar_item_part_inner(
        id, label, icon_svg, active, pressed, collapsed, disabled, tokens,
    )
    .semantics(
        SemanticsNode::new(id, Role::Tab, label)
            .with_selected(active)
            .with_controls([panel_id])
            .with_pos_in_set(pos_in_set)
            .with_set_size(set_size)
            .with_disabled(disabled),
    )
}

fn sidebar_toggle_style(tokens: &GeistTokens) -> Style {
    tokens.interactive_style().when(
        PartStateFlags::NONE,
        BoxStyle::new().border(0.0, Color::TRANSPARENT),
    )
}

pub fn sidebar_toggle_button_part(
    button: &Button,
    sidebar_id: NodeId,
    collapsed: bool,
    tokens: &GeistTokens,
) -> PartSpec {
    let mut part = sidebar_toggle_part(button.id(), collapsed, tokens)
        .interactive(!button.is_disabled())
        .state(
            PartState::new()
                .with_flag(PartStateFlags::PRESSED, button.is_pressed())
                .with_flag(PartStateFlags::DISABLED, button.is_disabled()),
        );
    if let Some(semantics) = &mut part.semantics {
        semantics.controls.push(sidebar_id);
        semantics.disabled = button.is_disabled();
    }
    part
}

pub fn sidebar_toggle_part(id: NodeId, collapsed: bool, tokens: &GeistTokens) -> PartSpec {
    let (label, icon) = if collapsed {
        ("Expand sidebar", &*PANEL_LEFT_OPEN)
    } else {
        ("Collapse sidebar", &*PANEL_LEFT_CLOSE)
    };
    let tokens = *tokens;
    PartSpec::new(id)
        .layout(tokens.icon_control_layout())
        .interactive(true)
        .semantics(SemanticsNode::new(id, Role::Button, label).with_expanded(!collapsed))
        .style(sidebar_toggle_style(&tokens))
        .render_slot(move |cx, rect, state| {
            if let Some(icon) = icon {
                let size = f64::from(tokens.icon_size);
                let color = if state.is_disabled() {
                    tokens.fg_disabled
                } else {
                    tokens.fg
                };
                cx.draw_svg(
                    Rect {
                        x: rect.x + ((rect.width - size) * 0.5).round(),
                        y: rect.y + ((rect.height - size) * 0.5).round(),
                        width: size,
                        height: size,
                    },
                    icon.clone(),
                    color,
                );
            }
        })
}
