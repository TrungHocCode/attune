//! Design tokens resolved from a live `StyleSheet` (`styles/theme.toml`).
//!
//! Default control standard (4px spatial grid, `border-box`, neutral monochrome):
//! - `ctrl_height = 32`, `font_size = 12`, `line_height = 16`
//! - `pad_y = 8`, `pad_x = 8`, `radius_ctrl = 8`, `icon_size = 16`, `gap = 8`
//! - Interactive ramp: `Default` (`surface_elevated`) -> `Hover` (`surface_hover`)
//!   -> `Pressed` (`surface_active`, slightly brighter on dark / darker on light).
//!
//! You own this file — customize colors, radii, or dimensions freely!

use uicraft::prelude::*;

#[derive(Debug, Clone, Copy)]
pub struct GeistTokens {
    pub canvas: Color,
    pub surface: Color,
    pub surface_elevated: Color,
    pub surface_hover: Color,
    pub surface_active: Color,
    pub surface_disabled: Color,
    pub border: Color,
    pub border_hover: Color,
    pub border_active: Color,
    pub border_strong: Color,
    pub border_disabled: Color,
    pub fg: Color,
    pub fg_muted: Color,
    pub fg_disabled: Color,
    pub primary_bg: Color,
    pub primary_fg: Color,
    pub primary_hover: Color,
    pub accent: Color,
    pub success: Color,
    pub warning: Color,
    pub danger: Color,
    pub ring: Color,
    pub ctrl_height: f32,
    pub font_size: f32,
    pub line_height: f32,
    pub pad_y: f32,
    pub pad_x: f32,
    pub icon_size: f32,
    pub gap: f32,
    pub radius_card: f32,
    pub radius_ctrl: f32,
}

impl Default for GeistTokens {
    fn default() -> Self {
        Self::geist_dark()
    }
}

impl GeistTokens {
    pub const fn geist_dark() -> Self {
        Self {
            canvas: Color::from_rgb8(9, 9, 11),
            surface: Color::from_rgb8(15, 15, 18),
            surface_elevated: Color::from_rgb8(24, 24, 27),
            surface_hover: Color::from_rgb8(39, 39, 42),
            surface_active: Color::from_rgb8(50, 50, 56),
            surface_disabled: Color::from_rgb8(18, 18, 21),
            border: Color::from_rgb8(48, 48, 54),
            border_hover: Color::from_rgb8(82, 82, 91),
            border_active: Color::from_rgb8(99, 99, 110),
            border_strong: Color::from_rgb8(63, 63, 70),
            border_disabled: Color::from_rgb8(34, 34, 38),
            fg: Color::from_rgb8(250, 250, 250),
            fg_muted: Color::from_rgb8(161, 161, 170),
            fg_disabled: Color::from_rgb8(113, 113, 122),
            primary_bg: Color::from_rgb8(250, 250, 250),
            primary_fg: Color::from_rgb8(9, 9, 11),
            primary_hover: Color::from_rgb8(228, 228, 231),
            accent: Color::from_rgb8(59, 130, 246),
            success: Color::from_rgb8(34, 197, 94),
            warning: Color::from_rgb8(245, 158, 11),
            danger: Color::from_rgb8(239, 68, 68),
            ring: Color::from_rgb8(56, 189, 248),
            ctrl_height: 32.0,
            font_size: 12.0,
            line_height: 16.0,
            pad_y: 8.0,
            pad_x: 8.0,
            icon_size: 16.0,
            gap: 8.0,
            radius_card: 12.0,
            radius_ctrl: 8.0,
        }
    }

    pub fn from_sheet(sheet: &StyleSheet) -> Self {
        let d = Self::geist_dark();
        Self {
            canvas: sheet.color("canvas").unwrap_or(d.canvas),
            surface: sheet.color("surface").unwrap_or(d.surface),
            surface_elevated: sheet
                .color("surface_elevated")
                .unwrap_or(d.surface_elevated),
            surface_hover: sheet.color("surface_hover").unwrap_or(d.surface_hover),
            surface_active: sheet.color("surface_active").unwrap_or(d.surface_active),
            surface_disabled: sheet
                .color("surface_disabled")
                .unwrap_or(d.surface_disabled),
            border: sheet.color("border").unwrap_or(d.border),
            border_hover: sheet.color("border_hover").unwrap_or(d.border_hover),
            border_active: sheet.color("border_active").unwrap_or(d.border_active),
            border_strong: sheet.color("border_strong").unwrap_or(d.border_strong),
            border_disabled: sheet.color("border_disabled").unwrap_or(d.border_disabled),
            fg: sheet.color("fg").unwrap_or(d.fg),
            fg_muted: sheet.color("fg_muted").unwrap_or(d.fg_muted),
            fg_disabled: sheet.color("fg_disabled").unwrap_or(d.fg_disabled),
            primary_bg: sheet.color("primary_bg").unwrap_or(d.primary_bg),
            primary_fg: sheet.color("primary_fg").unwrap_or(d.primary_fg),
            primary_hover: sheet.color("primary_hover").unwrap_or(d.primary_hover),
            accent: sheet.color("accent").unwrap_or(d.accent),
            success: sheet.color("success").unwrap_or(d.success),
            warning: sheet.color("warning").unwrap_or(d.warning),
            danger: sheet.color("danger").unwrap_or(d.danger),
            ring: sheet.color("ring").unwrap_or(d.ring),
            ctrl_height: sheet.number("ctrl_height").unwrap_or(d.ctrl_height),
            font_size: sheet.number("font_size").unwrap_or(d.font_size),
            line_height: sheet.number("line_height").unwrap_or(d.line_height),
            pad_y: sheet.number("pad_y").unwrap_or(d.pad_y),
            pad_x: sheet.number("pad_x").unwrap_or(d.pad_x),
            icon_size: sheet.number("icon_size").unwrap_or(d.icon_size),
            gap: sheet.number("gap").unwrap_or(d.gap),
            radius_card: sheet.number("radius_card").unwrap_or(d.radius_card),
            radius_ctrl: sheet.number("radius_ctrl").unwrap_or(d.radius_ctrl),
        }
    }

    #[inline]
    pub const fn rgb(c: Color) -> (u8, u8, u8) {
        (c.r, c.g, c.b)
    }

    /// Standard control `taffy::Style` (`height = 32px`, `padding = 8×12px`, `gap = 8px`).
    pub fn control_layout(&self, width: f32) -> taffy::Style {
        taffy::Style {
            size: taffy::Size {
                width: taffy::Dimension::length(width),
                height: taffy::Dimension::length(self.ctrl_height),
            },
            padding: taffy::Rect {
                left: taffy::LengthPercentage::length(self.pad_x),
                right: taffy::LengthPercentage::length(self.pad_x),
                top: taffy::LengthPercentage::length(self.pad_y),
                bottom: taffy::LengthPercentage::length(self.pad_y),
            },
            gap: taffy::Size {
                width: taffy::LengthPercentage::length(self.gap),
                height: taffy::LengthPercentage::length(self.gap),
            },
            ..Default::default()
        }
    }

    /// Square icon-only control layout (`32×32px`).
    pub fn icon_control_layout(&self) -> taffy::Style {
        taffy::Style {
            size: taffy::Size {
                width: taffy::Dimension::length(self.ctrl_height),
                height: taffy::Dimension::length(self.ctrl_height),
            },
            ..Default::default()
        }
    }

    /// Shared neutral interactive control `Style`:
    /// `Default` -> `Hover` -> `Pressed` (brighter on dark / darker on light) -> `Focus` -> `Disabled`.
    pub fn interactive_style(&self) -> Style {
        Style::new()
            .base(
                BoxStyle::new()
                    .bg(self.surface_elevated)
                    .border(1.0, self.border)
                    .radius(self.radius_ctrl)
                    .text(self.font_size, false, Self::rgb(self.fg)),
            )
            .when(
                PartStateFlags::HOVER,
                BoxStyle::new()
                    .bg(self.surface_hover)
                    .border(1.0, self.border_hover),
            )
            .when(
                PartStateFlags::PRESSED,
                BoxStyle::new()
                    .bg(self.surface_active)
                    .border(1.0, self.border_active),
            )
            .when(
                PartStateFlags::DISABLED,
                BoxStyle::new()
                    .bg(self.surface_disabled)
                    .border(1.0, self.border_disabled)
                    .text(self.font_size, false, Self::rgb(self.fg_disabled)),
            )
            .when(
                PartStateFlags::FOCUS_VISIBLE,
                BoxStyle::new()
                    .border(1.0, self.border_hover)
                    .focus_ring(2.0, 2.0, self.ring),
            )
    }

    /// Shared surface container style for popovers, menus, dialogs, and panels.
    pub fn surface_style(&self) -> Style {
        Style::new().base(
            BoxStyle::new()
                .bg(self.surface)
                .border(1.0, self.border)
                .radius(self.radius_card),
        )
    }

    /// Shared floating overlay surface style with soft drop shadow.
    pub fn overlay_style(&self) -> Style {
        Style::new().base(
            BoxStyle::new()
                .bg(self.surface)
                .border(1.0, self.border_strong)
                .radius(self.radius_card)
                .shadow(24.0, 0.0, 8.0, Color::from_rgba8(0, 0, 0, 140))
                .text(self.font_size, false, Self::rgb(self.fg)),
        )
    }

    /// Standard `TextStyle` for control labels (`font_size = 12`, `line_height = 16`).
    pub fn control_text(&self, color: Color) -> TextStyle {
        TextStyle::new(self.font_size, Self::rgb(color))
            .weight(500)
            .line_height(self.line_height / self.font_size.max(1.0))
    }
}
