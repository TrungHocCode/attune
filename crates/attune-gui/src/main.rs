//! Native desktop GUI shell for `attune`, built with UICraft + Geist registry recipes.
//!
//! Run from the repository root:
//! `cargo run --manifest-path crates/attune-gui/Cargo.toml`

mod models_view;
mod ui;

use std::path::Path;
use std::sync::mpsc::{self, Receiver};

use attune_hal::HardwareInfo;
use uicraft::prelude::*;

use crate::models_view::ModelsState;
use crate::ui::badge::badge_part;
use crate::ui::button::button_part;
use crate::ui::card::card_part;
use crate::ui::description_list::{
    DescriptionListRows, DescriptionOverflow, description_list_container_part,
};
use crate::ui::resizable::resizable_overlay_handle_part;
use crate::ui::sidebar::{
    SIDEBAR_COLLAPSED_WIDTH, SIDEBAR_EXPANDED_WIDTH, sidebar_container_part_with_width,
    sidebar_nav_tablist_part, sidebar_section_header_part, sidebar_tab_item_part,
    sidebar_toggle_button_part,
};
use crate::ui::status_bar::{
    STATUS_BAR_HEIGHT, status_bar_container_part, status_bar_item_part, status_bar_separator_part,
};
use crate::ui::tokens::GeistTokens;

// ---- Node IDs ---------------------------------------------------------------

const ID_ROOT: NodeId = NodeId(0);
const ID_BODY_ROW: NodeId = NodeId(1);
const ID_SIDEBAR: NodeId = NodeId(2);
const ID_SIDEBAR_TOP: NodeId = NodeId(3);
const ID_BRAND: NodeId = NodeId(4);
const ID_SIDEBAR_TOGGLE: NodeId = NodeId(5);
const ID_NAV_HEADER: NodeId = NodeId(6);
const ID_SIDEBAR_RESIZE: NodeId = NodeId(7);
const ID_NAV_TABLIST: NodeId = NodeId(8);

const TIMER_SHORTCUTS: TimerId = TimerId(1);
const WAKE_QUICK_BW: u64 = 1;
const SC_TOGGLE_SIDEBAR: ShortcutId = ShortcutId(1);
const SC_TAB_HARDWARE: ShortcutId = ShortcutId(11);
const SC_TAB_MODELS: ShortcutId = ShortcutId(12);
const SC_TAB_TUNE: ShortcutId = ShortcutId(13);
const SC_TAB_SERVE: ShortcutId = ShortcutId(14);

const SIDEBAR_MIN_WIDTH: f64 = 160.0;
const SIDEBAR_MAX_WIDTH: f64 = 360.0;
const SIDEBAR_RESIZE_STEP: f64 = 16.0;

const ID_NAV_HARDWARE: NodeId = NodeId(10);
const ID_NAV_MODELS: NodeId = NodeId(11);
const ID_NAV_TUNE: NodeId = NodeId(12);
const ID_NAV_SERVE: NodeId = NodeId(13);

const ID_MAIN: NodeId = NodeId(20);
const ID_HEADER_ROW: NodeId = NodeId(21);
const ID_HEADER_TITLE: NodeId = NodeId(22);
const ID_HEADER_BADGE: NodeId = NodeId(23);
const ID_BTN_REDETECT: NodeId = NodeId(24);

const ID_HW_ROW_TOP: NodeId = NodeId(30);
const ID_CPU_COL: NodeId = NodeId(31);
const ID_CPU_HEADING: NodeId = NodeId(32);
const ID_CPU_LIST: NodeId = NodeId(33);
const ID_GPU_COL: NodeId = NodeId(34);
const ID_GPU_HEADING: NodeId = NodeId(35);
const ID_GPU_LIST: NodeId = NodeId(36);
const ID_HW_ROW_BOTTOM: NodeId = NodeId(37);
const ID_CACHE_COL: NodeId = NodeId(38);
const ID_CACHE_HEADING: NodeId = NodeId(39);
const ID_CACHE_LIST: NodeId = NodeId(40);
const ID_MEM_COL: NodeId = NodeId(41);
const ID_MEM_HEADING: NodeId = NodeId(42);
const ID_MEM_LIST: NodeId = NodeId(43);

const ID_PLACEHOLDER_CARD: NodeId = NodeId(50);

const ID_STATUS_BAR: NodeId = NodeId(60);
const ID_STATUS_APP: NodeId = NodeId(61);
const ID_STATUS_SEP_1: NodeId = NodeId(62);
const ID_STATUS_CPU: NodeId = NodeId(63);
const ID_STATUS_SEP_2: NodeId = NodeId(64);
const ID_STATUS_RAM: NodeId = NodeId(65);
const ID_STATUS_SEP_3: NodeId = NodeId(66);
const ID_STATUS_GPU: NodeId = NodeId(67);

const ID_CPU_ROW_BASE: u64 = 100;
const ID_GPU_ROW_BASE: u64 = 200;
const ID_CACHE_ROW_BASE: u64 = 300;
const ID_MEM_ROW_BASE: u64 = 400;

// ---- Minimal 16px SVG Icons (24x24 viewBox) ---------------------------------

const ICON_CPU: &str = r#"<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 15h3M1 9h3M1 15h3"/></svg>"#;
const ICON_MODELS: &str = r#"<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/></svg>"#;
const ICON_TUNE: &str = r#"<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3M1 14h6M9 8h6M17 16h6"/></svg>"#;
const ICON_SERVE: &str = r#"<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>"#;

// ---- App State --------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tab {
    Hardware,
    Models,
    Tune,
    Serve,
}

impl Tab {
    const ALL: [Tab; 4] = [Tab::Hardware, Tab::Models, Tab::Tune, Tab::Serve];

    fn id(self) -> NodeId {
        match self {
            Tab::Hardware => ID_NAV_HARDWARE,
            Tab::Models => ID_NAV_MODELS,
            Tab::Tune => ID_NAV_TUNE,
            Tab::Serve => ID_NAV_SERVE,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Tab::Hardware => "Hardware",
            Tab::Models => "Models",
            Tab::Tune => "Tune & Profile",
            Tab::Serve => "Serve & Chat",
        }
    }

    fn icon_svg(self) -> &'static str {
        match self {
            Tab::Hardware => ICON_CPU,
            Tab::Models => ICON_MODELS,
            Tab::Tune => ICON_TUNE,
            Tab::Serve => ICON_SERVE,
        }
    }

    fn subtitle(self) -> &'static str {
        match self {
            Tab::Hardware => "Live CPU, memory, and GPU inventory detected via attune-hal",
            Tab::Models => "Catalog recommendations, fit analysis, and local GGUF drop zone",
            Tab::Tune => "Roofline sweep, layer offload slider, and JSON profile export",
            Tab::Serve => "OpenAI-compatible proxy, live /v1/metrics, and SSE streaming chat",
        }
    }
}

struct HardwareRows {
    cpu: Vec<(String, String)>,
    gpu: Vec<(String, String)>,
    cache: Vec<(String, String)>,
    mem: Vec<(String, String)>,
}

struct AttuneGuiApp {
    tree: UnstyledTree,
    description_rows: DescriptionListRows,
    tokens: GeistTokens,
    viewport: Size,
    focused: Option<NodeId>,
    hovered: Option<NodeId>,

    active_tab: Tab,
    sidebar_collapsed: bool,
    sidebar_resize: Resizable,
    sidebar_toggle_btn: Button,
    nav_tabs: Tabs,
    shortcuts: ShortcutRegistry,
    redetect_btn: Button,

    hardware: Result<HardwareInfo, String>,
    detect_count: u32,
    models: ModelsState,
    bw_rx: Option<Receiver<f64>>,
    bw_probe_started: bool,
}

impl AttuneGuiApp {
    fn new() -> Self {
        let tokens = load_tokens();
        let hardware = HardwareInfo::detect().map_err(|err| err.to_string());
        let platform = if cfg!(target_os = "macos") {
            PlatformProfile::MacOs
        } else {
            PlatformProfile::WindowsLinux
        };
        let models = ModelsState::new(hardware.as_ref().ok(), platform);
        let mut shortcuts = ShortcutRegistry::new(platform, TIMER_SHORTCUTS);
        for (id, key) in [
            (SC_TOGGLE_SIDEBAR, "b"),
            (SC_TAB_HARDWARE, "1"),
            (SC_TAB_MODELS, "2"),
            (SC_TAB_TUNE, "3"),
            (SC_TAB_SERVE, "4"),
        ] {
            shortcuts.register(ShortcutBinding {
                id,
                sequence: vec![KeyChord::primary(Key::Character(key.to_string()))],
                allow_in_text_input: false,
            });
        }
        Self {
            tree: UnstyledTree::new(ID_ROOT, "Attune GUI").without_layout_rounding(),
            description_rows: DescriptionListRows::default(),
            tokens,
            viewport: Size {
                width: 1080.0,
                height: 680.0,
            },
            focused: None,
            hovered: None,
            active_tab: Tab::Hardware,
            sidebar_collapsed: false,
            sidebar_resize: Resizable::new(
                ID_SIDEBAR_RESIZE,
                Orientation::Horizontal,
                SIDEBAR_MIN_WIDTH,
                SIDEBAR_MAX_WIDTH,
                SIDEBAR_EXPANDED_WIDTH as f64,
                SIDEBAR_RESIZE_STEP,
            ),
            sidebar_toggle_btn: Button::new(ID_SIDEBAR_TOGGLE),
            nav_tabs: Tabs::vertical(Tab::ALL.map(Tab::id), TabsActivationMode::Automatic),
            shortcuts,
            redetect_btn: Button::new(ID_BTN_REDETECT),
            hardware,
            detect_count: 1,
            models,
            bw_rx: None,
            bw_probe_started: false,
        }
    }

    fn maybe_start_bw_probe(&mut self, cx: &RuntimeCx) {
        if self.bw_probe_started {
            return;
        }
        let Some(proxy) = cx.event_proxy() else {
            return;
        };
        self.bw_probe_started = true;
        let (tx, rx) = mpsc::channel();
        self.bw_rx = Some(rx);
        std::thread::spawn(move || {
            if let Ok(res) = attune_bench::run_quick()
                && let Some(attune_bench::BandwidthReport::Quick(q)) = res.bandwidth
            {
                let _ = tx.send(q.read_gbps);
                let _ = proxy.wake(WAKE_QUICK_BW);
            }
        });
    }

    fn drain_bw_probe(&mut self) {
        if let Some(rx) = &self.bw_rx
            && let Ok(bw_gbps) = rx.try_recv()
        {
            self.models
                .set_measured_bandwidth(bw_gbps, self.hardware.as_ref().ok());
            self.bw_rx = None;
        }
    }

    fn set_active_tab(&mut self, tab: Tab) {
        self.active_tab = tab;
        let _ = self.nav_tabs.select(tab.id());
    }

    fn focus_stops(&self) -> Vec<NodeId> {
        let mut stops = vec![ID_SIDEBAR_TOGGLE, self.active_tab.id(), ID_SIDEBAR_RESIZE];
        match self.active_tab {
            Tab::Hardware => stops.push(ID_BTN_REDETECT),
            Tab::Models => stops.extend(self.models.focus_stops()),
            Tab::Tune | Tab::Serve => {}
        }
        stops
    }

    fn sync_focus(&mut self, target: Option<NodeId>) {
        self.focused = target;
        let _ = self
            .sidebar_toggle_btn
            .set_focused(target == Some(ID_SIDEBAR_TOGGLE));
        let nav_focus = target.filter(|id| Tab::ALL.iter().any(|t| t.id() == *id));
        let _ = self.nav_tabs.set_focused(nav_focus);
        let _ = self
            .sidebar_resize
            .set_focused(target == Some(ID_SIDEBAR_RESIZE));
        let _ = self
            .redetect_btn
            .set_focused(target == Some(ID_BTN_REDETECT));
        self.models.sync_focus(target);
    }

    fn is_sidebar_collapsed(&self) -> bool {
        self.sidebar_collapsed || self.sidebar_resize.is_collapsed()
    }

    fn sidebar_width(&self) -> f32 {
        if self.is_sidebar_collapsed() {
            SIDEBAR_COLLAPSED_WIDTH
        } else {
            self.sidebar_resize.primary_size() as f32
        }
    }

    fn build_sidebar(&mut self, body_height: f32) {
        let collapsed = self.is_sidebar_collapsed();
        let width = self.sidebar_width();

        self.tree.add_part(
            Some(ID_BODY_ROW),
            sidebar_container_part_with_width(
                ID_SIDEBAR,
                width,
                body_height,
                "Primary navigation",
                &self.tokens,
            ),
        );

        // Top bar inside sidebar: brand label (when expanded) + collapse toggle
        let top_height = self.tokens.ctrl_height + 4.0;
        let mut top_layout = flex_row(self.tokens.gap);
        top_layout.size = taffy::Size {
            width: taffy::Dimension::percent(1.0),
            height: taffy::Dimension::length(top_height),
        };
        self.tree.add_part(
            Some(ID_SIDEBAR),
            PartSpec::new(ID_SIDEBAR_TOP).layout(top_layout),
        );

        if !collapsed {
            let fg = GeistTokens::rgb(self.tokens.fg);
            let muted = GeistTokens::rgb(self.tokens.fg_muted);
            self.tree.add_part(
                Some(ID_SIDEBAR_TOP),
                PartSpec::new(ID_BRAND)
                    .layout(taffy::Style {
                        flex_grow: 1.0,
                        size: taffy::Size {
                            width: taffy::Dimension::auto(),
                            height: taffy::Dimension::length(top_height),
                        },
                        ..Default::default()
                    })
                    .render_slot(move |cx, rect, _| {
                        cx.draw_text_left(
                            Rect {
                                x: rect.x + 4.0,
                                y: rect.y + 1.0,
                                width: (rect.width - 8.0).max(0.0),
                                height: 18.0,
                            },
                            "attune",
                            TextStyle::new(15.0, fg).weight(700),
                        );
                        cx.draw_text_left(
                            Rect {
                                x: rect.x + 4.0,
                                y: rect.y + 19.0,
                                width: (rect.width - 8.0).max(0.0),
                                height: 14.0,
                            },
                            "UICraft GUI",
                            TextStyle::new(10.5, muted),
                        );
                    }),
            );
        }

        self.tree.add_part(
            Some(ID_SIDEBAR_TOP),
            sidebar_toggle_button_part(
                &self.sidebar_toggle_btn,
                ID_SIDEBAR,
                collapsed,
                &self.tokens,
            ),
        );

        self.tree.add_part(
            Some(ID_SIDEBAR),
            sidebar_section_header_part(ID_NAV_HEADER, "WORKSPACE", collapsed, &self.tokens),
        );

        self.tree.add_part(
            Some(ID_SIDEBAR),
            sidebar_nav_tablist_part(ID_NAV_TABLIST, "Workspace views", &self.tokens),
        );

        let tab_count = Tab::ALL.len();
        for (idx, tab) in Tab::ALL.into_iter().enumerate() {
            self.tree.add_part(
                Some(ID_NAV_TABLIST),
                sidebar_tab_item_part(
                    &self.nav_tabs,
                    tab.id(),
                    tab.label(),
                    Some(tab.icon_svg()),
                    ID_MAIN,
                    collapsed,
                    false,
                    idx + 1,
                    tab_count,
                    &self.tokens,
                ),
            );
        }

        // Zero-gap overlay splitter handle straddling the sidebar/content seam (0px layout footprint, 6px hit zone)
        self.tree.add_part(
            Some(ID_BODY_ROW),
            resizable_overlay_handle_part(
                &self.sidebar_resize,
                ID_SIDEBAR_RESIZE,
                Orientation::Horizontal,
                width,
                body_height,
                "Resize sidebar",
                &self.tokens,
            ),
        );
    }

    fn build_main_content(&mut self, body_height: f32) {
        let pad = 24.0_f32;
        let content_w = (self.viewport.width as f32 - self.sidebar_width() - pad * 2.0).max(240.0);

        self.tree.add_part(
            Some(ID_BODY_ROW),
            PartSpec::new(ID_MAIN)
                .layout(taffy::Style {
                    flex_direction: taffy::FlexDirection::Column,
                    flex_grow: 1.0,
                    padding: taffy::Rect::length(pad),
                    gap: taffy::Size {
                        width: taffy::LengthPercentage::length(16.0),
                        height: taffy::LengthPercentage::length(16.0),
                    },
                    size: taffy::Size {
                        width: taffy::Dimension::auto(),
                        height: taffy::Dimension::length(body_height),
                    },
                    ..Default::default()
                })
                .semantics(
                    SemanticsNode::new(ID_MAIN, Role::TabPanel, self.active_tab.label())
                        .with_labelled_by([self.active_tab.id()]),
                ),
        );

        // Header row: title + status badge + action button
        self.tree.add_part(
            Some(ID_MAIN),
            PartSpec::new(ID_HEADER_ROW).layout(taffy::Style {
                flex_direction: taffy::FlexDirection::Row,
                gap: taffy::Size {
                    width: taffy::LengthPercentage::length(self.tokens.gap),
                    height: taffy::LengthPercentage::length(0.0),
                },
                size: taffy::Size {
                    width: taffy::Dimension::percent(1.0),
                    height: taffy::Dimension::length(46.0),
                },
                ..Default::default()
            }),
        );

        let title = self.active_tab.label();
        let subtitle = self.active_tab.subtitle();
        let fg = GeistTokens::rgb(self.tokens.fg);
        let muted = GeistTokens::rgb(self.tokens.fg_muted);
        self.tree.add_part(
            Some(ID_HEADER_ROW),
            PartSpec::new(ID_HEADER_TITLE)
                .layout(taffy::Style {
                    flex_grow: 1.0,
                    size: taffy::Size {
                        width: taffy::Dimension::auto(),
                        height: taffy::Dimension::length(46.0),
                    },
                    ..Default::default()
                })
                .render_slot(move |cx, rect, _| {
                    cx.draw_text_left(
                        Rect {
                            x: rect.x,
                            y: rect.y + 1.0,
                            width: rect.width,
                            height: 24.0,
                        },
                        title,
                        TextStyle::new(20.0, fg).weight(700),
                    );
                    cx.draw_text_left(
                        Rect {
                            x: rect.x,
                            y: rect.y + 27.0,
                            width: rect.width,
                            height: 16.0,
                        },
                        subtitle,
                        TextStyle::new(12.0, muted),
                    );
                }),
        );

        let badge_label = match &self.hardware {
            Ok(hw) if !hw.gpu.devices.is_empty() => "GPU Ready",
            Ok(_) => "CPU Only",
            Err(_) => "Detect Error",
        };
        self.tree.add_part(
            Some(ID_HEADER_ROW),
            badge_part(
                ID_HEADER_BADGE,
                badge_label,
                taffy::Style {
                    size: taffy::Size {
                        width: taffy::Dimension::length(92.0),
                        height: taffy::Dimension::length(28.0),
                    },
                    flex_shrink: 0.0,
                    ..Default::default()
                },
                &self.tokens,
            ),
        );

        match self.active_tab {
            Tab::Hardware => {
                let mut btn_layout = self.tokens.control_layout(116.0);
                btn_layout.flex_shrink = 0.0;
                self.tree.add_part(
                    Some(ID_HEADER_ROW),
                    button_part(&self.redetect_btn, "Re-detect", btn_layout, &self.tokens),
                );
                self.build_hardware_sections(content_w);
            }
            Tab::Models => {
                let avail_h = (body_height - pad * 2.0 - 46.0 - 16.0).max(260.0);
                self.models.build(
                    &mut self.tree,
                    &mut self.description_rows,
                    ID_MAIN,
                    content_w,
                    avail_h,
                    &self.tokens,
                );
            }
            Tab::Tune | Tab::Serve => {
                self.build_placeholder_card();
            }
        }
    }

    fn build_hardware_sections(&mut self, content_w: f32) {
        let hw_rows = self.hardware_rows();
        let col_gap = 16.0_f32;
        let half_w = ((content_w - col_gap) * 0.5).max(200.0);

        // Top 2-column row: CPU + GPU DescriptionLists
        self.tree.add_part(
            Some(ID_MAIN),
            PartSpec::new(ID_HW_ROW_TOP).layout(taffy::Style {
                flex_direction: taffy::FlexDirection::Row,
                gap: taffy::Size {
                    width: taffy::LengthPercentage::length(col_gap),
                    height: taffy::LengthPercentage::length(col_gap),
                },
                size: taffy::Size {
                    width: taffy::Dimension::percent(1.0),
                    height: taffy::Dimension::auto(),
                },
                ..Default::default()
            }),
        );

        self.add_inspector_section(
            ID_HW_ROW_TOP,
            ID_CPU_COL,
            ID_CPU_HEADING,
            ID_CPU_LIST,
            "CPU",
            "CPU hardware details",
            half_w,
            ID_CPU_ROW_BASE,
            &hw_rows.cpu,
        );
        self.add_inspector_section(
            ID_HW_ROW_TOP,
            ID_GPU_COL,
            ID_GPU_HEADING,
            ID_GPU_LIST,
            "GPU",
            "GPU hardware details",
            half_w,
            ID_GPU_ROW_BASE,
            &hw_rows.gpu,
        );

        // Bottom 2-column row: CPU Cache + Memory & System DescriptionLists
        self.tree.add_part(
            Some(ID_MAIN),
            PartSpec::new(ID_HW_ROW_BOTTOM).layout(taffy::Style {
                flex_direction: taffy::FlexDirection::Row,
                gap: taffy::Size {
                    width: taffy::LengthPercentage::length(col_gap),
                    height: taffy::LengthPercentage::length(col_gap),
                },
                size: taffy::Size {
                    width: taffy::Dimension::percent(1.0),
                    height: taffy::Dimension::auto(),
                },
                ..Default::default()
            }),
        );

        self.add_inspector_section(
            ID_HW_ROW_BOTTOM,
            ID_CACHE_COL,
            ID_CACHE_HEADING,
            ID_CACHE_LIST,
            "CPU Cache",
            "CPU cache topology details",
            half_w,
            ID_CACHE_ROW_BASE,
            &hw_rows.cache,
        );
        self.add_inspector_section(
            ID_HW_ROW_BOTTOM,
            ID_MEM_COL,
            ID_MEM_HEADING,
            ID_MEM_LIST,
            "Memory & System",
            "Memory and system details",
            half_w,
            ID_MEM_ROW_BASE,
            &hw_rows.mem,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn add_inspector_section(
        &mut self,
        parent: NodeId,
        col_id: NodeId,
        heading_id: NodeId,
        list_id: NodeId,
        heading: &'static str,
        aria_label: &'static str,
        width: f32,
        row_base: u64,
        rows: &[(String, String)],
    ) {
        let mut col_layout = flex_col(6.0);
        col_layout.size.width = taffy::Dimension::length(width);
        self.tree
            .add_part(Some(parent), PartSpec::new(col_id).layout(col_layout));

        let muted = GeistTokens::rgb(self.tokens.fg_muted);
        self.tree.add_part(
            Some(col_id),
            PartSpec::new(heading_id)
                .layout(taffy::Style {
                    size: taffy::Size {
                        width: taffy::Dimension::length(width),
                        height: taffy::Dimension::length(18.0),
                    },
                    ..Default::default()
                })
                .render_slot(move |cx, rect, _| {
                    cx.draw_text_left(rect, heading, TextStyle::new(11.5, muted).weight(600));
                }),
        );

        self.tree.add_part(
            Some(col_id),
            description_list_container_part(list_id, aria_label, width, &self.tokens),
        );

        let key_w = 104.0_f32;
        for (idx, (k, v)) in rows.iter().enumerate() {
            let show_divider = idx + 1 < rows.len();
            self.description_rows.add_row(
                &mut self.tree,
                list_id,
                NodeId(row_base + idx as u64),
                k,
                v,
                key_w,
                width,
                show_divider,
                DescriptionOverflow::Wrap,
                &self.tokens,
            );
        }
    }

    fn hardware_rows(&self) -> HardwareRows {
        match &self.hardware {
            Ok(hw) => {
                let clock = if hw.cpu.clock_ghz > 0.0 {
                    format!("{:.2} GHz max", hw.cpu.clock_ghz)
                } else {
                    "unknown".to_string()
                };
                let peak = if hw.cpu.theoretical_fp32_gflops > 0.0 {
                    format!("{:.1} GFLOPS", hw.cpu.theoretical_fp32_gflops)
                } else {
                    "unknown".to_string()
                };
                let simd_text = if hw.cpu.simd_flags.is_empty() {
                    hw.cpu.simd.clone()
                } else {
                    format!("{} ({} flags)", hw.cpu.simd, hw.cpu.simd_flags.len())
                };
                let cpu = vec![
                    ("Model".to_string(), hw.cpu.brand.clone()),
                    ("Vendor".to_string(), hw.cpu.vendor.clone()),
                    (
                        "Cores".to_string(),
                        format!(
                            "{} physical / {} logical",
                            hw.cpu.physical_cores, hw.cpu.logical_cores
                        ),
                    ),
                    ("SIMD".to_string(), simd_text),
                    ("Clock".to_string(), clock),
                    ("FP32 Peak".to_string(), peak),
                ];

                let mut gpu = vec![(
                    "Detected".to_string(),
                    format!("{} ({})", hw.gpu.count, hw.gpu.note),
                )];
                if hw.gpu.devices.is_empty() {
                    gpu.push((
                        "Adapter".to_string(),
                        "No discrete GPU detected".to_string(),
                    ));
                } else {
                    for (idx, dev) in hw.gpu.devices.iter().enumerate() {
                        let prefix = if hw.gpu.devices.len() > 1 {
                            format!("#{} ", idx + 1)
                        } else {
                            String::new()
                        };
                        let vram_total = dev
                            .vram_total_bytes
                            .map(|b| {
                                format!("{:.2} GB ({} MiB)", bytes_to_gb(b), b / (1024 * 1024))
                            })
                            .unwrap_or_else(|| "unknown".to_string());
                        let vram_free = dev
                            .vram_free_bytes
                            .map(|b| {
                                format!("{:.2} GB ({} MiB)", bytes_to_gb(b), b / (1024 * 1024))
                            })
                            .unwrap_or_else(|| "unknown".to_string());
                        let driver = dev.driver.clone().unwrap_or_else(|| "unknown".to_string());
                        gpu.push((format!("{prefix}Adapter"), dev.name.clone()));
                        gpu.push((format!("{prefix}Vendor"), dev.vendor.clone()));
                        gpu.push((format!("{prefix}VRAM Total"), vram_total));
                        gpu.push((format!("{prefix}VRAM Free"), vram_free));
                        gpu.push((
                            format!("{prefix}Driver"),
                            format!("{driver} ({})", dev.source),
                        ));
                    }
                }

                let line_size = if hw.cache.line_size_bytes > 0 {
                    format!("{} B", hw.cache.line_size_bytes)
                } else {
                    "unknown".to_string()
                };
                let cache = vec![
                    (
                        "L1 Data (L1d)".to_string(),
                        format_cache_bytes(hw.cache.l1d_bytes),
                    ),
                    (
                        "L1 Inst (L1i)".to_string(),
                        format_cache_bytes(hw.cache.l1i_bytes),
                    ),
                    (
                        "L2 Cache".to_string(),
                        format_cache_bytes(hw.cache.l2_bytes),
                    ),
                    (
                        "L3 Cache".to_string(),
                        format_cache_bytes(hw.cache.l3_bytes),
                    ),
                    ("Cache Line".to_string(), line_size),
                ];

                let ram_pct = if hw.memory.total_bytes > 0 {
                    (hw.memory.available_bytes as f64 / hw.memory.total_bytes as f64) * 100.0
                } else {
                    0.0
                };
                let dram_spec = if hw.memory.speed_mts > 0 || hw.memory.channels > 0 {
                    format!("{} MT/s · {} ch", hw.memory.speed_mts, hw.memory.channels)
                } else {
                    "unknown (DMI unavailable)".to_string()
                };
                let dram_bw = if hw.memory.theoretical_bandwidth_gbps > 0.0 {
                    format!("{:.1} GB/s", hw.memory.theoretical_bandwidth_gbps)
                } else {
                    "unknown".to_string()
                };
                let mem = vec![
                    (
                        "RAM Total".to_string(),
                        format!(
                            "{:.2} GB ({} MiB)",
                            hw.memory.total_gb,
                            hw.memory.total_bytes / (1024 * 1024)
                        ),
                    ),
                    (
                        "RAM Free".to_string(),
                        format!("{:.2} GB ({:.0}% free)", hw.memory.available_gb, ram_pct),
                    ),
                    ("DRAM Spec".to_string(), dram_spec),
                    ("DRAM Peak".to_string(), dram_bw),
                    (
                        "NUMA".to_string(),
                        format!("{} node ({})", hw.numa.nodes, hw.numa.note),
                    ),
                    (
                        "OS / Run".to_string(),
                        format!("{} · detect #{}", hw.os, self.detect_count),
                    ),
                ];
                HardwareRows {
                    cpu,
                    gpu,
                    cache,
                    mem,
                }
            }
            Err(err) => HardwareRows {
                cpu: vec![("Error".to_string(), err.clone())],
                gpu: vec![("Status".to_string(), "Unavailable".to_string())],
                cache: vec![("Status".to_string(), "Unavailable".to_string())],
                mem: vec![("Status".to_string(), "Unavailable".to_string())],
            },
        }
    }

    fn build_placeholder_card(&mut self) {
        let heading = self.active_tab.label();
        let detail = match self.active_tab {
            Tab::Models => {
                "Next step: wire attune catalog recommend DataGrid, GPU/CPU fit filter, and GGUF FileDropZone."
            }
            Tab::Tune => {
                "Next step: wire attune-tune config sweep, GPU layer Slider, KV cache Switch, and profile save."
            }
            Tab::Serve => {
                "Next step: wire attune-serve launcher, live /v1/metrics bar, and SSE streaming chat."
            }
            Tab::Hardware => "",
        };
        let fg = GeistTokens::rgb(self.tokens.fg);
        let muted = GeistTokens::rgb(self.tokens.fg_muted);

        let layout = taffy::Style {
            size: taffy::Size {
                width: taffy::Dimension::percent(1.0),
                height: taffy::Dimension::length(128.0),
            },
            ..Default::default()
        };
        self.tree.add_part(
            Some(ID_MAIN),
            card_part(ID_PLACEHOLDER_CARD, layout, &self.tokens).render_slot(move |cx, rect, _| {
                cx.draw_text_left(
                    Rect {
                        x: rect.x + 20.0,
                        y: rect.y + 22.0,
                        width: (rect.width - 40.0).max(0.0),
                        height: 22.0,
                    },
                    &format!("{heading} — Ready to build"),
                    TextStyle::new(15.0, fg).weight(600),
                );
                cx.draw_text_left(
                    Rect {
                        x: rect.x + 20.0,
                        y: rect.y + 54.0,
                        width: (rect.width - 40.0).max(0.0),
                        height: 36.0,
                    },
                    detail,
                    TextStyle::new(12.0, muted),
                );
            }),
        );
    }

    fn build_status_bar(&mut self) {
        let width = self.viewport.width as f32;
        self.tree.add_part(
            None,
            status_bar_container_part(ID_STATUS_BAR, width, "Application status", &self.tokens),
        );

        let (cpu_txt, ram_txt, gpu_txt) = match &self.hardware {
            Ok(hw) => {
                let cpu = format!("CPU {}C/{}T", hw.cpu.physical_cores, hw.cpu.logical_cores);
                let ram = format!(
                    "RAM {:.1}/{:.1} GB",
                    hw.memory.available_gb, hw.memory.total_gb
                );
                let gpu = hw
                    .gpu
                    .devices
                    .first()
                    .map(|g| {
                        let vram = g
                            .vram_total_bytes
                            .map(|b| format!("{:.1} GB", bytes_to_gb(b)))
                            .unwrap_or_else(|| "n/a".to_string());
                        format!("{} ({vram})", g.name)
                    })
                    .unwrap_or_else(|| "CPU only".to_string());
                (cpu, ram, gpu)
            }
            Err(_) => (
                "CPU n/a".to_string(),
                "RAM n/a".to_string(),
                "Detect error".to_string(),
            ),
        };

        self.tree.add_part(
            Some(ID_STATUS_BAR),
            status_bar_item_part(
                ID_STATUS_APP,
                "attune-gui 0.6.0",
                112.0,
                false,
                &self.tokens,
            ),
        );
        self.tree.add_part(
            Some(ID_STATUS_BAR),
            status_bar_separator_part(ID_STATUS_SEP_1, &self.tokens),
        );
        self.tree.add_part(
            Some(ID_STATUS_BAR),
            status_bar_item_part(ID_STATUS_CPU, cpu_txt, 92.0, false, &self.tokens),
        );
        self.tree.add_part(
            Some(ID_STATUS_BAR),
            status_bar_separator_part(ID_STATUS_SEP_2, &self.tokens),
        );
        self.tree.add_part(
            Some(ID_STATUS_BAR),
            status_bar_item_part(ID_STATUS_RAM, ram_txt, 128.0, false, &self.tokens),
        );
        self.tree.add_part(
            Some(ID_STATUS_BAR),
            status_bar_separator_part(ID_STATUS_SEP_3, &self.tokens),
        );
        self.tree.add_part(
            Some(ID_STATUS_BAR),
            status_bar_item_part(ID_STATUS_GPU, gpu_txt, 280.0, false, &self.tokens),
        );
    }
}

fn load_tokens() -> GeistTokens {
    for candidate in ["styles/theme.toml", "crates/attune-gui/styles/theme.toml"] {
        if Path::new(candidate).is_file()
            && let Ok(sheet) = StyleSheet::from_file(candidate)
        {
            return GeistTokens::from_sheet(&sheet);
        }
    }
    GeistTokens::geist_dark()
}

fn bytes_to_gb(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0 * 1024.0)
}

fn format_cache_bytes(bytes: u64) -> String {
    const KB: u64 = 1024;
    const MB: u64 = KB * 1024;
    if bytes == 0 {
        "unknown".to_string()
    } else if bytes >= MB {
        format!("{:.1} MB", bytes as f64 / MB as f64)
    } else if bytes >= KB {
        format!("{} KB", bytes / KB)
    } else {
        format!("{bytes} B")
    }
}

impl App for AttuneGuiApp {
    fn on_event(&mut self, event: InputEvent, cx: &mut RuntimeCx) {
        if let InputEvent::UserWakeup(WAKE_QUICK_BW) = event {
            self.drain_bw_probe();
            cx.request_redraw();
            return;
        }
        self.drain_bw_probe();

        if let InputEvent::PointerMoved { target, .. } = event {
            self.hovered = target;
        }

        let vis = self.tree.on_input_event(&event);
        cx.apply_effects(&vis);

        let in_text_input = self.active_tab == Tab::Models && self.models.is_search_focused();

        // Global shortcuts: Ctrl/Cmd+B (toggle sidebar), Ctrl/Cmd+1..4 (switch tab)
        if let InputEvent::KeyDown {
            ref key,
            repeat,
            modifiers,
        } = event
        {
            let sc_eff =
                self.shortcuts
                    .handle_key_down(key, modifiers, repeat, in_text_input, cx.now());
            let mut handled_shortcut = false;
            for e in &sc_eff {
                if let Effect::ShortcutTriggered(id) = *e {
                    handled_shortcut = true;
                    match id {
                        SC_TOGGLE_SIDEBAR => self.sidebar_collapsed = !self.sidebar_collapsed,
                        SC_TAB_HARDWARE => self.set_active_tab(Tab::Hardware),
                        SC_TAB_MODELS => {
                            self.set_active_tab(Tab::Models);
                            self.maybe_start_bw_probe(cx);
                        }
                        SC_TAB_TUNE => self.set_active_tab(Tab::Tune),
                        SC_TAB_SERVE => self.set_active_tab(Tab::Serve),
                        _ => {}
                    }
                    cx.request_redraw();
                }
            }
            cx.apply_effects(&sc_eff);
            if handled_shortcut {
                return;
            }

            // WAI-ARIA APG roving landmark Tab / Shift+Tab cycling
            if matches!(key, Key::Tab) && !modifiers.ctrl && !modifiers.alt && !modifiers.meta {
                let stops = self.focus_stops();
                let next = if let Some(cur) = self.focused {
                    if let Some(pos) = stops.iter().position(|&id| id == cur) {
                        if modifiers.shift {
                            stops[(pos + stops.len() - 1) % stops.len()]
                        } else {
                            stops[(pos + 1) % stops.len()]
                        }
                    } else if modifiers.shift {
                        *stops.last().unwrap()
                    } else {
                        stops[0]
                    }
                } else if modifiers.shift {
                    *stops.last().unwrap()
                } else {
                    stops[0]
                };
                self.sync_focus(Some(next));
                cx.request_redraw();
                return;
            }
        }
        if let InputEvent::TimerFired(id) = event {
            self.shortcuts.handle_timer(id);
        }

        let mut eff = self.sidebar_resize.handle_event(&event);
        if self.sidebar_resize.is_dragging() {
            self.sidebar_collapsed = false;
        }
        eff.extend(self.sidebar_toggle_btn.handle_event(&event));
        eff.extend(self.nav_tabs.handle_event(&event));
        let sidebar_has_focus = matches!(
            self.focused,
            Some(id)
                if id == ID_SIDEBAR_TOGGLE
                    || id == ID_SIDEBAR_RESIZE
                    || Tab::ALL.iter().any(|t| t.id() == id)
        );
        if self.active_tab == Tab::Hardware {
            eff.extend(self.redetect_btn.handle_event(&event));
        } else if self.active_tab == Tab::Models
            && (!matches!(event, InputEvent::KeyDown { .. }) || !sidebar_has_focus)
        {
            eff.extend(
                self.models
                    .handle_event(&event, cx.now(), self.hardware.as_ref().ok()),
            );
        }

        let mut next_focus: Option<Option<NodeId>> = None;
        for e in &eff {
            match e {
                Effect::SetFocus(id) => next_focus = Some(Some(*id)),
                Effect::ClearFocus => {
                    if next_focus.is_none() {
                        next_focus = Some(None);
                    }
                }
                Effect::SelectionChanged(selected) => {
                    if let Some(&id) = selected.first()
                        && let Some(tab) = Tab::ALL.iter().copied().find(|t| t.id() == id)
                    {
                        self.active_tab = tab;
                        if tab == Tab::Models {
                            self.maybe_start_bw_probe(cx);
                        }
                    }
                }
                Effect::Activated(id) => {
                    if *id == ID_SIDEBAR_TOGGLE {
                        self.sidebar_collapsed = !self.sidebar_collapsed;
                    } else if let Some(tab) = Tab::ALL.iter().copied().find(|t| t.id() == *id) {
                        self.set_active_tab(tab);
                        if tab == Tab::Models {
                            self.maybe_start_bw_probe(cx);
                        }
                    } else if *id == ID_BTN_REDETECT {
                        self.hardware = HardwareInfo::detect().map_err(|err| err.to_string());
                        self.detect_count = self.detect_count.saturating_add(1);
                        self.models.recompute(self.hardware.as_ref().ok());
                    }
                }
                _ => {}
            }
        }
        if let Some(target) = next_focus {
            self.sync_focus(target);
        }

        cx.apply_effects(&eff);
    }

    fn layout(&mut self, viewport: Size) {
        self.layout_window_with_text(WindowId::PRIMARY, viewport, 1.0, &mut TextEngine::new());
    }

    fn layout_window_with_text(
        &mut self,
        window_id: WindowId,
        viewport: Size,
        scale: f32,
        text_engine: &mut TextEngine,
    ) {
        if !window_id.is_primary() {
            return;
        }
        self.viewport = viewport;
        let body_height = (viewport.height as f32 - STATUS_BAR_HEIGHT).max(200.0);

        let root = taffy::Style {
            flex_direction: taffy::FlexDirection::Column,
            size: taffy::Size {
                width: taffy::Dimension::length(viewport.width as f32),
                height: taffy::Dimension::length(viewport.height as f32),
            },
            ..Default::default()
        };
        self.tree.begin_frame(root, self.focused);

        self.tree.add_part(
            None,
            PartSpec::new(ID_BODY_ROW).layout(taffy::Style {
                flex_direction: taffy::FlexDirection::Row,
                flex_grow: 1.0,
                size: taffy::Size {
                    width: taffy::Dimension::percent(1.0),
                    height: taffy::Dimension::length(body_height),
                },
                ..Default::default()
            }),
        );

        self.build_sidebar(body_height);
        self.build_main_content(body_height);
        self.build_status_bar();

        self.tree.compute_layout(viewport);
        if self.description_rows.update_wrapped_heights(
            &mut self.tree,
            text_engine,
            scale,
            &self.tokens,
        ) {
            self.tree.compute_layout(viewport);
        }
    }

    fn hit_test(&self, point: Point) -> Option<NodeId> {
        self.tree.hit_test(point)
    }

    fn cursor_for(&self, hovered: Option<NodeId>, _captured: bool) -> CursorIcon {
        if self.sidebar_resize.is_dragging() || hovered == Some(ID_SIDEBAR_RESIZE) {
            CursorIcon::ColResize
        } else {
            self.tree.cursor_for(hovered)
        }
    }

    fn paint(&mut self, cx: &mut PaintCx<'_>) {
        cx.fill_rounded_rect(
            Rect {
                x: 0.0,
                y: 0.0,
                width: self.viewport.width,
                height: self.viewport.height,
            },
            0.0,
            self.tokens.canvas,
        );
        self.tree.paint(cx, self.hovered);
    }

    fn semantics(&self) -> Option<SemanticsTree> {
        Some(self.tree.semantics_tree())
    }
}

fn main() {
    let config = WindowConfig::new("Attune — Local LLM Hardware Tuner", 1080.0, 680.0)
        .with_min_size(760.0, 480.0);
    uicraft::run(config, AttuneGuiApp::new());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_sidebar_svg_icons_parse() {
        for tab in Tab::ALL {
            assert!(
                SvgIcon::parse(tab.icon_svg()).is_ok(),
                "invalid SVG for {:?}",
                tab
            );
        }
    }

    #[test]
    fn registry_sidebar_collapse_tab_switch_and_wai_aria() {
        let viewport = Size {
            width: 1080.0,
            height: 680.0,
        };
        let mut harness = TestHarness::new(AttuneGuiApp::new(), viewport);

        // Initial WAI-ARIA audit
        let initial = harness.semantics().expect("App must export SemanticsTree");
        let violations = audit_semantics_tree(&initial);
        assert!(violations.is_empty(), "ARIA violations: {violations:?}");
        assert!(!harness.app().sidebar_collapsed);
        assert_eq!(harness.app().active_tab, Tab::Hardware);

        // Collapse and re-expand sidebar via registry toggle
        harness.click_node(ID_SIDEBAR_TOGGLE);
        assert!(harness.app().sidebar_collapsed);
        let collapsed_tree = harness.semantics().expect("semantics");
        assert!(audit_semantics_tree(&collapsed_tree).is_empty());

        harness.click_node(ID_SIDEBAR_TOGGLE);
        assert!(!harness.app().sidebar_collapsed);

        // Navigate tabs
        harness.click_node(ID_NAV_MODELS);
        assert_eq!(harness.app().active_tab, Tab::Models);
        assert!(audit_semantics_tree(&harness.semantics().expect("sem")).is_empty());

        harness.click_node(ID_NAV_TUNE);
        assert_eq!(harness.app().active_tab, Tab::Tune);

        harness.click_node(ID_NAV_SERVE);
        assert_eq!(harness.app().active_tab, Tab::Serve);

        harness.click_node(ID_NAV_HARDWARE);
        assert_eq!(harness.app().active_tab, Tab::Hardware);

        // Re-detect hardware live
        let before = harness.app().detect_count;
        harness.click_node(ID_BTN_REDETECT);
        assert_eq!(harness.app().detect_count, before + 1);

        let final_tree = harness.semantics().expect("semantics");
        assert!(audit_semantics_tree(&final_tree).is_empty());
    }

    #[test]
    fn sidebar_resizable_handle_drags_and_keeps_wai_aria_clean() {
        let viewport = Size {
            width: 1080.0,
            height: 680.0,
        };
        let mut harness = TestHarness::new(AttuneGuiApp::new(), viewport);
        let initial_w = harness.app().sidebar_width();
        assert!((initial_w - SIDEBAR_EXPANDED_WIDTH).abs() < 1.0);

        // Drag the splitter handle 60px to the right via real hit-testing
        let handle_x = initial_w as f64 + 2.0;
        let handle_y = 200.0;
        harness.pointer_down(Point {
            x: handle_x,
            y: handle_y,
        });
        harness.move_pointer(Point {
            x: handle_x + 60.0,
            y: handle_y,
        });
        harness.pointer_up(Point {
            x: handle_x + 60.0,
            y: handle_y,
        });

        let resized_w = harness.app().sidebar_width();
        assert!(
            resized_w > initial_w + 50.0,
            "expected sidebar to widen, got {resized_w} from {initial_w}"
        );

        let tree = harness.semantics().expect("semantics");
        let violations = audit_semantics_tree(&tree);
        assert!(violations.is_empty(), "ARIA violations: {violations:?}");
    }

    #[test]
    fn sidebar_wai_aria_vertical_tabs_keyboard_and_shortcuts() {
        let viewport = Size {
            width: 1080.0,
            height: 680.0,
        };
        let mut harness = TestHarness::new(AttuneGuiApp::new(), viewport);

        // Verify WAI-ARIA roles: TabList(Vertical) -> Tab(selected, controls=ID_MAIN) -> TabPanel(labelled_by)
        let sem = harness.semantics().expect("sem");
        assert!(audit_semantics_tree(&sem).is_empty());
        let tablist = sem
            .nodes
            .iter()
            .find(|n| n.id == ID_NAV_TABLIST)
            .expect("tablist");
        assert_eq!(tablist.role, Role::TabList);
        assert_eq!(tablist.orientation, Some(Orientation::Vertical));
        let toggle = sem
            .nodes
            .iter()
            .find(|n| n.id == ID_SIDEBAR_TOGGLE)
            .expect("toggle");
        assert_eq!(toggle.controls, vec![ID_SIDEBAR]);
        let panel = sem.nodes.iter().find(|n| n.id == ID_MAIN).expect("panel");
        assert_eq!(panel.role, Role::TabPanel);
        assert_eq!(panel.labelled_by, vec![ID_NAV_HARDWARE]);

        // Tab -> Toggle -> Tab -> Active Tab -> ArrowDown -> Models -> End -> Serve -> Home -> Hardware
        harness.press_key(Key::Tab);
        assert_eq!(harness.app().focused, Some(ID_SIDEBAR_TOGGLE));
        harness.press_key(Key::Tab);
        assert_eq!(harness.app().focused, Some(ID_NAV_HARDWARE));
        harness.press_key(Key::ArrowDown);
        assert_eq!(harness.app().active_tab, Tab::Models);
        harness.press_key(Key::End);
        assert_eq!(harness.app().active_tab, Tab::Serve);
        harness.press_key(Key::Home);
        assert_eq!(harness.app().active_tab, Tab::Hardware);

        // Tab -> Resize splitter -> ArrowRight widens sidebar
        let w_before = harness.app().sidebar_width();
        harness.press_key(Key::Tab);
        assert_eq!(harness.app().focused, Some(ID_SIDEBAR_RESIZE));
        harness.press_key(Key::ArrowRight);
        assert!(harness.app().sidebar_width() > w_before);

        // Ctrl/Cmd+B toggles sidebar, Ctrl/Cmd+3 jumps to Tune
        let primary = if cfg!(target_os = "macos") {
            Modifiers {
                meta: true,
                ..Default::default()
            }
        } else {
            Modifiers {
                ctrl: true,
                ..Default::default()
            }
        };
        harness.press_key_with(Key::Character("b".into()), primary);
        assert!(harness.app().sidebar_collapsed);
        harness.press_key_with(Key::Character("b".into()), primary);
        assert!(!harness.app().sidebar_collapsed);
        harness.press_key_with(Key::Character("3".into()), primary);
        assert_eq!(harness.app().active_tab, Tab::Tune);

        assert!(audit_semantics_tree(&harness.semantics().expect("sem")).is_empty());
    }

    #[test]
    fn hardware_tab_exposes_all_detect_sections_including_cache() {
        let viewport = Size {
            width: 1080.0,
            height: 680.0,
        };
        let harness = TestHarness::new(AttuneGuiApp::new(), viewport);
        let sem = harness.semantics().expect("semantics");
        assert!(audit_semantics_tree(&sem).is_empty());

        for region_id in [ID_CPU_LIST, ID_GPU_LIST, ID_CACHE_LIST, ID_MEM_LIST] {
            assert!(
                sem.nodes.iter().any(|n| n.id == region_id),
                "missing hardware section {region_id:?}"
            );
        }
        assert!(
            sem.nodes
                .iter()
                .any(|n| n.label.starts_with("L1 Data (L1d):")),
            "expected L1d cache row"
        );
        assert!(
            sem.nodes.iter().any(|n| n.label.starts_with("L3 Cache:")),
            "expected L3 cache row"
        );
        assert!(
            sem.nodes.iter().any(|n| n.label.starts_with("DRAM Spec:")),
            "expected DRAM Spec row"
        );
    }

    #[test]
    fn description_list_rows_auto_wrap_without_overlapping_when_narrow() {
        let narrow = Size {
            width: 760.0,
            height: 680.0,
        };
        let harness = TestHarness::new(AttuneGuiApp::new(), narrow);
        assert!(audit_semantics_tree(&harness.semantics().expect("semantics")).is_empty());
        let r0 = harness
            .app()
            .tree
            .bounds_of(NodeId(ID_CPU_ROW_BASE))
            .expect("cpu row 0");
        let r1 = harness
            .app()
            .tree
            .bounds_of(NodeId(ID_CPU_ROW_BASE + 1))
            .expect("cpu row 1");
        assert!(
            r1.y >= r0.y + r0.height - 0.01,
            "row 1 must sit cleanly below wrapped row 0: r0={r0:?}, r1={r1:?}"
        );
    }

    #[test]
    fn left_anchored_labels_move_monotonically_when_the_window_grows_left() {
        use uicraft::runtime::DrawCmd;

        let mut app = AttuneGuiApp::new();
        app.hardware = Err("Hardware unavailable".into());
        let mut text_engine = TextEngine::new();
        let mut scene = Scene::new();

        for scale in [1.0_f32, 1.25, 1.5] {
            let mut previous = None;
            let initial_width = (800.0 * scale) as i32;
            for width in initial_width..initial_width + 64 {
                let viewport = Size {
                    width: f64::from(width) / f64::from(scale),
                    height: 680.0,
                };
                app.layout_window_with_text(WindowId::PRIMARY, viewport, scale, &mut text_engine);
                scene.clear_commands();
                app.paint(&mut PaintCx::new(viewport, &mut scene));

                let label_x = scene
                    .commands()
                    .iter()
                    .find_map(|cmd| match cmd {
                        DrawCmd::DrawText {
                            rect,
                            text,
                            align: TextAlign::Left,
                            ..
                        } if text.as_ref() == "Status" => Some(rect.x),
                        _ => None,
                    })
                    .expect("left-aligned label in the right inspector column");
                // Keep the screen-space right edge at zero while moving the window's left edge.
                let screen_x = (label_x as f32 * scale).round() as i32 - width;
                if let Some(before) = previous {
                    assert!(
                        (before - 1..=before).contains(&screen_x),
                        "label jumped from {before} to {screen_x} at width {width}, scale {scale}"
                    );
                }
                previous = Some(screen_x);
            }
            assert!(audit_semantics_tree(&app.semantics().expect("semantics")).is_empty());
        }
    }

    #[test]
    fn models_tab_recommends_filters_sorts_and_passes_wai_aria() {
        use crate::models_view::{
            ID_MODELS_ALL_QUANTS, ID_MODELS_DEV_CPU, ID_MODELS_FILE_LIST, ID_MODELS_FITS_ONLY,
            ID_MODELS_GRID, ID_MODELS_META_LIST, ID_MODELS_SEARCH, encode_cell_id,
        };
        use attune_tune::Device;

        let viewport = Size {
            width: 1080.0,
            height: 680.0,
        };
        let mut harness = TestHarness::new(AttuneGuiApp::new(), viewport);

        // Switch to Models tab
        harness.click_node(ID_NAV_MODELS);
        assert_eq!(harness.app().active_tab, Tab::Models);
        assert!(harness.app().models.total_catalog_models() > 0);
        assert!(harness.app().models.visible_count() > 0);

        let sem = harness.semantics().expect("semantics");
        let violations = audit_semantics_tree(&sem);
        assert!(violations.is_empty(), "ARIA violations: {violations:?}");
        for id in [ID_MODELS_GRID, ID_MODELS_META_LIST, ID_MODELS_FILE_LIST] {
            assert!(
                sem.nodes.iter().any(|n| n.id == id),
                "missing models node {id:?}"
            );
        }

        // Select second visible row via clicking a DataGrid cell
        if harness.app().models.visible_count() >= 2 {
            let first_id = harness
                .app()
                .models
                .selected_row()
                .map(|r| (r.model_id.clone(), r.quant));
            harness.click_node(encode_cell_id(1, 0));
            let second_id = harness
                .app()
                .models
                .selected_row()
                .map(|r| (r.model_id.clone(), r.quant));
            assert_ne!(first_id, second_id);
        }

        // Filter via Search input
        let before_search = harness.app().models.visible_count();
        harness.click_node(ID_MODELS_SEARCH);
        harness.type_text("qwen3");
        let after_search = harness.app().models.visible_count();
        assert!(after_search > 0 && after_search <= before_search);
        assert!(
            harness
                .app()
                .models
                .selected_row()
                .is_some_and(|r| r.model_id.contains("qwen3"))
        );

        // Switch device to CPU & toggle filters
        harness.click_node(ID_MODELS_DEV_CPU);
        assert_eq!(harness.app().models.selected_device(), Device::Cpu);
        harness.click_node(ID_MODELS_FITS_ONLY);
        assert!(harness.app().models.fits_only_toggle.is_toggled());
        harness.click_node(ID_MODELS_ALL_QUANTS);
        assert!(harness.app().models.all_quants_toggle.is_toggled());

        let final_sem = harness.semantics().expect("semantics");
        let final_violations = audit_semantics_tree(&final_sem);
        assert!(
            final_violations.is_empty(),
            "ARIA violations after interactions: {final_violations:?}"
        );
    }
}
