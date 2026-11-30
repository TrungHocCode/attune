//! Models tab: catalog recommendation `DataGrid`, filters, and selected-model inspector.

use std::cmp::Ordering;
use std::ops::Range;
use std::path::PathBuf;

use attune_estimate::model::registry::{load_catalog, Catalog, CatalogFile, CatalogModel};
use attune_estimate::{gpu_bandwidth_gbps, HwInputs, GPU_DECODE_EFFICIENCY};
use attune_hal::{GpuDevice, HardwareInfo};
use attune_tune::recommend::{catalog_rows, recommend, RecommendOptions, RecommendRow, Verdict};
use attune_tune::{Device, GpuTarget, GPU_PREFILL_TFLOPS};
use uicraft::behaviors::DragBehavior;
use uicraft::prelude::*;

use crate::ui::data_grid::{
    data_grid_cell_part, data_grid_column_header_part, data_grid_sortable_column_header_parts,
    paint_data_grid_dividers, DataGridCellOverflow,
};
use crate::ui::description_list::{
    description_list_container_part, DescriptionListRows, DescriptionOverflow,
};
use crate::ui::input::input_part;
use crate::ui::segmented_control::segmented_item_part;
use crate::ui::toggle::toggle_part;
use crate::ui::tokens::GeistTokens;

// ---- Node IDs (500..9000 reserved for Models view) --------------------------

pub const ID_MODELS_TOOLBAR: NodeId = NodeId(500);
pub const ID_MODELS_SEARCH: NodeId = NodeId(501);
pub const ID_MODELS_DEV_GROUP: NodeId = NodeId(502);
pub const ID_MODELS_DEV_AUTO: NodeId = NodeId(503);
pub const ID_MODELS_DEV_GPU: NodeId = NodeId(504);
pub const ID_MODELS_DEV_CPU: NodeId = NodeId(505);
pub const ID_MODELS_FITS_ONLY: NodeId = NodeId(506);
pub const ID_MODELS_ALL_QUANTS: NodeId = NodeId(507);
pub const ID_MODELS_SUMMARY: NodeId = NodeId(508);

pub const ID_MODELS_GRID: NodeId = NodeId(520);
pub const ID_MODELS_GRID_HDR: NodeId = NodeId(521);
const ID_MODELS_GRID_CLIP_END: NodeId = NodeId(522);
const ID_MODELS_GRID_HDR_CLIP_END: NodeId = NodeId(523);
const ID_MODELS_GRID_CONTAINER: NodeId = NodeId(524);
pub const ID_MODELS_SCROLLBAR: NodeId = NodeId(525);
const ID_MODELS_COL_BASE: u64 = 530;
const ID_MODELS_COL_HEADER_BASE: u64 = 540;

const ID_MODELS_DETAIL_ROW: NodeId = NodeId(560);
const ID_MODELS_META_COL: NodeId = NodeId(561);
const ID_MODELS_META_HEADING: NodeId = NodeId(562);
pub const ID_MODELS_META_LIST: NodeId = NodeId(563);
const ID_MODELS_FILE_COL: NodeId = NodeId(564);
const ID_MODELS_FILE_HEADING: NodeId = NodeId(565);
pub const ID_MODELS_FILE_LIST: NodeId = NodeId(566);

const ID_MODELS_META_ROW_BASE: u64 = 600;
const ID_MODELS_FILE_ROW_BASE: u64 = 650;

pub const ID_MODELS_ROW_BASE: u64 = 1000;
pub const ID_MODELS_CELL_BASE: u64 = 2000;
const CELLS_PER_ROW_STRIDE: u64 = 16;

const RECOMMEND_CTX: u32 = 4096;
const PROMPT_TOKENS: u64 = 512;
const GEN_TOKENS: u64 = 128;
const ROW_HEIGHT: f32 = 32.0;
const SCROLLBAR_INSET: f64 = 8.0;
const SCROLLBAR_MIN_THUMB: f64 = 24.0;

const COL_SPECS: [(&str, f64); 9] = [
    ("Model", 212.0),
    ("Quant", 66.0),
    ("Tier", 64.0),
    ("Download", 72.0),
    ("RAM", 66.0),
    ("Speed", 88.0),
    ("TTFT", 64.0),
    ("Runs on", 112.0),
    ("Fit", 84.0),
];

pub struct ModelsState {
    catalog: Catalog,
    catalog_date: String,
    catalog_origin: String,
    measured_bw_gbps: Option<f64>,
    estimate_bw_gbps: Option<f64>,
    estimate_note: Option<&'static str>,

    all_rows: Vec<RecommendRow>,
    visible_indices: Vec<usize>,

    pub search: TextInput,
    pub device_seg: SegmentedControl,
    pub fits_only_toggle: ToggleButton,
    pub all_quants_toggle: ToggleButton,
    pub grid: DataGrid,
    grid_body_height: f64,
    scrollbar_drag: DragBehavior,
    scrollbar_grab_offset: f64,
    scrollbar_focused: bool,
    device_seg_focused: bool,
    grid_focused: bool,
}

impl ModelsState {
    pub fn new(hardware: Option<&HardwareInfo>, platform: PlatformProfile) -> Self {
        let loaded = load_catalog(false);
        let catalog_date = loaded.date;
        let catalog_origin = loaded.origin.label().to_string();

        let columns: Vec<DataGridColumn> = COL_SPECS
            .iter()
            .enumerate()
            .map(|(i, (label, w))| {
                DataGridColumn::new(NodeId(ID_MODELS_COL_BASE + i as u64), *label, *w)
            })
            .collect();

        let dev_items = vec![
            SegmentItem::new(ID_MODELS_DEV_AUTO, "auto", "Auto"),
            SegmentItem::new(ID_MODELS_DEV_GPU, "gpu", "GPU"),
            SegmentItem::new(ID_MODELS_DEV_CPU, "cpu", "CPU"),
        ];

        let mut state = Self {
            catalog: loaded.catalog,
            catalog_date,
            catalog_origin,
            measured_bw_gbps: None,
            estimate_bw_gbps: None,
            estimate_note: None,
            all_rows: Vec::new(),
            visible_indices: Vec::new(),
            search: TextInput::single_line(ID_MODELS_SEARCH, "", platform),
            device_seg: SegmentedControl::new(
                ID_MODELS_DEV_GROUP,
                dev_items,
                Some(ID_MODELS_DEV_AUTO),
            ),
            fits_only_toggle: ToggleButton::new(ID_MODELS_FITS_ONLY, false),
            all_quants_toggle: ToggleButton::new(ID_MODELS_ALL_QUANTS, false),
            grid: DataGrid::new(
                ID_MODELS_GRID,
                ID_MODELS_GRID_HDR,
                columns,
                0,
                ROW_HEIGHT as f64,
                Size {
                    width: 828.0,
                    height: 224.0,
                },
                SelectionMode::Single,
            ),
            grid_body_height: 224.0,
            scrollbar_drag: DragBehavior::new(),
            scrollbar_grab_offset: 0.0,
            scrollbar_focused: false,
            device_seg_focused: false,
            grid_focused: false,
        };
        state.recompute(hardware);
        state
    }

    pub fn set_measured_bandwidth(&mut self, bw_gbps: f64, hardware: Option<&HardwareInfo>) {
        if bw_gbps.is_finite() && bw_gbps > 0.0 {
            self.measured_bw_gbps = Some(bw_gbps);
            self.recompute(hardware);
        }
    }

    pub fn selected_device(&self) -> Device {
        match self.device_seg.selected_value() {
            Some("gpu") => Device::Gpu,
            Some("cpu") => Device::Cpu,
            _ => Device::Auto,
        }
    }

    pub fn recompute(&mut self, hardware: Option<&HardwareInfo>) {
        self.estimate_bw_gbps = self.measured_bw_gbps.or_else(|| {
            let bandwidth = hardware?.memory.theoretical_bandwidth_gbps;
            (bandwidth.is_finite() && bandwidth > 0.0).then_some(bandwidth * 0.75)
        });
        let device = self.selected_device();
        match build_recommend_inputs(hardware, self.estimate_bw_gbps, device) {
            Ok((inputs, opts)) => {
                self.estimate_note = (device == Device::Auto
                    && opts.gpu.is_none()
                    && hardware.is_some_and(|hw| hw.gpu.devices.iter().any(is_discrete_gpu)))
                .then_some("GPU estimate unavailable");
                self.all_rows = recommend(&self.catalog.models, inputs, &opts);
            }
            Err(note) => {
                self.estimate_note = Some(note);
                self.all_rows = catalog_rows(&self.catalog.models);
            }
        }
        self.refresh_filtered_view();
    }

    pub fn refresh_filtered_view(&mut self) {
        let query = self.search.text().trim().to_ascii_lowercase();
        let fits_only = self.fits_only_toggle.is_toggled();
        let all_quants = self.all_quants_toggle.is_toggled();

        let mut indices: Vec<usize> = self
            .all_rows
            .iter()
            .enumerate()
            .filter(|(_, row)| {
                if !all_quants && row.quant.as_str() != "q4_k_m" && !row.pick && !row.star {
                    return false;
                }
                if fits_only && !matches!(row.verdict, Verdict::Fits | Verdict::Tight) {
                    return false;
                }
                if !query.is_empty() {
                    let in_name = row.display.to_ascii_lowercase().contains(&query)
                        || row.model_id.to_ascii_lowercase().contains(&query)
                        || row.quant.as_str().contains(&query)
                        || row.device.contains(&query)
                        || row.tier.label().contains(&query);
                    if !in_name {
                        return false;
                    }
                }
                true
            })
            .map(|(idx, _)| idx)
            .collect();

        if let Some(sort) = self.grid.sort_state() {
            indices.sort_by(|&a, &b| {
                let ra = &self.all_rows[a];
                let rb = &self.all_rows[b];
                let ord = compare_rows(ra, rb, sort.column_index);
                match sort.direction {
                    SortDirection::Ascending => ord,
                    SortDirection::Descending => ord.reverse(),
                    SortDirection::None => Ordering::Equal,
                }
            });
        }

        self.visible_indices = indices;
        self.grid.set_total_rows(self.visible_indices.len());
        if self.grid.selected_rows().is_empty() && !self.visible_indices.is_empty() {
            let _ = self.grid.select_row(0, false, false);
        }
    }

    pub fn selected_row(&self) -> Option<&RecommendRow> {
        let vis_idx = self.grid.selected_rows().iter().next().copied()?;
        let row_idx = *self.visible_indices.get(vis_idx)?;
        self.all_rows.get(row_idx)
    }

    pub fn catalog(&self) -> &Catalog {
        &self.catalog
    }

    pub fn measured_bandwidth(&self) -> Option<f64> {
        self.measured_bw_gbps
    }

    #[cfg(test)]
    pub fn visible_count(&self) -> usize {
        self.visible_indices.len()
    }

    #[cfg(test)]
    pub fn total_catalog_models(&self) -> usize {
        self.catalog.models.len()
    }

    pub fn is_search_focused(&self) -> bool {
        self.search.is_focused()
    }

    pub fn focus_stops(&self) -> impl Iterator<Item = NodeId> + '_ {
        [
            ID_MODELS_SEARCH,
            self.device_seg.selected_id().unwrap_or(ID_MODELS_DEV_AUTO),
            ID_MODELS_FITS_ONLY,
            ID_MODELS_ALL_QUANTS,
        ]
        .into_iter()
        .chain(
            self.grid
                .columns()
                .iter()
                .filter(|col| col.sortable)
                .map(|col| col.id),
        )
        .chain([ID_MODELS_GRID])
    }

    pub fn has_grid_focus(&self) -> bool {
        self.grid_focused || self.grid.focused_header().is_some() || self.scrollbar_focused
    }

    pub fn sync_focus(&mut self, target: Option<NodeId>) {
        let _ = self.search.set_focused(target == Some(ID_MODELS_SEARCH));
        self.device_seg_focused = matches!(
            target,
            Some(ID_MODELS_DEV_AUTO | ID_MODELS_DEV_GPU | ID_MODELS_DEV_CPU | ID_MODELS_DEV_GROUP)
        );
        let _ = self
            .fits_only_toggle
            .set_focused(target == Some(ID_MODELS_FITS_ONLY));
        let _ = self
            .all_quants_toggle
            .set_focused(target == Some(ID_MODELS_ALL_QUANTS));
        self.scrollbar_focused = target == Some(ID_MODELS_SCROLLBAR);
        self.grid.set_focused_header(target);
        self.grid_focused = matches!(target, Some(ID_MODELS_GRID))
            || target.is_some_and(|id| decode_cell_row(id).is_some());
    }

    pub fn handle_event(
        &mut self,
        event: &InputEvent,
        now: Timestamp,
        hardware: Option<&HardwareInfo>,
        tree: &UnstyledTree,
    ) -> Vec<Effect> {
        let prev_search = self.search.text().to_string();
        let prev_device = self.selected_device();
        let prev_fits = self.fits_only_toggle.is_toggled();
        let prev_all_quants = self.all_quants_toggle.is_toggled();
        let prev_sort = self.grid.sort_state();
        let is_key = matches!(event, InputEvent::KeyDown { .. } | InputEvent::KeyUp { .. });

        let mut eff = self.search.handle_event(event, now);
        if !is_key || self.device_seg_focused {
            eff.extend(self.device_seg.handle_event(event));
        }
        eff.extend(self.fits_only_toggle.handle_event(event));
        eff.extend(self.all_quants_toggle.handle_event(event));

        // Clicking any rendered DataGrid cell selects that visible row.
        if let InputEvent::PointerDown {
            button: PointerButton::Primary,
            target: Some(tid),
            ..
        } = event
            && let Some(vis_row) = decode_cell_row(*tid)
            && vis_row < self.visible_indices.len()
        {
            eff.extend(self.grid.select_row(vis_row, false, false));
            eff.push(Effect::SetFocus(ID_MODELS_GRID));
        }

        eff.extend(self.handle_scrollbar(event, tree));
        if !is_key || self.grid_focused || self.grid.focused_header().is_some() {
            eff.extend(self.grid.handle_event(event, self.grid_body_height));
        }

        if self.selected_device() != prev_device {
            self.recompute(hardware);
            eff.push(Effect::RequestRedraw);
        } else if self.search.text() != prev_search
            || self.fits_only_toggle.is_toggled() != prev_fits
            || self.all_quants_toggle.is_toggled() != prev_all_quants
            || self.grid.sort_state() != prev_sort
        {
            self.refresh_filtered_view();
            eff.push(Effect::RequestRedraw);
        }

        eff
    }

    fn scrollbar_track_length(&self) -> f64 {
        self.grid_body_height - 2.0 * SCROLLBAR_INSET
    }

    pub fn cancel_scrollbar_drag(&mut self) -> Vec<Effect> {
        self.scrollbar_drag.cancel()
    }

    pub fn is_scrollbar_dragging(&self) -> bool {
        self.scrollbar_drag.is_dragging()
    }

    fn handle_scrollbar(&mut self, event: &InputEvent, tree: &UnstyledTree) -> Vec<Effect> {
        match event {
            InputEvent::PointerDown {
                position,
                button: PointerButton::Primary,
                target: Some(ID_MODELS_SCROLLBAR),
            } => {
                let Some(thumb) = tree.bounds_of(ID_MODELS_SCROLLBAR) else {
                    return Vec::new();
                };
                self.scrollbar_grab_offset = position.y - thumb.y;
                let mut effects = self.scrollbar_drag.pointer_down(
                    PointerButton::Primary,
                    ID_MODELS_SCROLLBAR,
                    *position,
                );
                effects.push(Effect::SetFocus(ID_MODELS_SCROLLBAR));
                effects
            }
            InputEvent::PointerMoved { position, .. } => self.move_scrollbar(*position, tree),
            InputEvent::PointerUp {
                position,
                button: PointerButton::Primary,
                ..
            } => {
                let mut effects = self.move_scrollbar(*position, tree);
                effects.extend(self.scrollbar_drag.pointer_up(PointerButton::Primary));
                effects
            }
            InputEvent::WindowFocused(false)
            | InputEvent::KeyDown {
                key: Key::Escape, ..
            } => self.cancel_scrollbar_drag(),
            InputEvent::KeyDown { key, .. } if self.scrollbar_focused => {
                let offset = self.grid.scroll_offset().y;
                let step = f64::from(ROW_HEIGHT);
                let value = match key {
                    Key::ArrowUp => offset - step,
                    Key::ArrowDown => offset + step,
                    Key::PageUp => offset - self.grid_body_height,
                    Key::PageDown => offset + self.grid_body_height,
                    Key::Home => 0.0,
                    Key::End => self.grid.max_scroll_y(),
                    _ => return Vec::new(),
                };
                self.grid.scroll_to_y(value)
            }
            InputEvent::SemanticAction {
                target: ID_MODELS_SCROLLBAR,
                action,
            } if tree.bounds_of(ID_MODELS_SCROLLBAR).is_some() => {
                let offset = self.grid.scroll_offset().y;
                let step = f64::from(ROW_HEIGHT);
                match action {
                    SemanticAction::Focus => {
                        vec![Effect::SetFocus(ID_MODELS_SCROLLBAR), Effect::RequestRedraw]
                    }
                    SemanticAction::Increment => self.grid.scroll_to_y(offset + step),
                    SemanticAction::Decrement => self.grid.scroll_to_y(offset - step),
                    SemanticAction::SetValue(value) => self.grid.scroll_to_y(*value),
                    _ => Vec::new(),
                }
            }
            _ => Vec::new(),
        }
    }

    fn move_scrollbar(&mut self, position: Point, tree: &UnstyledTree) -> Vec<Effect> {
        if self.scrollbar_drag.pointer_move(position).is_none() {
            return Vec::new();
        }
        let track_length = self.scrollbar_track_length();
        let (Some(table), Some((_, thumb_height))) = (
            tree.bounds_of(ID_MODELS_GRID),
            self.grid.vertical_thumb(track_length, SCROLLBAR_MIN_THUMB),
        ) else {
            return self.cancel_scrollbar_drag();
        };
        let travel = track_length - thumb_height;
        if travel <= 0.0 {
            return self.cancel_scrollbar_drag();
        }

        // Overshooting an end doesn't change where the pointer grabbed the thumb.
        let track_top = table.y + f64::from(ROW_HEIGHT) + SCROLLBAR_INSET;
        let thumb_top = position.y - self.scrollbar_grab_offset;
        let position_on_track = ((thumb_top - track_top) / travel).clamp(0.0, 1.0);
        self.grid
            .scroll_to_y(position_on_track * self.grid.max_scroll_y())
    }

    pub fn build(
        &mut self,
        tree: &mut UnstyledTree,
        description_rows: &mut DescriptionListRows,
        parent: NodeId,
        available: Size,
        scale_factor: f64,
        tokens: &GeistTokens,
    ) {
        let content_w = available.width as f32;
        self.build_toolbar(tree, parent, content_w, tokens);

        let detail_h = 156.0_f32;
        let summary_h = 18.0_f32;
        let toolbar_h = tokens.ctrl_height;
        let gaps = 12.0 * 3.0;
        let grid_total_h =
            (available.height as f32 - toolbar_h - summary_h - detail_h - gaps).max(128.0);
        let rows_per_page = ((grid_total_h - ROW_HEIGHT) / ROW_HEIGHT).floor();
        self.grid_body_height = f64::from(rows_per_page * ROW_HEIGHT);
        self.grid.set_viewport(Size {
            width: available.width,
            height: self.grid_body_height,
        });

        self.build_summary_line(tree, parent, content_w, tokens);
        self.build_grid(tree, parent, available.width, scale_factor, tokens);
        self.build_detail_inspector(tree, description_rows, parent, content_w, tokens);
    }

    fn build_toolbar(
        &self,
        tree: &mut UnstyledTree,
        parent: NodeId,
        content_w: f32,
        tokens: &GeistTokens,
    ) {
        let mut bar_layout = flex_row(tokens.gap);
        bar_layout.size = taffy::Size {
            width: taffy::Dimension::length(content_w),
            height: taffy::Dimension::length(tokens.ctrl_height),
        };
        tree.add_part(
            Some(parent),
            PartSpec::new(ID_MODELS_TOOLBAR).layout(bar_layout),
        );

        // Search input (grows to fill remaining toolbar width)
        let mut search_layout = tokens.control_layout(220.0);
        search_layout.flex_grow = 1.0;
        search_layout.size.width = taffy::Dimension::auto();
        tree.add_part(
            Some(ID_MODELS_TOOLBAR),
            input_part(
                &self.search,
                "Filter models",
                "Search model, quant, tier, device...",
                false,
                search_layout,
                tokens,
            ),
        );

        // Device SegmentedControl (Auto / GPU / CPU)
        let seg_w = 176.0_f32;
        let mut seg_layout = flex_row(2.0);
        seg_layout.size = taffy::Size {
            width: taffy::Dimension::length(seg_w),
            height: taffy::Dimension::length(tokens.ctrl_height),
        };
        seg_layout.flex_shrink = 0.0;
        seg_layout.padding = taffy::Rect::length(2.0);
        tree.add_part(
            Some(ID_MODELS_TOOLBAR),
            PartSpec::new(ID_MODELS_DEV_GROUP)
                .layout(seg_layout)
                .semantics(SemanticsNode::new(
                    ID_MODELS_DEV_GROUP,
                    Role::RadioGroup,
                    "Target device",
                ))
                .style(
                    Style::new().base(
                        BoxStyle::new()
                            .bg(tokens.surface)
                            .border(1.0, tokens.border)
                            .radius(tokens.radius_ctrl),
                    ),
                ),
        );

        let item_w = ((seg_w - 8.0) / 3.0).floor();
        for item in self.device_seg.items() {
            let item_layout = taffy::Style {
                size: taffy::Size {
                    width: taffy::Dimension::length(item_w),
                    height: taffy::Dimension::length(tokens.ctrl_height - 4.0),
                },
                ..Default::default()
            };
            tree.add_part(
                Some(ID_MODELS_DEV_GROUP),
                segmented_item_part(&self.device_seg, item, item_layout, tokens),
            );
        }

        // Toggle: Fits only
        let mut fits_layout = tokens.control_layout(86.0);
        fits_layout.flex_shrink = 0.0;
        tree.add_part(
            Some(ID_MODELS_TOOLBAR),
            toggle_part(&self.fits_only_toggle, "Fits only", fits_layout, tokens),
        );

        // Toggle: All quants
        let mut quants_layout = tokens.control_layout(94.0);
        quants_layout.flex_shrink = 0.0;
        tree.add_part(
            Some(ID_MODELS_TOOLBAR),
            toggle_part(&self.all_quants_toggle, "All quants", quants_layout, tokens),
        );
    }

    fn build_summary_line(
        &self,
        tree: &mut UnstyledTree,
        parent: NodeId,
        content_w: f32,
        tokens: &GeistTokens,
    ) {
        let bw_label = match (self.estimate_bw_gbps, self.measured_bw_gbps) {
            (Some(bw), Some(_)) => format!("RAM {bw:.1} GB/s (measured)"),
            (Some(bw), None) => format!("RAM {bw:.1} GB/s (estimated)"),
            (None, _) => "RAM bandwidth unavailable".to_string(),
        };
        let hardware_status = self
            .estimate_note
            .map_or_else(String::new, |note| format!("{note} · "));
        let summary = format!(
            "{hardware_status}{bw_label} · Showing {} of {} entries ({} catalog models · {} {})",
            self.visible_indices.len(),
            self.all_rows.len(),
            self.catalog.models.len(),
            self.catalog_date,
            self.catalog_origin,
        );
        let muted = GeistTokens::rgb(tokens.fg_muted);
        tree.add_part(
            Some(parent),
            PartSpec::new(ID_MODELS_SUMMARY)
                .semantics(SemanticsNode::new(
                    ID_MODELS_SUMMARY,
                    Role::Status,
                    summary.clone(),
                ))
                .layout(taffy::Style {
                    // Keep the table anchored when the inspector below needs extra lines.
                    flex_shrink: 0.0,
                    size: taffy::Size {
                        width: taffy::Dimension::length(content_w),
                        height: taffy::Dimension::length(18.0),
                    },
                    ..Default::default()
                })
                .render_slot(move |cx, rect, _| {
                    cx.draw_text_left(rect, &summary, TextStyle::new(11.0, muted));
                }),
        );
    }

    fn visible_rows(&self) -> Range<usize> {
        let visible = self.grid.visible_row_range(self.grid_body_height, 0);
        let rows_per_page = (self.grid_body_height / f64::from(ROW_HEIGHT)) as usize;
        visible.start..visible.end.min(visible.start + rows_per_page)
    }

    fn build_grid(
        &self,
        tree: &mut UnstyledTree,
        parent: NodeId,
        content_w: f64,
        scale_factor: f64,
        tokens: &GeistTokens,
    ) {
        let width_px = (content_w * scale_factor).round();
        let width = width_px / scale_factor;
        let total_base: f64 = COL_SPECS.iter().map(|(_, base)| base).sum();
        let col_scale = (width / total_base).max(0.65);
        let other_width = (total_base - COL_SPECS[0].1) * col_scale;
        let first_width = (width - other_width).max(120.0);
        let fit = (width / (first_width + other_width)).min(1.0);
        let pixels_per_base = col_scale * fit * scale_factor;
        let mut remaining_base = total_base;
        let mut previous_edge = 0.0;
        // Snap each shared edge once, then use that edge for both adjoining columns.
        let col_widths = COL_SPECS.map(|(_, base)| {
            remaining_base -= base;
            let edge = width_px - (remaining_base * pixels_per_base).round();
            let span = (edge - previous_edge) / scale_factor;
            previous_edge = edge;
            span as f32
        });

        let vis_range = self.visible_rows();
        let last_visible_row = vis_range.clone().next_back();
        let table_height = (1 + vis_range.len()) as f32 * ROW_HEIGHT;

        let mut grid_layout = flex_col(0.0);
        grid_layout.flex_shrink = 0.0;
        grid_layout.size = taffy::Size {
            width: taffy::Dimension::length(width as f32),
            height: taffy::Dimension::length(table_height),
        };
        let radius = tokens.radius_card;
        let mut container_layout = grid_layout.clone();
        container_layout.position = taffy::Position::Relative;
        tree.add_part(
            Some(parent),
            PartSpec::new(ID_MODELS_GRID_CONTAINER).layout(container_layout),
        );
        tree.add_part(
            Some(ID_MODELS_GRID_CONTAINER),
            PartSpec::new(ID_MODELS_GRID)
                .layout(grid_layout)
                .semantics(
                    SemanticsNode::new(ID_MODELS_GRID, Role::Grid, "Recommended models")
                        .with_set_size(self.visible_indices.len()),
                )
                .style(Style::new().base(BoxStyle::new().bg(tokens.surface).radius(radius)))
                .render_slot(move |cx, rect, _| cx.push_rounded_clip(rect, radius)),
        );

        // Header row
        let mut hdr_layout = flex_row(0.0);
        hdr_layout.size = taffy::Size {
            width: taffy::Dimension::percent(1.0),
            height: taffy::Dimension::length(ROW_HEIGHT),
        };
        tree.add_part(
            Some(ID_MODELS_GRID),
            PartSpec::new(ID_MODELS_GRID_HDR)
                .layout(hdr_layout)
                .semantics(SemanticsNode::new(
                    ID_MODELS_GRID_HDR,
                    Role::GridRow,
                    "Header",
                )),
        );

        for (cidx, &cw) in col_widths.iter().enumerate() {
            let cell_layout = taffy::Style {
                flex_shrink: 0.0,
                size: taffy::Size {
                    width: taffy::Dimension::length(cw),
                    height: taffy::Dimension::length(ROW_HEIGHT),
                },
                ..Default::default()
            };
            let col = &self.grid.columns()[cidx];
            if col.sortable {
                let header_id = NodeId(ID_MODELS_COL_HEADER_BASE + cidx as u64);
                if let Some((header, button)) = data_grid_sortable_column_header_parts(
                    &self.grid,
                    cidx,
                    header_id,
                    cell_layout,
                    tokens,
                ) {
                    tree.add_part(Some(ID_MODELS_GRID_HDR), header);
                    tree.add_part(Some(header_id), button);
                }
            } else if let Some(hdr) =
                data_grid_column_header_part(&self.grid, cidx, cell_layout, tokens)
            {
                tree.add_part(Some(ID_MODELS_GRID_HDR), hdr);
            }
        }
        tree.add_part(
            Some(ID_MODELS_GRID_HDR),
            grid_clip_end_part(ID_MODELS_GRID_HDR_CLIP_END),
        );

        // Visible rows
        for vis_r in vis_range {
            let Some(&row_idx) = self.visible_indices.get(vis_r) else {
                continue;
            };
            let row = &self.all_rows[row_idx];
            let selected = self.grid.is_row_selected(vis_r);
            let row_node_id = NodeId(ID_MODELS_ROW_BASE + vis_r as u64);

            let mut row_layout = flex_row(0.0);
            row_layout.size = taffy::Size {
                width: taffy::Dimension::percent(1.0),
                height: taffy::Dimension::length(ROW_HEIGHT),
            };
            let mut row_part = PartSpec::new(row_node_id).layout(row_layout).semantics(
                SemanticsNode::new(row_node_id, Role::GridRow, format!("Row {}", vis_r + 1))
                    .with_selected(selected)
                    .with_pos_in_set(vis_r + 1)
                    .with_set_size(self.visible_indices.len()),
            );
            if Some(vis_r) == last_visible_row {
                row_part = row_part.render_slot(move |cx, rect, _| {
                    let height = f64::from(table_height);
                    cx.push_rounded_clip(
                        Rect {
                            y: rect.y + rect.height - height,
                            height,
                            ..rect
                        },
                        radius,
                    );
                });
            }
            tree.add_part(Some(ID_MODELS_GRID), row_part);

            let cells = format_row_cells(row);
            for (cidx, (text, &cw)) in cells.into_iter().zip(col_widths.iter()).enumerate() {
                let cell_id = encode_cell_id(vis_r, cidx);
                tree.add_part(
                    Some(row_node_id),
                    data_grid_cell_part(
                        cell_id,
                        text,
                        cw,
                        ROW_HEIGHT,
                        selected,
                        DataGridCellOverflow::Ellipsis,
                        tokens,
                    ),
                );
            }
        }

        if last_visible_row.is_some() {
            // Only the bottom row's backgrounds can reach the rounded corners.
            tree.add_part(
                Some(ID_MODELS_GRID),
                grid_clip_end_part(ID_MODELS_GRID_CLIP_END),
            );
        }
        self.build_grid_scrollbar(tree);
    }

    fn build_grid_scrollbar(&self, tree: &mut UnstyledTree) {
        let Some((offset, height)) = self
            .grid
            .vertical_thumb(self.scrollbar_track_length(), SCROLLBAR_MIN_THUMB)
        else {
            return;
        };
        let layout = taffy::Style {
            position: taffy::Position::Absolute,
            inset: taffy::Rect {
                top: taffy::LengthPercentageAuto::length(
                    ROW_HEIGHT + (SCROLLBAR_INSET + offset) as f32,
                ),
                right: taffy::LengthPercentageAuto::length(2.0),
                left: taffy::LengthPercentageAuto::auto(),
                bottom: taffy::LengthPercentageAuto::auto(),
            },
            size: taffy::Size {
                width: taffy::Dimension::length(6.0),
                height: taffy::Dimension::length(height as f32),
            },
            ..Default::default()
        };
        tree.add_part(
            Some(ID_MODELS_GRID_CONTAINER),
            PartSpec::new(ID_MODELS_SCROLLBAR)
                .layout(layout)
                .z_index(1)
                .interactive(true)
                .cursor(CursorIcon::Grab)
                .semantics(
                    SemanticsNode::new(ID_MODELS_SCROLLBAR, Role::ScrollBar, "Scroll models")
                        .with_controls([ID_MODELS_GRID])
                        .with_orientation(Orientation::Vertical)
                        .with_numeric(
                            self.grid.scroll_offset().y,
                            0.0,
                            self.grid.max_scroll_y(),
                            f64::from(ROW_HEIGHT),
                        ),
                ),
        );
    }

    pub fn paint_grid_frame(
        &self,
        cx: &mut PaintCx<'_>,
        tree: &UnstyledTree,
        scale_factor: f64,
        tokens: &GeistTokens,
    ) {
        let Some(table) = tree.bounds_of(ID_MODELS_GRID) else {
            return;
        };
        paint_data_grid_dividers(
            cx,
            table,
            scale_factor,
            self.grid
                .columns()
                .iter()
                .skip(1)
                .filter_map(|column| tree.bounds_of(column.id).map(|rect| rect.x)),
            self.visible_rows().filter_map(|row| {
                let id = NodeId(ID_MODELS_ROW_BASE + row as u64);
                tree.bounds_of(id).map(|rect| rect.y)
            }),
            tokens,
        );
        cx.stroke_rounded_rect(table, tokens.radius_card, 1.0, tokens.border);
    }

    pub fn paint_scrollbar_overlay(
        &self,
        cx: &mut PaintCx<'_>,
        tree: &UnstyledTree,
        hovered: Option<NodeId>,
        tokens: &GeistTokens,
    ) {
        let Some(thumb) = tree.bounds_of(ID_MODELS_SCROLLBAR) else {
            return;
        };
        let color = if self.is_scrollbar_dragging() {
            tokens.border_active
        } else if hovered == Some(ID_MODELS_SCROLLBAR) {
            tokens.border_hover
        } else {
            tokens.border_strong
        };
        let mut style = BoxStyle::new().bg(color).radius(3.0);
        if self.scrollbar_focused && tree.focus_visible().is_focus_visible_for(false) {
            style = style.focus_ring(2.0, 1.0, tokens.ring);
        }
        style.paint(cx, thumb, None);
    }

    fn build_detail_inspector(
        &self,
        tree: &mut UnstyledTree,
        description_rows: &mut DescriptionListRows,
        parent: NodeId,
        content_w: f32,
        tokens: &GeistTokens,
    ) {
        let col_gap = 16.0_f32;
        let half_w = ((content_w - col_gap) * 0.5).max(200.0);

        let detail = match self.selected_row() {
            Some(row) => {
                let model = self.find_catalog_model(&row.model_id);
                let file = model.and_then(|m| find_catalog_file(m, row.quant.as_str()));
                build_detail_rows(row, model, file)
            }
            None => DetailRows {
                meta: vec![(
                    "Status".to_string(),
                    "No model matches current filter".to_string(),
                )],
                file: vec![(
                    "Hint".to_string(),
                    "Clear search or disable Fits only".to_string(),
                )],
            },
        };

        tree.add_part(
            Some(parent),
            PartSpec::new(ID_MODELS_DETAIL_ROW).layout(taffy::Style {
                flex_direction: taffy::FlexDirection::Row,
                gap: taffy::Size {
                    width: taffy::LengthPercentage::length(col_gap),
                    height: taffy::LengthPercentage::length(col_gap),
                },
                size: taffy::Size {
                    width: taffy::Dimension::length(content_w),
                    height: taffy::Dimension::auto(),
                },
                ..Default::default()
            }),
        );

        add_detail_list(
            tree,
            description_rows,
            ID_MODELS_DETAIL_ROW,
            ID_MODELS_META_COL,
            ID_MODELS_META_HEADING,
            ID_MODELS_META_LIST,
            "Selected Model",
            "Selected model metadata",
            half_w,
            ID_MODELS_META_ROW_BASE,
            &detail.meta,
            tokens,
        );
        add_detail_list(
            tree,
            description_rows,
            ID_MODELS_DETAIL_ROW,
            ID_MODELS_FILE_COL,
            ID_MODELS_FILE_HEADING,
            ID_MODELS_FILE_LIST,
            "Architecture & GGUF",
            "Selected model architecture and file details",
            half_w,
            ID_MODELS_FILE_ROW_BASE,
            &detail.file,
            tokens,
        );
    }

    fn find_catalog_model(&self, id: &str) -> Option<&CatalogModel> {
        self.catalog.models.iter().find(|m| m.id == id)
    }
}

fn grid_clip_end_part(id: NodeId) -> PartSpec {
    PartSpec::new(id)
        .layout(taffy::Style {
            position: taffy::Position::Absolute,
            size: taffy::Size {
                width: taffy::Dimension::percent(1.0),
                height: taffy::Dimension::percent(1.0),
            },
            ..Default::default()
        })
        .render_slot(|cx, _, _| cx.pop_clip())
}

#[allow(clippy::too_many_arguments)]
fn add_detail_list(
    tree: &mut UnstyledTree,
    description_rows: &mut DescriptionListRows,
    parent: NodeId,
    col_id: NodeId,
    heading_id: NodeId,
    list_id: NodeId,
    heading: &'static str,
    aria_label: &'static str,
    width: f32,
    row_base: u64,
    rows: &[(String, String)],
    tokens: &GeistTokens,
) {
    let mut col_layout = flex_col(6.0);
    col_layout.size.width = taffy::Dimension::length(width);
    tree.add_part(Some(parent), PartSpec::new(col_id).layout(col_layout));

    let muted = GeistTokens::rgb(tokens.fg_muted);
    tree.add_part(
        Some(col_id),
        PartSpec::new(heading_id)
            .layout(taffy::Style {
                size: taffy::Size {
                    width: taffy::Dimension::length(width),
                    height: taffy::Dimension::length(16.0),
                },
                ..Default::default()
            })
            .render_slot(move |cx, rect, _| {
                cx.draw_text_left(rect, heading, TextStyle::new(11.5, muted).weight(600));
            }),
    );

    tree.add_part(
        Some(col_id),
        description_list_container_part(list_id, aria_label, width, tokens),
    );

    let key_w = 96.0_f32;
    for (idx, (k, v)) in rows.iter().enumerate() {
        let show_divider = idx + 1 < rows.len();
        description_rows.add_row(
            tree,
            list_id,
            NodeId(row_base + idx as u64),
            k,
            v,
            key_w,
            width,
            show_divider,
            DescriptionOverflow::Wrap,
            tokens,
        );
    }
}

fn build_recommend_inputs(
    hardware: Option<&HardwareInfo>,
    bandwidth: Option<f64>,
    device: Device,
) -> Result<(HwInputs, RecommendOptions), &'static str> {
    let hw = hardware.ok_or("Hardware detection unavailable")?;
    if hw.memory.available_bytes == 0 {
        return Err("Available RAM unknown");
    }
    let bw_gbps = bandwidth.ok_or("Model estimates unavailable")?;
    let flops_gflops = hw.cpu.theoretical_fp32_gflops;
    if !flops_gflops.is_finite() || flops_gflops <= 0.0 {
        return Err("CPU throughput unknown");
    }
    let gpu = if device == Device::Cpu {
        None
    } else {
        pick_gpu_target(hw)
    };
    if device == Device::Gpu && gpu.is_none() {
        return Err("GPU estimate unavailable");
    }
    Ok((
        HwInputs {
            bw_gbps,
            flops_gflops,
            int8_gops: None,
        },
        RecommendOptions {
            budget_bytes: hw.memory.available_bytes as f64,
            n_ctx: RECOMMEND_CTX,
            prompt_tokens: PROMPT_TOKENS,
            gen_tokens: GEN_TOKENS,
            device,
            gpu,
            min_params: 0,
        },
    ))
}

fn is_discrete_gpu(device: &GpuDevice) -> bool {
    device.vendor.eq_ignore_ascii_case("nvidia") || device.vendor.eq_ignore_ascii_case("amd")
}

fn pick_gpu_target(hw: &HardwareInfo) -> Option<GpuTarget> {
    hw.gpu
        .devices
        .iter()
        .filter(|gpu| is_discrete_gpu(gpu))
        .find_map(|gpu| {
            Some(GpuTarget {
                name: gpu.name.clone(),
                vram_free_bytes: gpu.vram_free_bytes?,
                vram_gbps: gpu_bandwidth_gbps(&gpu.name)? * GPU_DECODE_EFFICIENCY,
                prefill_tflops: GPU_PREFILL_TFLOPS,
                compute_buffer_bytes: None,
            })
        })
}

fn find_catalog_file<'a>(model: &'a CatalogModel, quant: &str) -> Option<&'a CatalogFile> {
    model.files.iter().find(|f| f.quant.as_str() == quant)
}

struct DetailRows {
    meta: Vec<(String, String)>,
    file: Vec<(String, String)>,
}

fn build_detail_rows(
    row: &RecommendRow,
    model: Option<&CatalogModel>,
    file: Option<&CatalogFile>,
) -> DetailRows {
    let meta = if let Some(m) = model {
        let released = m.released.as_deref().unwrap_or("unknown");
        vec![
            ("Model ID".to_string(), m.id.clone()),
            ("Publisher".to_string(), m.publisher.clone()),
            (
                "License".to_string(),
                format!("{} · {}", m.license, released),
            ),
            (
                "Params / Ctx".to_string(),
                format!("{} · {} ctx", format_params(m.params), m.ctx_default),
            ),
        ]
    } else {
        vec![("Model ID".to_string(), row.model_id.clone())]
    };

    let mut file_rows = Vec::new();
    if let Some(m) = model {
        file_rows.push((
            "Architecture".to_string(),
            format!(
                "{} layers · {} KV heads · {} dim",
                m.arch.n_layer, m.arch.n_kv_heads, m.arch.head_dim
            ),
        ));
    }
    if let Some(f) = file {
        file_rows.push(("HF Repo".to_string(), f.repo.clone()));
        file_rows.push(("GGUF File".to_string(), f.file.clone()));
        file_rows.push(("Local Cache".to_string(), local_cache_status(f)));
    } else {
        file_rows.push(("File".to_string(), "Not pinned in catalog".to_string()));
    }

    DetailRows {
        meta,
        file: file_rows,
    }
}

fn local_cache_status(file: &CatalogFile) -> String {
    let Some(path) = expected_model_path(file) else {
        return "Not downloaded".to_string();
    };
    match std::fs::metadata(&path) {
        Ok(meta) if meta.len() == file.size => {
            format!("Downloaded ({:.2} GB)", file.size as f64 / 1e9)
        }
        Ok(meta) => format!(
            "Partial ({:.2}/{:.2} GB)",
            meta.len() as f64 / 1e9,
            file.size as f64 / 1e9
        ),
        Err(_) => "Not downloaded".to_string(),
    }
}

fn expected_model_path(file: &CatalogFile) -> Option<PathBuf> {
    let home = attune_fetch::home_dir().ok()?;
    let mut path = home.join("models");
    for seg in file.repo.split('/') {
        if !seg.is_empty() {
            path.push(seg);
        }
    }
    path.push(&file.file);
    Some(path)
}

fn format_row_cells(row: &RecommendRow) -> [String; 9] {
    let marker = if row.star {
        "★ "
    } else if row.pick {
        "• "
    } else {
        ""
    };
    let name = format!("{marker}{}", row.display);
    let quant = row.quant.as_str().to_string();
    let tier = row.tier.label().to_string();
    let dl = format!("{:.1} GB", row.download_bytes as f64 / 1e9);
    let ram = if row.verdict == Verdict::Unknown {
        "-".to_string()
    } else {
        format!("{:.1} GB", row.ram_bytes as f64 / 1e9)
    };
    let speed = if row.decode_tps > 0.0 {
        format!("{:.1} tok/s", row.decode_tps)
    } else {
        "-".to_string()
    };
    let ttft = if row.ttft_ms > 0.0 {
        format!("{:.1} s", row.ttft_ms / 1000.0)
    } else {
        "-".to_string()
    };
    let runs_on = match row.device.as_str() {
        "gpu" if row.gpu_layers.is_some() => "GPU".to_string(),
        "gpu" => "-".to_string(),
        "gpu+cpu" => match (row.gpu_layers, row.n_layers) {
            (Some(g), Some(n)) => format!("GPU+CPU {g}/{n}"),
            (Some(g), None) => format!("GPU+CPU {g}"),
            _ => "GPU+CPU".to_string(),
        },
        "cpu" => "CPU".to_string(),
        _ => "-".to_string(),
    };
    let fit = match row.verdict {
        Verdict::Fits => "Fits".to_string(),
        Verdict::Tight => "Tight".to_string(),
        Verdict::NeedsMore { short_bytes } => format!("+{:.1} GB", short_bytes as f64 / 1e9),
        Verdict::DoesNotFitVram => "No VRAM".to_string(),
        Verdict::Unknown => "Unknown".to_string(),
    };
    [name, quant, tier, dl, ram, speed, ttft, runs_on, fit]
}

fn format_params(params: u64) -> String {
    if params >= 1_000_000_000 {
        format!("{:.2}B", params as f64 / 1e9)
    } else {
        format!("{}M", params / 1_000_000)
    }
}

fn compare_rows(a: &RecommendRow, b: &RecommendRow, col_idx: usize) -> Ordering {
    match col_idx {
        0 => a
            .display
            .to_ascii_lowercase()
            .cmp(&b.display.to_ascii_lowercase()),
        1 => a.quant.as_str().cmp(b.quant.as_str()),
        2 => a.tier.cmp(&b.tier),
        3 => a.download_bytes.cmp(&b.download_bytes),
        4 => a.ram_bytes.cmp(&b.ram_bytes),
        5 => a.decode_tps.total_cmp(&b.decode_tps),
        6 => a.ttft_ms.total_cmp(&b.ttft_ms),
        7 => a.device.cmp(&b.device),
        8 => verdict_order(a.verdict).cmp(&verdict_order(b.verdict)),
        _ => Ordering::Equal,
    }
}

fn verdict_order(v: Verdict) -> (u8, u64) {
    match v {
        Verdict::Fits => (0, 0),
        Verdict::Tight => (1, 0),
        Verdict::NeedsMore { short_bytes } => (2, short_bytes),
        Verdict::DoesNotFitVram => (3, u64::MAX),
        Verdict::Unknown => (4, u64::MAX),
    }
}

pub fn encode_cell_id(vis_row: usize, col: usize) -> NodeId {
    NodeId(ID_MODELS_CELL_BASE + vis_row as u64 * CELLS_PER_ROW_STRIDE + col as u64)
}

fn decode_cell_row(id: NodeId) -> Option<usize> {
    if id.0 < ID_MODELS_CELL_BASE {
        return None;
    }
    let rel = id.0 - ID_MODELS_CELL_BASE;
    let col = rel % CELLS_PER_ROW_STRIDE;
    if col >= COL_SPECS.len() as u64 {
        return None;
    }
    Some((rel / CELLS_PER_ROW_STRIDE) as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recommendations_keep_unknown_memory_separate_from_available_memory() {
        let mut models = ModelsState::new(None, PlatformProfile::WindowsLinux);
        let row = models.selected_row().expect("catalog remains browsable");
        assert_eq!(format_row_cells(row)[8], "Unknown");
        assert!(models.estimate_bw_gbps.is_none());

        let mut hardware = HardwareInfo::detect().expect("hardware fixture");
        hardware.memory.available_bytes = 4_000_000_000;
        hardware.memory.theoretical_bandwidth_gbps = 80.0;
        hardware.cpu.theoretical_fp32_gflops = 250.0;
        hardware.gpu.devices = vec![GpuDevice {
            vendor: "nvidia".into(),
            name: "RTX 4050 Laptop".into(),
            vram_total_bytes: Some(6_000_000_000),
            vram_free_bytes: None,
            driver: None,
            source: "fixture".into(),
        }];

        models.recompute(Some(&hardware));
        assert_eq!(models.estimate_bw_gbps, Some(60.0));
        assert_eq!(models.estimate_note, Some("GPU estimate unavailable"));
        assert!(pick_gpu_target(&hardware).is_none());
        assert!(models.all_rows.iter().all(|row| row.device == "cpu"));

        models.set_measured_bandwidth(48.0, Some(&hardware));
        let (inputs, opts) =
            build_recommend_inputs(Some(&hardware), models.estimate_bw_gbps, Device::Auto)
                .expect("CPU recommendation inputs");
        assert_eq!(inputs.bw_gbps, 48.0);
        assert_eq!(opts.budget_bytes, 4_000_000_000.0);

        hardware.gpu.devices[0].vram_free_bytes = Some(2_000_000_000);
        assert_eq!(
            pick_gpu_target(&hardware)
                .expect("GPU target")
                .vram_free_bytes,
            2_000_000_000
        );
    }
}
