//! Models tab: catalog recommendation `DataGrid`, filters, and selected-model inspector.

use std::cmp::Ordering;
use std::path::PathBuf;

use attune_estimate::model::registry::{Catalog, CatalogFile, CatalogModel, load_catalog};
use attune_estimate::{GPU_DECODE_EFFICIENCY, HwInputs, gpu_bandwidth_gbps};
use attune_hal::HardwareInfo;
use attune_tune::recommend::{RecommendOptions, RecommendRow, Verdict, recommend};
use attune_tune::{Device, GpuTarget};
use uicraft::prelude::*;

use crate::ui::data_grid::{
    DataGridCellOverflow, data_grid_cell_part, data_grid_column_header_part,
};
use crate::ui::description_list::{
    DescriptionListRows, DescriptionOverflow, description_list_container_part,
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
const ID_MODELS_COL_BASE: u64 = 530;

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
const GPU_PREFILL_TFLOPS: f64 = 15.0;
const DEFAULT_RAM_BW_GBPS: f64 = 25.0;
const ROW_HEIGHT: f32 = 32.0;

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

    all_rows: Vec<RecommendRow>,
    visible_indices: Vec<usize>,

    pub search: TextInput,
    pub device_seg: SegmentedControl,
    pub fits_only_toggle: ToggleButton,
    pub all_quants_toggle: ToggleButton,
    pub grid: DataGrid,
    grid_body_height: f64,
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
        let (hw_inputs, budget_bytes, gpu_target) =
            build_recommend_inputs(hardware, self.measured_bw_gbps, self.selected_device());
        let opts = RecommendOptions {
            budget_bytes,
            n_ctx: RECOMMEND_CTX,
            prompt_tokens: PROMPT_TOKENS,
            gen_tokens: GEN_TOKENS,
            device: self.selected_device(),
            gpu: gpu_target,
            min_params: 0,
        };
        self.all_rows = recommend(&self.catalog.models, hw_inputs, &opts);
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

    pub fn focus_stops(&self) -> [NodeId; 5] {
        [
            ID_MODELS_SEARCH,
            self.device_seg.selected_id().unwrap_or(ID_MODELS_DEV_AUTO),
            ID_MODELS_FITS_ONLY,
            ID_MODELS_ALL_QUANTS,
            ID_MODELS_GRID,
        ]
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
        self.grid_focused = matches!(target, Some(ID_MODELS_GRID))
            || target.is_some_and(|id| decode_cell_row(id).is_some());
    }

    pub fn handle_event(
        &mut self,
        event: &InputEvent,
        now: Timestamp,
        hardware: Option<&HardwareInfo>,
    ) -> Vec<Effect> {
        let prev_search = self.search.text().to_string();
        let prev_device = self.selected_device();
        let prev_fits = self.fits_only_toggle.is_toggled();
        let prev_all_quants = self.all_quants_toggle.is_toggled();
        let prev_sort = self.grid.sort_state();
        let is_key = matches!(event, InputEvent::KeyDown { .. });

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

        // Only send key navigation to the DataGrid when the grid itself is focused.
        if !is_key || self.grid_focused {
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

    pub fn build(
        &mut self,
        tree: &mut UnstyledTree,
        description_rows: &mut DescriptionListRows,
        parent: NodeId,
        content_w: f32,
        avail_h: f32,
        tokens: &GeistTokens,
    ) {
        self.build_toolbar(tree, parent, content_w, tokens);

        let detail_h = 156.0_f32;
        let summary_h = 18.0_f32;
        let toolbar_h = tokens.ctrl_height;
        let gaps = 12.0 * 3.0;
        let grid_total_h = (avail_h - toolbar_h - summary_h - detail_h - gaps).max(128.0);
        let grid_body_h = (grid_total_h - ROW_HEIGHT).max(96.0);
        self.grid_body_height = grid_body_h as f64;

        self.build_summary_line(tree, parent, content_w, tokens);
        self.build_grid(tree, parent, content_w, grid_body_h, tokens);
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
        let bw_label = match self.measured_bw_gbps {
            Some(bw) => format!("RAM {bw:.1} GB/s (measured)"),
            None => format!("RAM {DEFAULT_RAM_BW_GBPS:.1} GB/s (estimating...)"),
        };
        let summary = format!(
            "Showing {} of {} entries ({} catalog models · {} {})  ·  {}  ·  click column to sort, scroll wheel to browse",
            self.visible_indices.len(),
            self.all_rows.len(),
            self.catalog.models.len(),
            self.catalog_date,
            self.catalog_origin,
            bw_label
        );
        let muted = GeistTokens::rgb(tokens.fg_muted);
        tree.add_part(
            Some(parent),
            PartSpec::new(ID_MODELS_SUMMARY)
                .layout(taffy::Style {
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

    fn build_grid(
        &self,
        tree: &mut UnstyledTree,
        parent: NodeId,
        content_w: f32,
        body_h: f32,
        tokens: &GeistTokens,
    ) {
        let total_base: f64 = COL_SPECS.iter().map(|(_, w)| *w).sum();
        let scale = (content_w as f64 / total_base).max(0.65);
        let mut col_widths: Vec<f32> = COL_SPECS
            .iter()
            .map(|(_, w)| (*w * scale).floor() as f32)
            .collect();
        // Give any leftover pixels to the Model name column so the grid fills content_w cleanly.
        let sum_w: f32 = col_widths.iter().sum();
        if let Some(first) = col_widths.first_mut() {
            *first = (*first + (content_w - sum_w)).max(120.0);
        }

        let visible = self.grid.visible_row_range(body_h as f64, 0);
        let max_rows_in_box = (body_h / ROW_HEIGHT).floor().max(1.0) as usize;
        let vis_end = visible.end.min(visible.start + max_rows_in_box);
        let vis_range = visible.start..vis_end;

        let mut grid_layout = flex_col(0.0);
        grid_layout.size = taffy::Size {
            width: taffy::Dimension::length(content_w),
            height: taffy::Dimension::length(ROW_HEIGHT + body_h),
        };
        tree.add_part(
            Some(parent),
            PartSpec::new(ID_MODELS_GRID)
                .layout(grid_layout)
                .semantics(
                    SemanticsNode::new(ID_MODELS_GRID, Role::Grid, "Recommended models")
                        .with_set_size(self.visible_indices.len()),
                )
                .style(tokens.surface_style()),
        );

        // Header row
        let mut hdr_layout = flex_row(0.0);
        hdr_layout.size = taffy::Size {
            width: taffy::Dimension::length(content_w),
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
                size: taffy::Size {
                    width: taffy::Dimension::length(cw),
                    height: taffy::Dimension::length(ROW_HEIGHT),
                },
                ..Default::default()
            };
            if let Some(hdr) = data_grid_column_header_part(&self.grid, cidx, cell_layout, tokens) {
                tree.add_part(Some(ID_MODELS_GRID_HDR), hdr);
            }
        }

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
                width: taffy::Dimension::length(content_w),
                height: taffy::Dimension::length(ROW_HEIGHT),
            };
            tree.add_part(
                Some(ID_MODELS_GRID),
                PartSpec::new(row_node_id).layout(row_layout).semantics(
                    SemanticsNode::new(row_node_id, Role::GridRow, format!("Row {}", vis_r + 1))
                        .with_selected(selected)
                        .with_pos_in_set(vis_r + 1)
                        .with_set_size(self.visible_indices.len()),
                ),
            );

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
    measured_bw_gbps: Option<f64>,
    device: Device,
) -> (HwInputs, f64, Option<GpuTarget>) {
    let (bw_gbps, gflops, avail_bytes, gpu_target) = match hardware {
        Some(hw) => {
            let default_bw = if hw.memory.theoretical_bandwidth_gbps > 0.0 {
                hw.memory.theoretical_bandwidth_gbps * 0.75
            } else {
                DEFAULT_RAM_BW_GBPS
            };
            let bw = measured_bw_gbps.unwrap_or(default_bw);
            let flops = if hw.cpu.theoretical_fp32_gflops > 0.0 {
                hw.cpu.theoretical_fp32_gflops
            } else {
                200.0
            };
            let avail = if hw.memory.available_bytes > 0 {
                hw.memory.available_bytes as f64
            } else {
                hw.memory.total_bytes as f64 * 0.5
            };
            let gpu = if device == Device::Cpu {
                None
            } else {
                pick_gpu_target(hw)
            };
            (bw, flops, avail, gpu)
        }
        None => (
            measured_bw_gbps.unwrap_or(DEFAULT_RAM_BW_GBPS),
            200.0,
            8e9,
            None,
        ),
    };

    let hw_inputs = HwInputs {
        bw_gbps,
        flops_gflops: gflops,
        int8_gops: None,
    };
    (hw_inputs, avail_bytes, gpu_target)
}

fn pick_gpu_target(hw: &HardwareInfo) -> Option<GpuTarget> {
    let dev = hw.gpu.devices.iter().find(|d| {
        d.vendor.eq_ignore_ascii_case("nvidia") || d.vendor.eq_ignore_ascii_case("amd")
    })?;
    let vram_free_bytes = dev.vram_free_bytes.or(dev.vram_total_bytes)?;
    let vram_gbps = gpu_bandwidth_gbps(&dev.name)? * GPU_DECODE_EFFICIENCY;
    Some(GpuTarget {
        name: dev.name.clone(),
        vram_free_bytes,
        vram_gbps,
        prefill_tflops: GPU_PREFILL_TFLOPS,
        compute_buffer_bytes: None,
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
    let ram = format!("{:.1} GB", row.ram_bytes as f64 / 1e9);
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
        _ => "CPU".to_string(),
    };
    let fit = match row.verdict {
        Verdict::Fits => "Fits".to_string(),
        Verdict::Tight => "Tight".to_string(),
        Verdict::NeedsMore { short_bytes } => format!("+{:.1} GB", short_bytes as f64 / 1e9),
        Verdict::DoesNotFitVram => "No VRAM".to_string(),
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
