//! Hardware inventory view and its re-detect control.

use attune_hal::HardwareInfo;
use uicraft::prelude::*;

use crate::ui::button::button_part;
use crate::ui::description_list::{
    description_list_container_part, DescriptionListRows, DescriptionOverflow,
};
use crate::ui::tokens::GeistTokens;

pub const ID_BTN_REDETECT: NodeId = NodeId(24);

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

const ID_CPU_ROW_BASE: u64 = 100;
const ID_GPU_ROW_BASE: u64 = 200;
const ID_CACHE_ROW_BASE: u64 = 300;
const ID_MEM_ROW_BASE: u64 = 400;

struct HardwareRows {
    cpu: Vec<(String, String)>,
    gpu: Vec<(String, String)>,
    cache: Vec<(String, String)>,
    mem: Vec<(String, String)>,
}

pub struct HardwareView {
    redetect_button: Button,
}

impl HardwareView {
    pub fn new() -> Self {
        Self {
            redetect_button: Button::new(ID_BTN_REDETECT),
        }
    }

    pub fn sync_focus(&mut self, target: Option<NodeId>) {
        let _ = self
            .redetect_button
            .set_focused(target == Some(ID_BTN_REDETECT));
    }

    pub fn handle_event(&mut self, event: &InputEvent) -> Vec<Effect> {
        self.redetect_button.handle_event(event)
    }

    pub fn redetect_part(&self, tokens: &GeistTokens) -> PartSpec {
        let mut layout = tokens.control_layout(116.0);
        layout.flex_shrink = 0.0;
        button_part(&self.redetect_button, "Re-detect", layout, tokens)
    }
}

struct Section<'a> {
    column: NodeId,
    heading: NodeId,
    list: NodeId,
    title: &'static str,
    accessible_label: &'static str,
    row_base: u64,
    rows: &'a [(String, String)],
}

pub fn build_sections(
    tree: &mut UnstyledTree,
    description_rows: &mut DescriptionListRows,
    parent: NodeId,
    width: f32,
    hardware: &Result<HardwareInfo, String>,
    detect_count: u32,
    tokens: &GeistTokens,
) {
    let rows = hardware_rows(hardware, detect_count);
    let gap = 16.0_f32;
    let column_width = ((width - gap) * 0.5).max(200.0);
    let sections = [
        (
            ID_HW_ROW_TOP,
            [
                Section {
                    column: ID_CPU_COL,
                    heading: ID_CPU_HEADING,
                    list: ID_CPU_LIST,
                    title: "CPU",
                    accessible_label: "CPU hardware details",
                    row_base: ID_CPU_ROW_BASE,
                    rows: &rows.cpu,
                },
                Section {
                    column: ID_GPU_COL,
                    heading: ID_GPU_HEADING,
                    list: ID_GPU_LIST,
                    title: "GPU",
                    accessible_label: "GPU hardware details",
                    row_base: ID_GPU_ROW_BASE,
                    rows: &rows.gpu,
                },
            ],
        ),
        (
            ID_HW_ROW_BOTTOM,
            [
                Section {
                    column: ID_CACHE_COL,
                    heading: ID_CACHE_HEADING,
                    list: ID_CACHE_LIST,
                    title: "CPU Cache",
                    accessible_label: "CPU cache topology details",
                    row_base: ID_CACHE_ROW_BASE,
                    rows: &rows.cache,
                },
                Section {
                    column: ID_MEM_COL,
                    heading: ID_MEM_HEADING,
                    list: ID_MEM_LIST,
                    title: "Memory & System",
                    accessible_label: "Memory and system details",
                    row_base: ID_MEM_ROW_BASE,
                    rows: &rows.mem,
                },
            ],
        ),
    ];

    for (row, columns) in sections {
        tree.add_part(
            Some(parent),
            PartSpec::new(row).layout(taffy::Style {
                flex_direction: taffy::FlexDirection::Row,
                gap: taffy::Size {
                    width: taffy::LengthPercentage::length(gap),
                    height: taffy::LengthPercentage::length(gap),
                },
                size: taffy::Size {
                    width: taffy::Dimension::percent(1.0),
                    height: taffy::Dimension::auto(),
                },
                ..Default::default()
            }),
        );
        for section in columns {
            add_section(tree, description_rows, row, column_width, section, tokens);
        }
    }
}

fn add_section(
    tree: &mut UnstyledTree,
    description_rows: &mut DescriptionListRows,
    parent: NodeId,
    width: f32,
    section: Section<'_>,
    tokens: &GeistTokens,
) {
    let mut column_layout = flex_col(6.0);
    column_layout.size.width = taffy::Dimension::length(width);
    tree.add_part(
        Some(parent),
        PartSpec::new(section.column).layout(column_layout),
    );

    let muted = GeistTokens::rgb(tokens.fg_muted);
    let title = section.title;
    tree.add_part(
        Some(section.column),
        PartSpec::new(section.heading)
            .layout(taffy::Style {
                size: taffy::Size {
                    width: taffy::Dimension::length(width),
                    height: taffy::Dimension::length(18.0),
                },
                ..Default::default()
            })
            .render_slot(move |cx, rect, _| {
                cx.draw_text_left(rect, title, TextStyle::new(11.5, muted).weight(600));
            }),
    );

    tree.add_part(
        Some(section.column),
        description_list_container_part(section.list, section.accessible_label, width, tokens),
    );

    for (index, (key, value)) in section.rows.iter().enumerate() {
        description_rows.add_row(
            tree,
            section.list,
            NodeId(section.row_base + index as u64),
            key,
            value,
            104.0,
            width,
            index + 1 < section.rows.len(),
            DescriptionOverflow::Wrap,
            tokens,
        );
    }
}

fn hardware_rows(hardware: &Result<HardwareInfo, String>, detect_count: u32) -> HardwareRows {
    match hardware {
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
                        .map(|b| format!("{:.2} GB ({} MiB)", bytes_to_gb(b), b / (1024 * 1024)))
                        .unwrap_or_else(|| "unknown".to_string());
                    let vram_free = dev
                        .vram_free_bytes
                        .map(|b| format!("{:.2} GB ({} MiB)", bytes_to_gb(b), b / (1024 * 1024)))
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
                    format!("{} · detect #{}", hw.os, detect_count),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AttuneGuiApp;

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
}
