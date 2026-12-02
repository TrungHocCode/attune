//! Native Tune and Profiles workspace.

use std::borrow::Cow;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, TryRecvError};

use attune_estimate::{model::registry::Catalog, Quant};
use attune_tune::{Device, Objective};
use uicraft::prelude::*;

use crate::serve_view::ServeView;
use crate::tune_jobs::{self, ModelInput, Overrides, Ranking, SavedProfile};
use crate::ui::button::button_part;
use crate::ui::card::card_part;
use crate::ui::input::input_part;
use crate::ui::segmented_control::segmented_item_part;
use crate::ui::tokens::GeistTokens;

pub const WAKE_TUNE: u64 = 2;
pub const ID_TUNE_THIS_MODEL: NodeId = NodeId(20_000);
pub const ID_TUNE_TAB: NodeId = NodeId(20_002);
pub const ID_PROFILES_TAB: NodeId = NodeId(20_003);
pub const ID_TUNE_MODEL: NodeId = NodeId(20_007);
pub const ID_TUNE_RUN: NodeId = NodeId(20_028);
pub const ID_TUNE_STATUS: NodeId = NodeId(20_035);
pub const ID_TUNE_ADVANCED: NodeId = NodeId(20_027);
pub const ID_TUNE_RESULTS: NodeId = NodeId(20_040);
pub const ID_PROFILE_TABLE: NodeId = NodeId(20_052);

const TABLIST: NodeId = NodeId(20_001);
const PANEL: NodeId = NodeId(20_004);
const FORM: NodeId = NodeId(20_005);
const SOURCE_ROW: NodeId = NodeId(20_006);
const BROWSE: NodeId = NodeId(20_008);
const SUGGESTIONS: NodeId = NodeId(20_009);
const SUGGESTION_BASE: u64 = 20_010;
const SETTINGS: NodeId = NodeId(20_014);
const DEVICE: NodeId = NodeId(20_015);
const DEVICE_ITEMS: [NodeId; 3] = [NodeId(20_016), NodeId(20_017), NodeId(20_018)];
const OBJECTIVE: NodeId = NodeId(20_019);
const OBJECTIVE_ITEMS: [NodeId; 3] = [NodeId(20_020), NodeId(20_021), NodeId(20_022)];
const QUANT_GROUP: NodeId = NodeId(20_023);
const QUANT: NodeId = NodeId(20_024);
const QUANT_CAPTION: NodeId = NodeId(20_025);
const ACTIONS: NodeId = NodeId(20_026);
const ADVANCED_ROW: NodeId = NodeId(20_029);
const ADVANCED_FIELDS: [NodeId; 5] = [
    NodeId(20_030),
    NodeId(20_031),
    NodeId(20_032),
    NodeId(20_033),
    NodeId(20_034),
];
const RESULTS_TOP: NodeId = NodeId(20_036);
const RESULTS_TITLE: NodeId = NodeId(20_037);
const PREV: NodeId = NodeId(20_038);
const NEXT: NodeId = NodeId(20_039);
const RESULTS_DETAIL: NodeId = NodeId(20_041);
const RESULTS_TOOLS: NodeId = NodeId(20_042);
const VERIFY: NodeId = NodeId(20_043);
const SAVE: NodeId = NodeId(20_044);
const PROFILES_BAR: NodeId = NodeId(20_045);
const PROFILE_OPEN: NodeId = NodeId(20_046);
const PROFILE_REFRESH: NodeId = NodeId(20_047);
const PROFILE_EMPTY: NodeId = NodeId(20_050);
const FIELD_LABEL_BASE: u64 = 20_080;
const TABLE_HEADER: NodeId = NodeId(20_090);
const HEADER_BASE: u64 = 20_091;
const TABLE_ROW_BASE: u64 = 21_000;
const TABLE_BUTTON_BASE: u64 = 21_100;
const TABLE_CELL_BASE: u64 = 22_000;
const TABLE_ROW_HEIGHT: f32 = 28.0;
const WORKSPACE: NodeId = NodeId(20_053);

enum Completed {
    Local(Box<ModelInput>),
    Ranked(Box<Ranking>),
    Profiles(PathBuf, Vec<SavedProfile>),
    Profile(Box<SavedProfile>),
}

#[derive(Default)]
struct Controls {
    buttons: HashMap<NodeId, Button>,
    stops: Vec<NodeId>,
}

impl Controls {
    fn button(
        &mut self,
        id: NodeId,
        label: &'static str,
        enabled: bool,
        width: f32,
        tokens: &GeistTokens,
    ) -> PartSpec {
        let button = self.buttons.entry(id).or_insert_with(|| Button::new(id));
        let _ = button.set_disabled(!enabled);
        if enabled {
            self.stops.push(id);
        }
        button_part(button, label, tokens.control_layout(width), tokens).interactive(enabled)
    }
}

pub struct TuneView {
    platform: PlatformProfile,
    controls: Controls,
    tabs: Tabs,
    device: SegmentedControl,
    objective: SegmentedControl,
    model: TextInput,
    quant: TextInput,
    advanced_fields: [TextInput; 5],
    local: Option<ModelInput>,
    advanced: bool,
    focused: Option<NodeId>,
    suggestions: Vec<String>,
    ranking: Option<Box<Ranking>>,
    profiles: Vec<SavedProfile>,
    profiles_loaded: bool,
    result_index: usize,
    profile_index: usize,
    result_start: usize,
    profile_start: usize,
    page_size: usize,
    note: Option<String>,
    work: Option<(&'static str, Receiver<Result<Completed, String>>)>,
    serve_profile: Option<SavedProfile>,
    pub tune_this_model: Button,
}

impl TuneView {
    pub fn new(platform: PlatformProfile) -> Self {
        Self {
            platform,
            controls: Controls::default(),
            tabs: Tabs::horizontal(
                [ID_TUNE_TAB, ID_PROFILES_TAB],
                TabsActivationMode::Automatic,
            ),
            device: segments(
                DEVICE,
                DEVICE_ITEMS,
                [("auto", "Auto"), ("cpu", "CPU"), ("gpu", "GPU")],
            ),
            objective: segments(
                OBJECTIVE,
                OBJECTIVE_ITEMS,
                [
                    ("balanced", "Balanced"),
                    ("throughput", "Throughput"),
                    ("latency", "Latency"),
                ],
            ),
            model: TextInput::single_line(ID_TUNE_MODEL, "", platform),
            quant: TextInput::single_line(QUANT, "Q4_K_M", platform),
            advanced_fields: ADVANCED_FIELDS.map(|id| TextInput::single_line(id, "", platform)),
            local: None,
            advanced: false,
            focused: None,
            suggestions: Vec::new(),
            ranking: None,
            profiles: Vec::new(),
            profiles_loaded: false,
            result_index: 0,
            profile_index: 0,
            result_start: 0,
            profile_start: 0,
            page_size: 1,
            note: None,
            work: None,
            serve_profile: None,
            tune_this_model: Button::new(ID_TUNE_THIS_MODEL),
        }
    }

    pub fn select_catalog(&mut self, model: &str, quant: &str) {
        self.model = TextInput::single_line(ID_TUNE_MODEL, model, self.platform);
        self.quant = TextInput::single_line(QUANT, quant.to_ascii_uppercase(), self.platform);
        self.local = None;
        self.ranking = None;
        self.note = None;
        let _ = self.tabs.select(ID_TUNE_TAB);
    }

    pub fn focus_stops(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.controls.stops.iter().copied()
    }

    pub fn owns_focus(&self) -> bool {
        self.focused
            .is_some_and(|id| self.controls.stops.contains(&id))
    }

    pub fn sync_focus(&mut self, focus: Option<NodeId>) {
        self.focused = focus;
        let _ = self
            .tabs
            .set_focused(focus.filter(|id| self.tabs.contains(*id)));
        let _ = self
            .tune_this_model
            .set_focused(focus == Some(ID_TUNE_THIS_MODEL));
        for input in self.inputs_mut() {
            let _ = input.set_focused(focus == Some(input.id()));
        }
        for button in self.controls.buttons.values_mut() {
            let _ = button.set_focused(focus == Some(button.id()));
        }
    }

    pub fn is_editing(&self) -> bool {
        self.focused
            .is_some_and(|id| id == ID_TUNE_MODEL || id == QUANT || ADVANCED_FIELDS.contains(&id))
    }

    pub fn is_busy(&self) -> bool {
        self.work.is_some()
    }

    fn inputs_mut(&mut self) -> impl Iterator<Item = &mut TextInput> {
        [&mut self.model, &mut self.quant]
            .into_iter()
            .chain(self.advanced_fields.iter_mut())
    }

    pub fn profiles_tab(&self) -> bool {
        self.tabs.is_selected(ID_PROFILES_TAB)
    }

    pub fn prepare_profiles(&mut self, cx: &mut RuntimeCx) {
        if !self.profiles_loaded {
            self.load_profiles(cx);
        }
    }

    pub fn open_profiles(&mut self, cx: &mut RuntimeCx) {
        let _ = self.tabs.select(ID_PROFILES_TAB);
        if !self.profiles_loaded {
            self.load_profiles(cx);
        }
    }

    pub fn serve_profile(&self) -> Option<&SavedProfile> {
        self.serve_profile
            .as_ref()
            .or_else(|| self.profiles.first())
    }

    pub fn serve_profiles(&self) -> &[SavedProfile] {
        &self.profiles
    }

    pub fn selected_profile(&self) -> Option<&SavedProfile> {
        self.profiles.get(self.profile_index)
    }

    pub fn remember_selected_profile(&mut self) {
        self.serve_profile = self.selected_profile().cloned();
    }

    pub fn select_serve_profile(&mut self, index: usize) -> Option<&SavedProfile> {
        self.serve_profile = Some(self.profiles.get(index)?.clone());
        self.profile_index = index;
        if !(self.profile_start..self.profile_start + self.page_size).contains(&index) {
            self.profile_start = index.saturating_sub(self.page_size - 1);
        }
        self.serve_profile.as_ref()
    }

    pub fn reading_profiles(&self) -> bool {
        self.work
            .as_ref()
            .is_some_and(|(label, _)| *label == "Reading profiles…")
    }

    pub fn poll(&mut self, cx: &mut RuntimeCx) {
        let Some((_, receiver)) = self.work.as_ref() else {
            return;
        };
        let result = match receiver.try_recv() {
            Ok(result) => result,
            Err(TryRecvError::Empty) => return,
            Err(TryRecvError::Disconnected) => Err("The operation ended unexpectedly.".to_string()),
        };
        self.work = None;
        match result {
            Ok(Completed::Local(model)) => {
                self.model = TextInput::single_line(ID_TUNE_MODEL, &model.label, self.platform);
                self.local = Some(*model);
                self.ranking = None;
                self.note = None;
            }
            Ok(Completed::Ranked(ranking)) => {
                self.ranking = Some(ranking);
                self.result_index = 0;
                self.result_start = 0;
                self.note = None;
            }
            Ok(Completed::Profiles(directory, profiles)) => {
                let selected = self
                    .profiles
                    .get(self.profile_index)
                    .map(|entry| entry.path.clone());
                self.profiles
                    .retain(|entry| !entry.path.starts_with(&directory));
                for profile in profiles {
                    if !self.profiles.iter().any(|entry| entry.path == profile.path) {
                        self.profiles.push(profile);
                    }
                }
                self.sort_profiles();
                self.profile_index = selected
                    .and_then(|path| self.profiles.iter().position(|entry| entry.path == path))
                    .unwrap_or_default();
                self.profile_start = self.profile_index.saturating_sub(self.page_size - 1);
                self.note = None;
            }
            Ok(Completed::Profile(profile)) => {
                self.note = Some(format!("Profile ready: {}", profile.profile.name));
                let path = profile.path.clone();
                self.upsert_profile(*profile);
                self.profile_index = self
                    .profiles
                    .iter()
                    .position(|item| item.path == path)
                    .unwrap_or_default();
                self.profile_start = self.profile_index.saturating_sub(self.page_size - 1);
            }
            Err(error) => self.note = Some(error),
        }
        if self.profiles_tab() && !self.profiles_loaded {
            self.load_profiles(cx);
        }
        cx.request_redraw();
    }

    fn upsert_profile(&mut self, profile: SavedProfile) {
        if let Some(existing) = self
            .profiles
            .iter_mut()
            .find(|item| item.path == profile.path)
        {
            *existing = profile;
        } else {
            self.profiles.push(profile);
        }
        self.sort_profiles();
    }

    fn sort_profiles(&mut self) {
        self.profiles.sort_by(|a, b| {
            b.profile
                .created_at
                .cmp(&a.profile.created_at)
                .then(a.path.cmp(&b.path))
        });
    }

    fn submit(
        &mut self,
        cx: &mut RuntimeCx,
        label: &'static str,
        operate: impl FnOnce() -> Result<Completed, String> + Send + 'static,
    ) {
        if self.work.is_some() {
            return;
        }
        let (sender, receiver) = mpsc::channel();
        let proxy = cx.event_proxy();
        self.note = None;
        self.work = Some((label, receiver));
        std::thread::spawn(move || {
            let _ = sender.send(operate());
            if let Some(proxy) = proxy {
                let _ = proxy.wake(WAKE_TUNE);
            }
        });
        cx.request_redraw();
    }

    fn load_profiles(&mut self, cx: &mut RuntimeCx) {
        if self.work.is_some() {
            return;
        }
        self.profiles_loaded = true;
        self.submit(cx, "Reading profiles…", || {
            tune_jobs::list_profiles()
                .map(|(directory, profiles)| Completed::Profiles(directory, profiles))
        });
    }

    pub fn handle(
        &mut self,
        event: &InputEvent,
        cx: &mut RuntimeCx,
        tree: &UnstyledTree,
        catalog: &Catalog,
        bandwidth: Option<f64>,
    ) -> Vec<Effect> {
        let mut effects = Vec::new();
        let visible = |id| tree.bounds_of(id).is_some();
        let is_key = matches!(event, InputEvent::KeyDown { .. } | InputEvent::KeyUp { .. });
        let before_tab = self.tabs.selected();
        if !is_key || self.focused.is_some_and(|id| self.tabs.contains(id)) {
            effects.extend(self.tabs.handle_event(event));
        }
        if let InputEvent::SemanticAction {
            target,
            action: SemanticAction::Click | SemanticAction::Focus,
        } = event
            && self.tabs.contains(*target)
        {
            effects.extend(self.tabs.select(*target));
            effects.push(Effect::SetFocus(*target));
            effects.push(Effect::RequestRedraw);
        }
        if before_tab != self.tabs.selected() {
            self.note = None;
            if self.profiles_tab() && !self.profiles_loaded {
                self.load_profiles(cx);
            }
        }
        if !self.profiles_tab() && self.work.is_none() {
            let focus = self.focused;
            let state_before = (self.device.selected_id(), self.objective.selected_id());
            for control in [&mut self.device, &mut self.objective] {
                if !is_key || control.items().iter().any(|item| focus == Some(item.id)) {
                    effects.extend(control.handle_event(event));
                }
            }
            for input in self.inputs_mut().filter(|input| visible(input.id())) {
                effects.extend(input.handle_event(event, cx.now()));
            }
            let mut form_changed =
                state_before != (self.device.selected_id(), self.objective.selected_id());
            for effect in &effects {
                if let Effect::TextChanged { target, .. } = effect {
                    if *target == ID_TUNE_MODEL {
                        self.local = None;
                    }
                    form_changed = true;
                }
            }
            if form_changed {
                self.ranking = None;
                self.note = None;
            }
            if let InputEvent::FileDropped(path) = event {
                let path = PathBuf::from(path);
                self.submit(cx, "Reading GGUF…", move || {
                    ModelInput::local(&path).map(Box::new).map(Completed::Local)
                });
            }
        }
        for button in self
            .controls
            .buttons
            .values_mut()
            .filter(|button| visible(button.id()))
        {
            effects.extend(button.handle_event(event));
        }
        let activated: Vec<NodeId> = effects
            .iter()
            .filter_map(|effect| match effect {
                Effect::Activated(id) => Some(*id),
                _ => None,
            })
            .collect();
        for id in activated {
            match id {
                ID_TUNE_ADVANCED => self.advanced = !self.advanced,
                BROWSE => {
                    if let Some(path) = choose_file("Open GGUF", "GGUF model", "gguf") {
                        self.submit(cx, "Reading GGUF…", move || {
                            ModelInput::local(&path).map(Box::new).map(Completed::Local)
                        });
                    }
                }
                ID_TUNE_RUN => self.run(cx, catalog, bandwidth),
                VERIFY => {
                    if let Some(ranking) = self.ranking.clone() {
                        self.submit(cx, "Measuring the top CPU configurations…", || {
                            ranking
                                .verify()
                                .map(|result| Completed::Ranked(Box::new(result)))
                        });
                    }
                }
                SAVE => self.save(cx),
                PROFILE_OPEN => {
                    if let Some(path) = choose_file("Open Attune profile", "JSON profile", "json") {
                        self.submit(cx, "Reading profile…", move || {
                            SavedProfile::read(path)
                                .map(Box::new)
                                .map(Completed::Profile)
                        });
                    }
                }
                PROFILE_REFRESH => self.load_profiles(cx),
                PREV | NEXT => self.change_page(id == NEXT),
                _ if (SUGGESTION_BASE..SUGGESTION_BASE + 3).contains(&id.0) => {
                    if let Some(model) = self
                        .suggestions
                        .get((id.0 - SUGGESTION_BASE) as usize)
                        .cloned()
                    {
                        let quant = catalog
                            .find(&model)
                            .ok()
                            .and_then(|entry| {
                                entry
                                    .file_for(Quant::Q4_K_M)
                                    .or_else(|| entry.files.first())
                            })
                            .map_or("q4_k_m", |file| file.quant.as_str());
                        self.select_catalog(&model, quant);
                        effects.push(Effect::SetFocus(ID_TUNE_MODEL));
                    }
                }
                _ if (TABLE_BUTTON_BASE..TABLE_BUTTON_BASE + 80).contains(&id.0) => {
                    let slot = (id.0 - TABLE_BUTTON_BASE) as usize;
                    if self.profiles_tab() {
                        self.profile_index = self.profile_start + slot;
                    } else {
                        self.result_index = self.result_start + slot;
                    }
                }
                _ => {}
            }
        }
        effects
    }

    fn change_page(&mut self, forward: bool) {
        let start = if self.profiles_tab() {
            &mut self.profile_start
        } else {
            &mut self.result_start
        };
        *start = if forward {
            *start + self.page_size
        } else {
            start.saturating_sub(self.page_size)
        };
    }

    fn run(&mut self, cx: &mut RuntimeCx, catalog: &Catalog, bandwidth: Option<f64>) {
        let request = (|| {
            let input = if let Some(input) = &self.local {
                input.clone()
            } else {
                let model = catalog
                    .find(self.model.text().trim())
                    .map_err(|err| err.to_string())?;
                let quant = self
                    .quant
                    .text()
                    .trim()
                    .parse::<Quant>()
                    .map_err(|err| err.to_string())?;
                ModelInput::catalog(model, quant)?
            };
            let integer = |index: usize, name: &str, allow_zero: bool| {
                let text = self.advanced_fields[index].text().trim();
                if text.is_empty() {
                    return Ok(None);
                }
                text.parse::<u32>()
                    .ok()
                    .filter(|value| allow_zero || *value > 0)
                    .map(Some)
                    .ok_or_else(|| {
                        format!(
                            "{name} must be a {} integer.",
                            if allow_zero {
                                "nonnegative"
                            } else {
                                "positive"
                            }
                        )
                    })
            };
            let kv = match self.advanced_fields[3]
                .text()
                .trim()
                .to_ascii_lowercase()
                .as_str()
            {
                "" => None,
                "fp16" | "f16" => Some(Quant::Fp16),
                "q8_0" => Some(Quant::Q8_0),
                "q4_0" => Some(Quant::Q4_0),
                _ => return Err("KV cache accepts F16, Q8_0 or Q4_0.".to_string()),
            };
            Ok((
                input,
                Overrides {
                    context: integer(0, "Context", false)?,
                    threads: integer(1, "Threads", false)?,
                    batch: integer(2, "Batch", false)?,
                    kv,
                    layers: integer(4, "GPU layers", true)?,
                },
            ))
        })();
        let (input, overrides) = match request {
            Ok(request) => request,
            Err(error) => {
                self.note = Some(error);
                return;
            }
        };
        let objective = self
            .objective
            .selected_value()
            .and_then(|value| value.parse::<Objective>().ok())
            .unwrap_or_default();
        let device = self
            .device
            .selected_value()
            .and_then(|value| value.parse::<Device>().ok())
            .unwrap_or_default();
        self.advanced = false;
        self.submit(cx, "Estimating configurations…", move || {
            tune_jobs::estimate(input, objective, device, overrides, bandwidth)
                .map(|ranking| Completed::Ranked(Box::new(ranking)))
        });
    }

    fn save(&mut self, cx: &mut RuntimeCx) {
        let Some(ranking) = self.ranking.as_ref() else {
            return;
        };
        let mut dialog = FileDialogRequest::save_file()
            .with_title("Save Attune profile")
            .with_file_name(ranking.default_file_name())
            .with_filter(FileFilter::new("JSON profile", &["json"]));
        dialog.directory = attune_serve::profiles_dir().ok();
        let DialogResponse::Paths(paths) = show_file_dialog(&dialog) else {
            return;
        };
        let Some(mut path) = paths.into_iter().next() else {
            return;
        };
        if path.extension().is_none() {
            path.set_extension("json");
        }
        let name = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or("Attune profile");
        if let Some(profile) = ranking.profile(self.result_index, name) {
            self.submit(cx, "Saving profile…", move || {
                SavedProfile::write(path, profile)
                    .map(Box::new)
                    .map(Completed::Profile)
            });
        }
    }
}

fn select_file(dialog: FileDialogRequest) -> Option<PathBuf> {
    match show_file_dialog(&dialog) {
        DialogResponse::Paths(paths) => paths.into_iter().next(),
        _ => None,
    }
}

fn choose_file(title: &str, label: &str, extension: &str) -> Option<PathBuf> {
    select_file(
        FileDialogRequest::open_file()
            .with_title(title)
            .with_filter(FileFilter::new(label, &[extension])),
    )
}

fn segments(
    group: NodeId,
    ids: [NodeId; 3],
    labels: [(&str, &'static str); 3],
) -> SegmentedControl {
    SegmentedControl::new(
        group,
        ids.into_iter()
            .zip(labels)
            .map(|(id, (value, label))| SegmentItem::new(id, value, label)),
        Some(ids[0]),
    )
}

impl TuneView {
    pub fn build(
        &mut self,
        tree: &mut UnstyledTree,
        parent: NodeId,
        height: f32,
        catalog: &Catalog,
        serve: &mut ServeView,
        tokens: &GeistTokens,
    ) {
        self.controls.stops.clear();
        self.suggestions.clear();
        tree.add_part(Some(parent), PartSpec::new(WORKSPACE).layout(full_col(8.0)));

        let tab = self.tabs.selected().unwrap_or(ID_TUNE_TAB);
        self.controls.stops.extend_from_slice(self.tabs.tab_ids());
        tree.add_part(
            Some(WORKSPACE),
            PartSpec::new(TABLIST).layout(full_row(6.0)).semantics(
                SemanticsNode::new(TABLIST, Role::TabList, "Tune workspace")
                    .with_orientation(Orientation::Horizontal),
            ),
        );
        for (id, label) in [(ID_TUNE_TAB, "Tune"), (ID_PROFILES_TAB, "Profiles")] {
            let selected = id == tab;
            tree.add_part(
                Some(TABLIST),
                PartSpec::new(id)
                    .layout(tokens.control_layout(92.0))
                    .interactive(true)
                    .state(
                        PartState::new()
                            .with_flag(PartStateFlags::PRESSED, self.tabs.is_pressed(id)),
                    )
                    .semantics(
                        SemanticsNode::new(id, Role::Tab, label)
                            .with_selected(selected)
                            .with_controls([PANEL]),
                    )
                    .text(label)
                    .style(if selected {
                        primary_style(tokens)
                    } else {
                        tokens.interactive_style()
                    }),
            );
        }
        tree.add_part(
            Some(WORKSPACE),
            PartSpec::new(PANEL)
                .layout(full_col(8.0))
                .semantics(SemanticsNode::new(PANEL, Role::TabPanel, "").with_labelled_by([tab])),
        );

        if self.profiles_tab() {
            self.build_profiles(tree, height, serve, tokens);
        } else {
            self.build_form(tree, catalog, tokens);
            let settings_height = 154.0
                + if self.advanced { 52.0 } else { 0.0 }
                + if self.suggestions.is_empty() {
                    0.0
                } else {
                    40.0
                };
            self.set_page_size(height - settings_height - 158.0);
            // Keep the editor usable at the minimum height while Advanced is open.
            if self.ranking.is_some() && height >= settings_height + 146.0 {
                self.build_results(tree, tokens);
            }
        }
        let notice = self
            .work
            .as_ref()
            .map(|(label, _)| *label)
            .or(self.note.as_deref())
            .or_else(|| {
                if self.profiles_tab() {
                    return None;
                }
                self.ranking
                    .as_ref()
                    .and_then(|ranking| ranking.warnings.last().map(String::as_str))
            });
        if let Some(notice) = notice
            && !(self.profiles_tab() && serve.details_open())
        {
            let part = text_part(
                ID_TUNE_STATUS,
                notice.to_string(),
                full_width(22.0),
                tokens,
                tokens.fg_muted,
                400,
            )
            .semantics(
                SemanticsNode::new(ID_TUNE_STATUS, Role::Status, notice.to_string())
                    .with_live(LiveRegion::Polite),
            );
            tree.add_part(Some(PANEL), part);
        }
        self.sync_focus(self.focused);
    }

    fn build_form(&mut self, tree: &mut UnstyledTree, catalog: &Catalog, tokens: &GeistTokens) {
        let idle = self.work.is_none();
        let mut layout = full_col(8.0);
        layout.padding = taffy::Rect::length(10.0);
        tree.add_part(Some(PANEL), card_part(FORM, layout, tokens));
        tree.add_part(Some(FORM), PartSpec::new(SOURCE_ROW).layout(full_row(8.0)));
        let mut model_layout = tokens.control_layout(80.0);
        model_layout.flex_grow = 1.0;
        model_layout.min_size.width = taffy::LengthPercentageAuto::length(64.0);
        if idle {
            self.controls.stops.push(ID_TUNE_MODEL);
        }
        tree.add_part(
            Some(SOURCE_ROW),
            self.field_part(
                &self.model,
                "Catalog model",
                "Search catalog",
                model_layout,
                tokens,
            ),
        );
        let showing_suggestions = self.focused.is_some_and(|id| {
            id == ID_TUNE_MODEL || (SUGGESTION_BASE..SUGGESTION_BASE + 3).contains(&id.0)
        });
        if idle && self.local.is_none() && showing_suggestions {
            let query = self.model.text().trim();
            let exact = catalog
                .find(query)
                .is_ok_and(|model| model.id.eq_ignore_ascii_case(query));
            if !exact {
                self.suggestions = if query.is_empty() {
                    catalog
                        .models
                        .iter()
                        .take(3)
                        .map(|model| model.id.clone())
                        .collect()
                } else {
                    catalog
                        .suggest_ids(query, 3)
                        .into_iter()
                        .map(str::to_string)
                        .collect()
                };
            }
        }
        if !self.suggestions.is_empty() {
            tree.add_part(Some(FORM), PartSpec::new(SUGGESTIONS).layout(full_row(6.0)));
            let width = 100.0 / self.suggestions.len() as f32;
            for (index, model) in self.suggestions.iter().enumerate() {
                let id = NodeId(SUGGESTION_BASE + index as u64);
                let button = self
                    .controls
                    .button(id, "", true, 80.0, tokens)
                    .layout(percent_control(width, tokens.ctrl_height))
                    .semantics(SemanticsNode::new(id, Role::Button, model.clone()))
                    .render_slot(caption(model.clone(), tokens, tokens.fg, 400, 8.0));
                tree.add_part(Some(SUGGESTIONS), button);
            }
        }
        let browse = self
            .controls
            .button(BROWSE, "Open GGUF…", idle, 99.0, tokens);
        tree.add_part(Some(SOURCE_ROW), browse);
        tree.add_part(
            Some(SOURCE_ROW),
            text_part(
                QUANT_CAPTION,
                "Quant",
                tokens.control_layout(46.0),
                tokens,
                tokens.fg_muted,
                500,
            ),
        );
        if let Some(local) = self.local.as_ref() {
            tree.add_part(
                Some(SOURCE_ROW),
                text_part(
                    QUANT_GROUP,
                    local.quant_label.to_ascii_uppercase(),
                    tokens.control_layout(76.0),
                    tokens,
                    tokens.fg_muted,
                    500,
                )
                .semantics(SemanticsNode::new(
                    QUANT_GROUP,
                    Role::Label,
                    format!("GGUF quant: {}", local.quant_label),
                )),
            );
        } else {
            if idle {
                self.controls.stops.push(QUANT);
            }
            tree.add_part(
                Some(SOURCE_ROW),
                self.field_part(
                    &self.quant,
                    "Weight quant",
                    "Q4_K_M",
                    tokens.control_layout(74.0),
                    tokens,
                ),
            );
        }
        tree.add_part(Some(FORM), PartSpec::new(SETTINGS).layout(full_row(8.0)));
        for (group, title, control) in [
            (DEVICE, "Device", &self.device),
            (OBJECTIVE, "Objective", &self.objective),
        ] {
            if idle && let Some(selected) = control.selected_id() {
                self.controls.stops.push(selected);
            }
            add_segment_group(tree, SETTINGS, group, title, control, idle, tokens);
        }

        tree.add_part(Some(FORM), PartSpec::new(ACTIONS).layout(full_row(8.0)));
        let mut advanced = self
            .controls
            .button(ID_TUNE_ADVANCED, "Advanced", idle, 96.0, tokens);
        if let Some(node) = advanced.semantics.as_mut() {
            node.expanded = Some(self.advanced);
            if self.advanced {
                node.controls.push(ADVANCED_ROW);
            }
        }
        tree.add_part(Some(ACTIONS), advanced);
        let can_run = idle && !self.model.text().trim().is_empty();
        let mut run = self
            .controls
            .button(ID_TUNE_RUN, "Run tune", can_run, 110.0, tokens);
        run.layout.margin.left = taffy::LengthPercentageAuto::auto();
        if can_run {
            run = run.style(primary_style(tokens));
        }
        tree.add_part(Some(ACTIONS), run);

        if self.advanced {
            tree.add_part(
                Some(FORM),
                PartSpec::new(ADVANCED_ROW)
                    .layout(full_row(6.0))
                    .semantics(SemanticsNode::new(
                        ADVANCED_ROW,
                        Role::Group,
                        "Advanced settings",
                    )),
            );
            for (index, (input, label)) in self
                .advanced_fields
                .iter()
                .zip(["Context", "Threads", "Batch", "KV cache", "GPU layers"])
                .enumerate()
            {
                let field = NodeId(FIELD_LABEL_BASE + index as u64);
                let mut column = full_col(2.0);
                column.size.width = taffy::Dimension::percent(0.2);
                column.flex_shrink = 1.0;
                column.min_size.width = taffy::LengthPercentageAuto::length(0.0);
                tree.add_part(Some(ADVANCED_ROW), PartSpec::new(field).layout(column));
                tree.add_part(
                    Some(field),
                    text_part(
                        NodeId(FIELD_LABEL_BASE + index as u64 + 5),
                        label,
                        full_width(15.0),
                        tokens,
                        tokens.fg_muted,
                        500,
                    ),
                );
                tree.add_part(
                    Some(field),
                    self.field_part(input, label, "Auto", full_width(tokens.ctrl_height), tokens),
                );
            }
            if idle {
                self.controls.stops.extend(ADVANCED_FIELDS);
            }
        }
    }

    fn field_part(
        &self,
        input: &TextInput,
        label: &'static str,
        placeholder: &str,
        layout: taffy::Style,
        tokens: &GeistTokens,
    ) -> PartSpec {
        let active = self.work.is_none();
        let (display, color) = if input.text().is_empty() {
            (placeholder.to_string(), tokens.fg_muted)
        } else {
            (input.text().to_string(), tokens.fg)
        };
        let mut part = input_part(input, label, placeholder, false, layout, tokens)
            .interactive(active)
            .state(PartState::new().with_flag(PartStateFlags::DISABLED, !active))
            .render_slot(caption(display, tokens, color, 400, 8.0));
        part.text = None;
        if let Some(node) = part.semantics.as_mut() {
            node.disabled = !active;
        }
        part
    }

    fn set_page_size(&mut self, height: f32) {
        self.page_size = ((height / TABLE_ROW_HEIGHT).floor().max(1.0) as usize).min(17);
    }

    fn build_results(&mut self, tree: &mut UnstyledTree, tokens: &GeistTokens) {
        let Some(ranking) = self.ranking.as_ref() else {
            return;
        };
        let n = ranking.configs.len();
        self.result_start = self.result_start.min(n.saturating_sub(1));
        let start = self.result_start;
        let end = (start + self.page_size).min(n);
        let rows = ranking.configs[start..end]
            .iter()
            .enumerate()
            .map(|(slot, entry)| {
                let index = start + slot;
                vec![
                    format!("#{} · {} ctx", index + 1, entry.config.n_ctx),
                    entry.device.as_str().to_ascii_uppercase(),
                    format!("{:.1}", entry.decode_tps),
                    format!("{:.0}", entry.ttft_ms),
                    format_memory(ranking.ram_bytes(entry)),
                    if entry.verified {
                        "Measured"
                    } else {
                        "Estimated"
                    }
                    .to_string(),
                ]
            })
            .collect::<Vec<_>>();
        let detail = ranking.configs.get(self.result_index).map(|entry| {
            let cfg = &entry.config;
            let mut description = format!(
                "{} threads  ·  batch {}  ·  KV {}  ·  {} GPU layers",
                cfg.n_threads,
                cfg.n_batch,
                cfg.cache_kv.as_str().to_ascii_uppercase(),
                cfg.n_gpu_layers
            );
            if let Some(vram) = ranking.vram_bytes(entry) {
                description.push_str(&format!("  ·  {} VRAM", format_memory(vram)));
            }
            description
        });
        let verify = ranking.can_verify() && self.work.is_none();
        self.build_pager(
            tree,
            format!("Results  {}–{} of {n}", start + 1, end),
            start,
            end,
            n,
            tokens,
        );
        draw_table(
            tree,
            ID_TUNE_RESULTS,
            &[
                ("Config", 26.0),
                ("Device", 12.0),
                ("tok/s", 12.0),
                ("TTFT ms", 13.0),
                ("RAM", 15.0),
                ("Source", 22.0),
            ],
            rows,
            self.result_index.checked_sub(start),
            &mut self.controls,
            tokens,
        );
        if let Some(detail) = detail {
            tree.add_part(
                Some(PANEL),
                text_part(
                    RESULTS_DETAIL,
                    detail,
                    full_width(20.0),
                    tokens,
                    tokens.fg_muted,
                    400,
                ),
            );
        }
        tree.add_part(
            Some(PANEL),
            PartSpec::new(RESULTS_TOOLS).layout(full_row(8.0)),
        );
        if verify {
            let button = self
                .controls
                .button(VERIFY, "Verify top 2", true, 106.0, tokens);
            tree.add_part(Some(RESULTS_TOOLS), button);
        }
        let button =
            self.controls
                .button(SAVE, "Save profile…", self.work.is_none(), 108.0, tokens);
        tree.add_part(Some(RESULTS_TOOLS), button);
    }

    fn build_profiles(
        &mut self,
        tree: &mut UnstyledTree,
        height: f32,
        serve: &mut ServeView,
        tokens: &GeistTokens,
    ) {
        if serve.details_open() {
            if let Some(entry) = self.selected_profile() {
                serve.build_profile_details(tree, PANEL, entry, tokens);
                return;
            }
            serve.show_profile_list();
        }
        let notice_height = if self.work.is_some() || self.note.is_some() {
            30.0
        } else {
            0.0
        };
        self.set_page_size(height - 288.0 - notice_height);
        tree.add_part(
            Some(PANEL),
            PartSpec::new(PROFILES_BAR).layout(full_row(8.0)),
        );
        let idle = self.work.is_none();
        for (id, label, enabled, width) in [
            (PROFILE_OPEN, "Open JSON…", idle, 102.0),
            (PROFILE_REFRESH, "Refresh", idle, 76.0),
        ] {
            tree.add_part(
                Some(PROFILES_BAR),
                self.controls.button(id, label, enabled, width, tokens),
            );
        }
        let n = self.profiles.len();
        if n == 0 {
            if self.work.is_none() {
                tree.add_part(
                    Some(PANEL),
                    text_part(
                        PROFILE_EMPTY,
                        "No saved profiles",
                        full_width(32.0),
                        tokens,
                        tokens.fg_muted,
                        400,
                    )
                    .semantics(SemanticsNode::new(
                        PROFILE_EMPTY,
                        Role::Label,
                        "No saved profiles",
                    )),
                );
            }
            if serve.has_model_job() {
                serve.build_profile_controls(tree, PANEL, None, tokens);
            } else {
                serve.clear_controls();
            }
            return;
        }
        self.profile_start = self.profile_start.min(n - 1);
        self.profile_index = self.profile_index.min(n - 1);
        let start = self.profile_start;
        let end = (start + self.page_size).min(n);
        let rows = self.profiles[start..end]
            .iter()
            .map(|entry| {
                let model = &entry.profile.model.path;
                let model_name = model.rsplit(['/', '\\']).next().unwrap_or(model);
                vec![
                    entry.profile.name.clone(),
                    model_name.to_string(),
                    entry.profile.device().to_ascii_uppercase(),
                ]
            })
            .collect();
        if start > 0 || end < n {
            self.build_pager(
                tree,
                format!("Profiles  {}–{} of {n}", start + 1, end),
                start,
                end,
                n,
                tokens,
            );
        }
        draw_table(
            tree,
            ID_PROFILE_TABLE,
            &[("Name", 43.0), ("Model", 42.0), ("Device", 15.0)],
            rows,
            self.profile_index.checked_sub(start),
            &mut self.controls,
            tokens,
        );
        serve.build_profile_controls(tree, PANEL, self.selected_profile(), tokens);
    }

    fn build_pager(
        &mut self,
        tree: &mut UnstyledTree,
        title: String,
        start: usize,
        end: usize,
        total: usize,
        tokens: &GeistTokens,
    ) {
        tree.add_part(
            Some(PANEL),
            PartSpec::new(RESULTS_TOP).layout(full_row(6.0)),
        );
        let mut layout = full_width(tokens.ctrl_height);
        layout.size.width = taffy::Dimension::auto();
        layout.flex_grow = 1.0;
        tree.add_part(
            Some(RESULTS_TOP),
            text_part(RESULTS_TITLE, title, layout, tokens, tokens.fg, 600),
        );
        if start > 0 || end < total {
            tree.add_part(
                Some(RESULTS_TOP),
                self.controls.button(PREV, "Prev", start > 0, 50.0, tokens),
            );
            tree.add_part(
                Some(RESULTS_TOP),
                self.controls
                    .button(NEXT, "Next", end < total, 50.0, tokens),
            );
        }
    }
}

fn full_width(height: f32) -> taffy::Style {
    percent_control(100.0, height)
}

fn format_memory(bytes: f64) -> String {
    if bytes < 1e9 {
        format!("{:.0} MB", bytes / 1e6)
    } else {
        format!("{:.1} GB", bytes / 1e9)
    }
}

fn percent_control(width: f32, height: f32) -> taffy::Style {
    taffy::Style {
        size: taffy::Size {
            width: taffy::Dimension::percent(width / 100.0),
            height: taffy::Dimension::length(height),
        },
        flex_shrink: 1.0,
        min_size: taffy::Size {
            width: taffy::LengthPercentageAuto::length(0.0),
            height: taffy::LengthPercentageAuto::auto(),
        },
        ..Default::default()
    }
}

fn full_col(gap: f32) -> taffy::Style {
    let mut layout = flex_col(gap);
    layout.size.width = taffy::Dimension::percent(1.0);
    layout.flex_shrink = 0.0;
    layout
}

fn full_row(gap: f32) -> taffy::Style {
    let mut layout = flex_row(gap);
    layout.size.width = taffy::Dimension::percent(1.0);
    layout.flex_shrink = 0.0;
    layout
}

fn caption(
    text: impl Into<Cow<'static, str>>,
    tokens: &GeistTokens,
    color: Color,
    weight: u16,
    inset: f64,
) -> impl FnMut(&mut PaintCx, Rect, &PartState) + 'static {
    let text = text.into();
    let font = tokens.font_size;
    let height = f64::from(tokens.line_height);
    move |cx, rect, _| {
        cx.draw_text_left_cow(
            Rect {
                x: rect.x + inset,
                y: rect.y + (rect.height - height) * 0.5,
                width: (rect.width - inset * 2.0).max(0.0),
                height,
            },
            text.clone(),
            TextStyle::new(font, GeistTokens::rgb(color))
                .weight(weight)
                .overflow(TextOverflow::Ellipsis),
        );
    }
}

fn text_part(
    id: NodeId,
    value: impl Into<Cow<'static, str>>,
    layout: taffy::Style,
    tokens: &GeistTokens,
    color: Color,
    weight: u16,
) -> PartSpec {
    PartSpec::new(id)
        .layout(layout)
        .render_slot(caption(value, tokens, color, weight, 0.0))
}

fn primary_style(tokens: &GeistTokens) -> Style {
    Style::new()
        .base(
            BoxStyle::new()
                .bg(tokens.primary_bg)
                .radius(tokens.radius_ctrl)
                .text(tokens.font_size, true, GeistTokens::rgb(tokens.primary_fg)),
        )
        .when(
            PartStateFlags::HOVER,
            BoxStyle::new().bg(tokens.primary_hover),
        )
        .when(
            PartStateFlags::PRESSED,
            BoxStyle::new().bg(tokens.border_strong),
        )
        .when(
            PartStateFlags::FOCUS_VISIBLE,
            BoxStyle::new().focus_ring(2.0, 2.0, tokens.ring),
        )
}

fn add_segment_group(
    tree: &mut UnstyledTree,
    parent: NodeId,
    group: NodeId,
    label: &'static str,
    control: &SegmentedControl,
    enabled: bool,
    tokens: &GeistTokens,
) {
    let mut group_layout = full_col(2.0);
    group_layout.size.width = taffy::Dimension::length(if group == DEVICE { 110.0 } else { 188.0 });
    let label_id = if group == DEVICE {
        NodeId(20_070)
    } else {
        NodeId(20_071)
    };
    let row_id = if group == DEVICE {
        NodeId(20_072)
    } else {
        NodeId(20_073)
    };
    tree.add_part(
        Some(parent),
        PartSpec::new(group).layout(group_layout).semantics(
            SemanticsNode::new(group, Role::RadioGroup, label)
                .with_orientation(Orientation::Horizontal)
                .with_children(control.items().iter().map(|item| item.id)),
        ),
    );
    tree.add_part(
        Some(group),
        text_part(
            label_id,
            label,
            full_width(15.0),
            tokens,
            tokens.fg_muted,
            500,
        ),
    );
    tree.add_part(
        Some(group),
        PartSpec::new(row_id).layout(full_row(2.0)).style(
            Style::new().base(
                BoxStyle::new()
                    .bg(tokens.surface_elevated)
                    .radius(tokens.radius_ctrl),
            ),
        ),
    );
    let widths = if group == DEVICE {
        [34.0, 32.0, 34.0]
    } else {
        [32.0, 41.0, 27.0]
    };
    for (item, width) in control.items().iter().zip(widths) {
        let mut part = segmented_item_part(
            control,
            item,
            percent_control(width, tokens.ctrl_height),
            tokens,
        )
        .interactive(enabled);
        if let Some(semantics) = part.semantics.as_mut() {
            semantics.disabled = !enabled;
        }
        tree.add_part(Some(row_id), part);
    }
}

fn draw_table(
    tree: &mut UnstyledTree,
    table: NodeId,
    columns: &[(&str, f32)],
    rows: Vec<Vec<String>>,
    selected: Option<usize>,
    controls: &mut Controls,
    tokens: &GeistTokens,
) {
    let label = if table == ID_TUNE_RESULTS {
        "Ranked configurations"
    } else {
        "Saved profiles"
    };
    tree.add_part(
        Some(PANEL),
        PartSpec::new(table)
            .layout(full_col(0.0))
            .style(
                Style::new().base(
                    BoxStyle::new()
                        .bg(tokens.surface)
                        .radius(tokens.radius_card),
                ),
            )
            .semantics(SemanticsNode::new(table, Role::Grid, label)),
    );
    tree.add_part(
        Some(table),
        PartSpec::new(TABLE_HEADER)
            .layout(full_row(0.0))
            .semantics(SemanticsNode::new(TABLE_HEADER, Role::GridRow, "Columns")),
    );
    for (index, &(label, width)) in columns.iter().enumerate() {
        let id = NodeId(HEADER_BASE + index as u64);
        tree.add_part(
            Some(TABLE_HEADER),
            PartSpec::new(id)
                .layout(percent_control(width, TABLE_ROW_HEIGHT))
                .semantics(SemanticsNode::new(
                    id,
                    Role::ColumnHeader,
                    label.to_string(),
                ))
                .render_slot(caption(
                    label.to_string(),
                    tokens,
                    tokens.fg_muted,
                    600,
                    6.0,
                )),
        );
    }
    for (slot, values) in rows.into_iter().enumerate() {
        let id = NodeId(TABLE_ROW_BASE + slot as u64);
        let active = selected == Some(slot);
        let bg = if active {
            tokens.surface_hover
        } else {
            tokens.surface
        };
        tree.add_part(
            Some(table),
            PartSpec::new(id)
                .layout(full_row(0.0))
                .style(Style::new().base(BoxStyle::new().bg(bg)))
                .semantics(SemanticsNode::new(id, Role::GridRow, "").with_selected(active)),
        );
        for (index, (value, &(_, width))) in values.into_iter().zip(columns).enumerate() {
            let cell = NodeId(TABLE_CELL_BASE + slot as u64 * 8 + index as u64);
            let layout = percent_control(width, TABLE_ROW_HEIGHT);
            let mut part = PartSpec::new(cell)
                .layout(layout)
                .semantics(SemanticsNode::new(cell, Role::GridCell, value.clone()));
            if index == 0 {
                tree.add_part(Some(id), part);
                let button_id = NodeId(TABLE_BUTTON_BASE + slot as u64);
                let button = controls
                    .button(button_id, "", true, width, tokens)
                    .layout(full_width(TABLE_ROW_HEIGHT))
                    .semantics(SemanticsNode::new(button_id, Role::Button, value.clone()))
                    .style(
                        Style::new()
                            .when(
                                PartStateFlags::HOVER,
                                BoxStyle::new().bg(tokens.surface_active),
                            )
                            .when(
                                PartStateFlags::PRESSED,
                                BoxStyle::new().bg(tokens.surface_elevated),
                            )
                            .when(
                                PartStateFlags::FOCUS_VISIBLE,
                                BoxStyle::new().focus_ring(2.0, 0.0, tokens.ring),
                            ),
                    )
                    .render_slot(caption(value, tokens, tokens.fg, 600, 6.0));
                tree.add_part(Some(cell), button);
            } else {
                part = part.render_slot(caption(value, tokens, tokens.fg, 400, 5.0));
                tree.add_part(Some(id), part);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;
    use crate::{AttuneGuiApp, ID_MAIN, ID_NAV_MODELS, ID_NAV_TUNE};

    #[test]
    fn conversations_selects_and_starts_a_profile_in_the_anchored_popup() {
        use crate::conversations_view::{EDITOR, MODEL, NEW_CHAT, SEND};
        use crate::serve_view::MODEL_POPUP;
        use crate::{Tab, WAKE_SERVE};

        let mut app = AttuneGuiApp::new();
        app.tune.profiles_loaded = true;
        for index in 0..4 {
            let name = format!("Fixture profile {index}");
            app.tune.upsert_profile(SavedProfile {
                path: std::env::temp_dir()
                    .join(format!("attune-popup-{}-{index}.json", std::process::id())),
                profile: attune_profile::Profile {
                    name,
                    ..Default::default()
                },
            });
        }
        let viewport = Size {
            width: 760.0,
            height: 480.0,
        };
        let mut harness = TestHarness::new(app, viewport);
        harness.click_node(NEW_CHAT);
        harness.click_node(EDITOR);
        harness.send_ime_commit("Keep my draft");
        harness.click_node(MODEL);
        let tree = harness.semantics().expect("popup semantics");
        let anchor = tree.find(MODEL).expect("model button");
        let popup = tree.find(MODEL_POPUP).expect("local model popup");
        let first = tree
            .nodes
            .iter()
            .find(|node| node.label.starts_with("Fixture profile 0"))
            .expect("first model button");
        assert_eq!(harness.app().active_tab, Tab::Conversations);
        assert_eq!(anchor.expanded, Some(true));
        assert_eq!(anchor.controls, [MODEL_POPUP]);
        assert_eq!(tree.focused, Some(first.id));
        assert!(!tree
            .nodes
            .iter()
            .any(|node| matches!(node.label.as_ref(), "Start model" | "Start on CPU")));
        let popup_hugs_trigger = |tree: &SemanticsTree| {
            let trigger = tree.find(MODEL).unwrap().bounds;
            let popup = tree.find(MODEL_POPUP).unwrap().bounds;
            assert!((popup.x - trigger.x).abs() < 0.01);
            assert!((trigger.y - (popup.y + popup.height) - 8.0).abs() < 0.01);
        };
        popup_hugs_trigger(&tree);
        assert!(popup.bounds.contains(Point {
            x: first.bounds.x + 2.0,
            y: first.bounds.y + 2.0
        }));
        assert!(audit_semantics_tree(&tree).is_empty(), "{:?}", tree.audit());
        harness.resize(Size {
            width: 1080.0,
            height: 680.0,
        });
        popup_hugs_trigger(&harness.semantics().unwrap());
        harness.resize(viewport);

        harness.press_key(Key::Escape);
        let closed = harness.semantics().expect("closed popup");
        assert!(closed.find(MODEL_POPUP).is_none());
        assert_eq!(closed.focused, Some(MODEL));
        harness.press_key(Key::Enter);
        let next = tree
            .nodes
            .iter()
            .find(|node| node.label == "Next")
            .expect("next profile page");
        harness.click_node(next.id);
        let tree = harness.semantics().expect("profile options");
        let last = tree
            .nodes
            .iter()
            .find(|node| node.label.starts_with("Fixture profile 3"))
            .expect("last profile");
        harness.click_node(last.id);
        assert_eq!(
            harness.app().tune.serve_profile().unwrap().profile.name,
            "Fixture profile 3"
        );
        let loading = harness.semantics().expect("loading model");
        assert!(loading.find(SEND).unwrap().disabled);
        assert!(loading.nodes.iter().any(|node| node.label == "Cancel"));

        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            harness.wake(WAKE_SERVE);
            let tree = harness.semantics().expect("launch feedback");
            if tree.nodes.iter().any(|node| {
                node.role == Role::Status && node.label.contains("failed to read profile")
            }) {
                assert!(tree.find(MODEL_POPUP).is_some());
                break;
            }
            assert!(
                Instant::now() < deadline,
                "popup must show the launch error"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        let editor = harness.semantics().unwrap().find(EDITOR).unwrap().bounds;
        harness.click_at(Point {
            x: editor.x + editor.width - 8.0,
            y: editor.y + editor.height * 0.5,
        });
        let tree = harness.semantics().expect("conversation after dismiss");
        assert!(tree.find(MODEL_POPUP).is_none());
        assert_eq!(
            tree.find(EDITOR).unwrap().text_value.as_deref(),
            Some("Keep my draft")
        );
        assert_eq!(harness.app().active_tab, Tab::Conversations);
        harness.app_mut().tune.profiles.clear();
        harness.click_node(MODEL);
        let choose = harness
            .semantics()
            .unwrap()
            .nodes
            .into_iter()
            .find(|node| node.label == "Choose profile")
            .unwrap();
        harness.click_node(choose.id);
        assert_eq!(harness.app().active_tab, Tab::Tune);
        assert!(harness.app().tune.profiles_tab());
        assert_eq!(harness.semantics().unwrap().focused, Some(ID_PROFILES_TAB));
    }

    #[test]
    fn tunes_a_catalog_model_and_shows_its_run_options_in_profiles() {
        use crate::serve_view::{BACK, COPY, DEVICE_CPU, PROFILE_DETAILS, START};
        let mut harness = TestHarness::new(
            AttuneGuiApp::new(),
            Size {
                width: 1080.0,
                height: 680.0,
            },
        );
        harness.click_node(ID_NAV_TUNE);
        assert!(
            harness
                .semantics()
                .expect("semantics")
                .find(ID_TUNE_RUN)
                .expect("run")
                .disabled
        );
        harness.click_node(ID_TUNE_MODEL);
        harness.press_key(Key::Tab);
        assert_eq!(
            harness.semantics().expect("semantics").focused,
            Some(NodeId(SUGGESTION_BASE))
        );
        harness.press_key(Key::Enter);
        assert!(!harness.app().tune.model.text().is_empty());
        harness.click_node(ID_NAV_MODELS);
        let row = harness
            .app()
            .models
            .selected_row()
            .expect("recommended model");
        let expected = row.model_id.clone();
        harness.click_node(ID_TUNE_THIS_MODEL);
        let tree = harness.semantics().expect("tune semantics");
        assert_eq!(
            tree.find(ID_TUNE_MODEL)
                .expect("model field")
                .text_value
                .as_deref(),
            Some(expected.as_str())
        );
        assert_eq!(
            tree.find(DEVICE_ITEMS[0]).expect("Auto").checked,
            Some(CheckedState::Checked)
        );
        assert_eq!(
            tree.find(OBJECTIVE_ITEMS[0]).expect("Balanced").checked,
            Some(CheckedState::Checked)
        );
        assert!(audit_semantics_tree(&tree).is_empty(), "{:?}", tree.audit());

        harness.click_node(ID_TUNE_ADVANCED);
        assert!(harness
            .semantics()
            .expect("semantics")
            .find(ADVANCED_FIELDS[0])
            .is_some());
        harness.click_node(ID_TUNE_ADVANCED);
        let app = harness.app_mut();
        app.tune.select_catalog("smollm2-135m-instruct", "q4_k_m");
        app.models
            .set_measured_bandwidth(30.0, app.hardware.as_ref().ok());
        harness.wake(0);
        harness.click_node(ID_TUNE_RUN);
        let deadline = Instant::now() + Duration::from_secs(8);
        while harness.app().tune.is_busy() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
            harness.wake(WAKE_TUNE);
        }
        let ranking = harness
            .app()
            .tune
            .ranking
            .as_ref()
            .expect("completed estimate");
        assert!(ranking
            .configs
            .iter()
            .all(|entry| entry.fits && !entry.verified));
        let document = ranking
            .profile(1, "Test profile")
            .expect("selected configuration");
        // The speed knobs come from the selected config, but the window is
        // grown from memory after ranking (chat-context design, Part 1).
        assert!(document.load_config.n_ctx >= ranking.configs[1].config.n_ctx);
        assert!(document.load_config.n_ctx <= attune_tune::CHAT_CTX_CAP);
        assert_eq!(
            document
                .fallbacks
                .if_ram_insufficient
                .as_ref()
                .expect("fallback recorded")
                .n_ctx,
            (document.load_config.n_ctx / 2).max(256)
        );
        assert_eq!(
            document.compute_config.n_threads,
            ranking.configs[1].config.n_threads
        );
        assert_eq!(document.model.quant, "q4_k_m");
        assert!(document.model.source.is_some());

        harness.resize(Size {
            width: 760.0,
            height: 480.0,
        });
        let tree = harness.semantics().expect("minimum window semantics");
        let table = tree
            .find(ID_TUNE_RESULTS)
            .expect("results table in the minimum window");
        let save = tree.find(SAVE).expect("save button in the minimum window");
        let panel = tree.find(ID_MAIN).expect("main panel").bounds;
        let bottom = panel.y + panel.height;
        assert!(table.bounds.y + table.bounds.height <= bottom);
        assert!(
            save.bounds.y + save.bounds.height <= bottom,
            "save button {:?} extends past the main panel {panel:?}",
            save.bounds,
        );
        assert!(audit_semantics_tree(&tree).is_empty(), "{:?}", tree.audit());

        let path =
            std::env::temp_dir().join(format!("attune-gui-test-{}.json", std::process::id()));
        let mut document = document;
        document.load_config.n_gpu_layers = 1;
        let entry = SavedProfile::write(path.clone(), document).expect("save and reopen profile");
        let tune = &mut harness.app_mut().tune;
        tune.profiles_loaded = true;
        tune.upsert_profile(entry);
        harness.click_node(ID_PROFILES_TAB);
        let tree = harness.semantics().expect("profiles semantics");
        assert!(tree.find(ID_PROFILE_TABLE).is_some());
        assert_eq!(tree.find(START).unwrap().label, "Start model");
        assert!(tree.find(PROFILE_DETAILS).is_some());
        assert!(tree.find(START).unwrap().bounds.y + 32.0 <= bottom);
        assert!(audit_semantics_tree(&tree).is_empty(), "{:?}", tree.audit());
        harness.click_node(DEVICE_CPU);
        assert_eq!(
            harness
                .semantics()
                .unwrap()
                .find(DEVICE_CPU)
                .unwrap()
                .pressed,
            Some(CheckedState::Checked)
        );
        harness.click_node(PROFILE_DETAILS);
        let tree = harness.semantics().expect("profile detail semantics");
        assert_eq!(
            tree.find(ID_MAIN).expect("main panel").labelled_by,
            [ID_NAV_TUNE]
        );
        assert_eq!(tree.focused, Some(BACK));
        assert!(tree.find(COPY).is_some());
        assert!(tree.nodes.iter().any(|node| node.label == "Sampling"));
        assert!(audit_semantics_tree(&tree).is_empty(), "{:?}", tree.audit());
        harness.click_node(COPY);
        assert!(harness.clipboard_text().unwrap().ends_with(" --device cpu"));
        let copy_json = tree
            .nodes
            .iter()
            .find(|node| node.label == "Copy JSON")
            .unwrap();
        harness.click_node(copy_json.id);
        let json: serde_json::Value =
            serde_json::from_str(harness.clipboard_text().unwrap()).unwrap();
        assert_eq!(json["load_config"]["n_gpu_layers"], 1);
        harness.click_node(BACK);
        assert!(harness
            .semantics()
            .unwrap()
            .find(ID_PROFILE_TABLE)
            .is_some());
        std::fs::remove_file(path).expect("remove test profile");
    }

    #[test]
    fn a_missing_model_is_offered_for_download_in_the_chat_popup() {
        use crate::conversations_view::{MODEL, NEW_CHAT};
        use crate::serve_view::MODEL_POPUP;

        let mut app = AttuneGuiApp::new();
        app.tune.profiles_loaded = true;
        let tag = format!("attune-missing-{}", std::process::id());
        let mut profile = attune_profile::Profile {
            name: "Missing fixture".into(),
            ..Default::default()
        };
        profile.model.path = format!("~/.attune/models/Qwen/{tag}/m.gguf");
        profile.model.source = Some(attune_profile::ModelSource {
            repo: format!("Qwen/{tag}"),
            file: "m.gguf".into(),
            revision: "main".into(),
            sha256: "a".repeat(64),
            size: 2_500_000_000,
        });
        app.tune.upsert_profile(SavedProfile {
            path: std::env::temp_dir().join(format!("attune-missing-{tag}.json")),
            profile,
        });
        let mut harness = TestHarness::new(
            app,
            Size {
                width: 760.0,
                height: 480.0,
            },
        );
        harness.click_node(NEW_CHAT);
        harness.click_node(MODEL);
        let tree = harness.semantics().expect("model popup");
        let row = tree
            .nodes
            .iter()
            .find(|node| node.label.starts_with("m, "))
            .expect("missing model row");
        assert!(
            row.label.contains("not downloaded (2.5 GB)"),
            "{}",
            row.label
        );

        harness.click_node(row.id);
        let tree = harness.semantics().expect("download offer");
        assert!(tree.find(MODEL_POPUP).is_some(), "the popup stays open");
        assert!(
            tree.nodes
                .iter()
                .any(|node| node.label.contains("is not downloaded yet (2.5 GB)")),
            "{:?}",
            tree.nodes
                .iter()
                .map(|node| node.label.as_ref())
                .collect::<Vec<_>>()
        );
        assert!(
            tree.nodes
                .iter()
                .any(|node| node.label == "Download 2.5 GB and start"),
            "no download action"
        );
        assert!(audit_semantics_tree(&tree).is_empty(), "{:?}", tree.audit());
    }
}
