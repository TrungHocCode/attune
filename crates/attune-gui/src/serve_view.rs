use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::thread::{self, JoinHandle};

use attune_hal::HardwareInfo;
use attune_serve::{launch_local, ServeDevice, ServeError, ShutdownSignal};
use uicraft::behaviors::{PopupOptions, PopupSide};
use uicraft::prelude::*;

use crate::conversations_view::MODEL;
use crate::tune_jobs::SavedProfile;
use crate::ui::{button::button_part, card::card_part, tokens::GeistTokens};

pub(crate) const WAKE_SERVE: u64 = 4;
const CARD: NodeId = NodeId(20_060);
const PROFILE: NodeId = NodeId(20_061);
const DETAILS: NodeId = NodeId(20_062);
pub(crate) const COPY: NodeId = NodeId(20_063);
pub(crate) const START: NodeId = NodeId(20_064);
pub(crate) const STOP: NodeId = NodeId(20_065);
const PROFILES: NodeId = NodeId(20_066);
const CHAT: NodeId = NodeId(20_067);
const STATUS: NodeId = NodeId(20_068);
const ACTIONS: NodeId = NodeId(20_069);
const WARNINGS: NodeId = NodeId(20_071);
const DEVICE_ROW: NodeId = NodeId(23_000);
const DEVICE_LABEL: NodeId = NodeId(23_001);
const DEVICE_DEFAULT: NodeId = NodeId(23_002);
pub(crate) const DEVICE_CPU: NodeId = NodeId(23_003);
const STATUS_ROW: NodeId = NodeId(23_004);
pub(crate) const PROFILE_DETAILS: NodeId = NodeId(23_005);
pub(crate) const BACK: NodeId = NodeId(23_006);
const COPY_ENDPOINT: NodeId = NodeId(23_007);
const COPY_JSON: NodeId = NodeId(23_008);
const DETAIL_ROW_BASE: u64 = 23_020;
const OVERRIDES_KEY: &str = "profile.cpu-overrides";
pub(crate) const MODEL_POPUP_ROOT: NodeId = NodeId(24_000);
pub(crate) const MODEL_POPUP: NodeId = NodeId(24_001);
const PROFILE_ROWS: [NodeId; 3] = [NodeId(24_003), NodeId(24_004), NodeId(24_005)];
const PAGE_ACTIONS: NodeId = NodeId(24_006);
const PREVIOUS: NodeId = NodeId(24_007);
const NEXT: NodeId = NodeId(24_008);
const DOWNLOAD: NodeId = NodeId(24_009);

pub(crate) enum Route {
    Profiles,
    Chat,
    RanSelectedProfile,
    SelectProfile(usize),
}

struct RunningModel {
    endpoint: String,
    profile: String,
    device: String,
    /// `load_config.n_ctx` of the profile that is actually running.
    n_ctx: u32,
    warnings: Vec<String>,
}

struct MissingRow {
    index: usize,
    profile: SavedProfile,
    size: u64,
}

enum Status {
    Idle,
    Starting,
    Downloading(u8),
    Running(RunningModel),
    Stopping,
    /// Consent to download applies only to `profile`, the one that asked.
    NeedsDownload {
        profile: PathBuf,
        size: u64,
        message: String,
    },
    Failed(String),
}

enum Update {
    Ready(RunningModel),
    Progress(u64, u64),
    NeedsDownload(u64),
    Finished(Result<(), String>),
}

struct Job {
    profile: PathBuf,
    device: ServeDevice,
    download: bool,
    stop: ShutdownSignal,
    worker: JoinHandle<()>,
    updates: Receiver<Update>,
}

struct Launch {
    profile: PathBuf,
    device: ServeDevice,
    download: bool,
    hardware: Option<HardwareInfo>,
    proxy: Option<EventProxy>,
}

pub(crate) struct ServeView {
    status: Status,
    job: Option<Job>,
    pending: Option<Launch>,
    buttons: [Button; 17],
    stops: Vec<NodeId>,
    focused: Option<NodeId>,
    popup: Popover,
    profile_page: usize,
    details: bool,
    /// Profiles on the current popup page whose model is not on disk, with the
    /// source size to offer.
    missing_rows: Vec<MissingRow>,
    /// The full profile a popup Download action applies to.
    pending_offer: Option<SavedProfile>,
    cpu_overrides: BTreeSet<PathBuf>,
    preferences: Option<FileStorage>,
    preference_error: Option<String>,
}

impl ServeView {
    pub fn new() -> Self {
        #[cfg(not(test))]
        let preferences = attune_fetch::home_dir()
            .ok()
            .map(|home| FileStorage::open(home.join("profile-run-options.kv")));
        #[cfg(test)]
        let preferences: Option<FileStorage> = None;
        Self::with_preferences(preferences)
    }

    fn with_preferences(preferences: Option<FileStorage>) -> Self {
        let cpu_overrides = preferences
            .as_ref()
            .and_then(|storage| serde_json::from_str(&storage.get_text(OVERRIDES_KEY, "[]")).ok())
            .unwrap_or_default();
        Self {
            status: Status::Idle,
            job: None,
            pending: None,
            buttons: [
                START,
                STOP,
                PROFILES,
                CHAT,
                COPY,
                DEVICE_DEFAULT,
                DEVICE_CPU,
                PROFILE_DETAILS,
                BACK,
                COPY_ENDPOINT,
                COPY_JSON,
                PREVIOUS,
                NEXT,
                PROFILE_ROWS[0],
                PROFILE_ROWS[1],
                PROFILE_ROWS[2],
                DOWNLOAD,
            ]
            .map(Button::new),
            stops: Vec::new(),
            focused: None,
            popup: Popover::new(MODEL, MODEL_POPUP, []),
            profile_page: 0,
            details: false,
            missing_rows: Vec::new(),
            pending_offer: None,
            cpu_overrides,
            preferences,
            preference_error: None,
        }
    }

    pub fn endpoint(&self) -> Option<&str> {
        match &self.status {
            Status::Running(model) => Some(&model.endpoint),
            _ => None,
        }
    }

    /// The running profile's context window, for the chat meter.
    pub fn context_window(&self) -> Option<u32> {
        match &self.status {
            Status::Running(model) => Some(model.n_ctx),
            _ => None,
        }
    }

    pub fn focus_stops(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.stops.iter().copied()
    }

    pub fn clear_controls(&mut self) {
        self.stops.clear();
    }

    pub fn details_open(&self) -> bool {
        self.details
    }

    pub fn show_profile_list(&mut self) {
        self.details = false;
    }

    pub fn has_model_job(&self) -> bool {
        self.job.is_some()
    }

    fn profile_device(&self, profile: &SavedProfile) -> ServeDevice {
        if profile.profile.device() == "gpu" && self.cpu_overrides.contains(&profile.path) {
            ServeDevice::Cpu
        } else {
            ServeDevice::Auto
        }
    }

    fn set_profile_device(&mut self, profile: &SavedProfile, cpu: bool) {
        if cpu {
            self.cpu_overrides.insert(profile.path.clone());
        } else {
            self.cpu_overrides.remove(&profile.path);
        }
        if let Some(storage) = &mut self.preferences {
            let result = serde_json::to_string(&self.cpu_overrides)
                .map_err(std::io::Error::from)
                .and_then(|json| {
                    storage.set(OVERRIDES_KEY, StorageValue::Text(json));
                    storage.save_if_dirty().map(|_| ())
                });
            self.preference_error = result
                .err()
                .map(|error| format!("Device preference could not be saved. {error}"));
        }
    }

    pub fn popup_is_open(&self) -> bool {
        self.popup.is_open()
    }

    pub fn open_popup(&mut self, profile_index: Option<usize>) -> (Vec<Effect>, NodeId) {
        let slot = profile_index.map(|index| PROFILE_ROWS[index % PROFILE_ROWS.len()]);
        let profile_index = profile_index.unwrap_or_default();
        self.profile_page = profile_index / PROFILE_ROWS.len();
        let focus = match self.status {
            Status::Starting | Status::Downloading(_) => STOP,
            Status::Stopping if self.pending.is_some() => STOP,
            Status::Stopping => MODEL,
            _ => slot.unwrap_or(MODEL),
        };
        (self.popup.open(), focus)
    }

    pub fn close_popup(&mut self) -> Vec<Effect> {
        self.popup.close(false)
    }

    pub fn owns_focus(&self) -> bool {
        self.focused
            .is_some_and(|id| self.buttons.iter().any(|button| button.id() == id))
    }

    pub fn is_transitioning(&self) -> bool {
        matches!(
            self.status,
            Status::Starting | Status::Downloading(_) | Status::Stopping
        )
    }

    /// Returns true when the selected profile is already serving.
    pub fn choose_model(
        &mut self,
        profile: &SavedProfile,
        hardware: Option<&HardwareInfo>,
        proxy: Option<EventProxy>,
        download: bool,
    ) -> bool {
        if self.is_transitioning() {
            return false;
        }
        let launch = Launch {
            profile: profile.path.clone(),
            device: self.profile_device(profile),
            download,
            hardware: hardware.cloned(),
            proxy,
        };
        if let Some(job) = &self.job {
            if job.profile == launch.profile && job.device == launch.device {
                return true;
            }
            self.pending = Some(launch);
            job.stop.request();
            self.status = Status::Stopping;
        } else {
            self.start(launch);
        }
        false
    }

    /// Start the selected profile; retries with download consent when the last
    /// attempt reported that the model is not on disk.
    fn start_selected(
        &mut self,
        profile: &SavedProfile,
        hardware: Option<&HardwareInfo>,
        proxy: Option<EventProxy>,
    ) {
        let download = self.download_offer(&profile.path).is_some();
        self.choose_model(profile, hardware, proxy, download);
    }

    /// The download size offered for `profile`, if its last start needed one.
    fn download_offer(&self, profile: &Path) -> Option<u64> {
        match &self.status {
            Status::NeedsDownload {
                profile: asked,
                size,
                ..
            } if asked == profile => Some(*size),
            _ => None,
        }
    }

    pub fn sync_focus(&mut self, focus: Option<NodeId>) {
        self.focused = focus;
        for button in &mut self.buttons {
            let _ = button.set_focused(focus == Some(button.id()));
        }
    }

    pub fn poll(&mut self) -> bool {
        let mut changed = false;
        while let Some(job) = &self.job {
            match job.updates.try_recv() {
                Ok(Update::Ready(model)) => {
                    if !job.stop.is_requested() {
                        self.status = Status::Running(model);
                        changed = true;
                    }
                }
                Ok(Update::Progress(done, total)) if job.download => {
                    let percent = download_percent(done, total);
                    if !matches!(self.status, Status::Downloading(current) if current == percent) {
                        // At 100% the file is verified and llama-server is loading it.
                        self.status = if percent == 100 {
                            Status::Starting
                        } else {
                            Status::Downloading(percent)
                        };
                        changed = true;
                    }
                }
                Ok(Update::Progress(..)) => {}
                Ok(Update::NeedsDownload(size)) => {
                    self.finish_needs_download(size);
                    return true;
                }
                Ok(Update::Finished(result)) => {
                    self.finish(result);
                    return true;
                }
                Err(TryRecvError::Disconnected) => {
                    self.finish(Err("The server worker ended unexpectedly.".into()));
                    return true;
                }
                Err(TryRecvError::Empty) => break,
            }
        }
        changed
    }

    fn finish(&mut self, result: Result<(), String>) {
        if let Some(job) = self.job.take() {
            self.status = match (job.stop.is_requested(), result) {
                (false, Err(error)) => Status::Failed(error),
                _ => Status::Idle,
            };
            let _ = job.worker.join();
        }
        if let Some(launch) = self.pending.take() {
            self.start(launch);
        }
    }

    fn finish_needs_download(&mut self, size: u64) {
        if let Some(job) = self.job.take() {
            self.status = Status::NeedsDownload {
                profile: job.profile.clone(),
                size,
                message: needs_download_message(size),
            };
            let _ = job.worker.join();
        }
        if let Some(launch) = self.pending.take() {
            self.start(launch);
        }
    }

    pub fn handle(
        &mut self,
        event: &InputEvent,
        cx: &mut RuntimeCx,
        profile: Option<&SavedProfile>,
        hardware: Option<&HardwareInfo>,
    ) -> (Vec<Effect>, Option<Route>) {
        let mut effects: Vec<_> = self
            .buttons
            .iter_mut()
            .filter(|button| self.stops.contains(&button.id()))
            .flat_map(|button| button.handle_event(event))
            .collect();
        let action = effects.iter().find_map(|effect| match effect {
            Effect::Activated(id) => Some(*id),
            _ => None,
        });
        let route = match action {
            Some(STOP) => {
                if let Some(job) = &self.job {
                    self.pending = None;
                    // shortcut: stop takes effect after the download finishes,
                    // upgrade when attune-fetch supports cancel
                    job.stop.request();
                    self.status = Status::Stopping;
                }
                None
            }
            Some(START) if !self.popup_is_open() && !self.is_transitioning() => {
                profile.map(|profile| {
                    self.start_selected(profile, hardware, cx.event_proxy());
                    effects.push(Effect::SetFocus(STOP));
                    Route::RanSelectedProfile
                })
            }
            Some(DEVICE_DEFAULT | DEVICE_CPU) => {
                if let Some(profile) = profile {
                    self.set_profile_device(profile, action == Some(DEVICE_CPU));
                }
                None
            }
            Some(PROFILE_DETAILS | BACK) => {
                self.details = action == Some(PROFILE_DETAILS);
                effects.push(Effect::SetFocus(if self.details {
                    BACK
                } else {
                    PROFILE_DETAILS
                }));
                None
            }
            Some(PROFILES) => Some(Route::Profiles),
            Some(CHAT) => Some(Route::Chat),
            Some(PREVIOUS) => {
                self.profile_page = self.profile_page.saturating_sub(1);
                None
            }
            Some(NEXT) => {
                self.profile_page += 1;
                None
            }
            Some(COPY) => {
                if let Some(profile) = profile {
                    cx.set_clipboard_text(serve_command(
                        &profile.path,
                        self.profile_device(profile),
                    ));
                }
                None
            }
            Some(COPY_JSON) => {
                if let Some(json) = profile.and_then(|entry| entry.profile.to_json_string().ok()) {
                    cx.set_clipboard_text(json);
                }
                None
            }
            Some(COPY_ENDPOINT) => {
                if let Some(endpoint) = self.endpoint() {
                    cx.set_clipboard_text(endpoint);
                }
                None
            }
            Some(DOWNLOAD) if !self.is_transitioning() => {
                let offer = self.pending_offer.take().or_else(|| {
                    let asked = match &self.status {
                        Status::NeedsDownload { profile, .. } => profile,
                        _ => return None,
                    };
                    profile.filter(|entry| &entry.path == asked).cloned()
                });
                if let Some(entry) = offer
                    && !self.choose_model(&entry, hardware, cx.event_proxy(), true)
                {
                    effects.push(Effect::SetFocus(STOP));
                }
                None
            }
            Some(id) if !self.is_transitioning() => {
                let index = PROFILE_ROWS
                    .iter()
                    .position(|&row| row == id)
                    .map(|slot| self.profile_page * PROFILE_ROWS.len() + slot);
                let missing = index.and_then(|index| {
                    self.missing_rows
                        .iter()
                        .find(|row| row.index == index)
                        .map(|row| (row.profile.clone(), row.size))
                });
                match (index, missing) {
                    (Some(_), Some((entry, size))) => {
                        // Never download silently, and never spawn a worker just
                        // to find out the model is missing: offer it directly.
                        if let Some(job) = self.job.take() {
                            job.stop.request();
                        }
                        self.pending = None;
                        self.status = Status::NeedsDownload {
                            profile: entry.path.clone(),
                            size,
                            message: needs_download_message(size),
                        };
                        self.pending_offer = Some(entry);
                        None
                    }
                    (Some(index), _) => Some(Route::SelectProfile(index)),
                    (None, _) => None,
                }
            }
            _ => None,
        };
        (effects, route)
    }

    fn start(&mut self, launch: Launch) {
        if self.job.is_some() {
            return;
        }
        let stop = ShutdownSignal::new();
        let worker_stop = stop.clone();
        let Launch {
            profile,
            device,
            download,
            hardware,
            proxy,
        } = launch;
        let path = profile.clone();
        let (sender, updates) = mpsc::channel();
        let worker = thread::Builder::new()
            .name("attune-local-server".into())
            .spawn(move || {
                let publish = |update| {
                    let _ = sender.send(update);
                    if let Some(proxy) = &proxy {
                        proxy.wake(WAKE_SERVE);
                    }
                };
                let progress_sender = sender.clone();
                let progress_proxy = proxy.clone();
                let mut last_percent = None;
                let mut progress = move |done: u64, total: u64| {
                    let percent = download_percent(done, total);
                    if last_percent == Some(percent) {
                        return;
                    }
                    last_percent = Some(percent);
                    let _ = progress_sender.send(Update::Progress(done, total));
                    if let Some(proxy) = &progress_proxy {
                        proxy.wake(WAKE_SERVE);
                    }
                };
                let result = match launch_local(
                    path,
                    device,
                    download,
                    hardware.as_ref(),
                    &worker_stop,
                    &mut progress,
                ) {
                    Ok(server) => {
                        if worker_stop.is_requested() {
                            Ok(())
                        } else {
                            publish(Update::Ready(RunningModel {
                                endpoint: server.url(),
                                n_ctx: server.backend.profile.load_config.n_ctx,
                                profile: server.backend.profile.name.clone(),
                                device: server.backend.device_label(),
                                warnings: server.backend.warnings.clone(),
                            }));
                            server.run(&worker_stop)
                        }
                    }
                    Err(error) => Err(error),
                };
                match result {
                    Err(ServeError::DownloadNeeded { size, .. }) => {
                        publish(Update::NeedsDownload(size));
                    }
                    other => publish(Update::Finished(other.map_err(|error| error.to_string()))),
                }
            });
        match worker {
            Ok(worker) => {
                self.job = Some(Job {
                    profile,
                    device,
                    download,
                    stop,
                    worker,
                    updates,
                });
                self.status = if download {
                    Status::Downloading(0)
                } else {
                    Status::Starting
                };
            }
            Err(error) => {
                self.status = Status::Failed(format!("Could not start the server worker. {error}"))
            }
        }
    }

    pub fn build_profile_controls(
        &mut self,
        tree: &mut UnstyledTree,
        parent: NodeId,
        profile: Option<&SavedProfile>,
        t: &GeistTokens,
    ) {
        self.stops.clear();
        tree.add_part(
            Some(parent),
            card_part(CARD, profile_card_layout(6.0, 8.0), t).semantics(SemanticsNode::new(
                CARD,
                Role::Region,
                "Local inference",
            )),
        );
        if let Some(entry) = profile {
            tree.add_part(
                Some(CARD),
                PartSpec::new(DEVICE_ROW)
                    .layout(flex_row(6.0))
                    .semantics(SemanticsNode::new(DEVICE_ROW, Role::Group, "Run device")),
            );
            let mut label = text(DEVICE_LABEL, "Run device".into(), 20.0, t.fg_muted, 12.0);
            label.layout.size.width = taffy::Dimension::length(74.0);
            tree.add_part(Some(DEVICE_ROW), label);
            let cpu = self.profile_device(entry) == ServeDevice::Cpu;
            let enabled = !self.is_transitioning();
            let gpu_profile = entry.profile.device() == "gpu";
            let default = if gpu_profile {
                "Default (GPU)"
            } else {
                "Default (CPU)"
            };
            self.add_device_choice(tree, DEVICE_DEFAULT, default, !cpu, enabled, t);
            if gpu_profile {
                self.add_device_choice(tree, DEVICE_CPU, "CPU", cpu, enabled, t);
            }
        }

        tree.add_part(
            Some(CARD),
            PartSpec::new(ACTIONS)
                .layout(flex_row(6.0))
                .semantics(SemanticsNode::new(ACTIONS, Role::Group, "Model actions")),
        );
        let selected_running = profile.is_some_and(|entry| {
            self.job.as_ref().is_some_and(|job| {
                job.profile == entry.path && job.device == self.profile_device(entry)
            })
        });
        if profile.is_some() && !self.is_transitioning() && !selected_running {
            let path = profile.map(|entry| entry.path.as_path());
            let label = self.start_label(path);
            let width = if path.and_then(|path| self.download_offer(path)).is_some() {
                180.0
            } else {
                104.0
            };
            self.add_button(tree, ACTIONS, START, &label, true, width, t);
        }
        if self.job.is_some() {
            let (label, enabled) = match self.status {
                Status::Starting | Status::Downloading(_) => ("Cancel", true),
                Status::Stopping if self.pending.is_some() => ("Cancel", true),
                Status::Stopping => ("Stopping…", false),
                _ => ("Stop model", true),
            };
            self.add_button(tree, ACTIONS, STOP, label, enabled, 100.0, t);
        }
        if profile.is_some() {
            self.add_button(tree, ACTIONS, PROFILE_DETAILS, "Details", true, 74.0, t);
        }

        tree.add_part(
            Some(CARD),
            PartSpec::new(STATUS_ROW)
                .layout(flex_row(6.0))
                .semantics(SemanticsNode::new(STATUS_ROW, Role::Group, "Model status")),
        );
        let (status, color) = self.status_line(false, t);
        let (status, color) = match (&self.status, &self.preference_error) {
            (Status::Running(model), _) => (format!("{} · {}", model.profile, model.device), color),
            (Status::Idle, Some(error)) => (error.clone(), t.warning),
            _ => (status, color),
        };
        let height = if matches!(self.status, Status::Failed(_)) {
            44.0
        } else {
            22.0
        };
        let mut part = text(STATUS, status.clone(), height, color, 12.0).semantics(
            SemanticsNode::new(STATUS, Role::Status, status).with_live(LiveRegion::Polite),
        );
        part.layout.size.width = taffy::Dimension::length(0.0);
        part.layout.flex_grow = 1.0;
        tree.add_part(Some(STATUS_ROW), part);
        if self.endpoint().is_some() {
            self.add_button(tree, STATUS_ROW, CHAT, "Open Chat", true, 102.0, t);
        }
        self.sync_focus(self.focused);
    }

    fn add_device_choice(
        &mut self,
        tree: &mut UnstyledTree,
        id: NodeId,
        label: &'static str,
        selected: bool,
        enabled: bool,
        t: &GeistTokens,
    ) {
        let width = if id == DEVICE_CPU { 64.0 } else { 120.0 };
        if let Some(mut part) = self.make_button(id, label, enabled, width, t) {
            if let Some(semantics) = &mut part.semantics {
                semantics.pressed = Some(if selected {
                    CheckedState::Checked
                } else {
                    CheckedState::Unchecked
                });
            }
            if selected && enabled {
                part.state = part.state.with_flag(PartStateFlags::PRESSED, true);
            }
            tree.add_part(Some(DEVICE_ROW), part);
        }
    }

    pub fn build_profile_details(
        &mut self,
        tree: &mut UnstyledTree,
        parent: NodeId,
        selected: &SavedProfile,
        t: &GeistTokens,
    ) {
        self.stops.clear();
        tree.add_part(
            Some(parent),
            card_part(CARD, profile_card_layout(4.0, 8.0), t).semantics(SemanticsNode::new(
                CARD,
                Role::Region,
                "Profile details",
            )),
        );
        tree.add_part(
            Some(CARD),
            PartSpec::new(ACTIONS)
                .layout(flex_row(6.0))
                .semantics(SemanticsNode::new(
                    ACTIONS,
                    Role::Group,
                    "Profile details actions",
                )),
        );
        self.add_button(tree, ACTIONS, BACK, "Back", true, 60.0, t);
        self.add_button(tree, ACTIONS, COPY, "Copy CLI command", true, 136.0, t);
        self.add_button(tree, ACTIONS, COPY_JSON, "Copy JSON", true, 98.0, t);

        let profile = &selected.profile;
        tree.add_part(
            Some(CARD),
            text(PROFILE, profile.name.clone(), 24.0, t.fg, 15.0).semantics(
                SemanticsNode::new(PROFILE, Role::Heading, profile.name.clone()).with_level(2),
            ),
        );
        let model = profile
            .model
            .path
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or_default();
        let load = &profile.load_config;
        let compute = &profile.compute_config;
        let device = if self.profile_device(selected) == ServeDevice::Cpu {
            "CPU override".into()
        } else {
            format!("{} profile", profile.device().to_ascii_uppercase())
        };
        let settings = [
            ("Model", format!("{model} · {}", profile.model.quant)),
            (
                "Context",
                format!(
                    "{} tokens · batch {} · micro-batch {}",
                    load.n_ctx, load.n_batch, load.n_ubatch
                ),
            ),
            (
                "Device",
                format!(
                    "{device} · {} · {} GPU layers in profile",
                    profile.engine.variant, load.n_gpu_layers
                ),
            ),
            (
                "Threads",
                format!(
                    "{} decode · {} batch · NUMA {}",
                    compute.n_threads, compute.n_threads_batch, load.numa
                ),
            ),
            (
                "KV cache",
                format!(
                    "K {} · V {} · Flash attention {}",
                    load.cache_type_k,
                    load.cache_type_v,
                    on_off(load.flash_attn)
                ),
            ),
            (
                "Weights",
                format!("mmap {} · mlock {}", on_off(load.mmap), on_off(load.mlock)),
            ),
            (
                "Sampling",
                profile.sampling_defaults.as_ref().map_or_else(
                    || "Server defaults".to_string(),
                    |sampling| {
                        format!(
                            "Temperature {} · top-p {} · top-k {} · repeat {}",
                            sampling.temperature,
                            sampling.top_p,
                            sampling.top_k,
                            sampling.repeat_penalty
                        )
                    },
                ),
            ),
        ];
        for (index, (label, value)) in settings.into_iter().enumerate() {
            let id = NodeId(DETAIL_ROW_BASE + index as u64);
            let line = format!("{label}   {value}");
            tree.add_part(
                Some(CARD),
                text(id, line, 20.0, t.fg_muted, 12.0)
                    .semantics(SemanticsNode::new(id, Role::Label, label).with_text_value(value)),
            );
        }
        if let Status::Running(running) = &self.status {
            let endpoint = running.endpoint.clone();
            let warnings = running.warnings.join("\n");
            tree.add_part(
                Some(CARD),
                PartSpec::new(STATUS_ROW)
                    .layout(flex_row(6.0))
                    .semantics(SemanticsNode::new(
                        STATUS_ROW,
                        Role::Group,
                        "Local endpoint",
                    )),
            );
            let mut address = text(DETAILS, endpoint.clone(), 22.0, t.fg_muted, 12.0)
                .semantics(SemanticsNode::new(DETAILS, Role::Label, endpoint));
            address.layout.size.width = taffy::Dimension::length(0.0);
            address.layout.flex_grow = 1.0;
            tree.add_part(Some(STATUS_ROW), address);
            self.add_button(
                tree,
                STATUS_ROW,
                COPY_ENDPOINT,
                "Copy endpoint",
                true,
                116.0,
                t,
            );
            if !warnings.is_empty() {
                tree.add_part(
                    Some(CARD),
                    text(WARNINGS, warnings.clone(), 40.0, t.warning, 12.0)
                        .semantics(SemanticsNode::new(WARNINGS, Role::Label, warnings)),
                );
            }
        }
        self.sync_focus(self.focused);
    }

    fn start_label(&self, profile: Option<&Path>) -> String {
        match profile.and_then(|path| self.download_offer(path)) {
            Some(size) => format!("Download {} and start", gigabytes(size)),
            None if self.endpoint().is_some() => "Switch model".to_string(),
            _ => "Start model".to_string(),
        }
    }

    fn status_line(&self, reading_profiles: bool, t: &GeistTokens) -> (String, Color) {
        match &self.status {
            Status::Idle if reading_profiles => ("Reading saved profiles…".to_string(), t.fg_muted),
            Status::Idle => ("Model stopped".to_string(), t.fg_muted),
            Status::Starting => ("Loading model…".to_string(), t.fg_muted),
            Status::Downloading(percent) => (format!("Downloading model… {percent}%"), t.fg_muted),
            Status::Running(_) => ("Ready for conversations".to_string(), t.success),
            Status::Stopping if self.pending.is_some() => {
                ("Switching model…".to_string(), t.fg_muted)
            }
            Status::Stopping => ("Stopping model…".to_string(), t.fg_muted),
            Status::NeedsDownload { message, .. } => (message.clone(), t.fg_muted),
            Status::Failed(error) => (error.clone(), t.warning),
        }
    }

    pub fn build_popup(
        &mut self,
        tree: &mut UnstyledTree,
        anchor: Rect,
        viewport: Size,
        profiles: &[SavedProfile],
        reading_profiles: bool,
        t: &GeistTokens,
    ) {
        self.stops.clear();
        self.missing_rows.clear();
        let browsing = !self.is_transitioning();
        let pages = profiles.len().div_ceil(PROFILE_ROWS.len()).max(1);
        self.profile_page = self.profile_page.min(pages - 1);
        let first = self.profile_page * PROFILE_ROWS.len();
        let shown = if browsing {
            &profiles[first..(first + PROFILE_ROWS.len()).min(profiles.len())]
        } else {
            &[]
        };
        let pagination = browsing && pages > 1;
        let (status, color) = self.status_line(reading_profiles, t);
        let status_height = match self.status {
            Status::Failed(_) => 48.0,
            Status::Starting | Status::Downloading(_) | Status::Stopping => 22.0,
            Status::NeedsDownload { .. } => 22.0,
            _ if browsing && profiles.is_empty() => 22.0,
            _ => 0.0,
        };
        let status = if browsing
            && profiles.is_empty()
            && !reading_profiles
            && matches!(self.status, Status::Idle)
        {
            "No saved models".to_owned()
        } else {
            status
        };
        let action = match self.status {
            Status::Starting | Status::Downloading(_) => Some((STOP, "Cancel".to_string(), 82.0)),
            Status::Stopping if self.pending.is_some() => Some((STOP, "Cancel".to_string(), 82.0)),
            Status::Running(_) => Some((STOP, "Stop model".to_string(), 106.0)),
            Status::NeedsDownload { size, .. } if browsing => Some((
                DOWNLOAD,
                format!("Download {} and start", gigabytes(size)),
                172.0,
            )),
            _ if browsing && profiles.is_empty() && !reading_profiles => {
                Some((PROFILES, "Choose profile".to_string(), 116.0))
            }
            _ => None,
        };

        let row_count = shown.len()
            + usize::from(pagination)
            + usize::from(status_height > 0.0)
            + usize::from(action.is_some());
        let height = 16.0
            + 44.0 * shown.len() as f64
            + f64::from(status_height)
            + f64::from(t.ctrl_height)
                * (usize::from(pagination) + usize::from(action.is_some())) as f64
            + f64::from(t.gap) * row_count.saturating_sub(1) as f64;
        let rect = compute_popup_position(
            anchor,
            Size {
                width: 348.0_f64.min((viewport.width - 24.0).max(1.0)),
                height,
            },
            viewport,
            PopupOptions::default()
                .with_side(PopupSide::Top)
                .with_offset(8.0),
        )
        .rect;
        let mut layout = flex_col(t.gap);
        layout.position = taffy::Position::Absolute;
        layout.inset.top = taffy::LengthPercentageAuto::length(rect.y as f32);
        layout.inset.left = taffy::LengthPercentageAuto::length(rect.x as f32);
        layout.size.width = taffy::Dimension::length(rect.width as f32);
        layout.size.height = taffy::Dimension::length(rect.height as f32);
        layout.padding = taffy::Rect::length(8.0);
        tree.begin_frame(taffy::Style::default(), self.focused);
        tree.add_part(
            None,
            PartSpec::new(MODEL_POPUP)
                .layout(layout)
                .style(t.overlay_style())
                .interactive(true)
                .cursor(CursorIcon::Default)
                .semantics(
                    SemanticsNode::new(MODEL_POPUP, Role::Dialog, "Local models").with_modal(false),
                ),
        );

        for (slot, (entry, id)) in shown.iter().zip(PROFILE_ROWS).enumerate() {
            let active = self.endpoint().is_some()
                && self.job.as_ref().is_some_and(|job| {
                    job.profile == entry.path && job.device == self.profile_device(entry)
                });
            self.add_model_button(tree, id, first + slot, entry, active, t);
        }
        if pagination {
            tree.add_part(
                Some(MODEL_POPUP),
                PartSpec::new(PAGE_ACTIONS)
                    .layout(flex_row(t.gap))
                    .semantics(SemanticsNode::new(PAGE_ACTIONS, Role::Group, "Model pages")),
            );
            self.add_button(
                tree,
                PAGE_ACTIONS,
                PREVIOUS,
                "Previous",
                self.profile_page > 0,
                82.0,
                t,
            );
            self.add_button(
                tree,
                PAGE_ACTIONS,
                NEXT,
                "Next",
                self.profile_page + 1 < pages,
                72.0,
                t,
            );
        }
        if status_height > 0.0 {
            tree.add_part(
                Some(MODEL_POPUP),
                text(STATUS, status.clone(), status_height, color, 12.0).semantics(
                    SemanticsNode::new(STATUS, Role::Status, status).with_live(LiveRegion::Polite),
                ),
            );
        }
        if let Some((id, label, width)) = action {
            self.add_button(tree, MODEL_POPUP, id, &label, true, width, t);
        }
        self.sync_focus(self.focused);
        tree.compute_layout(viewport);
    }

    fn add_model_button(
        &mut self,
        tree: &mut UnstyledTree,
        id: NodeId,
        index: usize,
        entry: &SavedProfile,
        active: bool,
        t: &GeistTokens,
    ) {
        let Some(button) = self.buttons.iter().find(|button| button.id() == id) else {
            return;
        };
        self.stops.push(id);
        let missing = attune_serve::missing_model_size(&entry.profile, Path::new(""));
        if let Some(size) = missing {
            self.missing_rows.push(MissingRow {
                index,
                profile: entry.clone(),
                size,
            });
        }
        let file = entry
            .profile
            .model
            .path
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or_default();
        let file = file.strip_suffix(".gguf").unwrap_or(file);
        let name = if file.is_empty() {
            entry.profile.name.as_str()
        } else {
            file
        }
        .to_owned();
        let device = if self.profile_device(entry) == ServeDevice::Cpu {
            "CPU".into()
        } else {
            entry.profile.device().to_ascii_uppercase()
        };
        let mut subtitle = if name.eq_ignore_ascii_case(&entry.profile.name) {
            device
        } else {
            format!("{} · {device}", entry.profile.name)
        };
        if let Some(size) = missing {
            subtitle.push_str(&format!(" · not downloaded ({})", gigabytes(size)));
        }
        let label = format!("{name}, {subtitle}");
        let mut layout = t.control_layout(0.0);
        layout.size.width = taffy::Dimension::percent(1.0);
        layout.size.height = taffy::Dimension::length(44.0);
        let title = TextStyle::new(13.0, GeistTokens::rgb(t.fg))
            .weight(600)
            .overflow(TextOverflow::Ellipsis);
        let secondary =
            TextStyle::new(11.0, GeistTokens::rgb(t.fg_muted)).overflow(TextOverflow::Ellipsis);
        let base = BoxStyle::new().radius(6.0).bg(if active {
            t.surface_elevated
        } else {
            t.surface
        });
        let style = Style::new()
            .base(base)
            .when(PartStateFlags::HOVER, BoxStyle::new().bg(t.surface_hover))
            .when(
                PartStateFlags::PRESSED,
                BoxStyle::new().bg(t.surface_active),
            )
            .when(
                PartStateFlags::FOCUS_VISIBLE,
                BoxStyle::new().focus_ring(1.0, 1.0, t.ring),
            );
        tree.add_part(
            Some(MODEL_POPUP),
            button_part(button, "", layout, t)
                .style(style)
                .semantics(
                    button
                        .semantics_node(label, Rect::default())
                        .with_pressed(if active {
                            CheckedState::Checked
                        } else {
                            CheckedState::Unchecked
                        }),
                )
                .render_slot(move |cx, rect, _| {
                    let top = Rect {
                        x: rect.x + 8.0,
                        y: rect.y + 5.0,
                        width: (rect.width - 38.0).max(0.0),
                        height: 20.0,
                    };
                    cx.draw_text_left(top, &name, title);
                    cx.draw_text_left(
                        Rect {
                            y: top.y + 20.0,
                            height: 16.0,
                            ..top
                        },
                        &subtitle,
                        secondary,
                    );
                    if active {
                        cx.draw_text_centered(
                            Rect {
                                x: rect.x + rect.width - 28.0,
                                width: 22.0,
                                ..rect
                            },
                            "✓",
                            secondary,
                        );
                    }
                }),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn add_button(
        &mut self,
        tree: &mut UnstyledTree,
        parent: NodeId,
        id: NodeId,
        label: &str,
        enabled: bool,
        width: f32,
        t: &GeistTokens,
    ) {
        if let Some(part) = self.make_button(id, label, enabled, width, t) {
            tree.add_part(Some(parent), part);
        }
    }

    fn make_button(
        &mut self,
        id: NodeId,
        label: &str,
        enabled: bool,
        width: f32,
        t: &GeistTokens,
    ) -> Option<PartSpec> {
        let button = self.buttons.iter_mut().find(|button| button.id() == id)?;
        let _ = button.set_disabled(!enabled);
        if enabled {
            self.stops.push(id);
        }
        Some(button_part(button, label.to_owned(), t.control_layout(width), t).interactive(enabled))
    }
}

impl Drop for ServeView {
    fn drop(&mut self) {
        if let Some(job) = self.job.take() {
            job.stop.request();
            let _ = job.worker.join();
        }
    }
}

fn text(id: NodeId, value: String, height: f32, color: Color, font_size: f32) -> PartSpec {
    let style = TextStyle::new(font_size, GeistTokens::rgb(color)).overflow(TextOverflow::Ellipsis);
    PartSpec::new(id)
        .layout(taffy::Style {
            size: taffy::Size {
                width: taffy::Dimension::percent(1.0),
                height: taffy::Dimension::length(height),
            },
            ..Default::default()
        })
        .render_slot(move |cx, rect, _| cx.draw_text_left(rect, &value, style))
}

fn profile_card_layout(gap: f32, padding: f32) -> taffy::Style {
    let mut layout = flex_col(gap);
    layout.size.width = taffy::Dimension::percent(1.0);
    layout.padding = taffy::Rect::length(padding);
    layout
}

fn on_off(enabled: bool) -> &'static str {
    if enabled {
        "on"
    } else {
        "off"
    }
}

fn gigabytes(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / 1e9)
}

fn needs_download_message(size: u64) -> String {
    format!(
        "This profile's model is not downloaded yet ({}).",
        gigabytes(size)
    )
}

fn download_percent(done: u64, total: u64) -> u8 {
    if total == 0 {
        return 0;
    }
    u8::try_from(
        done.min(total)
            .saturating_mul(100)
            .checked_div(total)
            .unwrap_or(100),
    )
    .unwrap_or(100)
}

fn serve_command(path: &Path, device: ServeDevice) -> String {
    let path = path.to_string_lossy();
    let quoted = if cfg!(windows) {
        path.replace('\'', "''")
    } else {
        path.replace('\'', "'\\''")
    };
    let device = if device == ServeDevice::Cpu {
        " --device cpu"
    } else {
        ""
    };
    format!("attune serve --profile '{quoted}'{device}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_override_is_remembered_for_only_the_selected_profile() {
        let path =
            std::env::temp_dir().join(format!("attune-ui-run-device-{}.kv", std::process::id()));
        let mut profile = attune_profile::Profile::default();
        profile.load_config.n_gpu_layers = 2;
        let first = SavedProfile {
            path: "tuned=profile.json".into(),
            profile: profile.clone(),
        };
        let second = SavedProfile {
            path: "other.json".into(),
            profile,
        };

        let mut view = ServeView::with_preferences(Some(FileStorage::open(&path)));
        view.set_profile_device(&first, true);
        assert_eq!(view.preference_error, None);

        let mut reopened = ServeView::with_preferences(Some(FileStorage::open(&path)));
        assert_eq!(reopened.profile_device(&first), ServeDevice::Cpu);
        assert_eq!(reopened.profile_device(&second), ServeDevice::Auto);
        reopened.set_profile_device(&first, false);
        let defaulted = ServeView::with_preferences(Some(FileStorage::open(&path)));
        assert_eq!(defaulted.profile_device(&first), ServeDevice::Auto);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn a_missing_model_offers_a_download_button_that_retries_with_consent() {
        let profile = SavedProfile {
            path: std::env::temp_dir().join("attune-gui-no-such-profile.json"),
            profile: attune_profile::Profile::default(),
        };
        let other = SavedProfile {
            path: std::env::temp_dir().join("attune-gui-other-profile.json"),
            profile: attune_profile::Profile::default(),
        };
        let mut view = ServeView::with_preferences(None);
        let (sender, updates) = mpsc::channel();
        sender.send(Update::NeedsDownload(2_500_000_000)).unwrap();
        view.job = Some(Job {
            profile: profile.path.clone(),
            device: ServeDevice::Auto,
            download: false,
            stop: ShutdownSignal::new(),
            worker: thread::spawn(|| {}),
            updates,
        });
        assert!(view.poll());
        assert!(matches!(
            view.status,
            Status::NeedsDownload {
                size: 2_500_000_000,
                ..
            }
        ));
        assert_eq!(
            view.start_label(Some(&profile.path)),
            "Download 2.5 GB and start"
        );
        // Consent never carries over to a different profile.
        assert_eq!(view.start_label(Some(&other.path)), "Start model");
        assert_eq!(view.download_offer(&other.path), None);

        view.start_selected(&profile, None, None);
        assert!(view.job.as_ref().expect("download job").download);
    }

    #[test]
    fn download_progress_only_wakes_the_view_on_whole_percent_changes() {
        let mut view = ServeView::with_preferences(None);
        let (sender, updates) = mpsc::channel();
        view.job = Some(Job {
            profile: PathBuf::new(),
            device: ServeDevice::Auto,
            download: true,
            stop: ShutdownSignal::new(),
            worker: thread::spawn(|| {}),
            updates,
        });
        sender.send(Update::Progress(3_700, 10_000)).unwrap();
        assert!(view.poll());
        assert!(matches!(view.status, Status::Downloading(37)));
        sender.send(Update::Progress(3_750, 10_000)).unwrap();
        assert!(!view.poll());
        assert!(matches!(view.status, Status::Downloading(37)));
    }
}
