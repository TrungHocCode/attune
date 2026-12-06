use std::borrow::Cow;
use std::sync::LazyLock;

use uicraft::behaviors::{
    compute_popup_position, DragBehavior, PopupAlign, PopupOptions, PopupSide,
};
use uicraft::prelude::*;

use crate::conversation_sessions::Sessions;
use crate::markdown::{self, Block, Span};
use crate::ui::tokens::GeistTokens;

const PANEL: NodeId = NodeId(800);
const TITLE: NodeId = NodeId(801);
const TRANSCRIPT: NodeId = NodeId(802);
const COMPOSER: NodeId = NodeId(803);
pub(crate) const EDITOR: NodeId = NodeId(804);
const TOOLS: NodeId = NodeId(805);
pub(crate) const SEND: NodeId = NodeId(806);
pub(crate) const MODEL: NodeId = NodeId(807);
const STATUS: NodeId = NodeId(808);
const SCROLLBAR: NodeId = NodeId(809);
const LATEST: NodeId = NodeId(810);
const STORAGE_STATUS: NodeId = NodeId(811);
const RECENTS: NodeId = NodeId(812);
const RECENTS_HEADING: NodeId = NodeId(813);
pub(crate) const NEW_CHAT: NodeId = NodeId(814);
const PAGE: NodeId = NodeId(815);
const NEWER: NodeId = NodeId(816);
const OLDER: NodeId = NodeId(817);
pub(crate) const EMPTY: NodeId = NodeId(818);
const HEADER: NodeId = NodeId(819);
const CONNECTION: NodeId = NodeId(820);
pub(crate) const METER: NodeId = NodeId(821);
pub(crate) const SUMMARY_NOTE: NodeId = NodeId(822);
pub(crate) const SUMMARY_TEXT: NodeId = NodeId(823);
pub(crate) const BANNER: NodeId = NodeId(824);
pub(crate) const BANNER_TEXT: NodeId = NodeId(825);
const BANNER_HINT: NodeId = NodeId(826);
const BANNER_ACTIONS: NodeId = NodeId(827);
pub(crate) const BANNER_NEW: NodeId = NodeId(828);
pub(crate) const BANNER_FORGET: NodeId = NodeId(829);
pub(crate) const BANNER_SUMMARIZE: NodeId = NodeId(830);
pub(crate) const CHAT_MENU: NodeId = NodeId(900);
pub(crate) const MENU_DELETE: NodeId = NodeId(901);
/// Root of the separate overlay tree that paints the chat menu and delete dialog
/// above the conversation transcript.
pub(crate) const CHAT_OVERLAY_ROOT: NodeId = NodeId(918);
const CHAT_DIALOG_ROOT: NodeId = NodeId(910);
const DIALOG_BACKDROP: NodeId = NodeId(911);
pub(crate) const DELETE_DIALOG: NodeId = NodeId(912);
pub(crate) const DELETE_DIALOG_TITLE: NodeId = NodeId(913);
const DELETE_DIALOG_BODY: NodeId = NodeId(914);
pub(crate) const DIALOG_CANCEL: NodeId = NodeId(915);
pub(crate) const DIALOG_DELETE: NodeId = NodeId(916);
const DIALOG_ACTIONS: NodeId = NodeId(917);
const BLINK: TimerId = TimerId(804);
const RECENT_ROW_BASE: u64 = 1 << 48;
const DELETE_BASE: u64 = 1 << 49;
const RECENT_BASE: u64 = 1 << 50;
const MESSAGE_BASE: u64 = 1 << 51;
const DIVIDER_BASE: u64 = 1 << 52;
const EMPTY_LABEL: &str = "Start a conversation";
const PLACEHOLDER: &str = "Message your local model";
const DIVIDER_LABEL: &str = "Earlier messages are outside the model's memory";
const MESSAGE_GAP: f64 = 22.0;
const DIVIDER_HEIGHT: f64 = 34.0;
const MESSAGE_PADDING: f64 = 14.0;
const LABEL_HEIGHT: f64 = 20.0;
const CONTROL_PADDING: f32 = 8.0;
const CONTROL_ICON_SIZE: f32 = 16.0;

// Markdown block geometry (logical px).
const BLOCK_GAP: f64 = 8.0;
const LIST_INDENT: f64 = 18.0;
const LIST_MARKER: f64 = 20.0;
const QUOTE_INDENT: f64 = 14.0;
const QUOTE_PAD: f64 = 8.0;
const CODE_PAD: f64 = 8.0;
const TABLE_CELL_PAD_X: f64 = 6.0;
const TABLE_CELL_PAD_Y: f64 = 4.0;
const RULE_HEIGHT: f64 = 9.0;

static PLUS: LazyLock<Option<SvgIcon>> = LazyLock::new(|| {
    SvgIcon::parse(
    r#"<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 5v14M5 12h14"/></svg>"#,
).ok()
});
static CHAT: LazyLock<Option<SvgIcon>> =
    LazyLock::new(|| SvgIcon::parse(crate::ICON_CONVERSATIONS).ok());
static SERVER: LazyLock<Option<SvgIcon>> =
    LazyLock::new(|| SvgIcon::parse(crate::ICON_LOCAL_MODEL).ok());

pub(crate) enum Route {
    Conversation,
    LocalModel,
}

pub(crate) struct ConversationsView {
    pub sessions: Sessions,
    platform: PlatformProfile,
    editor: TextInput,
    editor_scene: Scene,
    editor_shape: ShapedLayout,
    editor_content: Rect,
    ime_rect: Rect,
    focused: Option<NodeId>,
    scale: f32,
    send: Button,
    model: Button,
    model_label_width: Option<(String, f32, f32)>,
    latest: Button,
    new: Button,
    newer: Button,
    older: Button,
    summary_note: Button,
    summary_expanded: bool,
    banner_new: Button,
    banner_forget: Button,
    banner_summarize: Button,
    recent: Vec<RecentRow>,
    menu: Option<usize>,
    dialog: Option<DeleteDialog>,
    menu_delete: Button,
    dialog_cancel: Button,
    dialog_delete: Button,
    recent_page: usize,
    scroll: ScrollModel,
    drag: DragBehavior,
    following: bool,
    transcript: Rect,
    messages: Vec<MessageLayout>,
    measure_width: f64,
    measure_scale: f32,
}

struct MessageLayout {
    bytes: usize,
    tidied: bool,
    height: f64,
    text_width: f64,
    top: f64,
    blocks: Vec<LaidOutBlock>,
}

struct LaidOutBlock {
    block: Block,
    y: f64,
    height: f64,
    table: Option<TableGeometry>,
}

struct TableGeometry {
    column_width: f64,
    header_height: f64,
    row_heights: Vec<f64>,
}

struct RecentRow {
    session: usize,
    button: Button,
    more: Button,
}

#[derive(Clone)]
struct DeleteDialog {
    session: usize,
    title: String,
}

impl ConversationsView {
    pub fn new(platform: PlatformProfile) -> Self {
        let sessions = Sessions::local();
        Self {
            editor: new_editor(platform, sessions.current().draft.clone()),
            sessions,
            platform,
            editor_scene: Scene::new(),
            editor_shape: ShapedLayout::default(),
            editor_content: Rect::default(),
            ime_rect: Rect::default(),
            focused: None,
            scale: 1.0,
            send: Button::new(SEND),
            model: Button::new(MODEL),
            model_label_width: None,
            latest: Button::new(LATEST),
            new: Button::new(NEW_CHAT),
            newer: Button::new(NEWER),
            older: Button::new(OLDER),
            summary_note: Button::new(SUMMARY_NOTE),
            summary_expanded: false,
            banner_new: Button::new(BANNER_NEW),
            banner_forget: Button::new(BANNER_FORGET),
            banner_summarize: Button::new(BANNER_SUMMARIZE),
            recent: Vec::new(),
            menu: None,
            dialog: None,
            menu_delete: Button::new(MENU_DELETE),
            dialog_cancel: Button::new(DIALOG_CANCEL),
            dialog_delete: Button::new(DIALOG_DELETE),
            recent_page: 0,
            scroll: ScrollModel::new(TRANSCRIPT, Size::default(), Size::default()),
            drag: DragBehavior::new(),
            following: true,
            transcript: Rect::default(),
            messages: Vec::new(),
            measure_width: 0.0,
            measure_scale: 0.0,
        }
    }

    pub fn is_editing(&self) -> bool {
        self.editor.is_focused()
    }

    pub fn owns_panel_focus(&self) -> bool {
        self.focused.is_some_and(|id| {
            [
                EDITOR,
                SEND,
                MODEL,
                LATEST,
                TRANSCRIPT,
                SCROLLBAR,
                SUMMARY_NOTE,
                BANNER_NEW,
                BANNER_FORGET,
                BANNER_SUMMARIZE,
            ]
            .contains(&id)
        })
    }

    pub fn hidden_focus(&self, id: NodeId, tree: &UnstyledTree, collapsed: bool) -> Option<NodeId> {
        if (matches!(id, BANNER_NEW | BANNER_FORGET | BANNER_SUMMARIZE)
            && !self.sessions.needs_context_banner())
            || (id == SUMMARY_NOTE && self.sessions.current().summary.trim().is_empty())
        {
            Some(EDITOR)
        } else if (id.0 >= DELETE_BASE || matches!(id, NEWER | OLDER))
            && !self.sidebar_focus_stops(collapsed).any(|stop| stop == id)
        {
            Some(NEW_CHAT)
        } else if id == SCROLLBAR && self.thumb_rect().is_none()
            || id == LATEST && tree.bounds_of(LATEST).is_none()
        {
            Some(TRANSCRIPT)
        } else if id == SEND && self.send.is_disabled() {
            Some(MODEL)
        } else {
            None
        }
    }

    pub fn probe(&mut self, cx: &RuntimeCx) {
        self.sessions.probe(cx.event_proxy());
    }

    pub fn sidebar_focus_stops(&self, collapsed: bool) -> impl Iterator<Item = NodeId> + '_ {
        let has_pages = !collapsed
            && self.recent.len()
                < self
                    .sessions
                    .entries
                    .iter()
                    .filter(|entry| entry.has_content())
                    .count();
        [NEW_CHAT]
            .into_iter()
            .chain(
                self.recent
                    .iter()
                    .flat_map(|row| [row.button.id(), row.more.id()])
                    .filter(move |_| !collapsed),
            )
            .chain(
                [&self.newer, &self.older]
                    .into_iter()
                    .filter(move |button| has_pages && !button.is_disabled())
                    .map(Button::id),
            )
    }

    pub fn panel_focus_stops(&self, tree: &UnstyledTree) -> impl Iterator<Item = NodeId> {
        let banner = self.sessions.needs_context_banner();
        let summary = !self.sessions.current().summary.trim().is_empty();
        [
            (TRANSCRIPT, !self.messages.is_empty()),
            (SCROLLBAR, self.thumb_rect().is_some()),
            (LATEST, tree.bounds_of(LATEST).is_some()),
            (SUMMARY_NOTE, summary),
            (BANNER_NEW, banner),
            (BANNER_FORGET, banner),
            (
                BANNER_SUMMARIZE,
                banner && !self.banner_summarize.is_disabled(),
            ),
            (EDITOR, true),
            (MODEL, true),
            (SEND, !self.send.is_disabled()),
        ]
        .into_iter()
        .filter_map(|(id, enabled)| enabled.then_some(id))
    }

    pub fn sync_focus(&mut self, target: Option<NodeId>) -> Vec<Effect> {
        self.focused = target;
        for button in [
            &mut self.send,
            &mut self.model,
            &mut self.latest,
            &mut self.new,
            &mut self.newer,
            &mut self.older,
            &mut self.summary_note,
            &mut self.banner_new,
            &mut self.banner_forget,
            &mut self.banner_summarize,
            &mut self.menu_delete,
            &mut self.dialog_cancel,
            &mut self.dialog_delete,
        ]
        .into_iter()
        .chain(
            self.recent
                .iter_mut()
                .flat_map(|row| [&mut row.button, &mut row.more]),
        ) {
            let _ = button.set_focused(target == Some(button.id()));
        }
        let mut effects = if target != Some(EDITOR) {
            self.editor.pointer_up()
        } else {
            Vec::new()
        };
        effects.extend(self.editor.set_focused(target == Some(EDITOR)));
        effects.retain(|effect| !matches!(effect, Effect::SetFocus(_) | Effect::ClearFocus));
        effects
    }

    pub fn leave(&mut self) -> Vec<Effect> {
        self.sessions.save();
        self.menu = None;
        self.dialog = None;
        self.drag.cancel()
    }

    pub fn menu_is_open(&self) -> bool {
        self.menu.is_some()
    }

    pub fn dialog_is_open(&self) -> bool {
        self.dialog.is_some()
    }

    pub fn overlay_open(&self) -> bool {
        self.menu.is_some() || self.dialog.is_some()
    }

    pub fn handle_menu_event(
        &mut self,
        event: &InputEvent,
    ) -> (Vec<Effect>, Option<Option<NodeId>>, bool) {
        let Some(session) = self.menu else {
            return (Vec::new(), None, false);
        };
        let trigger = delete_id(session);
        match event {
            InputEvent::KeyDown {
                key: Key::Escape, ..
            }
            | InputEvent::KeyDown { key: Key::Tab, .. } => {
                self.menu = None;
                (vec![Effect::RequestRedraw], Some(Some(trigger)), true)
            }
            InputEvent::PointerDown {
                button: PointerButton::Primary,
                target,
                ..
            } => {
                if matches!(*target, Some(MENU_DELETE | CHAT_MENU)) {
                    let mut effects = self.menu_delete.handle_event(event);
                    effects.push(Effect::RequestRedraw);
                    (effects, None, true)
                } else {
                    self.menu = None;
                    (vec![Effect::RequestRedraw], Some(Some(trigger)), true)
                }
            }
            InputEvent::PointerUp {
                button: PointerButton::Primary,
                target,
                ..
            } => {
                let mut effects = self.menu_delete.handle_event(event);
                if *target == Some(MENU_DELETE) {
                    let title = self.chat_title(session);
                    self.menu = None;
                    self.dialog = Some(DeleteDialog { session, title });
                    effects.push(Effect::SetFocus(DIALOG_CANCEL));
                    return (effects, Some(Some(DIALOG_CANCEL)), true);
                }
                effects.push(Effect::RequestRedraw);
                (effects, None, true)
            }
            InputEvent::KeyDown {
                key: Key::Enter | Key::Space,
                ..
            }
            | InputEvent::KeyUp {
                key: Key::Enter | Key::Space,
                ..
            } => {
                let mut effects = self.menu_delete.handle_event(event);
                if effects
                    .iter()
                    .any(|effect| matches!(effect, Effect::Activated(MENU_DELETE)))
                {
                    let title = self.chat_title(session);
                    self.menu = None;
                    self.dialog = Some(DeleteDialog { session, title });
                    effects.push(Effect::SetFocus(DIALOG_CANCEL));
                    return (effects, Some(Some(DIALOG_CANCEL)), true);
                }
                effects.push(Effect::RequestRedraw);
                (effects, None, true)
            }
            InputEvent::SemanticAction {
                target: MENU_DELETE,
                action: SemanticAction::Click,
            } => {
                let title = self.chat_title(session);
                self.menu = None;
                self.dialog = Some(DeleteDialog { session, title });
                (
                    vec![Effect::SetFocus(DIALOG_CANCEL), Effect::RequestRedraw],
                    Some(Some(DIALOG_CANCEL)),
                    true,
                )
            }
            InputEvent::WindowFocused(false) => {
                self.menu = None;
                (vec![Effect::RequestRedraw], Some(Some(trigger)), true)
            }
            _ => (Vec::new(), None, false),
        }
    }

    pub fn handle_dialog_event(
        &mut self,
        event: &InputEvent,
    ) -> (Vec<Effect>, Option<Option<NodeId>>, bool) {
        let Some(dialog) = self.dialog.clone() else {
            return (Vec::new(), None, false);
        };
        match event {
            InputEvent::KeyDown {
                key: Key::Escape, ..
            } => (self.cancel_dialog(&dialog), None, true),
            InputEvent::KeyDown { key: Key::Tab, .. } => {
                let next = if self.focused == Some(DIALOG_CANCEL) {
                    DIALOG_DELETE
                } else {
                    DIALOG_CANCEL
                };
                (
                    vec![Effect::SetFocus(next), Effect::RequestRedraw],
                    Some(Some(next)),
                    true,
                )
            }
            InputEvent::PointerDown {
                button: PointerButton::Primary,
                target,
                ..
            } => {
                let inside = matches!(
                    *target,
                    Some(
                        DIALOG_CANCEL
                            | DIALOG_DELETE
                            | DELETE_DIALOG
                            | DELETE_DIALOG_TITLE
                            | DELETE_DIALOG_BODY
                    )
                );
                if !inside {
                    return (self.cancel_dialog(&dialog), None, true);
                }
                let mut effects = self.dialog_cancel.handle_event(event);
                effects.extend(self.dialog_delete.handle_event(event));
                effects.push(Effect::RequestRedraw);
                (effects, None, true)
            }
            InputEvent::PointerUp {
                button: PointerButton::Primary,
                target,
                ..
            } => {
                let mut effects = self.dialog_cancel.handle_event(event);
                effects.extend(self.dialog_delete.handle_event(event));
                if *target == Some(DIALOG_CANCEL)
                    || effects
                        .iter()
                        .any(|effect| matches!(effect, Effect::Activated(DIALOG_CANCEL)))
                {
                    return (self.cancel_dialog(&dialog), None, true);
                }
                if *target == Some(DIALOG_DELETE)
                    || effects
                        .iter()
                        .any(|effect| matches!(effect, Effect::Activated(DIALOG_DELETE)))
                {
                    return (self.delete_dialog(dialog.session), None, true);
                }
                effects.push(Effect::RequestRedraw);
                (effects, None, true)
            }
            InputEvent::KeyDown {
                key: Key::Enter | Key::Space,
                ..
            }
            | InputEvent::KeyUp {
                key: Key::Enter | Key::Space,
                ..
            } => {
                let mut effects = self.dialog_cancel.handle_event(event);
                effects.extend(self.dialog_delete.handle_event(event));
                if effects
                    .iter()
                    .any(|effect| matches!(effect, Effect::Activated(DIALOG_DELETE)))
                    || (self.focused == Some(DIALOG_DELETE)
                        && effects
                            .iter()
                            .any(|effect| matches!(effect, Effect::Activated(_))))
                {
                    return (self.delete_dialog(dialog.session), None, true);
                }
                if effects
                    .iter()
                    .any(|effect| matches!(effect, Effect::Activated(DIALOG_CANCEL)))
                {
                    return (self.cancel_dialog(&dialog), None, true);
                }
                effects.push(Effect::RequestRedraw);
                (effects, None, true)
            }
            InputEvent::SemanticAction {
                target: DIALOG_CANCEL,
                action: SemanticAction::Click,
            } => (self.cancel_dialog(&dialog), None, true),
            InputEvent::SemanticAction {
                target: DIALOG_DELETE,
                action: SemanticAction::Click,
            } => (self.delete_dialog(dialog.session), None, true),
            _ => {
                let mut effects = self.dialog_cancel.handle_event(event);
                effects.extend(self.dialog_delete.handle_event(event));
                (effects, None, true)
            }
        }
    }

    fn chat_title(&self, session: usize) -> String {
        self.sessions
            .entries
            .get(session)
            .map(|entry| {
                if entry.messages.is_empty() {
                    "Draft".into()
                } else {
                    entry.title()
                }
            })
            .unwrap_or_else(|| "this chat".into())
    }

    fn dialog_return_focus(&self, session: usize) -> NodeId {
        if self
            .sessions
            .entries
            .get(session)
            .is_some_and(|entry| entry.has_content())
        {
            delete_id(session)
        } else {
            NEW_CHAT
        }
    }

    fn cancel_dialog(&mut self, dialog: &DeleteDialog) -> Vec<Effect> {
        self.dialog = None;
        let focus = self.dialog_return_focus(dialog.session);
        vec![Effect::SetFocus(focus), Effect::RequestRedraw]
    }

    fn delete_dialog(&mut self, session: usize) -> Vec<Effect> {
        self.dialog = None;
        let old = self.sessions.active;
        self.sessions.delete(session);
        let mut effects = Vec::new();
        if self.sessions.active != old {
            effects.extend(self.restore_draft());
        }
        effects.push(Effect::SetFocus(EDITOR));
        effects.push(Effect::RequestRedraw);
        effects
    }

    pub fn menu_anchor(&self, tree: &UnstyledTree) -> Option<Rect> {
        self.menu
            .and_then(|session| tree.bounds_of(delete_id(session)))
    }

    pub fn build_overlay(
        &mut self,
        tree: &mut UnstyledTree,
        main_tree: &UnstyledTree,
        menu_anchor: Option<Rect>,
        viewport: Size,
        t: &GeistTokens,
    ) {
        if let Some(session) = self.menu {
            let Some(anchor) = menu_anchor.or_else(|| main_tree.bounds_of(delete_id(session)))
            else {
                return;
            };
            build_chat_menu(tree, &self.menu_delete, anchor, viewport, t);
        } else if let Some(dialog) = &self.dialog {
            build_delete_dialog(
                tree,
                &self.dialog_cancel,
                &self.dialog_delete,
                &dialog.title,
                viewport,
                t,
            );
        }
    }

    pub fn handle(
        &mut self,
        event: &InputEvent,
        cx: &mut RuntimeCx,
        visible: bool,
        collapsed: bool,
    ) -> (Vec<Effect>, Option<Route>) {
        let mut effects = self.new.handle_event(event);
        if !collapsed {
            for row in &mut self.recent {
                effects.extend(row.button.handle_event(event));
                effects.extend(row.more.handle_event(event));
            }
            effects.extend(self.newer.handle_event(event));
            effects.extend(self.older.handle_event(event));
        }
        if matches!(
            event,
            InputEvent::KeyDown {
                key: Key::Escape,
                ..
            }
        ) {
            self.menu = None;
        }

        let mut submit = false;
        if visible {
            effects.extend(self.handle_transcript(event));
            let (edit, enter) = self.handle_editor(event, cx.now());
            submit = enter;
            if let Some(text) = edit.iter().find_map(|effect| match effect {
                Effect::TextChanged { text, .. } => Some(text),
                _ => None,
            }) {
                self.sessions.editing(text.clone());
            }
            effects.extend(edit);
            effects.extend(self.send.handle_event(event));
            effects.extend(self.model.handle_event(event));
            effects.extend(self.summary_note.handle_event(event));
            effects.extend(self.banner_new.handle_event(event));
            effects.extend(self.banner_forget.handle_event(event));
            effects.extend(self.banner_summarize.handle_event(event));
            if !self.following || self.latest.is_focused() {
                effects.extend(self.latest.handle_event(event));
            }
            if self.editor.is_focused() {
                cx.set_ime_cursor_area(self.ime_rect);
            }
        }

        let activated = effects.iter().find_map(|effect| match effect {
            Effect::Activated(id) => Some(*id),
            _ => None,
        });
        let mut route = None;
        match activated {
            Some(NEW_CHAT | BANNER_NEW) => {
                let old = self.sessions.active;
                self.sessions.new_chat();
                self.recent_page = 0;
                if old != self.sessions.active {
                    effects.extend(self.restore_draft());
                }
                self.summary_expanded = false;
                effects.push(Effect::SetFocus(EDITOR));
                route = Some(Route::Conversation);
            }
            Some(SUMMARY_NOTE) => {
                self.summary_expanded = !self.summary_expanded;
                effects.push(Effect::RequestRedraw);
            }
            Some(BANNER_FORGET) => {
                if self.sessions.forget_oldest() {
                    let retry =
                        self.sessions.current().retry && self.editor.text().trim().is_empty();
                    if retry {
                        self.sessions.start(true, cx.event_proxy());
                    }
                    self.following = true;
                }
                effects.push(Effect::SetFocus(EDITOR));
                effects.push(Effect::RequestRedraw);
            }
            Some(BANNER_SUMMARIZE) => {
                if self.sessions.start_summary(cx.event_proxy()) {
                    self.following = true;
                }
                effects.push(Effect::RequestRedraw);
            }
            Some(NEWER) => self.recent_page = self.recent_page.saturating_sub(1),
            Some(OLDER) => self.recent_page += 1,
            Some(id) if self.recent.iter().any(|row| row.more.id() == id) => {
                let session = self
                    .recent
                    .iter()
                    .find(|row| row.more.id() == id)
                    .map(|row| row.session)
                    .expect("checked above");
                self.dialog = None;
                self.menu = Some(session);
                effects.push(Effect::SetFocus(MENU_DELETE));
                effects.push(Effect::RequestRedraw);
            }
            Some(id) if id.0 >= RECENT_BASE => {
                if let Some(row) = self.recent.iter().find(|row| row.button.id() == id) {
                    if self.sessions.active != row.session {
                        self.sessions.switch_to(row.session);
                        effects.extend(self.restore_draft());
                    }
                    route = Some(Route::Conversation);
                }
            }
            Some(MODEL) => route = Some(Route::LocalModel),
            Some(LATEST) => {
                self.following = true;
                effects.push(Effect::SetFocus(TRANSCRIPT));
                effects.push(Effect::RequestRedraw);
            }
            Some(SEND) if self.sessions.is_generating_here() => {
                self.sessions.stop();
                effects.push(Effect::SetFocus(EDITOR));
            }
            Some(SEND) => submit = true,
            _ => {}
        }
        if submit {
            let retry = activated == Some(SEND)
                && self.editor.text().trim().is_empty()
                && self.sessions.current().retry;
            if self.sessions.start(retry, cx.event_proxy()) {
                self.following = true;
                self.recent_page = 0;
                effects.extend(self.restore_editor());
                effects.push(Effect::SetFocus(EDITOR));
            }
        }
        (effects, route)
    }

    fn restore_editor(&mut self) -> Vec<Effect> {
        let mut effects = self.editor.pointer_up();
        effects.extend(self.editor.set_focused(false));
        effects.retain(|effect| !matches!(effect, Effect::ClearFocus));
        self.editor = new_editor(self.platform, self.sessions.current().draft.clone());
        effects.push(Effect::RequestRedraw);
        effects
    }

    fn restore_draft(&mut self) -> Vec<Effect> {
        self.following = true;
        self.messages.clear();
        self.restore_editor()
    }

    fn handle_editor(&mut self, event: &InputEvent, now: Timestamp) -> (Vec<Effect>, bool) {
        match event {
            InputEvent::KeyDown {
                key,
                modifiers,
                repeat,
            } => {
                if *key == Key::Enter && self.editor.is_focused() {
                    if self
                        .editor
                        .preedit()
                        .is_some_and(|preedit| !preedit.is_empty())
                    {
                        return (Vec::new(), false);
                    }
                    if !(modifiers.shift || modifiers.ctrl || modifiers.meta || modifiers.alt) {
                        return (Vec::new(), !repeat);
                    }
                }
            }
            InputEvent::PointerDown {
                button: PointerButton::Primary,
                target: Some(EDITOR),
                position,
            } => {
                let index =
                    self.editor_shape
                        .index_for_point(self.editor_content, *position, self.scale);
                return (
                    self.editor
                        .pointer_down_at_index(index, *position, false, now),
                    false,
                );
            }
            InputEvent::PointerMoved { position, .. } if self.editor.is_dragging() => {
                let index =
                    self.editor_shape
                        .index_for_point(self.editor_content, *position, self.scale);
                return (self.editor.pointer_move_to_index(index), false);
            }
            InputEvent::SemanticAction {
                target: EDITOR,
                action: SemanticAction::Focus,
            } => {
                return (self.editor.set_focused(true), false);
            }
            _ => {}
        }
        (self.editor.handle_event(event, now), false)
    }

    fn handle_transcript(&mut self, event: &InputEvent) -> Vec<Effect> {
        let area = |id| matches!(id, TRANSCRIPT | SCROLLBAR);
        let mut effects = match event {
            InputEvent::PointerWheel {
                target: Some(id),
                delta_y,
                ..
            } if area(*id) => self.scroll.scroll_by(0.0, -delta_y),
            InputEvent::PointerDown {
                target: Some(id),
                position,
                button: PointerButton::Primary,
            } if area(*id) => {
                let mut effects = vec![Effect::SetFocus(*id), Effect::RequestRedraw];
                if *id == SCROLLBAR {
                    effects.extend(self.drag.pointer_down(
                        PointerButton::Primary,
                        SCROLLBAR,
                        *position,
                    ));
                }
                effects
            }
            InputEvent::PointerMoved { position, .. } => self
                .drag
                .pointer_move(*position)
                .map_or_else(Vec::new, |delta| {
                    self.scroll
                        .drag_vertical_thumb(delta.dy, self.transcript.height, 24.0)
                }),
            InputEvent::PointerUp { button, .. } => self.drag.pointer_up(*button),
            InputEvent::WindowFocused(false) => self.drag.cancel(),
            InputEvent::KeyDown { key, .. } if self.focused.is_some_and(area) => {
                let page = self.transcript.height * 0.85;
                match key {
                    Key::ArrowUp => self.scroll.scroll_by(0.0, -40.0),
                    Key::ArrowDown => self.scroll.scroll_by(0.0, 40.0),
                    Key::PageUp => self.scroll.scroll_by(0.0, -page),
                    Key::PageDown => self.scroll.scroll_by(0.0, page),
                    Key::Home => self.scroll.scroll_to(0.0, 0.0),
                    Key::End => self.scroll.scroll_to(0.0, self.scroll.max_scroll_y()),
                    _ => Vec::new(),
                }
            }
            InputEvent::SemanticAction { target, action } if area(*target) => match action {
                SemanticAction::Focus => vec![Effect::SetFocus(*target), Effect::RequestRedraw],
                SemanticAction::SetValue(value) if value.is_finite() => {
                    self.scroll.scroll_to(0.0, *value)
                }
                SemanticAction::Increment => self.scroll.scroll_by(0.0, 40.0),
                SemanticAction::Decrement => self.scroll.scroll_by(0.0, -40.0),
                _ => Vec::new(),
            },
            _ => Vec::new(),
        };
        if effects
            .iter()
            .any(|effect| matches!(effect, Effect::ScrollChanged { .. }))
        {
            self.following = self.scroll.max_scroll_y() - self.scroll.offset_y() < 3.0;
            if self.following && self.focused == Some(LATEST) {
                effects.push(Effect::SetFocus(TRANSCRIPT));
            }
        }
        effects
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_sidebar(
        &mut self,
        tree: &mut UnstyledTree,
        parent: NodeId,
        collapsed: bool,
        height: f32,
        active: bool,
        hovered: Option<NodeId>,
        t: &GeistTokens,
    ) {
        tree.add_part(
            Some(parent),
            PartSpec::new(RECENTS)
                .layout(flex_col(4.0))
                .semantics(SemanticsNode::new(RECENTS, Role::Group, "Chat history")),
        );
        tree.add_part(
            Some(RECENTS),
            control(
                &self.new,
                "New chat",
                PLUS.as_ref(),
                collapsed,
                false,
                false,
                row(30.0),
                t,
            ),
        );
        if collapsed {
            self.recent.clear();
            return;
        }
        let ids: Vec<_> = self
            .sessions
            .entries
            .iter()
            .enumerate()
            .rev()
            .filter_map(|(id, session)| session.has_content().then_some(id))
            .collect();
        let rows = ((height - 335.0) / 32.0).floor().max(2.0) as usize;
        let pages = ids.len().div_ceil(rows).max(1);
        self.recent_page = self.recent_page.min(pages - 1);
        let _ = self.newer.set_disabled(self.recent_page == 0);
        let _ = self.older.set_disabled(self.recent_page + 1 == pages);
        if ids.is_empty() {
            self.recent.clear();
            return;
        }
        tree.add_part(
            Some(RECENTS),
            caption(RECENTS_HEADING, "Recent", row(24.0), t.fg_muted, 11.0, 600),
        );
        let old = std::mem::take(&mut self.recent);
        for &id in ids.iter().skip(self.recent_page * rows).take(rows) {
            let previous = old.iter().find(|row| row.session == id);
            let button =
                previous.map_or_else(|| Button::new(recent_id(id)), |row| row.button.clone());
            let more_button =
                previous.map_or_else(|| Button::new(delete_id(id)), |row| row.more.clone());
            let entry = &self.sessions.entries[id];
            let label = if entry.messages.is_empty() {
                "Draft".into()
            } else {
                entry.title()
            };
            let title = label.clone();
            let row_id = NodeId(RECENT_ROW_BASE + id as u64);
            tree.add_part(Some(RECENTS), PartSpec::new(row_id).layout(flex_row(4.0)));
            let mut chat_layout = row(28.0);
            chat_layout.size.width = taffy::Dimension::length(0.0);
            chat_layout.flex_grow = 1.0;
            tree.add_part(
                Some(row_id),
                control(
                    &button,
                    label,
                    CHAT.as_ref(),
                    false,
                    active && self.sessions.active == id,
                    false,
                    chat_layout,
                    t,
                ),
            );
            let menu_open = self.menu == Some(id);
            let highlighted = menu_open
                || (active && self.sessions.active == id)
                || hovered == Some(more_button.id())
                || self.focused == Some(more_button.id());
            tree.add_part(
                Some(row_id),
                more_button_part(&more_button, &title, menu_open, highlighted, t),
            );
            self.recent.push(RecentRow {
                session: id,
                button,
                more: more_button,
            });
        }
        if pages > 1 {
            tree.add_part(
                Some(RECENTS),
                PartSpec::new(PAGE)
                    .layout(flex_row(4.0))
                    .semantics(SemanticsNode::new(PAGE, Role::Group, "History pages")),
            );
            for (button, label) in [(&self.newer, "Newer"), (&self.older, "Older")] {
                let mut layout = row(24.0);
                layout.flex_grow = 1.0;
                layout.size.width = taffy::Dimension::length(0.0);
                tree.add_part(
                    Some(PAGE),
                    control(button, label, None, false, false, false, layout, t),
                );
            }
        }
    }

    pub fn build(
        &mut self,
        tree: &mut UnstyledTree,
        parent: NodeId,
        profile: Option<&str>,
        popup_open: bool,
        (text_engine, scale): (&mut TextEngine, f32),
        t: &GeistTokens,
    ) {
        let mut layout = flex_col(10.0);
        layout.size.width = taffy::Dimension::percent(1.0);
        layout.max_size.width = taffy::LengthPercentageAuto::length(720.0);
        layout.align_self = Some(taffy::AlignSelf::CENTER);
        layout.flex_grow = 1.0;
        layout.min_size.height = taffy::LengthPercentageAuto::length(0.0);
        tree.add_part(
            Some(parent),
            PartSpec::new(PANEL)
                .layout(layout)
                .semantics(SemanticsNode::new(PANEL, Role::Group, "Chat")),
        );

        let current = self.sessions.current();
        let title = if current.messages.is_empty() {
            "Conversations".into()
        } else {
            current.title()
        };
        tree.add_part(
            Some(PANEL),
            PartSpec::new(HEADER)
                .layout(flex_row(12.0))
                .semantics(SemanticsNode::new(
                    HEADER,
                    Role::Group,
                    "Conversation details",
                )),
        );
        let mut title_layout = row(34.0);
        title_layout.size.width = taffy::Dimension::length(0.0);
        title_layout.flex_grow = 1.0;
        tree.add_part(
            Some(HEADER),
            caption(TITLE, title.clone(), title_layout, t.fg, 21.0, 650)
                .semantics(SemanticsNode::new(TITLE, Role::Heading, title).with_level(1)),
        );
        let (label, color) = match &self.sessions.model {
            _ if self.sessions.model_transitioning => ("Preparing model…", t.fg_muted),
            _ if !self.sessions.has_server() => ("No model running", t.fg_muted),
            Some(Ok(Some(_))) => ("Local server ready", t.success),
            Some(Ok(None)) => ("No model loaded", t.fg_muted),
            Some(Err(_)) => ("Server unavailable", t.fg_muted),
            None => ("Checking server…", t.fg_muted),
        };
        let mut connection_layout = row(34.0);
        connection_layout.size.width = taffy::Dimension::length(120.0);
        tree.add_part(
            Some(HEADER),
            caption(CONNECTION, label, connection_layout, color, 12.0, 500).semantics(
                SemanticsNode::new(CONNECTION, Role::Status, label).with_live(LiveRegion::Polite),
            ),
        );

        if !current.summary.trim().is_empty() {
            let summary = current.summary.trim().to_owned();
            let mut note_layout = row(28.0);
            note_layout.size.width = taffy::Dimension::length(260.0);
            note_layout.flex_shrink = 0.0;
            let label = if self.summary_expanded {
                "Hide summary"
            } else {
                "Summary of earlier conversation"
            };
            let mut part = control(
                &self.summary_note,
                label,
                None,
                false,
                false,
                false,
                note_layout,
                t,
            );
            let mut semantics = self
                .summary_note
                .semantics_node(label, Rect::default())
                .with_expanded(self.summary_expanded);
            if self.summary_expanded {
                semantics = semantics.with_controls([SUMMARY_TEXT]);
            }
            part.semantics = Some(semantics);
            tree.add_part(Some(PANEL), part);
            if self.summary_expanded {
                tree.add_part(Some(PANEL), summary_body_part(&summary, t));
            }
        }

        let mut layout = row(0.0);
        layout.size.height = taffy::Dimension::auto();
        layout.flex_grow = 1.0;
        layout.flex_shrink = 1.0;
        layout.min_size.height = taffy::LengthPercentageAuto::length(0.0);
        tree.add_part(
            Some(PANEL),
            PartSpec::new(TRANSCRIPT)
                .layout(layout)
                .interactive(true)
                .cursor(CursorIcon::Default)
                .semantics(SemanticsNode::new(
                    TRANSCRIPT,
                    Role::Region,
                    "Conversation transcript",
                )),
        );
        if !self.following {
            let mut layout = row(28.0);
            layout.size.width = taffy::Dimension::length(126.0);
            layout.align_self = Some(taffy::AlignSelf::CENTER);
            tree.add_part(
                Some(PANEL),
                control(
                    &self.latest,
                    "Jump to latest",
                    None,
                    false,
                    false,
                    false,
                    layout,
                    t,
                ),
            );
        }

        let status = if self.sessions.is_busy() && !self.sessions.is_generating_here() {
            "A reply is generating in another chat.".into()
        } else {
            current.status.clone()
        };
        let status = if status.is_empty() && !self.sessions.model_transitioning {
            match &self.sessions.model {
                Some(Err(error)) => error.clone(),
                _ => String::new(),
            }
        } else {
            status
        };
        // Keep a stable row while streaming so transcript and composer stay in place.
        let mut part = caption(STATUS, status.clone(), row(22.0), t.fg_muted, 12.0, 400);
        if !status.is_empty() {
            part = part.semantics(
                SemanticsNode::new(STATUS, Role::Status, status).with_live(LiveRegion::Polite),
            );
        }
        tree.add_part(Some(PANEL), part);
        if let Some(error) = &self.sessions.storage_error {
            tree.add_part(
                Some(PANEL),
                caption(
                    STORAGE_STATUS,
                    error.clone(),
                    row(22.0),
                    t.warning,
                    12.0,
                    400,
                )
                .semantics(
                    SemanticsNode::new(STORAGE_STATUS, Role::Status, error.clone())
                        .with_live(LiveRegion::Polite),
                ),
            );
        }

        if self.sessions.needs_context_banner() {
            self.build_banner(tree, t);
        }

        let mut layout = flex_col(8.0);
        layout.padding = taffy::Rect::length(10.0);
        layout.size.width = taffy::Dimension::percent(1.0);
        layout.flex_shrink = 0.0;
        tree.add_part(
            Some(PANEL),
            PartSpec::new(COMPOSER)
                .layout(layout)
                .semantics(
                    SemanticsNode::new(COMPOSER, Role::Group, "Compose a message")
                        .with_children([EDITOR, MODEL, SEND]),
                )
                .style(Style::new().base(
                    BoxStyle::new().bg(t.surface_elevated).radius(14.0).border(
                        1.0,
                        if self.editor.is_focused() {
                            t.border_active
                        } else {
                            t.border
                        },
                    ),
                )),
        );
        tree.add_part(
            Some(COMPOSER),
            PartSpec::new(EDITOR)
                .layout(row(70.0))
                .interactive(true)
                .text_input(true)
                .semantics(
                    self.editor
                        .semantics_node("Message", Rect::default())
                        .with_placeholder(PLACEHOLDER),
                ),
        );
        let mut tools = flex_row(8.0);
        tools.align_items = taffy::AlignItems::CENTER;
        tools.justify_content = taffy::JustifyContent::SPACE_BETWEEN;
        tree.add_part(Some(COMPOSER), PartSpec::new(TOOLS).layout(tools));
        let model = match (&self.sessions.model, profile) {
            (Some(Err(_)), _) => "Start local model".into(),
            (Some(Ok(Some(model))), _) => {
                model.rsplit(['/', '\\']).next().unwrap_or(model).to_owned()
            }
            (_, Some(profile)) => format!("Profile · {profile}"),
            _ => "Start local model".into(),
        };
        let icon = SERVER.as_ref();
        let scale = scale.max(0.01);
        let model_width = match &self.model_label_width {
            Some((label, measured_scale, width)) if label == &model && *measured_scale == scale => {
                *width
            }
            _ => {
                let label_width = text_engine
                    .measure_text(&model, control_label_style(t.fg), None, scale)
                    .width;
                let padding = control_label_inset(icon.is_some()) + CONTROL_PADDING;
                let width = ((label_width + padding) * scale).ceil() / scale;
                self.model_label_width = Some((model.clone(), scale, width));
                width
            }
        };
        let mut model_layout = row(32.0);
        model_layout.size.width = taffy::Dimension::length(model_width);
        model_layout.min_size.width = taffy::LengthPercentageAuto::length(0.0);
        model_layout.flex_shrink = 1.0;
        let mut model_part = control(
            &self.model,
            model.clone(),
            icon,
            false,
            false,
            false,
            model_layout,
            t,
        );
        let mut semantics = self
            .model
            .semantics_node(model, Rect::default())
            .with_expanded(popup_open);
        if popup_open {
            semantics = semantics.with_controls([crate::serve_view::MODEL_POPUP]);
        }
        model_part.semantics = Some(semantics);
        tree.add_part(Some(TOOLS), model_part);
        if self.sessions.context_window.is_some() {
            let used = self.sessions.context_used();
            let window = u64::from(self.sessions.context_window());
            let color = match context_level(used, window) {
                ContextLevel::Normal => t.fg_muted,
                ContextLevel::Warning => t.warning,
                ContextLevel::Full => t.danger,
            };
            let text = format!(
                "{} / {} tokens",
                compact_tokens(used),
                compact_tokens(window)
            );
            let accessible = format!(
                "Context {} of {} tokens",
                thousands(used),
                thousands(window)
            );
            let mut meter_layout = row(32.0);
            meter_layout.size.width = taffy::Dimension::length(116.0);
            meter_layout.flex_shrink = 0.0;
            tree.add_part(
                Some(TOOLS),
                caption(METER, text, meter_layout, color, 12.0, 500).semantics(
                    SemanticsNode::new(METER, Role::Status, accessible)
                        .with_live(LiveRegion::Polite),
                ),
            );
        }
        let generating = self.sessions.is_generating_here();
        let can_retry = self.sessions.current().retry && self.editor.text().trim().is_empty();
        let was_disabled = self.send.is_disabled();
        let _ = self.send.set_disabled(
            !generating
                && (self.sessions.is_busy()
                    || self.sessions.model_transitioning
                    || !self.sessions.has_server()
                    || (!can_retry && self.editor.text().trim().is_empty())),
        );
        if was_disabled && !self.send.is_disabled() && self.focused == Some(SEND) {
            let _ = self.send.set_focused(true);
        }
        let mut send_layout = row(32.0);
        send_layout.size.width = taffy::Dimension::length(90.0);
        let action = if generating {
            "Stop"
        } else if can_retry {
            "Retry"
        } else {
            "Send"
        };
        tree.add_part(
            Some(TOOLS),
            control(&self.send, action, None, false, false, true, send_layout, t),
        );
    }

    fn build_banner(&mut self, tree: &mut UnstyledTree, t: &GeistTokens) {
        let window = self.sessions.context_window();
        let text = format!(
            "This chat is longer than the model can remember ({} tokens).",
            compact_tokens(u64::from(window))
        );
        let mut layout = flex_col(6.0);
        layout.padding = taffy::Rect::length(10.0);
        layout.size.width = taffy::Dimension::percent(1.0);
        layout.flex_shrink = 0.0;
        tree.add_part(
            Some(PANEL),
            PartSpec::new(BANNER)
                .layout(layout)
                .style(
                    Style::new().base(
                        BoxStyle::new()
                            .bg(t.surface_elevated)
                            .radius(10.0)
                            .border(1.0, t.warning),
                    ),
                )
                .semantics(SemanticsNode::new(BANNER, Role::Alert, "Context full")),
        );
        tree.add_part(
            Some(BANNER),
            caption(BANNER_TEXT, text.clone(), row(20.0), t.fg, 13.0, 600).semantics(
                SemanticsNode::new(BANNER_TEXT, Role::Status, text).with_live(LiveRegion::Polite),
            ),
        );
        if self.sessions.has_old_window() {
            let hint = "Re-tune this profile to get a larger window.";
            tree.add_part(
                Some(BANNER),
                caption(BANNER_HINT, hint, row(18.0), t.fg_muted, 12.0, 400).semantics(
                    SemanticsNode::new(BANNER_HINT, Role::Status, hint)
                        .with_live(LiveRegion::Polite),
                ),
            );
        }
        tree.add_part(
            Some(BANNER),
            PartSpec::new(BANNER_ACTIONS)
                .layout(flex_row(8.0))
                .semantics(SemanticsNode::new(
                    BANNER_ACTIONS,
                    Role::Group,
                    "Continue the chat",
                )),
        );
        let summarize_ready = self.sessions.has_server() && !self.sessions.is_busy();
        let _ = self.banner_summarize.set_disabled(!summarize_ready);
        for (button, label, width) in [
            (&self.banner_new, "New chat", 88.0),
            (&self.banner_forget, "Continue, forget oldest", 168.0),
            (&self.banner_summarize, "Summarize and continue", 168.0),
        ] {
            let mut layout = row(30.0);
            layout.size.width = taffy::Dimension::length(width);
            tree.add_part(
                Some(BANNER_ACTIONS),
                control(button, label, None, false, false, false, layout, t),
            );
        }
    }

    pub fn layout(
        &mut self,
        tree: &UnstyledTree,
        engine: &mut TextEngine,
        viewport: Size,
        scale: f32,
        t: &GeistTokens,
    ) {
        self.scale = scale;
        self.transcript = tree.bounds_of(TRANSCRIPT).unwrap_or_default();
        self.layout_messages(engine, t);
        self.editor_scene.clear_commands();
        if let Some(bounds) = tree.bounds_of(EDITOR) {
            self.layout_editor(bounds, engine, viewport, t);
        }
    }

    fn layout_messages(&mut self, engine: &mut TextEngine, t: &GeistTokens) {
        let width = (self.transcript.width - 24.0).max(1.0);
        if width != self.measure_width || self.scale != self.measure_scale {
            self.measure_width = width;
            self.measure_scale = self.scale;
            self.messages.clear();
        }
        let entries = &self.sessions.current().messages;
        let context_start = self.sessions.current().context_start;
        let generating = self.sessions.is_generating_here();
        let mut top = 12.0;
        self.messages.truncate(entries.len());
        for (index, message) in entries.iter().enumerate() {
            if context_start > 0 && index == context_start {
                top += DIVIDER_HEIGHT;
            }
            let text_width = message_width(width, &message.role);
            let style = body_style(t);
            let bytes = message.content.len();
            // Only the reply being streamed is tidied; re-parse it untouched
            // once generation stops.
            let tidied = generating && index + 1 == entries.len() && message.role != "user";
            if index == self.messages.len() {
                self.messages.push(MessageLayout {
                    bytes: usize::MAX,
                    tidied: false,
                    height: 0.0,
                    text_width,
                    top,
                    blocks: Vec::new(),
                });
            }
            let layout = &mut self.messages[index];
            if layout.bytes != bytes || layout.tidied != tidied {
                if message.role == "user" {
                    let metrics = engine.measure_text(
                        &message.content,
                        style,
                        Some(text_width as f32),
                        self.scale,
                    );
                    layout.text_width = (f64::from(metrics.width).ceil() + 2.0)
                        .max(44.0)
                        .min(text_width);
                    layout.height =
                        LABEL_HEIGHT + f64::from(metrics.height).max(22.0) + MESSAGE_PADDING * 2.0;
                    layout.blocks.clear();
                } else {
                    let source = if tidied {
                        markdown::close_streaming_tail(&message.content)
                    } else {
                        Cow::Borrowed(message.content.as_str())
                    };
                    let parsed = markdown::parse(&source);
                    layout.text_width = text_width;
                    layout.blocks = layout_blocks(engine, parsed, text_width, self.scale, t);
                    layout.height = LABEL_HEIGHT + block_stack_height(&layout.blocks).max(22.0);
                }
                layout.bytes = bytes;
                layout.tidied = tidied;
            }
            layout.top = top;
            top += layout.height + MESSAGE_GAP;
        }
        let _ = self.scroll.set_sizes(
            Size {
                width,
                height: self.transcript.height,
            },
            Size { width, height: top },
        );
        if self.following {
            let _ = self.scroll.scroll_to(0.0, self.scroll.max_scroll_y());
        }
    }

    fn layout_editor(
        &mut self,
        bounds: Rect,
        engine: &mut TextEngine,
        viewport: Size,
        t: &GeistTokens,
    ) {
        let style = body_style(t);
        let mut bounds = inset(bounds, 5.0, 3.0);
        bounds.width = bounds.width.max(1.0);
        let offset = self.editor.scroll_offset();
        let document_rect = Rect {
            x: 0.0,
            y: 0.0,
            height: bounds.height + offset.y,
            ..bounds
        };
        let text = self.editor.text();
        let caret_index = self.editor.cursor();
        let mut display = Cow::Borrowed(text);
        let mut visible_caret = caret_index;
        if let Some(preedit) = self.editor.preedit().filter(|text| !text.is_empty()) {
            let edited = display.to_mut();
            edited.insert_str(caret_index, preedit);
            visible_caret += preedit.len();
        }
        let caret = engine.caret_rect_for_index(
            document_rect,
            &display,
            style,
            TextAlign::Left,
            visible_caret,
            self.scale,
        );
        let height = engine
            .measure_text(&display, style, Some(bounds.width as f32), self.scale)
            .height;
        let size = Size {
            width: bounds.width,
            height: bounds.height,
        };
        let _ = self.editor.ensure_caret_visible_in(caret, size, 3.0);
        let offset = Point {
            x: 0.0,
            y: self
                .editor
                .scroll_offset()
                .y
                .min((f64::from(height) + 4.0 - bounds.height).max(0.0)),
        };
        self.editor.set_scroll_offset(offset);
        self.editor_content = Rect {
            y: bounds.y - offset.y,
            height: bounds.height + offset.y,
            ..bounds
        };
        self.editor_shape = engine
            .layout_single(
                self.editor_content,
                self.editor.text(),
                style,
                TextAlign::Left,
                self.scale,
            )
            .clone();
        let mut cx = PaintCx::new(viewport, &mut self.editor_scene);
        if self.editor.text().is_empty() && self.editor.preedit().is_none_or(str::is_empty) {
            cx.draw_text_left(
                bounds,
                PLACEHOLDER,
                TextStyle::new(14.0, GeistTokens::rgb(t.fg_muted)).line_height(1.5),
            );
        }
        self.ime_rect = paint_text_editor(
            &mut cx,
            engine,
            bounds,
            self.editor.text(),
            caret_index,
            self.editor.selection_range(),
            self.editor.preedit(),
            self.editor.is_caret_visible(),
            offset,
            TextAlign::Left,
            TextEditPaintStyle::new(style, t.border_hover, t.fg),
            self.scale,
        );
    }

    fn visible_messages(&self) -> impl Iterator<Item = (usize, &MessageLayout, Rect)> {
        let offset = self.scroll.offset_y();
        let start = self
            .messages
            .partition_point(|layout| layout.top + layout.height <= offset);
        let visible_bottom = offset + self.transcript.height;
        self.messages
            .iter()
            .enumerate()
            .skip(start)
            .take_while(move |(_, layout)| layout.top < visible_bottom)
            .map(move |(index, layout)| {
                (
                    index,
                    layout,
                    Rect {
                        x: self.transcript.x + 10.0,
                        y: self.transcript.y + layout.top - offset,
                        width: self.measure_width,
                        height: layout.height,
                    },
                )
            })
    }

    pub fn paint(&self, cx: &mut PaintCx<'_>, hovered: Option<NodeId>, t: &GeistTokens) {
        if self.focused == Some(TRANSCRIPT) {
            cx.stroke_rounded_rect(self.transcript, 8.0, 1.0, t.border_hover);
        }
        cx.push_clip(self.transcript);
        if self.messages.is_empty() {
            let title = empty_title_rect(self.transcript);
            cx.draw_text_centered(
                title,
                EMPTY_LABEL,
                TextStyle::new(24.0, GeistTokens::rgb(t.fg)).weight(650),
            );
            cx.draw_text_centered(
                Rect {
                    y: title.y + title.height + 6.0,
                    height: 52.0,
                    ..title
                },
                "Ask a question or paste a prompt to chat with your local model.",
                TextStyle::new(13.0, GeistTokens::rgb(t.fg_muted)),
            );
        }
        let messages = &self.sessions.current().messages;
        let context_start = self.sessions.current().context_start;
        for (index, layout, rect) in self.visible_messages() {
            let message = &messages[index];
            let dimmed = index < context_start;
            if context_start > 0 && index == context_start {
                let divider = Rect {
                    x: rect.x,
                    y: rect.y - DIVIDER_HEIGHT,
                    width: rect.width,
                    height: DIVIDER_HEIGHT,
                };
                cx.draw_text_centered(
                    Rect {
                        y: divider.y + 4.0,
                        height: 18.0,
                        ..divider
                    },
                    DIVIDER_LABEL,
                    TextStyle::new(11.0, GeistTokens::rgb(t.fg_muted)),
                );
                cx.fill_rounded_rect(
                    Rect {
                        y: divider.y + divider.height - 6.0,
                        height: 1.0,
                        ..divider
                    },
                    0.0,
                    t.border,
                );
            }
            let user = message.role == "user";
            let mut rect = rect;
            if user {
                let width = layout.text_width + MESSAGE_PADDING * 2.0;
                rect.x += rect.width - width;
                rect.width = width;
                cx.fill_rounded_rect(
                    rect,
                    12.0,
                    if dimmed {
                        t.surface
                    } else {
                        t.surface_elevated
                    },
                );
                rect = inset(rect, MESSAGE_PADDING, MESSAGE_PADDING);
            }
            let sender = if user { "You" } else { "Assistant" };
            cx.draw_text_left(
                Rect {
                    height: LABEL_HEIGHT,
                    ..rect
                },
                sender,
                TextStyle::new(
                    12.0,
                    GeistTokens::rgb(if dimmed { t.fg_disabled } else { t.fg_muted }),
                )
                .weight(600),
            );
            let content = Rect {
                y: rect.y + LABEL_HEIGHT,
                height: rect.height - LABEL_HEIGHT,
                ..rect
            };
            if user {
                cx.draw_text_left(
                    content,
                    &message.content,
                    if dimmed {
                        TextStyle::new(14.0, GeistTokens::rgb(t.fg_muted)).line_height(1.5)
                    } else {
                        body_style(t)
                    },
                );
            } else {
                for block in &layout.blocks {
                    let band = Rect {
                        y: content.y + block.y,
                        height: block.height,
                        ..content
                    };
                    if band.y >= content.y + content.height {
                        break;
                    }
                    if band.y + band.height <= content.y {
                        continue;
                    }
                    paint_markdown_block(cx, block, band, t, dimmed);
                }
            }
        }
        if let Some(thumb) = self.thumb_rect() {
            let color = if self.focused == Some(SCROLLBAR)
                || hovered == Some(SCROLLBAR)
                || self.is_dragging()
            {
                t.fg_muted
            } else {
                t.border_hover
            };
            cx.fill_rounded_rect(inset(thumb, 4.0, 0.0), 3.0, color);
        }
        cx.pop_clip();
        for cmd in self.editor_scene.commands() {
            match cmd {
                DrawCmd::PushClip { rect } => cx.push_clip(*rect),
                DrawCmd::PopClip => cx.pop_clip(),
                DrawCmd::FillRoundedRect {
                    rect,
                    radius,
                    color,
                } => cx.fill_rounded_rect(*rect, *radius, *color),
                DrawCmd::DrawText {
                    rect,
                    text,
                    style,
                    align,
                } => cx.draw_text_aligned(*rect, text.clone(), *style, *align),
                DrawCmd::DrawRichText {
                    rect,
                    runs,
                    align,
                    overflow,
                } => cx.draw_rich_text(*rect, runs.clone(), *align, *overflow),
                _ => {}
            }
        }
    }

    fn thumb_rect(&self) -> Option<Rect> {
        self.scroll
            .vertical_thumb(self.transcript.height, 24.0)
            .map(|(offset, height)| Rect {
                x: self.transcript.x + self.transcript.width - 12.0,
                y: self.transcript.y + offset,
                width: 12.0,
                height,
            })
    }

    pub fn thumb_hit(&self, point: Point) -> Option<NodeId> {
        self.thumb_rect()
            .filter(|rect| rect.contains(point))
            .map(|_| SCROLLBAR)
    }

    pub fn is_dragging(&self) -> bool {
        self.drag.is_dragging()
    }

    pub fn thumb_cursor(&self, hovered: Option<NodeId>) -> Option<CursorIcon> {
        if self.is_dragging() {
            Some(CursorIcon::Grabbing)
        } else if hovered == Some(SCROLLBAR) {
            Some(CursorIcon::Grab)
        } else {
            None
        }
    }

    pub fn add_transcript_semantics(&self, tree: &mut SemanticsTree) {
        let mut children = Vec::new();
        if self.messages.is_empty() {
            tree.push(
                SemanticsNode::new(EMPTY, Role::Heading, EMPTY_LABEL)
                    .with_level(2)
                    .with_bounds(empty_title_rect(self.transcript)),
            );
            children.push(EMPTY);
        }
        for (index, _, rect) in self.visible_messages() {
            if self.sessions.current().context_start > 0
                && index == self.sessions.current().context_start
            {
                let divider_id = NodeId(DIVIDER_BASE + index as u64);
                tree.push(
                    SemanticsNode::new(divider_id, Role::Label, DIVIDER_LABEL).with_bounds(Rect {
                        y: rect.y - DIVIDER_HEIGHT,
                        height: DIVIDER_HEIGHT,
                        ..rect
                    }),
                );
                children.push(divider_id);
            }
            let message = &self.sessions.current().messages[index];
            let label = if message.role == "user" {
                "You"
            } else {
                "Assistant"
            };
            let id = NodeId(MESSAGE_BASE + index as u64);
            let y = rect.y.max(self.transcript.y);
            let bottom = (rect.y + rect.height).min(self.transcript.y + self.transcript.height);
            tree.push(
                SemanticsNode::new(id, Role::Label, label)
                    .with_text_value(&message.content)
                    .with_bounds(Rect {
                        y,
                        height: bottom - y,
                        ..rect
                    }),
            );
            children.push(id);
        }
        if let Some(bounds) = self.thumb_rect() {
            tree.push(
                SemanticsNode::new(SCROLLBAR, Role::ScrollBar, "Scroll conversation")
                    .with_bounds(bounds)
                    .with_controls([TRANSCRIPT])
                    .with_orientation(Orientation::Vertical)
                    .with_numeric(
                        self.scroll.offset_y(),
                        0.0,
                        self.scroll.max_scroll_y(),
                        40.0,
                    ),
            );
            children.push(SCROLLBAR);
        }
        if let Some(transcript) = tree.nodes.iter_mut().find(|node| node.id == TRANSCRIPT) {
            transcript.children = children;
        }
    }
}

pub(crate) fn recent_id(index: usize) -> NodeId {
    NodeId(RECENT_BASE + index as u64)
}

pub(crate) fn delete_id(index: usize) -> NodeId {
    NodeId(DELETE_BASE + index as u64)
}

fn more_button_part(
    button: &Button,
    title: &str,
    menu_open: bool,
    highlighted: bool,
    t: &GeistTokens,
) -> PartSpec {
    let t = *t;
    let color = if highlighted { t.fg } else { t.fg_muted };
    let mut layout = row(28.0);
    layout.size.width = taffy::Dimension::length(24.0);
    let style = Style::new()
        .base(BoxStyle::new().radius(6.0))
        .when(PartStateFlags::HOVER, BoxStyle::new().bg(t.surface_hover))
        .when(
            PartStateFlags::PRESSED,
            BoxStyle::new().bg(t.surface_active),
        )
        .when(
            PartStateFlags::FOCUS_VISIBLE,
            BoxStyle::new().focus_ring(1.0, 1.0, t.ring),
        );
    let mut semantics = SemanticsNode::new(
        button.id(),
        Role::Button,
        format!("More options for {title}"),
    )
    .with_expanded(menu_open);
    if menu_open {
        semantics = semantics.with_controls([CHAT_MENU]);
    }
    PartSpec::new(button.id())
        .layout(layout)
        .interactive(true)
        .cursor(CursorIcon::Pointer)
        .state(
            PartState::new()
                .with_flag(PartStateFlags::PRESSED, button.is_pressed())
                .with_flag(PartStateFlags::DISABLED, button.is_disabled()),
        )
        .semantics(semantics)
        .style(style)
        .render_slot(move |cx, rect, _| {
            cx.draw_text_centered(
                rect,
                "⋯",
                TextStyle::new(15.0, GeistTokens::rgb(color)).weight(600),
            );
        })
}

fn menu_item_part(button: &Button, t: &GeistTokens) -> PartSpec {
    let t = *t;
    let style = Style::new()
        .base(BoxStyle::new().radius(6.0))
        .when(PartStateFlags::HOVER, BoxStyle::new().bg(t.surface_hover))
        .when(
            PartStateFlags::PRESSED,
            BoxStyle::new().bg(t.surface_active),
        )
        .when(
            PartStateFlags::FOCUS_VISIBLE,
            BoxStyle::new().focus_ring(1.0, 1.0, t.ring),
        );
    PartSpec::new(button.id())
        .layout(row(32.0))
        .interactive(true)
        .cursor(CursorIcon::Pointer)
        .state(
            PartState::new()
                .with_flag(PartStateFlags::PRESSED, button.is_pressed())
                .with_flag(PartStateFlags::DISABLED, button.is_disabled()),
        )
        .semantics(SemanticsNode::new(button.id(), Role::MenuItem, "Delete"))
        .style(style)
        .render_slot(move |cx, rect, _| {
            cx.draw_text_left(
                Rect {
                    x: rect.x + 10.0,
                    y: rect.y + (rect.height - 18.0) * 0.5,
                    width: (rect.width - 20.0).max(0.0),
                    height: 18.0,
                },
                "Delete",
                TextStyle::new(12.0, GeistTokens::rgb(t.danger)).weight(600),
            );
        })
}

fn dialog_button_part(
    button: &Button,
    label: &'static str,
    danger: bool,
    t: &GeistTokens,
) -> PartSpec {
    let t = *t;
    let fg = if danger {
        Color::from_rgb8(255, 255, 255)
    } else {
        t.fg
    };
    let style = if danger {
        Style::new()
            .base(BoxStyle::new().bg(t.danger).radius(8.0))
            .when(
                PartStateFlags::HOVER,
                BoxStyle::new().bg(Color::from_rgb8(220, 38, 38)),
            )
            .when(
                PartStateFlags::PRESSED,
                BoxStyle::new().bg(Color::from_rgb8(185, 28, 28)),
            )
            .when(
                PartStateFlags::FOCUS_VISIBLE,
                BoxStyle::new().focus_ring(2.0, 2.0, t.ring),
            )
    } else {
        t.interactive_style()
    };
    PartSpec::new(button.id())
        .layout(taffy::Style {
            size: taffy::Size {
                width: taffy::Dimension::length(88.0),
                height: taffy::Dimension::length(t.ctrl_height),
            },
            flex_shrink: 0.0,
            ..Default::default()
        })
        .interactive(true)
        .cursor(CursorIcon::Pointer)
        .state(
            PartState::new()
                .with_flag(PartStateFlags::PRESSED, button.is_pressed())
                .with_flag(PartStateFlags::DISABLED, button.is_disabled()),
        )
        .semantics(button.semantics_node(label, Rect::default()))
        .style(style)
        .render_slot(move |cx, rect, _| {
            cx.draw_text_centered(
                rect,
                label,
                TextStyle::new(12.0, GeistTokens::rgb(fg)).weight(600),
            );
        })
}

fn build_chat_menu(
    tree: &mut UnstyledTree,
    button: &Button,
    anchor: Rect,
    viewport: Size,
    t: &GeistTokens,
) {
    let size = Size {
        width: 168.0_f64.min((viewport.width - 24.0).max(1.0)),
        height: 40.0,
    };
    let rect = compute_popup_position(
        anchor,
        size,
        viewport,
        PopupOptions::default()
            .with_side(PopupSide::Bottom)
            .with_align(PopupAlign::End)
            .with_offset(4.0),
    )
    .rect;
    let mut layout = flex_col(0.0);
    layout.position = taffy::Position::Absolute;
    layout.inset.top = taffy::LengthPercentageAuto::length(rect.y as f32);
    layout.inset.left = taffy::LengthPercentageAuto::length(rect.x as f32);
    layout.size.width = taffy::Dimension::length(rect.width as f32);
    layout.size.height = taffy::Dimension::length(rect.height as f32);
    layout.padding = taffy::Rect::length(4.0);
    tree.add_part(
        None,
        PartSpec::new(CHAT_MENU)
            .layout(layout)
            .style(t.overlay_style())
            .interactive(true)
            .cursor(CursorIcon::Default)
            .semantics(SemanticsNode::new(CHAT_MENU, Role::Menu, "Chat options")),
    );
    tree.add_part(Some(CHAT_MENU), menu_item_part(button, t));
}

fn truncate_title(title: &str) -> String {
    let mut chars = title.chars();
    let mut short: String = chars.by_ref().take(60).collect();
    if chars.next().is_some() || title.contains('…') {
        short.push('…');
    }
    short
}

fn wrap_body(text: &str, max: usize) -> Vec<String> {
    let mut lines = Vec::new();
    let mut line = String::new();
    for word in text.split_whitespace() {
        if !line.is_empty() && line.chars().count() + 1 + word.chars().count() > max {
            lines.push(std::mem::take(&mut line));
        }
        if !line.is_empty() {
            line.push(' ');
        }
        line.push_str(word);
    }
    if !line.is_empty() {
        lines.push(line);
    }
    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}

fn build_delete_dialog(
    tree: &mut UnstyledTree,
    cancel: &Button,
    delete: &Button,
    title: &str,
    viewport: Size,
    t: &GeistTokens,
) {
    let t = *t;
    let title = truncate_title(title);
    let body = format!("This will permanently delete “{title}”.");
    let lines = wrap_body(&body, 46);
    let body_height = 18.0 * lines.len() as f64;
    let width = 380.0_f64.min((viewport.width - 32.0).max(220.0));
    let height = 126.0 + body_height;
    let x = ((viewport.width - width) * 0.5).max(0.0);
    let y = ((viewport.height - height) * 0.5).max(0.0);

    let full = taffy::Style {
        position: taffy::Position::Absolute,
        inset: taffy::Rect::length(0.0),
        size: taffy::Size {
            width: taffy::Dimension::percent(1.0),
            height: taffy::Dimension::percent(1.0),
        },
        ..Default::default()
    };
    tree.add_part(
        None,
        PartSpec::new(CHAT_DIALOG_ROOT)
            .layout(full.clone())
            .semantics(SemanticsNode::new(
                CHAT_DIALOG_ROOT,
                Role::Group,
                "Delete chat dialog",
            )),
    );

    tree.add_part(
        Some(CHAT_DIALOG_ROOT),
        PartSpec::new(DIALOG_BACKDROP)
            .layout(full.clone())
            .style(Style::new().base(BoxStyle::new().bg(Color::from_rgba8(0, 0, 0, 150))))
            .interactive(true)
            .cursor(CursorIcon::Default)
            .semantics(SemanticsNode::new(
                DIALOG_BACKDROP,
                Role::Group,
                "Dialog backdrop",
            )),
    );

    let mut layout = flex_col(10.0);
    layout.position = taffy::Position::Absolute;
    layout.inset.top = taffy::LengthPercentageAuto::length(y as f32);
    layout.inset.left = taffy::LengthPercentageAuto::length(x as f32);
    layout.size.width = taffy::Dimension::length(width as f32);
    layout.size.height = taffy::Dimension::length(height as f32);
    layout.padding = taffy::Rect::length(20.0);
    tree.add_part(
        Some(CHAT_DIALOG_ROOT),
        PartSpec::new(DELETE_DIALOG)
            .layout(layout)
            .style(t.overlay_style())
            .interactive(true)
            .cursor(CursorIcon::Default)
            .semantics(
                SemanticsNode::new(DELETE_DIALOG, Role::Dialog, "Delete chat?")
                    .with_modal(true)
                    .with_labelled_by([DELETE_DIALOG_TITLE]),
            ),
    );
    tree.add_part(
        Some(DELETE_DIALOG),
        caption(
            DELETE_DIALOG_TITLE,
            "Delete chat?",
            row(24.0),
            t.fg,
            16.0,
            650,
        )
        .semantics(SemanticsNode::new(
            DELETE_DIALOG_TITLE,
            Role::Label,
            "Delete chat?",
        )),
    );
    let body_label = body.clone();
    tree.add_part(
        Some(DELETE_DIALOG),
        PartSpec::new(DELETE_DIALOG_BODY)
            .layout(row(body_height as f32))
            .semantics(SemanticsNode::new(
                DELETE_DIALOG_BODY,
                Role::Label,
                body_label,
            ))
            .render_slot(move |cx, rect, _| {
                let style = TextStyle::new(13.0, GeistTokens::rgb(t.fg_muted));
                for (index, line) in lines.iter().enumerate() {
                    cx.draw_text_left(
                        Rect {
                            x: rect.x,
                            y: rect.y + index as f64 * 18.0,
                            width: rect.width,
                            height: 18.0,
                        },
                        line,
                        style,
                    );
                }
            }),
    );
    let mut actions = flex_row(t.gap);
    actions.justify_content = taffy::JustifyContent::FLEX_END;
    actions.size.height = taffy::Dimension::length(t.ctrl_height);
    tree.add_part(
        Some(DELETE_DIALOG),
        PartSpec::new(DIALOG_ACTIONS)
            .layout(actions)
            .semantics(SemanticsNode::new(
                DIALOG_ACTIONS,
                Role::Group,
                "Dialog actions",
            )),
    );
    tree.add_part(
        Some(DIALOG_ACTIONS),
        dialog_button_part(cancel, "Cancel", false, &t),
    );
    tree.add_part(
        Some(DIALOG_ACTIONS),
        dialog_button_part(delete, "Delete", true, &t),
    );
}

fn new_editor(platform: PlatformProfile, text: String) -> TextInput {
    TextInput::multiline(EDITOR, text, platform)
        .with_page_lines(3)
        .with_blink_timer(BLINK, 530)
}

fn row(height: f32) -> taffy::Style {
    taffy::Style {
        size: taffy::Size {
            width: taffy::Dimension::percent(1.0),
            height: taffy::Dimension::length(height),
        },
        flex_shrink: 0.0,
        ..Default::default()
    }
}

fn inset(rect: Rect, x: f64, y: f64) -> Rect {
    Rect {
        x: rect.x + x,
        y: rect.y + y,
        width: (rect.width - x * 2.0).max(0.0),
        height: (rect.height - y * 2.0).max(0.0),
    }
}

fn body_style(t: &GeistTokens) -> TextStyle {
    TextStyle::new(14.0, GeistTokens::rgb(t.fg)).line_height(1.5)
}

fn markdown_base_style(t: &GeistTokens, dimmed: bool) -> TextStyle {
    if dimmed {
        TextStyle::new(14.0, GeistTokens::rgb(t.fg_muted)).line_height(1.5)
    } else {
        body_style(t)
    }
}

fn quote_style(t: &GeistTokens, dimmed: bool) -> TextStyle {
    let color = if dimmed { t.fg_disabled } else { t.fg_muted };
    TextStyle::new(14.0, GeistTokens::rgb(color)).line_height(1.5)
}

fn heading_style(level: u8, t: &GeistTokens, dimmed: bool) -> TextStyle {
    let size = match level {
        1 => 22.0,
        2 => 19.0,
        3 => 16.5,
        _ => 15.0,
    };
    let color = if dimmed { t.fg_muted } else { t.fg };
    TextStyle::new(size, GeistTokens::rgb(color))
        .weight(650)
        .line_height(1.3)
}

fn inline_runs(spans: &[Span], base: TextStyle, t: &GeistTokens, dimmed: bool) -> Vec<TextRun> {
    spans
        .iter()
        .filter(|span| !span.text.is_empty())
        .map(|span| {
            let mut style = base;
            if span.bold {
                style = style.weight(650);
            }
            if span.italic {
                style = style.italic(true);
            }
            if span.strike {
                style = style.strikethrough(true);
            }
            if span.code {
                style = style.family(FontFamily::Monospace);
                style.size = 13.0;
            }
            if span.link {
                style = style.underline(true);
                style.rgb = GeistTokens::rgb(if dimmed { t.fg_muted } else { t.accent });
            }
            let mut run = TextRun::new(span.text.clone(), style);
            if span.code {
                run = run.with_bg(if dimmed {
                    t.surface
                } else {
                    t.surface_elevated
                });
            }
            run
        })
        .collect()
}

fn code_runs(text: &str, t: &GeistTokens, dimmed: bool) -> Vec<TextRun> {
    if text.is_empty() {
        return Vec::new();
    }
    let color = if dimmed { t.fg_muted } else { t.fg };
    vec![TextRun::new(
        text.to_string(),
        TextStyle::new(13.0, GeistTokens::rgb(color))
            .family(FontFamily::Monospace)
            .line_height(1.45),
    )]
}

fn block_runs(block: &Block, t: &GeistTokens, dimmed: bool) -> Vec<TextRun> {
    match block {
        Block::Paragraph { spans, .. } | Block::ListItem { spans, .. } => {
            inline_runs(spans, markdown_base_style(t, dimmed), t, dimmed)
        }
        Block::Quote { spans, .. } => inline_runs(spans, quote_style(t, dimmed), t, dimmed),
        Block::Heading { level, spans } => {
            inline_runs(spans, heading_style(*level, t, dimmed), t, dimmed)
        }
        Block::Code { text } => code_runs(text, t, dimmed),
        Block::Rule | Block::Table { .. } => Vec::new(),
    }
}

fn measure_cells(
    engine: &mut TextEngine,
    cells: &[Vec<Span>],
    cell_width: f32,
    scale: f32,
    t: &GeistTokens,
    dimmed: bool,
    bold: bool,
) -> f64 {
    let mut height: f64 = 0.0;
    for cell in cells {
        let mut base = markdown_base_style(t, dimmed);
        if bold {
            base = base.weight(650);
        }
        let runs = inline_runs(cell, base, t, dimmed);
        let metrics = engine.measure_rich_text(&runs, TextOverflow::Clip, Some(cell_width), scale);
        height = height.max(f64::from(metrics.height));
    }
    height
}

fn measure_table(
    engine: &mut TextEngine,
    header: &[Vec<Span>],
    rows: &[Vec<Vec<Span>>],
    width: f64,
    scale: f32,
    t: &GeistTokens,
    dimmed: bool,
) -> (f64, TableGeometry) {
    let columns = header
        .len()
        .max(rows.iter().map(Vec::len).max().unwrap_or(0))
        .max(1);
    let column_width = (width / columns as f64).max(1.0);
    let cell_width = (column_width - TABLE_CELL_PAD_X * 2.0).max(1.0) as f32;
    let header_height = if header.is_empty() {
        0.0
    } else {
        measure_cells(engine, header, cell_width, scale, t, dimmed, true) + TABLE_CELL_PAD_Y * 2.0
    };
    let row_heights: Vec<f64> = rows
        .iter()
        .map(|row| {
            measure_cells(engine, row, cell_width, scale, t, dimmed, false) + TABLE_CELL_PAD_Y * 2.0
        })
        .collect();
    let mut height = header_height;
    if header_height > 0.0 {
        height += 1.0;
    }
    for row_height in &row_heights {
        height += row_height + 1.0;
    }
    (
        height.max(1.0),
        TableGeometry {
            column_width,
            header_height,
            row_heights,
        },
    )
}

fn measure_block(
    engine: &mut TextEngine,
    block: &Block,
    width: f64,
    scale: f32,
    t: &GeistTokens,
    dimmed: bool,
) -> (f64, Option<TableGeometry>) {
    match block {
        Block::Rule => (RULE_HEIGHT, None),
        Block::Code { text } => {
            let runs = code_runs(text, t, dimmed);
            let padding = CODE_PAD * 2.0;
            let inner = (width - padding).max(1.0);
            let metrics =
                engine.measure_rich_text(&runs, TextOverflow::Clip, Some(inner as f32), scale);
            (f64::from(metrics.height) + padding, None)
        }
        Block::Table { header, rows, .. } => {
            let (height, geometry) = measure_table(engine, header, rows, width, scale, t, dimmed);
            (height, Some(geometry))
        }
        Block::ListItem { depth, spans, .. } => {
            let inset = *depth as f64 * LIST_INDENT + LIST_MARKER;
            let runs = inline_runs(spans, markdown_base_style(t, dimmed), t, dimmed);
            let metrics = engine.measure_rich_text(
                &runs,
                TextOverflow::Clip,
                Some((width - inset).max(1.0) as f32),
                scale,
            );
            (f64::from(metrics.height).max(18.0), None)
        }
        Block::Quote { depth, spans } => {
            let inset = *depth as f64 * QUOTE_INDENT + QUOTE_PAD;
            let runs = inline_runs(spans, quote_style(t, dimmed), t, dimmed);
            let metrics = engine.measure_rich_text(
                &runs,
                TextOverflow::Clip,
                Some((width - inset).max(1.0) as f32),
                scale,
            );
            (f64::from(metrics.height), None)
        }
        Block::Paragraph { .. } | Block::Heading { .. } => {
            let runs = block_runs(block, t, dimmed);
            let metrics = engine.measure_rich_text(
                &runs,
                TextOverflow::Clip,
                Some(width.max(1.0) as f32),
                scale,
            );
            (f64::from(metrics.height), None)
        }
    }
}

fn layout_blocks(
    engine: &mut TextEngine,
    blocks: Vec<Block>,
    width: f64,
    scale: f32,
    t: &GeistTokens,
) -> Vec<LaidOutBlock> {
    let dimmed = false;
    let mut out = Vec::with_capacity(blocks.len());
    let mut y = 0.0;
    let mut previous_was_list_item = false;
    for (index, block) in blocks.into_iter().enumerate() {
        if index > 0 {
            y += if matches!(block, Block::Heading { .. }) {
                BLOCK_GAP + 6.0
            } else if matches!(block, Block::ListItem { .. }) && previous_was_list_item {
                2.0
            } else {
                BLOCK_GAP
            };
        }
        let (height, table) = measure_block(engine, &block, width, scale, t, dimmed);
        previous_was_list_item = matches!(block, Block::ListItem { .. });
        out.push(LaidOutBlock {
            block,
            y,
            height,
            table,
        });
        y += height;
    }
    out
}

fn block_stack_height(blocks: &[LaidOutBlock]) -> f64 {
    blocks
        .last()
        .map(|block| block.y + block.height)
        .unwrap_or(0.0)
}

fn table_align(alignments: &[crate::markdown::Align], column: usize) -> TextAlign {
    match alignments.get(column) {
        Some(crate::markdown::Align::Center) => TextAlign::Center,
        Some(crate::markdown::Align::Right) => TextAlign::Right,
        _ => TextAlign::Left,
    }
}

fn paint_table(
    cx: &mut PaintCx<'_>,
    block: &Block,
    geometry: &TableGeometry,
    band: Rect,
    t: &GeistTokens,
    dimmed: bool,
) {
    let Block::Table {
        header,
        rows,
        alignments,
    } = block
    else {
        return;
    };
    let columns = header
        .len()
        .max(rows.iter().map(Vec::len).max().unwrap_or(0))
        .max(1);
    let column_width = geometry.column_width;
    let cell_width = (column_width - TABLE_CELL_PAD_X * 2.0).max(1.0);
    let text_height = |height: f64| (height - TABLE_CELL_PAD_Y * 2.0).max(1.0);

    let mut y = band.y;
    if !header.is_empty() {
        for (column, cell) in header.iter().enumerate() {
            let mut base = markdown_base_style(t, dimmed);
            base = base.weight(650);
            let runs = inline_runs(cell, base, t, dimmed);
            let rect = Rect {
                x: band.x + column as f64 * column_width + TABLE_CELL_PAD_X,
                y,
                width: cell_width,
                height: text_height(geometry.header_height),
            };
            cx.draw_rich_text(
                rect,
                runs,
                table_align(alignments, column),
                TextOverflow::Clip,
            );
        }
    }
    let mut line_y = y + geometry.header_height;
    if geometry.header_height > 0.0 {
        cx.fill_rounded_rect(
            Rect {
                y: line_y,
                height: 1.0,
                ..band
            },
            0.0,
            t.border,
        );
        y = line_y + 1.0;
    }
    for (row, row_height) in rows.iter().zip(&geometry.row_heights) {
        for (column, cell) in row.iter().enumerate() {
            let runs = inline_runs(cell, markdown_base_style(t, dimmed), t, dimmed);
            let rect = Rect {
                x: band.x + column as f64 * column_width + TABLE_CELL_PAD_X,
                y,
                width: cell_width,
                height: text_height(*row_height),
            };
            cx.draw_rich_text(
                rect,
                runs,
                table_align(alignments, column),
                TextOverflow::Clip,
            );
        }
        line_y = y + row_height;
        cx.fill_rounded_rect(
            Rect {
                y: line_y,
                height: 1.0,
                ..band
            },
            0.0,
            t.border,
        );
        y = line_y + 1.0;
    }
    for column in 1..columns {
        cx.fill_rounded_rect(
            Rect {
                x: band.x + column as f64 * column_width,
                y: band.y,
                width: 1.0,
                height: band.height,
            },
            0.0,
            t.border,
        );
    }
}

fn paint_markdown_block(
    cx: &mut PaintCx<'_>,
    laid: &LaidOutBlock,
    band: Rect,
    t: &GeistTokens,
    dimmed: bool,
) {
    match &laid.block {
        Block::Paragraph { spans, .. } => {
            let runs = inline_runs(spans, markdown_base_style(t, dimmed), t, dimmed);
            cx.draw_rich_text(band, runs, TextAlign::Left, TextOverflow::Clip);
        }
        Block::Heading { level, spans } => {
            let runs = inline_runs(spans, heading_style(*level, t, dimmed), t, dimmed);
            cx.draw_rich_text(band, runs, TextAlign::Left, TextOverflow::Clip);
        }
        Block::ListItem {
            marker,
            depth,
            spans,
        } => {
            let x = band.x + *depth as f64 * LIST_INDENT;
            if !marker.is_empty() {
                cx.draw_text_left(
                    Rect {
                        x,
                        y: band.y,
                        width: LIST_MARKER,
                        height: band.height,
                    },
                    marker.as_str(),
                    TextStyle::new(
                        14.0,
                        GeistTokens::rgb(if dimmed { t.fg_disabled } else { t.fg_muted }),
                    )
                    .line_height(1.5),
                );
            }
            let runs = inline_runs(spans, markdown_base_style(t, dimmed), t, dimmed);
            let rect = Rect {
                x: x + LIST_MARKER,
                width: (band.width - *depth as f64 * LIST_INDENT - LIST_MARKER).max(1.0),
                ..band
            };
            cx.draw_rich_text(rect, runs, TextAlign::Left, TextOverflow::Clip);
        }
        Block::Quote { depth, spans } => {
            let x = band.x + *depth as f64 * QUOTE_INDENT;
            cx.fill_rounded_rect(
                Rect {
                    x,
                    y: band.y,
                    width: 3.0,
                    height: band.height,
                },
                1.5,
                t.border,
            );
            let runs = inline_runs(spans, quote_style(t, dimmed), t, dimmed);
            let rect = Rect {
                x: x + QUOTE_PAD,
                width: (band.width - *depth as f64 * QUOTE_INDENT - QUOTE_PAD).max(1.0),
                ..band
            };
            cx.draw_rich_text(rect, runs, TextAlign::Left, TextOverflow::Clip);
        }
        Block::Code { text } => {
            let background = if dimmed {
                t.surface
            } else {
                t.surface_elevated
            };
            cx.fill_rounded_rect(band, 6.0, background);
            let runs = code_runs(text, t, dimmed);
            cx.draw_rich_text(
                inset(band, CODE_PAD, CODE_PAD),
                runs,
                TextAlign::Left,
                TextOverflow::Clip,
            );
        }
        Block::Rule => {
            cx.fill_rounded_rect(
                Rect {
                    y: band.y + band.height * 0.5,
                    height: 1.0,
                    ..band
                },
                0.0,
                t.border,
            );
        }
        Block::Table { .. } => {
            if let Some(geometry) = &laid.table {
                paint_table(cx, &laid.block, geometry, band, t, dimmed);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ContextLevel {
    Normal,
    Warning,
    Full,
}

/// Thresholds for the composer meter: muted below 80%, warning from 80%,
/// danger once the window is effectively full (95%).
pub(crate) fn context_level(used: u64, window: u64) -> ContextLevel {
    if window == 0 {
        return ContextLevel::Normal;
    }
    let ratio = used as f64 / window as f64;
    if ratio >= 0.95 {
        ContextLevel::Full
    } else if ratio >= 0.8 {
        ContextLevel::Warning
    } else {
        ContextLevel::Normal
    }
}

/// `1600` → `1.6k`, `2048` → `2k`, `16384` → `16k`. Windows come from
/// `n_ctx` in powers of two, so using 1024 keeps them round.
pub(crate) fn compact_tokens(tokens: u64) -> String {
    if tokens < 1_000 {
        return tokens.to_string();
    }
    let value = tokens as f64 / 1_024.0;
    let text = if value < 10.0 {
        format!("{value:.1}")
    } else {
        format!("{value:.0}")
    };
    let text = text.trim_end_matches(".0");
    format!("{text}k")
}

/// `1600` → `1.6 thousand`, `2048` → `2 thousand`.
fn thousands(tokens: u64) -> String {
    if tokens < 1_000 {
        return tokens.to_string();
    }
    let value = tokens as f64 / 1_024.0;
    let text = if value < 10.0 {
        format!("{value:.1}")
    } else {
        format!("{value:.0}")
    };
    format!("{} thousand", text.trim_end_matches(".0"))
}

fn summary_body_part(summary: &str, t: &GeistTokens) -> PartSpec {
    let t = *t;
    let lines = wrap_body(summary, 72);
    let height = 18.0 * lines.len() as f64 + 16.0;
    let mut layout = taffy::Style {
        size: taffy::Size {
            width: taffy::Dimension::percent(1.0),
            height: taffy::Dimension::length(height as f32),
        },
        padding: taffy::Rect::length(8.0),
        flex_shrink: 0.0,
        ..Default::default()
    };
    layout.size.width = taffy::Dimension::percent(1.0);
    PartSpec::new(SUMMARY_TEXT)
        .layout(layout)
        .style(Style::new().base(BoxStyle::new().bg(t.surface).radius(8.0)))
        .semantics(SemanticsNode::new(
            SUMMARY_TEXT,
            Role::Label,
            summary.to_owned(),
        ))
        .render_slot(move |cx, rect, _| {
            let style = TextStyle::new(12.0, GeistTokens::rgb(t.fg_muted));
            for (index, line) in lines.iter().enumerate() {
                cx.draw_text_left(
                    Rect {
                        y: rect.y + index as f64 * 18.0,
                        height: 18.0,
                        ..rect
                    },
                    line,
                    style,
                );
            }
        })
}

fn message_width(width: f64, role: &str) -> f64 {
    if role == "user" {
        (width * 0.86 - MESSAGE_PADDING * 2.0).max(1.0)
    } else {
        width
    }
}

fn empty_title_rect(rect: Rect) -> Rect {
    Rect {
        y: rect.y + ((rect.height - 90.0) * 0.5).max(0.0),
        height: rect.height.min(34.0),
        ..rect
    }
}

fn caption(
    id: NodeId,
    label: impl Into<Cow<'static, str>>,
    layout: taffy::Style,
    color: Color,
    size: f32,
    weight: u16,
) -> PartSpec {
    let label = label.into();
    let style = TextStyle::new(size, GeistTokens::rgb(color))
        .weight(weight)
        .overflow(TextOverflow::Ellipsis);
    PartSpec::new(id)
        .layout(layout)
        .render_slot(move |cx, rect, _| {
            cx.draw_text_left_cow(
                Rect {
                    height: (f64::from(size) * 1.6).min(rect.height),
                    ..rect
                },
                label.clone(),
                style,
            );
        })
}

fn control_label_inset(has_icon: bool) -> f32 {
    if has_icon {
        CONTROL_PADDING * 2.0 + CONTROL_ICON_SIZE
    } else {
        CONTROL_PADDING
    }
}

fn control_label_style(color: Color) -> TextStyle {
    TextStyle::new(12.0, GeistTokens::rgb(color))
        .weight(600)
        .overflow(TextOverflow::Ellipsis)
}

#[allow(clippy::too_many_arguments)]
fn control(
    button: &Button,
    label: impl Into<Cow<'static, str>>,
    icon: Option<&SvgIcon>,
    icon_only: bool,
    selected: bool,
    primary: bool,
    layout: taffy::Style,
    t: &GeistTokens,
) -> PartSpec {
    let label = label.into();
    let t = *t;
    let icon = icon.cloned();
    let base = BoxStyle::new().radius(8.0);
    let base = if primary {
        base.bg(t.primary_bg)
    } else if selected {
        base.bg(t.surface_active)
    } else {
        base
    };
    let style = Style::new()
        .base(base)
        .when(
            PartStateFlags::HOVER,
            BoxStyle::new().bg(if primary {
                t.primary_hover
            } else {
                t.surface_hover
            }),
        )
        .when(
            PartStateFlags::PRESSED,
            BoxStyle::new().bg(if primary {
                t.fg_muted
            } else {
                t.surface_active
            }),
        )
        .when(
            PartStateFlags::FOCUS_VISIBLE,
            BoxStyle::new().focus_ring(1.0, 1.0, t.ring),
        )
        .when(
            PartStateFlags::DISABLED,
            BoxStyle::new().bg(if primary {
                t.surface_disabled
            } else {
                t.surface
            }),
        );
    let mut semantics = button.semantics_node(label.clone(), Rect::default());
    if button.id().0 >= RECENT_BASE {
        semantics = semantics.with_pressed(if selected {
            CheckedState::Checked
        } else {
            CheckedState::Unchecked
        });
    }
    PartSpec::new(button.id())
        .layout(layout)
        .interactive(!button.is_disabled())
        .cursor(CursorIcon::Pointer)
        .state(
            PartState::new()
                .with_flag(PartStateFlags::PRESSED, button.is_pressed())
                .with_flag(PartStateFlags::DISABLED, button.is_disabled()),
        )
        .semantics(semantics)
        .style(style)
        .render_slot(move |cx, rect, state| {
            let fg = if state.flags.contains(PartStateFlags::DISABLED) {
                t.fg_disabled
            } else if primary {
                t.primary_fg
            } else {
                t.fg
            };
            let has_icon = icon.is_some();
            if let Some(icon) = &icon {
                let icon_size = f64::from(CONTROL_ICON_SIZE);
                cx.draw_svg(
                    Rect {
                        x: rect.x
                            + if icon_only {
                                (rect.width - icon_size) * 0.5
                            } else {
                                f64::from(CONTROL_PADDING)
                            },
                        y: rect.y + (rect.height - icon_size) * 0.5,
                        width: icon_size,
                        height: icon_size,
                    },
                    icon.clone(),
                    fg,
                );
            }
            if !icon_only {
                let style = control_label_style(fg);
                if primary {
                    cx.draw_text_centered(rect, &label, style);
                } else {
                    let pad = f64::from(control_label_inset(has_icon));
                    cx.draw_text_left_cow(
                        Rect {
                            x: rect.x + pad,
                            y: rect.y + (rect.height - 18.0) * 0.5,
                            width: (rect.width - pad - f64::from(CONTROL_PADDING)).max(0.0),
                            height: 18.0,
                        },
                        label.clone(),
                        style,
                    );
                }
            }
        })
}
